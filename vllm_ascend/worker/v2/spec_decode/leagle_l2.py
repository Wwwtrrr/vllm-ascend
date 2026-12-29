# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional weight placement for the LEAGLE draft graph on each TP rank.

The cache hint applies to the weight operand only. Never change F.linear
globally. The mode is local to the capture thread and inactive on replay.
"""

import ctypes
import logging
from pathlib import Path
from statistics import median
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

_LOG = logging.getLogger(__name__)
_LIBRARY = Path(__file__).with_name("libleagle_l2.so")
_MIB = 1 << 20
_A3_L2_BYTES = 192 * _MIB
_RESERVE = 8 * _MIB
_ROWS = tuple(range(1, 9))
_A3_CORES = 20
# Only these vocabulary projections have a specialized streaming policy.
_A3_CANDIDATE_SHAPE = (151936, 320)
_STREAMING_DENSE_INT8_SHAPE = (2560, 151936)
_ATTENTION_PROJECTIONS = ("qkv", "out")
# This profile describes the physical BF16 matrices after fusion. Unknown
# projections must be qualified separately, including their reduction order.
_SHAPES = {
    "input": (2560, 5120),
    "qkv": (6144, 2560),
    "out": (2560, 4096),
    "gate": (19456, 2560),
    "down": (2560, 9728),
}
# CANN 9.2.0, dav-2201: output columns per worker, K fragment width.
_ORDERED = {"gate": (1024, 256), "down": (128, 512)}
_NCHW = 0
_ND = 2
_NZ = 29
_NAMED_FORMATS = {"NCHW": _NCHW, "ND": _ND, "FRACTAL_NZ": _NZ}
# Leave close decisions on the original path. A small eager win can vanish
# on replay, especially when the local vocabulary is small.
_MAX_PACKED_TIME_RATIO = 0.85


class _DeviceProfile(NamedTuple):
    cube_cores: int
    l2_bytes: int
    pack_cached_weights: bool


class _HeadProfile(NamedTuple):
    weight: torch.Tensor
    format_id: int
    cache_bytes: int


def _format_id(ops, tensor: torch.Tensor) -> int | None:
    layout = ops.get_npu_format(tensor)
    return _NAMED_FORMATS.get(layout) if isinstance(layout, str) else int(layout)


def _device_profile(name: str, properties) -> _DeviceProfile | None:
    cores = getattr(properties, "cube_core_num", 0)
    l2_bytes = getattr(properties, "L2_cache_size", 0)
    if type(cores) is not int or cores < 1 or type(l2_bytes) is not int or l2_bytes < 0:
        return None
    # A reported architecture takes precedence over the marketing name.
    arch = ""
    for key in ("npu_arch", "arch", "architecture"):
        arch = str(getattr(properties, key, "") or "").strip().lower().replace("_", "-")
        if arch:
            break
    if arch and arch not in ("2201", "dav-2201"):
        return None
    if name.startswith("Ascend910_93") and cores == _A3_CORES and l2_bytes in (0, _A3_L2_BYTES):
        return _DeviceProfile(cores, _A3_L2_BYTES, True)
    # Other compatible devices use the conservative unpacked path, subject
    # to the existing per-projection exactness checks at their own core count.
    if (arch or name.startswith("Ascend910B")) and l2_bytes > _RESERVE:
        return _DeviceProfile(cores, l2_bytes, False)
    return None


def _stream_extra(
    working_bytes: int, down_bytes: int, gate_bytes: int, profile: _DeviceProfile, streamable: set[str]
) -> str | None:
    """Select a validated MLP weight to stream when it frees enough cache."""
    excess = working_bytes + _RESERVE - profile.l2_bytes
    # Avoid the extra activation gather at the capacity boundary. Losing
    # less than a worker's slice did not justify the cost in the TP1 sweep.
    if excess <= down_bytes // profile.cube_cores:
        return None
    if "down" in streamable and excess <= down_bytes:
        return "down"
    if "gate" in streamable and excess <= gate_bytes:
        return "gate"
    return None


def _order(workers: int, groups: int) -> torch.Tensor:
    # Even workers advance from a staggered K fragment. Their odd partners
    # traverse the fragments in reverse. The unpaired last worker starts at 0.
    idx = torch.arange(workers, device="cpu")[:, None]
    step = torch.arange(groups, device="cpu")[None, :]
    sequence = torch.where(idx % 2 == 0, idx // 2 + step, idx // 2 - 1 - step) % groups
    if workers % 2:
        sequence[-1] = step[0]
    return sequence


def _weights(layer, model):
    return {
        "input": model.input_fc.weight,
        "qkv": layer.self_attn._qkv_weight,
        "out": layer.self_attn.o_proj.weight,
        "gate": layer._gate_up_weight,
        "down": layer.mlp.down_proj.weight,
    }


def _uses_fused_draft(state):
    return (
        type(state.tokens) is int
        and state.tokens > 0
        and state.options.reuse_context_kv
        and state.options.static_draft_kv
        and state.options.fused_projections
    )


def _local_attention_weights(state):
    """Use the physical Q/K/V widths, including replicated KV heads under TP."""
    model = state.model
    if not model.layers or not _uses_fused_draft(state):
        return ()
    width = model.input_fc.out_features
    if model.tp.size == 1 and width == _SHAPES["input"][0]:
        # Keep eligibility and fallback of the dedicated single-rank policy.
        return ()
    device = model.input_fc.weight.device
    if device.type != "npu" or width <= 0:
        return ()
    weights = []
    for layer in model.layers:
        attn = layer.self_attn
        heads, kv_heads, dim = attn.num_heads, attn.num_kv_heads, attn.head_dim
        if min(heads, kv_heads, dim) < 1 or heads % kv_heads:
            return ()
        if attn._qkv_bias is not None or attn.o_proj.bias is not None:
            return ()
        pair = {"qkv": attn._qkv_weight, "out": attn.o_proj.weight}
        shapes = {"qkv": ((heads + 2 * kv_heads) * dim, width), "out": (width, heads * dim)}
        for name, weight in pair.items():
            n, k = shapes[name]
            # The AscendC kernel splits the NZ weight in 16-column blocks
            # and accumulates complete 256-element K tiles.
            if (
                n % 16
                or k % 256
                or n * k >= 2**31
                or weight is None
                or weight.shape != (n, k)
                or weight.device != device
                or weight.dtype != torch.bfloat16
                or not weight.is_contiguous()
                or weight.storage_offset()
            ):
                return ()
        weights.append(pair)
    return tuple(weights)


def _eligible_head(state):
    """Identify the active scorer without coupling its rank to decoder tiling."""
    model = state.model
    if (
        model.tp.size != 1
        or len(model.layers) != 1
        or not _uses_fused_draft(state)
        or model.layers[0].self_attn._qkv_bias is not None
    ):
        return None

    # Each step and loop reuses these same physical projections with M=batch.
    # Keep the kernel's shape contract independent of the number of visits.
    weights = _weights(model.layers[0], model)
    device = weights["input"].device
    if device.type != "npu" or not all(
        w is not None
        and w.shape == _SHAPES[name]
        and w.device == device
        and w.dtype == torch.bfloat16
        and w.is_contiguous()
        and w.storage_offset() == 0
        for name, w in weights.items()
    ):
        return None

    width = weights["input"].shape[0]
    vocab = model.local_vocab_size
    if vocab != model.draft_vocab_size or vocab < 1:
        return None
    cache_bytes = 0
    if model.candidate_head_enabled:
        candidate = model.candidate_head
        if candidate is None or model.candidate_rerank:
            return None
        down = candidate.down_proj.weight
        if len(down.shape) != 2 or down.device != device or down.dtype != torch.bfloat16:
            return None
        columns, hidden = down.shape
        if hidden != width or not 1 <= columns <= min(width, vocab):
            return None
        cache_bytes = down.nbytes
        quantized_head = candidate.quantized_up
        linear = candidate.up_proj
    else:
        columns = width
        quantized_head = model.quantized_lm_head
        linear = model.lm_head

    # W8A8 can release the original BF16 head, so inspect only live tensors.
    if quantized_head is not None:
        weight = quantized_head.weight_int8
        scales = quantized_head.weight_scale
        if (
            weight.shape != (columns, vocab)
            or weight.dtype != torch.int8
            or weight.device != device
            or columns % 32
            or vocab % 32
            or scales.shape != (vocab,)
            or scales.dtype != torch.float32
            or scales.device != device
        ):
            return None
        cache_bytes += scales.nbytes
        if model.candidate_head_enabled or weight.shape != _STREAMING_DENSE_INT8_SHAPE:
            cache_bytes += weight.nbytes
        return _HeadProfile(weight, _NZ, cache_bytes)

    if linear is None or linear.bias is not None:
        return None
    weight = linear.weight
    if weight.shape != (vocab, columns) or weight.dtype != torch.bfloat16 or weight.device != device:
        return None
    return _HeadProfile(weight, _ND, cache_bytes + weight.nbytes)


class _Projection:
    """Hold weights and the index tensors for as long as their captured graphs live."""

    def __init__(self, name, weight, launch, ops, profile, batches=_ROWS, *, min_excess=0):
        self.original = weight
        self.launch = launch
        self.packed = ops.npu_format_cast(weight.detach(), _NZ) if profile.pack_cached_weights else weight
        self.bypass = None
        self.indices = {}
        self.workers = profile.cube_cores
        if name in _ATTENTION_PROJECTIONS or name == "head":
            self.bypass = self.packed if profile.pack_cached_weights else ops.npu_format_cast(weight.detach(), _NZ)
        if name in _ORDERED:
            # On the unpacked path the reordered copy is only used to free
            # enough L2 for the remaining weights. KV can only increase demand.
            if not profile.pack_cached_weights and min_excess > weight.nbytes:
                return
            n, k = weight.shape
            cols, self.block = _ORDERED[name]
            self.workers = n // cols
            if self.workers > profile.cube_cores:
                return
            groups = k // self.block
            order = _order(self.workers, groups)
            # Prepack once. Reordering both operands preserves the accumulation
            # sequence of each output column, including the final worker.
            shards = weight.detach().cpu().view(self.workers, cols, groups, self.block)
            rearranged = torch.stack([part.index_select(1, perm) for part, perm in zip(shards, order)]).reshape(n, k)
            self.bypass = ops.npu_format_cast(rearranged.to(weight.device), _NZ)
            for rows in batches:
                indices = order[:, None, :] + torch.arange(rows, device="cpu")[None, :, None] * groups
                self.indices[rows] = indices.flatten().to(weight.device, dtype=torch.int32)

    def run(self, x, bypass):
        if not bypass:
            return F.linear(x, self.packed)
        n, k = self.original.shape
        rows = x.numel() // k
        if self.indices:
            x_local = x.view(-1, self.block).index_select(0, self.indices[rows])
        else:
            x_local = x
        y = x.new_empty((*x.shape[:-1], n))
        self.launch(
            torch.npu.current_stream().npu_stream,
            x_local.data_ptr(),
            self.bypass.data_ptr(),
            y.data_ptr(),
            rows,
            n,
            k,
            self.workers,
            int(bool(self.indices)),
        )
        return y


class _DraftLinears(TorchFunctionMode):
    def __init__(self, projections, extra, batch, ops, *, stream_head=False, stream_all=False):
        stream = projections.keys() if stream_all else (*_ATTENTION_PROJECTIONS, extra, "head" if stream_head else None)
        self.targets = {
            id(p.original): (p, key in stream)
            for key, p in projections.items()
            if key in stream or p.packed is not p.original
        }
        self.batch = batch
        self.ops = ops

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is F.linear and len(args) >= 2 and (route := self.targets.get(id(args[1]))) is not None:
            x, w = args[:2]
            proj, stream = route
            bias = args[2] if len(args) > 2 else kwargs.get("bias")
            if (
                w is proj.original
                and bias is None
                and x.dtype == torch.bfloat16
                and x.device == w.device
                and x.device.index == torch.npu.current_device()
                and x.is_contiguous()
                and x.shape[-1] == w.shape[1]
                and x.numel() == self.batch * w.shape[1]
                and x.storage_offset() % 16 == 0
                # SDPA can keep a dense NCHW descriptor after the one-token reshape.
                and _format_id(self.ops, x) in (_ND, _NCHW)
            ):
                return proj.run(x, stream)
        return func(*args, **kwargs)


class _NativePackedHead:
    """A CANN weight copy, independent of the custom decoder tile schedule."""

    def __init__(self, weight, packed):
        self.original = weight
        self.packed = packed

    def run(self, x, bypass):
        assert not bypass
        return F.linear(x, self.packed)


class _FixedExecution:
    """Capture a fixed set of qualified local linears. Collectives stay in the model."""

    def __init__(self, execution, projections, ops, batches, *, stream_all=False):
        self.execution = execution
        self.projections = projections
        self.stream_all = stream_all
        self.ops = ops
        self.packed_batches = frozenset(batches)

    def __getattr__(self, name):
        return getattr(self.execution, name)

    def rollout_forward(self, batch, capacity):
        if torch.is_grad_enabled() or batch not in self.packed_batches:
            return self.execution.rollout_forward(batch, capacity)
        with _DraftLinears(self.projections, None, batch, self.ops, stream_all=self.stream_all):
            return self.execution.rollout_forward(batch, capacity)


def _local_bf16_head(model):
    if not model.candidate_head_enabled or model.candidate_rerank:
        return None
    head = model.candidate_head
    if head is None or head.quantized_up is not None or head.up_proj is None:
        return None
    up, down = head.up_proj.weight, head.down_proj.weight
    if up.ndim != 2 or down.ndim != 2 or head.up_proj.bias is not None:
        return None
    # Local vocabulary rows include TP padding. Never pack a global tensor
    # into a shard or use a guessed rank to compute the cache footprint.
    if up.shape != (model.local_vocab_size, down.size(0)) or down.size(1) != model.input_fc.out_features:
        return None
    if any(n <= 0 or n % 16 for n in up.shape):
        return None
    if up.dtype != torch.bfloat16 or down.dtype != up.dtype or up.device != down.device:
        return None
    if not up.is_contiguous() or up.storage_offset() or up.device.type != "npu":
        return None
    return up


def _stable_replay_win(original, candidate):
    return (
        min(original + candidate) > 0
        and median(candidate) <= _MAX_PACKED_TIME_RATIO * median(original)
        and sum(b < a for a, b in zip(original, candidate)) >= 5
    )


def _qualify_batch(weight, packed, rows, gen, api):
    """Validate the actual capture shape in a short-lived private graph pool."""
    from vllm.v1.worker.gpu.spec_decode.leagle.graph import NativeLEagleGraphBackend

    def sample():
        return torch.randn((rows, 1, weight.size(1)), generator=gen, device="cpu", dtype=weight.dtype).to(weight.device)

    x = sample()
    if not torch.equal(F.linear(x, weight), F.linear(x, packed)):
        return False
    backend = NativeLEagleGraphBackend(api, weight.device, api.NPUGraph)
    graphs = [backend.capture(lambda w=w: F.linear(x, w)) for w in (weight, packed)]
    for _ in range(3):
        x.copy_(sample())
        graphs[0][0].replay()
        expected = graphs[0][1].clone()
        graphs[1][0].replay()
        if not torch.equal(expected, graphs[1][1]):
            return False
    # Measure the exact operation used by the graph, outside timed service
    # generation. Alternate order and check repeatability as well as medians.
    first, last = (api.Event(enable_timing=True) for _ in range(2))
    times = [[], []]
    for i in range(6):
        for arm in (i % 2, 1 - i % 2):
            first.record()
            graphs[arm][0].replay()
            last.record()
            last.synchronize()
            times[arm].append(first.elapsed_time(last))
    return _stable_replay_win(*times)


@torch.inference_mode()
def maybe_pack_native_head(execution):
    """Optionally use native NZ in buckets without a custom head implementation."""
    specialized = isinstance(execution, _CaptureExecution) and "head" in execution.projections
    buckets = tuple(b for b in execution.batch_buckets if not specialized or b not in execution.l2_batches)
    if not buckets:
        return execution
    weight = _local_bf16_head(execution.model)
    if weight is None:
        return execution
    try:
        import torch_npu

        api = torch.get_device_module(weight.device)
        if api.current_device() != weight.device.index or _format_id(torch_npu, weight) != _ND:
            return execution
        if hasattr(api, "is_bf16_supported") and not api.is_bf16_supported():
            return execution
        packed = (
            execution.projections["head"].packed if specialized else torch_npu.npu_format_cast(weight.detach(), _NZ)
        )
        if packed.shape != weight.shape or _format_id(torch_npu, packed) != _NZ:
            return execution
        gen = torch.Generator(device="cpu").manual_seed(173)
        selected = tuple(b for b in buckets if _qualify_batch(weight, packed, b, gen, api))
    except (AttributeError, ImportError, RuntimeError, TypeError, ValueError) as exc:
        _LOG.warning("LEAGLE native head check failed. Keeping the original weight (%s)", exc)
        return execution
    _LOG.info("LEAGLE native BF16 head shape=%s, checked=%s, selected NZ=%s", tuple(weight.shape), buckets, selected)
    if not selected:
        return execution
    return _FixedExecution(execution, {"head": _NativePackedHead(weight, packed)}, torch_npu, selected)


def _fixed_bytes(sizes, head):
    return sum(sizes[k] for k in ("input", "gate", "down")) + head.cache_bytes


class _CaptureExecution:
    def __init__(self, execution, projections, ops, profile, head, batches):
        self.execution = execution
        self.l2_batches = batches
        self.projections = projections
        self.ops = ops
        self.profile = profile
        self.streamable = {name for name in _ORDERED if projections[name].bypass is not None}
        self.kv_bytes_per_token = sum(
            t.shape[1] * t.shape[-1] * t.element_size() for pair in execution.prefix_kv for t in pair
        )
        self.bytes = {key: p.packed.nbytes for key, p in projections.items()}
        self.fixed_bytes = _fixed_bytes(self.bytes, head)

    def _placement(self, batch, capacity):
        # A repeated physical layer shares the prefix and the weights. Each
        # attention visit also keeps a separate draft history when looping.
        visits = self.execution.model.attention_depth
        history = self.execution.tokens * visits if visits > 1 else 0
        size = self.fixed_bytes + self.kv_bytes_per_token * batch * (capacity + self.execution.tokens + history)
        # On the measured A3, streaming the vocabulary projection helped
        # single-request drafts and buckets too large to free enough space
        # with either MLP projection. Other buckets can reuse the packed head.
        stream_head = "head" in self.projections and (
            batch == 1 or size + _RESERVE > self.profile.l2_bytes + self.bytes["gate"]
        )
        if stream_head:
            size -= self.bytes["head"]
        extra = _stream_extra(size, self.bytes["down"], self.bytes["gate"], self.profile, self.streamable)
        return extra, stream_head

    def __getattr__(self, key):
        return getattr(self.execution, key)

    def rollout_forward(self, batch, capacity):
        state = self.execution
        if batch not in self.l2_batches or torch.is_grad_enabled():
            return state.rollout_forward(batch, capacity)
        extra, stream_head = self._placement(batch, capacity)
        with _DraftLinears(self.projections, extra, batch, self.ops, stream_head=stream_head):
            return state.rollout_forward(batch, capacity)


def _pack_head(head, launch, ops, profile, gen, batches):
    w = head.weight
    if (
        not profile.pack_cached_weights
        or w.dtype != torch.bfloat16
        or w.shape != _A3_CANDIDATE_SHAPE
        or not w.is_contiguous()
        or w.storage_offset() != 0
    ):
        return None
    packed = _Projection("head", w, launch, ops, profile)
    if _format_id(ops, packed.packed) != _NZ:
        return None
    for rows in batches:
        x = torch.randn((rows, 1, w.shape[1]), dtype=w.dtype, generator=gen, device="cpu").to(w.device)
        ref = F.linear(x, w)
        if any(not torch.equal(packed.run(x, bypass), ref) for bypass in (False, True)):
            return None
    return packed


def _validated_batches(projections, ops, profile, batches, gen):
    """Check only the graph buckets this worker captures, using live weights."""
    valid = set(batches)
    for key, proj in projections.items():
        if profile.pack_cached_weights and _format_id(ops, proj.packed) != _NZ:
            return ()
        if proj.bypass is not None and _format_id(ops, proj.bypass) != _NZ:
            proj.bypass = None
            proj.indices.clear()
        if proj.bypass is None and (key in _ATTENTION_PROJECTIONS or (profile.pack_cached_weights and key in _ORDERED)):
            return ()
        if proj.bypass is None and not profile.pack_cached_weights:
            continue
        for rows in batches:
            if rows not in valid:
                continue
            w = proj.original
            x = torch.randn((rows, 1, w.shape[1]), dtype=w.dtype, generator=gen, device="cpu").to(w.device)
            ref = F.linear(x, w)
            if profile.pack_cached_weights and not torch.equal(proj.run(x, False), ref):
                valid.remove(rows)
            elif proj.bypass is not None and not torch.equal(proj.run(x, True), ref):
                if key in _ORDERED and not profile.pack_cached_weights:
                    # The conservative profile can leave this MLP matrix native.
                    _LOG.info("LEAGLE L2 keeps native %s projection after the preflight", key)
                    proj.bypass = None
                    proj.indices.clear()
                    break
                valid.remove(rows)
            else:
                continue
            _LOG.warning("LEAGLE L2 preflight failed for %s with %d rows. Keeping this batch native.", key, rows)
    return tuple(b for b in batches if b in valid)


def _prepare_local_attention(execution, weights, launch, ops, profile, batches, gen):
    # The MLP accumulation schedule and vocabulary budget of the single-rank
    # policy do not apply to shards. Stream only attention weights, with no
    # K permutation. Row-parallel reductions stay outside the intercepted op.
    profile = profile._replace(pack_cached_weights=False)
    projections = {}
    for layer, pair in enumerate(weights):
        local = {name: _Projection(name, w, launch, ops, profile, batches) for name, w in pair.items()}
        for p in local.values():
            if (
                p.bypass.shape != p.original.shape
                or p.bypass.device != p.original.device
                or p.bypass.dtype != p.original.dtype
                or p.bypass.storage_offset()
            ):
                return execution
        # Require exact equality for multiple inputs on every physical layer.
        for _ in range(3):
            batches = _validated_batches(local, ops, profile, batches, gen)
            if not batches:
                _LOG.info("LEAGLE L2 local attention did not qualify any draft batch. Keeping native projections.")
                return execution
        projections.update({(layer, key): p for key, p in local.items()})
    tp = execution.model.tp
    _LOG.info(
        "LEAGLE L2 local attention enabled on TP rank %d/%d (layers=%d, first QKV=%s, out=%s, batches=%s, native MLP)",
        tp.rank,
        tp.size,
        len(weights),
        tuple(weights[0]["qkv"].shape),
        tuple(weights[0]["out"].shape),
        batches,
    )
    return _FixedExecution(execution, projections, ops, batches, stream_all=True)


@torch.inference_mode()
def maybe_enable_l2(execution, *, pack_head=False):
    """Build the opt-in profile before capture and preserve native fallback."""
    try:
        return _prepare_l2(execution, pack_head)
    except (AttributeError, ImportError, RuntimeError, TypeError, ValueError) as exc:
        _LOG.warning("LEAGLE L2 setup failed. Keeping native projections (%s)", exc)
        return execution


def _prepare_l2(execution, pack_head):
    head = _eligible_head(execution)
    model = execution.model
    if head is not None:
        weights = (_weights(model.layers[0], model),)
    elif not (weights := _local_attention_weights(execution)):
        _LOG.info("LEAGLE L2 uses native projections for this draft configuration")
        return execution
    import torch_npu

    device = weights[0]["qkv"].device
    if torch.npu.current_device() != device.index or (
        head is not None and _format_id(torch_npu, head.weight) != head.format_id
    ):
        _LOG.info("LEAGLE L2 uses native projections when the active device or scoring head layout differs")
        return execution
    try:
        if hasattr(torch.npu, "is_bf16_supported") and not torch.npu.is_bf16_supported():
            return execution
        device_name = torch.npu.get_device_name(device)
        profile = _device_profile(device_name, torch.npu.get_device_properties(device))
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _LOG.warning("LEAGLE L2 could not verify device capabilities (%s)", exc)
        return execution
    if profile is None:
        _LOG.warning("LEAGLE L2 has no compatible device profile for %s. Keeping native projections.", device_name)
        return execution
    if not _LIBRARY.is_file():
        _LOG.warning("LEAGLE L2 kernel unavailable. Build csrc/leagle_l2/build.sh or disable VLLM_ASCEND_LEAGLE_L2.")
        return execution
    if any(_format_id(torch_npu, w) != _ND for pair in weights for w in pair.values()):
        return execution
    try:
        launch = ctypes.CDLL(str(_LIBRARY)).launch_leagle_l2
    except (OSError, AttributeError) as exc:
        _LOG.warning("Ignoring unavailable LEAGLE L2 build: %s", exc)
        return execution
    launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 5
    launch.restype = None
    batches = tuple(b for b in execution.batch_buckets if b in _ROWS)
    if not batches:
        return execution
    gen = torch.Generator(device="cpu").manual_seed(17)
    if head is None:
        return _prepare_local_attention(execution, weights, launch, torch_npu, profile, batches, gen)
    sizes = {k: w.nbytes for k, w in weights[0].items()}
    min_excess = _fixed_bytes(sizes, head) + _RESERVE - profile.l2_bytes
    projections = {
        k: _Projection(k, w, launch, torch_npu, profile, batches, min_excess=min_excess) for k, w in weights[0].items()
    }
    # CANN can choose different K orders as its tiling changes.
    batches = _validated_batches(projections, torch_npu, profile, batches, gen)
    if not batches:
        _LOG.info("LEAGLE L2 did not qualify any draft batch. Keeping native projections.")
        return execution
    if (
        pack_head
        and profile.pack_cached_weights
        and head.weight.dtype == torch.int8
        and head.weight.shape == _A3_CANDIDATE_SHAPE[::-1]
    ):
        # In the small-M CANN per-token path the vocabulary weights stream.
        # Keep the down projection and quantization scales in the cache budget.
        head = head._replace(cache_bytes=head.cache_bytes - head.weight.nbytes)
        _LOG.info("LEAGLE L2 uses the streaming W8A8 head budget")
    elif pack_head:
        packed = _pack_head(head, launch, torch_npu, profile, gen, batches)
        if packed is not None:
            projections["head"] = packed
            _LOG.info("LEAGLE packed BF16 scoring head enabled")
        else:
            _LOG.info("LEAGLE scoring head kept native after eligibility or accuracy check")
    _LOG.info(
        "LEAGLE L2 draft projections enabled on %s (%d Cube cores, %.1f MiB L2, %d steps, "
        "head input width %d, %s, batches=%s)",
        device_name,
        profile.cube_cores,
        profile.l2_bytes / _MIB,
        execution.tokens,
        head.weight.shape[0 if head.weight.dtype == torch.int8 else 1],
        str(head.weight.dtype).removeprefix("torch."),
        batches,
    )
    return _CaptureExecution(execution, projections, torch_npu, profile, head, batches)
