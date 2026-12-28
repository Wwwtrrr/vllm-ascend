# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional weight placement for the single-device LEAGLE draft graph.

The cache hint applies to the weight operand only. Never change F.linear
globally. The mode is local to the capture thread and inactive on replay.
"""

import ctypes
import logging
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

_LOG = logging.getLogger(__name__)
_LIBRARY = Path(__file__).with_name("libleagle_l2.so")
_MIB = 1 << 20
_A3_L2_BYTES = 192 * _MIB
_RESERVE = 8 * _MIB
_ROWS = (1, 2, 4, 8)
_STEPS = 15
_R320_STEPS = (7, 15)
_R320_RANK = 320
_A3_CORES = 20
_HEAD = (2560, 151936)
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
    if name.startswith("Ascend910_93") and cores == _A3_CORES:
        return _DeviceProfile(cores, _A3_L2_BYTES, True)
    l2_bytes = getattr(properties, "L2_cache_size", 0)
    if name.startswith("Ascend910B") and cores > 0 and l2_bytes > _RESERVE:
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


def _eligible_head(state):
    model = state.model
    if (
        model.tp.size != 1
        or len(model.layers) != 1
        or model.attention_depth != 1
        or model.layers[0].ffn_loops != 1
        or not state.options.reuse_context_kv
        or not state.options.static_draft_kv
        or not state.options.fused_projections
        or model.layers[0].self_attn._qkv_bias is not None
    ):
        return None

    down = bf16_up = None
    if model.candidate_head_enabled:
        candidate = model.candidate_head
        if candidate is None or model.candidate_rerank or state.tokens not in _R320_STEPS:
            return None
        quantized_head = candidate.quantized_up
        if quantized_head is None and candidate.up_proj is not None:
            bf16_up = candidate.up_proj.weight
        expected_shape = (_R320_RANK, model.draft_vocab_size)
        down = candidate.down_proj.weight
        if down.shape != (_R320_RANK, _HEAD[0]) or down.dtype != torch.bfloat16:
            return None
    else:
        if state.tokens != _STEPS:
            return None
        quantized_head = model.quantized_lm_head
        expected_shape = _HEAD

    if quantized_head is not None:
        weight = quantized_head.weight_int8
        if weight.shape != expected_shape or weight.dtype != torch.int8:
            return None
        format_id = _NZ
        cache_bytes = quantized_head.weight_scale.nbytes
    else:
        if bf16_up is None or bf16_up.shape != expected_shape[::-1] or bf16_up.dtype != torch.bfloat16:
            return None
        weight = bf16_up
        format_id = _ND
        cache_bytes = 0

    if weight.device.type != "npu":
        return None
    if down is not None:
        if down.device != weight.device:
            return None
        # Both compact scoring weights can compete for L2 with the decoder.
        cache_bytes += weight.nbytes + down.nbytes
    weights = _weights(model.layers[0], model)
    if all(
        w is not None
        and w.shape == _SHAPES[name]
        and w.device == weight.device
        and w.dtype == torch.bfloat16
        and w.is_contiguous()
        and w.storage_offset() == 0
        for name, w in weights.items()
    ):
        return _HeadProfile(weight, format_id, cache_bytes)
    return None


class _Projection:
    """Hold weights and the index tensors for as long as their captured graphs live."""

    def __init__(self, name, weight, launch, ops, profile):
        self.original = weight
        self.launch = launch
        self.packed = ops.npu_format_cast(weight.detach(), _NZ) if profile.pack_cached_weights else weight
        self.bypass = None
        self.indices = {}
        self.workers = profile.cube_cores
        if name in _ATTENTION_PROJECTIONS:
            self.bypass = self.packed if profile.pack_cached_weights else ops.npu_format_cast(weight.detach(), _NZ)
        if name in _ORDERED:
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
            for rows in _ROWS:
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
    def __init__(self, projections, extra, batch, ops):
        stream = (*_ATTENTION_PROJECTIONS, extra)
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


class _CaptureExecution:
    def __init__(self, execution, projections, ops, profile, head):
        self.execution = execution
        self.projections = projections
        self.ops = ops
        self.profile = profile
        self.streamable = {name for name in _ORDERED if projections[name].bypass is not None}
        self.kv_bytes_per_token = sum(
            t.shape[1] * t.shape[-1] * t.element_size() for pair in execution.prefix_kv for t in pair
        )
        self.bytes = {key: p.packed.nbytes for key, p in projections.items()}
        self.fixed_bytes = sum(self.bytes[k] for k in ("input", "gate", "down")) + head.cache_bytes

    def __getattr__(self, key):
        return getattr(self.execution, key)

    def rollout_forward(self, batch, capacity):
        state = self.execution
        if batch not in _ROWS or torch.is_grad_enabled():
            return state.rollout_forward(batch, capacity)
        size = self.fixed_bytes + self.kv_bytes_per_token * batch * (capacity + state.tokens)
        extra = _stream_extra(size, self.bytes["down"], self.bytes["gate"], self.profile, self.streamable)
        with _DraftLinears(self.projections, extra, batch, self.ops):
            return state.rollout_forward(batch, capacity)


@torch.inference_mode()
def maybe_enable_l2(execution):
    """Build the opt-in profile before capture and preserve native fallback."""
    head = _eligible_head(execution)
    if head is None:
        _LOG.info("LEAGLE L2 uses native projections for this draft configuration")
        return execution
    import torch_npu

    model = execution.model
    device = head.weight.device
    if torch.npu.current_device() != device.index or _format_id(torch_npu, head.weight) != head.format_id:
        _LOG.info("LEAGLE L2 uses native projections when the active device or scoring head layout differs")
        return execution
    device_name = torch.npu.get_device_name(device)
    profile = _device_profile(device_name, torch.npu.get_device_properties(device))
    if profile is None:
        _LOG.warning("LEAGLE L2 has no compatible device profile for %s. Keeping native projections.", device_name)
        return execution
    if not _LIBRARY.is_file():
        _LOG.warning("LEAGLE L2 kernel unavailable. Build csrc/leagle_l2/build.sh or disable VLLM_ASCEND_LEAGLE_L2.")
        return execution
    weights = _weights(model.layers[0], model)
    if any(_format_id(torch_npu, w) != _ND for w in weights.values()):
        return execution
    try:
        launch = ctypes.CDLL(str(_LIBRARY)).launch_leagle_l2
    except (OSError, AttributeError) as exc:
        _LOG.warning("Ignoring unavailable LEAGLE L2 build: %s", exc)
        return execution
    launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 5
    launch.restype = None
    projections = {k: _Projection(k, w, launch, torch_npu, profile) for k, w in weights.items()}
    # CANN can choose different K orders as its tiling changes. Check the
    # actual weight copies against the installed runtime once before capture.
    # The private generator leaves serving's RNG state untouched.
    gen = torch.Generator(device="cpu").manual_seed(17)
    for key, proj in projections.items():
        if profile.pack_cached_weights and _format_id(torch_npu, proj.packed) != _NZ:
            return execution
        if proj.bypass is not None and _format_id(torch_npu, proj.bypass) != _NZ:
            proj.bypass = None
            proj.indices.clear()
        if proj.bypass is None and (key in _ATTENTION_PROJECTIONS or (profile.pack_cached_weights and key in _ORDERED)):
            return execution
        if proj.bypass is None and not profile.pack_cached_weights:
            continue
        for rows in _ROWS:
            x = torch.randn((rows, 1, proj.original.shape[1]), dtype=torch.bfloat16, generator=gen, device="cpu").to(
                device
            )
            ref = F.linear(x, proj.original)
            if profile.pack_cached_weights and not torch.equal(proj.run(x, False), ref):
                _LOG.warning("LEAGLE L2 preflight failed for %s with %d rows. Keeping native projections.", key, rows)
                return execution
            if proj.bypass is not None and not torch.equal(proj.run(x, True), ref):
                if key in _ATTENTION_PROJECTIONS or profile.pack_cached_weights:
                    _LOG.warning(
                        "LEAGLE L2 preflight failed for %s with %d rows. Keeping native projections.", key, rows
                    )
                    return execution
                _LOG.info("LEAGLE L2 keeps native %s projection on %s after the preflight", key, device_name)
                proj.bypass = None
                proj.indices.clear()
                break
    _LOG.info(
        "LEAGLE L2 draft projections enabled on %s (%d Cube cores, %.1f MiB L2, %d steps, head input width %d, %s)",
        device_name,
        profile.cube_cores,
        profile.l2_bytes / _MIB,
        execution.tokens,
        head.weight.shape[0 if head.weight.dtype == torch.int8 else 1],
        str(head.weight.dtype).removeprefix("torch."),
    )
    return _CaptureExecution(execution, projections, torch_npu, profile, head)
