# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional single-token NeoX rotation. The existing Q and K norms are unchanged."""

import ctypes
from pathlib import Path

import regex as re
import torch
from vllm.logger import logger

_LIBRARY = Path(__file__).with_name("libleagle_rope.so")
_INT_MAX = 2**31 - 1
# Bound the temporary BF16 inputs even for unusually long draft rollouts.
_MAX_PROBE_BYTES = 16 * 1024**2


def _vector_cores(npu):
    try:
        device = npu.current_device()
        props = npu.get_device_properties(device)
        cores = getattr(props, "vector_core_num", 0)
        if type(cores) is not int or cores < 1:
            return None
        if hasattr(npu, "is_bf16_supported") and not npu.is_bf16_supported():
            return None
        for key in ("npu_arch", "arch", "architecture"):
            arch = getattr(props, key, None)
            if arch is not None and str(arch).strip():
                return cores if str(arch).strip().lower().replace("_", "-") in ("2201", "dav-2201") else None
        name = npu.get_device_name(device).strip()
        return cores if re.fullmatch(r"Ascend\s*910(?:B[1-9]\d*[A-Z]?(?:-\d+)?|_93\d{2})", name, re.I) else None
    except (AttributeError, RuntimeError, ValueError, TypeError):
        return None


def _geometry(q, k, cos, sin):
    if q.ndim != 4 or k.ndim != 4:
        return None
    b, nq, tokens, d = q.shape
    nk = k.shape[1]
    if (
        tokens != 1
        or b < 1
        or min(nq, nk) < 1
        or b * (nq + nk) > _INT_MAX // 2
        or not 32 <= d <= 256
        or d % 32
        or k.shape != (b, nk, 1, d)
        or not q.is_contiguous()
        or not k.is_contiguous()
    ):
        return None
    for t in (q, k, cos, sin):
        if t.device != q.device or t.dtype != torch.bfloat16 or t.storage_offset() % 16:
            return None
    for t in (cos, sin):
        if t.shape != (b, 1, d) or t.stride(-1) != 1 or not 0 <= t.stride(0) <= _INT_MAX or t.stride(0) % 16:
            return None
    return b, nq, nk, d, cos.stride(0), sin.stride(0)


class Rotate:
    def __init__(self, library, ops, cores):
        self.lib = ctypes.CDLL(str(library))
        self.launch = self.lib.launch_leagle_qk_rope
        self.launch.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 7
        self.launch.restype = None
        self.lib.leagle_rope_heads_per_tile.restype = ctypes.c_int
        self.tile = self.lib.leagle_rope_heads_per_tile()
        if not 1 <= self.tile <= 16:
            raise ValueError("Unexpected LEAGLE RoPE tile")
        self.ops = ops
        self.cores = cores
        self.validated = None

    def _supports(self, device, sizes):
        # Raw launches during preflight have no filter. Installed hooks only
        # accept validated local heads and row pitches. A single row never
        # uses the batch stride, which PyTorch can canonicalize on singleton axes.
        if self.validated is None:
            return True
        b, nq, nk, d, c_stride, s_stride = sizes
        pitch = self.validated.get((device, b, nq, nk, d))
        return pitch is not None and (b == 1 or c_stride == s_stride == pitch)

    def __call__(self, q, k, cos, sin):
        if torch.is_grad_enabled() or q.device.type != "npu":
            return None
        sizes = _geometry(q, k, cos, sin)
        if sizes is None or not self._supports(q.device, sizes) or torch.npu.current_device() != q.device.index:
            return None
        # torch_npu exposes NCHW/ND as names or numeric ids.
        if any(self.ops.get_npu_format(t) not in ("NCHW", "ND", 0, 2) for t in (q, k, cos, sin)):
            return None
        b, nq, nk, *_ = sizes
        tiles = b * ((nq + self.tile - 1) // self.tile + (nk + self.tile - 1) // self.tile)
        yq, yk = torch.empty_like(q), torch.empty_like(k)
        self.launch(
            torch.npu.current_stream().npu_stream,
            q.data_ptr(),
            k.data_ptr(),
            cos.data_ptr(),
            sin.data_ptr(),
            yq.data_ptr(),
            yk.data_ptr(),
            *sizes,
            min(tiles, self.cores),
        )
        return yq, yk


@torch.inference_mode()
def install_rope(model, *, batch_buckets, steps, enabled=True):
    # The same worker can profile, drop a manager and capture again. Clear
    # only our own hooks, including when a library or device is no longer available.
    for layer in model.layers:
        attn = layer.self_attn
        if isinstance(getattr(attn, "qk_rope_impl", None), Rotate):
            attn.qk_rope_impl = None
    if not enabled:
        return
    if not _LIBRARY.is_file():
        logger.warning("LEAGLE RoPE library missing. Keeping native RoPE.")
        return
    import torch_npu

    cores = _vector_cores(torch.npu)
    if cores is None:
        return
    try:
        rotate = Rotate(_LIBRARY, torch_npu, cores)
    except (AttributeError, OSError, ValueError):
        logger.warning("Incompatible LEAGLE RoPE build. Keeping native RoPE.")
        return
    gen = torch.Generator(device="cpu").manual_seed(27)
    checked = {}
    for layer in model.layers:
        a = layer.self_attn
        if not hasattr(a, "qk_rope_impl") or a.qk_rope_impl is not None:
            continue
        device = a.q_proj.weight.device
        for batch in batch_buckets:
            shape = device, batch, a.num_heads, a.num_kv_heads, a.head_dim
            if shape not in checked:
                try:
                    checked[shape] = _matches(rotate, gen, *shape, steps)
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    logger.warning("LEAGLE RoPE preflight failed on %s (%s)", shape, exc)
                    checked[shape] = False
            if checked[shape]:
                a.qk_rope_impl = rotate
    rotate.validated = {shape: shape[-1] * steps for shape, ok in checked.items() if ok}
    logger.info("LEAGLE fused Q/K RoPE validation by head shape: %s (steps=%d)", checked, steps)


def _matches(rotate, gen, device, batch, nq, nk, d, steps):
    def sample(n):
        return torch.randn((batch, n, 1, d), generator=gen, dtype=torch.bfloat16).to(device)

    if not 32 <= d <= 256 or d % 32 or min(batch, nq, nk, steps) < 1:
        return False
    if 2 * batch * (nq + nk + 2 * steps) * d > _MAX_PROBE_BYTES:
        return False
    q, k = sample(nq), sample(nk)
    # Match the strided [batch, 1, d] slices used by propose_cached().
    cos, sin = sample(steps)[:, -1], sample(steps)[:, -1]
    pair = rotate(q, k, cos, sin)
    if pair is None:
        return False
    for x, y in zip((q, k), pair):
        lo, hi = x.chunk(2, -1)
        expected = x * cos[:, None] + torch.cat((-hi, lo), -1) * sin[:, None]
        if not torch.equal(expected, y):
            return False
    return True
