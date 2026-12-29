# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-token rotation contracts without importing the NPU plugin."""

import importlib.util
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(scope="module")
def rope():
    file = Path(__file__).resolve().parents[2] / "vllm_ascend/worker/v2/spec_decode/leagle_rope.py"
    spec = importlib.util.spec_from_file_location("leagle_rope", file)
    mod = importlib.util.module_from_spec(spec)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "vllm.logger", SimpleNamespace(logger=logging.getLogger(__name__)))
        spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    "name,arch,cores,expected",
    [
        ("Ascend910_9372", None, 40, 40),
        ("Ascend910B2", None, 48, 48),
        ("Ascend910B", None, 40, None),
        ("other", "dav_2201", 36, 36),
        ("Ascend910_9372", 3510, 40, None),
        ("Ascend910B1", 2201, 0, None),
    ],
)
def test_device_launch_limit(rope, name, arch, cores, expected):
    npu = SimpleNamespace(
        current_device=lambda: 0,
        get_device_name=lambda _: name,
        get_device_properties=lambda _: SimpleNamespace(npu_arch=arch, vector_core_num=cores),
    )
    assert rope._vector_cores(npu) == expected
    npu.is_bf16_supported = lambda: False
    assert rope._vector_cores(npu) is None


@pytest.mark.parametrize("batch,nq,nk,d", [(1, 32, 8, 128), (3, 13, 1, 64), (8, 16, 4, 256)])
def test_geometry_preserves_batch_pitch_and_rejects_unsafe_layouts(rope, batch, nq, nk, d):
    q = torch.empty(batch, nq, 1, d, dtype=torch.bfloat16)
    k = q.new_empty(batch, nk, 1, d)
    c = q.new_empty(batch, 7, d)[:, 4:5]
    s = q.new_empty(batch, 15, d)[:, 2:3]
    assert rope._geometry(q, k, c, s) == (batch, nq, nk, d, 7 * d, 15 * d)
    assert rope._geometry(q.float(), k, c, s) is None
    assert rope._geometry(q, k, c[..., ::2], s) is None
    assert rope._geometry(q, k, c, s[..., :-1]) is None
    assert rope._geometry(q, k, c, q.new_empty(batch, 1, d + 1)[..., 1:]) is None
    assert rope._geometry(q.expand(-1, -1, 2, -1), k, c, s) is None
    assert rope._geometry(q, k[..., : d // 2], c, s) is None
    assert rope.Rotate.__new__(rope.Rotate)(q, k, c, s) is None


def test_missing_library_preserves_native_path(rope, monkeypatch, tmp_path):
    monkeypatch.setattr(rope, "_LIBRARY", tmp_path / "absent.so")
    m = SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace(qk_rope_impl=None))])
    rope.install_rope(m, batch_buckets=(1,), steps=7)
    assert m.layers[0].self_attn.qk_rope_impl is None


@pytest.mark.parametrize("enabled", [True, False])
def test_recapture_drops_stale_rotation_but_leaves_other_hooks(rope, monkeypatch, tmp_path, enabled):
    monkeypatch.setattr(rope, "_LIBRARY", tmp_path / "absent.so")
    old = rope.Rotate.__new__(rope.Rotate)
    other = object()
    layers = [SimpleNamespace(self_attn=SimpleNamespace(qk_rope_impl=hook)) for hook in (old, other)]
    rope.install_rope(SimpleNamespace(layers=layers), batch_buckets=(1,), steps=7, enabled=enabled)
    assert layers[0].self_attn.qk_rope_impl is None
    assert layers[1].self_attn.qk_rope_impl is other


def test_preflight_filters_each_capture_shape_and_pitch(rope, monkeypatch, tmp_path):
    probes = []

    class Probe(rope.Rotate):
        def __init__(self, *args):
            self.validated = None

        def __call__(self, q, k, cos, sin):
            probes.append(rope._geometry(q, k, cos, sin))
            if q.size(0) == 2:
                raise RuntimeError("unsupported bucket")
            if q.size(0) == 4:
                return q, k  # Wrong rotation must fail numerical validation.
            return tuple(x * cos[:, None] + torch.cat((-x[..., 32:], x[..., :32]), -1) * sin[:, None] for x in (q, k))

    library = tmp_path / "rope.so"
    library.touch()
    monkeypatch.setattr(rope, "_LIBRARY", library)
    monkeypatch.setattr(rope, "Rotate", Probe)
    monkeypatch.setattr(rope, "_vector_cores", lambda _: 1)
    monkeypatch.setattr(torch, "npu", object(), raising=False)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    device = torch.device("cpu")
    layers = [
        SimpleNamespace(
            self_attn=SimpleNamespace(
                qk_rope_impl=None,
                q_proj=SimpleNamespace(weight=torch.empty(0)),
                num_heads=12,
                num_kv_heads=3,
                head_dim=64,
            )
        )
        for _ in range(2)
    ]
    model = SimpleNamespace(layers=layers)
    batches = (1, 2, 4, 5)
    rope.install_rope(model, batch_buckets=batches, steps=9)
    hook = layers[0].self_attn.qk_rope_impl
    assert hook is layers[1].self_attn.qk_rope_impl
    assert probes == [(b, 12, 3, 64, 576, 576) for b in batches]
    assert [hook._supports(device, sizes) for sizes in probes] == [True, False, False, True]
    assert hook._supports(device, (1, 12, 3, 64, 64, 64))
    assert not hook._supports(device, (5, 12, 3, 64, 576, 64))
    assert not hook._supports(device, (5, 12, 1, 64, 576, 576))
    assert not hook._supports(device, (3, 12, 3, 64, 576, 576))
    rope.install_rope(model, batch_buckets=(1,), steps=2**30)
    assert all(layer.self_attn.qk_rope_impl is None for layer in layers)
