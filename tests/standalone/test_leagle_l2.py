# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU coverage for placement, reduction order and fallback without importing the plugin."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


@pytest.fixture(scope="module")
def policy():
    file = Path(__file__).resolve().parents[2] / "vllm_ascend/worker/v2/spec_decode/leagle_l2.py"
    spec = importlib.util.spec_from_file_location("draft_l2", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("extra", "expected"),
    [(0, None), (2, None), (3, "down"), (47, "down"), (48, "gate"), (95, "gate"), (96, None)],
)
def test_only_stream_an_extra_weight_when_it_frees_enough_space(policy, extra, expected):
    mib = 1024**2
    # 184 MiB plus an 8 MiB reserve. Streaming down frees 47.5 MiB.
    profile = policy._DeviceProfile(20, 192 * mib, True)
    assert policy._stream_extra((184 + extra) * mib, 95 * mib // 2, 95 * mib, profile, {"down", "gate"}) == expected


@pytest.mark.parametrize(
    ("name", "cores", "cache_mib", "expected"),
    [
        ("Ascend910B3", 20, 96, (20, 96, False)),
        ("Ascend910B2", 24, 128, (24, 128, False)),
        ("Ascend910_9372", 20, 0, (20, 192, True)),
        ("Ascend910_9372", 24, 192, None),
        ("Ascend910B3", 0, 96, None),
        ("Ascend910B3", 20, 0, None),
        ("Ascend950", 20, 192, None),
    ],
)
def test_device_profile_uses_reported_a2_properties(policy, name, cores, cache_mib, expected):
    mib = 1024**2
    props = SimpleNamespace(cube_core_num=cores, L2_cache_size=cache_mib * mib)
    profile = policy._device_profile(name, props)
    if expected is None:
        assert profile is None
    else:
        assert (profile.cube_cores, profile.l2_bytes // mib, profile.pack_cached_weights) == expected


@pytest.mark.parametrize(
    "arch,name,cores,cache,expected",
    [
        ("dav_2201", "other", 22, 160, (22, 160, False)),
        (2201, "Ascend910_9372", 24, 192, (24, 192, False)),
        ("dav-2201", "Ascend910_9372", 20, 128, (20, 128, False)),
        ("dav-2201", "other", 16, 0, None),
        ("dav-2201", "other", None, 192, None),
        ("unsupported", "Ascend910_9372", 20, 192, None),
    ],
)
def test_device_profile_checks_arch_before_name(policy, arch, name, cores, cache, expected):
    props = SimpleNamespace(npu_arch=arch, cube_core_num=cores, L2_cache_size=cache * policy._MIB)
    profile = policy._device_profile(name, props)
    if expected is None:
        assert profile is None
    else:
        assert (profile.cube_cores, profile.l2_bytes // policy._MIB, profile.pack_cached_weights) == expected


def test_a2_cache_policy_only_streams_validated_projections(policy):
    mib = 1024**2
    a2 = policy._DeviceProfile(24, 128 * mib, False)
    a3 = policy._DeviceProfile(20, 192 * mib, True)
    down_bytes, gate_bytes = 95 * mib // 2, 95 * mib
    assert policy._stream_extra(160 * mib, down_bytes, gate_bytes, a2, {"down", "gate"}) == "down"
    assert policy._stream_extra(160 * mib, down_bytes, gate_bytes, a2, {"gate"}) == "gate"
    assert policy._stream_extra(160 * mib, down_bytes, gate_bytes, a2, set()) is None
    assert policy._stream_extra(160 * mib, down_bytes, gate_bytes, a3, {"down", "gate"}) is None


def test_a2_keeps_native_weights_when_core_count_cannot_fit_reordered_mlp(policy):
    profile = policy._DeviceProfile(8, 96 * 1024**2, False)
    weight = torch.empty(policy._SHAPES["down"], dtype=torch.bfloat16, device="meta")
    projection = policy._Projection("down", weight, None, None, profile)
    assert projection.packed is weight
    assert projection.bypass is None
    assert not projection.indices


@pytest.mark.parametrize(("workers", "groups"), [(19, 10), (20, 19)])
def test_rotation_keeps_weight_and_input_paired(policy, workers, groups):
    order = policy._order(workers, groups)
    assert order[0].tolist() == list(range(groups))
    assert order[1].tolist() == list(reversed(range(groups)))
    assert order[2, 0] == 1
    if workers % 2:
        assert torch.equal(order[-1], order[0])
    x = torch.arange(4 * groups * 2).reshape(4, groups, 2).float()
    w = torch.arange(workers * groups * 2).reshape(workers, groups, 2).float()
    for weight, perm in zip(w, order):
        assert torch.equal((x * weight).sum((1, 2)), (x[:, perm] * weight[perm]).sum((1, 2)))


def test_eager_and_unsupported_buckets_keep_reference(policy):
    state = SimpleNamespace(
        model=SimpleNamespace(quantized_lm_head=None, tp=SimpleNamespace(size=1)),
        rollout_forward=lambda b, c: (b, c),
    )
    runner = policy._CaptureExecution.__new__(policy._CaptureExecution)
    runner.execution = state
    assert runner.rollout_forward(1, 4096) == (1, 4096)
    with torch.inference_mode():
        assert runner.rollout_forward(0, 256) == (0, 256)
        assert runner.rollout_forward(9, 256) == (9, 256)


def test_tensor_parallel_falls_back_before_loading_kernel(policy):
    state = SimpleNamespace(model=SimpleNamespace(tp=SimpleNamespace(size=2), quantized_lm_head=None))
    assert policy.maybe_enable_l2(state) is state


def _draft_state(policy, rank, steps, *, rerank=False, quantized=True, vocab=151936):
    device = SimpleNamespace(type="npu", index=0)

    def weight(shape, dtype):
        tensor = torch.empty(shape, dtype=dtype, device="meta")
        return SimpleNamespace(
            shape=tensor.shape,
            dtype=dtype,
            nbytes=tensor.nbytes,
            device=device,
            is_contiguous=lambda: True,
            storage_offset=lambda: 0,
        )

    weights = {name: weight(shape, torch.bfloat16) for name, shape in policy._SHAPES.items()}
    head = SimpleNamespace(
        weight_int8=weight((rank or 2560, vocab), torch.int8),
        weight_scale=weight((vocab,), torch.float32),
    )
    candidate = (
        SimpleNamespace(
            quantized_up=head if quantized else None,
            up_proj=None if quantized else SimpleNamespace(weight=weight((vocab, rank), torch.bfloat16)),
            down_proj=SimpleNamespace(weight=weight((rank, 2560), torch.bfloat16)),
        )
        if rank
        else None
    )
    layer = SimpleNamespace(
        ffn_loops=1,
        self_attn=SimpleNamespace(
            _qkv_bias=None,
            _qkv_weight=weights["qkv"],
            o_proj=SimpleNamespace(weight=weights["out"]),
        ),
        _gate_up_weight=weights["gate"],
        mlp=SimpleNamespace(down_proj=SimpleNamespace(weight=weights["down"])),
    )
    model = SimpleNamespace(
        tp=SimpleNamespace(size=1),
        attention_depth=1,
        input_fc=SimpleNamespace(weight=weights["input"]),
        layers=[layer],
        candidate_head_enabled=rank is not None,
        candidate_rerank=rerank,
        candidate_head=candidate,
        draft_vocab_size=vocab,
        quantized_lm_head=head if rank is None and quantized else None,
    )
    options = SimpleNamespace(reuse_context_kv=True, static_draft_kv=True, fused_projections=True)
    return SimpleNamespace(model=model, options=options, tokens=steps, prefix_kv=()), head


@pytest.mark.parametrize(
    "rank,steps,rerank,quantized,vocab,expected",
    [
        (320, 7, False, True, 151936, True),
        (320, 15, False, True, 151936, True),
        (320, 7, False, True, 32768, True),
        (320, 6, False, True, 151936, False),
        (320, 7, True, True, 151936, False),
        (320, 7, False, False, 151936, True),
        (320, 15, False, False, 32768, True),
        (320, 7, True, False, 151936, False),
        (640, 7, False, True, 151936, False),
        (640, 7, False, False, 151936, False),
        (None, 15, False, True, 151936, True),
        (None, 7, False, True, 151936, False),
        (None, 15, False, False, 151936, False),
    ],
)
def test_l2_selects_the_live_scoring_weight(policy, rank, steps, rerank, quantized, vocab, expected):
    state, head = _draft_state(policy, rank, steps, rerank=rerank, quantized=quantized, vocab=vocab)
    selected = policy._eligible_head(state)
    if not expected:
        assert selected is None
    elif quantized:
        assert selected.weight is head.weight_int8
        assert selected.format_id == policy._NZ
    else:
        assert selected.weight is state.model.candidate_head.up_proj.weight
        assert selected.format_id == policy._ND


@pytest.mark.parametrize("quantized", [True, False])
def test_r320_budget_reserves_both_head_weights(policy, quantized):
    profile = policy._DeviceProfile(20, 192 * policy._MIB, True)
    state, head = _draft_state(policy, 320, 7, quantized=quantized)
    weights = policy._weights(state.model.layers[0], state.model)
    projections = {name: SimpleNamespace(packed=w, bypass=w) for name, w in weights.items()}
    rollout = policy._CaptureExecution(state, projections, None, profile, policy._eligible_head(state))
    decoder_bytes = sum(weights[k].nbytes for k in ("input", "gate", "down"))
    candidate = state.model.candidate_head
    up_bytes = head.weight_int8.nbytes + head.weight_scale.nbytes if quantized else candidate.up_proj.weight.nbytes
    assert rollout.fixed_bytes == decoder_bytes + candidate.down_proj.weight.nbytes + up_bytes


@pytest.mark.parametrize(
    "batch,capacity,expected",
    [(1, 256, (None, True)), (4, 512, ("gate", False)), (4, 2048, ("down", True)), (8, 2048, ("gate", True))],
)
def test_packed_scoring_weight_accounted_once(policy, batch, capacity, expected):
    profile = policy._DeviceProfile(20, 192 * policy._MIB, True)
    state, _ = _draft_state(policy, 320, 7, quantized=False)
    head = policy._eligible_head(state)
    weights = policy._weights(state.model.layers[0], state.model)
    weights["head"] = head.weight
    projections = {name: SimpleNamespace(packed=w, bypass=w) for name, w in weights.items()}
    runner = policy._CaptureExecution(state, projections, None, profile, head)
    runner.kv_bytes_per_token = 2 * 8 * 128 * 2
    assert runner._placement(batch, capacity) == expected
    # A long prefix must not affect the next short request.
    assert runner._placement(1, 256) == (None, True)


def test_pack_head_skips_unsupported_geometry_and_a2(policy):
    a2 = policy._DeviceProfile(24, 128 * policy._MIB, False)
    a3 = policy._DeviceProfile(20, 192 * policy._MIB, True)
    for profile, vocab, quantized in [(a2, 151936, False), (a3, 32767, False), (a3, 151936, True)]:
        state, _ = _draft_state(policy, 320, 7, quantized=quantized, vocab=vocab)
        assert policy._pack_head(policy._eligible_head(state), None, None, profile, None) is None


@pytest.mark.parametrize(
    ("quantized", "head_layout", "dense_layout", "eligible"),
    [
        (False, 2, 2, True),
        (True, 29, 2, True),
        (False, "ND", "ND", True),
        (True, "FRACTAL_NZ", "ND", True),
        (False, 29, 2, False),
        (True, 29, 0, False),
    ],
)
def test_r320_layout_reaches_kernel_load(
    policy, monkeypatch, tmp_path, caplog, quantized, head_layout, dense_layout, eligible
):
    state, _ = _draft_state(policy, 320, 7, quantized=quantized)
    head_weight = policy._eligible_head(state).weight
    ops = SimpleNamespace(get_npu_format=lambda w: head_layout if w is head_weight else dense_layout)
    monkeypatch.setitem(sys.modules, "torch_npu", ops)
    npu = SimpleNamespace(
        current_device=lambda: 0,
        get_device_name=lambda _: "Ascend910B3",
        get_device_properties=lambda _: SimpleNamespace(cube_core_num=20, L2_cache_size=96 * policy._MIB),
    )
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    library = tmp_path / "libleagle_l2.so"
    library.touch()
    monkeypatch.setattr(policy, "_LIBRARY", library)

    def unavailable_library(path):
        raise OSError("mock L2 load failure")

    monkeypatch.setattr(policy.ctypes, "CDLL", unavailable_library)
    assert policy.maybe_enable_l2(state) is state
    assert ("mock L2 load failure" in caplog.text) == eligible


@pytest.mark.parametrize(("layout", "eligible"), [(0, True), (2, True), (29, False)])
def test_mode_streams_only_dense_activations(policy, monkeypatch, layout, eligible):
    x = torch.ones(1, 4, dtype=torch.bfloat16)
    w = torch.zeros(2, 4, dtype=torch.bfloat16)
    streamed = torch.ones(1, 2, dtype=torch.bfloat16)

    def run_activation(activation, bypass):
        assert activation is x and bypass
        return streamed

    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: x.device.index), raising=False)
    ops = SimpleNamespace(get_npu_format=lambda _: layout)
    projection = SimpleNamespace(original=w, packed=w, run=run_activation)
    with policy._DraftLinears({"out": projection}, None, 1, ops):
        output = F.linear(x, w)
    assert torch.equal(output, streamed if eligible else torch.zeros_like(streamed))


def test_mode_leaves_unrelated_and_biased_projections_alone(policy):
    def reject(*args):
        pytest.fail("Unrelated or biased operations must never reach the custom kernel")

    x = torch.randn(3, 4)
    w = torch.randn(5, 4)
    bias = torch.randn(5)
    ref = F.linear(x, w, bias)
    projection = SimpleNamespace(original=w, packed=w, run=reject)
    with policy._DraftLinears({"out": projection}, None, 3, None):
        assert torch.equal(F.linear(x, w, bias), ref)
        assert torch.equal(F.linear(x, w.clone()), x @ w.t())


@pytest.mark.parametrize(
    "local,rank,width,expected",
    [
        (19008, 320, 2560, True),
        (32768, 192, 1536, True),
        (8192, 128, 512, True),
        (4097, 64, 256, False),
        (4096, 65, 256, False),
    ],
)
def test_native_head_uses_local_padded_weight_and_actual_rank(policy, local, rank, width, expected):
    class Weight:
        def __init__(self, rows, cols):
            self.shape = (rows, cols)
            self.ndim = 2
            self.device = SimpleNamespace(type="npu", index=1)
            self.dtype = torch.bfloat16

        def size(self, dim):
            return self.shape[dim]

        def is_contiguous(self):
            return True

        def storage_offset(self):
            return 0

    head = SimpleNamespace(
        quantized_up=None,
        up_proj=SimpleNamespace(weight=Weight(local, rank), bias=None),
        down_proj=SimpleNamespace(weight=Weight(rank, width)),
    )
    model = SimpleNamespace(
        candidate_head_enabled=True,
        candidate_rerank=False,
        candidate_head=head,
        local_vocab_size=local,
        input_fc=SimpleNamespace(out_features=width),
    )
    assert (policy._local_bf16_head(model) is head.up_proj.weight) == expected
    model.local_vocab_size += 1
    assert policy._local_bf16_head(model) is None
    model.local_vocab_size = local
    head.up_proj.bias = True
    assert policy._local_bf16_head(model) is None


def test_native_head_requires_repeatable_replay_margin(policy):
    assert policy._stable_replay_win([100] * 6, [85] * 5 + [101])
    assert not policy._stable_replay_win([100] * 6, [86] * 6)
    assert not policy._stable_replay_win([100] * 6, [50] * 4 + [110] * 2)
    assert not policy._stable_replay_win([100] * 6, [0] * 6)


def test_unselected_batch_uses_original_projection(policy):
    original = SimpleNamespace(rollout_forward=lambda b, c: (b, c))
    runner = policy._HeadExecution(original, None, None, (3, 5))
    assert runner.rollout_forward(3, 200) == (3, 200)
    with torch.inference_mode():
        assert runner.rollout_forward(4, 200) == (4, 200)
