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
    runner.l2_batches = (1, 3)
    assert runner.rollout_forward(1, 4096) == (1, 4096)
    with torch.inference_mode():
        assert runner.rollout_forward(0, 256) == (0, 256)
        assert runner.rollout_forward(2, 256) == (2, 256)
        assert runner.rollout_forward(9, 256) == (9, 256)


def test_incomplete_tensor_parallel_state_falls_back_before_loading_kernel(policy):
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
            up_proj=None if quantized else SimpleNamespace(weight=weight((vocab, rank), torch.bfloat16), bias=None),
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
        local_vocab_size=vocab,
        lm_head=None if quantized else SimpleNamespace(weight=weight((vocab, 2560), torch.bfloat16), bias=None),
        quantized_lm_head=head if rank is None and quantized else None,
    )
    options = SimpleNamespace(reuse_context_kv=True, static_draft_kv=True, fused_projections=True)
    return SimpleNamespace(model=model, options=options, tokens=steps, prefix_kv=(), batch_buckets=(1, 2, 3)), head


def _local_draft(policy, tp=2, heads=8, kv_heads=1, dim=256):
    state, _ = _draft_state(policy, None, 15, vocab=248320)
    model = state.model
    model.tp = SimpleNamespace(size=tp, rank=tp - 1)
    model.input_fc.out_features = 2048
    model.input_fc.weight.shape = (2048, 4096)
    attn = model.layers[0].self_attn
    attn.num_heads, attn.num_kv_heads, attn.head_dim = heads, kv_heads, dim
    attn._qkv_weight.shape = ((heads + 2 * kv_heads) * dim, 2048)
    attn.o_proj.weight.shape = (2048, heads * dim)
    attn.o_proj.bias = None
    return state, attn


@pytest.mark.parametrize(
    "tp,heads,kv_heads,dim",
    [(1, 16, 2, 256), (2, 8, 1, 256), (4, 4, 1, 256), (2, 8, 4, 128)],
)
def test_attention_uses_local_qkv_and_replicated_kv_shapes(policy, tp, heads, kv_heads, dim):
    state, attn = _local_draft(policy, tp, heads, kv_heads, dim)
    assert policy._eligible_head(state) is None
    weights = policy._local_attention_weights(state)
    assert len(weights) == 1
    assert weights[0]["qkv"] is attn._qkv_weight
    assert weights[0]["out"] is attn.o_proj.weight
    attn._qkv_weight.shape = ((heads + 2 * kv_heads) * dim * 2, 2048)
    assert not policy._local_attention_weights(state)


def test_local_attention_rejects_unsafe_or_unfused_shards(policy):
    state, _ = _local_draft(policy, heads=3, dim=128)  # out K has an incomplete tile
    assert not policy._local_attention_weights(state)
    state, attn = _local_draft(policy)
    state.options.fused_projections = False
    assert not policy._local_attention_weights(state)
    state.options.fused_projections = True
    attn.o_proj.bias = object()
    assert not policy._local_attention_weights(state)
    attn.o_proj.bias = None
    attn._qkv_weight.dtype = torch.float16
    assert not policy._local_attention_weights(state)
    attn._qkv_weight.dtype = torch.bfloat16
    attn.o_proj.weight.device = SimpleNamespace(type="npu", index=1)
    assert not policy._local_attention_weights(state)


def test_local_streaming_intersects_layer_checks_and_preserves_collectives(policy, monkeypatch):
    # Exercise the real mode with CPU stand-ins for two physical rank-local layers.
    weights = tuple({key: torch.eye(4, dtype=torch.bfloat16) for key in ("qkv", "out")} for _ in range(2))
    trace = []

    def run(proj, x, bypass):
        assert bypass and not proj.indices
        trace.append("linear")
        y = F.linear(x, proj.original)
        return y + 1 if proj.original is weights[1]["out"] and x.shape[0] == 2 else y

    def rollout(batch, capacity):
        x = torch.ones((batch, 1, 4), dtype=torch.bfloat16)
        for pair in weights:
            x = F.linear(x, pair["qkv"])
            x = F.linear(x, pair["out"])
            trace.append("sum")
            x = x * 2
        return x

    monkeypatch.setattr(policy._Projection, "run", run)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: None), raising=False)
    ops = SimpleNamespace(npu_format_cast=lambda w, fmt: w.clone(), get_npu_format=lambda w: 29 if w.ndim == 2 else 2)
    state = SimpleNamespace(model=SimpleNamespace(tp=SimpleNamespace(size=2, rank=1)), rollout_forward=rollout)
    runner = policy._prepare_local_attention(
        state, weights, None, ops, policy._DeviceProfile(20, 192 * policy._MIB, True), (1, 2), torch.Generator()
    )
    assert runner.packed_batches == {1}
    with torch.inference_mode():
        trace.clear()
        assert torch.all(runner.rollout_forward(1, 128) == 4)
        assert trace == ["linear", "linear", "sum"] * 2
        trace.clear()
        assert torch.all(runner.rollout_forward(2, 128) == 4)
        assert trace == ["sum"] * 2


@pytest.mark.parametrize(
    "rank,steps,rerank,quantized,vocab,expected",
    [
        (320, 7, False, True, 151936, True),
        (320, 15, False, True, 151936, True),
        (320, 7, False, True, 32768, True),
        (320, 6, False, True, 151936, True),
        (320, 0, False, True, 151936, False),
        (320, 7, True, True, 151936, False),
        (320, 7, False, False, 151936, True),
        (320, 15, False, False, 32768, True),
        (320, 7, True, False, 151936, False),
        (640, 7, False, True, 151936, True),
        (640, 7, False, False, 151936, True),
        (256, 3, False, False, 32768, True),
        (128, 9, False, True, 65536, True),
        (63, 5, False, True, 65536, False),
        (128, 5, False, True, 65535, False),
        (4096, 5, False, False, 65536, False),
        (None, 15, False, True, 151936, True),
        (None, 7, False, True, 151936, True),
        (None, 15, False, False, 151936, True),
        (None, 5, False, False, 32768, True),
        (None, 3, False, True, 32768, True),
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
        linear = state.model.candidate_head.up_proj if rank else state.model.lm_head
        assert selected.weight is linear.weight
        assert selected.format_id == policy._ND


def test_l2_rejects_inconsistent_head_and_decoder_geometry(policy):
    state, head = _draft_state(policy, 640, 9)
    head.weight_scale.shape = (1,)
    assert policy._eligible_head(state) is None
    state, _ = _draft_state(policy, 640, 9, quantized=False)
    state.model.candidate_head.up_proj.weight.shape = (151936, 320)
    assert policy._eligible_head(state) is None
    state, _ = _draft_state(policy, None, 5, quantized=False)
    state.model.layers[0]._gate_up_weight.shape = (12288, 2560)
    assert policy._eligible_head(state) is None


@pytest.mark.parametrize("rank,skipped", [(320, ("down",)), (640, ("gate", "down")), (None, ("gate", "down"))])
def test_a2_avoids_mlp_copies_that_cannot_free_enough_space(policy, rank, skipped):
    state, _ = _draft_state(policy, rank, 7, quantized=False)
    profile = policy._DeviceProfile(20, 192 * policy._MIB, False)
    weights = policy._weights(state.model.layers[0], state.model)
    sizes = {key: w.nbytes for key, w in weights.items()}
    fixed = policy._fixed_bytes(sizes, policy._eligible_head(state))
    excess = fixed + policy._RESERVE - profile.l2_bytes
    assert tuple(k for k in ("gate", "down") if sizes[k] < excess) == skipped
    for key in skipped:
        proj = policy._Projection(key, weights[key], None, None, profile, min_excess=excess)
        assert proj.packed is weights[key] and proj.bypass is None and not proj.indices


def test_l2_validates_only_live_buckets_and_isolates_mismatch(policy):
    weights = torch.ones(2, 4, dtype=torch.bfloat16)
    seen = []

    def run(x, bypass):
        seen.append((x.shape[0], bypass))
        y = F.linear(x, weights)
        return y + 1 if x.shape[0] == 2 and bypass else y

    proj = SimpleNamespace(original=weights, packed=weights, bypass=weights, run=run)
    selected = policy._validated_batches(
        {"qkv": proj},
        SimpleNamespace(get_npu_format=lambda w: "FRACTAL_NZ"),
        policy._DeviceProfile(20, 192 * policy._MIB, True),
        (1, 2, 3),
        torch.Generator().manual_seed(17),
    )
    assert selected == (1, 3)
    assert seen == [(b, bypass) for b in (1, 2, 3) for bypass in (False, True)]


def test_shared_layer_accounts_for_repeated_draft_histories(policy):
    state, _ = _draft_state(policy, 640, 5, quantized=False)
    state.model.attention_depth = 2
    state.model.layers[0].ffn_loops = 2
    head = policy._eligible_head(state)
    weights = policy._weights(state.model.layers[0], state.model)
    projections = {name: SimpleNamespace(packed=w, bypass=w) for name, w in weights.items()}
    state.prefix_kv = ((torch.empty(1, 8, 128, 128, dtype=torch.bfloat16, device="meta"),) * 2,)
    runner = policy._CaptureExecution(
        state, projections, None, policy._DeviceProfile(20, 192 * policy._MIB, False), head, state.batch_buckets
    )
    # Set the budget exactly at the point where extra attention history
    # requires streaming down, but a single visit would still fit.
    runner.profile = runner.profile._replace(
        l2_bytes=runner.fixed_bytes + (128 + 5) * 4096 + policy._RESERVE - runner.bytes["down"] // 20
    )
    assert runner._placement(1, 128) == ("down", False)
    state.model.attention_depth = 1
    assert runner._placement(1, 128) == (None, False)


@pytest.mark.parametrize("rank", [320, 640])
@pytest.mark.parametrize("quantized", [True, False])
def test_budget_reserves_both_candidate_weights(policy, quantized, rank):
    profile = policy._DeviceProfile(20, 192 * policy._MIB, True)
    state, head = _draft_state(policy, rank, 7, quantized=quantized)
    weights = policy._weights(state.model.layers[0], state.model)
    projections = {name: SimpleNamespace(packed=w, bypass=w) for name, w in weights.items()}
    rollout = policy._CaptureExecution(
        state, projections, None, profile, policy._eligible_head(state), state.batch_buckets
    )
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
    runner = policy._CaptureExecution(state, projections, None, profile, head, policy._ROWS)
    runner.kv_bytes_per_token = 2 * 8 * 128 * 2
    assert runner._placement(batch, capacity) == expected
    # A long prefix must not affect the next short request.
    assert runner._placement(1, 256) == (None, True)


def test_pack_head_skips_unsupported_geometry_and_a2(policy):
    a2 = policy._DeviceProfile(24, 128 * policy._MIB, False)
    a3 = policy._DeviceProfile(20, 192 * policy._MIB, True)
    for profile, rank, vocab, quantized in [
        (a2, 320, 151936, False),
        (a3, 320, 32767, False),
        (a3, 320, 151936, True),
        (a3, 640, 151936, False),
        (a3, None, 151936, False),
    ]:
        state, _ = _draft_state(policy, rank, 7, quantized=quantized, vocab=vocab)
        assert policy._pack_head(policy._eligible_head(state), None, None, profile, None, state.batch_buckets) is None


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
    runner = policy._FixedExecution(original, {}, None, (3, 5))
    assert runner.rollout_forward(3, 200) == (3, 200)
    with torch.inference_mode():
        assert runner.rollout_forward(4, 200) == (4, 200)
