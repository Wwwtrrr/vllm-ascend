# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real NPU capture/replay and target-only/eager/FULL serving equivalence."""

import copy
import json
import os
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from packaging.version import InvalidVersion, Version
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

pytest.importorskip("torch_npu")
if not torch.npu.is_available():
    pytest.skip("LEAGLE FULL requires an NPU", allow_module_level=True)
if find_spec("vllm.model_executor.models.qwen3_leagle") is None:
    pytest.skip("Requires the paired LEAGLE vLLM branch", allow_module_level=True)

from vllm.model_executor.models.qwen3_leagle import LEagleDraftModel
from vllm.v1.worker.gpu.spec_decode.leagle.context import LEagleContext
from vllm.v1.worker.gpu.spec_decode.leagle.execution import (
    LEagleExecution,
    LEagleExecutionOptions,
    LEagleOptimizedGraphRunner,
)
from vllm.v1.worker.gpu.spec_decode.leagle.graph import (
    LEagleGraphInputs,
    LEagleGraphRunner,
    NativeLEagleGraphBackend,
)

from vllm_ascend.device.hardware_profile import FlashAttentionNpu3Model, get_current_hardware_profile
from vllm_ascend.worker.v2.spec_decode.leagle import AscendLEagleSpeculator
from vllm_ascend.worker.v2.spec_decode.leagle_quant import AscendLEagleInt8Head


def _draft(config):
    hf = SimpleNamespace(leagle_config=config)
    return LEagleDraftModel(
        vllm_config=SimpleNamespace(
            speculative_config=SimpleNamespace(draft_model_config=SimpleNamespace(hf_config=hf))
        )
    ).eval()


def _architecture():
    decoder = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=512,
        eos_token_id=None,
        bos_token_id=1,
        pad_token_id=0,
        layer_types=["full_attention", "sliding_attention"],
        sliding_window=16,
    )
    return dict(
        transformer_layer_config=decoder.to_dict(),
        aux_hidden_state_layer_ids=[0, 2, 3],
        num_loops=2,
        norm_output=True,
        draft_vocab_size=64,
    )


@torch.inference_mode()
@pytest.mark.parametrize(
    ("loop_mode", "steps"), [("full", 3), ("attn", 15), ("ffn", 15)]
)
def test_native_acl_graph_matches_eager_after_context_shrink(loop_mode, steps):
    torch.manual_seed(42)
    model = _draft({**_architecture(), "loop_mode": loop_mode}).to(
        device="npu", dtype=torch.bfloat16
    )
    inputs = LEagleGraphInputs.allocate(model, 257, 17, dtype=torch.bfloat16, device="npu")
    manager = LEagleGraphRunner(
        model,
        inputs,
        steps,
        NativeLEagleGraphBackend(torch.npu, torch.device("npu:0"), torch.npu.NPUGraph),
    )
    manager.capture()
    for length in (129, 1, 257, 7):
        features = torch.randn(length, 96, device="npu", dtype=torch.bfloat16)
        expected_context = model.project_context(features)
        context = manager.project_context(features)
        torch.testing.assert_close(context, expected_context)
        anchor = torch.tensor([[5]], device="npu")
        expected = model.propose_context(context[None], anchor, steps)
        actual = manager.propose(context[None], anchor, steps)
        torch.testing.assert_close(actual, expected)
    assert manager.proposal_replays == manager.projection_replays == 4


@torch.inference_mode()
@pytest.mark.parametrize(
    ("candidate", "loop_mode"),
    [
        (False, "full"),
        (True, "full"),
        ("quant", "full"),
        ("candidate_quant", "full"),
        ("candidate_quant_direct", "full"),
        (True, "attn"),
        ("candidate_quant_direct", "ffn"),
    ],
)
def test_native_optimized_batch_cache_and_fused_norm_match_reference(candidate, loop_mode):
    torch.manual_seed(42)
    config = _architecture()
    config["loop_mode"] = loop_mode
    if candidate is True:
        config.update(candidate_head=True, candidate_head_rank=8, candidate_head_top_k=7)
    if candidate in ("candidate_quant", "candidate_quant_direct"):
        config.update(candidate_head=True, candidate_head_rank=32, candidate_head_top_k=7,
                      candidate_rerank=candidate != "candidate_quant_direct")
    model = _draft(config).to(device="npu", dtype=torch.bfloat16)
    if candidate in ("candidate_quant", "candidate_quant_direct"):
        adapter = AscendLEagleSpeculator.__new__(AscendLEagleSpeculator)
        adapter.model = model
        adapter.speculative_config = SimpleNamespace(
            leagle_lm_head_quantization="w8a8", leagle_release_quantized_source=True
        )
        adapter.configure_lm_head_quantization()
        assert model.has_quantized_candidate_head
        assert model.candidate_head.up_proj is None
        assert (model.lm_head is None) == (candidate == "candidate_quant_direct")
    if candidate == "quant":
        import torch_npu

        model.set_quantized_lm_head(
            AscendLEagleInt8Head(
                model.lm_head.weight, ops=torch_npu, weight_format=lambda w: torch_npu.npu_format_cast(w, 29)
            ),
            release_source=True,
        )
        assert model.lm_head is None
    reference = copy.deepcopy(model)
    adapter = AscendLEagleSpeculator.__new__(AscendLEagleSpeculator)
    model.configure_inference(fused_projections=True, rms_norm=adapter.create_rmsnorm_impl())
    context = LEagleContext(3, 16, 32, dtype=torch.bfloat16, device="npu")
    execution = LEagleExecution(model, context, 16, 3, LEagleExecutionOptions(), dtype=torch.bfloat16, device="npu")
    manager = LEagleOptimizedGraphRunner(
        execution, NativeLEagleGraphBackend(torch.npu, torch.device("npu:0"), torch.npu.NPUGraph)
    )
    manager.capture()
    anchors = torch.tensor([[3], [5], [7]], device="npu")
    history = {}
    for rows in ([(2, 0, 4), (0, 0, 2)], [(0, 2, 3), (2, 4, 2)]):
        inputs = [torch.randn(count, 96, device="npu", dtype=torch.bfloat16) for _, _, count in rows]
        positions = torch.cat([torch.arange(start, start + count, device="npu") for _, start, count in rows])
        execution.project(torch.cat(inputs), positions, manager)
        begin = 0
        updates = []
        for (slot, start, count), features in zip(rows, inputs):
            updates.append((slot, str(slot), start, begin, begin + count))
            history[slot] = features if start == 0 else torch.cat((history[slot][:start], features))
            begin += count
        execution.update_batch(updates, manager)
        result = torch.full((2, 3), -1, dtype=torch.long, device="npu")
        execution.propose([(row, slot) for row, (slot, _, _) in enumerate(rows)], anchors, result, 3, manager)
        for row, (slot, _, _) in enumerate(rows):
            prefix = reference.project_context(history[slot][None])
            expected = reference.propose_context(prefix, anchors[slot : slot + 1], 3)
            torch.testing.assert_close(result[row : row + 1], expected)
    assert manager.proposal_replays == manager.projection_replays == 2
    assert manager.update_replays == 2


@torch.inference_mode()
def test_native_cache_update_batches_sixteen_requests_in_one_replay():
    torch.manual_seed(42)
    model = _draft(_architecture()).to(device="npu", dtype=torch.bfloat16)
    context = LEagleContext(16, 8, 32, dtype=torch.bfloat16, device="npu")
    execution = LEagleExecution(model, context, 64, 3, LEagleExecutionOptions(), dtype=torch.bfloat16, device="npu")
    manager = LEagleOptimizedGraphRunner(
        execution, NativeLEagleGraphBackend(torch.npu, torch.device("npu:0"), torch.npu.NPUGraph)
    )
    manager.capture()
    features = torch.randn(64, 96, device="npu", dtype=torch.bfloat16)
    execution.project(features, torch.arange(64, device="npu") % 3, manager)
    expected_features = execution.projected.clone()
    expected_kv = tuple(tuple(t.clone() for t in pair) for pair in execution.new_kv)
    updates = [(slot, str(slot), 0, slot * 3, slot * 3 + 3) for slot in range(16)]
    execution.update_batch(updates, manager)
    assert manager.update_replays == 1
    execution.update_batch([], manager)
    assert manager.update_replays == 1
    for slot, _, _, begin, end in updates:
        torch.testing.assert_close(context.values[slot, :3], expected_features[begin:end])
        for cached, expected in zip(execution.prefix_kv, expected_kv):
            for storage, value in zip(cached, expected):
                torch.testing.assert_close(storage[slot : slot + 1, :, :3], value[:, :, begin:end])


@torch.inference_mode()
@pytest.mark.parametrize("width", [32, 640])
def test_native_int8_full_head_matches_integer_reference_and_changed_input_replay(width):
    import torch_npu

    torch.manual_seed(42)
    weight = torch.randn(64, width, dtype=torch.bfloat16, device="npu")
    before = weight.clone()
    head = AscendLEagleInt8Head(weight, ops=torch_npu, weight_format=lambda w: w)
    hidden = torch.randn(2, 1, width, dtype=torch.bfloat16, device="npu")
    backend = NativeLEagleGraphBackend(torch.npu, torch.device("npu:0"), torch.npu.NPUGraph)
    graph, output = backend.capture(lambda: head(hidden))
    for _ in range(3):
        hidden.normal_()
        q, scale = torch_npu.npu_dynamic_quant(hidden.view(2, width), dst_type=torch.int8)
        expected = (
            (q.cpu().int() @ head.weight_int8.cpu().int()).float()
            * scale.cpu().reshape(-1, 1)
            * head.weight_scale.cpu()[None, :]
        ).to(torch.bfloat16)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(output.view(2, 64).cpu(), expected)
        torch.testing.assert_close(output, head(hidden))
    torch.testing.assert_close(weight, before)
    assert not head.state_dict()


def _count_target_replays(worker):
    manager = worker.model_runner.cudagraph_manager
    assert manager.graphs, "Target FULL graph capture was skipped"
    original = manager.run_fullgraph
    manager.leagle_test_replays = 0
    manager.leagle_test_fa3_input_replays = 0

    def run(desc):
        output = original(desc)
        manager.leagle_test_replays += 1
        target_inputs = manager.leagle_target_inputs
        if target_inputs is not None and target_inputs.fa3_builders and target_inputs.supports(desc):
            manager.leagle_test_fa3_input_replays += 1
        return output

    manager.run_fullgraph = run


def _graph_stats(worker):
    runner = worker.model_runner
    draft = runner.speculator.graph_runner
    stats = dict(
        target=runner.cudagraph_manager.leagle_test_replays,
        draft=draft.proposal_replays,
        projection=draft.projection_replays,
        cache_update=draft.update_replays,
    )
    if runner._leagle_target_device_lengths:
        stats["fa3_inputs"] = runner.cudagraph_manager.leagle_test_fa3_input_replays
    return stats


def _tp_state(worker):
    model = worker.model_runner.speculator.model
    return dict(
        size=model.tp.size,
        local_head_rows=model.local_vocab_size,
        local_q_heads=model.layers[0].self_attn.num_heads,
        local_kv_heads=model.layers[0].self_attn.num_kv_heads,
        local_mlp=model.layers[0].mlp.gate_proj.out_features,
        proposals=worker.model_runner.speculator.draft_tokens[:2].cpu().tolist(),
    )


def _serve(mode, target, draft, output_path, head_mode="none", tp="1", target_inputs="0", target_fa3="0"):
    from vllm import LLM, SamplingParams

    kwargs = dict(
        model=target,
        tensor_parallel_size=int(tp),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=128,
        max_num_seqs=2,
        max_num_batched_tokens=64,
        enforce_eager=mode == "eager",
        enable_prefix_caching=False,
        gpu_memory_utilization=0.4,
    )
    if draft != "none":
        kwargs["speculative_config"] = dict(method="leagle", model=draft)
        if head_mode == "quant":
            kwargs["speculative_config"]["leagle_lm_head_quantization"] = "w8a8"
        elif head_mode in ("candidate_quant", "candidate_quant_direct"):
            kwargs["speculative_config"].update(
                leagle_use_candidate_head=True,
                leagle_candidate_rerank=head_mode != "candidate_quant_direct",
                leagle_lm_head_quantization="w8a8",
            )
            if head_mode == "candidate_quant":
                kwargs["speculative_config"]["leagle_candidate_top_k"] = 7
        if head_mode in ("quant",  "candidate_quant", "candidate_quant_direct"):
            kwargs["speculative_config"]["leagle_release_quantized_source"] = True
    if mode != "eager":
        kwargs["compilation_config"] = dict(cudagraph_mode=mode, cudagraph_capture_sizes=[4, 8, 16])
    if target_inputs == "1" or target_fa3 == "1":
        kwargs.update(
            block_size=128,
            async_scheduling=False,
            additional_config={"leagle_target_input_full_graph": target_inputs == "1"},
        )
    prompt_batches = (([2, 3, 4], [7] * 17), ([8] * 37, [9]))
    if target_fa3 == "1":
        kwargs.update(max_num_seqs=1, max_num_batched_tokens=128, max_model_len=160)
        kwargs["additional_config"]["leagle_target_device_fa3"] = True
        # Both decode sequences cross the 128-token KV page boundary.
        prompt_batches = ((list(range(2, 64)) * 2,), (list(range(63, 1, -1)) * 2 + [2, 3],))
    llm = LLM(**kwargs)
    if mode != "eager":
        llm.collective_rpc(_count_target_replays)
    params = SamplingParams(temperature=0, max_tokens=12, ignore_eos=True, detokenize=False)
    outputs = []
    for prompts in prompt_batches:
        responses = llm.generate([{"prompt_token_ids": p} for p in prompts], params)
        outputs.extend([list(response.outputs[0].token_ids) for response in responses])
    stats = llm.collective_rpc(_graph_stats) if mode != "eager" else []
    shards = llm.collective_rpc(_tp_state) if draft != "none" else []
    Path(output_path).write_text(json.dumps(dict(outputs=outputs, stats=stats, shards=shards)), encoding="utf-8")


def _write_checkpoints(tmp_path, config):
    target_config = Qwen3Config(**config["transformer_layer_config"])
    target_config.num_hidden_layers = 4
    target_config.layer_types = ["full_attention"] * 4
    target = Qwen3ForCausalLM(target_config).eval()
    target_path, draft_path = tmp_path / "target", tmp_path / "draft"
    target.save_pretrained(target_path)
    draft_path.mkdir()
    draft = _draft(config)
    with torch.no_grad():
        draft.embed_tokens.weight.copy_(target.model.embed_tokens.weight)
        draft.lm_head.weight.copy_(target.lm_head.weight)
    save_file(draft.state_dict(), draft_path / "model.safetensors")
    checkpoint = dict(
        config,
        speculators_model_type="leagle",
        architectures=["LEagleDraftModel"],
        speculators_config=dict(
            algorithm="leagle",
            default_proposal_method="greedy",
            proposal_methods=[dict(speculative_tokens=3)],
            verifier=dict(name_or_path=str(target_path)),
        ),
    )
    (draft_path / "config.json").write_text(json.dumps(checkpoint), encoding="utf-8")
    return target_path, draft_path


def _run_serve(output, mode, target, draft, head_mode, tp, target_inputs, target_fa3="0"):
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            mode,
            str(target),
            str(draft),
            str(output),
            head_mode,
            str(tp),
            target_inputs,
            target_fa3,
        ],
        check=True,
        env={**os.environ, "VLLM_ALLOW_INSECURE_SERIALIZATION": "1"},
        timeout=300,
    )
    return json.loads(output.read_text(encoding="utf-8"))


@pytest.mark.parametrize("mode", ["FULL", "FULL_DECODE_ONLY"])
@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("candidate", [
    False, True, "quant",
    "candidate_quant", "candidate_quant_direct",
])
def test_target_and_draft_full_match_target_only_and_eager(tmp_path, mode, candidate, tp):
    if torch.npu.device_count() < tp:
        pytest.skip(f"Requires {tp} visible NPUs")
    torch.manual_seed(42)
    config = _architecture()
    if candidate is True:
        config.update(candidate_head=True, candidate_head_rank=8, candidate_head_top_k=7)
    if candidate in ("candidate_quant", "candidate_quant_direct"):
        config.update(candidate_head=True, candidate_head_rank=32, candidate_head_top_k=7,
                      candidate_rerank=candidate != "candidate_quant_direct")
    target_path, draft_path = _write_checkpoints(tmp_path, config)
    results = []
    runs = [("eager", "none", "0"), ("eager", str(draft_path), "0"), (mode, str(draft_path), "0")]
    if mode == "FULL" and tp == 1 and candidate is False:
        runs.append((mode, str(draft_path), "1"))
    for index, (run_mode, run_draft, target_inputs) in enumerate(runs):
        output = tmp_path / f"result_{index}.json"
        results.append(
            _run_serve(
                output,
                run_mode,
                target_path,
                run_draft,
                candidate if isinstance(candidate, str) else "none",
                tp,
                target_inputs,
            )
        )
    assert all(result["outputs"] == results[0]["outputs"] for result in results[1:])
    for result in results[2:]:
        assert len(result["stats"]) == tp
        assert all(all(value > 0 for value in stats.values()) for stats in result["stats"])
    for result in results[1:]:
        shards = result["shards"]
        assert len(shards) == tp
        assert all(shard == shards[0] for shard in shards)
        assert shards[0]["size"] == tp
        assert shards[0]["local_head_rows"] == 64 // tp
        assert shards[0]["local_q_heads"] == 4 // tp
        assert shards[0]["local_kv_heads"] == 2 // tp
        assert shards[0]["local_mlp"] == 64 // tp


def test_fa3_target_input_full_matches_regular_fa3_across_kv_page(tmp_path):
    profile = get_current_hardware_profile()
    if FlashAttentionNpu3Model.QWEN not in profile.flash_attn_npu_3_models:
        pytest.skip("Requires the Qwen FA3 hardware profile")
    try:
        package_version = Version(version("flash-attn-npu"))
    except (InvalidVersion, PackageNotFoundError):
        pytest.skip("Requires a versioned flash-attn-npu package")
    if package_version < Version("0.5.1.post1") or find_spec("flash_attn_npu_3") is None:
        pytest.skip("Requires flash-attn-npu >= 0.5.1.post1 with the device FA3 extension")

    torch.manual_seed(42)
    config = _architecture()
    config["transformer_layer_config"].update(hidden_size=256, intermediate_size=512, head_dim=128)
    target, draft = _write_checkpoints(tmp_path, config)
    baseline = _run_serve(tmp_path / "fa3.json", "FULL", target, draft, "none", 1, "0", target_fa3="1")
    combined = _run_serve(tmp_path / "fa3_inputs.json", "FULL", target, draft, "none", 1, "1", target_fa3="1")

    assert [len(tokens) for tokens in baseline["outputs"]] == [12, 12]
    assert combined["outputs"] == baseline["outputs"]
    assert baseline["stats"][0]["target"] > 0
    assert baseline["stats"][0]["fa3_inputs"] == 0
    assert combined["stats"][0]["fa3_inputs"] > 0


if __name__ == "__main__":
    _serve(*sys.argv[1:])
