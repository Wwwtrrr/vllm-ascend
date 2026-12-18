# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import torch
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

from vllm_ascend.worker.v2.spec_decode import sampling_aclgraph
from vllm_ascend.worker.v2.spec_decode.sampling_aclgraph import DSparkSamplingACLGraph


def test_dspark_sampling_graph_stages_inputs_and_owns_outputs(monkeypatch):
    active_graph = None
    calls = []

    class Graph:
        run = None

        def replay(self):
            self.run()

    @contextmanager
    def capture(graph):
        nonlocal active_graph
        active_graph = graph
        try:
            yield
        finally:
            active_graph = None

    def verify(self, logits, batch, draft_logits):
        calls.append(batch)
        output = SamplerOutput(
            sampled_token_ids=torch.empty((batch.num_reqs, 1), dtype=torch.int64),
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=torch.zeros(batch.num_reqs, dtype=torch.int32),
            num_rejected=torch.zeros(batch.num_reqs, dtype=torch.int32),
        )

        seed = self.sampler.sampling_states.seeds.gpu

        def run():
            output.sampled_token_ids[:, 0] = (
                logits.argmax(1) + batch.positions[batch.logits_indices] + seed[batch.idx_mapping]
            )
            output.num_sampled.copy_(batch.idx_mapping + 1)

        if active_graph is None:
            run()
        else:
            active_graph.run = run
        return output

    monkeypatch.setattr(torch, "npu", SimpleNamespace(NPUGraph=Graph, graph=capture), raising=False)
    monkeypatch.setattr(RejectionSampler, "__call__", verify)
    flags = np.zeros(3, dtype=bool)

    def state(values):
        return SimpleNamespace(np=np.asarray(values), gpu=torch.tensor(values))

    sampler = SimpleNamespace(
        compute_nans=False,
        return_sampling_mask=False,
        trace_replay_state=None,
        needs_extra_logits_processing=flags.copy(),
        needs_logits_processing=flags.copy(),
        may_mask_logits=flags.copy(),
        get_logprobs_dims=lambda _: None,
        req_states=SimpleNamespace(prefill_len=state([1, 1, 1])),
        sampling_states=SimpleNamespace(
            temperature=state([0.0] * 3),
            min_p=state([0.0] * 3),
            top_k=state([3] * 3),
            top_p=state([1.0] * 3),
            vocab_size=3,
            seeds=state([0, 0, 0]),
        ),
    )
    spec = SimpleNamespace(
        use_deepinfer_sampling=False,
        num_speculative_tokens=1,
        enable_adaptive_verification=True,
        rejection_sample_method="standard",
        fly_entropy_threshold=0.3,
        fly_entropy_top_k=3,
    )
    cpu = torch.device("cpu")
    graph_sampler = DSparkSamplingACLGraph(sampler, spec, cpu)
    batch = InputBatch.make_dummy(2, 2, InputBuffers(2, 2, cpu))
    logits = torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    for _ in range(2):
        graph_sampler(logits, batch)
    first = graph_sampler(logits, batch)

    batch.positions.add_(5)
    batch.idx_mapping.copy_(torch.tensor([2, 1]))
    batch.idx_mapping_np[:] = [2, 1]
    logits[0, 2] = 3.0
    second = graph_sampler(logits, batch)
    assert len(calls) == 3
    assert calls[-1] is not batch
    assert first.sampled_token_ids.tolist() == [[0], [1]]
    assert second.sampled_token_ids.tolist() == [[7], [6]]
    assert first.num_sampled.tolist() == [1, 2]
    assert second.num_sampled.tolist() == [3, 2]

    sampler.needs_extra_logits_processing[2] = True
    graph_sampler(logits, batch)
    assert calls[-1] is batch

    sampler.needs_extra_logits_processing[2] = False
    sampler.needs_logits_processing[2] = True
    sampler.may_mask_logits[2] = True
    sampler.sampling_states.temperature.np[2] = 0.5
    sampler.sampling_states.top_k.np[2] = 2
    for _ in range(3):
        graph_sampler(logits, batch)
    assert len(graph_sampler._captures) == 2

    # Changing the backing UVA slot must not replay a graph that still reads
    # the earlier slot, even if shapes and host-side sampling flags match.
    previous_seeds = sampler.sampling_states.seeds.gpu
    sampler.sampling_states.seeds.gpu = torch.tensor([10, 20, 30])
    rotated = graph_sampler(logits, batch)
    assert rotated.sampled_token_ids.tolist() == [[37], [26]]
    assert calls[-1] is batch
    assert len(graph_sampler._captures) == 2

    graph_sampler.freeze_captures()
    for _ in range(4):
        graph_sampler(logits, batch)
    assert graph_sampler.replay_stats()["captures"] == 2

    sampler.sampling_states.seeds.gpu = previous_seeds
    replays = graph_sampler.replay_stats()["replays"]
    graph_sampler(logits, batch)
    assert graph_sampler.replay_stats()["replays"] == replays + 1

    # The bucketed greedy path shares a capture across different request/logit
    # counts and stages values from whichever prefill-state buffer is current.
    def verify_greedy(_, target_logits, static_batch, prefill_len):
        output = SamplerOutput(
            sampled_token_ids=torch.zeros((static_batch.num_reqs, 1), dtype=torch.int64),
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=torch.zeros(static_batch.num_reqs, dtype=torch.int32),
            num_rejected=torch.zeros(static_batch.num_reqs, dtype=torch.int32),
        )

        def run():
            starts = static_batch.cu_num_logits[:-1]
            ends = static_batch.cu_num_logits[1:]
            output.num_sampled.copy_(ends - starts)
            target_ids = target_logits.argmax(-1)
            output.sampled_token_ids[:, 0] = (
                target_ids[starts] + prefill_len[static_batch.idx_mapping]
            )

        if active_graph is None:
            run()
        else:
            active_graph.run = run
        return output

    sampler.needs_logits_processing.fill(False)
    sampler.sampling_states.temperature.np.fill(0)
    monkeypatch.setattr(sampling_aclgraph, "greedy_argmax_triton", lambda scores: scores)
    monkeypatch.setattr(DSparkSamplingACLGraph, "_verify_greedy", verify_greedy)
    bucket_sampler = DSparkSamplingACLGraph(sampler, spec, cpu, input_capacity=2)
    first_batch = InputBatch.make_dummy(2, 2, InputBuffers(2, 2, cpu))
    first = bucket_sampler(torch.tensor([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0]]), first_batch)
    bucket_sampler.freeze_captures()
    sampler.req_states.prefill_len.gpu = torch.tensor([10, 20, 30])
    next_batch = InputBatch.make_dummy(1, 1, InputBuffers(1, 1, cpu))
    second = bucket_sampler(torch.tensor([[0.0, 0.0, 5.0]]), next_batch)
    assert first.sampled_token_ids.tolist() == [[1], [2]]
    assert second.sampled_token_ids.tolist() == [[12]]
    assert second.num_sampled.tolist() == [1]
    assert bucket_sampler.replay_stats()["captures"] == 1
    assert bucket_sampler.replay_stats()["bucketed_greedy_replays"] == 2
