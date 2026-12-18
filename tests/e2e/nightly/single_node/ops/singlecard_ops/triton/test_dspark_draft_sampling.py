# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.v1.worker.gpu.spec_decode.dspark.draft_sampling import deepinfer_draft_logprobs

from vllm_ascend.worker.v2.spec_decode.dspark.draft_sampling import deepinfer_draft_logprobs_npu


def test_dspark_proposal_logprobs_aclgraph_replay():
    logits = torch.randn(4, 129280, generator=torch.Generator().manual_seed(7))
    logits[0, :12] = 12.0
    temperature = torch.tensor([0.7, 0.0, 1.0, 1.0])
    top_k = torch.tensor([4, -1, 8, -1], dtype=torch.int32)
    top_p = torch.tensor([0.5, 1.0, 1.0, 0.8])
    inputs = (logits, temperature, top_k, top_p)
    device_inputs = tuple(x.npu() for x in inputs)
    torch.testing.assert_close(
        deepinfer_draft_logprobs_npu(*device_inputs).cpu(),
        deepinfer_draft_logprobs(*inputs),
    )

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = deepinfer_draft_logprobs_npu(*device_inputs)
    temperature[0] = 0.0
    top_p[3] = 1.0
    device_inputs[1].copy_(temperature)
    device_inputs[3].copy_(top_p)
    graph.replay()
    torch.testing.assert_close(output.cpu(), deepinfer_draft_logprobs(*inputs))


def test_dspark_partial_cutoff_replay():
    # Odd rows, non-power-of-two K, ties across tiles and per-row parameter
    # changes during replay. Top-P must use full-vocabulary probability mass.
    logits = torch.randn(9, 129280, generator=torch.Generator().manual_seed(42))
    logits[0, :4099] = 15.0
    logits[1].zero_()
    logits[2, :5] = torch.tensor([18.0, 16.0, 15.0, 15.0, 15.0])
    logits[3, ::13] = float("-inf")
    t = torch.tensor([1.0, 0.6, 0.7, 0.0, 0.8, 0.9, 1.0, 0.3, 1.0])
    p = torch.tensor([1.0, 0.95, 0.9, 1.0, 0.001, 1.0, 0.95, 0.85, 0.05])
    for cap in (1, 7, 8, 64):
        k = torch.tensor([cap, cap, cap, -1, 1, 2, 3, 6, 4], dtype=torch.int32).clamp_max(cap)
        device_inputs = tuple(x.npu() for x in (logits, t, k, p))
        deepinfer_draft_logprobs_npu(*device_inputs, top_k_cap=cap)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            actual = deepinfer_draft_logprobs_npu(*device_inputs, top_k_cap=cap)
        for shift in (0, 2):
            updated = (logits, t.roll(shift), k.roll(shift), p.roll(shift))
            for dest, src in zip(device_inputs[1:], updated[1:]):
                dest.copy_(src)
            graph.replay()
            torch.testing.assert_close(actual.cpu(), deepinfer_draft_logprobs(*updated))
