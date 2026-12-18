# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from types import SimpleNamespace

import numpy as np
import torch
from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled

from vllm_ascend.worker.v2.sample.apply_top_k_top_p import apply_top_k_top_p
from vllm_ascend.worker.v2.spec_decode.probabilistic_sampling_aclgraph import (
    ProbabilisticSamplingACLGraph,
)
from vllm_ascend.worker.v2.spec_decode.rejection_sampler_utils import rejection_sample


def test_bucketed_probability_sampling_handles_shape_and_state_changes():
    torch.manual_seed(12)
    device = "npu"
    vocab = 8192
    capacity = 128
    temperature = torch.ones(capacity, device=device)
    top_k = torch.full((capacity,), 8, device=device, dtype=torch.int32)
    top_p = torch.full((capacity,), .95, device=device)
    seeds = torch.arange(capacity, device=device, dtype=torch.int64) + 144
    prefill = torch.arange(capacity, device=device, dtype=torch.int32) // 4
    states = SimpleNamespace(
        top_k=SimpleNamespace(gpu=top_k),
        top_p=SimpleNamespace(gpu=top_p),
        seeds=SimpleNamespace(gpu=seeds),
        temperature=SimpleNamespace(gpu=temperature),
    )
    sampler = SimpleNamespace(
        sampling_states=states,
        req_states=SimpleNamespace(prefill_len=SimpleNamespace(gpu=prefill)),
    )
    graph = ProbabilisticSamplingACLGraph(
        SimpleNamespace(sampler=sampler, num_speculative_steps=7)
    )
    log_q = torch.full((capacity, 7, vocab), -float("inf"), device=device)
    log_q[:, :, 17:25] = -2.0794415
    draft = SimpleNamespace(values=log_q, row_mapping=None)

    def make_batch(requests, rows, seed):
        rng = np.random.default_rng(seed)
        counts = np.ones(requests, dtype=np.int32)
        for _ in range(rows - requests):
            counts[rng.choice(np.flatnonzero(counts < 8))] += 1
        slots = rng.choice(capacity, size=requests, replace=False)
        positions = torch.arange(rows + 32, dtype=torch.int64, device=device) + seed
        inputs = torch.randint(17, 26, (rows + 32,), device=device)
        local = np.concatenate([np.arange(n, dtype=np.int32) for n in counts])
        int_gpu = lambda a: torch.tensor(a, device=device, dtype=torch.int32)
        batch = SimpleNamespace(
            num_reqs=requests,
            input_ids=inputs,
            positions=positions,
            logits_indices=torch.arange(13, 13 + rows, device=device),
            expanded_idx_mapping=int_gpu(np.repeat(slots, counts)),
            expanded_local_pos=int_gpu(local),
            idx_mapping=int_gpu(slots),
            seq_lens=torch.arange(requests, dtype=torch.int32, device=device) + 5,
            cu_num_logits=int_gpu(np.r_[0, counts.cumsum()]),
            has_prefill=True,
        )
        logits = torch.randn((rows, vocab), device=device, dtype=torch.bfloat16)
        logits[:, 17:25] += 6
        logits[::3, 17:27] = 10  # Tie across the Top-K boundary.
        return logits, batch

    def check(logits, batch, use_top_p, result):
        assert result is not None
        mapping = batch.expanded_idx_mapping
        processed = apply_top_k_top_p(
            logits.float(), top_k[mapping], top_p[mapping] if use_top_p else None,
        )
        draft_ids, positions = gather_draft_sampled(
            batch.input_ids, batch.positions, batch.logits_indices, mapping,
            batch.expanded_local_pos, prefill,
        )
        sampled, counts = rejection_sample(
            processed, draft, draft_ids, batch.cu_num_logits, positions,
            batch.idx_mapping, mapping, batch.expanded_local_pos, temperature,
            states.seeds.gpu, 7, use_entropy_verify=False,
        )
        counts, rejected = get_num_sampled_and_rejected(
            counts, batch.seq_lens, batch.cu_num_logits, batch.idx_mapping, prefill,
        )
        n = batch.num_reqs
        active = torch.arange(8, device=device)[None, :] < counts[:, None]
        assert torch.equal(result.num_sampled[:n], counts)
        assert torch.equal(result.num_rejected[:n], rejected)
        assert torch.equal(result.sampled_token_ids[:n][active], sampled[active])

    cases = [(32, 8, 29, True), (64, 12, 61, True), (32, 9, 30, False)]
    for size, requests, rows, use_top_p in cases:
        logits, batch = make_batch(requests, rows, 4)
        key = size, use_top_p
        graph.run(key, logits, batch, draft, allow_capture=True)
        check(logits, batch, use_top_p, graph.run(key, logits, batch, draft, allow_capture=True))
    states.seeds.gpu = seeds.roll(1) + 19
    top_k[::2] = 3
    top_p[::3] = .6
    for size, requests, rows, use_top_p in reversed(cases):
        logits, batch = make_batch(requests - 1, rows - 3, 31)
        key = size, use_top_p
        check(logits, batch, use_top_p, graph.run(key, logits, batch, draft, allow_capture=False))
    assert len(graph.captures) == 3 and not graph.failed
