# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare bounded DSpark draft and verification kernels with their dense reference."""

from types import SimpleNamespace

import torch

from vllm_ascend.ops.triton.sample.categorical_sample import _categorical_sample
from vllm_ascend.worker.v2.spec_decode.dspark.draft_sampling import (
    deepinfer_draft_logprobs_npu,
    sample_compact_logq,
)
from vllm_ascend.worker.v2.spec_decode.rejection_sampler_utils import rejection_sample


def _capture(fn):
    fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = fn()
    return graph, output


def _check_draft(cap: int):
    rows, vocab = 17, 129280
    device = "npu"
    x = torch.randn((rows, vocab), device=device, dtype=torch.bfloat16)
    slots = torch.randperm(rows, device=device, dtype=torch.int32)
    top_k = torch.full((rows,), cap, device=device, dtype=torch.int32)
    top_p = torch.full((rows,), 0.95, device=device)
    temp = torch.ones(rows, device=device)
    seeds = torch.arange(101, 101 + rows, device=device, dtype=torch.long)
    col = torch.tensor(1, dtype=torch.int32, device=device)
    pos = torch.arange(51, 51 + rows, device=device, dtype=torch.int32)
    dense = torch.zeros((rows, 2, vocab), device=device)
    packed = torch.zeros((rows, 2, cap * 2), device=device)

    def reference():
        logq = deepinfer_draft_logprobs_npu(x, temp[slots], top_k[slots], top_p[slots], top_k_cap=cap)
        return _categorical_sample(logq, slots, temp, seeds, pos, False, dense, col, is_drafting=True)

    g1, a = _capture(reference)
    g2, b = _capture(lambda: sample_compact_logq(x, slots, temp, top_k, top_p, seeds, pos, col, packed))

    def check():
        g1.replay()
        g2.replay()
        index = int(col.item())
        ref = dense[:, index].cpu()
        sparse = packed[:, index].cpu()
        reconstructed = torch.full_like(ref, -torch.inf)
        r, j = torch.where(sparse[:, cap:].isfinite())
        reconstructed[r, sparse[r, j].long()] = sparse[r, cap + j]
        torch.testing.assert_close(reconstructed, ref, rtol=0, atol=0)
        torch.testing.assert_close(a, b)

    check()
    # Select cutoff ties in token order across block boundaries and change
    # request slots, temperature, top-p, and proposal position during replay.
    x[0].zero_()
    x[1, :4097] = 18
    x[2, 100:109] = 30
    x[3, ::73] = 12
    x[-1, 20:70] = -torch.inf
    slots.copy_(slots.roll(1))
    temp[::4] = 0
    temp[1::4] = 0.71
    top_k[::3] = min(cap, 2)
    top_k[1::3] = 1
    top_p[::2] = 0.07
    col.fill_(0)
    for _ in range(4):
        pos.add_(19)
        check()


def test_dspark_compact_proposals():
    torch.manual_seed(20261216)
    for cap in (1, 2, 7, 8, 16, 64):
        _check_draft(cap)


def _check_rejection(n: int, k: int, width: int, empty: int):
    vocab, slots = 129280, n + 4
    device = "npu"

    def indices(size):
        return torch.arange(size, device=device, dtype=torch.int32)

    mapping = torch.randperm(slots, dtype=torch.int32, device=device)[:n]
    expanded = mapping.repeat_interleave(width)
    local = indices(width).repeat(n)
    offsets = indices(n + 1) * width
    pos = indices(n * width).long() + 120
    temp = torch.ones(slots, device=device)
    seeds = indices(slots).long() + 414
    # Disjoint token ranges ensure every support has exactly K entries.
    chosen = torch.randint(0, vocab // k - 1, (slots, 7, k), device=device) + indices(k) * (vocab // k)
    logq = torch.randn((slots, 7, k), device=device).log_softmax(-1)
    dense = torch.full((slots, 7, vocab), -torch.inf, device=device).scatter_(-1, chosen, logq)
    compact = SimpleNamespace(values=torch.cat((chosen.float(), logq), -1), row_mapping=None, compact_top_k=k)
    proposal = chosen[mapping.long(), : width - 1, 0]
    tokens = torch.cat([torch.zeros((n, 1), device=device, dtype=torch.int64), proposal], 1).flatten()
    if empty:
        offsets = torch.cat((offsets, offsets[-1:].repeat(empty)))
        mapping = torch.cat((mapping, mapping[:empty]))
    active = torch.tensor([n], dtype=torch.int32, device=device) if empty else None
    target = dense[mapping[:n].long(), : width - 1].clone()
    target = torch.cat([target, torch.randn((n, 1, vocab), device=device)], 1).view(-1, vocab)

    def run(cache):
        return rejection_sample(
            target, cache, tokens, offsets, pos, mapping, expanded, local, temp, seeds, 7,
            use_entropy_verify=False, active_reqs=active,
        )

    g1, (x, nx) = _capture(lambda: run(dense))
    g2, (y, ny) = _capture(lambda: run(compact))

    def check():
        g1.replay()
        g2.replay()
        torch.testing.assert_close(nx, ny)
        valid = indices(8)[None, :] < nx[:n, None]
        torch.testing.assert_close(x[:n][valid], y[:n][valid])

    check()
    assert (nx[:n] == width).all()
    if width > 1:
        target.add_(torch.randn_like(target) * 2)
    for _ in range(9):
        seeds.add_(101)
        pos.add_(31)
        check()
    if width > 1:
        tokens[1::width] = -1
        check()
    temp[::4] = 0
    check()


def test_dspark_compact_rejection():
    torch.manual_seed(19122)
    for args in ((32, 8, 4, 0), (8, 8, 8, 3), (8, 1, 3, 0), (12, 7, 8, 1), (64, 8, 4, 0), (15, 8, 1, 0), (32, 64, 4, 0)):
        _check_rejection(*args)
