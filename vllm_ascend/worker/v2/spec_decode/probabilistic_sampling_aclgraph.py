# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed logits capacities for temperature-one DSpark probability sampling."""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import get_max_chunk_logits

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.worker.v2.sample.apply_top_k_top_p import (
    _USE_NPU_TOP_K_TOP_P,
    apply_top_k_top_p,
)
from vllm_ascend.worker.v2.spec_decode.rejection_sampler_utils import rejection_sample

logger = init_logger(__name__)
_CAPACITIES = (
    32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576,
    640, 704, 768, 896, 1024,
)
_MAX_CAPTURES = 24


@triton.jit(do_not_specialize=["rows", "requests"])
def _stage_metadata(
    ids, positions, indices, expanded, local, slots, lengths, offsets,
    top_k, top_p, seeds, prefill,
    out_ids, out_pos, out_expanded, out_local, out_slots, out_lengths, out_offsets,
    out_k, out_p, out_seeds, out_prefill, out_active,
    rows, requests, CAP: tl.constexpr, REQS: tl.constexpr, BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid_row = i < rows
    valid_req = i < requests
    state = tl.load(expanded + i, valid_row, other=0)
    lp = tl.load(local + i, valid_row, other=0)
    idx = tl.load(indices + i, valid_row, other=0)
    pos = tl.load(positions + idx, valid_row, other=0)
    token = tl.load(ids + idx, valid_row, other=-1)
    prompt = tl.load(prefill + state, valid_row, other=0)
    token = tl.where((lp > 0) & (pos - lp < prompt), -1, token)
    tl.store(out_ids + i, token, i < CAP)
    tl.store(out_pos + i, pos, i < CAP)
    tl.store(out_expanded + i, state, i < CAP)
    tl.store(out_local + i, lp, i < CAP)
    first_state = tl.load(expanded)
    filter_state = tl.where(valid_row, state, first_state)
    k = tl.load(top_k + filter_state, i < CAP, other=1)
    p = tl.load(top_p + filter_state, i < CAP, other=1.0)
    tl.store(out_k + i, k, i < CAP)
    tl.store(out_p + i, p, i < CAP)
    slot = tl.load(slots + i, valid_req, other=0)
    seq = tl.load(lengths + i, valid_req, other=0)
    cu = tl.load(offsets + i, i <= requests, other=0)
    total = tl.load(offsets + requests)
    tl.store(out_slots + i, slot, i < REQS)
    tl.store(out_lengths + i, seq, i < REQS)
    tl.store(out_offsets + i, tl.where(i <= requests, cu, total), i <= REQS)
    stable_seed = tl.load(seeds + i, i < REQS, other=0)
    stable_prefill = tl.load(prefill + i, i < REQS, other=0)
    tl.store(out_seeds + i, stable_seed, i < REQS)
    tl.store(out_prefill + i, stable_prefill, i < REQS)
    if tl.program_id(0) == 0:
        tl.store(out_active, requests)


@dataclass
class _Capture:
    graph: torch.npu.NPUGraph
    output: SamplerOutput


class ProbabilisticSamplingACLGraph:
    """One input arena and one capture pool, replayed serially on the worker."""

    def __init__(self, rejection_sampler):
        self.sampler = rejection_sampler
        self.stats = Counter()
        self.captures = {}
        self.failed = set()
        self.seen = Counter()
        self.cache = None
        self.logits = None
        self.allocation_failed = False

    def key(self, logits, batch, draft):
        rejection = self.sampler
        sampler = rejection.sampler
        if (
            self.allocation_failed
            or not _USE_NPU_TOP_K_TOP_P
            or not rejection.draft_logits_are_logq
            or draft is None or draft.row_mapping is not None
            or sampler.use_fp64_gumbel or sampler.compute_nans
            or rejection.use_block_verification
            or rejection.synthetic_conditional_rates is not None
            or rejection.fly_window_size
            or rejection.watermark_key is not None
            or sampler.return_sampling_mask or sampler.trace_replay_state is not None
            or batch.has_structured_output_reqs
            or not batch.num_reqs or not logits.is_contiguous()
            or get_ascend_config().rejection_sampler_config.enable_entropy_verify
        ):
            return None
        idx = batch.idx_mapping_np
        states = sampler.sampling_states
        if (
            sampler.get_logprobs_dims(idx) is not None
            or np.any(sampler.needs_extra_logits_processing[idx])
            or not np.all(states.temperature.np[idx] == 1.0)
            or np.any(states.min_p.np[idx] != 0.0)
            or np.any((states.top_k.np[idx] < 1) | (states.top_k.np[idx] > 64))
        ):
            return None
        rows = logits.shape[0]
        at = bisect_left(_CAPACITIES, rows)
        if (
            not rows or at == len(_CAPACITIES)
            or _CAPACITIES[at] > get_max_chunk_logits(logits.shape[1])
        ):
            return None
        if self.cache is not None and (
            draft is not self.cache or draft.values.data_ptr() != self.cache_ptr
            or logits.shape[1] != self.logits.shape[1]
        ):
            return None
        return _CAPACITIES[at], bool(np.any(states.top_p.np[idx] != 1.0))

    def _allocate(self, logits, draft, batch):
        rejection = self.sampler
        states = rejection.sampler.sampling_states
        vocab = logits.shape[1]
        rows = _CAPACITIES[-1]
        reqs = states.seeds.gpu.numel()
        self.requests = reqs
        self.logits = logits.new_zeros((rows, vocab), dtype=torch.float32)
        self.ids = batch.input_ids.new_empty(rows)
        self.pos = batch.positions.new_empty(rows)
        self.expanded = batch.expanded_idx_mapping.new_empty(rows)
        self.local = batch.expanded_local_pos.new_empty(rows)
        self.slots = batch.idx_mapping.new_empty(reqs)
        self.lengths = batch.seq_lens.new_empty(reqs)
        self.offsets = batch.cu_num_logits.new_empty(reqs + 1)
        self.active_reqs = batch.cu_num_logits.new_empty(1)
        self.top_k = states.top_k.gpu.new_empty(rows)
        self.top_p = states.top_p.gpu.new_empty(rows)
        self.seeds = torch.empty_like(states.seeds.gpu)
        self.prefill_len = torch.empty_like(rejection.sampler.req_states.prefill_len.gpu)
        self.temperature = torch.ones_like(states.temperature.gpu)
        self.pool = torch.npu.graph_pool_handle()
        self.cache = draft
        self.cache_ptr = draft.values.data_ptr()

    def _stage(self, logits, batch, capacity):
        rows = logits.shape[0]
        self.logits[:rows].copy_(logits)
        if rows < capacity:
            self.logits[rows:capacity].copy_(self.logits[:1].expand(capacity - rows, -1))
        sampler = self.sampler.sampler
        states = sampler.sampling_states
        _stage_metadata[(triton.cdiv(max(capacity, self.requests + 1), 128),)](
            batch.input_ids, batch.positions, batch.logits_indices,
            batch.expanded_idx_mapping, batch.expanded_local_pos,
            batch.idx_mapping, batch.seq_lens, batch.cu_num_logits,
            states.top_k.gpu, states.top_p.gpu, states.seeds.gpu,
            sampler.req_states.prefill_len.gpu,
            self.ids, self.pos, self.expanded, self.local, self.slots,
            self.lengths, self.offsets, self.top_k, self.top_p, self.seeds,
            self.prefill_len, self.active_reqs, rows, batch.num_reqs, capacity, self.requests, 128,
        )

    def _sample(self, capacity, use_top_p):
        logits = apply_top_k_top_p(
            self.logits[:capacity], self.top_k[:capacity],
            self.top_p[:capacity] if use_top_p else None,
        )
        sampled, counts = rejection_sample(
            logits, self.cache, self.ids[:capacity], self.offsets,
            self.pos[:capacity], self.slots, self.expanded[:capacity],
            self.local[:capacity], self.temperature, self.seeds,
            self.sampler.num_speculative_steps, use_entropy_verify=False, active_reqs=self.active_reqs,
        )
        counts, rejected = get_num_sampled_and_rejected(
            counts, self.lengths, self.offsets, self.slots, self.prefill_len,
        )
        return SamplerOutput(sampled, None, None, counts, rejected)

    def run(self, key, logits, batch, draft, *, allow_capture):
        self.stats["bucket_eligible"] += 1
        cap, use_top_p = key
        entry = self.captures.get(key)
        if entry is None:
            if not allow_capture or key in self.failed or len(self.captures) >= _MAX_CAPTURES:
                return None
            self.seen[key] += 1
            if self.seen[key] < 2:
                return None
            try:
                if self.cache is None:
                    self._allocate(logits, draft, batch)
                self._stage(logits, batch, cap)
                self._sample(cap, use_top_p)
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, pool=self.pool):
                    output = self._sample(cap, use_top_p)
                entry = _Capture(graph, output)
                self.captures[key] = entry
                logger.info("Captured probabilistic DSpark sampling ACL graph at %d logits.", cap)
            except RuntimeError:
                self.failed.add(key)
                if self.cache is None:
                    self.logits = None
                    self.allocation_failed = True
                logger.exception("DSpark sampling bucket of %d logits failed to capture.", cap)
                return None
        else:
            self._stage(logits, batch, cap)
        entry.graph.replay()
        self.stats["bucket_replays"] += 1
        self.stats["bucket_rows"] += logits.shape[0]
        self.stats["bucket_padded_rows"] += cap
        self.stats["bucket_mixed_replays"] += bool(batch.has_prefill)
        return entry.output
