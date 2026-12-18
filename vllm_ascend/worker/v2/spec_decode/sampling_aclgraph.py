# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""ACL graph replay for the V2 DSpark target sampling and verification step."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
import torch
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax_triton
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    RejectionSampler,
    get_max_chunk_logits,
)

from vllm_ascend.worker.v2.spec_decode.probabilistic_sampling_aclgraph import ProbabilisticSamplingACLGraph

logger = init_logger(__name__)

_BATCH_TENSORS = (
    "input_ids",
    "positions",
    "logits_indices",
    "expanded_idx_mapping",
    "expanded_local_pos",
    "idx_mapping",
    "cu_num_logits",
    "seq_lens",
)
_MAX_GRAPHS = 4
_MAX_REPLAY_CHECKS = 8
_MIN_EAGER_RUNS = 2
_MAX_LOGIT_BYTES = 64 * 1024 * 1024
_MIN_GREEDY_LOGIT_BUCKET = 32
_MAX_GREEDY_GRAPHS = 6


@triton.jit
def _verify_greedy_prefix(
    sampled_ptr,
    num_sampled_ptr,
    num_rejected_ptr,
    target_ids_ptr,
    input_ids_ptr,
    positions_ptr,
    logits_indices_ptr,
    local_positions_ptr,
    cu_num_logits_ptr,
    seq_lens_ptr,
    idx_mapping_ptr,
    prefill_len_ptr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    request = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    start = tl.load(cu_num_logits_ptr + request)
    count = tl.load(cu_num_logits_ptr + request + 1) - start
    state = tl.load(idx_mapping_ptr + request)
    prefill_len = tl.load(prefill_len_ptr + state)
    seq_len = tl.load(seq_lens_ptr + request)
    if count > 0 and seq_len >= prefill_len:
        target = tl.load(target_ids_ptr + start + col, col < count, other=-1)
        has_draft = col + 1 < count
        next_row = start + col + 1
        draft_idx = tl.load(logits_indices_ptr + next_row, has_draft, other=0)
        draft = tl.load(input_ids_ptr + draft_idx, has_draft, other=-1)
        pos = tl.load(positions_ptr + draft_idx, has_draft, other=0)
        local_pos = tl.load(local_positions_ptr + next_row, has_draft, other=0)
        placeholder = (local_pos > 0) & (pos - local_pos < prefill_len)
        mismatch = has_draft & ((target != draft) | (draft < 0) | placeholder)
        first_mismatch = tl.min(tl.where(mismatch, col, count - 1), axis=0)
        n = first_mismatch + 1
        tl.store(sampled_ptr + request * WIDTH + col, target, col < n)
        tl.store(num_sampled_ptr + request, n)
        tl.store(num_rejected_ptr + request, count - n)
    else:
        tl.store(num_sampled_ptr + request, 0)
        tl.store(num_rejected_ptr + request, 0)


@dataclass
class _Capture:
    graph: torch.npu.NPUGraph
    logits: torch.Tensor
    batch: InputBatch
    output: SamplerOutput
    state_tensors: tuple[torch.Tensor, ...]


@dataclass
class _GreedyCapture:
    graph: torch.npu.NPUGraph
    logits: torch.Tensor
    batch: InputBatch
    prefill_len: torch.Tensor
    output: SamplerOutput


class DSparkSamplingACLGraph(RejectionSampler):
    """Capture the existing sampler with bounded, worker-local static buffers."""

    def __init__(
        self, sampler, spec_config, device, *, verify_replay=False,
        input_capacity=0, bucketed_probabilistic=False,
    ):
        super().__init__(sampler, spec_config, device)
        self._captures = {}
        self._capture_enabled = True
        self._input_capacity = input_capacity
        self._fixed_greedy_captures: dict[tuple[int, int, torch.dtype], _GreedyCapture] = {}
        self._failed_greedy_buckets: set[tuple[int, int, torch.dtype]] = set()
        self._fixed_greedy_replays = 0
        self._counts = Counter()
        self._disabled = False
        self._draft_cache = None
        self._draft_addresses = None
        self._steps = 0
        self._replays = 0
        self._verify_replay = verify_replay
        self._replay_checks = Counter()
        self.enable_greedy_verification = False
        self.verify_greedy = False
        self._greedy_steps = 0
        self._greedy_checks = 0
        self._probabilistic = (
            ProbabilisticSamplingACLGraph(self) if bucketed_probabilistic else None
        )

    def freeze_captures(self) -> None:
        """Allow replay of warmed graphs without capturing new workload shapes."""
        self._capture_enabled = False
        self._counts.clear()

    def set_replay_verification(self, enabled: bool) -> None:
        self._verify_replay = enabled

    def replay_stats(self) -> dict[str, int | bool]:
        return {
            "steps": self._steps,
            "replays": self._replays,
            "captures": len(self._captures) + len(self._fixed_greedy_captures),
            "bucketed_greedy_replays": self._fixed_greedy_replays,
            "bucketed_greedy_capture_failed": bool(self._failed_greedy_buckets),
            "capture_failed": self._disabled,
            "eager_equivalence_checks": sum(self._replay_checks.values()),
            "greedy_steps": self._greedy_steps,
            "greedy_equivalence_checks": self._greedy_checks,
            **({
                "bucket_captures": len(self._probabilistic.captures),
                "bucket_capture_failures": len(self._probabilistic.failed),
                **self._probabilistic.stats,
            } if self._probabilistic is not None else {}),
        }

    def can_verify_greedy(self, batch: InputBatch) -> bool:
        if not self.enable_greedy_verification or not batch.num_draft_tokens:
            return False
        sampler = self.sampler
        idx = batch.idx_mapping_np
        return (
            not sampler.compute_nans
            and not sampler.return_sampling_mask
            and sampler.trace_replay_state is None
            and not batch.has_structured_output_reqs
            and sampler.get_logprobs_dims(idx) is None
            and not np.any(sampler.needs_logits_processing[idx])
            and np.all(sampler.sampling_states.temperature.np[idx] == 0.0)
        )

    def _verify_greedy(
        self, target_ids: torch.Tensor, batch: InputBatch, prefill_len: torch.Tensor
    ) -> SamplerOutput:
        width = self.num_speculative_steps + 1
        sampled = target_ids.new_empty((batch.num_reqs, width))
        num_sampled = target_ids.new_empty(batch.num_reqs, dtype=torch.int32)
        num_rejected = torch.empty_like(num_sampled)
        _verify_greedy_prefix[(batch.num_reqs,)](
            sampled, num_sampled, num_rejected, target_ids, batch.input_ids,
            batch.positions, batch.logits_indices, batch.expanded_local_pos,
            batch.cu_num_logits, batch.seq_lens, batch.idx_mapping,
            prefill_len, width, triton.next_power_of_2(width),
        )
        return SamplerOutput(sampled, None, None, num_sampled, num_rejected)

    def verify_greedy_ids(self, target_ids: torch.Tensor, batch: InputBatch) -> SamplerOutput:
        self._greedy_steps += 1
        return self._verify_greedy(target_ids, batch, self.sampler.req_states.prefill_len.gpu)

    def _bucketed_greedy_key(
        self, logits: torch.Tensor, batch: InputBatch, draft_logits: DraftLogitsCache | None
    ) -> tuple[int, int, torch.dtype] | None:
        if (
            not self._input_capacity
            or draft_logits is not None
            or batch.has_prefill
            or not batch.num_reqs
            or batch.input_ids.numel() > self._input_capacity
            or not logits.is_contiguous()
            or logits.dtype not in (torch.bfloat16, torch.float32)
        ):
            return None
        sampler = self.sampler
        idx = batch.idx_mapping_np
        if (
            sampler.compute_nans
            or sampler.return_sampling_mask
            or sampler.trace_replay_state is not None
            or self.watermark_key is not None
            or batch.has_structured_output_reqs
            or sampler.get_logprobs_dims(idx) is not None
            or np.any(sampler.needs_logits_processing[idx])
            or np.any(sampler.sampling_states.temperature.np[idx] != 0.0)
        ):
            return None
        rows, vocab = logits.shape
        limit = get_max_chunk_logits(vocab)
        if not rows or rows > limit:
            return None
        capacity = min(limit, max(_MIN_GREEDY_LOGIT_BUCKET, triton.next_power_of_2(rows)))
        return capacity, vocab, logits.dtype

    def _stage_greedy_inputs(
        self, static_logits: torch.Tensor, static_batch: InputBatch, prefill_len: torch.Tensor,
        logits: torch.Tensor, batch: InputBatch,
    ) -> None:
        static_logits[:logits.shape[0]].copy_(logits)
        num_reqs, num_logits = batch.num_reqs, logits.shape[0]
        fields = (
            ("input_ids", batch.input_ids.numel()),
            ("positions", batch.positions.numel()),
            ("logits_indices", num_logits),
            ("expanded_local_pos", num_logits),
            ("idx_mapping", num_reqs),
            ("seq_lens", num_reqs),
            ("cu_num_logits", num_reqs + 1),
        )
        for name, count in fields:
            getattr(static_batch, name)[:count].copy_(getattr(batch, name)[:count])
        # The prefix kernel sees zero logits for the padding requests.
        static_batch.cu_num_logits[num_reqs + 1:].copy_(
            batch.cu_num_logits[num_reqs:num_reqs + 1].expand(static_batch.num_reqs - num_reqs)
        )
        prefill_len.copy_(self.sampler.req_states.prefill_len.gpu)

    def _replay_bucketed_greedy(
        self, key: tuple[int, int, torch.dtype], logits: torch.Tensor, batch: InputBatch
    ) -> SamplerOutput | None:
        entry = self._fixed_greedy_captures.get(key)
        if entry is None:
            if (
                not self._capture_enabled
                or key in self._failed_greedy_buckets
                or len(self._fixed_greedy_captures) >= _MAX_GREEDY_GRAPHS
            ):
                return None
            try:
                capacity, vocab, _ = key
                current_prefill_len = self.sampler.req_states.prefill_len.gpu
                requests = self.sampler.sampling_states.temperature.np.size
                static_logits = logits.new_zeros((capacity, vocab))
                static_batch = replace(
                    batch,
                    num_reqs=requests,
                    input_ids=batch.input_ids.new_zeros(self._input_capacity),
                    positions=batch.positions.new_zeros(self._input_capacity),
                    logits_indices=batch.logits_indices.new_zeros(capacity),
                    expanded_local_pos=batch.expanded_local_pos.new_zeros(capacity),
                    idx_mapping=batch.idx_mapping.new_zeros(requests),
                    seq_lens=batch.seq_lens.new_zeros(requests),
                    cu_num_logits=batch.cu_num_logits.new_zeros(requests + 1),
                )
                prefill_len = torch.empty_like(current_prefill_len)
                self._stage_greedy_inputs(static_logits, static_batch, prefill_len, logits, batch)
                # Compile/warm the reduction and rejection kernel before entering capture.
                self._verify_greedy(greedy_argmax_triton(static_logits), static_batch, prefill_len)
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    output = self._verify_greedy(greedy_argmax_triton(static_logits), static_batch, prefill_len)
            except RuntimeError:
                self._failed_greedy_buckets.add(key)
                logger.exception(
                    "Could not capture DSpark greedy sampling for %d logits; using the original sampler.",
                    capacity,
                )
                return None
            entry = _GreedyCapture(graph, static_logits, static_batch, prefill_len, output)
            self._fixed_greedy_captures[key] = entry
            logger.info("Captured bucketed DSpark greedy sampling ACL graph for %d logits.", capacity)
        else:
            self._stage_greedy_inputs(entry.logits, entry.batch, entry.prefill_len, logits, batch)
        entry.graph.replay()
        self._replays += 1
        self._fixed_greedy_replays += 1
        output = self._own_output(entry.output, batch.num_reqs)
        if self._verify_replay and self._replay_checks[key] < _MAX_REPLAY_CHECKS:
            self.check_greedy_result(output, logits, batch)
            self._replay_checks[key] += 1
        return output

    @staticmethod
    def _own_output(output: SamplerOutput, num_reqs: int) -> SamplerOutput:
        # Async output processing may still hold the tensors on the next replay.
        assert output.num_sampled is not None and output.num_rejected is not None
        return replace(
            output,
            sampled_token_ids=output.sampled_token_ids[:num_reqs].clone(),
            num_sampled=output.num_sampled[:num_reqs].clone(),
            num_rejected=output.num_rejected[:num_reqs].clone(),
            num_nans=None if output.num_nans is None else output.num_nans.clone(),
        )

    def check_greedy_result(
        self, result: SamplerOutput, logits: torch.Tensor, batch: InputBatch
    ) -> None:
        expected = super().__call__(logits, batch)
        slots = torch.arange(result.sampled_token_ids.shape[1], device=logits.device)
        valid = slots.unsqueeze(0) < expected.num_sampled.unsqueeze(1)
        if not (
            torch.equal(result.num_sampled, expected.num_sampled)
            and torch.equal(result.num_rejected, expected.num_rejected)
            and torch.equal(
                result.sampled_token_ids.masked_fill(~valid, -1),
                expected.sampled_token_ids.masked_fill(~valid, -1),
            )
        ):
            raise RuntimeError("Greedy verification differs from standard sampling")
        self._greedy_checks += 1

    def _check_probabilistic_result(self, result, logits, batch, draft_logits):
        expected = super().__call__(logits, batch, draft_logits)
        columns = torch.arange(result.sampled_token_ids.shape[1], device=logits.device)
        active = columns[None, :] < expected.num_sampled[:, None]
        if not (
            torch.equal(result.num_sampled, expected.num_sampled)
            and torch.equal(result.num_rejected, expected.num_rejected)
            and torch.equal(
                result.sampled_token_ids.masked_fill(~active, -1),
                expected.sampled_token_ids.masked_fill(~active, -1),
            )
        ):
            raise RuntimeError("Bucketed probability sampling differs from eager sampling")

    def _shape_key(self, logits, batch, draft_logits):
        if self._disabled or batch.has_prefill or batch.has_structured_output_reqs:
            return None
        sampler = self.sampler
        idx = batch.idx_mapping_np
        if (
            not batch.num_reqs
            or sampler.return_sampling_mask
            or sampler.trace_replay_state is not None
            or self.watermark_key is not None
            or sampler.get_logprobs_dims(idx) is not None
            or np.any(sampler.needs_extra_logits_processing[idx])
            or not logits.is_contiguous()
            or logits.nbytes > _MAX_LOGIT_BYTES
            or logits.shape[0] > get_max_chunk_logits(logits.shape[1])
            or int(batch.cu_num_logits_np[-1]) < logits.shape[0]
            or (draft_logits is not None and draft_logits.row_mapping is not None)
        ):
            return None

        # The target sampler makes these decisions on the host. Replay can
        # reuse them, while its kernels read the current request values on device.
        states = sampler.sampling_states
        temp = states.temperature.np[idx]
        branches = (
            bool(np.any(sampler.needs_logits_processing[idx])),
            bool(np.any(sampler.may_mask_logits[idx])),
            bool(np.any((temp != 0.0) & (temp != 1.0))),
            bool(np.any(states.min_p.np[idx] != 0.0)),
            bool(np.any(states.top_k.np[idx] != states.vocab_size)),
            bool(np.any(states.top_p.np[idx] != 1.0)),
        )
        shapes = tuple(
            (tensor.shape, tensor.dtype)
            for tensor in (logits, *(getattr(batch, name) for name in _BATCH_TENSORS))
        )
        return shapes, branches

    def __call__(
        self,
        logits: torch.Tensor,
        batch: InputBatch,
        draft_logits: DraftLogitsCache | None = None,
    ) -> SamplerOutput:
        self._steps += 1
        if self._probabilistic is not None:
            bucket = self._probabilistic.key(logits, batch, draft_logits)
            if bucket is not None:
                output = self._probabilistic.run(
                    bucket, logits, batch, draft_logits, allow_capture=self._capture_enabled,
                )
                if output is None:
                    return super().__call__(logits, batch, draft_logits)
                self._replays += 1
                result = self._own_output(output, batch.num_reqs)
                if self._verify_replay and self._replay_checks[bucket] < _MAX_REPLAY_CHECKS:
                    self._check_probabilistic_result(result, logits, batch, draft_logits)
                    self._replay_checks[bucket] += 1
                return result
        greedy_key = self._bucketed_greedy_key(logits, batch, draft_logits)
        if greedy_key is not None:
            output = self._replay_bucketed_greedy(greedy_key, logits, batch)
            if output is not None:
                return output
        key = self._shape_key(logits, batch, draft_logits)
        if key is None:
            return super().__call__(logits, batch, draft_logits)

        # Request-state sampler buffers belong to the runner. The draft cache
        # is also referenced by address by the captured rejection operators.
        addresses = None if draft_logits is None else draft_logits.values.data_ptr()
        if self._captures and (
            draft_logits is not self._draft_cache or addresses != self._draft_addresses
        ):
            return super().__call__(logits, batch, draft_logits)

        # Sampler and request state use rotating UVA buffers. A captured graph
        # can only read the same backing slots that were active during capture.
        sampler = self.sampler
        states = sampler.sampling_states
        state_tensors = (
            states.temperature.gpu,
            states.min_p.gpu,
            states.top_k.gpu,
            states.top_p.gpu,
            states.seeds.gpu,
            sampler.req_states.prefill_len.gpu,
        )
        key = (*key, tuple(tensor.data_ptr() for tensor in state_tensors))
        entry = self._captures.get(key)
        if entry is None:
            if not self._capture_enabled or len(self._captures) >= _MAX_GRAPHS:
                return super().__call__(logits, batch, draft_logits)
            self._counts[key] += 1
            if self._counts[key] <= _MIN_EAGER_RUNS:
                return super().__call__(logits, batch, draft_logits)
            static_logits = logits.clone()
            static_batch = replace(
                batch, **{name: getattr(batch, name).clone() for name in _BATCH_TENSORS}
            )
            graph = torch.npu.NPUGraph()
            try:
                with torch.npu.graph(graph):
                    output = super().__call__(static_logits, static_batch, draft_logits)
            except RuntimeError:
                self._disabled = True
                logger.exception("DSpark sampling ACL graph capture failed; using eager sampling.")
                return super().__call__(logits, batch, draft_logits)
            entry = _Capture(graph, static_logits, static_batch, output, state_tensors)
            self._captures[key] = entry
            self._draft_cache = draft_logits
            self._draft_addresses = addresses
            logger.info(
                "Captured DSpark target sampling and rejection ACL graph for "
                "%d requests and %d logits.",
                batch.num_reqs,
                logits.shape[0],
            )
        else:
            entry.logits.copy_(logits)
            for name in _BATCH_TENSORS:
                getattr(entry.batch, name).copy_(getattr(batch, name))

        entry.graph.replay()
        self._replays += 1
        logger.info_once("ACL graph replay is active for DSpark target sampling and rejection.")
        output = entry.output
        if self._verify_replay and self._replay_checks[key] < _MAX_REPLAY_CHECKS:
            expected = super().__call__(logits, batch, draft_logits)
            slots = torch.arange(output.sampled_token_ids.shape[1], device=logits.device)
            valid = slots.unsqueeze(0) < expected.num_sampled.unsqueeze(1)
            if not (
                torch.equal(output.num_sampled, expected.num_sampled)
                and torch.equal(output.num_rejected, expected.num_rejected)
                and torch.equal(
                    output.sampled_token_ids.masked_fill(~valid, -1),
                    expected.sampled_token_ids.masked_fill(~valid, -1),
                )
            ):
                raise RuntimeError("Sampling ACL graph disagrees with eager on identical logits")
            self._replay_checks[key] += 1
        return self._own_output(output, batch.num_reqs)
