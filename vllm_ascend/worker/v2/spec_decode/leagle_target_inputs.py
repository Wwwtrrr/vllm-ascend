# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import PIN_MEMORY, async_tensor_h2d
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.states import RequestState

from vllm_ascend.worker.v2.block_table import AscendBlockTables
from vllm_ascend.worker.v2.input_batch import AscendInputBuffers

if TYPE_CHECKING:
    from vllm_ascend.attention.flash_attention_v3 import AscendFlashAttentionMetadataBuilder


@triton.jit
def _gather_leagle_target_block_rows(
    request_count,
    idx_mapping,
    source,
    output,
    ROW_WIDTH: tl.constexpr,
    TILE_SIZE: tl.constexpr,
):
    num_reqs = tl.load(request_count).to(tl.int32)
    if num_reqs < 0:
        return
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE_SIZE + tl.arange(0, TILE_SIZE)
    req_index = tl.load(idx_mapping + row, mask=row < num_reqs, other=0).to(tl.int32)
    block_ids = tl.load(source + req_index * ROW_WIDTH + col, mask=(row < num_reqs) & (col < ROW_WIDTH), other=0)
    tl.store(output + row * ROW_WIDTH + col, block_ids, mask=col < ROW_WIDTH)


@triton.jit
def _prepare_leagle_target_tokens(
    request_count,
    request_rows,
    query_offsets,
    logits_offsets,
    computed_tokens,
    last_sampled,
    draft_tokens,
    input_ids,
    positions,
    seq_lens,
    logits_indices,
    expanded_mapping,
    expanded_positions,
    NUM_TOKENS: tl.constexpr,
    MAX_REQUESTS: tl.constexpr,
    DRAFT_STRIDE: tl.constexpr,
    LOGITS_TILE: tl.constexpr,
    POSITION_TILE: tl.constexpr,
    HYBRID: tl.constexpr,
    MROPE_STRIDE: tl.constexpr,
):
    row = tl.program_id(0)
    num_reqs = tl.load(request_count).to(tl.int32)
    if num_reqs < 0 or row > num_reqs:
        return

    query_start = tl.load(query_offsets + row)
    if row == num_reqs:
        lanes = tl.arange(0, POSITION_TILE)
        if not HYBRID:
            for start in tl.range(num_reqs, MAX_REQUESTS, POSITION_TILE):
                req = start + lanes
                tl.store(seq_lens + req, 0, mask=req < MAX_REQUESTS)
        for start in tl.range(query_start, NUM_TOKENS, POSITION_TILE):
            token = start + lanes
            if MROPE_STRIDE > 0:
                for axis in tl.static_range(3):
                    tl.store(positions + axis * MROPE_STRIDE + token, 0, mask=token < NUM_TOKENS)
            elif not HYBRID:
                tl.store(positions + token, 0, mask=token < NUM_TOKENS)
            tl.store(input_ids + token, 0, mask=token < NUM_TOKENS)
        return

    request = tl.load(request_rows + row).to(tl.int32)
    prefill_len = tl.load(request_rows + num_reqs + row).to(tl.int32)
    computed = tl.load(computed_tokens + request)
    query_end = tl.load(query_offsets + row + 1)
    seq_len = computed + query_end - query_start
    # GDN already consumed the scalar positions and lengths before replay.
    # Text-only Qwen has zero M-RoPE delta and identical positions on all axes.
    if not HYBRID:
        tl.store(seq_lens + row, seq_len)
    if MROPE_STRIDE > 0:
        for start in tl.range(query_start, query_end, POSITION_TILE):
            token = start + tl.arange(0, POSITION_TILE)
            for axis in tl.static_range(3):
                tl.store(
                    positions + axis * MROPE_STRIDE + token, computed + token - query_start, mask=token < query_end
                )
    elif not HYBRID:
        for start in tl.range(query_start, query_end, POSITION_TILE):
            token = start + tl.arange(0, POSITION_TILE)
            tl.store(positions + token, computed + token - query_start, mask=token < query_end)

    logits_start = tl.load(logits_offsets + row)
    logits_end = tl.load(logits_offsets + row + 1)
    num_logits = logits_end - logits_start
    first_logit = query_end - num_logits
    lane = tl.arange(0, LOGITS_TILE)
    live_logit = lane < num_logits
    tl.store(logits_indices + logits_start + lane, first_logit + lane, mask=live_logit)
    tl.store(expanded_mapping + logits_start + lane, request, mask=live_logit)
    tl.store(expanded_positions + logits_start + lane, lane, mask=live_logit)

    # The normal prefill kernel has already populated prompt tokens. Match the
    # ordinary token assembly path and overwrite only generated-token slots.
    if seq_len > prefill_len:
        if seq_len - num_logits >= prefill_len:
            tl.store(input_ids + first_logit, tl.load(last_sampled + request))
        num_drafts = num_logits - 1
        draft = tl.load(draft_tokens + request * DRAFT_STRIDE + lane, mask=lane < num_drafts, other=0)
        tl.store(input_ids + query_end - num_drafts + lane, draft, mask=lane < num_drafts)


class LEagleTargetInputGraph:
    """Prepare target inputs in persistent graph buffers."""

    def __init__(
        self,
        block_tables: AscendBlockTables,
        input_buffers: AscendInputBuffers,
        req_states: RequestState | None = None,
        *,
        fa3_builders: tuple[tuple[str, "AscendFlashAttentionMetadataBuilder"], ...] = (),
        hybrid: bool = False,
        mrope_positions: torch.Tensor | None = None,
    ) -> None:
        self.block_tables = block_tables
        self.input_buffers = input_buffers
        self.req_states = req_states
        self.fa3_builders = fa3_builders
        self.hybrid = hybrid
        self.mrope_positions = mrope_positions
        max_reqs = block_tables.max_num_reqs
        self.request_metadata = torch.full(
            (1 + max_reqs * (2 if req_states is not None else 1),),
            -1,
            dtype=torch.int64,
            device=block_tables.device,
        )
        self.request_count = self.request_metadata[:1]
        self.idx_mapping = self.request_metadata[1 : max_reqs + 1]
        if req_states is not None:
            self.cu_num_logits = torch.empty(max_reqs + 1, dtype=torch.int32, device=block_tables.device)
            self.logits_indices = torch.empty_like(input_buffers.positions)
            self.expanded_idx_mapping = self.idx_mapping.new_empty(self.logits_indices.shape)
            self.expanded_local_pos = self.cu_num_logits.new_empty(self.logits_indices.shape)
            self.no_draft_local_pos = torch.zeros(max_reqs, dtype=torch.int32, device=block_tables.device)

        # Hybrid groups retain their original, independently sized tables.
        # GDN state selection and FA3 page splitting both precede replay.
        if hybrid:
            return
        self.source = block_tables.block_tables[0].gpu
        # FIA may append one synthetic request at replay. Keep its row in the
        # same allocation so FIA never has to copy live rows before replay.
        self.output = self.source.new_zeros((self.source.shape[0] + 1, self.source.shape[1]))
        block_tables.input_block_tables[0] = self.output
        block_tables.input_block_table_ptrs = block_tables._make_ptr_tensor(block_tables.input_block_tables)

    @staticmethod
    def supports(desc: BatchExecutionDescriptor) -> bool:
        return desc.cg_mode == CUDAGraphMode.FULL and desc.num_reqs is not None and desc.num_ubatches == 1

    @property
    def prepares_tokens(self) -> bool:
        return self.req_states is not None

    def stage(self, idx_mapping: np.ndarray, prefill_lens: np.ndarray) -> torch.Tensor:
        num_reqs = len(idx_mapping)
        # Pin a fresh source for each async transfer. Pack only live rows and
        # avoid capturing the rotating device pointer of the prefill-length UVA pool.
        size = 1 + num_reqs * (2 if self.prepares_tokens else 1)
        metadata_cpu = torch.empty(size, dtype=self.idx_mapping.dtype, device="cpu", pin_memory=PIN_MEMORY)
        metadata = metadata_cpu.numpy()
        metadata[0] = num_reqs
        metadata[1 : num_reqs + 1] = idx_mapping
        if self.prepares_tokens:
            metadata[num_reqs + 1 :] = prefill_lens
        self.request_metadata[:size].copy_(metadata_cpu, non_blocking=True)
        return self.idx_mapping[:num_reqs]

    def stage_logits_offsets(self, cu_num_logits: np.ndarray) -> torch.Tensor:
        return async_tensor_h2d(cu_num_logits, out=self.cu_num_logits[: len(cu_num_logits)])

    def prepare_dummy(self) -> None:
        # The caller may supply synthetic block tables for profiling.
        self.request_count.fill_(-1)

    def prepare(self, desc: BatchExecutionDescriptor) -> None:
        assert desc.num_reqs is not None
        if (req_states := self.req_states) is not None:
            _prepare_leagle_target_tokens[(desc.num_reqs + 1,)](
                self.request_count,
                self.request_metadata[1:],
                self.input_buffers.query_start_loc,
                self.cu_num_logits,
                req_states.num_computed_tokens.gpu,
                req_states.last_sampled_tokens,
                req_states.draft_tokens,
                self.input_buffers.input_ids,
                self.mrope_positions if self.mrope_positions is not None else self.input_buffers.positions,
                self.input_buffers.seq_lens,
                self.logits_indices,
                self.expanded_idx_mapping,
                self.expanded_local_pos,
                NUM_TOKENS=desc.num_tokens,
                MAX_REQUESTS=self.block_tables.max_num_reqs,
                DRAFT_STRIDE=req_states.draft_tokens.stride(0),
                LOGITS_TILE=triton.next_power_of_2(req_states.draft_tokens.shape[1] + 1),
                POSITION_TILE=256,
                HYBRID=self.hybrid,
                MROPE_STRIDE=self.mrope_positions.stride(0) if self.mrope_positions is not None else 0,
            )
        if not self.hybrid:
            row_width = self.output.shape[1]
            tile_size = 256
            # Copy the source rows without capturing the rotating host-visible block
            # count pointer. FIA uses the existing sequence lengths to bound reads.
            _gather_leagle_target_block_rows[(desc.num_reqs + 1, triton.cdiv(row_width, tile_size))](
                self.request_count, self.idx_mapping, self.source, self.output, row_width, tile_size
            )
        self.block_tables.compute_slot_mappings(
            self.idx_mapping[: desc.num_reqs],
            self.input_buffers.query_start_loc,
            self.input_buffers.positions[: desc.num_tokens],
            desc.num_tokens,
            actual_num_reqs=self.request_count,
        )
        if self.fa3_builders:
            attn_metadata = get_forward_context().attn_metadata
            assert isinstance(attn_metadata, dict)
            for layer_name, builder in self.fa3_builders:
                builder.update_scheduler_metadata(attn_metadata[layer_name])
