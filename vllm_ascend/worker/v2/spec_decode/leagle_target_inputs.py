# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import torch
from vllm.config import CUDAGraphMode
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.worker.v2.block_table import AscendBlockTables
from vllm_ascend.worker.v2.input_batch import AscendInputBuffers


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


class LEagleTargetInputGraph:
    """Write dense FIA KV inputs into the target graph's persistent buffers."""

    def __init__(self, block_tables: AscendBlockTables, input_buffers: AscendInputBuffers) -> None:
        self.block_tables = block_tables
        self.input_buffers = input_buffers
        self.request_metadata = torch.full(
            (block_tables.max_num_reqs + 1,), -1, dtype=torch.int64, device=block_tables.device
        )
        self.request_count = self.request_metadata[:1]
        self.idx_mapping = self.request_metadata[1:]

        self.source = block_tables.block_tables[0].gpu
        # FIA may append one synthetic request at replay. Keep its row in the
        # same allocation so FIA never has to copy live rows before replay.
        self.output = self.source.new_zeros((self.source.shape[0] + 1, self.source.shape[1]))
        block_tables.input_block_tables[0] = self.output
        block_tables.input_block_table_ptrs = block_tables._make_ptr_tensor(block_tables.input_block_tables)

    @staticmethod
    def supports(desc: BatchExecutionDescriptor) -> bool:
        return desc.cg_mode == CUDAGraphMode.FULL and desc.num_reqs is not None and desc.num_ubatches == 1

    def stage(self, idx_mapping: np.ndarray) -> torch.Tensor:
        num_reqs = len(idx_mapping)
        # Replace the ordinary request-index H2D with one copy of the count
        # and the same live indices. Give each in-flight transfer its own source.
        metadata_cpu = torch.empty(num_reqs + 1, dtype=self.idx_mapping.dtype, device="cpu", pin_memory=PIN_MEMORY)
        metadata = metadata_cpu.numpy()
        metadata[0] = num_reqs
        metadata[1:] = idx_mapping
        self.request_metadata[: num_reqs + 1].copy_(metadata_cpu, non_blocking=True)
        return self.idx_mapping[:num_reqs]

    def prepare_dummy(self) -> None:
        # The caller may supply synthetic block tables for profiling.
        self.request_count.fill_(-1)

    def prepare(self, desc: BatchExecutionDescriptor) -> None:
        assert desc.num_reqs is not None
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
