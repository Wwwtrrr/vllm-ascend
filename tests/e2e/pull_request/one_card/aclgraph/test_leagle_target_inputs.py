# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import torch
import torch_npu  # noqa: F401
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.worker.v2.block_table import AscendBlockTables
from vllm_ascend.worker.v2.input_batch import AscendInputBuffers
from vllm_ascend.worker.v2.spec_decode.leagle_target_inputs import LEagleTargetInputGraph


def test_target_input_full_graph_replays_with_fewer_requests_and_fia_padding():
    device = torch.device("npu", 0)
    torch.npu.set_device(device)
    tables = AscendBlockTables([128], 3, 12, [3], device)
    inputs = AscendInputBuffers(3, 12, device)
    preparation = LEagleTargetInputGraph(tables, inputs)
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, num_tokens=8, num_reqs=3)
    graph = torch.npu.NPUGraph()
    stream = torch.npu.Stream()

    source_rows = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.int32)
    preparation.source.copy_(source_rows)
    with torch.npu.stream(stream):
        stream.wait_stream(torch.npu.default_stream())
        preparation.prepare(desc)
        with torch.npu.graph(graph, stream=stream):
            preparation.prepare(desc)

        # Exercise the extra FIA row at full request capacity and a synthetic
        # request followed by unused offsets when the batch shrinks.
        for indices, query_offsets in (
            ([2, 0, 1], [0, 2, 4, 8, 8]),
            ([2, 0, 1], [0, 1, 3, 5, 8]),
            ([1], [0, 3, 8, 3, 3]),
        ):
            inputs.query_start_loc.copy_(torch.tensor(query_offsets, dtype=torch.int32))
            inputs.positions[:8].copy_(torch.tensor([127, 128, 0, 1, 128, 129, 130, 257]))
            idx_mapping = preparation.stage(np.array(indices, dtype=np.int64))
            expected_slots = torch.empty_like(tables.slot_mappings)
            tables.compute_slot_mappings(idx_mapping, inputs.query_start_loc, inputs.positions, 8, out=expected_slots)
            expected_rows = torch.zeros_like(preparation.output, device="cpu")
            expected_rows[: len(indices)] = source_rows[indices]

            graph.replay()
            torch.testing.assert_close(tables.slot_mappings.cpu(), expected_slots.cpu())
            torch.testing.assert_close(preparation.output.cpu(), expected_rows)

        # Dummy profiling retains the KV inputs built by its ordinary path.
        preparation.prepare_dummy()
        preparation.output.fill_(9)
        tables.slot_mappings.fill_(-1)
        graph.replay()
        torch.testing.assert_close(preparation.output.cpu(), torch.full_like(expected_rows, 9))
        torch.testing.assert_close(tables.slot_mappings.cpu(), torch.full((1, 12), -1, dtype=torch.int32))
