# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import combine_sampled_and_draft_tokens, expand_idx_mapping, prepare_pos_seq_lens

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
            idx_mapping = preparation.stage(np.array(indices, dtype=np.int64), np.zeros(len(indices), dtype=np.int32))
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


@pytest.mark.parametrize("width", [8, 16])
def test_hybrid_leagle_target_graph_replays_text_positions_and_slots(width):
    device = torch.device("npu", 0)
    torch.npu.set_device(device)
    tables = AscendBlockTables([256, 128], 1, width, [1, 3], device, slot_mapping_enabled=[False, True])
    original_rows = [table.data_ptr() for table in tables.input_block_tables]
    tables.block_tables[1].gpu[0, :3].copy_(torch.tensor([2, 5, 1], dtype=torch.int32))
    inputs = AscendInputBuffers(1, width, device)
    mrope = torch.full((3, width + 1), -1, dtype=torch.int64, device=device)
    computed = torch.zeros(1, dtype=torch.int32, device=device)
    states = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(gpu=computed),
        last_sampled_tokens=torch.tensor([[10]], device=device),
        draft_tokens=torch.arange(11, 10 + width, device=device).unsqueeze(0),
    )
    preparation = LEagleTargetInputGraph(tables, inputs, states, hybrid=True, mrope_positions=mrope)
    assert original_rows == [table.data_ptr() for table in tables.input_block_tables]
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, num_tokens=width, num_reqs=1)
    graph = torch.npu.NPUGraph()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        stream.wait_stream(torch.npu.default_stream())
        preparation.prepare(desc)
        with torch.npu.graph(graph, stream=stream):
            preparation.prepare(desc)

        # A partial acceptance, then a complete one, crossing a KV page.
        for count in (120, 122, 122 + width):
            computed.fill_(count)
            inputs.input_ids.zero_()
            inputs.query_start_loc.copy_(torch.tensor([0, width, width], dtype=torch.int32))
            idx = preparation.stage(np.array([0], dtype=np.int64), np.array([110], dtype=np.int32))
            preparation.stage_logits_offsets(np.array([0, width], dtype=np.int32))
            prepare_pos_seq_lens(idx, inputs.query_start_loc, computed, inputs.positions, inputs.seq_lens)
            expected = torch.zeros_like(tables.slot_mappings)
            tables.compute_slot_mappings(idx, inputs.query_start_loc, inputs.positions, width, out=expected)
            graph.replay()
            torch.testing.assert_close(tables.slot_mappings.cpu(), expected.cpu())
            assert inputs.seq_lens.tolist() == [count + width]
            assert inputs.input_ids.tolist() == list(range(10, 10 + width))
            assert mrope.tolist() == [list(range(count, count + width)) + [-1]] * 3
            assert preparation.logits_indices.tolist() == list(range(width))

        preparation.prepare_dummy()
        mrope.fill_(-1)
        graph.replay()
        assert (mrope.cpu() == -1).all()


def test_target_token_preparation_matches_graph_external_kernels_across_replays():
    device = torch.device("npu", 0)
    torch.npu.set_device(device)
    tables = AscendBlockTables([128], 3, 12, [3], device)
    inputs = AscendInputBuffers(3, 12, device)
    computed = torch.tensor([5, 130, 2], dtype=torch.int32, device=device)
    prefill_lens = torch.tensor([6, 134, 2], dtype=torch.int32)
    states = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(gpu=computed),
        last_sampled_tokens=torch.tensor([[10], [20], [30]], device=device),
        draft_tokens=torch.tensor([[11, 12], [21, 22], [31, 32]], device=device),
    )
    preparation = LEagleTargetInputGraph(tables, inputs, states)
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, num_tokens=8, num_reqs=3)
    graph = torch.npu.NPUGraph()
    stream = torch.npu.Stream()
    prefill_lens_device = prefill_lens.to(device)
    with torch.npu.stream(stream):
        stream.wait_stream(torch.npu.default_stream())
        preparation.prepare(desc)
        with torch.npu.graph(graph, stream=stream):
            preparation.prepare(desc)

        # First test a batch with decode, prompt tail, and prefill. Then replay
        # the same bucket with a single request and a synthetic FIA padding row.
        for indices, query_offsets, logits_offsets in (
            ([2, 0, 1], [0, 3, 5, 8, 8], [0, 3, 5, 6]),
            ([2], [0, 1, 8, 1, 1], [0, 1]),
        ):
            num_logits = logits_offsets[-1]
            real_tokens = query_offsets[len(indices)]
            inputs.query_start_loc.copy_(torch.tensor(query_offsets, dtype=torch.int32))
            inputs.input_ids.fill_(99)
            inputs.positions.fill_(127)
            inputs.seq_lens.fill_(123)
            idx_mapping = preparation.stage(np.array(indices, dtype=np.intp), prefill_lens.numpy()[indices])
            cu_num_logits = preparation.stage_logits_offsets(np.array(logits_offsets, dtype=np.int32))

            expected_ids = torch.zeros_like(inputs.input_ids)
            expected_ids[:real_tokens].fill_(99)
            expected_pos = torch.zeros_like(inputs.positions)
            expected_lens = torch.empty_like(inputs.seq_lens)
            prepare_pos_seq_lens(idx_mapping, inputs.query_start_loc, computed, expected_pos, expected_lens)
            expected_logits = combine_sampled_and_draft_tokens(
                expected_ids,
                idx_mapping,
                states.last_sampled_tokens,
                inputs.query_start_loc,
                expected_lens,
                prefill_lens_device,
                states.draft_tokens,
                cu_num_logits,
                num_logits,
            )
            expected_mapping, expected_local_pos = expand_idx_mapping(idx_mapping, num_logits, cu_num_logits, 3)

            graph.replay()
            torch.testing.assert_close(inputs.input_ids[:8].cpu(), expected_ids[:8].cpu())
            torch.testing.assert_close(inputs.positions[:8].cpu(), expected_pos[:8].cpu())
            torch.testing.assert_close(inputs.seq_lens.cpu(), expected_lens.cpu())
            torch.testing.assert_close(preparation.logits_indices[:num_logits].cpu(), expected_logits.cpu())
            torch.testing.assert_close(preparation.expanded_idx_mapping[:num_logits].cpu(), expected_mapping.cpu())
            torch.testing.assert_close(preparation.expanded_local_pos[:num_logits].cpu(), expected_local_pos.cpu())
