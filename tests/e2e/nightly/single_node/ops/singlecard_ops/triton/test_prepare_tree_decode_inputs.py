# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.v1.worker.gpu.input_batch import combine_sampled_and_draft_tokens, expand_idx_mapping, prepare_pos_seq_lens

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.tree_test_utils import i32
from vllm_ascend.worker.v2.spec_decode.tree_utils.tree import AscendSpecTreeInputs


@pytest.mark.parametrize("sampled", [0, 1])
def test_decode_inputs_with_reordered_requests_and_short_logits(sampled):
    mapping = torch.tensor([2, 0], dtype=torch.int64, device="npu")
    query_starts = i32([0, 5, 9])
    logit_starts = i32([0, 5, 8])
    positions = torch.full((11,), -1, dtype=torch.int64, device="npu")
    seq_lens = i32([-1] * 4)
    inputs = i32([-1] * 11)
    drafts = torch.tensor([[10, 11, 12, 13, 14], [-1] * 5, [30, 31, 32, 33, 34]], dtype=torch.int64, device="npu")
    parents = i32([-1, *range(15)]).repeat(3, 1)
    parents[0, :5] = i32([-1, 0, 0, 0, 0])
    parents[2, :5] = i32([-1, 0, 0, 1, 2])

    prepare_pos_seq_lens(mapping, query_starts, i32([3, 0, 9]), positions, seq_lens)
    expanded, local = expand_idx_mapping(mapping, 8, logit_starts, 16)
    logits = combine_sampled_and_draft_tokens(
        inputs,
        mapping,
        torch.tensor([[7], [8], [9]], dtype=torch.int64, device="npu"),
        query_starts,
        seq_lens,
        i32([3, 0, 8]),
        drafts,
        logit_starts,
        num_logits=8,
        num_new_sampled_tokens=sampled,
    )
    # Slot mapping consumes the linear positions before the tree applies.
    assert positions.cpu().tolist() == [9, 10, 11, 12, 13, 3, 4, 5, 6, -1, -1]
    batch = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=2,
        num_draft_tokens=6,
        idx_mapping=mapping,
        query_start_loc=query_starts,
        cu_num_logits=logit_starts,
        positions=positions,
    )
    AscendSpecTreeInputs(parents, SimpleNamespace(), track_visibility=True).apply(batch, dummy_run=False)

    # The short row's causal prefix keeps its position and its tree starts at
    # the first logit. Discarded children fall back to the linear chain.
    assert positions.cpu().tolist() == [9, 10, 10, 11, 11, 3, 4, 5, 5, -1, -1]
    assert batch.spec_tree_parents[:, :5].cpu().tolist() == [[-1, 0, 0, 1, 2], [-1, 0, 0, 2, 3]]
    visibility = torch.zeros((15, 15), dtype=torch.bool)
    visibility[0, 0] = visibility[1, 1] = True
    torch.testing.assert_close(batch.spec_tree_visibility[1].cpu(), visibility)
    assert seq_lens.cpu().tolist() == [14, 7, 0, 0]
    assert expanded.cpu().tolist() == [2] * 5 + [0] * 3
    assert local.cpu().tolist() == [0, 1, 2, 3, 4, 0, 1, 2]
    assert logits.cpu().tolist() == [0, 1, 2, 3, 4, 6, 7, 8]
    first = [9, 30, 31, 32, 33] if sampled else [30, 31, 32, 33, 34]
    second = [7, 10, 11] if sampled else [10, 11, 12]
    assert inputs.cpu().tolist() == first + [-1] + second + [-1, -1]
