# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.tree_test_utils import (
    assert_tree_row,
    empty_layout,
    reference_tree,
)
from vllm_ascend.ops.triton.spec_decode.tree.mega_tree import (
    build_tree_from_sorted_child_scores,
    build_tree_layout_from_sorted_child_scores,
)


@pytest.fixture(scope="module")
def sorted_candidates():
    depth, candidates = 15, 64
    ids = torch.arange(depth * candidates, dtype=torch.int32).view(1, depth, candidates)
    ranks = torch.arange(candidates).view(1, 1, 1, candidates)
    parent_slots = torch.arange(candidates).view(1, 1, candidates, 1)
    levels = torch.arange(depth).view(1, depth, 1, 1)
    # Sorted negative edge scores keep cumulative scores exact in FP32.
    scores = (-1024 * (ranks + 1) - 8 * parent_slots - levels).float()
    slots = (candidates - 1 - ranks).expand_as(scores).int().contiguous()
    return ids.tolist()[0], scores.tolist()[0], slots.tolist()[0], ids.npu(), scores.npu(), slots.npu()


@pytest.mark.parametrize("budget", range(1, 129))
def test_best_first_tree_matches_heap_reference(budget, sorted_candidates):
    ids, scores, slots, device_ids, device_scores, device_slots = sorted_candidates
    child_count = 32 if budget <= 32 else 64
    layout = empty_layout(1, budget)
    child_scores = device_scores[..., :child_count].contiguous()
    child_slots = device_slots[..., :child_count].contiguous()
    result = build_tree_layout_from_sorted_child_scores(device_ids, child_scores, child_slots, layout)

    expected = reference_tree(ids, scores, slots, budget, child_count)
    assert_tree_row(result, 0, expected)
    assert result.num_nodes.cpu().tolist() == [budget]

    if budget in (1, 32, 33, 128):
        # Qwen supplies caller-owned buffers and stores parents after a root slot.
        tokens, _, expected_parents, *_ = expected
        output_tokens = torch.empty_like(layout.tokens)
        parents = torch.full((1, budget + 1), -1, dtype=torch.int32, device=device_ids.device)
        build_tree_from_sorted_child_scores(device_ids, child_scores, child_slots, output_tokens, parents)
        assert output_tokens.cpu().tolist() == [tokens]
        assert parents.cpu().tolist() == [[-1, *expected_parents]]
