#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend embed_tokensect.
#
"""CPU-only tests for Qwen3 DSpark weight loading."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

import vllm_ascend.models.qwen3_dspark as qwen3_dspark
from vllm_ascend.models import qwen3_dflash2
from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM
from vllm_ascend.ops.vocab_parallel_embedding import AscendLogitsProcessor, VocabParallelMode


class TestQwen3DSparkWeightLoading:
    """Tests for Qwen3 DSpark weight loading."""

    def test_rotates_only_fc_weights(self) -> None:
        """Post-processing rotates FC weights while preserving draft-owned vocab weights."""
        model_cls = qwen3_dspark.AscendQwen3DSparkForCausalLM
        model = model_cls.__new__(model_cls)
        nn.Module.__init__(model)
        model.model = nn.Module()
        model.model.fc = nn.Linear(2, 2, bias=False)
        model.model.embed_tokens = nn.Embedding(2, 2)
        model.lm_head = nn.Linear(2, 2, bias=False)
        model.has_own_embed_tokens = model.has_own_lm_head = True
        rotation_matrix = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        fc_weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        model.model.fc.weight.data.copy_(fc_weight)
        embed_before = model.model.embed_tokens.weight.detach().clone()
        head_before = model.lm_head.weight.detach().clone()
        config = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=SimpleNamespace()), additional_config={})
        with (
            patch.object(qwen3_dspark, "get_rotation_path", return_value="quarot.safetensors"),
            patch.object(qwen3_dspark, "get_rotation_matrix", return_value=rotation_matrix) as rotation_loader,
        ):
            model.post_process(config)
        rotation_loader.assert_called_once_with("quarot.safetensors")
        torch.testing.assert_close(model.model.fc.weight, fc_weight @ rotation_matrix)
        torch.testing.assert_close(model.model.embed_tokens.weight, embed_before)
        torch.testing.assert_close(model.lm_head.weight, head_before)


def test_w8a8_draft_projection_preserves_shared_target_head_and_vocab_gather(monkeypatch):
    target_head = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    target_head.quant_method = UnquantizedEmbeddingMethod()
    target_head.tp_size = 2
    target_head.parallel_mode = VocabParallelMode.STANDARD
    target_head.shard_indices = object()
    target_weight = target_head.weight.detach().clone()
    draft_cls = qwen3_dspark.AscendQwen3DSparkForCausalLM
    draft = draft_cls.__new__(draft_cls)
    nn.Module.__init__(draft)
    draft.model = nn.Module()
    draft.model.fc = nn.Identity()
    draft.lm_head = target_head

    processor = AscendLogitsProcessor.__new__(AscendLogitsProcessor)
    nn.Module.__init__(processor)
    processor.head_dtype = torch.bfloat16
    processor.logits_as_input = False
    processor.org_vocab_size = 120
    processor.scale = 0.5
    processor.soft_cap = None
    processor._gather_logits = lambda logits: torch.cat((logits, logits + 1), dim=-1)
    draft.logits_processor = processor
    monkeypatch.setattr(qwen3_dspark, "align_draft_weights", lambda *_: None)

    projected = []

    class FakeInt8Projection(nn.Module):
        def __init__(self, weight):
            super().__init__()
            torch.testing.assert_close(weight, target_weight)

        def forward(self, hidden_states):
            projected.append(hidden_states.shape)
            return hidden_states.new_ones((hidden_states.shape[0], 64))

    monkeypatch.setattr(qwen3_dspark, "AscendLEagleInt8Head", FakeInt8Projection)
    draft.post_process(SimpleNamespace(additional_config={"dspark_lm_head_quantization": "w8a8"}))
    hidden = torch.zeros(7, 32, dtype=torch.bfloat16)
    expected = torch.cat((hidden.new_full((7, 64), 0.5), hidden.new_ones((7, 56))), dim=-1)
    torch.testing.assert_close(draft.compute_draft_logits(hidden), expected)
    assert projected == [hidden.shape]
    assert draft.lm_head is not target_head
    assert isinstance(target_head.quant_method, UnquantizedEmbeddingMethod)
    torch.testing.assert_close(target_head.weight, target_weight)


@pytest.mark.parametrize("model_cls", [qwen3_dspark.AscendQwen3DSparkForCausalLM, DFlash2Qwen3ForCausalLM])
def test_quarot_loads_missing_target_vocab_shards(tmp_path, model_cls) -> None:
    embed_name = "language_model.model.embed_tokens.weight"
    head_name = "language_model.lm_head.weight"
    shard_name = "model-00001-of-00001.safetensors"
    target_weight = torch.arange(8, dtype=torch.float32).view(4, 2)
    save_file({embed_name: target_weight, head_name: target_weight + 10}, tmp_path / shard_name)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {embed_name: shard_name, head_name: shard_name}}),
        encoding="utf-8",
    )
    rotation = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
    rotation_path = tmp_path / "rotation.safetensors"
    save_file({"global_rotation": rotation}, rotation_path)

    model = model_cls.__new__(model_cls)
    nn.Module.__init__(model)
    model.config = SimpleNamespace()
    model.rotation_path = rotation_path
    model.target_model_path = tmp_path
    model.enable_confidence_head = False
    model.model = SimpleNamespace(embed_tokens=nn.Linear(2, 3, bias=False), fc=nn.Linear(2, 2, bias=False))
    model.lm_head = nn.Linear(2, 3, bias=False)
    for layer in (model.model.embed_tokens, model.lm_head):
        layer.weight.data.fill_(99)
        layer.shard_indices = SimpleNamespace(org_vocab_start_index=1, org_vocab_end_index=3)

    original_embed, original_head = model.model.embed_tokens, model.lm_head

    def vocab_layer(vocab_size, hidden_size, params_dtype):
        layer = nn.Linear(hidden_size, 3, bias=False, dtype=params_dtype)
        layer.shard_indices = SimpleNamespace(org_vocab_start_index=1, org_vocab_end_index=3)
        layer.quant_method = SimpleNamespace(process_weights_after_loading=lambda layer: None)
        return layer

    config = SimpleNamespace(
        model_config=SimpleNamespace(model=str(tmp_path), hf_text_config=SimpleNamespace(vocab_size=4, hidden_size=2)),
        additional_config={},
    )
    with (
        patch.object(qwen3_dspark, "get_rotation_path", return_value=rotation_path),
        patch.object(qwen3_dflash2, "get_rotation_path", return_value=rotation_path),
        patch.object(qwen3_dspark, "VocabParallelEmbedding", side_effect=vocab_layer),
        patch.object(qwen3_dspark, "ParallelLMHead", side_effect=vocab_layer),
    ):
        model.post_process(config)
    assert model.model.embed_tokens is not original_embed
    assert model.lm_head is not original_head
    torch.testing.assert_close(original_embed.weight, torch.full((3, 2), 99.0))
    torch.testing.assert_close(original_head.weight, torch.full((3, 2), 99.0))

    for layer, weight in ((model.model.embed_tokens, target_weight), (model.lm_head, target_weight + 10)):
        expected = torch.cat((weight[1:3] @ rotation.T, torch.zeros(1, 2)))
        torch.testing.assert_close(layer.weight, expected)
    assert model.has_own_embed_tokens
    assert model.has_own_lm_head
