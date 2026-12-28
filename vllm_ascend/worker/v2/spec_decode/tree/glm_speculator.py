# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
from typing import Any

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.logger import logger
from vllm.v1.worker.gpu.input_batch import InputBatch

from vllm_ascend.attention.tree_attention.common_tree import TreeShape, get_glm_tree_spec_config
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import (
    AscendDFlashSpeculator,
)
from vllm_ascend.worker.v2.spec_decode.tree.head import MegaTreeHead
from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeLayout


class AscendGlmDFlash2TreeSpeculator(AscendDFlashSpeculator):
    """Run one DFlash2 draft forward and publish a MegaTree proposal."""

    _speculator_name = "DFlash2Tree"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        if self.use_local_argmax_reduction:
            raise ValueError("MegaTree requires use_local_argmax_reduction=False")

        tree_cfg = get_glm_tree_spec_config(vllm_config)
        assert tree_cfg is not None and tree_cfg.budget is not None
        self.tree_shape = TreeShape(self.num_speculative_steps, tree_cfg.budget)
        self.candidate_size = tree_cfg.candidate_size
        self._logged_draft_batches: set[tuple[int, bool]] = set()
        logger.info("GLM DSA MegaTree W16: deterministic draft, raw scores, target-only sampling")
        budget = self.tree_shape.draft_node_budget
        self.tree_builder: MegaTreeHead
        # Persistent so FULL replay can update hidden without re-entering Python.
        self._draft_hidden_buf = torch.empty(
            self.max_num_reqs * self.tree_shape.draft_query_width,
            self.hidden_size,
            dtype=self.dtype,
            device=device,
        )
        # W16 uses the same 15 token IDs as the upstream DFlash2 proposer.
        # Keep all graph outputs in persistent request-major buffers.
        if self.draft_tokens.shape != (self.max_num_reqs, budget):
            raise ValueError("Expected a W16 DFlash2 draft token buffer")
        self._proposal_layout = TreeLayout.for_requests(self.draft_tokens)
        self.tree = self._view_tree_layout(self.max_num_reqs)
        logger.info(
            "MegaTree enabled: depth=%d candidates=%d budget=%d",
            self.tree_shape.draft_depth,
            self.candidate_size,
            budget,
        )

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        # The fixed-width draft is captured directly. Keep the native model
        # loader and sharing hooks while avoiding a separate RoPE trace.
        config = self.vllm_config
        self.vllm_config = copy.copy(config)
        self.vllm_config.compilation_config = copy.copy(config.compilation_config)
        self.vllm_config.compilation_config.mode = CompilationMode.NONE
        try:
            return super().load_draft_model(target_model, target_attn_layer_names)
        finally:
            self.vllm_config = config

    def load_model(self, target_model: nn.Module) -> None:
        super().load_model(target_model)
        self.tree_builder = MegaTreeHead(self.model, self.candidate_size)

    def set_attn(
        self,
        model_state: Any,
        kv_cache_config: Any,
        block_tables: Any,
        target_input_buffers: Any,
        target_attn_groups: Any,
        kernel_block_sizes: list[int] | None = None,
    ) -> None:
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
            kernel_block_sizes=kernel_block_sizes,
        )
        # DFlash.propose builds the active graph's FA3 tiling once after context preparation.
        self.supports_decode_metadata_update = False

    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        if num_speculative_tokens not in (None, 0, self.tree_shape.draft_depth):
            raise ValueError(
                "Tree speculation requires a fixed draft depth; dynamic speculative token counts are not supported."
            )
        self._draft_graph_used = False
        tokens = super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            dp_sync_state,
            dummy_run,
            skip_attn_for_dummy_run,
            mm_inputs,
            is_profile=is_profile,
            num_speculative_tokens=num_speculative_tokens,
        )
        if num_speculative_tokens == 0:
            # Upstream skips proposals when the remaining output budget needs
            # no drafts. Its context-only pass still updates the drafter KV.
            return tokens
        # The draft graph replays forward + tree build as one graph; the
        # eager path builds inside _generate_draft. The tree rows are ready
        # either way; slice the actual request count into the layout.
        if not dummy_run:
            key = (input_batch.num_reqs, self._draft_graph_used)
            if key not in self._logged_draft_batches:
                logger.info("GLM DFlash2 tree proposal: %d requests, graph=%s", *key)
                self._logged_draft_batches.add(key)
            self.tree = self._view_tree_layout(input_batch.num_reqs)
            return self.tree.tokens
        return tokens

    def _prepare_graph_replay(
        self,
        input_batch,
        num_graph_reqs,
        last_hidden_states,
        aux_hidden_states,
        num_rejected,
        dummy_run,
    ) -> None:
        self._draft_graph_used = True
        self._store_hidden_states(input_batch.num_tokens, last_hidden_states, aux_hidden_states)
        self.prepare_context_anchor(input_batch.num_reqs, input_batch.query_start_loc, num_rejected)
        self._precompute_context_kv(0, input_batch.num_tokens, dummy_run)

    def capture(self) -> None:
        logger.info("Capturing model for %s speculator...", self._speculator_name)
        self.sample_indices.zero_()
        self.sample_pos.zero_()
        self.sample_idx_mapping.fill_(-1)
        self.query_cudagraph_manager.capture(
            self._generate_draft,
            self.input_buffers,
            self.block_tables,
            self.attn_groups,
            self.kv_cache_config,
            self.max_model_len,
            causal=self._group_causal,
            # Tree stages context eagerly in _prepare_graph_replay; the draft
            # graph captures the query forward plus the fused tree build.
            prepare_forward=lambda num_reqs, attn_metadata: None,
            progress_bar_desc=f"Capturing {self._speculator_name.lower()} CUDA graphs",
        )

    def _build_tree_from_draft_hidden_states(self, num_reqs: int) -> None:
        """Project the DFlash2 candidate lattice and build the next tree."""
        depth = self.tree_shape.draft_depth
        num_sample = num_reqs * depth
        hidden = self._draft_hidden_buf[self.sample_indices[:num_sample]]
        query_ids = self.input_buffers.input_ids[: num_reqs * self.num_query_per_req]
        root_token_ids = query_ids.view(num_reqs, self.num_query_per_req)[:, 0]
        # Both temperature modes use the original DFlash2 candidate lattice.
        self.tree = self.tree_builder.build_layout(
            hidden.view(num_reqs, depth, -1),
            root_token_ids,
            self._view_tree_layout(num_reqs),
        )

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        """Draft forward plus tree build, captured as one FULL graph.

        The captured graph builds the tree on its padded request count; the
        build is per-request independent, so rows past the batch are inert
        and propose slices the actual count into the layout.
        """
        hidden = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        self._draft_hidden_buf[:num_tokens_padded].copy_(hidden)
        self._build_tree_from_draft_hidden_states(num_reqs)

    def _view_tree_layout(self, num_reqs: int) -> TreeLayout:
        """Limit the captured batch to the live rows without copying."""
        return self._proposal_layout.gather(slice(num_reqs))
