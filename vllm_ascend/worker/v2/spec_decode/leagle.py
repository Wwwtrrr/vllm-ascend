# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Ascend LEAGLE uses the same checkpoint and recurrence as CUDA."""

import torch
from vllm.v1.worker.gpu.spec_decode.leagle.graph import NativeLEagleGraphBackend
from vllm.v1.worker.gpu.spec_decode.leagle.speculator import LEagleSpeculator


class AscendLEagleSpeculator(LEagleSpeculator):
    """PyTorch SDPA on NPU, with native ACL FULL graphs for the drafter."""

    def configure_lm_head_quantization(self):
        mode = getattr(self.speculative_config, "leagle_lm_head_quantization", None)
        if mode is None:
            return
        if mode != "w8a8":
            raise ValueError("Ascend LEAGLE only supports w8a8 projection quantization")
        from vllm_ascend.worker.v2.spec_decode.leagle_quant import AscendLEagleInt8Head

        release = getattr(self.speculative_config, "leagle_release_quantized_source", False)
        if self.model.candidate_head_enabled:
            self.model.set_quantized_candidate_head(
                AscendLEagleInt8Head(self.model.candidate_head.up_proj.weight),
                release_source=release,
            )
            return
        self.model.set_quantized_lm_head(AscendLEagleInt8Head(self.model.lm_head.weight), release_source=release)

    def create_graph_backend(self):
        return NativeLEagleGraphBackend(torch.npu, self.device, torch.npu.NPUGraph)

    def init_cudagraph_manager(self, cudagraph_mode):
        super().init_cudagraph_manager(cudagraph_mode)
        if self.graph_runner is None or self.execution is None:
            return
        from vllm_ascend import envs

        if envs.VLLM_ASCEND_LEAGLE_L2:
            from vllm_ascend.worker.v2.spec_decode.leagle_l2 import maybe_enable_l2

            self.graph_runner.execution = maybe_enable_l2(self.execution)

    def create_rmsnorm_impl(self):
        def rms_norm(hidden, weight, epsilon):
            flattened = hidden.reshape(-1, hidden.shape[-1]).contiguous()
            return torch.ops.npu.npu_rms_norm(flattened, weight, epsilon)[0].view_as(hidden)

        return rms_norm

    def create_add_rmsnorm_impl(self):
        op = getattr(torch.ops.npu, "npu_add_rms_norm", None)
        if op is None:
            return None

        def add_rms_norm(hidden, update, weight, epsilon):
            normalized, _, summed = op(
                hidden.reshape(-1, hidden.shape[-1]).contiguous(),
                update.reshape(-1, update.shape[-1]).contiguous(),
                weight,
                epsilon,
            )
            return summed.view_as(hidden), normalized.view_as(hidden)

        return add_rms_norm

    def create_swiglu_impl(self):
        import torch_npu

        return getattr(torch_npu, "npu_swiglu", None)
