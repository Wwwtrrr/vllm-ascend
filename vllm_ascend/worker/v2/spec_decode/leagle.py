# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Ascend LEAGLE uses the same checkpoint and recurrence as CUDA."""

import torch
from vllm.logger import logger
from vllm.v1.worker.gpu.spec_decode.leagle.graph import NativeLEagleGraphBackend
from vllm.v1.worker.gpu.spec_decode.leagle.speculator import LEagleSpeculator


def _probe_dispatch(device):
    """Check the exact pinned copy and event APIs before any graph capture."""
    backend = torch.get_device_module(device)
    if backend.current_device() != device.index:
        return False
    event = backend.Event()
    for dtype in (torch.int32, torch.int64):
        src = torch.ones(2, dtype=dtype, device=device)
        host = torch.empty(src.shape, dtype=dtype, device="cpu", pin_memory=True)
        if not host.is_pinned():
            return False
        host.copy_(src, non_blocking=True)
        event.record()
        event.synchronize()
        if host.tolist() != [1, 1]:
            return False
        dst = torch.zeros_like(src)
        dst.copy_(host, non_blocking=True)
        if not torch.equal(dst, src):
            return False
    return True


def _probe_scatter(scatter, device, width):
    """Exercise the local row width, a reordered index and an untouched row."""
    dst = torch.zeros((3, width), dtype=torch.bfloat16, device=device)
    rows = torch.tensor([2, 0], device=device, dtype=torch.long)
    src = torch.tensor([1, 2, 3], dtype=dst.dtype, device=device)[:, None].expand_as(dst).contiguous()
    gather = torch.tensor([1, 2], device=device, dtype=torch.long)
    scatter(dst, rows.view(-1, 1), src.index_select(0, gather))
    expected = torch.tensor([3, 0, 2], dtype=dst.dtype, device=device)
    return torch.equal(dst, expected[:, None].expand_as(dst).contiguous())


def _prepare_scatter(execution, ops):
    device = execution.features.device
    scatter = getattr(ops, "npu_scatter_nd_update_", None)
    if not callable(scatter) or execution.features.dtype != torch.bfloat16:
        return False
    backend = torch.get_device_module(device)
    if backend.current_device() != device.index:
        return False
    if hasattr(backend, "is_bf16_supported") and not backend.is_bf16_supported():
        return False
    widths = set()
    for layers in (execution.prefix_storage, execution.new_kv):
        for pair in layers:
            for t in pair:
                if t.device != device or t.ndim != 4 or t.dtype != torch.bfloat16:
                    return False
                # torch_npu exposes NCHW/ND as names or numeric ids.
                if ops.get_npu_format(t) not in ("NCHW", "ND", 0, 2):
                    return False
                widths.add(t.size(-1))
    if not widths or min(widths) <= 0 or not all(_probe_scatter(scatter, device, d) for d in sorted(widths)):
        return False
    return execution.prepare_flat_kv_update(scatter)


class AscendLEagleSpeculator(LEagleSpeculator):
    """PyTorch SDPA on NPU, with native ACL FULL graphs for the drafter."""

    supports_rank_local_pd = True

    @staticmethod
    def validate_transfer(config):
        transfer = config.kv_transfer_config
        extra = transfer.kv_connector_extra_config or {}
        direct = extra.get("leagle_transfer_draft_kv", True)
        if not isinstance(direct, bool):
            raise ValueError("LEAGLE PD leagle_transfer_draft_kv must be a boolean")
        if direct and not hasattr(LEagleSpeculator, "supports_rank_local_pd"):
            raise ValueError("LEAGLE PD draft KV requires the matching vLLM branch")
        # The context is produced after target forward, so a layerwise push
        # would publish before the corresponding LEAGLE pages have been filled.
        if (
            transfer.kv_connector != "MooncakeConnectorV2"
            or transfer.kv_role not in ("kv_producer", "kv_consumer")
            or extra.get("use_layerwise", False)
            or extra.get("local_decode_benchmark", False)
            or extra.get("transfer_backend", "mooncake") != "mooncake"
            or transfer.kv_load_failure_policy != "fail"
        ):
            raise ValueError(
                "LEAGLE PD requires real MooncakeConnectorV2 pull, kv_producer or kv_consumer, "
                "and kv_load_failure_policy='fail'"
            )
        parallel = config.parallel_config
        for side in ("prefill", "decode"):
            topology = extra.get(side, {})
            if (
                parallel.data_parallel_size != 1
                or topology.get("dp_size", 1) != 1
                or topology.get("tp_size", 1) != parallel.tensor_parallel_size
            ):
                raise ValueError("LEAGLE PD requires DP=1 and matching prefill/decode tp_size")
        if config.model_config.dtype != torch.bfloat16 or config.cache_config.cache_dtype not in ("auto", "bfloat16"):
            raise ValueError("LEAGLE PD requires BF16 model and cache")
        if config.scheduler_config.async_scheduling or not config.speculative_config.leagle_reuse_context_kv:
            raise ValueError("LEAGLE PD requires synchronous scheduling and leagle_reuse_context_kv=True")
        additional = config.additional_config or {}
        for key in ("enable_kvpp", "leagle_target_input_full_graph", "leagle_target_device_fa3"):
            if additional.get(key):
                raise ValueError(f"LEAGLE PD does not support additional_config.{key}")
        logger.info(
            "LEAGLE PD enabled with MooncakeConnectorV2 pull, role=%s, payload=%s",
            transfer.kv_role,
            "direct KV" if direct else "projected features",
        )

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
        # A profiling manager can be discarded and built again on the same
        # execution object. Never reuse the previous capture's eligibility.
        if getattr(self, "execution", None) is not None:
            if hasattr(self.execution, "fast_dispatch"):
                self.execution.fast_dispatch = False
            if hasattr(self.execution, "flat_kv_update"):
                self.execution.flat_kv_update = None
        super().init_cudagraph_manager(cudagraph_mode)
        if self.graph_runner is None or self.execution is None:
            return
        from vllm_ascend import envs

        if envs.VLLM_ASCEND_LEAGLE_FAST_DISPATCH or envs.VLLM_ASCEND_LEAGLE_FLAT_KV:
            self._configure_updates(envs)

        if envs.VLLM_ASCEND_LEAGLE_QK_ROPE or getattr(self, "_installed_rope", False):
            from vllm_ascend.worker.v2.spec_decode.leagle_rope import install_rope

            self._installed_rope = envs.VLLM_ASCEND_LEAGLE_QK_ROPE
            install_rope(
                self.model,
                batch_buckets=self.execution.batch_buckets,
                steps=self.execution.tokens,
                enabled=self._installed_rope,
            )

        if envs.VLLM_ASCEND_LEAGLE_L2:
            from vllm_ascend.worker.v2.spec_decode.leagle_l2 import maybe_enable_l2

            self.graph_runner.execution = maybe_enable_l2(self.execution, pack_head=envs.VLLM_ASCEND_LEAGLE_L2_HEAD)
        if envs.VLLM_ASCEND_LEAGLE_L2_HEAD:
            from vllm_ascend.worker.v2.spec_decode.leagle_l2 import maybe_pack_native_head

            self.graph_runner.execution = maybe_pack_native_head(self.graph_runner.execution)

    @torch.inference_mode()
    def _configure_updates(self, envs):
        execution = self.execution
        device = execution.features.device
        if device.type != "npu":
            return
        if envs.VLLM_ASCEND_LEAGLE_FAST_DISPATCH and hasattr(execution, "begin_verdicts"):
            try:
                from vllm.utils.torch_utils import PIN_MEMORY

                sync = not self.vllm_config.scheduler_config.async_scheduling
                execution.fast_dispatch = bool(sync and PIN_MEMORY and _probe_dispatch(device))
            except (AttributeError, ImportError, RuntimeError, TypeError, ValueError) as exc:
                logger.warning("LEAGLE dispatch preflight failed, retaining synchronous copies (%s)", exc)
        if envs.VLLM_ASCEND_LEAGLE_FLAT_KV and hasattr(execution, "prepare_flat_kv_update"):
            try:
                import torch_npu

                _prepare_scatter(execution, torch_npu)
            except (AttributeError, ImportError, RuntimeError, TypeError, ValueError) as exc:
                logger.warning("LEAGLE KV preflight failed, retaining indexed updates (%s)", exc)
        logger.info(
            "LEAGLE %s before capture, fast dispatch=%s, flat KV=%s",
            device,
            getattr(execution, "fast_dispatch", False),
            getattr(execution, "flat_kv_update", None) is not None,
        )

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
