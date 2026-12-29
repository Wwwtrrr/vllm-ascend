# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run on an isolated NPU with the matching LEAGLE worker."""

from functools import partial
from types import SimpleNamespace

import torch


@torch.inference_mode()
def test_leagle_updates_on_device():
    import torch_npu
    from vllm.v1.worker.gpu.spec_decode.leagle.context import LEagleContext
    from vllm.v1.worker.gpu.spec_decode.leagle.execution import LEagleExecution, LEagleExecutionOptions
    from vllm.v1.worker.gpu.spec_decode.leagle.graph import NativeLEagleGraphBackend

    from vllm_ascend.worker.v2.spec_decode.leagle import _prepare_scatter, _probe_dispatch

    device = torch.device("npu", torch.npu.current_device())
    backend = NativeLEagleGraphBackend(torch.npu, device, torch.npu.NPUGraph)
    assert _probe_dispatch(device)
    for local, width, steps in [((1,), 128, 7), ((3, 2), 64, 15), ((8,), 128, 7)]:
        model = SimpleNamespace(
            fc=SimpleNamespace(in_features=64),
            layers=[SimpleNamespace(self_attn=SimpleNamespace(num_kv_heads=h, head_dim=width)) for h in local],
            validate_static_rollout=lambda: None,
        )
        opts = dict(device=device, dtype=torch.bfloat16)
        state = LEagleExecution(
            model,
            LEagleContext(5, 513, 128, **opts),
            1025,
            steps,
            LEagleExecutionOptions(static_draft_kv=False),
            **opts,
        )
        state.fast_dispatch = True
        inputs = [
            torch.arange(n, dtype=dtype, device=device)
            for n, dtype in ((3, torch.int32), (3, torch.int32), (17, torch.long))
        ]
        event, host = state.begin_verdicts(*inputs)
        event.synchronize()
        assert [v.tolist() for v in host] == [list(range(v.numel())) for v in inputs]
        state.projected.normal_()
        for pair in state.new_kv:
            for item in pair:
                item.normal_()
        targets = [state.context_storage, *(t for pair in state.prefix_storage for t in pair)]
        for size in (1, 8, 16, 1024, 1025):
            state.stage_updates(state.update_padding, size)
            state.flat_kv_update = None
            ref, _ = backend.capture(partial(state.update_forward, size))
            enabled = _prepare_scatter(state, torch_npu)
            assert enabled == (max(local) > 1)
            candidate, _ = backend.capture(partial(state.update_forward, size))
            for valid in {size, max(1, size - 1)}:
                rows = state.update_padding[:size].clone()
                dst = torch.arange(valid, device="cpu").flip(0)
                rows[:valid, 0] = dst % 5
                rows[:valid, 1] = dst // 5
                rows[:valid, 2] = (dst * 3 + 7) % 1025
                state.stage_updates(rows, size)
                for item in targets:
                    item.fill_(9)
                ref.replay()
                gold = [item.clone() for item in targets]
                for item in targets:
                    item.fill_(9)
                candidate.replay()
                for expected, actual in zip(gold, targets):
                    assert torch.equal(actual, expected), (local, width, steps, size, valid)


if __name__ == "__main__":
    test_leagle_updates_on_device()
