# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the optional LEAGLE L2 build on a supported NPU."""

import ctypes

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")

from vllm_ascend.worker.v2.spec_decode import leagle_l2  # noqa: E402


@pytest.mark.parametrize("name", ["qkv", "out", "gate", "down"])
@torch.inference_mode()
def test_l2_projection_matches_dense_on_replay(name):
    if not torch.npu.is_available() or not leagle_l2._LIBRARY.is_file():
        pytest.skip("Requires the optional LEAGLE L2 kernel")
    device = torch.npu.current_device()
    if (
        not torch.npu.get_device_name(device).startswith("Ascend910_93")
        or torch.npu.get_device_properties(device).cube_core_num != leagle_l2._CORES
    ):
        pytest.skip("No matching reduction profile")
    old = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    try:
        torch.npu.config.allow_internal_format = True
        op = ctypes.CDLL(str(leagle_l2._LIBRARY)).launch_leagle_l2
        op.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 5
        op.restype = None
        n, k = leagle_l2._SHAPES[name]
        generator = torch.Generator(device="cpu").manual_seed(18)
        w = torch.randn(n, k, dtype=torch.bfloat16, generator=generator).npu()
        projection = leagle_l2._Projection(name, w, op, torch_npu)
        assert str(torch_npu.get_npu_format(projection.bypass)) == "FRACTAL_NZ"
        for batch in leagle_l2._ROWS:
            x = torch.randn(batch, 1, k, dtype=w.dtype, generator=generator).npu()
            assert torch.equal(projection.run(x, True), torch.nn.functional.linear(x, w))
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                y = projection.run(x, True)
            x.copy_(torch.randn(x.shape, dtype=w.dtype, generator=generator).npu())
            graph.replay()
            assert torch.equal(y, torch.nn.functional.linear(x, w))
    finally:
        torch.npu.config.allow_internal_format = old in ("enable", b"enable")
