# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hardware tests for the optional dav-2201 Q/K rotation library."""

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")

from vllm_ascend.worker.v2.spec_decode import leagle_rope  # noqa: E402


@pytest.mark.parametrize(
    "b,nq,nk,d,t",
    [
        (1, 32, 8, 128, 7),
        (8, 32, 8, 128, 15),
        (2, 14, 2, 64, 3),
        (5, 21, 7, 96, 9),
        (3, 16, 4, 256, 7),
        (9, 17, 1, 32, 17),
        (16, 24, 3, 160, 5),
        (17, 33, 11, 192, 15),
        (4, 12, 4, 224, 1),
    ],
)
@torch.inference_mode()
def test_qk_rope_strided_replay(b, nq, nk, d, t):
    if not torch.npu.is_available() or not leagle_rope._LIBRARY.is_file():
        pytest.skip("Requires an Ascend NPU and the optional LEAGLE rotation library")
    cores = leagle_rope._vector_cores(torch.npu)
    if not cores:
        pytest.skip("No compatible vector device")
    gen = torch.Generator(device="cpu").manual_seed(11)

    def sample(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.bfloat16).npu()

    rotate = leagle_rope.Rotate(leagle_rope._LIBRARY, torch_npu, cores)
    q = sample(b, nq, 1, d)
    k = sample(b, nk, 1, d)
    c, s = sample(b, t, d)[:, -1:], sample(b, t + 2, d)[:, 1:2]
    assert rotate(q, k, c, s) is not None
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = rotate(q, k, c, s)
    for _ in range(3):
        q.copy_(sample(*q.shape))
        k.copy_(sample(*k.shape))
        c.copy_(sample(*c.shape))
        s.copy_(sample(*s.shape))
        graph.replay()
        for x, y in zip((q, k), result):
            left, right = x.chunk(2, dim=-1)
            expected = x * c[:, None] + torch.cat((-right, left), -1) * s[:, None]
            assert torch.equal(y, expected)
