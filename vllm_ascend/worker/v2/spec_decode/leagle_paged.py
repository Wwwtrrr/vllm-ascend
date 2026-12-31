# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-query device-length FA3 for LEAGLE's private draft pages."""

import torch


class PagedDraftFA3:
    @torch.inference_mode()
    def __init__(self, model, device, dtype):
        if device.type != "npu" or dtype != torch.bfloat16:
            raise ValueError("leagle_draft_paged_fa3 requires Ascend BF16")
        layouts = {(a.num_heads, a.num_kv_heads, a.head_dim) for a in (layer.self_attn for layer in model.layers)}
        if len(layouts) != 1:
            raise ValueError("Paged LEAGLE requires uniform TP-local draft attention geometry")
        self.heads, self.kv_heads, self.dim = layouts.pop()
        try:
            from flash_attn_npu_3 import flash_attn_with_kvcache, get_scheduler_metadata
            from torch_npu import npu_scatter_nd_update_
        except ImportError as exc:
            raise RuntimeError(
                "Paged LEAGLE requires flash_attn_npu_3 and torch_npu scatter. "
                "Disable leagle_draft_paged_fa3 to use SDPA."
            ) from exc
        self.flash = flash_attn_with_kvcache
        self.tiling = get_scheduler_metadata
        self.scatter = npu_scatter_nd_update_
        self._probe(device)

    def prepare(self, lengths, table, offsets):
        # One query after the last verified token. Lengths already exclude all
        # future and rejected tokens, so no causal mask or host lengths needed.
        tiling = self.tiling(
            batch_size=lengths.size(0),
            max_seqlen_q=1,
            max_seqlen_k=table.size(1) * 128,
            num_heads_q=self.heads,
            num_heads_kv=self.kv_heads,
            headdim=self.dim,
            cache_seqlens=lengths,
            qkv_dtype=torch.bfloat16,
            cu_seqlens_q=offsets,
            page_size=128,
            causal=False,
            window_size=(-1, -1),
            has_softcap=False,
            num_splits=0,
        )
        return lengths, table, offsets, tiling

    def write(self, dst, indices, src):
        width = self.kv_heads * self.dim
        self.scatter(dst.view(-1, width), indices.view(-1, 1), src.contiguous().view(-1, width))

    def attend(self, query, pages, meta):
        lengths, table, offsets, tiling = meta
        return self.flash(
            query,
            *pages,
            cache_seqlens=lengths,
            page_table=table,
            cu_seqlens_q=offsets,
            max_seqlen_q=1,
            softmax_scale=self.dim**-0.5,
            causal=False,
            window_size=(-1, -1),
            softcap=0.0,
            scheduler_metadata=tiling,
            num_splits=0,
        )

    def _probe(self, device):
        # Exercise the actual rank-local layout, page crossing and stale tail.
        # All host synchronization is confined to initialization.
        opts = dict(device=device, dtype=torch.bfloat16)
        q = torch.zeros(2, self.heads, self.dim, **opts)
        k = torch.zeros(4, 128, self.kv_heads, self.dim, **opts)
        v = torch.full_like(k, -4)
        v[2].fill_(1)
        rows = torch.tensor([384, 0], device=device, dtype=torch.long)
        src = torch.empty(2, self.kv_heads, self.dim, **opts)
        src[0].fill_(130)
        src[1].fill_(3)
        self.write(v, rows, src)
        table = torch.tensor([[2, 3], [0, 1]], device=device, dtype=torch.int32)
        lengths = torch.tensor([129, 1], device=device, dtype=torch.int32)
        offsets = torch.arange(3, device=device, dtype=torch.int32)
        result = self.attend(q, (k, v), self.prepare(lengths, table, offsets))
        expected = torch.empty_like(q)
        expected[0].fill_(2)
        expected[1].fill_(3)
        if result.shape != q.shape or not torch.allclose(result.float(), expected.float(), atol=0.025, rtol=0):
            raise RuntimeError("Paged LEAGLE FA3 preflight failed. Disable leagle_draft_paged_fa3 to use SDPA.")
