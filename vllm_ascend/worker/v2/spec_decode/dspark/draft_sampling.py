# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import spec_step_seed


@triton.jit(do_not_specialize=["rows"])
def _find_cutoff(
    ordered_ptr,
    ids_ptr,
    mass_ptr,
    temp_ptr,
    k_ptr,
    p_ptr,
    cutoff_ptr,
    cutoff_id_ptr,
    max_ptr,
    selected_mass_ptr,
    rows,
    VOCAB: tl.constexpr,
    ITERATIONS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < rows
    offset = row * VOCAB
    temperature = tl.load(temp_ptr + row, valid, 0.0)
    top_k = tl.load(k_ptr + row, valid, 1)
    top_p = tl.load(p_ptr + row, valid, 1.0)
    limit = tl.where(
        top_k < 0, VOCAB, tl.minimum(tl.maximum(top_k, 1), VOCAB)
    ).to(tl.int32)
    last = tl.where(temperature == 0, 0, limit - 1)
    needs_search = valid & (top_p < 1.0) & (last > 0)
    # Search the same sorted CDF only up to the per-request Top-K limit.
    if tl.sum(needs_search.to(tl.int32), 0) > 0:
        total = tl.load(mass_ptr + offset + VOCAB - 1, needs_search, 0.0)
        budget = top_p * total
        low = tl.full((BLOCK,), 0, tl.int32)
        high = last
        for _ in tl.range(ITERATIONS, loop_unroll_factor=1):
            middle = (low + high) // 2
            searching = needs_search & (low < high)
            current = tl.load(mass_ptr + offset + middle, searching, 0.0)
            advance = searching & (current < budget)
            low = tl.where(advance, middle + 1, low)
            high = tl.where(searching & ~advance, middle, high)
        last = tl.where(needs_search, low, last)
    cutoff = tl.load(ordered_ptr + offset + last, valid, 0.0)
    cutoff_id = tl.load(ids_ptr + offset + last, valid, 0).to(tl.int32)
    maximum = tl.load(ordered_ptr + offset, valid, 0.0)
    selected_mass = tl.load(mass_ptr + offset + last, valid, 0.0)
    tl.store(cutoff_ptr + row, cutoff, valid)
    tl.store(cutoff_id_ptr + row, cutoff_id, valid)
    tl.store(max_ptr + row, maximum, valid)
    tl.store(selected_mass_ptr + row, selected_mass, valid)


@triton.jit
def _write_draft_logprobs(
    scaled_ptr,
    cutoff_ptr,
    cutoff_id_ptr,
    max_ptr,
    log_mass_ptr,
    out_ptr,
    vocab_size: tl.constexpr,
    block_size: tl.constexpr,
):
    row = tl.program_id(0)
    ids = tl.program_id(1) * block_size + tl.arange(0, block_size)
    offset = row * vocab_size + ids
    valid = ids < vocab_size
    logits = tl.load(scaled_ptr + offset, valid, other=float("-inf"))
    cutoff = tl.load(cutoff_ptr + row)
    cutoff_id = tl.load(cutoff_id_ptr + row).to(tl.int32)
    maximum = tl.load(max_ptr + row)
    log_mass = tl.load(log_mass_ptr + row)
    keep = (logits > cutoff) | ((logits == cutoff) & (ids <= cutoff_id))
    logprobs = tl.where(keep, (logits - maximum) - log_mass, float("-inf"))
    tl.store(out_ptr + offset, logprobs, valid)


@triton.jit
def _count_ties(
    logits_ptr,
    cutoff_ptr,
    counts_ptr,
    VOCAB: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    ids = tile * BLOCK + tl.arange(0, BLOCK)
    logits = tl.load(logits_ptr + row * VOCAB + ids, ids < VOCAB, -float("inf"))
    cutoff = tl.load(cutoff_ptr + row)
    count = tl.sum(((logits == cutoff) & (ids < VOCAB)).to(tl.int32), 0)
    tl.store(counts_ptr + row * TILES + tile, count)


@triton.jit
def _resolve_tie(
    logits_ptr,
    cutoff_ptr,
    wanted_ptr,
    prefix_ptr,
    output_ptr,
    VOCAB: tl.constexpr,
    TILES: tl.constexpr,
    TILE_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile_id = tl.arange(0, TILE_BLOCK)
    prefix = tl.load(prefix_ptr + row * TILES + tile_id, tile_id < TILES, 0)
    wanted = tl.load(wanted_ptr + row)
    selected = tl.min(tl.where((tile_id < TILES) & (prefix >= wanted), tile_id, TILES), 0)
    before = tl.load(
        prefix_ptr + row * TILES + selected - 1, (selected > 0) & (selected < TILES), 0
    )
    local_rank = wanted - before
    ids = selected * BLOCK + tl.arange(0, BLOCK)
    cutoff = tl.load(cutoff_ptr + row)
    logits = tl.load(logits_ptr + row * VOCAB + ids, ids < VOCAB, -float("inf"))
    tied = (logits == cutoff) & (ids < VOCAB)
    seen = tl.cumsum(tied.to(tl.int32), 0)
    cid = tl.min(tl.where(tied & (seen == local_rank), ids, VOCAB), 0)
    tl.store(output_ptr + row, cid)


@triton.jit
def _bounded_cutoff(
    values_ptr, cdf_ptr, total_ptr, temperature_ptr, k_ptr, p_ptr,
    cutoff_ptr, mass_ptr, quota_ptr, rows,
    K: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, WIDTH)
    valid = row < rows
    positions = row[:, None] * K + col[None, :]
    present = valid[:, None] & (col[None, :] < K)
    values = tl.load(values_ptr + positions, present, -float("inf"))
    cdf = tl.load(cdf_ptr + positions, present, 0.0)
    temp = tl.load(temperature_ptr + row, valid, 0.0)
    k = tl.load(k_ptr + row, valid, 1).to(tl.int32)
    p = tl.load(p_ptr + row, valid, 1.0)
    total = tl.load(total_ptr + row, valid, 0.0)
    limit = tl.minimum(tl.maximum(k, 1), K) - 1
    in_nucleus = (col[None, :] < K - 1) & (cdf < (p * total)[:, None])
    nucleus_last = tl.sum(in_nucleus.to(tl.int32), axis=1)
    last = tl.where(p < 1.0, tl.minimum(nucleus_last, limit), limit)
    last = tl.where(temp == 0, 0, last)
    selected = col[None, :] == last[:, None]
    cutoff = tl.max(tl.where(selected, values, -float("inf")), axis=1)
    mass = tl.sum(tl.where(selected, cdf, 0.0), axis=1)
    tied = (col[None, :] <= last[:, None]) & (values == cutoff[:, None])
    tl.store(quota_ptr + row, tl.sum(tied.to(tl.int32), axis=1), valid)
    tl.store(cutoff_ptr + row, cutoff, valid)
    tl.store(mass_ptr + row, mass, valid)


def _bounded_params(
    scaled: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    top_k_cap: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, vocab_size = scaled.shape
    capacity = min(top_k_cap, vocab_size)
    candidates = scaled.topk(capacity, dim=1, sorted=True).values
    maximum = candidates[:, :1].contiguous()
    candidate_mass = (candidates - maximum).exp().cumsum(dim=1)
    # Top-P is relative to the full vocabulary, even when Top-K limits the
    # candidates. Never renormalize the provisional Top-K before filtering.
    total_mass = (scaled - maximum).exp().sum(dim=1, keepdim=True)
    cutoff = torch.empty(rows, device=scaled.device, dtype=scaled.dtype)
    selected_mass = torch.empty_like(cutoff)
    tie_quota = torch.empty(rows, device=scaled.device, dtype=torch.int32)
    _bounded_cutoff[(triton.cdiv(rows, 8),)](
        candidates.contiguous(), candidate_mass.contiguous(), total_mass,
        temperature.contiguous(), top_k.contiguous(), top_p.contiguous(),
        cutoff, selected_mass, tie_quota, rows, capacity,
        triton.next_power_of_2(capacity), 8,
    )
    return cutoff, tie_quota, maximum, selected_mass.log()


def _partial_draft_logprobs(
    scaled: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    top_k_cap: int,
) -> torch.Tensor:
    rows, vocab_size = scaled.shape
    cutoff, tie_quota, maximum, log_mass = _bounded_params(
        scaled, temperature, top_k, top_p, top_k_cap
    )
    # Top-K supplies the cutoff value. Pick exactly the required prefix of
    # tied token IDs independently of the provider's tie ordering.
    block_size = 4096
    tiles = triton.cdiv(vocab_size, block_size)
    counts = torch.empty((rows, tiles), device=scaled.device, dtype=torch.int32)
    _count_ties[(rows, tiles)](scaled, cutoff, counts, vocab_size, tiles, block_size)
    prefix = counts.cumsum(dim=1, dtype=torch.int32)
    cutoff_id = torch.empty(rows, device=scaled.device, dtype=torch.int32)
    _resolve_tie[(rows,)](
        scaled, cutoff, tie_quota, prefix, cutoff_id,
        vocab_size, tiles, triton.next_power_of_2(tiles), block_size,
    )
    out = torch.empty_like(scaled)
    _write_draft_logprobs[(rows, tiles)](
        scaled, cutoff, cutoff_id, maximum, log_mass,
        out, vocab_size, block_size,
    )
    return out


def deepinfer_draft_logprobs_npu(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    *,
    top_k_cap: int | None = None,
) -> torch.Tensor:
    """Return dense log-q, optionally selecting a bounded Top-K without sorting."""
    rows, vocab_size = logits.shape
    divisor = torch.where(temperature == 0, 1.0, temperature)
    scaled = (logits.float() / divisor[:, None]).contiguous()
    if rows == 0:
        return scaled

    if top_k_cap is not None:
        return _partial_draft_logprobs(scaled, temperature, top_k, top_p, top_k_cap)

    ordered, token_ids = scaled.sort(dim=1, descending=True, stable=True)
    mass = (ordered - ordered[:, :1]).exp().cumsum(dim=1)
    cutoff = torch.empty(rows, dtype=torch.float32, device=logits.device)
    cutoff_id = torch.empty(rows, dtype=torch.int32, device=logits.device)
    maximum = torch.empty_like(cutoff)
    selected_mass = torch.empty_like(cutoff)

    row_block = 16
    _find_cutoff[(triton.cdiv(rows, row_block),)](
        ordered,
        token_ids,
        mass,
        temperature.contiguous(),
        top_k.contiguous(),
        top_p.contiguous(),
        cutoff,
        cutoff_id,
        maximum,
        selected_mass,
        rows,
        vocab_size,
        vocab_size.bit_length(),
        row_block,
    )
    out = torch.empty_like(scaled)
    block_size = 4096
    _write_draft_logprobs[(rows, triton.cdiv(vocab_size, block_size))](
        scaled,
        cutoff,
        cutoff_id,
        maximum,
        selected_mass.log(),
        out,
        vocab_size,
        block_size,
    )
    return out


@triton.jit
def _candidate_counts(x, cut, counts, VOCAB: tl.constexpr, NT: tl.constexpr, TILE: tl.constexpr):
    r, b = tl.program_id(0), tl.program_id(1)
    lanes = tl.arange(0, 8192)
    j = b * 8192 + lanes
    v = tl.load(x + r * VOCAB + j, j < VOCAB, -float("inf"))
    threshold = tl.load(cut + r)
    # One prefix scan tracks both strict wins and ties. The low 20 bits
    # can hold every tied token in a supported vocabulary.
    flags = tl.where(v > threshold, 1048576, tl.where((v == threshold) & (j < VOCAB), 1, 0))
    counts_by_tile = tl.sum(tl.reshape(flags, (8192 // TILE, TILE)), 1)
    t = b * (8192 // TILE) + tl.arange(0, 8192 // TILE)
    tl.store(counts + r * NT + t, counts_by_tile, t < NT)


@triton.jit
def _pack_logq(x, cut, quota, prefix, maximum, log_mass, packed,
               K: tl.constexpr, VOCAB: tl.constexpr, NT: tl.constexpr,
               PAD_NT: tl.constexpr, TILE: tl.constexpr):
    # One program per output slot, no scattered global writes. The inclusive
    # prefix gives the exact tile containing the j-th surviving token by ID.
    r, j = tl.program_id(0), tl.program_id(1)
    b = tl.arange(0, PAD_NT)
    stamp = tl.load(prefix + r * NT + b, b < NT, 0)
    ties = tl.load(quota + r)
    n = (stamp >> 20) + tl.minimum(stamp & 1048575, ties)
    selected = tl.min(tl.where((b < NT) & (n > j), b, NT), 0)
    dst = r * (2 * K) + j
    if selected < NT:
        prev = tl.load(prefix + r * NT + selected - 1, selected > 0, 0)
        ne = prev & 1048575
        rank = j + 1 - ((prev >> 20) + tl.minimum(ne, ties))
        ids = selected * TILE + tl.arange(0, TILE)
        v = tl.load(x + r * VOCAB + ids, ids < VOCAB, -float("inf"))
        threshold = tl.load(cut + r)
        eq = (ids < VOCAB) & (v == threshold)
        keep = (v > threshold) | (eq & (tl.cumsum(eq.to(tl.int32), 0) + ne <= ties))
        at = tl.cumsum(keep.to(tl.int32), 0)
        match = keep & (at == rank)
        token = tl.min(tl.where(match, ids, VOCAB), 0)
        value = tl.max(tl.where(match, v, -float("inf")), 0)
        q = (value - tl.load(maximum + r)) - tl.load(log_mass + r)
        tl.store(packed + dst, token.to(tl.float32))
        tl.store(packed + dst + K, q)
    else:
        tl.store(packed + dst, -1.0)
        tl.store(packed + dst + K, -float("inf"))


@triton.jit
def _sample_packed(packed, slots, seeds, pos, col, cache, output,
                   STRIDE: tl.constexpr, K: tl.constexpr, WIDTH: tl.constexpr):
    r = tl.program_id(0)
    j = tl.arange(0, WIDTH)
    req = tl.load(slots + r)
    step = tl.load(col)
    ok = req >= 0
    ids = tl.load(packed + r * (2 * K) + j, j < K, -1.0)
    q = tl.load(packed + r * (2 * K) + K + j, j < K, -float("inf"))
    base = tl.maximum(req, 0) * STRIDE + step * (2 * K)
    tl.store(cache + base + j, ids, ok & (j < K))
    tl.store(cache + base + K + j, q, ok & (j < K))
    # Same per-position, per-proposal RNG stream as Ascend categorical sampling.
    seed = tl.load(seeds + req, ok, 0)
    position = tl.load(pos + r).to(tl.int32) + (1 << 30)
    u = tl.max(tl.rand(tl.randint(spec_step_seed(seed, step), position), tl.arange(0, 1)), 0)
    m = tl.max(q, 0)
    mass = tl.exp(q - tl.where(m > -float("inf"), m, 0.0))
    cdf = tl.cumsum(mass, 0)
    first = tl.min(tl.where((cdf > u * tl.sum(mass, 0)) & (mass > 0), j, WIDTH), 0)
    last = tl.max(tl.where(mass > 0, j, 0), 0)
    choice = tl.where(first == WIDTH, last, first)
    token = tl.max(tl.where(j == choice, ids, -1.0), 0)
    tl.store(output + r, tl.maximum(0.0, token).to(tl.int64))


def sample_compact_logq(logits, slots, temperature, top_k, top_p, seeds, pos, step_col, cache):
    """Sample the exact bounded support in token-ID order. Slots are persistent."""
    rows, vocab = logits.shape
    k = cache.shape[-1] // 2
    if rows == 0:
        return torch.empty(0, device=logits.device, dtype=torch.int64)
    if not 1 <= k <= 64 or not k <= vocab < 2**20:
        raise ValueError("Invalid compact DSpark candidate geometry")
    slots = slots.contiguous()
    t = temperature[slots]
    scaled = (logits.float() / torch.where(t == 0, 1.0, t)[:, None]).contiguous()
    cut, quota, maximum, log_mass = _bounded_params(scaled, t, top_k[slots], top_p[slots], k)
    tile = 256
    nt = triton.cdiv(vocab, tile)
    counts = torch.empty((rows, nt), dtype=torch.int32, device=logits.device)
    _candidate_counts[(rows, triton.cdiv(vocab, 8192))](scaled, cut, counts, vocab, nt, tile)
    prefix = counts.cumsum(dim=1, dtype=torch.int32)
    packed = scaled.new_empty((rows, 2 * k))
    _pack_logq[(rows, k)](
        scaled, cut, quota, prefix, maximum, log_mass, packed, k, vocab, nt, triton.next_power_of_2(nt), tile,
    )
    output = torch.empty(rows, dtype=torch.int64, device=logits.device)
    _sample_packed[(rows,)](
        packed, slots, seeds, pos.contiguous(), step_col, cache, output,
        cache.stride(0), k, triton.next_power_of_2(k),
    )
    return output
