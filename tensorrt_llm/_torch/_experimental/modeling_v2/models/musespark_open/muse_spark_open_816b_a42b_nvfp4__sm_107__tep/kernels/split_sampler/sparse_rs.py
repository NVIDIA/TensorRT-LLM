# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rejection-sampling verify of a sampled decode step on the top-k support only (``MUSESPARK_OPEN_SPARSE_RS``).

The built-in rejection verify of a sampled step (``SpecWorkerBase._sample_and_accept_draft_tokens_rejection``)
works on dense ``[rows, vocab]`` rows: the target head's logits are all-gathered over the TP group and soft-capped
in FP32, the target probabilities are computed for the whole vocabulary (``fused_compute_probs_from_logits``: the
rows' top-k / top-p / min-p filters, renormalized), the compact draft records are rebuilt as dense FP32 rows
(``DeferredDraftProbs``), and FlashInfer's chain speculative sampling reads both.

A row whose only filter is a top-k of at most ``k_cap`` has at most ``k_cap`` nonzero target probabilities (more only
when values tie at the k-th one), and the DFlash 2 draft rows have at most ``LANES`` nonzero entries (their compact
records). Every quantity of the rejection test lives on those supports:

* each rank takes its ``k_cap + SLACK`` largest logits of its own LM-head shard (``local_candidates``), soft-capped
  with the built-in processor's statements (``soft_capped_logits``, elementwise: the same FP32 words as the
  materialized row); the ranks all-gather the candidates (ids + values, a few KiB per row) instead of the row;
* the kept set is every candidate at or above the row's k-th largest capped value (the built-in threshold keeps
  ties), and the probabilities are ``exp(l / T - max) / sum`` over it (``target_support``); a rank whose last
  candidate still reaches the threshold may hold more tied values than it sent: that row is counted in ``overflow``;
* the chain test, the residual ``relu(p - q)`` and the bonus draw (``chain_verify``) follow FlashInfer's
  ``ChainSpeculativeSampling`` statement by statement (accept draft ``d`` iff ``u * q(d) < p(d)``; on the first
  rejection sample ``relu(p - q)`` scanned in token-id order, falling back to the last positive entry; ``-1`` after
  the sampled token; the accepted count is the emitted drafts + 1), with q read from the compact records.

The token distribution is the built-in one; the arithmetic is not bitwise (``torch.exp`` instead of the shipped
kernel's ``__expf``, another summation order) and the uniforms are a counter hash of the request's Philox
(seed, offset) instead of curand's stream (``uniforms``): the path is numerically different, not bitwise, with the
same distribution. Contract: every sampled row of a verify the knob takes has ``1 <= top_k <= k_cap``
(greedy rows are inside it); its min-p and top-p filters run on the kept candidates in the built-in order (min-p
``w >= min_p``, then top-k, then top-p against the surviving mass: the cutoff is the first value, descending, at
which the running mass exceeds ``top_p`` times that mass, ties kept), which only needs the top-k support. A row
outside the contract is counted in ``contract_misses`` and verified on its candidates as if its top-k were
``k_cap``. The model's default ``generation_config`` (top_k 64) is inside it for ``k_cap >= 64``.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch

#: The environment knob: 0 (default) off, else the largest top-k the sparse verify takes (``k_cap``).
ENV = "MUSESPARK_OPEN_SPARSE_RS"
#: Largest ``k_cap``.
MAX_K_CAP = 256
#: Candidates per rank beyond ``k_cap`` (room for values tied at the k-th one).
SLACK = 32
#: Bits of a uniform drawn from the 32-bit hash (``uniforms``): 24, exactly representable in FP32.
U_BITS = 24
_MASK32 = 0xFFFFFFFF


def requested_k_cap() -> int:
    """``MUSESPARK_OPEN_SPARSE_RS`` as an integer top-k cap (0: off).

    Raises:
        ValueError: for a value that is not an integer in 0..MAX_K_CAP.
    """
    raw = os.environ.get(ENV, "0").strip()
    try:
        k_cap = int(raw)
    except ValueError:
        raise ValueError(
            f"[musespark_open] {ENV}={raw!r}: expected 0 (off) or a top-k cap 1..{MAX_K_CAP}"
        ) from None
    if not 0 <= k_cap <= MAX_K_CAP:
        raise ValueError(
            f"[musespark_open] {ENV}={k_cap}: expected 0 (off) or a top-k cap 1..{MAX_K_CAP}"
        )
    return k_cap


def local_candidates(
    local: torch.Tensor,
    k_local: int,
    rank: int,
    multiplier: float,
    soft_cap: float,
    cap_fn=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """This rank's ``k_local`` largest logits per row of its ``[rows, shard]`` BF16 LM-head shard.

    Returns (capped FP32 values ``[rows, k_local]`` in descending order, global token ids int32 ``[rows, k_local]``).
    The soft cap is monotone, so the shard's largest values are taken on the BF16 logits and capped afterwards with
    ``cap_fn`` (default: the built-in processor's elementwise ``soft_capped_logits``).
    """
    if cap_fn is None:
        from tensorrt_llm._torch.modules.logit_soft_cap import soft_capped_logits as cap_fn
    shard = local.shape[-1]
    vals, idx = torch.topk(local, k_local, dim=-1, largest=True, sorted=True)
    capped = cap_fn(vals.contiguous(), multiplier, soft_cap)
    ids = idx.to(torch.int32) + int(rank) * int(shard)
    return capped, ids


def pack(capped: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """One int32 tensor ``[rows, k, 2]`` (FP32 value bits, token id) for the all-gather."""
    return torch.stack((capped.contiguous().view(torch.int32), ids.contiguous()), dim=-1)


def unpack(
    gathered: torch.Tensor, ranks: int, rows: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The all-gathered ``[ranks * rows, k, 2]`` packs as (values ``[rows, ranks * k]`` FP32, ids int64 likewise,
    each rank's smallest sent value ``[rows, ranks]``)."""
    k = gathered.shape[1]
    g = gathered.view(ranks, rows, k, 2).permute(1, 0, 2, 3)
    vals = g[..., 0].contiguous().view(torch.float32)
    ids = g[..., 1].to(torch.int64)
    last = vals[:, :, k - 1]
    return vals.reshape(rows, ranks * k), ids.reshape(rows, ranks * k), last


def target_support(
    vals: torch.Tensor,
    last: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: Optional[torch.Tensor],
    min_ps: Optional[torch.Tensor],
    k_cap: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The target probabilities on the candidates (``[rows, m]`` FP32, 0 off the kept set).

    ``vals``: the rows' candidate capped logits; ``last``: each rank's smallest sent value. The kept set is every
    candidate at or above the row's k-th largest value (k = the row's top-k; ``k_cap`` for a row outside the
    contract); the probabilities are the built-in ones, ``w = exp(l * (1 / T) - max)``, ``w / sum(kept w)``.

    Returns (probs, overflow ``[rows]`` bool: a rank may hold more values tied at the threshold than it sent,
    outside ``[rows]`` bool: the row is outside the knob's contract).
    """
    m = vals.shape[1]
    vals = torch.nan_to_num(vals, nan=-3.0e38, posinf=3.0e38, neginf=-3.0e38)
    k = top_ks.to(torch.int64)
    inside = (k >= 1) & (k <= k_cap)
    k = torch.where(inside, k, torch.full_like(k, k_cap)).clamp(1, m)
    ordered, _ = torch.sort(vals, dim=-1, descending=True)
    threshold = ordered.gather(1, (k - 1).unsqueeze(1))
    keep = vals >= threshold
    overflow = (last >= threshold).any(dim=1)
    tinv = torch.reciprocal(temperatures.to(torch.float32)).unsqueeze(1)
    scaled = vals * tinv
    top = scaled.amax(dim=1, keepdim=True)
    w_all = torch.exp(scaled - top)
    if min_ps is not None:
        # min-p: w = p / p_max, so the cutoff is min_p itself (clamped to [0, 1] as the built-in kernel does).
        keep = keep & (w_all >= min_ps.to(torch.float32).clamp(0.0, 1.0).unsqueeze(1))
    w = torch.where(keep, w_all, torch.zeros_like(w_all))
    if top_ps is not None:
        # top-p against the mass that survived min-p and top-k; rows with top_p >= 1 keep everything.
        tp = top_ps.to(torch.float32).unsqueeze(1)
        w_desc, _ = torch.sort(w, dim=-1, descending=True)
        run = torch.cumsum(w_desc, dim=-1)
        fired = run > tp * w.sum(dim=1, keepdim=True)
        first = torch.where(
            fired.any(dim=1, keepdim=True),
            fired.to(torch.int8).argmax(dim=1, keepdim=True),
            torch.full_like(top, m - 1, dtype=torch.int64),
        )
        cut = torch.where(tp < 1.0, w_desc.gather(1, first), torch.zeros_like(top))
        w = torch.where(w >= cut, w, torch.zeros_like(w))
    probs = w * torch.reciprocal(w.sum(dim=1, keepdim=True))
    return probs, overflow, ~inside


def _mix32(x: torch.Tensor) -> torch.Tensor:
    """lowbias32 on int64 words holding uint32 values."""
    x = x ^ (x >> 16)
    x = (x * 0x7FEB352D) & _MASK32
    x = x ^ (x >> 15)
    x = (x * 0x846CA68B) & _MASK32
    return x ^ (x >> 16)


def uniforms(seeds: torch.Tensor, offsets: torch.Tensor, lanes: int) -> torch.Tensor:
    """``[requests, lanes]`` FP32 uniforms in (0, 1] from each request's Philox (seed, offset): a counter hash of
    (seed, offset, lane), the same on every rank (every rank holds the same seeds and offsets)."""
    s = seeds.to(torch.int64).reshape(-1, 1)
    o = offsets.to(torch.int64).reshape(-1, 1)
    lane = torch.arange(lanes, dtype=torch.int64, device=seeds.device).unsqueeze(0)
    h = _mix32((s & _MASK32) ^ 0x9E3779B9)
    h = _mix32(h ^ ((s >> 32) & _MASK32))
    h = _mix32(h ^ (o & _MASK32))
    h = _mix32(h ^ ((o >> 32) & _MASK32))
    h = _mix32(h ^ ((lane * 0x632BE5AB) & _MASK32))
    top = (h >> (32 - U_BITS)).to(torch.float32)
    return (top + 1.0) * (1.0 / (1 << U_BITS))


def _q_at(rec_ids: torch.Tensor, rec_vals: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """A draft row's probability at ``ids`` (``[..., n]``) from its records ``[..., lanes]`` (a repeated lane holds
    the same word)."""
    hit = rec_ids.unsqueeze(-2) == ids.unsqueeze(-1)
    zero = torch.zeros((), dtype=rec_vals.dtype, device=rec_vals.device)
    return torch.where(hit, rec_vals.unsqueeze(-2), zero).amax(-1)


def chain_verify(
    probs: torch.Tensor,
    ids: torch.Tensor,
    draft_tokens: torch.Tensor,
    rec_ids: torch.Tensor,
    rec_vals: torch.Tensor,
    u: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """FlashInfer's chain speculative sampling on the candidates.

    ``probs`` / ``ids``: ``[requests * (K + 1), m]`` target probabilities and token ids per verify row;
    ``draft_tokens`` ``[requests, K]``; ``rec_ids`` / ``rec_vals`` ``[requests, K, lanes]`` the draft rows' records;
    ``u`` ``[requests, K + 1]`` uniforms in (0, 1] (K chain tests, then the residual draw).

    Returns (tokens int32 ``[requests, K + 1]``: the accepted drafts, the sampled token, then -1; the accepted count
    int32 ``[requests]`` = emitted drafts + 1).
    """
    n, kk = draft_tokens.shape
    m = probs.shape[1]
    dev = probs.device
    p = probs.view(n, kk + 1, m)
    cid = ids.view(n, kk + 1, m)
    d = draft_tokens.to(torch.int64)
    zero = torch.zeros((), dtype=p.dtype, device=dev)
    # p(d): the candidates of a row are distinct, so at most one matches.
    p_d = torch.where(cid[:, :kk] == d.unsqueeze(-1), p[:, :kk], zero).sum(-1)
    q_d = _q_at(rec_ids, rec_vals, d.unsqueeze(-1)).squeeze(-1)
    reject = ~(u[:, :kk] * q_d < p_d)
    first = torch.where(
        reject.any(dim=1),
        reject.to(torch.int64).argmax(dim=1),
        torch.full((n,), kk, dtype=torch.int64, device=dev),
    )
    # The residual at the first rejection (the bonus row has no draft row: relu(p - 0) = p).
    sel = first.view(n, 1, 1).expand(n, 1, m)
    p_r = p.gather(1, sel).squeeze(1)
    id_r = cid.gather(1, sel).squeeze(1)
    lanes = rec_ids.shape[-1]
    rsel = first.clamp(max=kk - 1).view(n, 1, 1).expand(n, 1, lanes)
    q_r = _q_at(rec_ids.gather(1, rsel).squeeze(1), rec_vals.gather(1, rsel).squeeze(1), id_r)
    q_r = torch.where((first < kk).unsqueeze(1), q_r, zero)
    residual = torch.clamp_min(p_r - q_r, 0.0)
    # The scan in token-id order, as the dense kernel walks the vocabulary.
    order = torch.argsort(id_r, dim=1)
    res_o = residual.gather(1, order)
    id_o = id_r.gather(1, order)
    target = u[:, kk : kk + 1] * res_o.sum(dim=1, keepdim=True)
    positive = res_o > 0
    crossed = (torch.cumsum(res_o, dim=1) > target) & positive
    col = torch.arange(m, device=dev).unsqueeze(0).expand(n, m)
    last_valid = torch.where(positive, col, torch.full_like(col, -1)).amax(dim=1)
    pick = torch.where(
        crossed.any(dim=1), crossed.to(torch.int64).argmax(dim=1), last_valid.clamp(min=0)
    )
    sampled = id_o.gather(1, pick.unsqueeze(1)).squeeze(1)
    j = torch.arange(kk + 1, device=dev).unsqueeze(0)
    drafts_ext = torch.cat([d, torch.full((n, 1), -1, dtype=torch.int64, device=dev)], dim=1)
    tokens = torch.where(
        j < first.unsqueeze(1),
        drafts_ext,
        torch.where(j == first.unsqueeze(1), sampled.unsqueeze(1), torch.full_like(drafts_ext, -1)),
    )
    return tokens.to(torch.int32), (first + 1).to(torch.int32)
