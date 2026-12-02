# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Row-parallel CSA2 indexer entry points (cz-inference-engine 04989526, model.py ``indexer_decode`` /
``_rowpar_decode_rows`` / ``indexer_rowpar``), for the shared CSA2 indexer to call. See INTEGRATION.md.

Decode: rank r of the TP group scores decode rows ``[r*m, r*m + m)``, ``m = ceil(b / tp)``, over all index heads
(the index queries and weights are already replicated: this target runs the indexer projections on every rank),
straight from the paged FP4 index keys, selects its rows' top-k with the exact radix select, and all-gathers the
int32 rows. Rows past ``b`` on the last ranks repeat row ``b - 1`` and are dropped after the gather. Every rank
returns the identical ``[b, top_k]``.

Prefill: the same scoring and select over one request's gathered key prefix, for the query tile the CSA2 chunk
runner hands ``forward_prepared``; that runner already splits prefill queries across TP ranks and all-gathers
(``_split_prefill_queries``, from ``indexer_q_split_threshold`` queries on).

Every entry returns ``None`` (nothing launched, nothing published) when the route does not apply, so the caller
keeps its path.
"""

from __future__ import annotations

import weakref
from typing import Callable, Optional

import torch

from . import cand as _cand
from . import scores as _scores
from . import select as _select


def _tp(mapping) -> tuple[int, int]:
    if mapping is None:
        return 1, 0
    if getattr(mapping, "enable_attention_dp", False):
        return 1, 0
    return int(mapping.tp_size), int(mapping.tp_rank)


def _allgather(mapping) -> Callable[[torch.Tensor], torch.Tensor]:
    from tensorrt_llm._torch.distributed.ops import allgather

    return lambda local: allgather(local, mapping, dim=0)


def _ipc_gather(local: torch.Tensor, batch: int, pdl: bool) -> Optional[torch.Tensor]:
    """The collectives port's IPC byte all-gather (czie mode 3, ``ops/comm``), or None outside its band / setup."""
    try:
        from ..comm.ipc import ipc_all_gather_rows
    except Exception:  # noqa: BLE001 - no IPC collectives in this installation
        return None
    return ipc_all_gather_rows(local, batch, pdl=pdl)


def sm120(device: torch.device) -> bool:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return torch.cuda.get_device_capability(idx)[0] == 12


def rowpar_decode_select(
    q_data: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    *,
    pages: torch.Tensor,
    table: torch.Tensor,
    requests: torch.Tensor,
    visible: torch.Tensor,
    page_size: int,
    max_positions: int,
    top_k: int,
    row_start: int,
    row_end: int,
    mapping=None,
    candidates: Optional[torch.Tensor] = None,
    score_hook: Optional[Callable[[torch.Tensor, int, int], None]] = None,
    out: Optional[torch.Tensor] = None,
    gather: Optional[Callable[[torch.Tensor], Optional[torch.Tensor]]] = None,
    use_ipc: bool = True,
    pdl: bool = False,
) -> Optional[torch.Tensor]:
    """Decode top-k of batch rows ``[row_start, row_end)`` -> int32 ``[b, top_k]``, or ``None``.

    Inputs are the complete model batch (``count`` rows), as ``CSA2Indexer.sparse_attn_indexer`` holds them:
    ``q_data`` int8 [count, H, 64] / ``q_scale`` UE8M0 [count, H, 4] packed index queries, ``weights`` FP32
    [count, H], ``pages`` the owner's ``[P, 64, 1, 68]`` index pages, ``table`` its int32 page table,
    ``requests`` / ``visible`` [count] (``csa2_token_requests``, ``csa2_visible_lengths[layer]``),
    ``page_size`` / ``max_positions`` the owner's ``csa2_global_page_sizes`` / ``csa2_global_max_positions``.

    ``candidates`` (int32 [count, cw], ascending, -1 tail): score and select over the published candidate
    positions (candidate consumers); otherwise over logical positions ``[0, max_positions)``.
    ``score_hook(scores_fp32, first, last)``: the candidate source's publication of rows ``[first, last)``,
    called with this rank's masked scores of its own (non-padding) rows only; candidates then stay row-sharded
    (each rank publishes and later consumes only its own decode rows, as czie does).
    ``out`` (int32 [count, top_k]): written at rows ``[row_start, row_end)``.
    All-gather of the int32 rows, first that answers: ``gather(local [m, k]) -> [tp * m, k]`` (or None), then
    (``use_ipc``) the collectives port's ``ipc_all_gather_rows`` (czie's mode-3 byte all-gather, graph-capturable;
    None outside its batch band or before ``init_ipc_collectives``), then TensorRT-LLM's NCCL ``allgather``.
    The choice depends on shapes and process-wide setup only, so every rank takes the same one.
    ``pdl``: the select takes the programmatic edge to the scoring kernel, the IPC all-gather the edge to the
    select.
    """
    b = row_end - row_start
    if b <= 0 or not q_data.is_cuda or not sm120(q_data.device):
        return None
    tp, rank = _tp(mapping)
    width = int(candidates.shape[1]) if candidates is not None else int(max_positions)
    if width < top_k or top_k <= 0 or width >= (1 << 30):
        return None
    if candidates is not None and (candidates.dtype != torch.int32 or candidates.shape[0] < row_end):
        return None
    if out is not None and (out.dtype != torch.int32 or out.shape[1] != top_k or out.shape[0] < row_end
                            or (top_k > 1 and out.stride(1) != 1)):
        return None
    if _select.native_op() is None or not _scores.triton_available():
        return None
    m = -(-b // tp)
    r0 = rank * m
    if m >= 65536:
        return None
    scores = _scores.paged_decode_scores(
        q_data, q_scale, weights, pages, table, requests, visible, page_size, max_positions, width,
        row_start + r0, m, row_end, positions=candidates,
    )
    if scores is None:
        return None
    if score_hook is not None:
        live = min(m, b - r0)
        if live > 0:
            score_hook(scores[:live].float(), row_start + r0, row_start + r0 + live)
    if tp == 1 and out is not None:
        local = out[row_start:row_end]
    else:
        local = torch.empty((m, top_k), dtype=torch.int32, device=q_data.device)
    positions = candidates[:row_end] if candidates is not None else None
    if _select.index_select(scores, local, positions=positions, pos_row0=row_start + r0, pdl=pdl) is None:
        raise RuntimeError("dsv41_index_select rejected operands its gate accepted")
    if tp > 1:
        full = gather(local) if gather is not None else None
        if full is None and use_ipc:
            full = _ipc_gather(local, b, pdl)
        if full is None:
            full = _allgather(mapping)(local)
        result = full[:b]
    else:
        result = local
    if out is not None and result.data_ptr() != out[row_start:row_end].data_ptr():
        out[row_start:row_end].copy_(result)
        return out[row_start:row_end]
    return result


def prefill_shared_select(
    q_data: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    *,
    k_data: torch.Tensor,
    k_scale: torch.Tensor,
    logical_positions: torch.Tensor,
    visible: torch.Tensor,
    out: torch.Tensor,
    score_hook: Optional[Callable[[torch.Tensor], None]] = None,
    candidate_columns: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Top-k of a prefill query tile over one request's gathered key prefix -> ``out`` (int32 [n, top_k]), or None.

    ``forward_prepared``'s shared-columns case: ``k_data`` / ``k_scale`` the prefix from
    ``gather_owner_index_keys`` (int8 [C, 64], int32 [C, 1]), ``logical_positions`` its shared logical positions
    ([n, C] expanded view or [C]; -1 = unbacked; otherwise the column itself), ``visible`` [n].
    ``score_hook(scores_fp32 [n, C])``: the candidate source's publication (masked scores, as the stock path
    hands it). ``candidate_columns`` (int32/int64 [n, cw], ascending, -1 tail): candidate consumers on the dense
    prefix (``_select_candidate_columns``): the prefix is scored once and each row selects among its candidate
    columns. From ``cand.CAND_MIN_KEYS`` prefix columns (and without a hook) only the candidate blocks are scored
    (``cand.prefill_candidate_scores``, czie idea 742); the selection is the same bit for bit.
    """
    if not q_data.is_cuda or not sm120(q_data.device) or out.dtype != torch.int32 or out.dim() != 2:
        return None
    n, top_k = q_data.shape[0], out.shape[1]
    keys = k_data.shape[0] if k_data.dim() == 2 else 0
    if n == 0 or keys == 0 or out.shape[0] != n or n >= 65536:
        return None
    if candidate_columns is not None:
        if candidate_columns.dim() != 2 or candidate_columns.shape[0] != n or candidate_columns.shape[1] < top_k:
            return None
        if candidate_columns.dtype not in (torch.int32, torch.int64):
            return None
    elif keys < top_k:
        return None
    if _select.native_op() is None or not _scores.triton_available():
        return None
    scores = None
    if candidate_columns is not None and score_hook is None:
        # czie idea 742: from CAND_MIN_KEYS prefix columns, score only each row's candidate blocks (the gathered
        # columns carry the dense kernel's bits; the rest are -inf and never read). None below the bound.
        scores = _cand.prefill_candidate_scores(q_data, q_scale, weights, k_data, k_scale, visible,
                                                candidate_columns, logical_positions)
    if scores is None:
        scores = _scores.prefill_scores(q_data, q_scale, weights, k_data, k_scale, visible, logical_positions)
    if scores is None:
        return None
    if score_hook is not None:
        score_hook(scores.float())
    if candidate_columns is None:
        # Emit the shared logical position of each selected column (the column itself where backed; unbacked
        # columns score -inf and come out as -1 anyway).
        shared = logical_positions if logical_positions.dim() == 1 else logical_positions[0]
        result = _select.index_select(scores, out, positions=shared.reshape(1, keys).int())
    else:
        columns = candidate_columns.long()
        picked = scores.gather(1, columns.clamp(0, keys - 1))
        picked.masked_fill_((columns < 0) | (columns >= keys), float("-inf"))
        result = _select.index_select(picked, out, positions=candidate_columns.int().contiguous())
    if result is None:
        raise RuntimeError("dsv41_index_select rejected operands its gate accepted")
    return result


def warmup_decode(
    pages: torch.Tensor,
    table: torch.Tensor,
    page_size: int,
    max_positions: int,
    top_k: int,
    heads: int = 32,
    rows=(1, 2, 4, 8, 16, 32),
    candidate_width: Optional[int] = None,
    weights_dtype: torch.dtype = torch.float32,
) -> bool:
    """Compile the decode scoring kernel and set the select's attributes for each row count, outside graph capture.

    Runs on zero queries with nothing visible (no key is read), int64 requests / visibility as the CSA2 metadata
    holds them, the dense and (with ``candidate_width``) the candidate variant, plain and PDL selects.
    """
    device = pages.device
    if not sm120(device) or _select.native_op() is None or not _scores.triton_available():
        return False
    _scores.dec_mode(device)
    for m in rows:
        q = torch.zeros((m, heads, _scores.INDEX_CODE_BYTES), dtype=torch.int8, device=device)
        qs = torch.zeros((m, heads, 4), dtype=torch.uint8, device=device)
        w = torch.zeros((m, heads), dtype=weights_dtype, device=device)
        requests = torch.zeros((m,), dtype=torch.int64, device=device)
        visible = torch.zeros((m,), dtype=torch.int64, device=device)
        variants = [None]
        if candidate_width is not None and candidate_width >= top_k:
            variants.append(torch.full((m, candidate_width), -1, dtype=torch.int32, device=device))
        for cands in variants:
            width = max_positions if cands is None else cands.shape[1]
            if width < top_k:
                continue
            s = _scores.paged_decode_scores(q, qs, w, pages, table, requests, visible, page_size, max_positions,
                                            width, 0, m, m, positions=cands)
            if s is None:
                return False
            o = torch.empty((m, top_k), dtype=torch.int32, device=device)
            for pdl in (False, True):
                _select.index_select(s, o, positions=cands, pdl=pdl)
    torch.cuda.synchronize(device)
    return True


class RowParIndexerOverride:
    """This target's ``CSA2Params.indexer_override`` (the shared CSA2 indexer calls it; it never imports this).

    ``decode`` serves the row-parallel decode select for ``MIN_ROWS <= b <= MAX_ROWS`` decode rows (the c16 / c32
    / c128 graphs; b <= 8 keeps the stock SM120 split decode), ``prefill`` the BF16-score prefill select of a
    shared-prefix tile. The first eager decode call per (index pages, page table, candidate width) runs
    :func:`warmup_decode` for every captured row count, so the graph runner's eager warmup compiles everything
    before its capture. ``mark_row_sharded`` / ``is_row_sharded`` record which published candidate tensors hold
    only this rank's decode rows (their consumers must take the same route)."""

    MIN_ROWS = 9
    MAX_ROWS = 128

    def __init__(self, graph_batch_sizes=(), tp_size: int = 1) -> None:
        tp = max(1, int(tp_size))
        sizes = [int(b) for b in graph_batch_sizes if self.MIN_ROWS <= int(b) <= self.MAX_ROWS]
        self.warm_rows = tuple(sorted({-(-b // tp) for b in sizes})) or (1,)
        self._warmed: set = set()
        self._sharded = weakref.WeakValueDictionary()

    def mark_row_sharded(self, published: torch.Tensor) -> None:
        self._sharded[id(published)] = published

    def is_row_sharded(self, candidates: torch.Tensor) -> bool:
        return self._sharded.get(id(candidates)) is candidates

    def _warm(self, q_data, weights, pages, table, page_size, max_positions, top_k, candidates) -> None:
        cw = int(candidates.shape[1]) if candidates is not None else None
        key = (pages.data_ptr(), table.data_ptr(), int(page_size), int(max_positions), int(top_k), cw)
        if key in self._warmed or torch.cuda.is_current_stream_capturing():
            return
        warmup_decode(pages, table, page_size, max_positions, top_k, heads=int(q_data.shape[1]),
                      rows=self.warm_rows, candidate_width=cw, weights_dtype=weights.dtype)
        self._warmed.add(key)

    def decode(self, q_data, q_scale, weights, *, pages, table, page_size, max_positions, top_k, row_start, row_end,
               candidates=None, **kwargs) -> Optional[torch.Tensor]:
        if not self.MIN_ROWS <= row_end - row_start <= self.MAX_ROWS:
            return None
        self._warm(q_data, weights, pages, table, page_size, max_positions, top_k, candidates)
        return rowpar_decode_select(q_data, q_scale, weights, pages=pages, table=table, page_size=page_size,
                                    max_positions=max_positions, top_k=top_k, row_start=row_start, row_end=row_end,
                                    candidates=candidates, **kwargs)

    def prefill(self, q_data, q_scale, weights, **kwargs) -> Optional[torch.Tensor]:
        return prefill_shared_select(q_data, q_scale, weights, **kwargs)
