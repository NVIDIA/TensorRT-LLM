# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sharing the DSA indexer prefill of long-prefix chunks across attention-DP ranks.

Under attention DP the ranks run their own requests in lockstep, so a context step lasts as long as the rank with
the largest indexer work: its query rows x keys, which grows with the request's cached prefix. On the DEP perf
target (``_k31_perf`` metadata under attention DP, TP > 1, no Helix CP) on a server that runs context chunks (an
aggregated or a disaggregated context server; not a disaggregated generation server, ``TRTLLM_DISAGG_ROLE`` =
``generation`` as the serve launcher exports it) every rank offers up to ``_SHARE_SLOTS`` (2) indexer prefill chunks
with at least
``_SHARE_MIN_KEYS`` (200000) keys and ``_SHARE_MIN_ROWS`` (1024) query rows. The offers and the rank's total indexer
work ride on the step's attention-DP count exchange (``offer_counts`` / ``take_plan``, called by the metadata's
``get_adp_token_counts`` / ``set_adp_token_counts``); a rank's offers are taken only while its work exceeds
``_SHARE_IMBALANCE`` (1.25) times the step's mean.

The taken chunks are cut into pieces inside the owner's query tiles (the tiles the owner's own indexer would run:
``prefill_q_tile``): ``_SHARE_PIECE_ROWS`` (512) rows from each tile's start. 512 rows is the logits kernel's row
block: a launch costs the same for 128 or 512 rows, so pieces of whole blocks keep the kernel's per-row rate. The
pieces go, largest first, to the rank with the least work so far among the ranks below the step's mean work (each
owner's own load counted without its taken chunks), so the ranks with spare capacity absorb them and a loaded rank
that kept its own chunk takes none. Each indexer layer then:

1. all-gathers the taken chunks' indexer inputs from their owners: the chunk's gathered index keys and key scales
   (FP8: ``head_dim`` bytes a key; FP4: ``head_dim / 2`` bytes), its index queries (with the FP4 queries' packed
   per-32 scale words), head weights and row windows (``start_shared_indexer``, on a side stream while this rank
   scores its own chunks);
2. on every rank, runs the indexer (logits + prefill Top-K, the layer's own kernels) for its pieces;
3. all-gathers the Top-K rows scored for other owners; each owner writes its chunks' rows into the layer's Top-K
   buffer, the rows of the pieces it scored itself directly (``finish_shared_indexer``).

``TRTLLM_K31_PP_COALESCE_DSA=1`` groups each taker's FP8 rows into contiguous runs within the owner tile on
PP4 x EP6–12. The row budget of each taker and the owner's Top-K tier stay fixed across grouping.

Query rows are independent, and every piece runs with the Top-K plan of its whole owner tile (``tier_rows``), so
the rows come back bit for bit as the owner alone would write them. A step shares nothing unless every rank runs a
context indexer in it (no rank skips it, none runs a CUDA graph or a query split); the plan is a host function of
the exchanged counts, the same on every rank. Elsewhere (the general target, attention TP, a disaggregated
generation server) the exchange carries no extra counts and the indexer is unchanged.

With ``TRTLLM_K31_DSA_SHARE_SKIP_TAKERS=1`` a rank whose context rows skip the indexer (every context KV length
within the Top-K: an attention-DP padding dummy of one token, or short contexts; their rows take the dense Top-K)
no longer vetoes the step: it reports itself a taker (``_TAKER``) with no indexer work and no offers, so it takes
pieces first. Its own rows still take the dense Top-K, and every piece it scores runs the same kernels on the same
gathered bytes with the owner tile's plan, so the step's Top-K rows are unchanged on every rank. The default (unset)
keeps the veto. ``TRTLLM_K31_DSA_SHARE_STATS_EVERY=N`` (default 500 with the skip takers on, else off) logs on
rank 0, every N context steps, how many shared, how many a rank vetoed though a share was due, and the pieces the
skip takers scored.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Callable, List, Optional, Sequence, Tuple

import torch

from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm.allgather_module import (
    allgather_module,
)
from tensorrt_llm._utils import nvtx_range
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_indexer import K31Indexer
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_metadata import (
        K31DSAtrtllmAttentionMetadata,
    )

#: The disaggregated worker role the serve launcher exports to every rank (unset on an aggregated server).
_DISAGG_ROLE_ENV = "TRTLLM_DISAGG_ROLE"


def disagg_role() -> Optional[str]:
    """The serving role the runtime published for this server's ranks, or None on an aggregated server.

    ``trtllm-serve --server_role`` and the disaggregated MPI launch export ``TRTLLM_DISAGG_ROLE`` (``context`` or
    ``generation``) to every rank, and the workers apply it before the model is built. The family's one reader of
    that variable: the targets and routing take the role from here. The value is normalized as the runtime
    normalizes it (``normalize_disagg_role``), so ``CONTEXT`` and ``ctx0`` also give ``context``.
    """
    from tensorrt_llm._utils import normalize_disagg_role

    return normalize_disagg_role(os.environ.get(_DISAGG_ROLE_ENV))


_ALIGN = 256
#: Unit of the exchanged indexer work: 2^20 query-key pairs.
_PAIRS_UNIT = 1 << 20

#: Indexer prefill chunks a rank offers per step (default 2; 6 under CD1 level planner).
_SHARE_SLOTS = 2
#: Keys and query rows an offered chunk has at least (default 200000 / 1024; 65536 / 512 under CD1 level planner).
_SHARE_MIN_KEYS = 200000
_SHARE_MIN_ROWS = 1024
#: A rank's offered chunks are taken only while its indexer work exceeds this multiple of the step's mean over the
#: ranks, so a balanced step pays no communication.
_SHARE_IMBALANCE = 1.25
#: Optional env overrides for tuning indexer prefill sharing thresholds (e.g. EP9 8192-tok prefill).
_SHARE_MIN_KEYS_ENV = "TRTLLM_K31_DSA_SHARE_MIN_KEYS"
_SHARE_IMBALANCE_ENV = "TRTLLM_K31_DSA_SHARE_IMBALANCE"


def _share_imbalance() -> float:
    raw = os.environ.get(_SHARE_IMBALANCE_ENV, "").strip()
    return float(raw) if raw else _SHARE_IMBALANCE


#: Rows of a piece within an owner tile.
_SHARE_PIECE_ROWS = 512
#: Gathered bytes a taken chunk costs per key and per query row (32 index heads of 128 dims), by index-key format:
#: FP8 keys + a 4-byte scale and FP8 query rows; FP4 keys + 4 UE8M0 bytes and FP4 query rows with their scale words.
_SHARE_KEY_BYTES = {False: 128 + 4, True: 64 + 4}
_SHARE_ROW_BYTES = {False: 4256, True: 2336}

#: The eligible flag a rank exchanges: 0 vetoes the step's share, ``_FULL`` runs its context indexer (and may offer
#: chunks), ``_TAKER`` skips its context indexer and only takes pieces (``TRTLLM_K31_DSA_SHARE_SKIP_TAKERS=1``).
_FULL = 1
_TAKER = 2
_SKIP_TAKERS_ENV = "TRTLLM_K31_DSA_SHARE_SKIP_TAKERS"
_LEVEL_ENV = "TRTLLM_K31_DSA_SHARE_LEVEL"
_STATS_ENV = "TRTLLM_K31_DSA_SHARE_STATS_EVERY"
_STATS_EVERY_DEFAULT = 500


def share_level_enabled() -> bool:
    """Whether the water-level prefill-share planner (CD1) is enabled (``TRTLLM_K31_DSA_SHARE_LEVEL=1``)."""
    return os.environ.get(_LEVEL_ENV, "0") == "1"


def share_slots() -> int:
    return 6 if share_level_enabled() else _SHARE_SLOTS


def share_min_keys() -> int:
    raw = os.environ.get(_SHARE_MIN_KEYS_ENV, "").strip()
    if raw:
        return int(raw)
    return 65536 if share_level_enabled() else _SHARE_MIN_KEYS


def share_min_rows() -> int:
    return 512 if share_level_enabled() else _SHARE_MIN_ROWS


def skip_takers() -> bool:
    """Whether a rank whose context rows skip the indexer joins the share as a taker (default off: it vetoes)."""
    return os.environ.get(_SKIP_TAKERS_ENV, "0") == "1"


def owner_tile(rows: int, keys: int) -> int:
    """The owner's prefill query tile of a chunk: ``K31Indexer.prefill_q_tile`` (the logits element budget)."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import dsa_indexer

    return max(1, min(rows, dsa_indexer._INDEXER_MQA_LOGITS_ELEM_BUDGET // max(1, keys)))


def num_descriptor_counts() -> int:
    """Extra per-rank counts in the attention-DP exchange: [eligible flag, indexer work in 2^20 query-key pairs] +
    (rows, keys) per slot."""
    return 2 + 2 * share_slots()


def _pad(n: int) -> int:
    return -(-n // _ALIGN) * _ALIGN


@dataclass
class ShareEntry:
    """One taken chunk: its owner rank, the owner's offer slot, its query rows and keys, and its first given row."""

    owner: int
    slot: int
    rows: int
    keys: int
    row0: int = 0


@dataclass
class SharePiece:
    """Rows ``[lo, hi)`` of taken chunk ``entry``, inside an owner tile of ``tier`` rows, scored by ``rank``."""

    entry: int
    lo: int
    hi: int
    tier: int
    rank: int


@dataclass
class SharePlan:
    """The step's taken chunks and their pieces (the same on every rank), and this rank's indices of its own taken
    chunks into ``metadata.indexer_prefill_chunks``, by slot."""

    world: int
    rank: int
    entries: List[ShareEntry]
    local_chunks: List[int] = field(default_factory=list)
    pieces: List[SharePiece] = field(default_factory=list)
    keep_rows: Optional[List[int]] = None

    def pieces_of_rank(self, r: int) -> List[SharePiece]:
        return [p for p in self.pieces if p.rank == r]

    def sent_by(self, r: int) -> List[SharePiece]:
        """The pieces rank ``r`` scores for other owners (an owner keeps the rows of its own pieces)."""
        return [p for p in self.pieces if p.rank == r and self.entries[p.entry].owner != r]

    def rows_sent_by(self, r: int) -> int:
        return sum(p.hi - p.lo for p in self.sent_by(r))


_LOGITS_ROW_BLOCK = 512


def chunk_pieces(rows: int, keys: int, piece_rows: int) -> List[Tuple[int, int, int]]:
    """``(lo, hi, rows of the enclosing owner tile)`` of a taken chunk's pieces, in row order."""
    tile = owner_tile(rows, keys)
    out = []
    for t0 in range(0, rows, tile):
        t1 = min(t0 + tile, rows)
        out += [(p0, min(p0 + piece_rows, t1), t1 - t0) for p0 in range(t0, t1, piece_rows)]
    return out


def _piece_cost(rows: int, keys: int) -> int:
    """Scoring cost of a piece in query-key pairs: the logits kernel runs whole 512-row blocks."""
    return -(-rows // _LOGITS_ROW_BLOCK) * _LOGITS_ROW_BLOCK * keys


def _coalesce_fp8_pieces(entries: List[ShareEntry], pieces: List[SharePiece]) -> List[SharePiece]:
    """Assign contiguous rows within each owner tile, keeping every rank's row budget and GVR tier."""
    coalesced = []
    i = 0
    while i < len(pieces):
        first = pieces[i]
        end = first.lo + first.tier
        rows_by_rank: dict[int, int] = {}
        while i < len(pieces) and pieces[i].entry == first.entry and pieces[i].lo < end:
            piece = pieces[i]
            rows_by_rank[piece.rank] = rows_by_rank.get(piece.rank, 0) + piece.hi - piece.lo
            i += 1
        # Budget 2 GiB of FP32 scores per launch before row-stride padding.
        # A single 512-row block is the minimum scoring unit.
        keys = entries[first.entry].keys
        blocks = max(1, (2 << 30) // (4 * keys * _LOGITS_ROW_BLOCK))
        max_rows = min(2048, blocks * _LOGITS_ROW_BLOCK)
        lo = first.lo
        for rank, count in rows_by_rank.items():
            for start in range(lo, lo + count, max_rows):
                coalesced.append(
                    SharePiece(
                        first.entry, start, min(start + max_rows, lo + count), first.tier, rank
                    )
                )
            lo += count
    return coalesced


def assign_pieces(
    entries: List[ShareEntry], work: Sequence[int], world: int, piece_rows: int
) -> List[SharePiece]:
    """The pieces of ``entries`` and their ranks: largest first, each to the least-loaded rank below the mean work
    (``work`` per rank in 2^20 query-key pairs; an owner's load counts without its taken chunks). Ties go to the
    lower rank, so every rank derives the same assignment."""
    load = [int(w) * _PAIRS_UNIT for w in work]
    for e in entries:
        load[e.owner] = max(0, load[e.owner] - e.rows * e.keys)
    mean = sum(int(w) for w in work) * _PAIRS_UNIT / world
    pieces = []
    for i, e in enumerate(entries):
        pieces += [(i, lo, hi, tier) for lo, hi, tier in chunk_pieces(e.rows, e.keys, piece_rows)]
    order = sorted(
        range(len(pieces)),
        key=lambda j: (-_piece_cost(pieces[j][2] - pieces[j][1], entries[pieces[j][0]].keys), j),
    )
    takers = [r for r in range(world) if load[r] < mean] or list(range(world))
    rank_of = [0] * len(pieces)
    for j in order:
        i, lo, hi, _ = pieces[j]
        r = min(takers, key=lambda t: (load[t], t))
        rank_of[j] = r
        load[r] += _piece_cost(hi - lo, entries[i].keys)
    return [SharePiece(i, lo, hi, tier, rank_of[j]) for j, (i, lo, hi, tier) in enumerate(pieces)]


def _metadata_shares(metadata: "K31DSAtrtllmAttentionMetadata") -> bool:
    """Whether the step shares: the DEP perf target's metadata (``_k31_perf``, attention DP over TP > 1 ranks, no
    Helix CP) on a server that runs context chunks, i.e. not a disaggregated generation server."""
    mapping = getattr(metadata, "mapping", None)
    return (
        getattr(metadata, "_k31_perf", False)
        and mapping is not None
        and mapping.enable_attention_dp
        and mapping.tp_size > 1
        and not mapping.has_cp_helix()
        and not _policy(metadata).generation
    )


def _level_ints(name: str, default: str, n: int) -> List[int]:
    vals = [int(x) for x in os.environ.get(name, default).split(",")]
    if len(vals) != n:
        raise ValueError(f"{name} takes {n} comma-separated integers")
    return vals


@dataclass(frozen=True)
class PrefillSharePolicy:
    """Settings shared by the producer and consumer of an ADP descriptor."""

    generation: bool
    slots: int
    min_keys: int
    min_rows: int
    skip_takers: bool
    imbalance: float
    max_recv_bytes: int
    min_gain: int
    gather_cost: tuple[int, ...]
    output_cost: tuple[int, ...]

    @classmethod
    def from_env(cls) -> PrefillSharePolicy:
        level = share_level_enabled()
        return cls(
            generation=disagg_role() == "generation",
            slots=share_slots(),
            min_keys=share_min_keys(),
            min_rows=share_min_rows(),
            skip_takers=skip_takers(),
            imbalance=_share_imbalance(),
            max_recv_bytes=int(
                os.environ.get("TRTLLM_K31_DSA_SHARE_MAX_RECV_BYTES", str(512 << 20))
            ),
            min_gain=_level_min_gain() if level else 0,
            gather_cost=tuple(_level_ints(_LEVEL_ENV + "_GATHER", "301,200000000,2169,274", 4))
            if level
            else (),
            output_cost=tuple(_level_ints(_LEVEL_ENV + "_OUT", "52,8192,304", 3)) if level else (),
        )


def _policy(metadata: "K31DSAtrtllmAttentionMetadata") -> PrefillSharePolicy:
    return getattr(metadata, "prefill_share_policy", None) or PrefillSharePolicy.from_env()


def _level_gather_pairs(nbytes: int, policy: PrefillSharePolicy) -> int:
    if nbytes <= 0:
        return 0
    fixed, knee, p1, p2 = policy.gather_cost
    return fixed * _PAIRS_UNIT + min(nbytes, knee) * p1 // 1000 + max(0, nbytes - knee) * p2 // 1000


def _level_out_pairs(rows_out: int, policy: PrefillSharePolicy) -> int:
    if rows_out <= 0:
        return 0
    fixed, row_bytes, p = policy.output_cost
    return fixed * _PAIRS_UNIT + rows_out * row_bytes * p // 1000


def _level_min_gain() -> int:
    return int(os.environ.get(_LEVEL_ENV + "_MIN_GAIN", "50")) * _PAIRS_UNIT


def _level_shed(offers: dict, base: Sequence[int], level: int):
    kept = list(base)
    entries: List[ShareEntry] = []
    give: List[Tuple[int, int, int, int]] = []
    for r in sorted(offers):
        need = kept[r] - level
        if need <= 0:
            continue
        for slot, rows, keys, pcs in offers[r]:
            if need <= 0:
                break
            n = 0
            while n < len(pcs) and need > 0:
                lo, hi, _ = pcs[len(pcs) - 1 - n]
                need -= (hi - lo) * keys
                kept[r] -= (hi - lo) * keys
                n += 1
            row0 = pcs[len(pcs) - n][0]
            idx = len(entries)
            entries.append(ShareEntry(r, slot, rows - row0, keys, row0))
            give += [(idx, lo - row0, hi - row0, tier) for lo, hi, tier in pcs[len(pcs) - n :]]
        if need > 0:
            return None
    if max(kept) > level:
        return None
    return kept, entries, give


def _level_bytes(entries: List[ShareEntry], use_fp4: bool) -> int:
    return sum(
        e.keys * _SHARE_KEY_BYTES[use_fp4] + e.rows * _SHARE_ROW_BYTES[use_fp4] for e in entries
    )


def build_plan_level(
    columns: Sequence[Sequence[int]],
    rank: int,
    local_chunks: List[int],
    use_fp4: bool = False,
    *,
    policy: PrefillSharePolicy | None = None,
) -> Optional[SharePlan]:
    """Water-level DSA prefill-share planner (CD1): finds the lowest common level of indexer work
    achievable across attention-DP ranks, shedding tail 512-row pieces from overloaded ranks while
    letting owners immediately score the kept head without waiting for the input all-gather."""
    world = len(columns[0])
    if world <= 1 or not all(columns[0]):
        return None
    base = [int(w) * _PAIRS_UNIT for w in columns[1]]
    policy = policy or PrefillSharePolicy.from_env()
    slots = policy.slots
    offers: dict = {}
    for r in range(world):
        mine = []
        for s in range(slots):
            rows, keys = int(columns[2 + 2 * s][r]), int(columns[3 + 2 * s][r])
            if rows > 0 and keys > 0:
                mine.append((s, rows, keys, chunk_pieces(rows, keys, _SHARE_PIECE_ROWS)))
        if mine:
            offers[r] = sorted(mine, key=lambda t: (-t[2], t[0]))
    top = max(base)
    lo = -(-sum(base) // world)
    min_gain = policy.min_gain
    if not offers or top - lo < min_gain:
        return None
    max_recv_bytes = policy.max_recv_bytes

    def room(level: int):
        shed = _level_shed(offers, base, level)
        if shed is None:
            return None
        kept, entries, give = shed
        nbytes = _level_bytes(entries, use_fp4)
        if max_recv_bytes > 0 and nbytes > max_recv_bytes:
            return None
        start = _level_gather_pairs(nbytes, policy)
        cap = sum(max(0, level - max(k, start)) for k in kept)
        need = sum(_piece_cost(hi_ - lo_, entries[i].keys) for i, lo_, hi_, _ in give)
        return shed if cap >= need else None

    best, hi = None, top
    for _ in range(14):
        if hi - lo <= _PAIRS_UNIT:
            break
        mid = (lo + hi) // 2
        shed = room(mid)
        if shed is not None:
            best, hi = shed, mid
        else:
            lo = mid + 1
    if best is None:
        return None
    kept, entries, give = best
    if not give:
        return None
    start = _level_gather_pairs(_level_bytes(entries, use_fp4), policy)
    load = [max(k, start) for k in kept]
    cost = [_piece_cost(hi_ - lo_, entries[i].keys) for i, lo_, hi_, _ in give]
    rank_of = [0] * len(give)
    for j in sorted(range(len(give)), key=lambda j: (-cost[j], j)):
        owner = entries[give[j][0]].owner
        r = min((t for t in range(world) if t != owner), key=lambda t: (load[t], t))
        rank_of[j] = r
        load[r] += cost[j]
    reached = max(max(kept), max(load[r] for r in set(rank_of)))
    rows_out = sum(hi_ - lo_ for _, lo_, hi_, _ in give)
    if top - (reached + _level_out_pairs(rows_out, policy)) < min_gain:
        return None
    pieces = [
        SharePiece(i, lo_, hi_, tier, rank_of[j]) for j, (i, lo_, hi_, tier) in enumerate(give)
    ]
    mine = [e for e in entries if e.owner == rank]
    logger.info_once(
        f"DSA prefill share level plan ({_LEVEL_ENV}=1) active: {len(entries)} chunk(s) over "
        f"{world} ranks (given rows x keys {[(e.rows, e.keys) for e in entries]}), {len(pieces)} "
        f"piece(s) on ranks {sorted(set(rank_of))}; level {reached >> 20} Mpairs vs {top >> 20} unshared",
        key="k31_dsa_prefill_share_level_active",
    )
    return SharePlan(
        world,
        rank,
        entries,
        [local_chunks[e.slot] for e in mine],
        pieces,
        [e.row0 for e in mine],
    )


def local_descriptors(metadata: "K31DSAtrtllmAttentionMetadata") -> Tuple[List[int], List[int]]:
    """This rank's [eligible, work, rows0, keys0, rows1, keys1, ...] and the offered chunk indices. ``eligible``:
    0 (the rank vetoes the share), ``_FULL`` or ``_TAKER`` (its context rows skip the indexer; no work, no offers)."""
    policy = _policy(metadata)
    slots = policy.slots
    chunks = metadata.indexer_prefill_chunks or []
    runs_context = (
        metadata.num_contexts > 0
        and metadata.num_ctx_tokens > 0
        and metadata.indexer_prefill_q_split is None
        and not metadata.is_cuda_graph
    )
    if not runs_context:
        eligible = 0
    elif not metadata.skip_indexer_for_ctx_reqs:
        eligible = _FULL
    else:
        eligible = _TAKER if policy.skip_takers else 0
    cands = []
    work = 0
    if eligible == _FULL:
        min_keys, min_rows = policy.min_keys, policy.min_rows
        for i, c in enumerate(chunks):
            rows = c.token_end - c.token_start
            keys = c.k_token_end - c.k_token_start
            work += rows * keys
            if (
                keys >= min_keys
                and rows >= min_rows
                and getattr(c, "kv_prefix_len", None) is not None
            ):
                cands.append((rows * keys, i, rows, keys))
        cands.sort(reverse=True)
        cands = cands[:slots]
        # Offered chunks keep their batch order (the all-gather layout).
        cands.sort(key=lambda t: t[1])
    desc = [eligible, -(-work // _PAIRS_UNIT)]
    for _, _, rows, keys in cands:
        desc += [rows, keys]
    desc += [0, 0] * (slots - len(cands))
    return desc, [i for _, i, _, _ in cands]


def build_plan(
    columns: Sequence[Sequence[int]],
    rank: int,
    local_chunks: List[int],
    use_fp4: bool = False,
    *,
    coalesce_fp8: bool = False,
    policy: PrefillSharePolicy | None = None,
) -> Optional[SharePlan]:
    """The step's plan from the exchanged descriptor columns (``columns[i][r]`` = count ``i`` of rank ``r``);
    ``use_fp4``: the layer's index keys are FP4 (the gathered bytes per key and row)."""
    policy = policy or PrefillSharePolicy.from_env()
    if policy.gather_cost:
        return build_plan_level(columns, rank, local_chunks, use_fp4=use_fp4, policy=policy)
    world = len(columns[0])
    if world <= 1 or not all(columns[0]):
        return None
    work = columns[1]
    bar = policy.imbalance * sum(work) / world
    entries = []
    for r in range(world):
        if work[r] <= bar:
            continue
        for s in range(policy.slots):
            rows, keys = columns[2 + 2 * s][r], columns[3 + 2 * s][r]
            if rows > 0:
                entries.append(ShareEntry(r, s, int(rows), int(keys)))
    if not entries:
        return None
    # Cap total gathered staging payload (default 512 MiB) so large DEP32 Q12288 prefill chunks
    # do not fragment cross-stream HBM and stall all ranks in allocator reclamation.
    max_recv_bytes = policy.max_recv_bytes
    if max_recv_bytes > 0:
        by_work = sorted(entries, key=lambda e: (e.rows * e.keys, -e.owner, -e.slot), reverse=True)
        kept = []
        used = 0
        for e in by_work:
            b = e.keys * _SHARE_KEY_BYTES[use_fp4] + e.rows * _SHARE_ROW_BYTES[use_fp4]
            if used + b > max_recv_bytes:
                continue
            kept.append(e)
            used += b
        if not kept:
            return None
        kept.sort(key=lambda e: (e.owner, e.slot))
        entries = kept
    owned_slots = [e.slot for e in entries if e.owner == rank]
    pieces = assign_pieces(entries, work, world, _SHARE_PIECE_ROWS)
    if coalesce_fp8 and not use_fp4:
        pieces = _coalesce_fp8_pieces(entries, pieces)
    logger.info_once(
        f"DSA prefill share active: {len(entries)} chunk(s) over {world} ranks "
        f"(rows x keys {[(e.rows, e.keys) for e in entries]}), {len(pieces)} piece(s) on ranks "
        f"{sorted({p.rank for p in pieces})}",
        key="k31_dsa_prefill_share_active",
    )
    takers = sorted({p.rank for p in pieces if columns[0][p.rank] == _TAKER})
    if takers:
        logger.info_once(
            f"DSA prefill share: ranks that skip the indexer take pieces ({_SKIP_TAKERS_ENV}=1); first on "
            f"ranks {takers}, {sum(columns[0][p.rank] == _TAKER for p in pieces)} of {len(pieces)} piece(s)",
            key="k31_dsa_prefill_share_skip_takers",
        )
    return SharePlan(world, rank, entries, [local_chunks[s] for s in owned_slots], pieces)


class ShareStats:
    """Share outcomes of the context steps (host counts; the plan is the same on every rank, so one rank logs)."""

    FIELDS = ("steps", "shared", "shared_takers", "vetoed", "unneeded", "pieces", "taker_pieces")

    def __init__(self, every: int) -> None:
        self.every = every
        self.total = dict.fromkeys(self.FIELDS, 0)
        self.window = dict.fromkeys(self.FIELDS, 0)

    def note(self, columns: Sequence[Sequence[int]], plan: Optional[SharePlan]) -> Optional[str]:
        """Count one exchange (``columns`` as ``build_plan`` takes them); the log line every ``every`` steps."""
        world = len(columns[0])
        if world <= 1 or not any(columns[0]):
            return None
        work = columns[1]
        bar = _SHARE_IMBALANCE * sum(work) / world
        due = any(
            work[r] > bar and any(columns[2 + 2 * s][r] > 0 for s in range((len(columns) - 2) // 2))
            for r in range(world)
        )
        row = dict.fromkeys(self.FIELDS, 0)
        row["steps"] = 1
        if plan is not None:
            taker_pieces = sum(columns[0][p.rank] == _TAKER for p in plan.pieces)
            row.update(
                shared=1,
                shared_takers=int(taker_pieces > 0),
                pieces=len(plan.pieces),
                taker_pieces=taker_pieces,
            )
        elif due and not all(columns[0]):
            row["vetoed"] = 1
        else:
            row["unneeded"] = 1
        for k, v in row.items():
            self.total[k] += v
            self.window[k] += v
        if self.window["steps"] < self.every:
            return None
        w, t = self.window, self.total
        line = (
            f"DSA prefill share stats: last {w['steps']} context steps: shared {w['shared']} "
            f"({w['shared_takers']} with skip-indexer takers, {w['taker_pieces']} of {w['pieces']} pieces on them), "
            f"vetoed {w['vetoed']} (a share was due but a rank could not take part), no share due {w['unneeded']}; "
            f"since start: {t['shared']} shared / {t['vetoed']} vetoed / {t['steps']} steps"
        )
        self.window = dict.fromkeys(self.FIELDS, 0)
        return line


_STATS: Optional[ShareStats] = None


def _stats() -> Optional[ShareStats]:
    """The process's share counter, or None when its log is off (``TRTLLM_K31_DSA_SHARE_STATS_EVERY``)."""
    global _STATS
    if _STATS is None:
        default = _STATS_EVERY_DEFAULT if skip_takers() else 0
        _STATS = ShareStats(int(os.environ.get(_STATS_ENV, str(default))))
    return _STATS if _STATS.every > 0 else None


# Contiguous suffixes select the same per-query Top-K tier as the complete owner tile.
_CONTIGUOUS_READY = 4
_SUFFIX_READY = 8
_CONTIGUOUS_ROWS = 128
_CONTIGUOUS_CALL_PAIRS = 8 << 20
_CONTIGUOUS_INPUT_LIMIT = 160 << 20
_CONTIGUOUS_OUTPUT_LIMIT = 96 << 20


def contiguous_prefill_deployment(model_config, sparse, cache_config) -> bool:
    """Fix the supported SM103 NVFP4 context layout when the model's cache manager is created."""
    mapping = model_config.mapping
    config = model_config.pretrained_config
    text = getattr(config, "text_config", None) or config
    if not (
        disagg_role() == "context"
        and share_level_enabled()
        and not any(
            os.environ.get(_LEVEL_ENV + suffix) for suffix in ("_GATHER", "_OUT", "_MIN_GAIN")
        )
        and os.environ.get("TRTLLM_THROWAWAY_TOPK", "0") == "0"
        and os.environ.get("TRTLLM_THROWAWAY_TOPK_SHARED", "0") == "0"
        and not share_out_pull_enabled()
        and os.environ.get("TRTLLM_K31_PP_COALESCE_DSA") == "1"
        and mapping.pp_size == 4
        and mapping.tp_size == mapping.moe_ep_size
        and mapping.tp_size in (6, 7, 8, 10)
        and mapping.cp_size == 1
        and mapping.enable_attention_dp
        and model_config.max_num_tokens == 8192
        and model_config.moe_load_balancer is None
        and text.hidden_size == 7168
        and getattr(cache_config, "dtype", None) == "fp8"
        and sparse.indexer_k_dtype == "fp8"
        and (sparse.index_n_heads, sparse.index_head_dim, sparse.index_topk) == (32, 128, 2048)
        and torch.cuda.is_available()
    ):
        return False
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import dsa_indexer

    try:
        limit = int(os.environ.get("TRTLLM_K31_DSA_SHARE_MAX_RECV_BYTES", str(512 << 20)))
        min_keys = share_min_keys()
    except ValueError:
        return False
    if (
        min_keys != 98304
        or 0 < limit < _CONTIGUOUS_INPUT_LIMIT
        or dsa_indexer._INDEXER_MQA_LOGITS_ELEM_BUDGET != 1 << 30
    ):
        return False
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    return (device.major, device.minor, device.multi_processor_count) == (
        10,
        3,
        152,
    ) and dsa_indexer.get_num_sms() == 152


def _prefill_share_vote(metadata, eligible: int) -> int:
    """Vote for changing owner cuts or just redistributing already shared rows."""
    manager = getattr(metadata, "kv_cache_manager", None)
    if not (
        eligible in (_FULL, _TAKER)
        and getattr(manager, "contiguous_dsa_prefill", False) is True
        and getattr(manager, "tokens_per_block", 0) == 64
        and getattr(metadata, "coalesce_shared_prefill", False)
        and not metadata.is_cuda_graph
        and 0 < metadata.num_ctx_tokens == metadata.num_tokens <= 8192
        and not torch.compiler.is_compiling()
        and not torch.cuda.is_current_stream_capturing()
    ):
        return 0
    chunks = metadata.indexer_prefill_chunks or []
    # A full lane without chunk descriptors runs unmeasured local work.
    if eligible == _FULL and not chunks:
        return 0
    if (
        eligible == _TAKER
        or metadata.num_ctx_tokens < 8128
        or not 1 <= len(chunks) == metadata.num_contexts <= 4
    ):
        return _SUFFIX_READY
    for chunk in chunks:
        rows = chunk.token_end - chunk.token_start
        keys = chunk.k_token_end - chunk.k_token_start
        if not (
            rows > 0
            and 16384 <= keys <= 139264
            and getattr(chunk, "kv_prefix_len", None) == keys - rows
            and (keys - rows) % 64 == 0
        ):
            return _SUFFIX_READY
    return _CONTIGUOUS_READY


def _contiguous_level_plan(
    columns: Sequence[Sequence[int]], local_chunks: List[int], original: SharePlan
) -> SharePlan:
    """Move a contiguous suffix of a long request while preserving its original selector tiers."""
    world = original.world
    if world not in (6, 7, 8, 10) or original.keep_rows is None or len(columns) != 14:
        return original
    work = [int(value) * _PAIRS_UNIT for value in columns[1]]
    original_max = max(work)
    target = (sum(work) + world - 1) // world
    entries: List[ShareEntry] = []
    # (entry, first row, limit row, original tile length, key count).
    offers: List[Tuple[int, int, int, int, int]] = []
    for owner in range(world):
        slots = sorted(range(6), key=lambda s: (-columns[3 + 2 * s][owner], s))
        for slot in slots:
            rows = int(columns[2 + 2 * slot][owner])
            keys = int(columns[3 + 2 * slot][owner])
            excess = work[owner] - target
            if not rows or not keys or excess <= _CONTIGUOUS_ROWS * (keys // 3):
                continue
            row_groups = max(1, round(excess / (keys * _CONTIGUOUS_ROWS)))
            given = min(rows, row_groups * _CONTIGUOUS_ROWS)
            if given < 64:
                continue
            kept = rows - given
            if 0 < kept < 32 and keys < 131072:
                return original
            entry = len(entries)
            entries.append(ShareEntry(owner, slot, given, keys, kept))
            work[owner] -= given * keys
            tile = owner_tile(rows, keys)
            start = kept
            while start < rows:
                tile_start = start // tile * tile
                end = min(tile_start + tile, rows)
                offers.append((entry, start - kept, end - kept, end - tile_start, keys))
                start = end

    if not offers:
        return original
    # Helpers score at most 2048 rows. A changed owner call must keep the same
    # dense selector as its unsplit request, including the raw order for ties.
    old_heads = {(e.owner, e.slot): e.row0 for e in original.entries}
    new_heads = {(e.owner, e.slot): e.row0 for e in entries}
    for owner, slot in old_heads.keys() | new_heads.keys():
        rows = int(columns[2 + 2 * slot][owner])
        kept_before = old_heads.get((owner, slot), rows)
        kept_after = new_heads.get((owner, slot), rows)
        if kept_before != kept_after and (
            4096 in (kept_before, kept_after) or max(kept_before, kept_after) >= 7168
        ):
            return original

    # Match the normal packed input format, including native part alignment, and the INT32 output.
    packed_bytes = sum(_entry_layout(e.rows, e.keys, 128, 4096, 128)[1] for e in entries)
    returned_bytes = sum(e.rows for e in entries) * 8192
    if packed_bytes > _CONTIGUOUS_INPUT_LIMIT or returned_bytes > _CONTIGUOUS_OUTPUT_LIMIT:
        return original

    pieces: List[SharePiece] = []
    for index, start, limit, tier, keys in sorted(
        offers, key=lambda part: (-(part[2] - part[1]) * part[4], part[0], part[1])
    ):
        helpers = [r for r in range(world) if r != entries[index].owner]
        while start < limit:
            helper = min(helpers, key=work.__getitem__)
            room = max(_CONTIGUOUS_ROWS, (target + _CONTIGUOUS_CALL_PAIRS - work[helper]) // keys)
            count = max(
                _CONTIGUOUS_ROWS,
                (room + _CONTIGUOUS_ROWS // 2) // _CONTIGUOUS_ROWS * _CONTIGUOUS_ROWS,
            )
            remaining = limit - start
            if remaining <= count + _CONTIGUOUS_ROWS // 2:
                count = remaining
            count = min(count, 2048, max(1, (2 << 30) // (keys * 4)), remaining)
            # A short midrange launch selects DeepGEMM's unscheduled scorer specialization.
            if count < 32 and keys < 131072:
                return original
            padded_rows = (count + 3) // 4 * 4
            key_stride = (keys + 511) // 256 * 256
            schedule_words = 2 * (padded_rows // 4) + 3 * 152
            if (padded_rows * key_stride + schedule_words) * 4 > 2 << 30:
                return original
            pieces.append(SharePiece(index, start, start + count, tier, helper))
            work[helper] += count * keys + _CONTIGUOUS_CALL_PAIRS
            start += count

    if max(work) >= original_max:
        return original
    pieces.sort(key=lambda piece: (piece.entry, piece.lo))
    owned = [e for e in entries if e.owner == original.rank]
    return SharePlan(
        world,
        original.rank,
        entries,
        [local_chunks[e.slot] for e in owned],
        pieces,
        [e.row0 for e in owned],
    )


def _balance_long_suffixes(
    columns: Sequence[Sequence[int]], plan: SharePlan, policy: PrefillSharePolicy
) -> SharePlan:
    """Reassign only rows already shared by the level plan, within their original query tiles.

    Keeping the same owners, slots and cuts preserves hybrid Top-K eligibility, the input
    gather and the total return bytes. Only the helpers' return counts can change.
    """
    if (
        plan.world != 10
        or len(columns) != 14
        or plan.keep_rows is None
        or sum(e.rows for e in plan.entries) * 8192 > _CONTIGUOUS_OUTPUT_LIMIT
        or any(e.keys < 98304 or e.keys > 1 << 20 for e in plan.entries)
    ):
        return plan

    # Estimate work in equivalent query-key pairs. Short
    # helper pieces use dense scoring, while large retained heads can run
    # the paired FP8 filter. The estimates affect placement only.
    row_cost = 24 << 10
    call_cost = 16 * _PAIRS_UNIT
    kept = {(e.owner, e.slot): e.row0 for e in plan.entries}
    load = [int(pairs) * _PAIRS_UNIT for pairs in columns[1]]
    for rank, pairs in enumerate(columns[1]):
        if not pairs:
            continue
        # Work for unoffered chunks is already in the exchanged pair count.
        # Charge their share of an 8K lane for the row-wise Top-K pass too.
        local_rows = 8192
        for slot in range(6):
            rows = int(columns[2 + 2 * slot][rank])
            if not rows:
                break
            keys = int(columns[3 + 2 * slot][rank])
            head = kept.get((rank, slot), rows)
            local_rows -= rows - head
            if not head:
                continue
            load[rank] += call_cost
            if (
                (head in (4096, 8192) and 98304 <= keys <= 262144)
                or (7168 <= head <= 8192 and 106496 <= keys <= 524288)
                or (3584 <= head <= 6144 and 196608 <= keys <= 614400)
                or (6144 < head < 7168 and 196608 <= keys <= 352256)
            ):
                load[rank] += head * (keys * 2 // 3 + (52 << 10) - keys - row_cost)
        load[rank] += local_rows * row_cost
    spans = []
    for i, entry in enumerate(plan.entries):
        load[entry.owner] -= entry.rows * entry.keys
        rows = entry.row0 + entry.rows
        tile = owner_tile(rows, entry.keys)
        # The first suffix can start inside a tile. Its tier includes the retained head.
        for base in range(entry.row0 // tile * tile, rows, tile):
            end = min(base + tile, rows)
            lo = max(0, base - entry.row0)
            hi = end - entry.row0
            spans.append((-(hi - lo) * (entry.keys + row_cost), i, lo, hi, end - base))

    start = _level_gather_pairs(_level_bytes(plan.entries, False), policy)
    load = [max(start, value) for value in load]
    previous = load.copy()
    for piece in plan.pieces:
        rows = piece.hi - piece.lo
        previous[piece.rank] += rows * (plan.entries[piece.entry].keys + row_cost) + call_cost
    target = (sum(previous) + plan.world - 1) // plan.world
    pieces = []
    for _, i, lo, hi, tier in sorted(spans):
        entry = plan.entries[i]
        # Bound each padded FP32 score matrix and its schedule to 2 GiB.
        stride = (entry.keys + 511) // 256 * 256
        limit = ((1 << 29) - 3 * 152) // (4 * stride + 2) * 4
        limit = min(2048, limit // _CONTIGUOUS_ROWS * _CONTIGUOUS_ROWS)
        helpers = [r for r in range(plan.world) if r != entry.owner]
        while lo < hi:
            rank = min(helpers, key=load.__getitem__)
            room = (target - load[rank] - call_cost) // (entry.keys + row_cost)
            units = max(1, (room + _CONTIGUOUS_ROWS // 2) // _CONTIGUOUS_ROWS)
            count = min(limit, units * _CONTIGUOUS_ROWS, hi - lo)
            if hi - lo <= limit and hi - lo - count <= 96:
                count = hi - lo
            # Keep small, midrange pieces on the scheduled MQA path.
            if entry.keys < 131072 and count < 32:
                return plan
            pieces.append(SharePiece(i, lo, lo + count, tier, rank))
            load[rank] += count * (entry.keys + row_cost) + call_cost
            lo += count

    if max(load) + _CONTIGUOUS_CALL_PAIRS >= max(previous):
        return plan
    pieces.sort(key=lambda p: (p.entry, p.lo))
    return replace(plan, pieces=pieces)


def offer_counts(metadata: "K31DSAtrtllmAttentionMetadata") -> List[int]:
    """The counts this rank appends to the attention-DP exchange: none unless sharing is on."""
    metadata.indexer_share_plan = None
    if not _metadata_shares(metadata):
        return []
    desc, metadata._share_local_chunks = local_descriptors(metadata)
    desc[0] |= _prefill_share_vote(metadata, desc[0])
    return desc


def take_plan(
    metadata: "K31DSAtrtllmAttentionMetadata", columns: List[List[int]]
) -> List[List[int]]:
    """Strip this module's columns off the exchanged counts and set the step's plan; the columns unchanged unless
    sharing is on."""
    if not _metadata_shares(metadata):
        return columns
    policy = _policy(metadata)
    n = 2 + 2 * policy.slots
    offers = columns[-n:]
    eligible = offers[0]
    contiguous = all(value == (_FULL | _CONTIGUOUS_READY) for value in eligible)
    ready = _CONTIGUOUS_READY | _SUFFIX_READY
    suffix = all(
        value in (_FULL | _CONTIGUOUS_READY, _FULL | _SUFFIX_READY, _TAKER | _SUFFIX_READY)
        for value in eligible
    )
    if any(value & ready for value in eligible):
        offers = [[value & ~ready for value in eligible], *offers[1:]]
    metadata.indexer_share_plan = build_plan(
        offers,
        metadata.mapping.tp_rank,
        getattr(metadata, "_share_local_chunks", []),
        use_fp4=bool(getattr(metadata.kv_cache_manager, "use_fp4", False)),
        coalesce_fp8=getattr(metadata, "coalesce_shared_prefill", False),
        policy=policy,
    )
    if contiguous and metadata.indexer_share_plan is not None:
        metadata.indexer_share_plan = _contiguous_level_plan(
            offers, metadata._share_local_chunks, metadata.indexer_share_plan
        )
    elif suffix and metadata.indexer_share_plan is not None:
        metadata.indexer_share_plan = _balance_long_suffixes(
            offers, metadata.indexer_share_plan, policy
        )
    stats = _stats()
    if stats is not None:
        line = stats.note(offers, metadata.indexer_share_plan)
        if line is not None and metadata.mapping.tp_rank == 0:
            logger.info(line)
    return columns[:-n]


def _try_throwaway_topk_shared(
    indexer: "K31Indexer",
    q_slice: torch.Tensor,
    k_data: torch.Tensor,
    k_scale: torch.Tensor,
    weights_slice: torch.Tensor,
    out: torch.Tensor,
    kv_prefix_len: int,
    max_seq_len: Optional[int] = None,
) -> bool:
    """Run fused ThrowawayPrefillTopK for a single-request shared prefill slice when opted in."""
    hybrid = getattr(indexer, "fp8_hybrid_topk", None)
    if hybrid is not None and hybrid(q_slice, weights_slice, k_data, k_scale, out, kv_prefix_len):
        return True
    if (
        os.environ.get("TRTLLM_THROWAWAY_TOPK_SHARED", "0") != "1"
        or getattr(indexer, "use_fp4", False)
        or k_data.shape[0] <= indexer.index_topk
        or q_slice.shape[0] <= 0
        or kv_prefix_len < 0
        or kv_prefix_len + q_slice.shape[0] > k_data.shape[0]
    ):
        return False
    tw = getattr(indexer, "_k31_tw_topk", None)
    if tw is None:
        from tensorrt_llm._torch.attention.backends.sparse.dsa.throwaway_topk import (
            get_throwaway_prefill_topk,
            throwaway_topk_supported,
        )

        if not throwaway_topk_supported(indexer.n_heads, indexer.head_dim):
            indexer._k31_tw_topk = False
            return False
        tw = get_throwaway_prefill_topk(
            n_heads=indexer.n_heads,
            index_topk=indexer.index_topk,
            compress_ratio=1,
            max_context_length=max(131072, int(max_seq_len or 0), int(k_data.shape[0])),
            device=q_slice.device,
            qkv_dtype="fp8",
        )
        indexer._k31_tw_topk = tw if tw is not None else False
    if not tw or not tw.can_run(k_data.shape[0]):
        return False
    pc = getattr(indexer, "_k31_tw_shared_pc", None)
    if pc is None:
        pc = indexer._k31_tw_shared_pc = {}
    elif len(pc) > 64:
        pc.clear()
    logger.info_once(
        f"Kimi K3.1 TRTLLM_THROWAWAY_TOPK_SHARED=1 active in dsa_prefill_share "
        f"(H={indexer.n_heads}, topk={indexer.index_topk})",
        key="k31_throwaway_topk_shared_active",
    )
    return bool(
        tw.run_chunk(
            q_slice,
            weights_slice,
            k_data,
            k_scale.reshape(-1),
            out,
            kv_prefix_len=kv_prefix_len,
            plan_cache=pc,
        )
    )


def score_piece(
    indexer: "K31Indexer",
    q: torch.Tensor,
    k_data: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    out: torch.Tensor,
    lo: int,
    hi: int,
    tier: int,
    q_scale: Optional[torch.Tensor] = None,
    max_seq_len: Optional[int] = None,
) -> None:
    """Prefill Top-K of rows ``[lo, hi)`` of a chunk (``q`` ... ``row_ends`` and ``q_scale``, the FP4 queries'
    scale words, the whole chunk's rows), inside an owner tile of ``tier`` rows, into ``out`` (``hi - lo`` rows):
    one launch with the owner tile's Top-K plan."""
    # Every shared chunk in dsa_prefill_share is one long-prefix causal request (k_data covers [0..prefix+rows),
    # and the shared tail q covers the last q.shape[0] tokens of the chunk).
    if hi > lo and _try_throwaway_topk_shared(
        indexer,
        q[lo:hi],
        k_data,
        k_scale,
        weights[lo:hi],
        out,
        kv_prefix_len=(int(k_data.shape[0]) - int(q.shape[0])) + int(lo),
        max_seq_len=max_seq_len,
    ):
        return
    indexer.forward_prepared(
        q[lo:hi],
        k_data,
        k_scale,
        weights[lo:hi],
        row_starts[lo:hi],
        row_ends[lo:hi],
        out,
        tier_rows=tier,
        q_scale=None if q_scale is None else q_scale[lo:hi],
    )


def _entry_layout(
    rows: int,
    keys: int,
    key_bytes: int,
    q_row_bytes: int,
    w_row_bytes: int,
    qs_row_bytes: int = 0,
) -> Tuple[dict, int]:
    """Byte offsets of one taken chunk's parts in its owner's all-gather contribution, and its padded size."""
    parts = (
        ("k", keys * key_bytes),
        ("s", keys * 4),
        ("q", rows * q_row_bytes),
        ("qs", rows * qs_row_bytes),
        ("w", rows * w_row_bytes),
        ("ks", rows * 4),
        ("ke", rows * 4),
    )
    offs, o = {}, 0
    for name, nbytes in parts:
        offs[name] = o
        o += _pad(nbytes)
    return offs, o


_SIDE_STREAMS: dict = {}


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    st = _SIDE_STREAMS.get(device.index)
    if st is None:
        st = _SIDE_STREAMS[device.index] = torch.cuda.Stream(device=device)
    return st


OUT_PULL_ENV = "TRTLLM_K31_DSA_SHARE_OUT_PULL"
_OUT_PULL_ENV_ALIAS = "TLLM_K31_CX1_SHARE_OUT_PULL"


def _out_pull_env_get(suffix: str = "") -> Optional[str]:
    for base in (OUT_PULL_ENV, _OUT_PULL_ENV_ALIAS):
        val = os.environ.get(base + suffix)
        if val is not None:
            return val
    return None


def share_out_pull_enabled() -> bool:
    """CX1: ``TRTLLM_K31_DSA_SHARE_OUT_PULL=1`` (or legacy ``TLLM_K31_CX1_SHARE_OUT_PULL=1``;
    default 0) returns the Top-K rows a rank scored for other owners point-to-point over MNNVL
    instead of through step 3's ragged all-gather. Each rank scores its pieces for other owners
    into its slot of a double-buffered MNNVL pool; a tiny all-gather acts as the barrier; each
    owner copies only its own rows from the scorers' slots via NVLink copy engine. Falls back to
    the all-gather whenever the largest per-rank contribution exceeds the slot size or MNNVL is
    unavailable."""
    val = _out_pull_env_get()
    return val is not None and val.strip().lower() in ("1", "true", "yes", "on")


def share_out_pull_slot_bytes() -> int:
    """Bytes of one out-pull pool slot per rank (two alternating slots); default 128 MiB."""
    val = _out_pull_env_get("_SLOT_MB")
    return int(val if val else "128") << 20


def share_out_pull_verify() -> int:
    """Verify the first N out-pulled calls against the ragged all-gather (default 0)."""
    val = _out_pull_env_get("_VERIFY")
    return int(val or 0)


class _ShareOutMemory(MnnvlMemory):
    """MNNVL pool of the attention-DP group for the out-pull."""


class _ShareOutPull:
    """Per-rank MNNVL out-pull pool state (double-buffered slots + verify counters)."""

    def __init__(self, mapping, device: torch.device):
        self.slot_bytes = share_out_pull_slot_bytes()
        MnnvlMemory.initialize()
        self.mem = _ShareOutMemory(mapping, 2 * self.slot_bytes)
        self.pools = self.mem.as_torch_strided_tensor(torch.uint8)
        self.world = self.pools.shape[0]
        self.next = 0
        self.verify = [share_out_pull_verify(), 0, 0]  # left, calls, matched
        self.token = torch.zeros(1, dtype=torch.int32, device=device)
        logger.info(
            f"DSA prefill share out-pull ({OUT_PULL_ENV}): MNNVL pool of {self.world} ranks x 2 x "
            f"{self.slot_bytes >> 20} MiB"
        )

    def take(self) -> int:
        s = self.next
        self.next ^= 1
        return s

    def rows(self, rank: int, base: int, row0: int, nrows: int, k: int) -> torch.Tensor:
        """Rows ``[row0, row0 + nrows)`` of rank ``rank``'s contribution at byte ``base`` as int32 [n, k]."""
        rb = 4 * k
        return (
            self.pools[rank, base + row0 * rb : base + (row0 + nrows) * rb]
            .view(torch.int32)
            .view(nrows, k)
        )


_OUT_PULL: dict = {}


def _share_out_pull(mapping, device: torch.device) -> Optional["_ShareOutPull"]:
    key = (
        device.index,
        mapping.tp_size,
        mapping.tp_rank,
        tuple(mapping.tp_group),
    )
    st = _OUT_PULL.get(key)
    if st is None:
        if not MnnvlMemory.supports_mnnvl():
            return None
        st = _OUT_PULL[key] = _ShareOutPull(mapping, device)
    return st


@dataclass
class PendingShare:
    """An indexer layer's shared prefill between ``start_shared_indexer`` and ``finish_shared_indexer``."""

    plan: SharePlan
    layouts: list
    contrib: List[int]
    recv: torch.Tensor
    done: torch.cuda.Event
    q_dtype: torch.dtype
    q_shape: Tuple[int, ...]
    w_dtype: torch.dtype
    w_cols: int
    key_bytes: int
    q_row_bytes: int
    w_row_bytes: int
    qs_dtype: Optional[torch.dtype] = None
    qs_shape: Tuple[int, ...] = ()
    qs_row_bytes: int = 0
    keep: Optional[dict] = None
    gather_keys: Optional[Callable[[int, int], Tuple[torch.Tensor, torch.Tensor]]] = None


@nvtx_range("k31_dsa_prefill_share_start")
def start_shared_indexer(
    indexer: "K31Indexer",
    metadata: "K31DSAtrtllmAttentionMetadata",
    q: torch.Tensor,
    weights: torch.Tensor,
    gather_keys: Callable[[int, int], Tuple[torch.Tensor, torch.Tensor]],
    q_scale: Optional[torch.Tensor] = None,
) -> PendingShare:
    """Step 1 of the module docstring (a collective over the attention-DP group). ``gather_keys(k_token_start,
    num_keys)`` returns a chunk's index keys and key scales from this layer's index-K cache; ``q_scale`` is the FP4
    queries' packed per-32 scale words (rows as ``q``), which FP4 index keys require."""
    plan: SharePlan = metadata.indexer_share_plan
    me = plan.rank
    dev = q.device
    if indexer.use_fp4 and q_scale is None:
        raise ValueError(
            "The FP4 indexer prefill share requires the queries' packed per-32 scale words"
        )
    if not indexer.use_fp4:
        q_scale = None
    key_bytes = indexer.head_dim // 2 if indexer.use_fp4 else indexer.head_dim
    q_row_bytes = q[0].numel() * q.element_size()
    w_row_bytes = weights.shape[1] * weights.element_size()
    qs_row_bytes = 0 if q_scale is None else q_scale[0].numel() * q_scale.element_size()
    layouts = [
        _entry_layout(e.rows, e.keys, key_bytes, q_row_bytes, w_row_bytes, qs_row_bytes)
        for e in plan.entries
    ]
    contrib = [0] * plan.world
    for e, (_, size) in zip(plan.entries, layouts):
        contrib[e.owner] += size

    # This rank's taken chunks, packed in slot order.
    send = torch.empty(contrib[me], dtype=torch.uint8, device=dev)
    o = 0
    keep = None
    mine = [(e, lay) for e, lay in zip(plan.entries, layouts) if e.owner == me]
    for (e, (offs, size)), ci in zip(mine, plan.local_chunks):
        chunk = metadata.indexer_prefill_chunks[ci]
        k_data, k_scale = gather_keys(chunk.k_token_start, e.keys)
        t0, t1 = chunk.token_start + e.row0, chunk.token_end
        if e.row0:
            keep = keep or {}
            keep[ci] = e.row0
        parts = [
            ("k", k_data),
            ("s", k_scale),
            ("q", q[t0:t1]),
            ("w", weights[t0:t1]),
            ("ks", chunk.cu_seqlen_ks[e.row0 :] if e.row0 else chunk.cu_seqlen_ks),
            ("ke", chunk.cu_seqlen_ke[e.row0 :] if e.row0 else chunk.cu_seqlen_ke),
        ]
        if q_scale is not None:
            parts.append(("qs", q_scale[t0:t1]))
        for name, src in parts:
            flat = src.contiguous().view(torch.uint8).reshape(-1)
            send[o + offs[name] : o + offs[name] + flat.numel()].copy_(flat)
        o += size
    side = _side_stream(dev)
    side.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(side):
        # Gather in 8-byte int64 elements so >2 GiB DEP32 Q12288 payloads never overflow int32 dim-0.
        recv = allgather_module(
            send.view(torch.int64), metadata.mapping, 0, [c // 8 for c in contrib]
        ).view(torch.uint8)
        send.record_stream(side)
        done = torch.cuda.Event()
        done.record(side)
    return PendingShare(
        plan,
        layouts,
        contrib,
        recv,
        done,
        q.dtype,
        tuple(q.shape[1:]),
        weights.dtype,
        weights.shape[1],
        key_bytes,
        q_row_bytes,
        w_row_bytes,
        None if q_scale is None else q_scale.dtype,
        () if q_scale is None else tuple(q_scale.shape[1:]),
        qs_row_bytes,
        keep,
        gather_keys,
    )


def score_kept_head(
    indexer: "K31Indexer",
    metadata: "K31DSAtrtllmAttentionMetadata",
    pending: Optional[PendingShare],
    chunk_idx: int,
    q: torch.Tensor,
    weights: torch.Tensor,
    topk_indices_buffer: torch.Tensor,
    q_scale: Optional[torch.Tensor] = None,
) -> None:
    """CD1 level plan: score the kept head ``[0, row0)`` of a taken chunk immediately on the owner."""
    if pending is None or not pending.keep or chunk_idx not in pending.keep:
        return
    row0 = pending.keep[chunk_idx]
    chunk = metadata.indexer_prefill_chunks[chunk_idx]
    rows = chunk.token_end - chunk.token_start
    keys = chunk.k_token_end - chunk.k_token_start
    k_data, k_scale = pending.gather_keys(chunk.k_token_start, keys)
    max_seq_len = getattr(getattr(metadata, "kv_cache_manager", None), "max_seq_len", None)
    if (
        row0 > 0
        and getattr(chunk, "kv_prefix_len", None) is not None
        and _try_throwaway_topk_shared(
            indexer,
            q[chunk.token_start : chunk.token_start + row0],
            k_data,
            k_scale,
            weights[chunk.token_start : chunk.token_start + row0],
            topk_indices_buffer[chunk.token_start : chunk.token_start + row0, :],
            kv_prefix_len=int(chunk.kv_prefix_len),
            max_seq_len=max_seq_len,
        )
    ):
        return
    tile = owner_tile(rows, keys)
    for c0 in range(0, row0, tile):
        c1 = min(c0 + tile, rows)
        cut = min(c1, row0)
        g0, g1 = chunk.token_start + c0, chunk.token_start + cut
        indexer.forward_prepared(
            q[g0:g1],
            k_data,
            k_scale,
            weights[g0:g1],
            chunk.cu_seqlen_ks[c0:cut],
            chunk.cu_seqlen_ke[c0:cut],
            topk_indices_buffer[g0:g1, :],
            tier_rows=None if cut == c1 else c1 - c0,
            q_scale=None if q_scale is None else q_scale[g0:g1],
        )


@nvtx_range("k31_dsa_prefill_share_finish")
def finish_shared_indexer(
    indexer: "K31Indexer",
    metadata: "K31DSAtrtllmAttentionMetadata",
    pending: PendingShare,
    topk_indices_buffer: torch.Tensor,
) -> None:
    """Steps 2-3 of the module docstring (a collective over the attention-DP group)."""
    dev = topk_indices_buffer.device
    main = torch.cuda.current_stream(dev)
    main.wait_event(pending.done)
    reuse_on_side = (
        pending.plan.world == 8
        and metadata.mapping.pp_size == 4
        and not metadata.is_cuda_graph
        and not torch.cuda.is_current_stream_capturing()
    )
    if not reuse_on_side:
        pending.recv.record_stream(main)
    try:
        _score_received_chunks(indexer, metadata, pending, topk_indices_buffer)
    finally:
        if reuse_on_side:
            # All reads of recv and its views have been enqueued on main. The gather stream
            # can reuse the allocation behind this wait, including after a partial forward.
            _side_stream(dev).wait_stream(main)


def _score_received_chunks(
    indexer: "K31Indexer",
    metadata: "K31DSAtrtllmAttentionMetadata",
    pending: PendingShare,
    topk_indices_buffer: torch.Tensor,
) -> None:
    """Score this rank's pieces and return the selected rows to their owners."""
    plan, layouts, contrib, recv = pending.plan, pending.layouts, pending.contrib, pending.recv
    world, me = plan.world, plan.rank
    dev = topk_indices_buffer.device
    starts = [sum(contrib[:r]) for r in range(world)]
    seen = [0] * world
    views = []
    for e, (offs, size) in zip(plan.entries, layouts):
        base = starts[e.owner] + seen[e.owner]
        seen[e.owner] += size

        def view(name, nbytes, dtype, shape, base=base, offs=offs):
            return recv[base + offs[name] : base + offs[name] + nbytes].view(dtype).view(shape)

        views.append(
            (
                view(
                    "q", e.rows * pending.q_row_bytes, pending.q_dtype, (e.rows, *pending.q_shape)
                ),
                view(
                    "k",
                    e.keys * pending.key_bytes,
                    torch.float8_e4m3fn,
                    (e.keys, pending.key_bytes),
                ),
                view("s", e.keys * 4, torch.float32, (e.keys, 1)),
                view("w", e.rows * pending.w_row_bytes, pending.w_dtype, (e.rows, pending.w_cols)),
                view("ks", e.rows * 4, torch.int32, (e.rows,)),
                view("ke", e.rows * 4, torch.int32, (e.rows,)),
                None
                if pending.qs_dtype is None
                else view(
                    "qs",
                    e.rows * pending.qs_row_bytes,
                    pending.qs_dtype,
                    (e.rows, *pending.qs_shape),
                ),
            )
        )
    k = indexer.index_topk
    slot_chunk = dict(zip((e.slot for e in plan.entries if e.owner == me), plan.local_chunks))

    def owner_rows(p: SharePiece) -> torch.Tensor:
        e = plan.entries[p.entry]
        chunk = metadata.indexer_prefill_chunks[slot_chunk[e.slot]]
        return topk_indices_buffer[
            chunk.token_start + e.row0 + p.lo : chunk.token_start + e.row0 + p.hi
        ]

    # This rank's pieces: its own chunks' rows straight into its Top-K buffer, the others' to send.
    sent = plan.sent_by(me)
    rows_per_rank = [plan.rows_sent_by(r) for r in range(world)]
    # CX1 out-pull path: same decision on every rank (pure function of the shared plan).
    outpull = None
    if (
        # A lazy MNNVL communicator split needs the entire world. Pipeline
        # stages enter this path at different times and use the TP gather.
        getattr(metadata.mapping, "pp_size", 1) == 1
        and share_out_pull_enabled()
        and any(rows_per_rank)
        and max(rows_per_rank) * 4 * k <= share_out_pull_slot_bytes()
    ):
        outpull = _share_out_pull(metadata.mapping, dev)
        if outpull is not None and outpull.world != world:
            outpull = None
    if outpull is not None:
        out_base = outpull.take() * outpull.slot_bytes
        mine_out = outpull.rows(me, out_base, 0, rows_per_rank[me], k)
    else:
        mine_out = torch.empty(sum(p.hi - p.lo for p in sent), k, dtype=torch.int32, device=dev)
    max_seq_len = getattr(getattr(metadata, "kv_cache_manager", None), "max_seq_len", None)
    o = 0
    for p in plan.pieces_of_rank(me):
        q, k_data, k_scale, w, ks, ke, qs = views[p.entry]
        if plan.entries[p.entry].owner == me:
            out = owner_rows(p)
        else:
            out = mine_out[o : o + p.hi - p.lo]
            o += p.hi - p.lo
        score_piece(
            indexer,
            q,
            k_data,
            k_scale,
            w,
            ks,
            ke,
            out,
            p.lo,
            p.hi,
            p.tier,
            q_scale=qs,
            max_seq_len=max_seq_len,
        )

    # The other ranks' rows back to the owners.
    if not any(rows_per_rank):
        return
    if outpull is not None:
        _finish_out_pull(outpull, out_base, plan, metadata, mine_out, rows_per_rank, owner_rows, k)
        return
    allout = allgather_module(mine_out, metadata.mapping, 0, rows_per_rank)
    offset = [sum(rows_per_rank[:r]) for r in range(world)]
    for p in plan.pieces:
        owner = plan.entries[p.entry].owner
        if owner == p.rank:
            continue
        n = p.hi - p.lo
        if owner == me:
            owner_rows(p).copy_(allout[offset[p.rank] : offset[p.rank] + n])
        offset[p.rank] += n


def _finish_out_pull(
    outpull: "_ShareOutPull",
    base: int,
    plan: SharePlan,
    metadata: "K31DSAtrtllmAttentionMetadata",
    mine_out: torch.Tensor,
    rows_per_rank: List[int],
    owner_rows: Callable[[SharePiece], torch.Tensor],
    k: int,
) -> None:
    """CX1 out-pull: return scored Top-K rows to owners via NVLink copy-engine pulls."""
    world, me = plan.world, plan.rank
    verify = outpull.verify[0] > 0
    ref_send = mine_out.clone() if verify else None
    # Barrier on the main stream: completes only once every rank has scored its pieces into its slot.
    allgather_module(outpull.token, metadata.mapping, 0, None)
    pulled = []
    offset = [0] * world
    for p in plan.pieces:
        owner = plan.entries[p.entry].owner
        if owner == p.rank:
            continue
        n = p.hi - p.lo
        if owner == me:
            dst = owner_rows(p)
            dst.copy_(outpull.rows(p.rank, base, offset[p.rank], n, k), non_blocking=True)
            if verify:
                pulled.append((p.rank, offset[p.rank], n, dst))
        offset[p.rank] += n
    if not verify:
        # Post-pull barrier: guarantees every peer's non-blocking NVLink pull from this slot has
        # finished on its main stream before any rank can reuse this slot two layers later.
        allgather_module(outpull.token, metadata.mapping, 0, None)
        return
    allout = allgather_module(ref_send, metadata.mapping, 0, rows_per_rank)
    starts = [sum(rows_per_rank[:r]) for r in range(world)]
    ok = all(
        torch.equal(dst, allout[starts[r] + o0 : starts[r] + o0 + n]) for r, o0, n, dst in pulled
    )
    outpull.verify[0] -= 1
    outpull.verify[1] += 1
    outpull.verify[2] += int(ok)
    n_calls = outpull.verify[1]
    if outpull.verify[0] == 0 or (n_calls & (n_calls - 1)) == 0 or not ok:
        logger.info(
            f"CX1 DSA share out-pull verify: {outpull.verify[2]} / {n_calls} shared calls with "
            f"every pulled row equal to the all-gather ({len(pulled)} pieces pulled by this rank)"
        )
