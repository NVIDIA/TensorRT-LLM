# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""rs_e2: fused rejection sampling for multi-request decode steps on contiguous vocab shards.

    words    = fold(ops, local, shard_base, vocab, cap, temperatures, seeds, offsets, src)   # K1, this rank
    gathered = exchange(words)                                                              # [W, rows, 24]
    out, emit, info = decide(ops, gathered, vocab, src, seeds, offsets)                     # K2, every rank

Filtered rows (``kcap`` > 0, graphs keyed with sampling filters): a row with 1 <= top_k <= kcap, any min_p / top_p on
top, is decided by the stock filtered law (kept set {w >= threshold}, p = w / Z_kept) in two rounds:

    words    = fold(..., top_ks=, top_ps=, min_ps=, kcap=)          # the row's race is skipped, filters join the digest
    gathered = exchange(words)                                      # [W, rows, 24]: every rank has the global M
    cwords   = collect(ops, local, ..., kcap, gathered)             # [rows, collect_words(kcap)]: w > t_r, ties at t_r
    gathered2 = exchange(cwords)
    out, emit, info = decide(..., gathered2=gathered2, kcap=kcap)

Other filtered rows (top_p / min_p without such a top_k, top_k > kcap) are refused like every filtered row of a kcap 0
call. ``self_test`` checks the facts the collect relies on (call it once per device; all three counts must be 0).

``out`` is int32 [B, 8] (positions after the emitted token are -1, flashinfer's convention) and ``emit`` int32 [B]
the accepted drafts, so ``(out, emit + 1)`` is what ``rejection_sampling_one_model`` returns; the stock tail
(forced draft copy, ``_apply_force_accepted_tokens``) then runs unchanged.

Refusals: a filtered row (top-k / top-p / min-p) or a valid (1) record whose draft is not among its 16 ids (invariant
violations) traps in the default build (``build(trap=True)``). The test build (``trap=False``) counts it and refuses
the request instead: ``emit == -1`` and every token -1 (``refused(emit)``); the caller must hand such requests to the
built-in path. Padding requests (``RowSource.pad`` or ``slots[b] == dummy_slot > 0``) are read as zero logits,
stock's ``_zero_padding_rows``. A NaN-logit row (outside padding) that a request's chain reaches is data, not a bug:
the default build never traps on it -- it rejects there deterministically (emit = that position, token = the
exponential-race winner over the row's finite entries, 0 if none) and counts ``nonfinite_reached`` (target_head's
rate-limited log reads it); the test build refuses the request.

Stale records: ``valid == VALID_STALE`` (2) marks a slot whose record the latest draft step did not write (target_head's
mark turns 1 into 2 after the greedy draft branch, a K = 0 skip_drafting step or a partial-K block; the next record
write sets 1 or 0 again), so it is an older step's. A stale row whose draft is not among the record's ids takes stock's
rule with q_d = 0: accepted iff p_d = w_d / Z >= FLT_MIN (stock's chain compares with ftz, so a denormal p_d rejects);
on a rejection the record rows' residual race; never refused, never a trap; counted in ``STALE_COUNTERS``. K1 exchanges
x_d of a stale row in word WORD_RSV (owner bit OWN_DRAFT of WORD_OWN). A stale row whose draft is in the record, and
every valid-1 row, decide by the record rule (valid 1 with the draft outside the record stays a refusal / trap).

Debug: ``build(debug=True)`` compiles bounds checks into every kernel (print + trap); development only.

Build: ``build()`` JIT-compiles rs_mr.cu (with rs_mr_kernels.cuh) from this directory into a digest-named extension
(torch.utils.cpp_extension; its build directory is under TORCH_EXTENSIONS_DIR), -O3, no fast-math, for the current
device's architecture (compute_107a without a device); rs_common.cuh is included from this package's
kernels/rs_sampler (or ``include_dir``). The op namespace carries the digest, so builds of different sources or trap
modes can live in one process.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

# Mirrors of rs_mr_kernels.cuh (checked against the built library by check_constants()).
WORDS = 24
WORD_M, WORD_Z, WORD_KEY, WORD_ID, WORD_X, WORD_RSV, WORD_OWN, WORD_HD, WORD_HQ = 0, 1, 2, 3, 4, 20, 21, 22, 23
MAX_WORLD = 32
MAX_CHUNKS = 64
FOLD_THREADS = 256
COUNTER_WORDS = 32
MAX_KCAP = 128
CWORD_T, CWORD_NA, CWORD_NT, CWORD_TIE_E, CWORD_TIE_ID, CWORD_FLAGS, CWORD_K, CWORD_LIST = 0, 1, 2, 3, 4, 5, 6, 8
COLLECT_THREADS = 512
COLLECT_BUF = 2048
COLLECT_SLOW, COLLECT_SWEEP, COLLECT_FEW, COLLECT_OVERFLOW = 1, 2, 4, 8
ROWS_PER_REQUEST = 8
POS = 7
LANES = 16
COUNTERS = {
    "rows": 0, "requests": 1, "rs_rows": 2, "accepts": 3, "rejects": 4, "strict_kind": 5, "nonfinite": 6,
    "strict_qdiv": 7, "strict_dup": 8, "refused": 9, "fallback": 10, "filtered": 11, "claims": 12,
    "digest_d": 13, "draft_not_in_record": 14, "qzero": 15, "slot_oob": 16, "pad_rows": 17,
    "nonfinite_reached": 18, "stale_first_rows": 19, "stale_first_rejects": 20, "stale_first_requests": 21,
    "filt_rows": 22, "filt_slow": 23, "filt_bad": 24, "steps": 25, "filt_steps": 26,
    "trap_code": 30, "trap_detail": 31,
}
#: The filtered law's counters: rows it decided, rows a rank collected by the exact slow paths, inconsistent collects
#: (refused / trap), decide launches and those of filtered graphs.
FILTER_COUNTERS = ("filt_rows", "filt_slow", "filt_bad", "steps", "filt_steps")
#: The stale-record rule's counters: rows decided by it, those rejected, requests with such a row. target_head's
#: report logs a rise of the first as an INFO line in every mode; a log guard may require that line.
STALE_COUNTERS = ("stale_first_rows", "stale_first_rejects", "stale_first_requests")
FLAG_ACC, FLAG_USABLE, FLAG_RECORD, FLAG_POISON, FLAG_FALLBACK, FLAG_FILTERED, FLAG_MATCH = 1, 2, 4, 8, 16, 32, 64
FLAG_NOT_IN_RECORD = 128
FLAG_STALE = 256
#: RowSource.valid values: no record, the request's record, a stale record (not written by the latest draft step).
VALID_NONE, VALID_RECORD, VALID_STALE = 0, 1, 2
#: WORD_OWN bit of a stale row's draft capture (x_d in WORD_RSV).
OWN_DRAFT = 1 << LANES
REASONS = ("usable", "kind", "nonfinite", "digest_d", "claims", "qdiv", "dup", "draft_not_in_record", "filtered",
           "filt_bad")

_HERE = os.path.dirname(os.path.abspath(__file__))
#: Where rs_common.cuh lives: this package's kernels/rs_sampler (this file is kernels/split_sampler/e2/rs_mr.py).
COMMON_DIR = os.path.normpath(os.path.join(_HERE, os.pardir, os.pardir, "rs_sampler"))
_SOURCES = ("rs_mr.cu", "rs_mr_kernels.cuh")
_BUILT: Dict[Tuple, object] = {}


# ---- build ---------------------------------------------------------------------------------------------------------
def common_include_dir(explicit: Optional[str] = None) -> str:
    """The directory holding rs_common.cuh: ``explicit``, else this package's kernels/rs_sampler (COMMON_DIR)."""
    d = explicit or COMMON_DIR
    if not os.path.isfile(os.path.join(d, "rs_common.cuh")):
        raise RuntimeError(f"rs_mr: no rs_common.cuh in {d}")
    return d


def _default_arch() -> str:
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        return f"{major}{minor}" + ("a" if major >= 9 else "")
    return "107a"


def build(trap: bool = True, include_dir: Optional[str] = None, arch: Optional[str] = None,
          verbose: bool = False, debug: bool = False):
    """JIT-build (or reuse) the extension; returns its ``torch.ops`` namespace object.

    trap: RS_MR_TRAP (True: refusals / ownership or digest mismatches trap the kernel; False: tests only, counted
    and refused). debug: RS_MR_DEBUG bounds checks (default off; development only).
    """
    inc = common_include_dir(include_dir)
    arch = arch or _default_arch()
    key = (bool(trap), inc, arch, bool(debug))
    if key in _BUILT:
        return _BUILT[key]
    from torch.utils.cpp_extension import load

    files = {}
    for name in _SOURCES:
        with open(os.path.join(_HERE, name)) as f:
            files[name] = f.read()
    with open(os.path.join(inc, "rs_common.cuh")) as f:
        common = f.read()
    cflags = ["-O3", "--expt-relaxed-constexpr", "-lineinfo", f"-gencode=arch=compute_{arch},code=sm_{arch}",
              f"-DRS_MR_TRAP={1 if trap else 0}", f"-DRS_MR_DEBUG={1 if debug else 0}"]
    h = hashlib.sha256()
    for name in _SOURCES:
        h.update(name.encode() + b"\0" + files[name].encode() + b"\0")
    h.update(common.encode() + b"\0" + " ".join(cflags).encode())
    digest = h.hexdigest()[:12]
    ns = f"rs_mr_{'t' if trap else 'c'}{'d' if debug else ''}_{digest}"
    load(name=ns, sources=[os.path.join(_HERE, "rs_mr.cu")], extra_cuda_cflags=cflags + [f"-DRS_MR_NS={ns}"],
         extra_include_paths=[_HERE, inc], is_python_module=False, verbose=verbose)
    ops = getattr(torch.ops, ns)
    check_constants(ops)
    _BUILT[key] = ops
    return ops


def check_constants(ops) -> None:
    got = list(ops.constants())
    want = [WORDS, WORD_M, WORD_Z, WORD_KEY, WORD_ID, WORD_X, WORD_RSV, WORD_OWN, WORD_HD, WORD_HQ, MAX_WORLD,
            MAX_CHUNKS, FOLD_THREADS, COUNTER_WORDS, MAX_KCAP, CWORD_LIST, COLLECT_THREADS, COLLECT_BUF]
    if got[:len(want)] != want:
        raise RuntimeError(f"rs_mr: Python layout mirror {want} != library {got[:len(want)]}")


def trap_mode(ops) -> bool:
    return bool(list(ops.constants())[-1])


def debug_mode(ops) -> bool:
    return bool(list(ops.constants())[-2])


#: filt_info columns (decide's optional [rows, 8] fp32 output of the filtered decision; integer columns are bit casts).
FINFO_THR, FINFO_ZK, FINFO_RES_KEY, FINFO_RES_ID, FINFO_PLAIN_KEY, FINFO_PLAIN_ID, FINFO_FLAGS, FINFO_KEPT = range(8)


def collect_words(kcap: int) -> int:
    """Words per row of the collect round (kcap > 0)."""
    return CWORD_LIST + 2 * int(kcap)


def filt_candidates(world: int, kcap: int) -> int:
    """The filtered decision's candidates per row (every rank's list and tie group, the record's 16 captures)."""
    return int(world) * int(kcap) + LANES


def self_test(ops, cap: Tuple[float, float, float], device: Optional[int] = None) -> List[int]:
    """[capOf non-decreasing violations over the BF16 logits, __expf non-decreasing violations over [-inf, 0],
    __expf(0) != 1]: the facts the collect's pruning relies on (all 0, else the filtered law must stay off)."""
    dev = torch.cuda.current_device() if device is None else int(device)
    return [int(v) for v in ops.self_test(float(cap[0]), float(cap[1]), float(cap[2]), dev).tolist()]


# ---- inputs --------------------------------------------------------------------------------------------------------
@dataclass
class RowSource:
    """The rows' candidates / q / validity / drafts.

    Per-row layout (``slots`` None): ids int32 [rows, 16], q fp32 [rows, 16], valid int32 [rows], draft int32 [rows]
    (row 8 b + t, t < 7; the entries of rows 8 b + 7 are ignored).
    valid (either layout): VALID_NONE (0), VALID_RECORD (1) or VALID_STALE (2: an older step's record).
    Store layout: rs_fast's compact q store ids int32 [S, K, 16], p fp32 [S, K, 16], valid int32 [S], the verify's
    draft tokens int32 [B, K] and the requests' slots int64 [B].
    Padding (either layout): pad int32 [B] (nonzero: a padding request) and / or dummy_slot (spec_metadata's
    dummy_slot_row; with slots, slots[b] == dummy_slot > 0 marks padding, interface.py _zero_padding_rows' rule).
    """

    ids: torch.Tensor
    q: torch.Tensor
    valid: torch.Tensor
    draft: torch.Tensor
    slots: Optional[torch.Tensor] = None
    pad: Optional[torch.Tensor] = None
    dummy_slot: int = -1

    @staticmethod
    def per_row(ids, q, valid, draft, pad=None) -> "RowSource":
        return RowSource(ids.to(torch.int32).contiguous(), q.to(torch.float32).contiguous(),
                         valid.to(torch.int32).contiguous(), draft.to(torch.int32).contiguous(),
                         pad=None if pad is None else pad.to(torch.int32).contiguous())

    @staticmethod
    def from_store(ids_store, p_store, valid_store, slots, draft_tokens, dummy_slot: int = -1,
                   pad=None) -> "RowSource":
        return RowSource(ids_store.contiguous(), p_store.contiguous(), valid_store.contiguous(),
                         draft_tokens.to(torch.int32).contiguous(), slots.to(torch.int64).contiguous(),
                         pad=None if pad is None else pad.to(torch.int32).contiguous(), dummy_slot=int(dummy_slot))

    def args(self):
        return (self.ids, self.q, self.valid, self.draft, self.slots, self.pad, int(self.dummy_slot))


def soft_cap_constants(multiplier: float, soft_cap: float) -> Tuple[float, float, float]:
    """The FP32 scalars of the stock soft cap (tensorrt_llm._torch.modules.logit_soft_cap.soft_cap_constants)."""
    m = torch.tensor(multiplier, dtype=torch.float32)
    cap = torch.tensor(soft_cap, dtype=torch.float32)
    inv = torch.tensor(1.0, dtype=torch.float32) / cap
    if not cap.item() > 0.0:
        raise ValueError("rs_mr needs a positive soft cap (the stock capOf chain)")
    return m.item(), inv.item(), cap.item()


def default_chunks(shard: int, shard_base: int = 0) -> int:
    """Chunks per row of a shard: about four quads per fold thread. A function of the shard alone (never of the
    batch, the occupancy or the device), so a row's float order is the same in every step."""
    quads = (shard_base + shard + 3) // 4 - shard_base // 4
    return max(1, min(MAX_CHUNKS, -(-quads // (FOLD_THREADS * 4))))


# ---- K1 / exchange / K2 --------------------------------------------------------------------------------------------
def fold(ops, local: torch.Tensor, shard_base: int, vocab: int, cap: Tuple[float, float, float],
         temperatures: torch.Tensor, seeds: torch.Tensor, offsets: torch.Tensor, src: RowSource,
         chunks: Optional[int] = None, screen: bool = True, words: Optional[torch.Tensor] = None,
         partials: Optional[torch.Tensor] = None, top_ks=None, top_ps=None, min_ps=None,
         kcap: int = 0) -> torch.Tensor:
    """K1 on this rank's shard ``local`` [rows, shard] BF16 (unit column stride; global id = shard_base + column;
    columns at or past ``vocab`` are ignored). Returns words fp32 [rows, 24]."""
    rows = local.shape[0]
    shard = min(local.shape[1], vocab - shard_base)
    chunks = default_chunks(shard, shard_base) if chunks is None else int(chunks)
    if words is None:
        words = torch.empty((rows, WORDS), dtype=torch.float32, device=local.device)
    if partials is None:
        partials = torch.empty((rows, chunks, 4), dtype=torch.float32, device=local.device)
    if kcap:
        ops.fold(local, int(shard_base), int(vocab), float(cap[0]), float(cap[1]), float(cap[2]), temperatures, seeds,
                 offsets, *src.args(), chunks, 1 if screen else 0, partials, words, top_ks, top_ps, min_ps, int(kcap))
    else:
        ops.fold(local, int(shard_base), int(vocab), float(cap[0]), float(cap[1]), float(cap[2]), temperatures, seeds,
                 offsets, *src.args(), chunks, 1 if screen else 0, partials, words)
    return words


def collect(ops, local: torch.Tensor, shard_base: int, vocab: int, cap: Tuple[float, float, float],
            temperatures: torch.Tensor, seeds: torch.Tensor, offsets: torch.Tensor, src: RowSource, top_ks, top_ps,
            min_ps, kcap: int, gathered: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The collect round on this rank's shard after the first exchange (``gathered`` [W, rows, 24]). Returns
    fp32 [rows, collect_words(kcap)]."""
    rows = local.shape[0]
    if out is None:
        out = torch.empty((rows, collect_words(kcap)), dtype=torch.float32, device=local.device)
    ops.collect(local, int(shard_base), int(vocab), float(cap[0]), float(cap[1]), float(cap[2]), temperatures, seeds,
                offsets, *src.args(), top_ks, top_ps, min_ps, int(kcap), gathered, out)
    return out


def refused(emit: torch.Tensor) -> torch.Tensor:
    """The requests K2 refused (test build only; the default build traps instead): emit == -1."""
    return emit < 0


def nccl_exchange(words: torch.Tensor, group=None) -> torch.Tensor:
    """The default exchange: all_gather_into_tensor of every rank's [rows, 24] words into [W, rows, 24] (rank order)."""
    import torch.distributed as dist

    world = dist.get_world_size(group)
    out = torch.empty((world,) + tuple(words.shape), dtype=words.dtype, device=words.device)
    dist.all_gather_into_tensor(out, words.contiguous(), group=group)
    return out


def stack_exchange(per_rank: Sequence[torch.Tensor]) -> torch.Tensor:
    """1-GPU emulation of the exchange: the emulated ranks' words stacked in rank order."""
    return torch.stack(list(per_rank), 0).contiguous()


def decide(ops, gathered: torch.Tensor, vocab: int, src: RowSource, seeds: torch.Tensor, offsets: torch.Tensor,
           top_ks: Optional[torch.Tensor] = None, top_ps: Optional[torch.Tensor] = None,
           min_ps: Optional[torch.Tensor] = None, force_ua: Optional[torch.Tensor] = None, mask_tail: bool = True,
           row_info: bool = False, counters: Optional[torch.Tensor] = None,
           gathered2: Optional[torch.Tensor] = None, kcap: int = 0, filt_info: Optional[torch.Tensor] = None):
    """K2 on the gathered words [W, rows, 24]. Returns (out int32 [B, 8], emit int32 [B], row_info int32 [rows, 4]
    or None). ``counters`` (int64 [32]) accumulates the diagnostics when given."""
    rows = gathered.shape[1]
    b = rows // ROWS_PER_REQUEST
    out = torch.empty((b, ROWS_PER_REQUEST), dtype=torch.int32, device=gathered.device)
    emit = torch.empty((b,), dtype=torch.int32, device=gathered.device)
    info = torch.empty((rows, 4), dtype=torch.int32, device=gathered.device) if row_info else None
    if kcap:
        ops.decide(gathered, int(vocab), *src.args(), seeds, offsets, top_ks, top_ps, min_ps, force_ua,
                   1 if mask_tail else 0, out, emit, info, counters, gathered2, int(kcap), filt_info)
    else:
        ops.decide(gathered, int(vocab), *src.args(), seeds, offsets, top_ks, top_ps, min_ps, force_ua,
                   1 if mask_tail else 0, out, emit, info, counters)
    return out, emit, info


def contiguous_partition(vocab: int, world: int, width: Optional[int] = None) -> List[Tuple[int, int]]:
    """(base, columns) of each rank of a column-parallel head: equal widths ceil(vocab / world) unless given."""
    width = width or -(-vocab // world)
    return [(r * width, width) for r in range(world)]


def check_partition(parts: Sequence[Tuple[int, int]], vocab: int) -> None:
    """The ranks' id ranges (clipped to the vocabulary) must tile [0, vocab) in rank order."""
    at = 0
    for base, width in parts:
        if base != at:
            raise ValueError(f"rs_mr: partition gap / overlap at {base} (expected {at})")
        at = min(vocab, base + width)
    if at != vocab:
        raise ValueError(f"rs_mr: partition covers [0, {at}) of [0, {vocab})")


def verify_step(ops, local: torch.Tensor, rank: int, world: int, vocab: int, cap, temperatures, seeds, offsets,
                src: RowSource, exchange: Callable[[torch.Tensor], torch.Tensor] = nccl_exchange,
                chunks: Optional[int] = None, top_ks=None, top_ps=None, min_ps=None,
                counters: Optional[torch.Tensor] = None, kcap: int = 0):
    """One rank's rs_e2 verify of a pure decode step: K1 on ``local`` (rank's contiguous columns), the exchange, K2
    (kcap > 0: with the collect round and its exchange). Returns (out [B, 8] int32, num_accepted = emit + 1 [B] int32)."""
    width = local.shape[1]
    base = rank * width
    words = fold(ops, local, base, vocab, cap, temperatures, seeds, offsets, src, chunks=chunks, top_ks=top_ks,
                 top_ps=top_ps, min_ps=min_ps, kcap=kcap)
    gathered = exchange(words)
    gathered2 = None
    if kcap:
        cwords = collect(ops, local, base, vocab, cap, temperatures, seeds, offsets, src, top_ks, top_ps, min_ps,
                         kcap, gathered)
        gathered2 = exchange(cwords)
    out, emit, _ = decide(ops, gathered, vocab, src, seeds, offsets, top_ks, top_ps, min_ps, counters=counters,
                          gathered2=gathered2, kcap=kcap)
    return out, emit + 1


def emulate(ops, logits: torch.Tensor, world: int, cap, temperatures, seeds, offsets, src: RowSource,
            order: Optional[Sequence[int]] = None, parts: Optional[Sequence[Tuple[int, int]]] = None,
            chunks: Optional[int] = None, screen: bool = True, top_ks=None, top_ps=None, min_ps=None,
            force_ua=None, mask_tail: bool = True, row_info: bool = False,
            counters: Optional[torch.Tensor] = None, return_words: bool = False, kcap: int = 0,
            filt_info: Optional[torch.Tensor] = None):
    """1-GPU emulation of ``world`` ranks: full BF16 logits [rows, V] split into contiguous shards (views, no copy),
    K1 per emulated rank in ``order`` (default 0 .. W-1), the words stacked in rank order, K2 once."""
    vocab = logits.shape[1]
    parts = list(parts) if parts is not None else contiguous_partition(vocab, world)
    if len(parts) != world:
        raise ValueError("rs_mr: one (base, width) per emulated rank")
    check_partition(parts, vocab)
    order = list(order) if order is not None else list(range(world))
    if sorted(order) != list(range(world)):
        raise ValueError("rs_mr: order must be a permutation of the ranks")
    words: List[Optional[torch.Tensor]] = [None] * world
    for r in order:
        base, width = parts[r]
        local = logits[:, base:min(vocab, base + width)]
        words[r] = fold(ops, local, base, vocab, cap, temperatures, seeds, offsets, src, chunks=chunks,
                        screen=screen, top_ks=top_ks, top_ps=top_ps, min_ps=min_ps, kcap=kcap)
    gathered = stack_exchange(words)
    gathered2 = None
    if kcap:
        cw: List[Optional[torch.Tensor]] = [None] * world
        for r in order:
            base, width = parts[r]
            local = logits[:, base:min(vocab, base + width)]
            cw[r] = collect(ops, local, base, vocab, cap, temperatures, seeds, offsets, src, top_ks, top_ps, min_ps,
                            kcap, gathered)
        gathered2 = stack_exchange(cw)
    out, emit, info = decide(ops, gathered, vocab, src, seeds, offsets, top_ks, top_ps, min_ps, force_ua,
                             mask_tail, row_info, counters, gathered2=gathered2, kcap=kcap, filt_info=filt_info)
    if return_words:
        return out, emit, info, (gathered if gathered2 is None else (gathered, gathered2))
    return out, emit, info
