# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Switches of the multi-request weight prefetches (``MUSESPARK_OPEN_TEP8_MK_*``), all off by default.

On a TEP8 decode step of 9..128 rows the dense GEMM after an exchange kernel cannot stage its weight before its
dependency wait: the exchange kernel holds every SM, so the GEMM's CTAs become resident only after it ends, and the
GEMM then streams its weight from HBM after the dependency (GB300, F11 split-K, 24 rows behind a 6 us predecessor:
o_proj 4.7 us / QKV 8.9 us with every SM held, 2.7 / 6.8 us with SMs free). With the weight already in L2 the same
GEMM takes 3.3 / 5.7 us even when every SM is held. These switches ask the L2 for the weight in an HBM-idle window
before the GEMM, on a side stream (``dense_gemms.NamedFork``) that the GEMM's dispatcher joins:

* ``MUSESPARK_OPEN_TEP8_MK_QKV_PREFETCH_ROWS=<rows>``: ``next_qkv_prefetch`` also forks the next layer's QKV weight
  after the expert launch at these row counts (e.g. ``9-128``); it runs beside the finalize, the unpool GEMM and the
  post-FFN boundary. The QKV dispatchers join it at every row count (the 65..128-row cuBLAS call joins it in
  ``MuseSparkOpenTepDenseLinear.apply_linear`` under this switch).
* ``MUSESPARK_OPEN_TEP8_MK_ATTN_PREFETCH_ROWS=<rows>``: on sliding-window layers, after the QKV GEMM of a step of
  these row counts (33..128: the steps the 9..32-row ``dense_gemm_prefetch`` does not reach), the layer's o_proj
  weight (and with ``..._POOL=1`` its pooler slice) is asked for beside the attention. The fork has no consumer join:
  the o_proj GEMM never waits for it; the target joins it at the end of its forward. Full-attention layers fork
  nothing: their split-KV kernel streams the KV cache and would compete for the same HBM.

Each MK launch is a few wide programs (``prefetch_wide``) on a stream of the device's greatest priority
(``priority_stream``), so it gets SM slots ahead of queued exchange-kernel waves (v1 A/B: 16..36-program
launches on a default-priority stream waited up to 39 us at 128 rows, and the joined attention fork delayed o_proj).
* ``MUSESPARK_OPEN_TEP8_MK_NORM_GATE_HPP=<k>``: the PDL norm-gate copy runs ``k`` (row, head) pairs per program on
  steps above 8 rows (``ops/attention/norm_gate``'s heads kernel: the same statements per pair), so about 1/k of the
  SMs are held while the o_proj split-K behind it launches early. ``k`` must divide the rank's heads (16 at TEP8).

Every switch changes only when a weight is read into L2 or how many programs a kernel has; no value changes (each is
covered by the bitwise op tests of this target). Row specs: ``a-b`` ranges and single counts, comma
separated; empty or ``0`` = off.
"""

from __future__ import annotations

from typing import FrozenSet

from ...sm107_defaults import env as _sm107_env

QKV_ROWS_ENV = "MUSESPARK_OPEN_TEP8_MK_QKV_PREFETCH_ROWS"
ATTN_ROWS_ENV = "MUSESPARK_OPEN_TEP8_MK_ATTN_PREFETCH_ROWS"
NORM_GATE_HPP_ENV = "MUSESPARK_OPEN_TEP8_MK_NORM_GATE_HPP"
#: The named fork of the attention-side prefetch (joined by the o_proj site).
ATTN_FORK = "mk_attn_prefetch"
#: Largest row count any switch takes (the PDL norm-gate copy and the decode tables stop at 128).
MAX_ROWS = 128


def parse_rows(spec: str, name: str = "rows") -> FrozenSet[int]:
    """``"9-128"`` / ``"33-64,128"`` -> the row counts; ``""`` / ``"0"`` -> empty.

    Raises:
        ValueError: for a malformed spec or a count outside 1..MAX_ROWS.
    """
    spec = (spec or "").strip()
    if spec in ("", "0"):
        return frozenset()
    rows = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if "-" in part:
                lo, hi = (int(v) for v in part.split("-", 1))
            else:
                lo = hi = int(part)
        except ValueError:
            raise ValueError(f"[musespark_open] {name}: bad row spec {spec!r}") from None
        if not 1 <= lo <= hi <= MAX_ROWS:
            raise ValueError(f"[musespark_open] {name}: rows {part!r} outside 1..{MAX_ROWS}")
        rows.update(range(lo, hi + 1))
    return frozenset(rows)


def _hpp() -> int:
    raw = (_sm107_env(NORM_GATE_HPP_ENV, "") or "").strip()
    value = int(raw) if raw else 1
    if value not in (1, 2, 4, 8, 16):
        raise ValueError(
            f"[musespark_open] {NORM_GATE_HPP_ENV} must be 1, 2, 4, 8 or 16, got {raw!r}"
        )
    return value


#: Read once at import, as the engine's other switches are.
QKV_ROWS = parse_rows(_sm107_env(QKV_ROWS_ENV, ""), QKV_ROWS_ENV)
ATTN_ROWS = parse_rows(_sm107_env(ATTN_ROWS_ENV, ""), ATTN_ROWS_ENV)
NORM_GATE_HPP = _hpp()


def spans(rows: FrozenSet[int]) -> str:
    """``9-128`` / ``33-64,128`` for a set of counts; ``none`` when empty."""
    if not rows:
        return "none"
    out, ordered = [], sorted(rows)
    start = prev = ordered[0]
    for value in ordered[1:] + [None]:
        if value is not None and value == prev + 1:
            prev = value
            continue
        out.append(f"{start}" if start == prev else f"{start}-{prev}")
        if value is not None:
            start = prev = value
    return ",".join(out)


#: ``MUSESPARK_OPEN_TEP8_MK_ATTN_PREFETCH_POOL=1``: the attention-side fork also asks for the pooler slice (v1 did; the
#: in-situ A/B showed no pool GEMM gain, so the default is the o_proj weight only).
ATTN_POOL = (_sm107_env("MUSESPARK_OPEN_TEP8_MK_ATTN_PREFETCH_POOL", "0") or "0").strip() == "1"
#: Programs of one MK prefetch launch (``prefetch_wide``); 0 (default) = ``l2_prefetch``'s own grid (one program per
#: 1 MiB). v2 measured few wide programs in situ (A/B): a 3-program launch of the 37.75 MB QKV weight took
#: 133 us -- the bulk L2 prefetch issue rate is per SM, so a fast prefetch needs many SMs, which is
#: why v3 issues it from the CTAs of a kernel already resident everywhere (``JOIN_ROWS``).
PREFETCH_PROGRAMS = max(0, int(_sm107_env("MUSESPARK_OPEN_TEP8_MK_PREFETCH_PROGRAMS", "0") or 0))
#: Stream priority of the MK forks' own streams (``priority_stream``): the device's greatest priority with
#: ``MUSESPARK_OPEN_TEP8_MK_PREFETCH_PRIORITY=1``; default priority otherwise (default).
HIGH_PRIORITY = (_sm107_env("MUSESPARK_OPEN_TEP8_MK_PREFETCH_PRIORITY", "0") or "0").strip() == "1"


def priority_stream(device):
    """A non-blocking CUDA stream of its own (never one of PyTorch's pool, as ``dense_gemms.dedicated_stream``), at the
    device's greatest priority when ``HIGH_PRIORITY``."""
    import torch
    from cuda.bindings import runtime as _cudart

    from tensorrt_llm._utils import CUASSERT

    with torch.cuda.device(device):
        if HIGH_PRIORITY:
            _least, greatest = CUASSERT(_cudart.cudaDeviceGetStreamPriorityRange())
            handle = CUASSERT(
                _cudart.cudaStreamCreateWithPriority(_cudart.cudaStreamNonBlocking, greatest)
            )[0]
        else:
            handle = CUASSERT(_cudart.cudaStreamCreateWithFlags(_cudart.cudaStreamNonBlocking))[0]
    return torch.cuda.ExternalStream(int(handle), device=device)


def prefetch_wide(tensor, sink, programs: int = 0) -> None:
    """``ops/gemm/dense_gemm.l2_prefetch`` of ``tensor`` in ``programs`` CTAs (default ``PREFETCH_PROGRAMS``), each
    issuing its share of the 32 KiB bulk L2 prefetches (the same kernel with more lanes per program)."""
    import triton

    from ...ops.gemm import dense_gemm as _dg

    programs = programs or PREFETCH_PROGRAMS
    if programs <= 0:
        _dg.l2_prefetch(tensor, sink)
        return
    nbytes = tensor.numel() * tensor.element_size()
    chunks = triton.cdiv(nbytes, _dg.PREFETCH_CHUNK)
    lanes = min(1024, triton.next_power_of_2(max(1, triton.cdiv(chunks, programs))))
    _dg._l2_prefetch_kernel[(triton.cdiv(chunks, lanes),)](
        tensor.data_ptr(), nbytes, sink, CHUNK=_dg.PREFETCH_CHUNK, LANES=lanes, num_warps=4
    )


#: ``MUSESPARK_OPEN_TEP8_MK_JOIN_PREFETCH_ROWS=<rows>`` (v3): the post-FFN cluster join (``projection_publish``'s
#: ``pubjoin4``, the 33..128-row steps' unpool exchange + next pre-QKV norm) asks the L2 for the next layer's QKV weight
#: from inside its own CTAs: before its dependency wait, one thread per CTA issues the bulk prefetches of its
#: 1/gridDim share. No extra kernel and no SM slot; the join's arithmetic is unchanged (a separate NVRTC build with two
#: more arguments). Needs ``MUSESPARK_OPEN_PUBLISH_JOIN_CLUSTER`` (the cluster join).
JOIN_ROWS = parse_rows(
    _sm107_env("MUSESPARK_OPEN_TEP8_MK_JOIN_PREFETCH_ROWS", ""),
    "MUSESPARK_OPEN_TEP8_MK_JOIN_PREFETCH_ROWS",
)


#: ``MUSESPARK_OPEN_TEP8_MK_NORM_GATE_PREFETCH_ROWS=<rows>`` (v3b): the PDL norm-gate copy (the last kernel before the
#: o_proj GEMM on full-attention layers, and on sliding-window layers of the steps whose window attention runs the FMHA
#: + norm-gate path) asks the L2 for the o_proj weight from its own programs, one bulk request each, before its
#: dependency wait (``ops/attention/norm_gate``'s ``_attention_norm_gate_pdl_pf_kernel``: the same norm-gate
#: statements).
NORM_GATE_PF_ROWS = parse_rows(
    _sm107_env("MUSESPARK_OPEN_TEP8_MK_NORM_GATE_PREFETCH_ROWS", ""),
    "MUSESPARK_OPEN_TEP8_MK_NORM_GATE_PREFETCH_ROWS",
)

#: ``MUSESPARK_OPEN_TEP8_MK_JOIN_PREFETCH_AT``: where in the join the prefetch is issued: ``0`` before its dependency
#: wait (v3; in situ it slowed the join by 1.6-2.7 us/layer, its own residual loads queued behind the burst), ``1``
#: after the join's own input loads and before its poll for the exchange (v4a). Default 0.
JOIN_AT = int((_sm107_env("MUSESPARK_OPEN_TEP8_MK_JOIN_PREFETCH_AT", "0") or "0").strip())
if JOIN_AT not in (0, 1):
    raise ValueError(
        f"[musespark_open] MUSESPARK_OPEN_TEP8_MK_JOIN_PREFETCH_AT must be 0 or 1, got {JOIN_AT}"
    )

#: ``MUSESPARK_OPEN_TEP8_MK_JOIN_PREFETCH_FRAC=<f>`` (v4c, 0 < f <= 1, default 1): the join asks for only the first
#: ``f`` of each K slice of every QKV row -- what each split-K CTA of the next QKV GEMM reads first (4 slices at
#: 33..64 rows, the split-K tactic; 1 at 65..128, cuBLAS) -- so the burst fits the join's poll window (v4a: the whole
#: 37.75 MB still cost the join +1.5 us/layer at b5 for QKV's -1.5).
JOIN_FRAC = float((_sm107_env("MUSESPARK_OPEN_TEP8_MK_JOIN_PREFETCH_FRAC", "1") or "1").strip())
if not 0.0 < JOIN_FRAC <= 1.0:
    raise ValueError(
        f"[musespark_open] MUSESPARK_OPEN_TEP8_MK_JOIN_PREFETCH_FRAC must be in (0, 1], got {JOIN_FRAC}"
    )


def join_splits(rows: int) -> int:
    """K slices of the next QKV GEMM at ``rows`` rows: 4 (F11 split-K, 9..64 rows), 1 above (cuBLAS)."""
    return 4 if rows <= 64 else 1


#: ``MUSESPARK_OPEN_TEP8_MK_FINALIZE_PREFETCH_ROWS=<rows>`` (v4b): the finalize transport's CTAs (one per 512-column
#: token slice, resident on every SM) ask the L2 for the next layer's QKV weight after this rank's partial is published,
#: while they poll the peers'. ``..._FRAC=<f>`` (0 < f <= 1, default 1): only the first f of each K slice of every row
#: (``join_splits``), as ``JOIN_FRAC``. A separate kernel build; the arithmetic is unchanged.
FINALIZE_ROWS = parse_rows(
    _sm107_env("MUSESPARK_OPEN_TEP8_MK_FINALIZE_PREFETCH_ROWS", ""),
    "MUSESPARK_OPEN_TEP8_MK_FINALIZE_PREFETCH_ROWS",
)
FINALIZE_FRAC = float(
    (_sm107_env("MUSESPARK_OPEN_TEP8_MK_FINALIZE_PREFETCH_FRAC", "1") or "1").strip()
)
if not 0.0 < FINALIZE_FRAC <= 1.0:
    raise ValueError(
        f"[musespark_open] MUSESPARK_OPEN_TEP8_MK_FINALIZE_PREFETCH_FRAC must be in (0, 1], got {FINALIZE_FRAC}"
    )


def chunk_plan(weight, rows: int, frac: float):
    """The in-kernel L2 prefetch of ``weight`` as (chunks, per_row, row_bytes, stride, cap): chunk ``q`` is
    ``min(cap, bytes - off)`` bytes at ``off = (q // per_row) * row_bytes + (q % per_row) * stride``. ``frac`` 1: the
    whole weight in 32 KiB chunks; below 1: the first ``frac`` of each of the ``join_splits(rows)`` K slices of every
    weight row (what each split-K CTA of the consumer reads first)."""
    nbytes = int(weight.numel() * weight.element_size())
    if frac >= 1.0:
        return (nbytes + 32767) // 32768, 1, 32768, 0, 32768
    n = int(weight.shape[0])
    row_bytes = nbytes // n
    splits = join_splits(rows)
    stride = row_bytes // splits
    return n * splits, splits, row_bytes, stride, max(16, int(stride * frac) // 16 * 16)


#: ``MUSESPARK_OPEN_TEP8_MK_DRAFT_PAIR_EXCHANGE=1`` (default off): the DFlash 2 sampled-draft global top-k exchanges
#: its (id, value) pairs over the draft head's MNNVL one-shot all-reduce instead of an NCCL all-gather (AG2; same
#: bytes, ``draft_head/pair_exchange``).
DRAFT_PAIR_EXCHANGE = (
    _sm107_env("MUSESPARK_OPEN_TEP8_MK_DRAFT_PAIR_EXCHANGE", "0") or "0"
).strip() == "1"


#: ``MUSESPARK_OPEN_TEP8_MK_HEAD_GATHER_ROWS=<n>`` (default 0 = off): the vocab-parallel head's logits gather for
#: rejection sampling (``split_sampler.TargetHead.materialize``) through a one-shot multicast inbox of n slot rows
#: (``head_sampler.HeadGatherWorkspace``) instead of the built-in NCCL all-gather (AG1; same bytes). n >= the largest
#: decode row count it should serve (e.g. 40 for cap-5 cells, 128 for TEP8 b16): the inbox is ranks x n x shard BF16.
HEAD_GATHER_ROWS = max(
    0, int((_sm107_env("MUSESPARK_OPEN_TEP8_MK_HEAD_GATHER_ROWS", "0") or "0").strip())
)


#: ``MUSESPARK_OPEN_TEP8_MK_FUSED_CAP=1`` (default off): ``TargetHead.materialize`` soft-caps the BF16 row with the head
#: sampler's one-pass ``cap`` op instead of ``.float()`` and four full-row torch passes (L1; same bits).
FUSED_CAP = (_sm107_env("MUSESPARK_OPEN_TEP8_MK_FUSED_CAP", "0") or "0").strip() == "1"
#: ``MUSESPARK_OPEN_TEP8_MK_DRAFT_PROBS_FILL=1`` (default off): the sampled DFlash 2 draft step zeroes the slots'
#: ``draft_probs`` rows with one vectorized fill instead of an index_put over them (L4; same bits).
DRAFT_PROBS_FILL = (
    _sm107_env("MUSESPARK_OPEN_TEP8_MK_DRAFT_PROBS_FILL", "0") or "0"
).strip() == "1"
#: ``MUSESPARK_OPEN_TEP8_MK_DRAFT_SAMPLE_FUSED=1`` (default off): the sampled DFlash 2 draft step's ancestral loop with
#: its per-step glue fused (``draft_head/draft_sample_glue``; L2; same draws).
DRAFT_SAMPLE_FUSED = (
    _sm107_env("MUSESPARK_OPEN_TEP8_MK_DRAFT_SAMPLE_FUSED", "0") or "0"
).strip() == "1"
#: ``MUSESPARK_OPEN_TEP8_MK_ZERO_ROWS_2D=1`` (default off): the rejection sampler's padding-row zeroing
#: (``speculative.interface._zero_masked_rows_``) on a (row, column-block) grid (L5a; same bits).
ZERO_ROWS_2D = (_sm107_env("MUSESPARK_OPEN_TEP8_MK_ZERO_ROWS_2D", "0") or "0").strip() == "1"
#: ``MUSESPARK_OPEN_TEP8_MK_REJECTION_FOLD=1`` (default off; with ``verify_fold``): a rejection-sampled step's tail
#: after ``chain_speculative_sampling`` -- the sampler's count and row copies, ``_apply_force_accepted_tokens`` and
#: ``verify_fold``'s bookkeeping -- in one launch (``ops/spec/rejection_verify_fold``; L6; same bits).
REJECTION_FOLD = (_sm107_env("MUSESPARK_OPEN_TEP8_MK_REJECTION_FOLD", "0") or "0").strip() == "1"
#: ``MUSESPARK_OPEN_TEP8_MK_STEP_TAIL=1`` (default off; with ``REJECTION_FOLD``): on those steps the KV-length rewind
#: after the draft and the next step's input tokens in one launch each instead of seven (L6t; same bits).
STEP_TAIL = (_sm107_env("MUSESPARK_OPEN_TEP8_MK_STEP_TAIL", "0") or "0").strip() == "1"
#: ``MUSESPARK_OPEN_TEP8_MK_DRAFTER_HOP_TWO_SHOT=1`` (default off; with ``wide_drafter_hops``): the wide drafter hops
#: on the two-shot transport (``ops/allreduce/drafter_hop_two_shot``: reduce-scatter to slice owners, the owner's
#: rank-order sum, a multicast of the reduced slice; same bits as the one-shot hop and the built-in two-shot all-reduce
#: + conv + add-RMSNorm), on forwards of up to ``MUSESPARK_OPEN_TEP8_MK_DRAFTER_HOP_TWO_SHOT_ROWS`` rows (default: the
#: one-shot's served rows; e.g. 144 for the 128..144-row forwards the built-in path serves today).
DRAFTER_HOP_TWO_SHOT = (
    _sm107_env("MUSESPARK_OPEN_TEP8_MK_DRAFTER_HOP_TWO_SHOT", "0") or "0"
).strip() == "1"
DRAFTER_HOP_TWO_SHOT_ROWS = max(
    0, int((_sm107_env("MUSESPARK_OPEN_TEP8_MK_DRAFTER_HOP_TWO_SHOT_ROWS", "0") or "0").strip())
)
#: ``MUSESPARK_OPEN_TEP8_MK_DRAFTER_HOP_TWO_SHOT_FROM`` (default 33): the two-shot hops take forwards from this many
#: rows; below it the one-shot wide hops stay (at 24 rows the two-shot measured +0.6 us/hop in situ, from 40 rows
#: -3..-4).
DRAFTER_HOP_TWO_SHOT_FROM = int(
    (_sm107_env("MUSESPARK_OPEN_TEP8_MK_DRAFTER_HOP_TWO_SHOT_FROM", "33") or "33").strip()
)
