# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_VOCAB_PARALLEL_HEAD: the target's verify head and the drafter's head (the same BF16 ``lm_head``) run
vocab-parallel across the 4 ranks of a node inside captured attention-DP decode graphs (``ops/vocab_parallel_head``),
bit for bit the replicated ``lm_head(x)``.

Every rank streams 1/4 of the 2.46 GB head for 4x the rows instead of all of it for its own rows. Each rank pushes its
logit shard columns straight into the owning rank's output slot (push form; one slot per head call of a captured graph,
a static output like the graph's own outputs). A call beyond the slots takes the pull form (each rank pulls its rows'
shards into a fresh tensor). The output is a
contiguous BF16 [rows, vocab] tensor, the head's own output layout, so LOGITS_BF16's keep predicate, the logits
widening (DEP_LOGITS_WIDEN), DEP_LOGITS_BF16_DRAFT, the spec sampler and the Markov draft tail see the same tensor
values as with the replicated head. No FLOPs are removed and the drafter keeps the target's BF16 head.

Rank uniformity (the path is a collective of the node group):
  * it is taken only while a CUDA graph is captured, for a call whose attention metadata is a decode-only CUDA-graph
    step (``is_cuda_graph``, no context requests), or a head call later in a capture where such a call took it (the
    drafter's head in the same decode graph). Attention-DP decode graphs are rank-uniform (the graph runner agrees on
    graph use and pads every rank to the same batch), so every rank records the same calls with the same rows;
  * every decision at capture depends only on rank-uniform inputs: the row count, the all-reduced table of row
    counts that matched the head bit for bit at set-up, and the call's index within the capture (its output slot);
  * eager steps never take it (no collective outside graphs). The set-up is a collective of every rank, in
    ``cache_derived_state`` (before the KV pool is sized), once the weights are real.

Rows: 1..MAX_ROWS (128) a rank, the symmetric buffers' size; larger
calls keep the replicated head. Needs torch.distributed (the MegaMoE backend bootstraps it), exactly 4 ranks on every
node, and an unquantized contiguous BF16 head; otherwise the set-up declines on every rank (one logged reason).

DEP_VHEAD: the target's verify head multiplies the group rows by a verify-only MXFP8 copy of the rank's shard
(``ops/vocab_parallel_head`` MXFP8 verify copy: half the shard bytes); the drafter's head keeps the shared BF16 head
(its weight is never quantized in place). Not bit for bit the BF16 head (target-side logits precision, gated on GSM8K
and natural AL).

DEP_VP_PREQ (with DEP_VHEAD): each rank
quantizes its own verify rows to MXFP8 before the push and pushes codes + scales (``ops/vocab_parallel_head``
pre-quantized push), bit for bit the gathered-quantize path at every row count the set-up checked.

DEP_VP_FC: the drafter's context fc
(30720 -> 6144, BF16, 377 MB) of a decode step runs column-parallel over the same node group
(``ops/node_parallel_fc``): each rank pushes its rows, multiplies the group rows by its 1536-column shard at a
cuBLASLt configuration whose K-split partials are the replicated fc's (checked bit for bit per row count at set-up on
every rank), and pushes each owner its columns. Taken inside decode-only graph captures at ``VP_FC_ROWS`` on
DEP_DRAFT_CTX_EARLY's plain side stream (those rows take the plain stream on every rank: the path is a collective).
Each rank streams a quarter of the fc beside the verify head instead of all of it. Microbenchmark (4 ranks, the verify
head + fused verify with the context chain forked at the head, us a step at 8 / 16 / 24 / 32 rows): with DEP_VP_PREQ
-13.6 / -14.0 / -17.4 / -0.7 vs the replicated fc and the gathered quantize; at 40 / 48 / 56 / 64 rows the exchange
outgrows the saving (+5.0 / +6.4 / +2.3 / +19.4), so those rows keep the replicated fc.

DEP_VP_HEAD_TILE: at the group row
counts below, the shard GEMMs run pinned cuBLASLt configurations, each kept only where the set-up found it bit for bit
the GEMM it replaces on every rank (no value changes). Torch's heuristic BF16 GEMM switches to a tile that streams the
shard twice above 256 group rows, and the verify copy's configuration (chosen at 4 x 80 rows) is slow at 4 x 64 rows.
Microbenchmark (1 GPU, 10 back-to-back calls alternating two shard copies, 5 interleaved rounds, median us a call,
quantize
included for MXFP8): BF16 4 x 70 rows (the drafter's head at 80 target rows) 85.8 -> 77.5, 4 x 56 rows 70.2 -> 66.1,
4 x 49 rows 68.3 -> 61.5, 4 x 63 rows 76.3 -> 70.1, 4 x 77 rows 94.8 -> 85.9, 4 x 84 rows 106.6 -> 91.8; MXFP8
4 x 64 rows 46.5 -> 35.2, 4 x 56 rows 42.6 -> 33.0.

DEP_VP16_HEAD: the drafter's head runs vocab-parallel over more ranks of the multi-node NVLink domain
(``ops/vocab_parallel_head_wide``: whole nodes of 4 ranks, fabric memory), bit for bit the replicated head (every row
count checked at set-up): over VP16_GROUP (16) ranks up to VP16_SPLIT_ROWS (14) rows a rank, over VP16_HIGH_GROUP (8)
ranks above it up to VP16_MAX_ROWS (64). Other row counts, a world that a group does not divide, or a set-up decline
keep the node-local drafter head. At 7-35 drafter rows the node-local shard GEMM streams 615 MB at the HBM bound; a
G-rank shard is 2.46 GB / G for G x the rows (the same FLOPs a rank), while the logits exchange grows with the rows and
the group (every rank receives (G - 1) / G of its rows' logits and G - 1 peers' rows), so the wider group serves the
fewer rows. 32-rank microbenchmark (the drafter head call: push + barrier + shard GEMM + push + barrier; us a call at 7
/ 14 / 21 / 28 / 35 rows): node-local 68.9 / 71.6 / 73.5 / 77.4 / 94.1, 16 ranks 37.7 / 48.4 / 58.9 / 66.7 / 77.6, 8
ranks 46.4 / 59.1 / 53.0 / 57.9 / 66.7. The target's verify head stays node-local (DEP_VHEAD's MXFP8 copy; it runs
beside the drafter chain).

DEP_VHEAD_WIDE (with DEP_VHEAD): the target's verify head runs vocab-parallel over VHEAD_WIDE_GROUP (8) ranks of the
multi-node NVLink domain (``ops/vocab_parallel_head_wide`` with its MXFP8 verify copy and pre-quantized push) at
1..VHEAD_WIDE_MAX_ROWS (32) verify rows a rank: each rank streams the MXFP8 shard of V / 8 of
the vocabulary for 8 x its rows instead of V / 4 for 4 x. Bit for bit the node-local MXFP8 verify path: the same
row codes and scales, the same weight-row codes and scales, the same K chain per output element; the set-up checks
every row count end to end against the node-local verify logits on random and adversarial rows on every rank and
serves only the row counts that match on all of them. Its own group state and output slot (the drafter's wide heads
keep theirs). Microbenchmark (2 nodes x 4 ranks, the verify head on the step's critical path with the drafter context fc
beside it and a world resync after, max over ranks, us a step at 8 / 16 / 24 / 32 rows): -17.5 / -16.5 / -15.5 / -14.8;
with a per-rank entry skew of sigma 6 us -16.2 / -15.5 / -15.3 / -15.0.
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm.logger import logger

from .m31_switches import m31_disabled
from .ops import node_parallel_fc as _vpfc
from .ops import vocab_parallel_head as _vp
from .ops import vocab_parallel_head_wide as _vpw

SLOTS = 2  # head calls a decode graph gives the push form (the target's verify head and the drafter's head)
# TRTLLM_M31_DISABLE_DEP_VHEAD
# Why: the target's verify head on a verify-only MXFP8 copy of the rank's vocabulary shard (half the shard bytes; the
#   node-local and the DEP_VHEAD_WIDE verify paths) changes the target's logits precision (not bit for bit the BF16
#   head).
# Default: on.
# Turn off when: the deployment needs the target's verify logits bit for bit the BF16 head's.
DEP_VHEAD = not m31_disabled("DEP_VHEAD")
#: The verify copy's cuBLASLt configuration (the nine CUBLASLT_ALGO_CONFIG attributes) at the shard GEMM
#: [4 x rows, 6144] x [50016, 6144]^T: the heuristic's choice at 4 x 80 rows (microbenchmark on the real shard, with the
#: activation quantize: 50.3 vs 91.7 us BF16 a call; 4 x 64 rows 38.6 vs 69.9). A row count it cannot serve keeps
#: the BF16 GEMM (checked at set-up on every rank).
VHEAD_ALGO = (66, 513, 36, 1, 0, 0, 1, 0, 6)
#: Group rows (4 x rows a rank) -> the BF16 shard GEMM's cuBLASLt configuration (no split-K).
VP_HEAD_TILE_BF16 = {
    196: (66, 507, 35, 1, 0, 0, 1, 0, 3),
    224: (66, 227, 35, 1, 0, 0, 2, 0, 5),
    252: (66, 227, 35, 1, 0, 0, 2, 0, 5),
    280: (66, 420, 35, 1, 0, 0, 1, 0, 4),
    308: (66, 176, 35, 1, 0, 0, 1, 0, 3),
    336: (66, 426, 35, 1, 0, 0, 1, 0, 4),
}
#: Group rows -> the MXFP8 verify copy's cuBLASLt configuration where it differs from VHEAD_ALGO.
VP_HEAD_TILE_MXFP8 = {
    224: (66, 513, 36, 1, 0, 0, 3, 0, 3),
    256: (66, 513, 36, 1, 0, 0, 3, 0, 3),
}
#: Rows a rank the node-local vocab-parallel head serves (the symmetric buffers' size).
MAX_ROWS = 128
#: DEP_VP16_HEAD: the drafter head's group up to VP16_SPLIT_ROWS rows a rank, and VP16_HIGH_GROUP's above it up to
#: VP16_MAX_ROWS.
VP16_GROUP, VP16_SPLIT_ROWS, VP16_HIGH_GROUP, VP16_MAX_ROWS = 16, 14, 8, 64
#: DEP_VHEAD_WIDE: the verify head's group and its largest verify rows a rank.
VHEAD_WIDE_GROUP, VHEAD_WIDE_MAX_ROWS = 8, 32
#: Group size -> {group rows (G x rows a rank) -> the wide shard GEMM's cuBLASLt configuration (no split-K)}, under
#: DEP_VP_HEAD_TILE; each kept only where set-up finds it bit for bit torch's shard GEMM on every rank.
#: Microbenchmark (1 GPU, cold shard; the fastest bit-for-bit split-K-free heuristic configuration vs torch's, us a
#: call):
#: 16 ranks x 7 rows 16.36 -> 14.31; 8 ranks x 35 / 42 / 49 / 56 / 64 rows 31.25 -> 30.81, 38.51 -> 36.07,
#: 42.94 -> 41.28, 50.09 -> 47.65, 53.05 -> 52.30.
VP16_HEAD_TILE: dict = {
    16: {112: (66, 17, 35, 1, 0, 0, 3, 0, 3)},
    8: {
        280: (66, 421, 35, 1, 0, 0, 1, 0, 3),
        336: (66, 428, 35, 1, 0, 0, 1, 0, 3),
        392: (66, 435, 35, 1, 0, 0, 1, 0, 3),
        448: (66, 443, 35, 1, 0, 0, 1, 0, 3),
        512: (66, 23, 35, 1, 0, 0, 1, 0, 3),
    },
}
#: Drafter context-projection rows a rank (K + 1 rows a request) where DEP_VP_FC runs the fc column-parallel.
#: Measured rows 8..64; 40..64 rows lose (+2..+19 us a step).
VP_FC_ROWS = (8, 16, 24, 32)
#: Rows a rank -> the column-shard GEMM's preferred cuBLASLt configuration (tried first at set-up; kept only where it is
#: bit for bit the drafter's fc on every rank, else the set-up searches the fc's algorithm). Microbenchmark (4 ranks,
#: the [4 x rows, 30720] x [1536, 30720]^T shard alone, cold): 8 rows 23.6 us, 16 rows 25.9 us, 24 / 32 rows 35.8 us.
VP_FC_CFG = {
    8: ((66, 393, 22, 1, 0, 1, 35, 0, 3),),
    16: ((66, 414, 22, 2, 0, 1, 35, 0, 3),),
    24: ((66, 414, 4, 1, 0, 1, 35, 0, 3),),
    32: ((66, 414, 4, 2, 0, 1, 35, 0, 3),),
}
TAG = "[M3.1 DEP] DEP_VOCAB_PARALLEL_HEAD"

_STATE: dict = {
    "head": None,
    "why": "not installed",
    "armed": None,
    "calls": None,
    "logged": set(),
    "wide": None,
    "wide_why": "not installed",
    "wide_hi": None,
    "wide_hi_why": "not installed",
    "fc": None,
    "fc_why": "not installed",
    "vwide": None,
    "vwide_why": "not installed",
}


def _log_once(key, line: str) -> None:
    if key not in _STATE["logged"]:
        _STATE["logged"].add(key)
        logger.info(line)


def _capture_id() -> Optional[int]:
    """The current stream's capture id, None when not capturing, or -1 when capturing but the id is unreadable (the
    head of a decode-graph call still takes the path; a later head call then cannot be matched to it and declines)."""
    if not torch.cuda.is_current_stream_capturing():
        return None
    try:
        from cuda.bindings import runtime as rt

        res = rt.cudaStreamGetCaptureInfo(torch.cuda.current_stream().cuda_stream)
        return int(res[2]) if int(res[0]) == 0 else -1
    except Exception:  # noqa: BLE001 - unreadable id: see the docstring
        return -1


def _decode_graph(attn_metadata) -> bool:
    return (
        attn_metadata is not None
        and bool(getattr(attn_metadata, "is_cuda_graph", False))
        and getattr(attn_metadata, "num_contexts", 1) == 0
    )


def logits(
    hidden: torch.Tensor, head, attn_metadata=None, role: str = "target", after_gemm=None
) -> Optional[torch.Tensor]:
    """``head(hidden)`` bit for bit from the vocab-parallel path, or None (the caller runs the replicated head).
    ``after_gemm`` (target head only) is called once the shard GEMM (node-local or DEP_VHEAD_WIDE) is enqueued,
    before the logits exchange; it is not called when the path is not taken."""
    state = _STATE["head"]
    if state is None:
        return None
    cid = _capture_id()
    if cid is None:
        return None
    if not (_decode_graph(attn_metadata) or (cid != -1 and _STATE["armed"] == cid)):
        _log_once(
            ("off", role, "meta"), f"{TAG} not taken ({role}): not a decode-only graph capture"
        )
        return None
    weight = getattr(head, "weight", None)
    rows = int(hidden.shape[0]) if hidden.dim() == 2 else -1
    if not state.serves(weight):
        # Another head (or a moved weight) inside a decode graph: a rank-local fact, so fail loudly rather than let
        # the group's ranks record different collectives.
        if isinstance(weight, torch.Tensor) and tuple(weight.shape) == (state.v, state.k):
            raise RuntimeError(f"{TAG}: the head weight moved after set-up")
        _log_once(("off", role, "head"), f"{TAG} not taken ({role}): not the set-up head")
        return None
    if hidden.dim() != 2 or hidden.dtype != torch.bfloat16 or int(hidden.shape[1]) != state.k:
        _log_once(
            ("off", role, "x"),
            f"{TAG} not taken ({role}): rows {hidden.dtype} {tuple(hidden.shape)}",
        )
        _STATE["armed"] = None
        return None
    if not state.takes(rows):
        _log_once(
            ("off", role, rows),
            f"{TAG} not taken ({role}): {rows} rows (served 1..{state.max_rows}, bitwise)",
        )
        if role == "target":
            _STATE["armed"] = None
        return None
    # Output slot: the call's index within this capture (rank-uniform); an unreadable capture id or a call beyond the
    # slots takes the pull form.
    slot = None
    if cid != -1:
        calls = _STATE["calls"]
        idx = calls[1] if calls is not None and calls[0] == cid else 0
        _STATE["calls"] = (cid, idx + 1)
        if idx < state.slots:
            slot = idx
    wide = _STATE["wide"] if rows <= VP16_SPLIT_ROWS else _STATE["wide_hi"]
    if role != "target" and wide is not None and wide.takes(rows):
        out = _vpw.m31_wide_vocab_parallel_head(hidden, weight, wide)
        _log_once(
            ("on", role, rows, "wide"),
            f"{TAG} taken ({role}): {rows} rows, DEP_VP16_HEAD vocab-parallel over {wide.g} ranks "
            f"{wide.group[0]}..{wide.group[-1]} (shard {wide.vs} of {wide.v})",
        )
        return out
    hook = after_gemm if role == "target" else None
    vwide = _STATE["vwide"]
    if role == "target" and vwide is not None and vwide.takes_mxfp8(rows):
        out = _vpw.m31_wide_vocab_parallel_head(hidden, weight, vwide, mxfp8=True, after_gemm=hook)
        _STATE["armed"] = cid
        _log_once(
            ("on", role, rows, "vwide"),
            f"{TAG} taken ({role}): {rows} rows, DEP_VHEAD_WIDE MXFP8 verify copy vocab-parallel over {vwide.g} ranks "
            f"{vwide.group[0]}..{vwide.group[-1]} (shard {vwide.vs} of {vwide.v}), pre-quantized push"
            + (", DEP_DRAFT_CTX_FORK_GEMM fork after the shard GEMM" if hook is not None else ""),
        )
        return out
    mxfp8 = DEP_VHEAD and role == "target" and state.takes_mxfp8(rows)
    out = _vp.m31_vocab_parallel_head(hidden, weight, state, slot, mxfp8=mxfp8, after_gemm=hook)
    if role == "target":
        _STATE["armed"] = cid
    _log_once(
        ("on", role, rows),
        f"{TAG} taken ({role}): {rows} rows, vocab-parallel over group {state.group} (shard {state.vs} of {state.v}), "
        f"{'pull form' if slot is None else f'push form slot {slot}'}"
        + (", DEP_VHEAD MXFP8 verify copy" if mxfp8 else "")
        + (", DEP_VP_PREQ pre-quantized push" if mxfp8 and state.takes_preq(rows) else "")
        + (", DEP_DRAFT_CTX_FORK_GEMM fork after the shard GEMM" if hook is not None else "")
        + (
            f", DEP_VP_HEAD_TILE pinned {'MXFP8' if mxfp8 else 'BF16'} GEMM"
            if getattr(state, "mx_cfg" if mxfp8 else "bf16_cfg", {}).get(_vp.GROUP * rows)
            is not None
            else ""
        ),
    )
    return out


def lm_head_override(
    processor, hidden: torch.Tensor, head, attn_metadata, after_gemm=None
) -> Optional[torch.Tensor]:
    """The logits processor's head override (``modules/logits_processor.install_lm_head_override``)."""
    role = "target" if processor is _STATE.get("target_processor") else "draft"
    return logits(hidden, head, attn_metadata, role, after_gemm=after_gemm)


def install(model) -> bool:
    """Collective set-up (every rank calls it once, outside capture, before the KV pool is sized)."""
    _STATE["head"] = None
    _STATE["armed"] = None
    _STATE["calls"] = None
    _STATE["target_processor"] = getattr(model, "logits_processor", None)
    head = getattr(model, "lm_head", None)
    weight = getattr(head, "weight", None)
    if getattr(head, "has_any_quant", False) or getattr(head, "bias", None) is not None:
        weight = None  # declines in the collective below (every rank reaches it)
    # Declines are agreed inside the collective; an unexpected error raises (a rank leaving a collective half-way
    # would stall the others).
    state, text = _vp.setup(
        weight if isinstance(weight, torch.Tensor) else torch.empty(0, device="cuda"),
        head,
        MAX_ROWS,
        slots=SLOTS,
        mx_copy=DEP_VHEAD,
        mx_algo=VHEAD_ALGO,
        bf16_cfg=VP_HEAD_TILE_BF16,
        mx_cfg=VP_HEAD_TILE_MXFP8,
        preq=DEP_VHEAD,
    )
    _STATE["head"] = state
    _STATE["why"] = text
    logger.info(f"{TAG} {'engaged' if state is not None else 'not engaged'}: {text}")
    _install_wide(weight, head, state)
    _install_vhead_wide(weight, head, state)
    return state is not None


def _install_vhead_wide(weight, head, state) -> None:
    """DEP_VHEAD_WIDE's group (a collective of every rank: the node-local set-up engaged on every rank or on none)."""
    _STATE["vwide"] = None
    if state is None or state.w8 is None:
        _STATE["vwide_why"] = "off (the node-local MXFP8 verify copy is not engaged)"
        return
    wide, text = _vpw.setup(
        weight, head, VHEAD_WIDE_MAX_ROWS, group=VHEAD_WIDE_GROUP, bf16_cfg=None, mx_ref=state
    )
    if wide is not None and not any(wide.takes_mxfp8(m) for m in range(1, wide.max_rows + 1)):
        wide = None
    _STATE["vwide"], _STATE["vwide_why"] = wide, text
    logger.info(f"{TAG} DEP_VHEAD_WIDE {'engaged' if wide is not None else 'not engaged'}: {text}")


def _install_wide(weight, head, state) -> None:
    """DEP_VP16_HEAD's groups: ``wide`` serves 1..VP16_SPLIT_ROWS drafter rows, ``wide_hi`` the rows above (each a
    collective of every rank: the node-local set-up engaged on every rank or on none)."""
    _STATE["wide"] = _STATE["wide_hi"] = None
    if state is None:
        _STATE["wide_why"] = _STATE["wide_hi_why"] = "off (the node-local head is not engaged)"
        return
    hi_rows = VP16_MAX_ROWS > VP16_SPLIT_ROWS and VP16_HIGH_GROUP != _vp.GROUP
    same = hi_rows and VP16_HIGH_GROUP == VP16_GROUP
    plan = [("wide", VP16_GROUP, VP16_MAX_ROWS if same else min(VP16_SPLIT_ROWS, VP16_MAX_ROWS))]
    if hi_rows and not same:
        plan.append(("wide_hi", VP16_HIGH_GROUP, VP16_MAX_ROWS))
    for key, group, rows in plan:
        tile = VP16_HEAD_TILE.get(group)
        wide, text = _vpw.setup(weight, head, rows, group=group, bf16_cfg=tile)
        _STATE[key], _STATE[key + "_why"] = wide, text
        logger.info(
            f"{TAG} DEP_VP16_HEAD {key} {'engaged' if wide is not None else 'not engaged'}: {text}"
        )
    if same:
        _STATE["wide_hi"], _STATE["wide_hi_why"] = _STATE["wide"], _STATE["wide_why"]
    elif not hi_rows:
        _STATE["wide_hi_why"] = f"off (the node-local head above {VP16_SPLIT_ROWS} rows)"


def install_fc(draft) -> bool:
    """DEP_VP_FC's set-up: a collective of every rank (call it on every rank after :func:`install`, outside capture,
    before the KV pool is sized), whatever the drafter or the head state; every rank engages or none does."""
    _STATE["fc"] = None
    fc = getattr(draft, "fc", None)
    weight = getattr(fc, "weight", None)
    if getattr(fc, "has_any_quant", False) or getattr(fc, "bias", None) is not None:
        weight = None  # declines in the collective below (every rank reaches it)
    state, text = _vpfc.setup(
        weight if isinstance(weight, torch.Tensor) else torch.empty(0, device="cuda"),
        _STATE["head"],
        VP_FC_ROWS,
        reference=fc if weight is not None else None,
        cfgs=VP_FC_CFG,
    )
    _STATE["fc"], _STATE["fc_why"] = state, text
    logger.info(f"{TAG} DEP_VP_FC {'engaged' if state is not None else 'not engaged'}: {text}")
    return state is not None


def fc_for(draft, rows: int, attn_metadata):
    """DEP_VP_FC's state for this context projection, or None: only inside a decode-only graph capture (rank-uniform),
    at a row count the set-up served, for the set-up fc weight."""
    state = _STATE["fc"]
    if (
        state is None
        or not state.takes(rows)
        or _capture_id() is None
        or not _decode_graph(attn_metadata)
    ):
        return None
    fc = getattr(draft, "fc", None)
    return state if state.serves(getattr(fc, "weight", None)) else None


def engagement() -> str:
    state = _STATE["head"]
    if state is None:
        return f"not engaged ({_STATE['why']})"
    vhead = (
        "off (TRTLLM_M31_DISABLE_DEP_VHEAD=1)"
        if not DEP_VHEAD
        else ("on" if state.w8 is not None else "declined (see the set-up text)")
    )
    tile = f"BF16 pins {sorted(state.bf16_cfg)}, MXFP8 pins {sorted(state.mx_cfg)} (group rows)"
    vp16 = "; ".join(
        f"{label} {'engaged' if _STATE[key] is not None else 'not engaged'} ({_STATE[key + '_why']})"
        for key, label in (
            ("wide", f"rows <= {VP16_SPLIT_ROWS}"),
            ("wide_hi", f"rows > {VP16_SPLIT_ROWS}"),
        )
    )
    preq = (
        "off (with DEP_VHEAD)"
        if not DEP_VHEAD
        else ("on" if state.preq_on else "declined (see the set-up text)")
    )
    return (
        f"engaged ({_STATE['why']}); DEP_VHEAD {vhead}; DEP_VP_PREQ {preq}; DEP_VP_HEAD_TILE {tile}; "
        f"DEP_VP16_HEAD {vp16}; DEP_VHEAD_WIDE "
        f"{'engaged' if _STATE['vwide'] is not None else 'not engaged'} ({_STATE['vwide_why']}); DEP_VP_FC "
        f"{'engaged' if _STATE['fc'] is not None else 'not engaged'} ({_STATE['fc_why']})"
    )
