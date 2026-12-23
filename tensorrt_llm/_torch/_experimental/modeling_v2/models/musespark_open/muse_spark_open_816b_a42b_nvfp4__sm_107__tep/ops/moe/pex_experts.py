# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""TEP8 two-window expert calls as ONE persistent CuTe DSL launch (EXPERT_FIXED, every knob default off).

``pex_kernel`` is the served bs1 persistent expert kernel (static tile queue over FC1 then FC2 tiles, FC1 -> FC2
through epoch-tagged words, no grid barrier) plus a die-local schedule when the stacks are die-alternating
(``MUSESPARK_OPEN_DIE_LOCAL_EXPERTS=fc12``). One launch removes the FC1 tail, the FC1 -> FC2 edge and FC2's partial
wave of the TRTLLM-gen pair. Two bands, each its own knob:

* ``MUSESPARK_OPEN_TEP8_PEX_EXPERTS=1``: the 9..64-row calls, in ``rows`` mode on the prerouted tile-8 tables
  (``ring_buddy_assign``'s ``p2t`` / ``c2b`` / ``c2m`` / ``nnc``), replacing ``_tep8_prerouted_call`` (DL2 cubins on
  die-alternating stacks). Knobs ``__MIN_ROWS`` / ``__MAX_ROWS`` (9 / 64), ``__DIE`` (1 = die-local schedule when the
  four stacks are die-alternating, 0 = the served static queue), ``__STAGES`` (weight ring depth, 8), ``__FC2K``
  (FC2 MMA depth: 64, or 128 = the SM107 K = 128 instruction of the served sm107a tile-8 FC2 cubin, which makes the
  band bitwise to the served pair on real data; 64 differs by 1 ulp on rare FC2 elements).
* ``MUSESPARK_OPEN_TEP8_PEX16_EXPERTS=1``: the 65..128-row calls, in ``rows`` mode on the prerouted tile-16 tables
  (MMA N = 16), replacing the stock tile-16 pair (FC1 and FC2 both K = 64 there). The FC2 operand image lives in the
  activation stages (``__XSHARE`` 2: one image buffer; 1: a second buffer, six weight stages at most) so eight weight
  stages fit. Knobs ``__MIN_ROWS`` / ``__MAX_ROWS`` (65 / 128), ``__STAGES`` (8), ``__XSHARE`` (2).
* ``MUSESPARK_OPEN_TEP8_PEXS_T8=1`` with ``__ARMED=1`` (PEXS-T8): the 257..512-row calls on the tile-64 tables, as one
  stream-once launch (``pexs_t8_kernel``: each 128-row weight tile is loaded once per expert group and applied to the
  group's 16-row chunks, FC1 -> SwiGLU / NVFP4 -> FC2 through per-tile flags, die-local claim queues). Needs fc12
  die-alternating stacks. Knobs ``__MIN_ROWS`` / ``__MAX_ROWS`` (257 / 512). Every row is bitwise the served tile-64
  TRTLLM-gen pair's.

Every computed row is bitwise the replaced pair's at the matching FC2 depth (same block-scaled MMAs, K ascending, one
accumulator, TRTLLM-gen's FC1 epilogue instruction for instruction). Compilation and the workspace happen on the first
eager call (warmup); a call that would need them under graph capture keeps the served call (logged once). Every CTA of
the grid (one per SM) must be resident: the kernel must not run beside a kernel that waits on it (the served persistent
kernel's rule) -- unless ``MUSESPARK_OPEN_TEP8_PEX_EXPERTS__CLAIM=1`` (the residency-independent claim schedule).

``MUSESPARK_OPEN_TEP8_PEX_EXPERTS__PA1K=1`` (P-A'1K, default off; needs ``__CLAIM=1``): the tile-8 band's MoE output is
finalized INSIDE pex. The FC2 epilogue multicasts each finished raw BF16 row to every rank's receive area (3 x 4.2 MB, MNNVL
multicast, owned here); after its last tile every CTA claims one token from an atomic queue and the claimer polls the
token's 8 rows, then runs the post-expert norm combine with one FP32 sum of the 8 slots in selection order (the served
finalize's operations, a different summation order: the same bits on every rank, not the served FIN's bits) and stores the
BF16 row. The served finalize + all-reduce of that call is skipped (``_finalize_ar_workspace.finalize`` returns pex's
row). Engages where the fused finalize workspace exists, on 9..64-row tile-8 calls.

``MUSESPARK_OPEN_TEP8_PEX16_EXPERTS__PA1K=1`` (PA1K16, default off; needs ``__PA1K=1`` and ``PEX16=1``): the same on the
tile-16 band (65..128 rows): the pex16 FC2 epilogue stages each 16 x 128 tile in its own shared-memory area and multicasts it
as two 8-row halves of 256-byte row segments; the receive area holds 128 tokens per buffer (3 x 8.0 MiB, shared by both
bands); same receive, same arithmetic; the finalize bypass (with the source-mask consumption, sparse band
33..128) covers the tile-16 calls alike.
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import torch

from tensorrt_llm.logger import logger

from .. import spin_timeout as _spin_timeout


def _flag(name: str) -> bool:
    v = os.environ.get(name, "").strip().lower()
    if v not in ("", "0", "off", "1", "on"):
        raise ValueError(f"{name}={v!r}: expected 1 / on or unset")
    return v in ("1", "on")


def _fc2k(name: str, default: str) -> int:
    k = int(os.environ.get(name, default))
    if k not in (64, 128):
        raise ValueError(f"{name}={k}: expected 64 or 128")
    return k


MODE = _flag("MUSESPARK_OPEN_TEP8_PEX_EXPERTS")
MIN_ROWS = 9
MAX_ROWS = 64
DIE = os.environ.get("MUSESPARK_OPEN_TEP8_PEX_EXPERTS__DIE", "1") == "1"
STAGES = 8
#: PEXR (default off): ``__CLAIM=1`` builds every pex band (tile 8, tile 16, window ids) on the
#: residency-independent schedule: tiles claimed from per-die atomic queues (FC1 before any FC2, cross-die stealing), so a
#: launch completes with any number of resident CTAs and is safe beside any co-running kernel. Same bits.
CLAIM = _flag("MUSESPARK_OPEN_TEP8_PEX_EXPERTS__CLAIM")
#: P-A'1K (default off): the tile-8 band's finalize inside pex (module docstring). Needs MODE and CLAIM.
PA1K = _flag("MUSESPARK_OPEN_TEP8_PEX_EXPERTS__PA1K")
#: (PA1K receive, "q2" in this build) the single FP32 8-slot sum; "served" would keep the served finalize's arithmetic
#: (per-rank BF16 partials from source-rank header words, rank-order sum: bit for bit the served finalize).
PA1K_RX = "q2"
if PA1K and not (MODE and CLAIM):
    raise ValueError(
        "MUSESPARK_OPEN_TEP8_PEX_EXPERTS__PA1K=1 needs MUSESPARK_OPEN_TEP8_PEX_EXPERTS=1 and __CLAIM=1"
    )
FC2K = _fc2k("MUSESPARK_OPEN_TEP8_PEX_EXPERTS__FC2K", "64")
#: PEX_EDGE (default off, bitwise; pex_kernel constructor note), claim builds (tile 8 and tile 16):
#: ``__ENTRY=1`` the own-workspace prologue before the dependency wait + the prerouted tables in one round;
#: ``TAILPF=<N>`` L2 prefetch of each FC2 tile claimed among the last N of its die queue (or stolen); 0 (off) in this build.
ENTRY = _flag("MUSESPARK_OPEN_TEP8_PEX_EXPERTS__ENTRY")
TAILPF = 0
#: ``__RXF=<bits>`` the P-A'1K receive after the last arrival, bitwise to RXF 0: 1 = per-vector sums of
#: squares inside the poll loop, 2 = one transposed butterfly for the 16 warp sums, 4 = two CTAs per token (column halves).
RXF = int(os.environ.get("MUSESPARK_OPEN_TEP8_PEX_EXPERTS__RXF", "0") or 0)
if RXF and not CLAIM:
    raise ValueError("MUSESPARK_OPEN_TEP8_PEX_EXPERTS__RXF needs __CLAIM=1")
if (ENTRY or TAILPF) and not CLAIM:
    raise ValueError("MUSESPARK_OPEN_TEP8_PEX_EXPERTS__ENTRY needs __CLAIM=1")
if MODE and not (9 <= MIN_ROWS <= MAX_ROWS <= 64):
    raise ValueError(
        f"MUSESPARK_OPEN_TEP8_PEX_EXPERTS rows {MIN_ROWS}..{MAX_ROWS}: must lie in 9..64 (tile-8 tables)"
    )
MODE16 = _flag("MUSESPARK_OPEN_TEP8_PEX16_EXPERTS")
# ---- PEXS-T8: stream-once fused FC1 -> FC2 at 257..512 rows on the tile-64 tables (default off) ----------------------------
#: ``MUSESPARK_OPEN_TEP8_PEXS_T8__ARMED=1`` arms the band at import (the stacked-call gate in ring_buddy reads MODE / MODE16);
#: ``MUSESPARK_OPEN_TEP8_PEXS_T8=1`` (module global, read per call in call()) then runs PEXS-T8, anything else the served
#: TRTLLM-gen pair. Needs die-alternating fc12 stacks (``MUSESPARK_OPEN_DIE_LOCAL_EXPERTS=fc12``); otherwise it declines.
T8_ARMED = _flag("MUSESPARK_OPEN_TEP8_PEXS_T8__ARMED")
T8_MIN_ROWS = 257
T8_MAX_ROWS = 512
_T8_ON = os.environ.get("MUSESPARK_OPEN_TEP8_PEXS_T8", "0") == "1"
T8_CHUNKS = 256  # compacted 16-row chunks the kernel holds (PK.ROWS_SLOTS)
_MODE16_SERVED = MODE16
if T8_ARMED:
    MODE16 = True  # opens ring_buddy's gate only; _band keeps the served pex16 band decision (_MODE16_SERVED)
MIN_ROWS16 = 65
MAX_ROWS16 = 128
STAGES16 = 8
XSHARE16 = 2
if MODE16 and not (65 <= MIN_ROWS16 <= MAX_ROWS16 <= 128):
    raise ValueError(
        f"MUSESPARK_OPEN_TEP8_PEX16_EXPERTS rows {MIN_ROWS16}..{MAX_ROWS16}: must lie in 65..128 "
        "(tile-16 tables)"
    )
#: PA1K16 (default off): P-A'1K on the tile-16 band too. Needs PA1K and MODE16.
PA1K16 = _flag("MUSESPARK_OPEN_TEP8_PEX16_EXPERTS__PA1K")
if PA1K16 and not (PA1K and MODE16):
    raise ValueError(
        "MUSESPARK_OPEN_TEP8_PEX16_EXPERTS__PA1K=1 needs MUSESPARK_OPEN_TEP8_PEX_EXPERTS__PA1K=1 and "
        "MUSESPARK_OPEN_TEP8_PEX16_EXPERTS=1"
    )
#: PA1K16 row gate: ``__PA1K_MIN_ROWS`` = the fewest rows of a tile-16 call that take
#: P-A'1K (default 65 = the whole band, as before). Below it a tile-16 call keeps pex16 -> the served finalize (its tail-bound
#: in-kernel receive at 72..88 rows gains nothing there). Exact: both paths are validated ones. Must lie in 65..129 (129 = never).
PA1K16_MIN_ROWS = int(os.environ.get("MUSESPARK_OPEN_TEP8_PEX16_EXPERTS__PA1K_MIN_ROWS", "65"))
if not 65 <= PA1K16_MIN_ROWS <= 129:
    raise ValueError(
        f"MUSESPARK_OPEN_TEP8_PEX16_EXPERTS__PA1K_MIN_ROWS={PA1K16_MIN_ROWS}: must lie in 65..129"
    )

TOP_K = 8
HIDDEN = 4096
INTER = 4096
WINDOW = 64
#: (TEP16) the tables (rows) bands also serve the tep16 two-window stack of 32 experts (2 x 16-expert blocks): rows mode
#: reads only the tables' local expert ids, so the kernel is the same build.
WINDOWS = (64, 32)
_DIE_CHUNK = 2 << 20
_STATE: Dict = {}
_SEEN: set = set()


def _once(key, msg: str, warn: bool = False) -> None:
    """Log ``msg`` the first time ``key`` is seen (engagement / decline evidence in the server log)."""
    if key not in _SEEN:
        _SEEN.add(key)
        (logger.warning if warn else logger.info)(f"[musespark_open] tep8_pex_experts: {msg}")


def _band(rows: int):
    """(tile, stages, fc2k) of the tables mode that takes a ``rows``-row call, or None."""
    if MODE and MIN_ROWS <= rows <= MAX_ROWS:
        return 8, STAGES, FC2K
    if _MODE16_SERVED and MIN_ROWS16 <= rows <= MAX_ROWS16:
        return 16, STAGES16, 64
    return None


def takes(rows: int, window: int) -> bool:
    return window in WINDOWS and _band(rows) is not None


def _die_stacks(stacks) -> bool:
    """Whether the four NVFP4 stacks are die-alternating (fc12) with 4 MiB-aligned bases (tile mt on die mt // 8 % 2)."""
    if os.environ.get("MUSESPARK_OPEN_DIE_LOCAL_EXPERTS", "").strip().lower() != "fc12":
        return False
    names = ("w3_w1_weight", "w3_w1_weight_scale", "w2_weight", "w2_weight_scale")
    return all(stacks[n].data_ptr() % (2 * _DIE_CHUNK) == 0 for n in names)


def _die_table(device: torch.device) -> Optional[torch.Tensor]:
    """int32 [258]: smid -> (die << 16) | rank among the die's SMs; [256] / [257] = SMs of die 0 / 1. None when the
    measured SM -> die map is missing or does not cover smids 0 .. SMs - 1 exactly."""
    key = ("dietab", device)
    if key in _STATE:
        return _STATE[key]
    from ..attention import die_locality as dl

    table = dl.sm_die_table(device.index)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    out = None
    if table is not None and len(table) == sms and sms <= 256:
        words = [0] * 258
        cnt = [0, 0]
        for sm, d in enumerate(table):
            words[sm] = (int(d) << 16) | cnt[int(d)]
            cnt[int(d)] += 1
        words[256], words[257] = cnt
        out = torch.tensor(words, dtype=torch.int32, device=device)
    _STATE[key] = out
    return out


def _state(
    device: torch.device,
    die: bool,
    ntok: int,
    rows: bool,
    stages: int,
    fc2k: int,
    pa1k: bool = False,
    gscat: bool = False,
    rxdev: bool = False,
    ngroups: int = 2,
    trace: int = 0,
):
    """Compiled launcher + workspace of this device and build (built eagerly, never under capture). ``gscat`` (H1, with
    pa1k): the DP2 group-scatter MoE-out (pex_kernel ``gscat``); ``rxdev`` (H1 served, gscat 2): the receive-token count
    read from the control workspace (pex_kernel ``rxdev``); ``ngroups`` (EP32, gscat 2): group multicast over 4 DP
    groups."""
    key = (
        (device, die, ntok, rows, stages, fc2k, pa1k)
        + ((int(gscat),) if gscat else ())
        + (("rxdev",) if rxdev else ())
        + ((int(ngroups),) if ngroups != 2 else ())
    )
    if trace:
        key = key + (
            ("trace", int(trace)),
        )  # (diagnosis) a separate build: trace 1 keeps the wait order
    key = key + _spin_timeout.cache_key()  # the kernel reads the wait bound when it is built
    st = _STATE.get(key)
    if st is not None:
        return st
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import make_ptr

    from . import pex_kernel as PK

    grid = torch.cuda.get_device_properties(device).multi_processor_count
    tab = _die_table(device) if die else None
    if die and tab is None:
        _once(
            ("notab", device),
            "no SM -> die table covering every smid: served static queue",
            warn=True,
        )
    opts = dict(
        num_stages=stages,
        acc_stages=4,
        delay=0,
        delay_ns=2000,
        trace=int(trace),
        balance=1,
        order=1,
        publish=0,
        handoff=1,
        fastroute=0,
        rows=int(rows),
        fc2k=fc2k,
    )
    if CLAIM:
        opts.update(balance=0, order=0, claim=1)
    if ntok != PK.NTOK:
        opts.update(ntok=ntok, xshare=XSHARE16)
    if tab is not None:
        opts.update(balance=0, order=0, die_tab=int(tab.data_ptr()))
    if CLAIM and ENTRY:
        opts.update(entry=1)
    if CLAIM and TAILPF:
        opts.update(tailpf=TAILPF)
    if pa1k:
        # the P-A'1K-K1 recipe: 256-byte row segments (sbatch 1), lazy grid-strided resets (plz 2), the post-poll CTA
        # barrier (rxsync 1: mandatory), no poll back-off
        opts.update(
            stream=1,
            pa1k=1,
            sbatch=1,
            plz=2,
            rxsync=1,
            smode=0,
            srx=0,
            rxback=0,
            prx=int(PA1K_RX == "served"),
        )
        if gscat:
            # (H1) 1 = 8-unicast group scatter; (H1_SERVE) 2 = group multicast (one store to the group's object)
            opts.update(gscat=int(gscat), prx=0)
            if rxdev:
                opts.update(rxdev=1)
            if ngroups != 2:
                # (EP32_BENCH) group multicast over 4 DP groups
                opts.update(ngroups=int(ngroups))
        if RXF and PA1K_RX != "served":
            opts.update(rxf=RXF)
    kern = PK.PersistentExpertsKernel(grid, WINDOW, **opts)
    dummy = torch.zeros(16, dtype=torch.uint8, device=device)
    ptrs = [
        make_ptr(cutlass.Float4E2M1FN, dummy.data_ptr(), cute.AddressSpace.gmem, assumed_align=32),
        make_ptr(cutlass.Float8E4M3FN, dummy.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float4E2M1FN, dummy.data_ptr(), cute.AddressSpace.gmem, assumed_align=32),
        make_ptr(cutlass.Float8E4M3FN, dummy.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
    ]
    stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
    fn = cute.compile(
        kern.run,
        *ptrs,
        *([cutlass.Int64(0)] * 14),
        cutlass.Int32(1),
        *([cutlass.Int64(0)] * 6),
        cutlass.Int32(0),
        cutlass.Float32(0.0),
        cutlass.Int64(0),
        cutlass.Int32(0),
        stream,
    )
    ms = kern.ms
    st = dict(
        fn=fn,
        tab=tab,
        grid=grid,
        ms=ms,
        epoch=torch.zeros(PK.MAX_CTAS, dtype=torch.int32, device=device),
        flags=torch.zeros(ms * PK.FC1_MT, dtype=torch.int32, device=device),
        images=torch.zeros(ms * PK.Geometry(ntok).ws_slot_bytes, dtype=torch.uint8, device=device),
        trace=torch.zeros(grid, PK.TRACE_WORDS, dtype=torch.int64, device=device),
    )
    _STATE[key] = st
    what = f"tile-{ntok} tables" if rows else "window ids (<= 8 rows)"
    logger.info(
        f"[musespark_open] tep8_pex_experts: one persistent launch on the {what}, grid {grid}, {stages} weight "
        f"stages, FC2 K {fc2k}, "
        f"{'die-local schedule (SMs per die %d / %d)' % (int(tab[256]), int(tab[257])) if tab is not None else 'served static queue'}"
        f"{', claim queues (residency-independent)' if CLAIM else ''}"
        f"{', P-A1K receive inside (stream rows to the multicast area, claimed receive tokens, %s arithmetic)' % PA1K_RX if pa1k else ''}"
        f"{', entry prologue' if CLAIM and ENTRY else ''}{', tail prefetch %d' % TAILPF if CLAIM and TAILPF else ''}"
        f"{', receive rxf %d' % RXF if pa1k and RXF and PA1K_RX != 'served' else ''}"
    )
    return st


def _weights(stacks):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    return [
        make_ptr(
            cutlass.Float4E2M1FN,
            stacks["w3_w1_weight"].data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=32,
        ),
        make_ptr(
            cutlass.Float8E4M3FN,
            stacks["w3_w1_weight_scale"].data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Float4E2M1FN,
            stacks["w2_weight"].data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=32,
        ),
        make_ptr(
            cutlass.Float8E4M3FN,
            stacks["w2_weight_scale"].data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
    ]


def _launch(st, stacks, addrs, num_tokens: int, device, sx=None) -> None:
    """``sx`` (P-A'1K builds): (receive area unicast, multicast, e2p, routing weights, norm gain, output, rank, eps, ctl
    [, receive tokens (H1; 0 = every token)])."""
    import cutlass
    from cuda.bindings import driver as cuda

    if sx is None:
        sx = (0, 0, 0, 0, 0, 0, 0, 0.0, 0)
    rxn = sx[9] if len(sx) > 9 else 0
    st["fn"](
        *_weights(stacks),
        *[cutlass.Int64(a) for a in addrs],
        cutlass.Int32(num_tokens),
        *[cutlass.Int64(a) for a in sx[:6]],
        cutlass.Int32(sx[6]),
        cutlass.Float32(sx[7]),
        cutlass.Int64(sx[8]),
        cutlass.Int32(rxn),
        cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
    )


def _get(device, die, ntok, rows, stages, fc2k, what, pa1k=False):
    st = _STATE.get((device, die, ntok, rows, stages, fc2k, pa1k) + _spin_timeout.cache_key())
    if st is None:
        if torch.cuda.is_current_stream_capturing():
            _once(
                ("capture", die, ntok, rows, pa1k),
                f"first {what} call under graph capture, served call kept",
                warn=True,
            )
            return None
        st = _state(device, die, ntok, rows, stages, fc2k, pa1k)
    return st


# ---------------------------------------------------------------------------------------------------------------------
# P-A'1K: the receive area, the finalize bypass and the per-call context (``PA1K``)
# ---------------------------------------------------------------------------------------------------------------------
#: The context of the expert call being made (set by ``ring_buddy``'s expert forward around its stacked call):
#: dict(moe, rw (FP32 [T, 8] routing weights, the finalize's), norm, eps, ws) or None.
_CTX: Optional[dict] = None
_FINAL_ATTR = "_musespark_pex_pa1k_final"


def set_context(moe, routing_weights: Optional[torch.Tensor], rows: int) -> None:
    """(PA1K) ``ring_buddy``'s expert forward, before the stacked call: what a pa1k call needs to finalize in pex, or
    None to clear. Installs the finalize bypass on the layer's fused finalize workspace once."""
    global _CTX
    _CTX = None
    if moe is None or routing_weights is None:
        return
    ws = getattr(moe, "_finalize_ar_workspace", None)
    norm = getattr(moe, "post_expert_norm_weight", None)
    eps = getattr(moe, "post_expert_norm_eps", None)
    why = None
    if ws is None or not hasattr(ws, "finalize"):
        why = "no fused finalize workspace (the MoE forward would finalize in Python)"
    elif (
        norm is None
        or eps is None
        or norm.dtype != torch.bfloat16
        or norm.numel() != HIDDEN
        or not norm.is_contiguous()
    ):
        why = f"post-expert norm weight {None if norm is None else (norm.dtype, tuple(norm.shape))}"
    elif (
        routing_weights.dtype != torch.float32
        or tuple(routing_weights.shape) != (rows, TOP_K)
        or not routing_weights.is_contiguous()
    ):
        why = f"routing weights {routing_weights.dtype} {tuple(routing_weights.shape)}"
    if why is not None:
        _once(("pa1k_ctx", why), f"P-A1K declined: {why}", warn=True)
        return
    if not getattr(ws, "_pex_pa1k_bypass", False):
        _install_bypass(ws)
    _CTX = dict(moe=moe, rw=routing_weights, norm=norm, eps=float(eps), ws=ws)


def _install_bypass(ws) -> None:
    """The workspace's ``finalize`` returns a pex-finalized row block as is (the MoE forward then skips the served
    finalize + all-reduce for that call); every other call goes to the workspace's own ``finalize``."""
    import types

    inner = ws.finalize
    ws._pex_pa1k_inner = inner

    from . import finalize_allreduce_transport as _fin

    def finalize(self, gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens):
        if getattr(gemm2_output, _FINAL_ATTR, False):
            if gemm2_output.shape[0] != num_tokens:
                raise RuntimeError(
                    f"tep8_pex_experts P-A1K: a {gemm2_output.shape[0]}-row finalized block reached a "
                    f"{num_tokens}-token finalize"
                )
            # Consume this call's source-mask registration exactly as the served finalize would (the sparse finalize's
            # lookup always consumes the latest ring-buddy registration). Without it the registration survives, and the next
            # served sparse finalize of the same row count whose own table is not registered (a layer outside the pex path)
            # takes it by the 'seq' rule: a STALE source mask from another layer -> slots of unmasked ranks dropped
            # (found by the natural-acceptance probe: SPARSEFIN_ROUTE 'sparse_seq' at 40..64 rows only with PA1K on).
            if (
                getattr(self, "sparse_ws", None) is not None
                and _fin.SPARSE_MIN_ROWS <= num_tokens <= _fin.SPARSE_MAX_ROWS
            ):
                _fin._lookup_srcmask(indices, num_tokens)
            return gemm2_output
        return inner(gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens)

    ws.finalize = types.MethodType(finalize, ws)
    ws._pex_pa1k_bypass = True
    _once(("pa1k_bypass", id(ws)), f"P-A1K: finalize bypass installed on {type(ws).__name__}")


def _area(device: torch.device, moe, ws):
    """The P-A'1K receive area of this device (collective on first use: one multicast allocation over the TP group,
    the sentinel fill, an all-ranks success check), shared by every pa1k build. None under capture or on failure."""
    key = ("pa1k_area", device)
    if key in _STATE:
        return _STATE[key]
    if torch.cuda.is_current_stream_capturing():
        _once(
            ("pa1k_area_capture",),
            "P-A1K: first call under graph capture, receive area not built",
            warn=True,
        )
        return None
    from tensorrt_llm._torch.distributed.ops import (
        _get_mnnvl_workspace_comm,
        _make_mnnvl_mcast_buffer,
        _mnnvl_workspace_all_succeeded,
    )

    from . import pex_kernel as PK

    mapping = getattr(getattr(ws, "legacy", None), "_mapping", None) or moe.mapping
    # TEP16: the q2 receive polls a token's 8 slot rows whoever ran them (the rank is a header word only), so
    # TP16 takes the same area over its 16 ranks; the served-arithmetic receive (PA1K_RX=served) is TP8-only.
    if mapping.tp_size not in (8, 16) or (mapping.tp_size == 16 and PA1K_RX == "served"):
        _once(
            ("pa1k_tp", mapping.tp_size),
            f"P-A1K declined: TP{mapping.tp_size} (needs TP8 or TP16 q2)",
            warn=True,
        )
        _STATE[key] = None
        return None
    comm = getattr(ws, "_comm", None)
    if comm is None:
        comm = _get_mnnvl_workspace_comm(mapping)
    words = PK.STREAM_BYTES // 4
    area, error = None, None
    try:
        handle = _make_mnnvl_mcast_buffer(comm, PK.STREAM_BYTES, mapping, mapping.is_multi_node())
        uc = handle.get_uc_buffer(mapping.tp_rank, (words,), torch.int32, 0)
        mc = handle.get_mc_buffer((words,), torch.int32, 0)
        uc.fill_(int(PK.STREAM_SENTINEL) - (1 << 32))
        ctl = torch.zeros(PK.PA1K_CTL_WORDS, dtype=torch.int32, device=device)
        torch.cuda.synchronize(device)
        area = dict(handle=handle, uc=uc, mc=mc, ctl=ctl, rank=int(mapping.tp_rank))
    except Exception as e:  # noqa: BLE001 -- every rank must agree before any rank uses the area
        error = e
    if not _mnnvl_workspace_all_succeeded(comm, error is None):
        _once(
            ("pa1k_area_fail",),
            f"P-A1K: receive area allocation failed on some rank ({error!r}); declined",
            warn=True,
        )
        area = None
    _STATE[key] = area
    if area is not None:
        logger.info(
            f"[musespark_open] tep8_pex_experts: P-A1K receive area {PK.STREAM_BYTES / 2**20:.1f} MiB "
            f"(3 buffers x {PK.STREAM_MAX_TOKENS} tokens x 8 rows), TP rank {area['rank']}, "
            f"{'fabric' if mapping.is_multi_node() else 'IPC'} multicast"
        )
    return area


def call(
    stacks,
    x_fp4: torch.Tensor,
    x_sf: torch.Tensor,
    weights_bf16: torch.Tensor,
    meta,
    intermediate: int,
    window: int,
) -> Optional[list]:
    """The unfinalized triple ``[permuted rows, weights_bf16, e2p]`` of a tables call, or None (the served call runs)."""
    rows = x_fp4.shape[0]
    if T8_ARMED and window == WINDOW and meta is not None and T8_MIN_ROWS <= rows <= T8_MAX_ROWS:
        if _T8_ON:
            out = _t8_call(stacks, x_fp4, x_sf, meta, rows, intermediate)
            if out is not None:
                return [out, weights_bf16, meta["e2p"]]
        return None
    band = _band(rows) if window in WINDOWS else None
    if band is None or meta is None:
        return None
    tile, stages, fc2k = band
    if int(meta.get("tile", 0)) != tile or intermediate != INTER or x_fp4.shape[1] * 2 != HIDDEN:
        _once(
            ("shape", rows, meta.get("tile"), intermediate),
            f"declined {rows} rows: tile {meta.get('tile')}, intermediate {intermediate}",
        )
        return None
    device = x_fp4.device
    die = DIE and _die_stacks(stacks)
    st = _get(device, die, tile, True, stages, fc2k, f"{tile}-row-tile")
    if st is None:
        return None
    c2b = meta["c2b"]
    # the most tiles a call can fill (ring_buddy_assign.meta_sizes: TRT-LLM's getMaxNumCtasInBatchDim); the kernel reads
    # min(nnc, its slot table) tiles, so the bound must fit the table (in band: <= 120 / 124 tiles of 128)
    slots = rows * TOP_K
    bound = min(window, slots) + (slots - min(window, slots)) // tile
    if bound > st["ms"]:
        _once(
            ("slots", bound),
            f"declined {rows} rows: up to {bound} table tiles > {st['ms']}",
            warn=True,
        )
        return None
    ctx = _CTX
    if (
        PA1K
        and (tile == 8 or (PA1K16 and rows >= PA1K16_MIN_ROWS))
        and ctx is not None
        and rows <= _stream_max_tokens()
    ):
        y = _call_pa1k(stacks, x_fp4, x_sf, meta, rows, die, stages, fc2k, ctx, device, tile)
        if y is not None:
            return [y, weights_bf16, meta["e2p"]]
    out = torch.empty((c2b.numel() * tile, HIDDEN), dtype=torch.bfloat16, device=device)
    addrs = (
        x_fp4.data_ptr(),
        x_sf.data_ptr(),
        meta["p2t"].data_ptr(),
        stacks["fc31_scale_c"].data_ptr(),
        stacks["fc31_alpha"].data_ptr(),
        stacks["fc2_alpha"].data_ptr(),
        out.data_ptr(),
        c2b.data_ptr(),
        st["epoch"].data_ptr(),
        st["flags"].data_ptr(),
        st["images"].data_ptr(),
        st["trace"].data_ptr(),
        meta["c2m"].data_ptr(),
        meta["nnc"].data_ptr(),
    )
    _launch(st, stacks, addrs, rows, device)
    _once(
        ("engaged", rows, torch.cuda.is_current_stream_capturing(), die),
        f"engaged at {rows} rows (tile {tile}, FC2 K {fc2k}, "
        f"{'graph capture' if torch.cuda.is_current_stream_capturing() else 'eager'}, "
        f"{'die-local' if st['tab'] is not None else 'static'} {'claim queues' if CLAIM else 'schedule'})",
    )
    return [out, weights_bf16, meta["e2p"]]


def _stream_max_tokens() -> int:
    from . import pex_kernel as PK

    return PK.STREAM_MAX_TOKENS


def _call_pa1k(
    stacks,
    x_fp4,
    x_sf,
    meta,
    rows: int,
    die: bool,
    stages: int,
    fc2k: int,
    ctx: dict,
    device,
    tile: int = 8,
):
    """(PA1K) One pex launch that also finalizes: the [rows, HIDDEN] BF16 MoE output (marked for the finalize bypass),
    or None (the unfinalized path runs)."""
    e2p = meta["e2p"]
    if e2p.dtype != torch.int32 or e2p.numel() != rows * TOP_K or not e2p.is_contiguous():
        _once(
            ("pa1k_e2p", str(e2p.dtype), tuple(e2p.shape)),
            f"P-A1K declined: e2p {e2p.dtype} {tuple(e2p.shape)}",
            warn=True,
        )
        return None
    area = _area(device, ctx["moe"], ctx["ws"])
    if area is None:
        return None
    st = _get(device, die, tile, True, stages, fc2k, f"P-A1K tile-{tile}", pa1k=True)
    if st is None:
        return None
    if rows > st["grid"]:
        # (H1) a claimed receive takes one token per CTA: an area above the grid needs a smaller call
        _once(
            ("pa1k_grid", rows),
            f"P-A1K declined at {rows} rows: receive tokens above the grid {st['grid']}",
            warn=True,
        )
        return None
    y = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device)
    c2b = meta["c2b"]
    # rows_addr: never written by a stream build (its FC2 rows go to the multicast area)
    addrs = (
        x_fp4.data_ptr(),
        x_sf.data_ptr(),
        meta["p2t"].data_ptr(),
        stacks["fc31_scale_c"].data_ptr(),
        stacks["fc31_alpha"].data_ptr(),
        stacks["fc2_alpha"].data_ptr(),
        y.data_ptr(),
        c2b.data_ptr(),
        st["epoch"].data_ptr(),
        st["flags"].data_ptr(),
        st["images"].data_ptr(),
        st["trace"].data_ptr(),
        meta["c2m"].data_ptr(),
        meta["nnc"].data_ptr(),
    )
    sx = (
        area["uc"].data_ptr(),
        area["mc"].data_ptr(),
        e2p.data_ptr(),
        ctx["rw"].data_ptr(),
        ctx["norm"].data_ptr(),
        y.data_ptr(),
        area["rank"],
        ctx["eps"],
        area["ctl"].data_ptr(),
    )
    _launch(st, stacks, addrs, rows, device, sx)
    setattr(y, _FINAL_ATTR, True)
    _once(
        ("engaged_pa1k", rows, tile, torch.cuda.is_current_stream_capturing(), die),
        f"engaged at {rows} rows (tile {tile}, FC2 K {fc2k}, "
        f"{'graph capture' if torch.cuda.is_current_stream_capturing() else 'eager'}, "
        f"{'die-local' if st['tab'] is not None else 'static'} claim queues, P-A1K finalize inside pex)",
    )
    return y


# ---------------------------------------------------------------------------------------------------------------------
# PEXS-T8 (kernel pexs_t8_kernel.py, src_tile 64; config 7 / 3 / 8 / 3, epg 2, claim queues)
# ---------------------------------------------------------------------------------------------------------------------
def _t8_kernel_module():
    mod = _STATE.get("t8mod")
    if mod is None:
        from . import pexs_t8_kernel as mod

        _STATE["t8mod"] = mod
    return mod


def _t8_state(device, die):
    key = ("t8", device, die)
    st = _STATE.get(key)
    if st is not None:
        return st
    if torch.cuda.is_current_stream_capturing():
        _once(
            ("t8capture", die),
            "PEXS-T8 first call under graph capture, served pair kept",
            warn=True,
        )
        return None
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import make_ptr

    PS = _t8_kernel_module()
    tab = _die_table(device) if die else None
    grid = torch.cuda.get_device_properties(device).multi_processor_count
    kern = PS.PexsKernel(
        grid,
        WINDOW,
        num_stages=7,
        acc_stages=3,
        nch=8,
        ub=3,
        ms=T8_CHUNKS,
        die_tab=int(tab.data_ptr()) if tab is not None else 0,
        l2w=1,
        diag=0,
        pf=0,
        epg=2,
        fcs=0,
        src_tile=64,
        ms64=128,
    )
    dummy = torch.zeros(16, dtype=torch.uint8, device=device)
    ptrs = [
        make_ptr(cutlass.Float4E2M1FN, dummy.data_ptr(), cute.AddressSpace.gmem, assumed_align=32),
        make_ptr(cutlass.Float8E4M3FN, dummy.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float4E2M1FN, dummy.data_ptr(), cute.AddressSpace.gmem, assumed_align=32),
        make_ptr(cutlass.Float8E4M3FN, dummy.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
    ]
    fn = cute.compile(
        kern.run,
        *ptrs,
        *([cutlass.Int64(0)] * 14),
        cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
    )
    st = dict(
        fn=fn,
        tab=tab,
        epoch=torch.zeros(PS.MAX_CTAS, dtype=torch.int32, device=device),
        flags=torch.zeros(T8_CHUNKS * PS.FC1_MT, dtype=torch.int32, device=device),
        images=torch.zeros(T8_CHUNKS * kern.gimg, dtype=torch.uint8, device=device),
        trace=torch.zeros(16, dtype=torch.int32, device=device),
    )
    _STATE[key] = st
    logger.info(
        f"[musespark_open] tep8_pex_experts: PEXS_T8_ARMED grid {grid} die {tab is not None} "
        f"rows {T8_MIN_ROWS}..{T8_MAX_ROWS} chunks {T8_CHUNKS}"
    )
    return st


def _t8_call(stacks, x_fp4, x_sf, meta, rows: int, intermediate: int):
    if int(meta.get("tile", 0)) != 64 or intermediate != INTER or x_fp4.shape[1] * 2 != HIDDEN:
        _once(
            ("t8shape", rows, meta.get("tile")),
            f"PEXS-T8 declined {rows} rows: tile {meta.get('tile')}",
        )
        return None
    die = _die_stacks(stacks)
    if not die:
        _once(
            ("t8plain",),
            "PEXS-T8 declined: stacks are not die-local fc12 (set DIE_LOCAL_EXPERTS=fc12)",
            warn=True,
        )
        return None
    c2b = meta["c2b"]
    if c2b.numel() > 128:
        _once(
            ("t8tiles", c2b.numel()),
            f"PEXS-T8 declined {rows} rows: {c2b.numel()} table tiles > 128",
            warn=True,
        )
        return None
    device = x_fp4.device
    st = _t8_state(device, die)
    if st is None:
        return None
    import cutlass
    from cuda.bindings import driver as cuda

    out = torch.empty((c2b.numel() * 64, HIDDEN), dtype=torch.bfloat16, device=device)
    addrs = (
        x_fp4.data_ptr(),
        x_sf.data_ptr(),
        meta["p2t"].data_ptr(),
        stacks["fc31_scale_c"].data_ptr(),
        stacks["fc31_alpha"].data_ptr(),
        stacks["fc2_alpha"].data_ptr(),
        out.data_ptr(),
        c2b.data_ptr(),
        st["epoch"].data_ptr(),
        st["flags"].data_ptr(),
        st["images"].data_ptr(),
        st["trace"].data_ptr(),
        meta["c2m"].data_ptr(),
        meta["nnc"].data_ptr(),
    )
    st["fn"](
        *_weights(stacks),
        *[cutlass.Int64(a) for a in addrs],
        cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
    )
    _once(
        ("t8engaged", rows, torch.cuda.is_current_stream_capturing(), die),
        f"PEXS_T8 engaged at {rows} rows ({'graph capture' if torch.cuda.is_current_stream_capturing() else 'eager'}, "
        f"{'die-local' if st['tab'] is not None else 'plain'} stacks)",
    )
    return out
