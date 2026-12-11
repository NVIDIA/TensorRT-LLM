# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_ROUTER_FOLD: the MoE router folded through o_proj and the post-attention norm, computed beside o_proj.

At a site (a MoE layer whose o_proj takes the decode's MXFP8 hand-off, ``merge_mxfp8``, and whose post-attention norm
and gate are ``router_operand``'s), the router's GEMM leaves the chain between the norm and the routed MoE. The family
fold (``minimax_m3/router_fold.py``) gives ``logits = rstd * ([a | res] @ [M | W']^T)``:

1. The layer's forward arms its site with its residual (the tensor its post-attention norm adds).
2. o_proj (``DepFoldMergeMxfp8LinearMethod``): before its GEMM, an aux stream waits on the current one and runs
   ``minimax_m31_router_fold_operand`` (the hand-off's exact BF16 values beside the residual, one [R, A + H] operand)
   and ``minimax_m31_router_fold_gemm`` (the folded weight's partial products over K-chunks, fp32
   [SPLITS, R, TERMS * E]) beside o_proj, which leaves most SMs idle at the decode rows.
3. The post-attention norm joins the aux stream and runs ``minimax_m31_add_rmsnorm_fold``: ``router_operand``'s norm
   (bit for bit its normalized rows, residual and shared-expert MXFP8 hand-off; no replicated gate operand) that also
   writes the logits, rstd times the partials summed.
4. The gate whose input is that norm's output returns the logits (no router GEMM).
5. Boundary: where the layer's MegaMoE local backend would launch its route-quant seat for these rows, the norm runs
   ``minimax_m31_add_rmsnorm_fold_route`` instead: the same launch also routes the rows from its logits (noaux top-k
   ids and weights, the step's pad mask), quantizes the normalized rows to NVFP4 and writes both into the step's bucket
   stage, bit for bit what the seat writes there, and hands the backend that stage as its prestaged seat
   (``try_fused_route_quant`` takes it: no seat launch between the norm and the token communication). It declines
   where the token communication routes and quantizes itself and wherever the backend would not launch the seat.
6. Emit (DEP_ROUTER_EMIT): where the launch's backend runs at 8 ranks (``EMIT_EP8_EP``) and the bucket has at least
   ``EMIT_EP8_MIN_BUCKET`` rows, the boundary norm is ``minimax_m31_add_rmsnorm_fold_route_emit``: the same launch also
   runs the token communication's sends (each row's tagged words into every rank's inbox, its E2M1 and scale rows into
   the planes of the ranks its experts live on) into the bucket's symmetric workspace at its last launch's geometry
   (``norm_emit_args``); the backend then launches the token communication with ``norm_emit`` (it sorts and publishes
   the payload once the norm completed). A bucket's first launch (no geometry yet), and its first launch after its
   workspaces lost their fence (the fence zeroes the word inbox), sends itself. Receivers get the same bytes, so the
   routed results are bitwise. -70 us a step at 8 ranks from bucket 64 (served DEP8 decode, 88 / 96 rows a rank). At
   other sizes the token communication sends itself: at 32 ranks its sorts wait on the fan-in of 32 peers' words,
   which costs more than the earlier payload saves (+3.1..+8.2 us a layer at 24..80 rows), and at 4 ranks the shared
   expert's path waits on the norm's completion below bucket 128.

The aux work runs beside o_proj and the norm only: the norm always joins a fork (also when it does not take it), and
the layer's exit raises if a fork was left unjoined (the hang guard), so nothing on the aux stream can run beside the
MegaMoE launch. A step the fork or the norm declines runs ``router_operand``'s path (the stock router).

Order and join (every output bitwise):

* At ``SWAP_MIN_ROWS``..``SWAP_MAX_ROWS`` rows o_proj's GEMM is enqueued before the fork: the aux stream waits on an
  event recorded before o_proj (the same dependency as the fork's), so only the order of the two branches changes
  (-0.085 / -0.192 us a layer at 24 / 32 rows; 8 / 16 rows keep the fork first). Where the provider's low-M kernel runs
  o_proj beside the fold (``gemm_provider.LOWM_BESIDE_FOLD``) the fold forks first. o_proj's GEMM is told whenever the
  fold runs beside it, so the low-M route takes only its beside-the-fold bands there.
* The fold norm sums the partials before its PDL wait unless its launch sums them after it, so it must not start before
  the fold GEMM completed. ``fold_done_event`` records an external event on the aux stream before the join event: in a
  captured graph the norm's edge from that event record node is a full edge (its edge from o_proj stays programmatic).
  With an adversary that releases its dependents early, a plain-event join reads stale partials on every replay and
  the full join on none.
* Where the norm's route launch sums the partials after its own wait, the fork joins with the plain
  event instead (no fence): at 1..16 rows behind an o_proj that releases the norm before its own completion (the
  provider's pre-wait kernel's early release, or its low-M beside-the-fold kernel), and at 24..64 rows (the fence's
  event-record node otherwise made the side-stream shared expert's edge from the norm a full one: its gate_up GEMM then
  started after the norm instead of on the norm's trigger). Decided per fork before it is enqueued
  (``site.plain_join``), only where the norm takes the route launch and the op takes the per-launch ``fold_late_low``
  argument; a norm of any other form behind a plain join or an early release launches without PDL.

DEP_ROUTER_FOLD_TERMS (not bitwise): at ``TERMS_MIN_ROWS``..``TERMS_MAX_ROWS`` rows the fold GEMM reads only the first
``FOLD_TERMS`` BF16 term of the folded weight, a row prefix of the same tensor (no second copy, no other kernel), and
the norm sums that many terms: the GEMM reads a third of the folded weight's bytes beside o_proj (one term against all
three: -0.36..-0.56 us a layer at 16..32 rows). Numerics on random operands (relative L2 against the fp64 fold / top-8
expert sets differing from fp64): three terms 1.4e-6 / 0 %, one term 1.7e-3 / 1.7 %, the unfolded stock router 2.7e-3 /
2.4 %. GSM8K 0.968 vs 0.967 (all three terms), natural acceptance length +0.2 % (GSM8K) and +0.6 % (long context).

Pricing (one GPU, 57 cold layers, CUDA graph, o_proj on the provider; chain o_proj -> norm -> router at the DEP8 side
placement where the router is exposed): the router costs 3.4 / 3.6 / 4.6 us a layer at 24 / 64 / 80 rows; the aux work
takes 7.9 / 8.2 / 8.4 us beside o_proj's 8.9; the fold saves 3.2 / 3.2 / 3.3 us a layer with its epilogue inside the
norm. The seat the boundary deletes costs 2.9-3.3 us a layer at 32 ranks.

Numerics: not bitwise the stock router (no BF16 rounding of o, h or x before it): closer to the fp64 router than the
stock BF16-split router (relative L2 ~5e-5 vs ~2e-3 on random operands); gated on the natural acceptance length and
GSM8K / NIAH evaluations. The norm's own outputs are bitwise, and so is the boundary's stage (the seat's on the same
logits).

The install requires the DEP_SE_SIDE placement (EP8 / EP16 / EP32: the shared expert beside the routed launch, so the
router is on the chain); elsewhere the router already runs beside the serial shared expert and the fold would only add
aux work. A step forks only at 1..MAX_FOLD_ROWS rows (the DEP_SE_SIDE bands; above them the shared expert is serial and
the router runs beside it).
"""

from __future__ import annotations

import contextlib
import types
from typing import Callable, Iterable, List, Optional

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.models.modeling_minimaxm3 import MiniMaxM3Gate
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm._torch.utils import is_torch_compiling
from tensorrt_llm.logger import logger

from .. import router_fold as _family
from ..native import family_ops
from ..ops.moe.megamoe_local.local_impl import _route_quant_key
from . import gemm_provider as _provider
from . import main_stream as _ms
from . import merge_mxfp8 as _mx
from . import router_operand as _ro
from . import shared_mxfp8 as _shared

#: The step widths whose o_proj GEMM is enqueued before the fork.
SWAP_MIN_ROWS, SWAP_MAX_ROWS = 24, 32
#: The rows above the provider's late-sum rows at which the fork joins with the plain event and asks the route launch
#: for the late sum per launch (the norm kernel's kFoldLateHighLastRow must match).
PLAIN_JOIN_HIGH_ROWS = (33, 64)
#: The emit's expert-parallel size and its smallest launch bucket (rows a rank) there.
EMIT_EP8_EP = 8
EMIT_EP8_MIN_BUCKET = 64


def emit_min_bucket(ep_size: int) -> Optional[int]:
    """The smallest launch bucket whose boundary norm runs the token communication's sends at ``ep_size`` ranks, or
    None where it never does."""
    return EMIT_EP8_MIN_BUCKET if ep_size == EMIT_EP8_EP else None


def swaps(rows: int) -> bool:
    """Whether a step of ``rows`` rows enqueues o_proj's GEMM before the fork."""
    return SWAP_MIN_ROWS <= rows <= SWAP_MAX_ROWS


# DEP_ROUTER_FOLD_TERMS: one BF16 term of the folded router weight at 16..32 rows (relative L2 1.7e-3 against the fp64
# fold, closer to it than the stock router), for -0.36..-0.56 us a MoE layer; GSM8K and the natural acceptance length
# match all three terms within noise.
FOLD_TERMS = 1
TERMS_MIN_ROWS, TERMS_MAX_ROWS = 16, 32


def fold_terms(rows: int) -> int:
    """The BF16 terms of the folded weight the fold GEMM of a ``rows``-row step reads (DEP_ROUTER_FOLD_TERMS)."""
    if TERMS_MIN_ROWS <= rows <= TERMS_MAX_ROWS:
        return FOLD_TERMS
    return _family.TERMS


#: The decline line where the shared expert does not run on the side stream.
NOT_SIDE = (
    "the shared expert is not on the DEP_SE_SIDE side stream "
    "(the router already runs beside the serial shared expert)"
)

#: The norm kernel's hidden size and o_proj's input width at the attention-DP geometry.
HIDDEN = 6144
A_WIDTH = _mx.WIDTH
MAX_ROWS = _mx.MAX_ROWS
TERMS = _family.TERMS
#: The widest step that forks: the top of DEP_SE_SIDE's bands.
MAX_FOLD_ROWS = 128

_LOGGED: set = set()


def _log_once(outcome: str, detail: str) -> None:
    if (outcome, detail) not in _LOGGED:
        _LOGGED.add((outcome, detail))
        logger.info(f"[M3.1 DEP] DEP_ROUTER_FOLD {outcome}: {detail}")


_OPS: List[Optional[Callable]] = []


def _resolve_ops() -> List[Optional[Callable]]:
    if not _OPS:
        _OPS.extend(
            getattr(family_ops(), name, None)
            for name in (
                "minimax_m31_router_fold_operand",
                "minimax_m31_router_fold_gemm",
                "minimax_m31_add_rmsnorm_fold",
                "minimax_m31_add_rmsnorm_fold_route",
                "minimax_m31_add_rmsnorm_fold_route_emit",
            )
        )
    return _OPS


def ops():
    """(operand, gemm, norm) ops: the family's ``minimax_m31_router_fold_operand``, ``_router_fold_gemm`` and
    ``_add_rmsnorm_fold`` (or what ``set_ops`` set); None entries where this build lacks them."""
    return tuple(_resolve_ops()[:3])


#: Whether the route norm op takes ``fold_late_low``, probed once per op set.
_LATE_LOW_ARG: List[bool] = []


def route_op() -> Optional[Callable]:
    """The boundary norm, the family's ``minimax_m31_add_rmsnorm_fold_route`` (or what ``set_ops`` set), or None."""
    return _resolve_ops()[3]


def emit_op() -> Optional[Callable]:
    """The emit norm, the family's ``minimax_m31_add_rmsnorm_fold_route_emit`` (or what ``set_ops`` set), or None."""
    return _resolve_ops()[4]


def set_ops(
    operand: Callable,
    gemm: Callable,
    norm: Callable,
    route: Optional[Callable] = None,
    emit: Optional[Callable] = None,
) -> None:
    """Serve the fold with these ops (the family ops' signatures), e.g. a separately built library."""
    _OPS[:] = [operand, gemm, norm, route, emit]
    _LATE_LOW_ARG.clear()


def ops_built() -> bool:
    return all(op is not None for op in ops())


class FoldSite:
    """One MoE layer's folded router: its weight, its reserved buffers and the state of the step in flight."""

    def __init__(self, folded: torch.Tensor, num_experts: int):
        self.folded = folded  # bf16 [TERMS * E, A + H]
        self.num_experts = num_experts
        self.splits, _ = _family.fold_split(folded.shape[1])
        self.residual: Optional[torch.Tensor] = None
        # (rows, residual, partials, done event) of the fork in flight, and the BF16 terms its GEMM read.
        self.fork: Optional[tuple] = None
        self.fork_terms = TERMS
        self.joined = True
        self.logits: Optional[tuple] = None  # (norm output data_ptr, rows, logits)
        # fp32 [MAX_ROWS, E] and [SPLITS, MAX_ROWS, TERMS * E], the layer's own (``reserve``).
        self.logits_buf: Optional[torch.Tensor] = None
        self.partials_buf: Optional[torch.Tensor] = None
        # Boundary: the MegaMoE local backend that would launch the route-quant seat, the step's pad-mask
        # state when that backend's launches take it (``set_pad_source``), and the step's launch rows (the largest
        # rank's rows, armed by ``layer_scope``).
        self.backend = None
        self.pad_source = None
        self.max_rows: Optional[int] = None
        self.staged = False  # this step's seat came from the fold norm
        # o_proj of the fork in flight was asked to release the fold norm after its own wait.
        self.released = False
        # The fork in flight joins with the plain event (no fence) and its norm sums the partials after its wait.
        self.plain_join = False

    def clear_step(self) -> None:
        self.residual = None
        self.logits = None
        self.max_rows = None
        self.staged = False
        self.released = False
        self.plain_join = False


_SITE = "_m31_router_fold_site"
_STREAMS: dict = {}
# Per device: bf16 [MAX_ROWS, A + H], the fold GEMM's operand (one per device: each fork's GEMM reads it before the
# next fork on the same aux stream writes it).
_OPERAND: dict = {}
# Per device: the full join's external event (one per device for the process: every captured graph's
# record nodes refer to it, so it lives as long as they do).
_FENCES: dict = {}


def site_of(module: torch.nn.Module) -> Optional[FoldSite]:
    return getattr(module, _SITE, None)


def aux_stream(device: torch.device) -> torch.cuda.Stream:
    """The fold's own aux stream on ``device`` (created outside graph capture by ``reserve``)."""
    if device not in _STREAMS:
        _STREAMS[device] = torch.cuda.Stream(device=device)
    return _STREAMS[device]


def reserve(device: torch.device, sites: Iterable[FoldSite]) -> int:
    """Allocate the aux stream, the operand buffer and each site's partials / logits buffers once, outside any
    capture; returns the bytes."""
    aux_stream(device)
    if device not in _FENCES:
        _FENCES[device] = torch.cuda.Event(external=True)
    if device not in _OPERAND:
        _OPERAND[device] = torch.empty(
            (MAX_ROWS, A_WIDTH + HIDDEN), dtype=torch.bfloat16, device=device
        )
    total = _OPERAND[device].numel() * 2
    for site in sites:
        if site.logits_buf is None or site.logits_buf.device != device:
            site.logits_buf = torch.empty(
                (MAX_ROWS, site.num_experts), dtype=torch.float32, device=device
            )
            site.partials_buf = torch.empty(
                (site.splits, MAX_ROWS, TERMS * site.num_experts),
                dtype=torch.float32,
                device=device,
            )
        total += (site.logits_buf.numel() + site.partials_buf.numel()) * 4
    return total


def _partials(site: FoldSite, rows: int, terms: int = TERMS) -> torch.Tensor:
    # [SPLITS, rows, N] contiguous: the GEMM's batch stride is rows x N, so take the first rows x N of each split as a
    # dense block of the flat buffer.
    n = terms * site.num_experts
    return site.partials_buf.view(-1)[: site.splits * rows * n].view(site.splits, rows, n)


@contextlib.contextmanager
def layer_scope(layer: torch.nn.Module, residual: Optional[torch.Tensor], attn_metadata=None):
    """Arm ``layer``'s site with the residual its post-attention norm will add (and the step's launch rows from
    ``attn_metadata.all_rank_num_tokens``), for one forward; on exit, a fork that was not joined raises (the hang
    guard), and the step's state is cleared."""
    site = site_of(layer)
    if site is None:
        yield
        return
    site.residual = residual
    counts = getattr(attn_metadata, "all_rank_num_tokens", None)
    site.max_rows = max(counts) if counts else None
    try:
        yield
    finally:
        unjoined = site.fork is not None and not site.joined
        site.clear_step()
        if unjoined:
            raise RuntimeError(
                f"[M3.1 DEP] DEP_ROUTER_FOLD: layer {getattr(layer, 'layer_idx', '?')} left its aux fold unjoined"
            )


def _layer_forward(self, position_ids, hidden_states, attn_metadata, residual, *args, **kwargs):
    with layer_scope(self, residual, attn_metadata):
        return self._m31_router_fold_forward(
            position_ids, hidden_states, attn_metadata, residual, *args, **kwargs
        )


def fork_decline_reason(site: FoldSite, a: torch.Tensor, handoff) -> Optional[str]:
    """Why the fork declines o_proj's operands (``handoff``: its (E4M3 rows, swizzled scales) or None), or None."""
    residual = site.residual
    if residual is None:
        return "no residual armed"
    if handoff is None:
        return "o_proj's input is not the decode's published output (no MXFP8 hand-off)"
    if is_torch_compiling():
        return "torch.compile"
    rows = a.shape[0] if a.dim() == 2 else -1
    if (
        not 0 < rows <= MAX_FOLD_ROWS
        or a.shape != (rows, A_WIDTH)
        or residual.shape != (rows, HIDDEN)
    ):
        return f"operands {tuple(a.shape)} / {tuple(residual.shape)}"
    if (
        residual.dtype != torch.bfloat16
        or not residual.is_contiguous()
        or residual.data_ptr() % 16 != 0
    ):
        return "the residual is not contiguous 16-byte-aligned bf16"
    q8, sf = handoff
    if q8.shape != (rows, A_WIDTH) or q8.dtype != torch.float8_e4m3fn or not q8.is_contiguous():
        return "the hand-off is not contiguous E4M3 [rows, A]"
    if site.logits_buf is None or site.logits_buf.device != a.device or a.device not in _OPERAND:
        return "no reserved buffers"
    if not ops_built():
        return "the fold ops are not built"
    return None


def fork(
    site: FoldSite,
    a: torch.Tensor,
    handoff,
    after: Optional[torch.cuda.Event] = None,
    late_low: bool = False,
) -> bool:
    """Launch the fold operand and the fold GEMM of ``site`` on the aux stream beside what follows on the current
    stream (or, given ``after``, beside what the current stream enqueued after that event); returns whether it forked
    (the norm then joins). ``late_low``: the norm sums the partials after its own wait, so the fork joins with the
    plain event."""
    reason = fork_decline_reason(site, a, handoff)
    if reason is not None:
        _log_once("declined", reason)
        return False
    rows = a.shape[0]
    operand_op, gemm_op, _ = ops()
    residual = site.residual
    terms = fold_terms(rows)
    partials = _partials(site, rows, terms)
    folded = site.folded if terms == TERMS else site.folded[: terms * site.num_experts]
    aux = _ms.stream_for("fold", rows, _STREAMS[a.device])
    if after is None:
        aux.wait_stream(torch.cuda.current_stream(a.device))
    else:
        aux.wait_event(after)
    with torch.cuda.stream(aux):
        operand = _OPERAND[a.device][:rows]
        operand_op(handoff[0], handoff[1].view(torch.uint8), residual, operand)
        gemm_op(operand, folded, partials)
        done = fold_done_event(aux, a.device, full=not late_low)
    site.plain_join = late_low
    site.fork = (rows, residual, partials, done)
    site.fork_terms = terms
    site.joined = False
    if terms != TERMS:
        _log_once("terms taken", f"fold GEMM over {terms} of {TERMS} BF16 terms, {rows} rows")
    _log_once(
        "forked",
        f"fold GEMM beside o_proj, {rows} rows"
        + (" (o_proj enqueued first)" if after is not None else ""),
    )
    return True


def fold_done_event(
    aux: torch.cuda.Stream, device: torch.device, full: bool = True
) -> torch.cuda.Event:
    """The event the fold norm joins, recorded on ``aux`` (the fold's aux stream on ``device``) after the fold GEMM.

    The norm sums the partials before its PDL wait (``addRmsNormSm107.cu``, unless its launch sums them late), so it may
    read them only once the fold GEMM has completed. In a captured graph, a launch with programmatic stream
    serialization turns its edges from kernel nodes into programmatic edges, the joined fold GEMM's included: the norm
    could then start once the fold GEMM triggers (at its exit, or earlier for a kernel that releases its dependents),
    and its pre-wait loads are not ordered after the GEMM's stores. The full join records an external
    event on ``aux`` first: that is an event record node, and an edge from a node that is not a kernel is always a
    full edge, so the norm starts only after the whole aux branch has completed (its edge from o_proj stays
    programmatic). Every output is bitwise the same. Outside a capture the record is an ordinary event record and the
    join an ordinary wait. ``full=False`` (a fork whose norm sums the partials after its own wait) records the plain
    event only.
    """
    if full:
        fence = _FENCES.get(device)
        if fence is None:
            fence = _FENCES[device] = torch.cuda.Event(external=True)
        fence.record(aux)
    done = torch.cuda.Event()
    done.record(aux)
    return done


class DepFoldMergeMxfp8LinearMethod(_mx.DepMergeMxfp8LinearMethod):
    """o_proj's hand-off GEMM, after forking its layer's fold beside it."""

    def apply(self, module, input: torch.Tensor, bias):
        site = site_of(module)
        if site is not None and site.residual is not None and (site.fork is None or site.joined):
            pending = self.slot.pending
            handoff = None
            if (
                pending is not None
                and pending[0] == input.data_ptr()
                and pending[1] == input.shape[0]
            ):
                handoff = (pending[2], pending[3])
            rows = input.shape[0] if input.dim() == 2 else 0
            # The provider's low-M o_proj beside the fold: the o_proj-first order measured slower with it, so the fold
            # forks first.
            lowm = (
                handoff is not None
                and _provider.lowm_route(rows, *module.weight.shape, beside_fold=True) is not None
            )
            if not lowm and swaps(rows):
                # o_proj's GEMM first; the fork waits on the point before it and runs beside it.
                before = torch.cuda.Event()
                before.record(torch.cuda.current_stream(input.device))
                self.beside_fold = fork_decline_reason(site, input, handoff) is None
                self._arm_release(site, module, rows, handoff)
                try:
                    output = super().apply(module, input, bias)
                finally:
                    self.beside_fold = False
                    self.early_release = False
                fork(
                    site,
                    input,
                    handoff,
                    after=before,
                    late_low=handoff is not None and fold_plain_join_mid(site, rows),
                )
                return output
            # Whenever the fold GEMM runs beside o_proj, o_proj's GEMM is told so: the low-M route then takes only its
            # beside-the-fold bands (gemm_provider.LOWM_BESIDE_FOLD) and the next route between and past them.
            self.beside_fold = fork(
                site,
                input,
                handoff,
                late_low=handoff is not None
                and (
                    fold_late_low(site, rows, *module.weight.shape, lowm_beside=lowm)
                    or fold_plain_join_high(site, rows)
                ),
            )
            self._arm_release(site, module, rows, handoff)
            try:
                return super().apply(module, input, bias)
            finally:
                self.beside_fold = False
                self.early_release = False
        return super().apply(module, input, bias)

    def _arm_release(self, site: FoldSite, module, rows: int, handoff) -> None:
        """o_proj beside the fold may release the fold norm after its own wait where that norm reads the partials
        after its wait: the prestaged kernel at the provider's late-sum rows, the pre-wait kernel behind a fork joined
        with the plain event; the norm then checks its form (``_norm_pdl``)."""
        self.early_release = (
            self.beside_fold
            and handoff is not None
            and (
                _provider.mid_early_release(rows, *module.weight.shape)
                or (site.plain_join and _provider.prewait_early_release(rows, *module.weight.shape))
            )
        )
        site.released = self.early_release


def _route_takes_late_low() -> bool:
    """Whether the route norm op takes the per-launch ``fold_late_low`` argument (a build without it serves no rows)."""
    if not _LATE_LOW_ARG:
        op = route_op()
        try:
            names = {a.name for a in op.default._schema.arguments}
        except AttributeError:
            names = set()
        _LATE_LOW_ARG.append("fold_late_low" in names)
    return _LATE_LOW_ARG[0]


def _plain_join_backend(site: FoldSite) -> bool:
    """Whether the norm of a fork at ``site`` takes the route launch without the emit, with the per-launch late sum."""
    backend = site.backend
    return (
        backend is not None
        and emit_min_bucket(getattr(backend, "ep_size", 0)) is None
        and route_op() is not None
        and _route_takes_late_low()
    )


def fold_late_low(site: FoldSite, rows: int, n: int, k: int, lowm_beside: bool) -> bool:
    """For the fork about to be enqueued at 1..16 rows: o_proj releases the norm early at these rows
    (``gemm_provider.fold_late_low``) and the norm will take the route launch, which sums the partials after its wait
    when asked to."""
    return _plain_join_backend(site) and _provider.fold_late_low(rows, n, k, lowm_beside)


def fold_plain_join_high(site: FoldSite, rows: int) -> bool:
    """For the fork about to be enqueued at PLAIN_JOIN_HIGH_ROWS: the norm will take the route launch and is asked for
    the late sum per launch."""
    return _plain_join_backend(site) and PLAIN_JOIN_HIGH_ROWS[0] <= rows <= PLAIN_JOIN_HIGH_ROWS[1]


def fold_plain_join_mid(site: FoldSite, rows: int) -> bool:
    """For the fork about to be enqueued at the provider's late-sum rows (24..32): the norm will take the route launch,
    which sums the partials after its wait there."""
    return _plain_join_backend(site) and _provider.fold_late_rows(rows)


def _late_route(site: FoldSite, stage: Optional["BoundaryStage"], rows: int) -> bool:
    """Whether the fold norm's launch is the route launch without the emit that sums the partials after its wait (the
    provider's late-sum rows, or a fork joined with the plain event)."""
    return (
        stage is not None
        and stage.emit_args is None
        and (_provider.fold_late_rows(rows) or site.plain_join)
    )


def _norm_pdl(site: FoldSite, stage: Optional["BoundaryStage"], rows: int) -> bool:
    """The fold norm's PDL flag. Behind an o_proj that released it early, or behind a fork joined with the plain event,
    only the route launch that sums the fold partials after its wait (``_late_route``) keeps PDL; any other form
    launches without PDL, so it starts after the fold GEMM and o_proj complete."""
    pdl = get_env_enable_pdl()
    if pdl and (site.released or site.plain_join) and not _late_route(site, stage, rows):
        _log_once("early release", f"the fold norm launches without PDL behind it, {rows} rows")
        return False
    return pdl


def _join(site: FoldSite) -> None:
    torch.cuda.current_stream(site.fork[2].device).wait_event(site.fork[3])
    site.joined = True


def _norm_forward(
    self: RMSNorm,
    hidden_states: torch.Tensor,
    residual=RMSNorm._ARGUMENT_NOT_SPECIFIED_SENTINEL,
    *,
    return_norm_out: bool = False,
):
    """``router_operand``'s norm, or at a forked step the fold norm: join the aux stream, then the add + RMSNorm that
    also writes the logits."""
    site = site_of(self)
    if site is None or site.fork is None or site.joined:
        return _ro._norm_forward(self, hidden_states, residual, return_norm_out=return_norm_out)
    _join(site)  # always, so nothing on the aux stream can run beside the MoE
    rows, fork_residual, partials, _ = site.fork
    if (
        not isinstance(residual, torch.Tensor)
        or residual is not fork_residual
        or return_norm_out
        or self.nvfp4_scale is not None
        or hidden_states.shape != (rows, HIDDEN)
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or hidden_states.data_ptr() % 16 != 0
    ):
        _log_once("not taken", "the norm call is not the forked step's")
        return _ro._norm_forward(self, hidden_states, residual, return_norm_out=return_norm_out)
    logits = site.logits_buf[:rows]
    handoff = _shared.gate_up_handoff(self, hidden_states)
    q, sf = (None, None) if handoff is None else handoff
    stage = boundary_stage(site, hidden_states, logits)
    pdl = _norm_pdl(site, stage, rows)
    # Behind a plain join the route launch is asked for the late sum per launch.
    late_low = site.plain_join and _late_route(site, stage, rows)
    site.released = False
    site.plain_join = False
    if stage is None:
        ops()[2](
            hidden_states,
            residual,
            self.weight,
            self.variance_epsilon,
            q,
            sf,
            partials,
            logits,
            site.fork_terms,
            pdl,
        )
    else:
        args = (
            hidden_states,
            residual,
            self.weight,
            self.variance_epsilon,
            q,
            sf,
            partials,
            logits,
            site.fork_terms,
            *stage.op_args,
        )
        if stage.emit_args is None:
            route_op()(*args, pdl, **({"fold_late_low": True} if late_low else {}))
        else:
            emit_op()(*args, *stage.emit_args, pdl)
        stage.seat(site, hidden_states, logits)
        _log_once(
            "boundary taken",
            f"fold norm + route-quant + stage, {rows} rows, bucket {stage.launch_max_t}"
            + (", pad mask" if stage.pad_mask is not None else ""),
        )
        if stage.emit_args is not None:
            _log_once(
                "emit taken",
                f"the fold norm runs the token communication's sends, {rows} rows, bucket {stage.launch_max_t}",
            )
    if handoff is not None:
        _shared.publish_gate_up(hidden_states, handoff)
    site.logits = (hidden_states.data_ptr(), rows, logits)
    _log_once(
        "taken", f"fold norm + logits, {rows} rows" + (", shared MXFP8 hand-off" if handoff else "")
    )
    return hidden_states, residual


class BoundaryStage:
    """Boundary: the stage of one step's route-quant seat in the backend's bucket buffers, written by the
    fold norm (``op_args``: the route op's arguments after ``terms``) and handed to the backend (``seat``)."""

    def __init__(
        self,
        backend,
        bufs,
        weights: torch.Tensor,
        launch_max_t: int,
        rows: int,
        op_args: tuple,
        emit_args: Optional[tuple] = None,
    ):
        self.backend = backend
        self.bufs = bufs
        self.weights = weights  # [bucket rows, top_k] fp32 view of the bucket's weights
        self.launch_max_t = launch_max_t
        self.rows = rows
        self.op_args = op_args
        # The emit op's arguments after the stage (peer offsets, geometry), or None.
        self.emit_args = emit_args

    @property
    def pad_mask(self) -> Optional[torch.Tensor]:
        return self.op_args[2]

    def seat(self, site: "FoldSite", x: torch.Tensor, logits: torch.Tensor) -> None:
        """Hand the backend the stage as the seat of ``try_fused_route_quant(x, logits)``."""
        backend = self.backend
        result = backend._staged_route_quant(self.bufs, self.weights, self.launch_max_t, self.rows)
        backend._prestaged_route_quant = (_route_quant_key(x, logits), result)
        if self.emit_args is not None:
            backend.note_norm_emit(
                self.bufs.topk_idx_local, self.rows, self.launch_max_t, self.bufs.shared_workspace
            )
        site.staged = True


_PAD_TAKEN = "_m31_router_boundary_pad_hooked"


def _pad_taken_hook(site: FoldSite, backend):
    """After the pad-mask hand-over: a step whose seat the fold norm staged (with the mask) leaves the backend none."""

    def hook(module, args):
        if site.staged:
            backend.set_pad_mask(None)

    return hook


def set_pad_source(layers: Iterable[torch.nn.Module], state) -> int:
    """Route with ``state.mask`` (the step's pad mask, ``pad_mask.PadMask``) on each fold site
    whose MoE launch takes it (a ``pad_mask.install``-hooked layer), as the seat would, and hook the MoE after that
    hand-over so a staged step's launch takes no mask (the stage has it); call after ``pad_mask.install``. Returns how
    many sites route with the mask."""
    count = 0
    for layer in layers:
        site = site_of(layer)
        experts = getattr(getattr(layer, "block_sparse_moe", None), "experts", None)
        if site is None:
            continue
        hooked = getattr(experts, "_m31_pad_mask_hooked", False)
        site.pad_source = state if hooked else None
        if hooked and site.backend is not None and not getattr(experts, _PAD_TAKEN, False):
            experts.register_forward_pre_hook(_pad_taken_hook(site, site.backend))
            setattr(experts, _PAD_TAKEN, True)
        count += site.pad_source is not None
    return count


def boundary_decline_reason(site: FoldSite, x: torch.Tensor, logits: torch.Tensor):
    """(reason, launch rows): why the fold norm does not stage the seat of ``x`` / ``logits`` at this step (None when
    it does: the layer's backend would launch the seat into the bucket of the step's launch rows)."""
    backend = site.backend
    if backend is None:
        return "no MegaMoE local backend", None
    if route_op() is None:
        return "the route op is not built", None
    if site.max_rows is None:
        return "no step rows armed", None
    hint = backend._active_launch_max_tokens
    backend._active_launch_max_tokens = site.max_rows
    try:
        reason = backend._route_quant_decline_reason(x, logits)
        if reason is not None:
            return f"the backend declines the seat: {reason}", None
        launch_max_t = backend._select_launch_max_tokens(site.max_rows)
        # A backend whose token communication routes and quantizes itself launches no seat.
        rq_fold = getattr(backend, "_rq_fold_decline_reason", None)
        if rq_fold is not None and rq_fold(x, logits, launch_max_t) is None:
            return "the token communication routes and quantizes (route-quant fold)", None
        return None, launch_max_t
    finally:
        backend._active_launch_max_tokens = hint


def boundary_stage(
    site: FoldSite, x: torch.Tensor, logits: torch.Tensor
) -> Optional[BoundaryStage]:
    """The seat stage the fold norm writes for ``x`` / ``logits`` at this step, or None (the backend stages itself;
    the reason is logged once)."""
    reason, launch_max_t = boundary_decline_reason(site, x, logits)
    if reason is not None:
        _log_once("boundary declined", reason)
        return None
    backend = site.backend
    rows, hidden = x.shape
    impl = backend.routing_method.routing_impl
    top_k = int(impl.top_k)
    bufs = backend._acquire_buffers(
        top_k=top_k,
        hidden=hidden,
        device=x.device,
        output_dtype=x.dtype,
        launch_max_T=launch_max_t,
    )
    act, act_sf, ids = bufs.activation, bufs.activation_sf, bufs.topk_idx_local
    weights = bufs.topk_weights[:, :top_k]
    if not (
        act.dim() == 2
        and act.element_size() == 1
        and act.shape[1] == hidden // 2
        and act.stride(1) == 1
        and act.stride(0) % 4 == 0
        and act.data_ptr() % 4 == 0
        and act_sf.dim() == 2
        and act_sf.element_size() == 1
        and act_sf.shape[1] == hidden // 16
        and act_sf.stride(1) == 1
        and min(act.shape[0], act_sf.shape[0], ids.shape[0], weights.shape[0]) >= rows
        and ids.dtype == torch.int32
        and ids.stride(1) == 1
        and weights.dtype == torch.float32
        and weights.stride(1) == 1
    ):
        _log_once("boundary declined", "the bucket's stage buffers do not fit the route op")
        return None
    pad = site.pad_source.mask if site.pad_source is not None else None
    if pad is not None and pad.numel() != rows:
        pad = None
    op_args = (
        backend.routing_method.e_score_correction_bias,
        backend.fc31_input_scale,
        pad,
        top_k,
        float(impl.routed_scaling_factor),
        ids,
        weights,
        act,
        act_sf,
    )
    emit_args = None
    min_bucket = emit_min_bucket(getattr(backend, "ep_size", 0))
    if min_bucket is not None:
        if rows < 1:
            # A launch with no rows writes nothing, so it cannot stand in for the token communication's sends.
            _log_once("emit declined", "no rows")
        elif launch_max_t < min_bucket:
            _log_once("emit declined", f"bucket {launch_max_t} is below {min_bucket}")
        elif emit_op() is None:
            _log_once("emit declined", "the emit op is not built")
        elif not hasattr(backend, "norm_emit_args"):
            _log_once("emit declined", "the backend takes no emitted stage")
        else:
            reason, emit_args = backend.norm_emit_args(
                bufs, launch_max_t, top_k, int(logits.shape[1])
            )
            if reason is not None:
                _log_once("emit declined", reason)
    return BoundaryStage(backend, bufs, weights, launch_max_t, rows, op_args, emit_args)


def _gate_forward(self: MiniMaxM3Gate, hidden_states: torch.Tensor) -> torch.Tensor:
    """The fold norm's logits when ``hidden_states`` is its output, else ``router_operand``'s gate."""
    site = site_of(self)
    published = site.logits if site is not None else None
    if site is not None:
        site.logits = None
    if (
        published is not None
        and hidden_states.dim() == 2
        and published[0] == hidden_states.data_ptr()
        and published[1] == hidden_states.shape[0]
    ):
        return published[2]
    return _ro._gate_forward(self, hidden_states)


def _wrapped(module: Optional[torch.nn.Module], forward) -> bool:
    return (
        module is not None and getattr(module.__dict__.get("forward"), "__func__", None) is forward
    )


def site_decline_reason(layer: torch.nn.Module) -> Optional[str]:
    """Why ``layer`` keeps the stock router, or None if its router may fold."""
    if not _ro.is_site(layer):
        return "the post-attention norm and gate are not DEP_ROUTER_OPERAND's"
    attn = getattr(layer, "self_attn", None)
    o_proj = getattr(attn, "o_proj", None)
    method = getattr(o_proj, "quant_method", None)
    if type(method) is not _mx.DepMergeMxfp8LinearMethod:
        return f"o_proj's quant method is {type(method).__name__}, not the decode hand-off's"
    if (
        tuple(o_proj.weight.shape) != (HIDDEN, A_WIDTH)
        or o_proj.weight.dtype != torch.float8_e4m3fn
    ):
        return f"o_proj weight {tuple(o_proj.weight.shape)} {o_proj.weight.dtype}"
    gate = layer.block_sparse_moe.gate
    if gate.weight.dtype != torch.float32 or gate.weight.shape[1] != HIDDEN:
        return "the gate weight is not fp32 [E, 6144]"
    if layer.pre_feed_forward_fusion:
        return "the post-attention norm is fused with an AllReduce"
    if "forward" in layer.__dict__:
        return "the layer's forward is already replaced"
    return None


def install(layers: Iterable[torch.nn.Module], side_engaged: bool) -> int:
    """Fold the router of each MoE layer ``site_decline_reason`` admits (its folded weight built here, in fp64);
    returns how many layers fold, including any an earlier call installed (0 without the ops or without the
    DEP_SE_SIDE placement ``side_engaged``). Logs each distinct decline once."""
    if not side_engaged:
        _log_once("not installed", NOT_SIDE)
        return 0
    if not ops_built():
        _log_once("not installed", "the fold ops are not built")
        return 0
    count = 0
    for layer in layers:
        if site_of(layer) is not None:
            count += 1
            continue
        if getattr(layer, "block_sparse_moe", None) is None:
            continue
        reason = site_decline_reason(layer)
        if reason is not None:
            _log_once("not installed", reason)
            continue
        attn, moe, norm = layer.self_attn, layer.block_sparse_moe, layer.post_attention_layernorm
        folded = _family.fold_router_weight(
            moe.gate.weight.data,
            norm.weight.data,
            attn.o_proj.weight.data,
            attn.o_proj.weight_scale.data,
        )
        site = FoldSite(folded, moe.gate.weight.shape[0])
        backend = getattr(getattr(moe, "experts", None), "backend", None)
        if hasattr(backend, "_route_quant_decline_reason"):
            site.backend = backend
            if hasattr(backend, "set_norm_emit_min_bucket"):
                # The backend keeps the epoch tail off where this norm may send (its launches there share one tail).
                backend.set_norm_emit_min_bucket(
                    emit_min_bucket(getattr(backend, "ep_size", 0))
                    if emit_op() is not None
                    else None
                )
        for module in (layer, attn.o_proj, norm, moe.gate):
            setattr(module, _SITE, site)
        attn.o_proj.quant_method.__class__ = DepFoldMergeMxfp8LinearMethod
        norm.forward = types.MethodType(_norm_forward, norm)
        moe.gate.forward = types.MethodType(_gate_forward, moe.gate)
        layer._m31_router_fold_forward = layer.forward
        layer.forward = types.MethodType(_layer_forward, layer)
        count += 1
    return count


def sites(layers: Iterable[torch.nn.Module]) -> List[FoldSite]:
    return [site for site in (site_of(layer) for layer in layers) if site is not None]


def engagement(count: int) -> str:
    """The rank's one-line engagement text."""
    if count:
        return f"router folded beside o_proj on {count} MoE layers"
    declines = sorted(detail for outcome, detail in _LOGGED if outcome == "not installed")
    return "not installed: " + (declines[0] if declines else "no MoE layer")


def order_engagement(count: int) -> str:
    """The rank's one-line fork order / join / terms text (``count``: the fold sites)."""
    if not count:
        return "off (no fold site)"
    return (
        f"o_proj enqueued before the fork at {SWAP_MIN_ROWS}..{SWAP_MAX_ROWS} rows; DEP_ROUTER_FOLD_TERMS "
        f"{terms_engagement()}; the fold norm joins the aux branch with a full edge unless it sums the partials "
        "after its own wait"
    )


def terms_engagement() -> str:
    """The rank's DEP_ROUTER_FOLD_TERMS text."""
    return (
        f"fold GEMM over {FOLD_TERMS} of {TERMS} BF16 terms at {TERMS_MIN_ROWS}..{TERMS_MAX_ROWS} rows "
        f"(all {TERMS} elsewhere)"
    )


def boundary_engagement(count: int, pad_sites: int = 0) -> str:
    """The rank's one-line boundary text (``count``: the fold sites, ``pad_sites``: those routing with the step's pad
    mask)."""
    if route_op() is None:
        return "off (the route op is not built: the fold keeps the route-quant seat)"
    if not count:
        return "off (no fold site)"
    return (
        f"route-quant + NVFP4 stage in the fold norm on {count} MoE layers ({pad_sites} with the pad mask); "
        "a step whose backend would not launch the seat keeps it"
    )


def emit_ep_size(layers: Iterable[torch.nn.Module]) -> int:
    """The expert-parallel size every fold site's backend runs at, or 0 (none, or mixed sizes)."""
    sizes = {getattr(site.backend, "ep_size", 0) for site in sites(layers)}
    return sizes.pop() if len(sizes) == 1 else 0


def emit_engagement(count: int, ep_size: int = 0) -> str:
    """The rank's one-line DEP_ROUTER_EMIT text (``count``: the fold sites; ``ep_size``: their backends' size)."""
    min_bucket = emit_min_bucket(ep_size)
    if min_bucket is None:
        return f"off (the token communication sends itself at {ep_size} ranks; the emit runs at {EMIT_EP8_EP})"
    if emit_op() is None or route_op() is None:
        return "off (the emit op is not built: the token communication sends)"
    if not count:
        return "off (no fold site)"
    return (
        f"the boundary norm runs the token communication's sends on {count} MoE layers where the launch runs the "
        f"fenceless exchange, from bucket {min_bucket} (a bucket's first launch sends itself)"
    )
