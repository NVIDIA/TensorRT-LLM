# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_SE_SIDE: at 8-, 16- or 32-way expert parallelism (``EP_SIZES``) on a 212-SM device, the MegaMoE launches of
every bucket up to 128 rows per rank run the shared expert beside the routed launch on a 28-SM green-context side
stream, instead of after it (vLLM's VLLM_MEGA_MOE_SHARED_SIDE layout).

The routed generation-phase kernel launches 184 CTAs, so 28 SMs sit idle under it. The side stream holds exactly those
28 (``ops.green_partition``: a 184-SM main part, coscheduled in 4s, and the remainder, %smid-probed disjoint), so the
shared expert can never take an SM the persistent routed grid needs: its 184 CTAs always fit beside it. The routed
chain (router, route-quant, MegaMoE) keeps the main stream and its PDL chain. The shared expert forks after the
post-attention norm (its MXFP8 hand-off is published by then) and joins before the tail's add, as the co-run band's
aux-stream path does (``tail._routed_and_shared``).

The backends take the co-run band ``corun_band()`` (``corun_band.install``), so those buckets run the shared expert
beside the launch everywhere: the fenceless top-k exchange and the token-comm PDL are off there, on every rank, as for
any co-running bucket. On the side stream the shared expert's hand-off GEMMs take the 2-CTA-cluster entries of the
pinned table up to 64 rows (DEP_SHARED_PIN's own 4-CTA gate_up tactic cannot launch on 28 SMs) and DEP_GEMM_PROVIDER's
cuBLASLt at 65..128 rows. Every one of those is the default tactic bit for bit, so the outputs are the serial path's.

The bands, from two all-ranks agreements in ``install``:

* the side band (``SIDE_BAND``, 65..128 rows), the first agreement. Alone, a rank below the pinned table's 33 rows
  runs its shared expert serially on the main stream and the buckets above 32 up to 64 rows keep DEP_CORUN_BAND's
  plain aux stream;
* the low band (``LOW_BAND``, 1..32 rows) and the mid band (``MID_BAND``, 33..64 rows), the second agreement
  (``pin_decline_reason``: every MoE layer's shared GEMMs on DEP_SHARED_PIN's hand-offs, the pinned table on). Then
  every bucket up to 128 rows takes the side stream, the co-run band widens to ``LOW_CORUN_BAND``, and a rank of any
  row count takes it too: below 33 rows the shared GEMMs take the pinned table's bucket-64 entries
  (``side_pin_min_rows``), bit for bit FlashInfer's own low-M path at 1..32 rows on both shared-expert shapes.

Measured: single-GPU MB (the shared chain behind a 184-CTA HBM-streaming stand-in for the routed launch, cold weights,
CUDA graph), side minus serial at 88 / 128 rows -7.9 / -8.1 us a layer, and at 8..32 rows -10.1 / -5.9 / +2.2 us a
layer beside a 44 / 30 / 16 us routed launch; one node (4 ranks, the real MegaMoE-local generation kernel with the
EP8 per-rank load, CUDA graph, max over ranks), us a layer at 8 / 32 / 64 / 128 rows: route-beside-shared serial
69.4 / 71.0 / 72.2 / 77.1, side 68.2 / 68.9 / 69.6 / 74.6. EP16 / EP32 (4 ranks emulating 8 / 4 routed experts a
rank, 24..128 rows): side minus the serial placement -4.1..-5.8 / -3.2..-5.0 us a layer. Every output is bitwise the
serial path's.

Two more agreements need the MegaMoE backend's launch-shape and exchange hooks (``set_low_band_launch``,
``allow_fenceless_exchange_beside_shared``); a backend without them declines both on every rank:

* the wide side stream (32-way expert parallelism, ``WIDE_EP_SIZES``, after the low and mid bands): the buckets up to
  ``WIDE_MAX_BUCKET`` rows run the shared expert on ``WIDE_SIDE_SMS`` SMs of a second green partition, and the routed
  launch of those buckets caps at ``WIDE_LAUNCH`` (main clusters, token-comm pushers) so its grid fits the other SMs.
  With 4 local experts the routed launch takes about 25 us, and on 28 SMs the shared expert (56.6 MB of MXFP8 weights)
  ends about 5 us after it at 8..16 rows: the shared expert is then the MoE block's critical path. One-node MB (4
  ranks, the generation kernel built with 4 local experts, router logits handed in, CUDA graph, max over ranks; us a
  layer at 8 / 16 / 24 / 32 rows): 28 side SMs 35.54 / 35.67 / 35.67 / 35.78, 48: 31.16 / 32.66 / 33.41 / 34.43.
  At 32 ranks, 40 side SMs against 48 (the routed launch 43 clusters instead of 41): +0.59 / -0.16 / -0.63 / -0.33 us
  a layer, about -26 us a decode step on the served row mix; the shared GEMMs keep their entries (two waves on 40 SMs).
  Outputs bitwise the 28-SM side stream's on all 32 ranks, eager and graph: a partition or a launch shape moves CTAs,
  not arithmetic;
* the fenceless top-k exchange in the co-run band (``fenceless_requested``: every MoE backend at exactly 8-way, or all
  at 32-way or more), after the low and mid bands: no co-run bucket is left on the plain aux stream, so the persistent
  184-CTA grid always finds its SMs beside the side work and the exchange can drop its system fence. One-node MB at the
  EP8 per-rank load, us a layer at 8 / 32 / 64 / 128 rows: side 68.2 / 68.9 / 69.6 / 74.6, side + fenceless 66.2 /
  66.7 / 67.6 / 71.8; at 32 ranks (24 / 64 / 80 rows) -1.7 / -2.3 / -4.4 against the fenced side stream. Bitwise
  (the fence changes no arithmetic); the EP8 decode start-up and mixed-load waves run clean on 2 nodes and graph-replay
  soaks clean at 32 ranks. 16-way expert parallelism keeps the exchange fenced (not soaked).

The install is all or nothing across ranks: every rank must split its device (184 / 28, disjoint) and serve every MoE
layer through the tail's MoE forward, else no rank engages (the co-run band changes a cross-rank kernel protocol).
Built in ``cache_derived_state``, before any capture.
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
from typing import Callable, Iterable, Iterator, Optional, Tuple

import torch

from tensorrt_llm.logger import logger

#: The SMs the routed generation-phase kernel's grid needs (184 CTAs, one per SM) and the device's SM count.
MAIN_SMS = 184
NUM_SMS = 212
#: The expert-parallel sizes whose MegaMoE backends take the side stream (DEP8 / DEP16 / DEP32).
EP_SIZES = (8, 16, 32)
#: Launch buckets (rows per rank) above LO up to HI that take the side stream.
SIDE_BAND = (64, 128)
#: The co-run band the backends take where the side engages: DEP_CORUN_BAND's 32..64 plus the side band.
CORUN_BAND = (32, 128)
#: A rank's own rows below this run the shared expert serially inside the side band (the pinned table's floor).
MIN_SIDE_ROWS = 33
#: The pinned-table overrides on the side stream: none, so the shared expert's GEMMs keep the table's 2-CTA entries.
SIDE_PIN_OVERRIDES: dict = {}
#: The low band: buckets (rows per rank) above LO up to HI that also take the side stream.
LOW_BAND = (0, 32)
#: The co-run band with the low band: every bucket up to the side band's top.
LOW_CORUN_BAND = (0, 128)
#: With the low band, a rank's own rows from this up take the side stream (the pinned table's floor on it).
SIDE_LOW_MIN_ROWS = 1
#: The mid band: buckets (rows per rank) above LO up to HI that take the side stream instead of the aux stream.
MID_BAND = (32, 64)
#: The wide side stream: the expert-parallel sizes that take it, its side SMs (MB sweep of 28..72: 40 best at 32
#: ranks), the routed launch of its buckets (main 4-CTA clusters filling the other SMs, the default 27 pushers) and
#: the top bucket it takes (the low band's).
WIDE_EP_SIZES = (32,)
WIDE_SIDE_SMS = 40
WIDE_LAUNCH = ((NUM_SMS - WIDE_SIDE_SMS) // 4, 27)
WIDE_MAX_BUCKET = LOW_BAND[1]
#: The fenceless exchange beside the side stream: every MoE backend at exactly this size, or all at this size or more.
FENCELESS_EP = 8
FENCELESS_MIN_EP = 32

#: ``placement`` result for a step whose shared expert runs serially inside the side band.
SERIAL = "serial"

_ON_SIDE: ContextVar[bool] = ContextVar("dep_se_side_on_side", default=False)
_LOGGED: set = set()
#: Whether the low and mid bands, the wide side stream and the fenceless exchange engaged in this process (set by
#: ``install``, on every rank alike).
_LOW_MID: list = [False]
_WIDE: list = [False]
_FENCELESS: list = [False]


def _log_once(outcome: str, detail: str) -> None:
    if (outcome, detail) not in _LOGGED:
        _LOGGED.add((outcome, detail))
        logger.info(f"[M3.1 DEP] DEP_SE_SIDE {outcome}: {detail}")


def on_side() -> bool:
    """Whether the calls made now run on the side stream (shared_mxfp8 reads it to pick side-safe tactics)."""
    return _ON_SIDE.get()


def corun_band() -> Tuple[int, int]:
    """The co-run band the backends take where the side stream engages: ``LOW_CORUN_BAND`` with the low and mid
    bands, else ``CORUN_BAND``."""
    return LOW_CORUN_BAND if _LOW_MID[0] else CORUN_BAND


def side_pin_min_rows() -> Optional[int]:
    """The pinned table's row floor for the shared GEMMs on the side stream (``engaged_for``'s ``min_rows``)."""
    return SIDE_LOW_MIN_ROWS if _LOW_MID[0] else None


@contextlib.contextmanager
def side_calls() -> Iterator[None]:
    token = _ON_SIDE.set(True)
    try:
        yield
    finally:
        _ON_SIDE.reset(token)


def _moe_backend(layer: torch.nn.Module):
    moe = getattr(layer, "block_sparse_moe", None)
    experts = getattr(moe, "experts", None)
    return moe, getattr(experts, "backend", experts)


def layer_decline_reason(
    layer: torch.nn.Module, serves: Callable[[torch.nn.Module], bool]
) -> Optional[str]:
    """Why a decoder layer's MoE block cannot take the side stream, or None. A layer without a MoE block is not one."""
    from tensorrt_llm._torch.moe.fused_moe.mega_moe import TrtllmCutedslMegaMoeNvfp4Impl

    from ..kernels.megamoe.fork.mega_moe_cute_dsl import MegaMoeForkNvfp4Impl

    moe, backend = _moe_backend(layer)
    if moe is None:
        return None
    if getattr(moe, "shared_experts", None) is None:
        return "the MoE block has no shared expert"
    if (
        not isinstance(backend, (MegaMoeForkNvfp4Impl, TrtllmCutedslMegaMoeNvfp4Impl))
        or backend.ep_size not in EP_SIZES
    ):
        sizes = " / ".join(str(size) for size in EP_SIZES)
        return f"the MoE backend is not a {sizes}-way MegaMoE (ep_size {getattr(backend, 'ep_size', None)})"
    if not serves(moe):
        return "the MoE forward is not DEP_TAIL's (the stock forward would co-run on the plain aux stream)"
    if not hasattr(backend, "shared_corun_band") or not hasattr(backend, "_lever_environ"):
        return "the MoE backend has no shared-expert co-run band on this runtime"
    from ..kernels.megamoe.fork import megamoe_local_plan as plan

    if (
        plan.SHARED_CORUN_BAND_ENV in backend._lever_environ
        or backend.shared_corun_band() is not None
    ):
        return "the backend was built with an explicit co-run band"
    if backend._lever_environ.get(plan.SHARED_CORUN_BAND_DISABLE_ENV) == "1":
        return f"the backend was built with {plan.SHARED_CORUN_BAND_DISABLE_ENV}=1"
    return None


def local_decline_reason(
    layers: Iterable[torch.nn.Module], serves: Callable[[torch.nn.Module], bool], device: int
) -> Tuple[Optional[str], Optional[object]]:
    """This rank's reason not to engage (or None) and, where it can, its device's partition."""
    moes = 0
    for layer in layers:
        reason = layer_decline_reason(layer, serves)
        if reason is not None:
            return reason, None
        moes += getattr(layer, "block_sparse_moe", None) is not None
    if moes == 0:
        return "no MoE layers", None
    from ..ops import green_partition

    try:
        part = green_partition.get(device, MAIN_SMS)
    except Exception as err:  # noqa: BLE001 - any driver refusal declines the item, on every rank
        return f"the green partition failed: {type(err).__name__}: {err}", None
    if part.num_sms != NUM_SMS:
        return (
            f"a {part.num_sms}-SM device (the routed grid's 184 / 28 split is for {NUM_SMS})",
            None,
        )
    if (
        not part.disjoint
        or len(part.main_sms) != MAIN_SMS
        or len(part.side_sms) != NUM_SMS - MAIN_SMS
    ):
        return f"the green partition is {part.describe()}", None
    return None, part


def pin_decline_reason(layers: Iterable[torch.nn.Module]) -> Optional[str]:
    """Why the low and mid bands cannot engage on this rank, or None: the pinned table off, or a MoE layer whose
    shared GEMMs do not reach the table on the side stream (DEP_SHARED_PIN's hand-offs)."""
    from ..ops.gemm import mxfp8_cute_pinned_tactics as pin
    from . import shared_mxfp8

    if not pin.ENABLED:
        return "the pinned CuTe DSL table is off"
    pinned = shared_mxfp8._DepSharedPinnedMxfp8LinearMethod
    for layer in layers:
        moe = getattr(layer, "block_sparse_moe", None)
        if moe is None:
            continue
        shared = getattr(moe, "shared_experts", None)
        for name in ("gate_up_proj", "down_proj"):
            method = getattr(getattr(shared, name, None), "quant_method", None)
            if not isinstance(method, pinned):
                return (
                    f"a shared {name} is not on DEP_SHARED_PIN's hand-off ({type(method).__name__})"
                )
    return None


def wide_decline_reason(
    layers: Iterable[torch.nn.Module], device: int
) -> Tuple[Optional[str], Optional[object]]:
    """Why the wide side stream cannot engage on this rank (or None) and, where it can, its partition: a MoE backend
    without a low-band launch shape, or the wider partition."""
    for layer in layers:
        moe, backend = _moe_backend(layer)
        if moe is not None and not hasattr(backend, "set_low_band_launch"):
            return f"a MoE backend without a low-band launch shape ({type(backend).__name__})", None
    from ..ops import green_partition

    main_sms = NUM_SMS - WIDE_SIDE_SMS
    try:
        part = green_partition.get(device, main_sms)
    except Exception as err:  # noqa: BLE001 - any driver refusal declines the item, on every rank
        return f"the wide green partition failed: {type(err).__name__}: {err}", None
    if not part.disjoint or len(part.main_sms) != main_sms or len(part.side_sms) != WIDE_SIDE_SMS:
        return f"the wide green partition is {part.describe()}", None
    return None, part


def _ep_sizes(layers: Iterable[torch.nn.Module]) -> set:
    return {
        getattr(backend, "ep_size", 0)
        for moe, backend in map(_moe_backend, layers)
        if moe is not None
    }


def wide_requested(layers: Iterable[torch.nn.Module]) -> bool:
    """Whether the wide side stream is asked for: every MoE backend at a size of ``WIDE_EP_SIZES`` (the same on every
    rank)."""
    sizes = _ep_sizes(layers)
    return bool(sizes) and sizes <= set(WIDE_EP_SIZES)


def fenceless_requested(layers: Iterable[torch.nn.Module]) -> bool:
    """Whether the fenceless exchange is asked for: every MoE backend at exactly ``FENCELESS_EP``-way expert
    parallelism, or all at ``FENCELESS_MIN_EP``-way or more (the same on every rank)."""
    sizes = _ep_sizes(layers)
    return bool(sizes) and (sizes == {FENCELESS_EP} or min(sizes) >= FENCELESS_MIN_EP)


def fenceless_decline_reason(layers: Iterable[torch.nn.Module]) -> Optional[str]:
    """Why this rank cannot run the fenceless exchange in the co-run band, or None: the low and mid bands not engaged
    (a co-run bucket would stay on the plain aux stream), or a MoE backend without the exchange hook."""
    if not _LOW_MID[0]:
        return "the low and mid bands are not engaged"
    for layer in layers:
        moe, backend = _moe_backend(layer)
        if moe is not None and not hasattr(backend, "allow_fenceless_exchange_beside_shared"):
            return f"a MoE backend without the fenceless exchange ({type(backend).__name__})"
    return None


def _all_ranks(ok: bool) -> bool:
    from tensorrt_llm._utils import mpi_allgather

    return all(bool(x) for x in mpi_allgather(bool(ok)))


def install(
    layers: Iterable[torch.nn.Module],
    serves: Callable[[torch.nn.Module], bool],
    device: Optional[int] = None,
    all_ranks: Callable[[bool], bool] = _all_ranks,
) -> Tuple[int, Optional[str], Optional[object]]:
    """Give every MoE block the side stream where every rank can: returns (MoE blocks, the decline reason or None,
    the partition or None). A collective: every rank of the model calls it once, before any capture."""
    layers = list(layers)
    device = torch.cuda.current_device() if device is None else device
    _LOW_MID[0] = _WIDE[0] = _FENCELESS[0] = False
    reason, part = local_decline_reason(layers, serves, device)
    # A declining rank still joins the agreement (contributing False) so the others cannot hang.
    if not all_ranks(reason is None):
        return 0, reason or "another rank declined", None
    # The low and mid bands: one more agreement, reached by every rank alike (the first one agreed).
    pin_reason = pin_decline_reason(layers)
    _LOW_MID[0] = all_ranks(pin_reason is None)
    # The wide side stream and the fenceless exchange: one more agreement each where every rank asks for it alike
    # (the low and mid bands and the backends' expert-parallel sizes are the same on every rank).
    wide_part = None
    if _LOW_MID[0] and wide_requested(layers):
        wide_reason, wide_part = wide_decline_reason(layers, device)
        _WIDE[0] = all_ranks(wide_reason is None)
        if not _WIDE[0]:
            _log_once(
                "wide side stream", f"not installed: {wide_reason or 'another rank declined'}"
            )
    if fenceless_requested(layers):
        fl_reason = fenceless_decline_reason(layers)
        _FENCELESS[0] = all_ranks(fl_reason is None)
        if not _FENCELESS[0]:
            _log_once("fenceless", f"not installed: {fl_reason or 'another rank declined'}")
    count = 0
    for layer in layers:
        moe, backend = _moe_backend(layer)
        if moe is not None:
            moe._dep_se_side_stream = part.side_stream
            moe._dep_se_side_wide_stream = wide_part.side_stream if _WIDE[0] else None
            if _WIDE[0]:
                backend.set_low_band_launch(WIDE_MAX_BUCKET, *WIDE_LAUNCH)
            count += 1
    return count, None, part


def arm_fenceless(layers: Iterable[torch.nn.Module]) -> int:
    """Give every MoE backend that took the side stream the fenceless top-k exchange in its co-run band where the
    install agreed on it; returns how many run it. Call after the co-run band is installed, before any capture. A
    backend whose own knobs turn the exchange off keeps it fenced (then every rank does: the knobs are the process
    environment)."""
    if not _FENCELESS[0]:
        return 0
    count = 0
    for layer in layers:
        moe, backend = _moe_backend(layer)
        if moe is not None and getattr(moe, "_dep_se_side_stream", None) is not None:
            count += bool(backend.allow_fenceless_exchange_beside_shared())
    return count


def placement(moe: torch.nn.Module, backend, max_rows: Optional[int], rows: int):
    """The side stream, ``SERIAL`` or None (the step keeps its other placement) for one MoE forward."""
    stream = getattr(moe, "_dep_se_side_stream", None)
    if stream is None or max_rows is None:
        return None
    bucket = backend.megamoe_launch_bucket(max_rows)
    low_mid = _LOW_MID[0]
    if (
        bucket is None
        or not (LOW_CORUN_BAND if low_mid else SIDE_BAND)[0] < bucket <= SIDE_BAND[1]
        or backend.shared_expert_serial(max_rows)
    ):
        return None
    if rows < (SIDE_LOW_MIN_ROWS if low_mid else MIN_SIDE_ROWS):
        _log_once(
            "serial",
            f"bucket {bucket}: a rank's {rows} rows run the shared expert after the routed launch",
        )
        return SERIAL
    how = " (the pinned table's bucket-64 entries)" if rows < MIN_SIDE_ROWS else ""
    wide = getattr(moe, "_dep_se_side_wide_stream", None)
    if wide is not None and bucket <= WIDE_MAX_BUCKET:
        _log_once(
            "taken",
            f"bucket {bucket}: the shared expert on the {WIDE_SIDE_SMS}-SM wide side stream beside the routed "
            f"launch{how}",
        )
        return wide
    _log_once(
        "taken",
        f"bucket {bucket}: the shared expert on the 28-SM side stream beside the routed launch{how}",
    )
    return stream


def engagement(count: int, reason: Optional[str], part, fenceless: int = 0) -> str:
    if count:
        band = corun_band()
        low_mid = (
            f"; low and mid rows on: buckets {LOW_BAND[0] + 1}..{MID_BAND[1]} rows too, ranks from "
            f"{SIDE_LOW_MIN_ROWS} row on the pinned table's bucket-64 entries"
            if _LOW_MID[0]
            else "; low and mid rows not installed"
        )
        wide = (
            f"; wide side stream on: buckets 1..{WIDE_MAX_BUCKET} rows on {WIDE_SIDE_SMS} SMs, routed launch "
            f"{WIDE_LAUNCH[0]} clusters + {WIDE_LAUNCH[1]} pushers"
            if _WIDE[0]
            else "; wide side stream not installed"
        )
        fl = (
            f"; fenceless exchange on {fenceless} MoE layers"
            if _FENCELESS[0] and fenceless
            else "; fenceless exchange not installed"
        )
        return (
            f"on {count} MoE layers at buckets {SIDE_BAND[0] + 1}..{SIDE_BAND[1]} rows "
            f"({part.describe()}, smid-probed; co-run band {band[0]}:{band[1]}){low_mid}{wide}{fl}"
        )
    return f"not installed: {reason}" if reason else "not installed"
