# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""Fast path ``router_gemm``: the MoE router logits of 9..512-row decode steps on ``ops/moe/router_gemm``.

Where the op is called: every MoE layer's input prep asks its own
``router_logits`` for the FP32 logits (the built-in
``MuseSparkOpenMoE.prepare_moe_inputs``). On a decode step of more than 8 rows --
two or more requests at K=7, which ``DecodeTarget`` hands to the built-in MoE path
because the 8-row prologue (``moe_prologue``, the router shard) does not take it --
the built-in ``router_logits`` runs the TF32x3 ``_router_tensorcore_kernel`` at
16..128 rows and the FP32 ``Linear`` (plain TF32 in this stack) above.

``install`` re-classes every layer's MoE with ``RouterGemmMoE`` in front of the
class it has (whatever the other MoE fast paths made it) and returns one
``RouterGemmCall`` that the model keeps. ``DecodeTarget`` arms it for the forward
of a decode step of ``min_rows..max_rows`` rows (``max_rows`` is the op's ``MAX_ROWS``,
raised to the op's ``LIMIT_ROWS`` on a wide generation server, ``levers.row_cap``; the
rows it adds leave the built-in FP32 ``Linear``, so a raised cap is lossless-numeric
against it; ``min_rows`` is ``MIN_ROWS``, or
``WIDE_PROLOGUE_MIN_ROWS`` where ``wide_prologue`` serves the 16..32-row steps'
router as its own shard, bit for bit the built-in tensor-core router's); while it is armed, a
``router_logits`` call of contiguous BF16 rows over the FP32 ``[256, 8192]``
weight runs ``ops/moe/router_gemm``. Every other call -- unarmed (steps with
context rows, which ``PrefillTarget`` runs, and decode steps of at most 8 or more
than 512 rows), a compiled region, another shape or dtype -- is the class behind
it, unchanged. The choice reads the step's row count, shapes, dtypes and
contiguity only, so every rank takes the same path at every call.

The re-classed layer is still an instance of the class behind the mixin, and the
paths that ask for the prologue MoE after this install (``pool_into_route``,
``early_expert_ids``) test ``isinstance``: the 8-row calls they serve never arm the
op, so they run the class behind it unchanged.
"""

from __future__ import annotations

import contextlib
import functools
import os
from typing import Iterator, Optional

import torch

from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenMoE
from tensorrt_llm.logger import logger

from ...ops.moe import router_gemm as _op
from ...ops.moe import router_shard as _shard

#: The router push (``ops/moe/router_push``, the ``tep8_router_push`` lever), imported on the
#: first served call (``_router_push_module``), never at import. Importing it at module level
#: changed a TP4 context engine's first tokens (6/256 near-ties, deterministic) although no TP4
#: call reaches it; here the import sits behind the served call, so a process whose router GEMM
#: never serves a call (every TP4 context worker, TEP4 decode below 33 rows) never imports it.
_router_push = None
#: Step A: the routing memo's version guard, as the routing method reads it (imported on the
#: routed branch's first call).
_version_or_none = None


#: ``MUSESPARK_OPEN_TEP8_ROUTER_FOLD=1`` runs the armed router calls of ``__MIN_ROWS``..``__MAX_ROWS``
#: rows (default 257..512) that the router push does not take as ``ops/moe/router_fold`` -- the op's BF16x3 split-K GEMM,
#: its split sum in ``_router_gemm_sum_kernel``'s order and ``_full_routing_kernel``'s top-8 selection and weights in ONE
#: kernel, bit for bit this path's logits + the routing method's result -- and memoizes the selection and weights for the
#: layer's ``routing_method.apply`` calls (as the push's step A does). ``__TRIGGER``: 0 (default) = PDL dependents released at exit;
#: 1 (after the MMAs) / 2 (after the dependency wait) are refused: they are UNSAFE in the served graph (an unidentified
#: routing consumer reads before the fold completes; output texts changed). Default off.
_FOLD = os.environ.get("MUSESPARK_OPEN_TEP8_ROUTER_FOLD", "0") == "1"
_FOLD_MIN_ROWS = 257
_FOLD_MAX_ROWS = 512
_FOLD_TRIGGER = int(os.environ.get("MUSESPARK_OPEN_TEP8_ROUTER_FOLD__TRIGGER", "0") or 0)
#: The trigger values the fold may run with (1 / 2 exist in the op for experiments only; see above).
_FOLD_SAFE_TRIGGERS = (0,)
if _FOLD_TRIGGER not in _FOLD_SAFE_TRIGGERS:
    raise ValueError(
        f"MUSESPARK_OPEN_TEP8_ROUTER_FOLD__TRIGGER={_FOLD_TRIGGER}: only 0 is accepted (1 / 2 release the PDL dependents "
        "before the fold completes and changed output texts in the served graph)"
    )
if _FOLD and not (129 <= _FOLD_MIN_ROWS <= _FOLD_MAX_ROWS <= 512):
    raise ValueError("MUSESPARK_OPEN_TEP8_ROUTER_FOLD: __MIN_ROWS / __MAX_ROWS within 129..512")
_router_fold = None
_fold_reported = set()
#: ``MUSESPARK_OPEN_LOWFRONT2_RRS_MODE`` = off (default: unchanged) | separate | fused. The fold's 257..512-row
#: (rows % 8 == 0) TP8 calls run the row-split router + (sel, wts) exchange of ``ops/moe/router_row_split`` (bitwise the fold's selection and weights; logits rows of other
#: ranks' shares are not written: every consumer reads the routing memo set below). Imported only when not off.
_RRS_MODE = os.environ.get("MUSESPARK_OPEN_LOWFRONT2_RRS_MODE", "off").strip() or "off"
if _RRS_MODE not in ("off", "separate", "fused"):
    raise ValueError(
        f"MUSESPARK_OPEN_LOWFRONT2_RRS_MODE: off | separate | fused, got {_RRS_MODE!r}"
    )
_rrs = None
_rrs_ready = [False]


def _rrs_module():
    global _rrs
    if _rrs is None:
        from ...ops.moe import router_row_split as _rrs_mod

        _rrs = _rrs_mod
    return _rrs


def _rrs_memo_on(routing) -> bool:
    """Whether the row-split router may serve this call: it writes only this rank's share of the logits rows, so every
    consumer must take the selection and weights from the routing memo set with them. With the memo off
    (MUSESPARK_OPEN_ROUTING_MEMO) the routing method would recompute from the unwritten rows; the fold runs instead.
    (route_eligible already requires the memo; this keeps the row-split router's own precondition explicit.)"""
    return bool(getattr(routing, "_memo_enabled", False)) and hasattr(routing, "_routing_memo")


def _rrs_transport(moe, hidden_states: torch.Tensor) -> None:
    mapping = getattr(moe, "mapping", None)
    _rrs_ready[0] = True
    if getattr(mapping, "tp_size", None) == 8 and hidden_states.is_cuda:
        _rrs_module().transport_for(mapping, hidden_states.device)


def _router_fold_call(moe, hidden_states: torch.Tensor, weight: torch.Tensor):
    """The fold's logits with the routing memo set, or None (the op runs). Rank-uniform: row count and settings."""
    global _router_fold
    rows = int(hidden_states.shape[0])
    if not _FOLD_MIN_ROWS <= rows <= _FOLD_MAX_ROWS:
        return None
    routing = getattr(getattr(moe, "experts", None), "routing_method", None)
    guard = _routing_version_guard()
    if guard is None:
        return None
    if _router_fold is None:
        from ...ops.moe import router_fold as _rf
        from ...ops.moe import router_push as _push

        _router_fold = (_rf, _push.route_eligible)
    rf, eligible = _router_fold
    if not eligible(routing, rows) or not isinstance(moe.metap_multiplier, (int, float)):
        if (rows, False) not in _fold_reported:
            _fold_reported.add((rows, False))
            logger.warning(
                f"[musespark_open] router_fold: a {rows}-row call keeps the op (routing not eligible)"
            )
        return None
    res = None
    if _RRS_MODE != "off" and _FOLD_TRIGGER == 0 and _rrs_memo_on(routing):
        res = _rrs_module().route(
            getattr(moe, "mapping", None),
            hidden_states,
            weight,
            float(moe.metap_multiplier),
            routing.e_score_correction_bias,
            float(routing.renorm_eps),
        )
    if res is None:
        res = rf.router_fold(
            hidden_states,
            weight,
            float(moe.metap_multiplier),
            routing.e_score_correction_bias,
            float(routing.renorm_eps),
            trigger=_FOLD_TRIGGER,
        )
    out, selected, weights = res
    routing._routing_memo = (out, guard(out), selected, weights)
    if (rows, True) not in _fold_reported:
        _fold_reported.add((rows, True))
        logger.info(
            f"[musespark_open] router_fold: a {rows}-row decode step runs the fold (trigger {_FOLD_TRIGGER})"
        )
    return out


def _router_push_module():
    """The router push module, imported on the first call; its own ``armed()`` decides whether it runs."""
    global _router_push
    if _router_push is None:
        from ...ops.moe import router_push as _push

        _router_push = _push
    return _router_push


def _routing_version_guard():
    """``modeling_musespark_open._version_or_none``, imported on first use."""
    global _version_or_none
    if _version_or_none is None:
        try:
            from tensorrt_llm._torch.models.modeling_musespark_open import _version_or_none as _v
        except ImportError:  # pragma: no cover
            return None
        _version_or_none = _v
    return _version_or_none


#: The device capabilities the op and this path are validated on: R200 (sm_107).
VALIDATED_CAPABILITIES = frozenset({(10, 7)})
#: The fewest rows the path takes by default: the op's.
MIN_ROWS = _op.MIN_ROWS
#: The fewest rows the path takes where ``wide_prologue`` serves 16..32-row decode steps:
#: there each rank computes its own router columns with the built-in tensor-core router's
#: bits (``ops/moe/router_shard.router_shard_wide``) and never calls ``router_logits``, so
#: the op starts at five requests (33 rows at K=7).
WIDE_PROLOGUE_MIN_ROWS = _shard.WIDE_MAX_ROWS + 1


class RouterGemmCall:
    """The decode steps whose router logits run the op: armed per forward by ``DecodeTarget``.

    It also logs, once per row count, whether an armed call ran the op or declined it
    (and why), so a served log shows what the decode steps it captured actually run.
    """

    def __init__(self, min_rows: int = _op.MIN_ROWS, max_rows: int = _op.MAX_ROWS) -> None:
        if not _op.MAX_ROWS <= max_rows <= _op.LIMIT_ROWS:
            raise ValueError(f"max_rows {max_rows} outside {_op.MAX_ROWS}..{_op.LIMIT_ROWS}")
        if not _op.MIN_ROWS <= min_rows <= max_rows:
            raise ValueError(f"min_rows {min_rows} outside {_op.MIN_ROWS}..{max_rows}")
        self.min_rows = min_rows
        self.max_rows = max_rows
        self._armed = False
        self._reported = set()

    def report(self, hidden_states: torch.Tensor, served: bool) -> None:
        """Log the first armed call at this row count: served by the op, or declined."""
        rows = int(hidden_states.shape[0]) if hidden_states.dim() >= 1 else 0
        if (rows, served) in self._reported:
            return
        self._reported.add((rows, served))
        if served:
            logger.info(f"[musespark_open] router_gemm: a {rows}-row decode step runs the op")
        else:
            logger.warning(
                f"[musespark_open] router_gemm: an armed {rows}-row router call keeps the built-in "
                f"router ({tuple(hidden_states.shape)} {hidden_states.dtype}, contiguous "
                f"{hidden_states.is_contiguous()}, compiling {torch.compiler.is_compiling()})"
            )

    def takes(self, rows: int) -> bool:
        """Whether a decode step of ``rows`` rows runs its router logits on the op."""
        return self.min_rows <= rows <= self.max_rows

    @property
    def is_armed(self) -> bool:
        return self._armed

    @contextlib.contextmanager
    def armed(self) -> Iterator[None]:
        """Arm the op for the layers' router calls of one decode forward."""
        self._armed = True
        try:
            yield
        finally:
            self._armed = False


def takes(
    hidden_states: torch.Tensor, weight: Optional[torch.Tensor], max_rows: int = _op.MAX_ROWS
) -> bool:
    """Whether an armed ``router_logits`` call on ``hidden_states`` over ``weight`` runs the op
    (a call of at most ``max_rows`` rows, the armed call's cap)."""
    return (
        weight is not None
        and not torch.compiler.is_compiling()
        and hidden_states.is_cuda
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.dim() == 2
        and _op.MIN_ROWS <= hidden_states.shape[0] <= max_rows
        and hidden_states.shape[1] == _op.HIDDEN
        and hidden_states.is_contiguous()
        and weight.device == hidden_states.device
        and weight.dtype == torch.float32
        and tuple(weight.shape) == (_op.EXPERTS, _op.HIDDEN)
        and weight.is_contiguous()
    )


class RouterGemmMoE:
    """Mixin re-classed in front of a MoE layer's class: armed router logits on the op."""

    _router_gemm_call: Optional[RouterGemmCall] = None

    def router_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        call = self._router_gemm_call
        if call is not None and call.is_armed:
            weight = getattr(self.router, "weight", None)
            served = takes(hidden_states, weight, call.max_rows)
            call.report(hidden_states, served)
            if served:
                if (
                    _RRS_MODE != "off"
                    and not _rrs_ready[0]
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    # Row-split router: create the exchange workspace (collective, every TP rank at the same armed call)
                    # at the first eager armed call of any row count, so CUDA graph captures of 257..512-row steps find it.
                    _rrs_transport(self, hidden_states)
                if _router_push_module() is not None and _router_push.armed():
                    # This rank's router columns and their multicast all-gather in one kernel
                    # (ops/moe/router_push.py, TP8 under the tep8_router_push lever); None -> the
                    # op below.
                    route_armed = getattr(_router_push, "route_armed", None)
                    if (
                        route_armed is not None
                        and route_armed()
                        and _routing_version_guard() is not None
                    ):
                        # Step A: the push also writes the routing method's selection and weights
                        # (_full_routing_kernel's bits); the memo then serves this layer's
                        # routing_method.apply calls, as the 8-row prologue's
                        # _prologue_record_routing does. (out, None, None): apply computes.
                        routing = getattr(getattr(self, "experts", None), "routing_method", None)
                        res = _router_push.logits_routed(
                            getattr(self, "mapping", None),
                            hidden_states,
                            weight,
                            self.metap_multiplier,
                            routing,
                        )
                        if res is not None:
                            out, selected, weights = res
                            if selected is not None:
                                routing._routing_memo = (
                                    out,
                                    _version_or_none(out),
                                    selected,
                                    weights,
                                )
                            return out
                    else:
                        out = _router_push.logits(
                            getattr(self, "mapping", None),
                            hidden_states,
                            weight,
                            self.metap_multiplier,
                        )
                        if out is not None:
                            return out
                if _FOLD:
                    folded = _router_fold_call(self, hidden_states, weight)
                    if folded is not None:
                        return folded
                return _op.router_gemm(hidden_states, weight, self.metap_multiplier)
        return super().router_logits(hidden_states)


@functools.lru_cache(maxsize=None)
def _router_gemm_class(base: type) -> type:
    """``base`` with ``RouterGemmMoE`` in front, one class per base."""
    return type(f"{base.__name__}RouterGemm", (RouterGemmMoE, base), {})


def install(
    model: torch.nn.Module,
    min_rows: int = _op.MIN_ROWS,
    staged_epilogue: Optional[str] = None,
    max_rows: int = _op.MAX_ROWS,
) -> RouterGemmCall:
    """Re-class every layer's MoE with ``RouterGemmMoE`` in front; returns the call to arm
    on decode steps of ``min_rows..max_rows`` rows (``max_rows``: the path's ``MAX_ROWS``
    parameter). ``staged_epilogue`` (``router_staged_epilogue``) is the GEMM's staged
    epilogue, None for the tree's kernel.

    Every layer is checked before any is re-classed; a layer already carrying the
    mixin is re-pointed at the returned call.

    Raises:
        ValueError: if a layer's feed-forward is not a ``MuseSparkOpenMoE``, the device is
            not one of ``VALIDATED_CAPABILITIES``, or ``max_rows`` is outside
            ``MAX_ROWS..LIMIT_ROWS``.
    """
    if (
        not torch.cuda.is_available()
        or tuple(torch.cuda.get_device_capability()) not in VALIDATED_CAPABILITIES
    ):
        raise ValueError("[musespark_open] the router_gemm kernel is validated on sm_107 only")
    layers = list(model.layers)
    wrong = [
        layer.layer_idx for layer in layers if not isinstance(layer.feed_forward, MuseSparkOpenMoE)
    ]
    if wrong:
        raise ValueError(
            f"[musespark_open] router_gemm replaces the MoE router; layers {wrong} have no MoE"
        )
    call = RouterGemmCall(min_rows, max_rows)
    _op.set_staged_epilogue(staged_epilogue)
    for layer in layers:
        moe = layer.feed_forward
        if not isinstance(moe, RouterGemmMoE):
            moe.__class__ = _router_gemm_class(type(moe))
        moe._router_gemm_call = call
    logger.info(
        f"[musespark_open] router_gemm: router logits of decode steps of {min_rows}.."
        f"{max_rows} rows on the BF16x3 split-K GEMM (one CTA per SM, K splits = SMs // "
        f"(2 x 128-row tiles)"
        + (f", {staged_epilogue} staged epilogue" if staged_epilogue is not None else "")
        + f") in {len(layers)} MoE layers; other steps keep the built-in router"
    )
    return call
