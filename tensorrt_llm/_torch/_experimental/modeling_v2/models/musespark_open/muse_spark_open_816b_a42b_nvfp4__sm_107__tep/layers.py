# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""The layer-level installs of a composition and the fused post-attention hop's layer pieces."""

from __future__ import annotations

import contextlib
import dataclasses
from typing import Callable, FrozenSet, Optional, Tuple

import torch

from tensorrt_llm._torch.models.modeling_musespark_open import (
    MuseSparkOpenDecoderLayer,
    MuseSparkOpenGatedResidual,
    MuseSparkOpenModel,
)
from tensorrt_llm.functional import AllReduceParams, AllReduceStrategy
from tensorrt_llm.logger import logger

from . import attention as _attention
from . import dispatch as _dispatch
from . import dispatch as _tp_agreement
from .attention import _PREATTN_PREP_MAX_ROWS, DecodeAttentionPlan, _attention_class
from .ops.allreduce import post_attn_hop as _hop
from .ops.allreduce import post_attn_hop_wide as _wide


def _refuse_unfused_sites(layer_kwargs: dict, plan: "_dispatch.Plan") -> None:
    """Refuse a fast path whose unpool site ``projection_gathers.install`` kept on the built-in path.

    ``install`` returns no unpool keyword when it fused no unpool site.
    ``boundary_early_release`` moves the trigger of the fused unpool boundary,
    ``capture_fold`` writes the DFlash capture from it, and
    ``unpool_into_boundary`` publishes into its transport: without that site
    each would change nothing on its path.

    Raises:
        ValueError: naming the fast path and the site.
    """
    if layer_kwargs.get("fused_unpool_gather"):
        return
    for path, name, what in (
        ("boundary_early_release", "early_release", "moves the trigger of"),
        ("capture_fold", "capture_fold", "writes the DFlash capture from"),
        ("unpool_into_boundary", "unpool_direct", "publishes into"),
    ):
        if plan.enabled(path):
            raise ValueError(
                f"[musespark_open] {name} {what} the projection_gathers fused unpool boundary, which "
                "runs the built-in path on this installation (see the projection_gathers warning above)"
            )


def _wide_qkv_setting(plan: "_dispatch.Plan") -> str:
    """``next_qkv_prefetch``'s wide setting: moved after the experts under ``wide_qkv_prefetch``,
    else off (the 9..32-row steps keep the unpooler's prefetch). ``boundary_early_release``
    imports the same module for its drop rows."""
    from .kernels.next_qkv_prefetch import prefetch as _qkv_prefetch

    return _qkv_prefetch.WIDE_MOVE if plan.enabled("wide_qkv_prefetch") else _qkv_prefetch.WIDE_OFF


def _refuse_unconverted_edges(converted: list, kept: list, num_layers: int) -> None:
    """Refuse ``boundary_early_release`` when it converted no boundary -> QKV edge it was to convert.

    Every layer but the last has one edge; the DFlash capture layers (``kept``;
    those ``capture_fold`` does not fold) keep theirs by design. Any other edge left unconverted
    with none converted means the fused boundary class was not installed where the install looks
    for it.

    Raises:
        ValueError: if edges outside the capture layers exist and none was converted.
    """
    open_edges = num_layers - 1 - len(kept)
    if not converted and open_edges > 0:
        raise ValueError(
            f"[musespark_open] boundary_early_release converted none of the {open_edges} fused "
            "boundary -> QKV edges outside the DFlash capture layers; the plan would run without its "
            "early launches"
        )


def _refuse_uninstalled_prologue(installed: int) -> None:
    """Refuse ``moe_prologue`` when ``moe_prologue.install`` re-classed no layer.

    ``install`` keeps every layer on its path, with a warning and on every TP
    rank alike, when the fused pool site runs the built-in path or built-in code
    the routed prologue reproduces has changed on some rank; the plan would
    then carry the fast path's name and none of its change.

    Raises:
        ValueError: naming the fast path.
    """
    if installed == 0:
        raise ValueError(
            "[musespark_open] moe_prologue installed the one-chain MoE prologue on no layer "
            "(see the moe_prologue warning above)"
        )


#: The layer keyword of a decode step the fused hop takes: o_proj returns its partial unreduced.
_NO_ALLREDUCE = AllReduceParams(enable_allreduce=False)


class DirectPublish:
    """``attention_output_into_hop``: per layer, the o_proj dispatcher that publishes and the slot it fills.

    On a decode step of ``ROWS`` rows, ``arm`` hands layer ``l``'s o_proj dispatcher this
    rank's ``[ROWS, 8192]`` slot of the direct transport's buffer ``l mod 2`` (on the
    multicast address) and tells layer ``l``'s join that slot and parity; ``disarm`` takes
    both back. The step's row count is the same on every rank, so every rank publishes and
    consumes on the same calls. The parity is fixed per layer because the GEMM cannot read
    the workspace's state; consecutive calls on the workspace alternate buffers because
    every layer runs the hop once per step, in layer order, and the layer count is even
    (``_build_post_attn_hop`` refuses an odd one).

    Publication and consumption are two launches with host code between them, so a step
    that raises in between (eager steps only: a replay runs no host code) leaves a buffer
    published and never consumed, and the fixed parity would hand its words to a later
    call. ``check_step`` therefore runs before anything is published, and
    ``PostAttnHopCall.armed`` calls ``recover`` on any exception after ``arm``: a
    collective reset of the transport. A reset that fails poisons this object: every
    later ``arm`` raises.

    ``rows`` are the row counts this publication serves, each on the same workspace: by
    default ``ROWS``; the wide direct publication (``wide_oproj_publish``) serves
    ``WIDE_PUBLISH_ROWS`` on the 32-row direct transport. A step of any of them arms every
    layer with that row count's slots, so the parity sequence above holds across steps of
    different row counts too.
    """

    #: The one row count the 8-row publication serves: the K = 7 verify step. Other row
    #: counts keep the post-attention hop, on its own workspace, unless the wide
    #: publication serves them.
    ROWS = 8
    #: The o_proj kernel families that store straight into the slot, per device compute
    #: capability: the families of that arch's ``post_attn_hop.VALIDATED_PRODUCERS``. The
    #: dense GEMM plan's o_proj kernel at ``ROWS`` must be one of them.
    PRODUCER_FAMILIES = {
        (10, 7): frozenset({"splitk", "direct"}),
    }

    def __init__(
        self,
        workspace: "_hop.PostAttnDirectWorkspace",
        dispatchers: tuple,
        joins: "tuple[MuseSparkOpenTepPostAttnJoin, ...]",
        rows: Tuple[int, ...] = (ROWS,),
    ) -> None:
        if len(dispatchers) != len(joins) or len(joins) % 2:
            raise ValueError(
                f"attention_output_into_hop needs one o_proj dispatcher per join and an even layer "
                f"count, got "
                f"{len(dispatchers)} dispatchers and {len(joins)} joins"
            )
        self.op = _hop.post_attn_consumer_hop
        self.workspace = workspace
        self.dispatchers = tuple(dispatchers)
        self.joins = tuple(joins)
        #: The row counts this publication serves; ``slots`` are those of the first.
        self.rows = tuple(int(r) for r in rows)
        self.slots_by_rows = {
            r: tuple(workspace.slot(index % 2, r) for index in range(len(joins))) for r in self.rows
        }
        self.slots = self.slots_by_rows[self.rows[0]]
        #: Why the transport could not be reset after a failed step, or ``None``.
        self.poisoned: Optional[str] = None

    def serves(self, rows: Optional[int]) -> bool:
        """Whether a decode step of ``rows`` rows publishes through this object."""
        return rows in self.slots_by_rows

    def _label(self) -> str:
        return "/".join(str(r) for r in self.rows)

    def check_step(self, residual: torch.Tensor, rows: Optional[int] = None) -> None:
        """Before anything is published: the step's input residual is what the consumer takes.

        Every layer's consumer call reads the residual the previous layer returned, which
        has the input's dtype, shape and device (the consumer and the fused post-FFN boundary
        return FP32 ``[rows, 8192]`` tensors of their own); the coefficients and the norm weights
        were checked when the post-attention hop was built. So the step's input is the one runtime operand
        left to check, and it is checked before layer 0's o_proj stores anything.

        Raises:
            ValueError: if ``residual`` is not a contiguous FP32 ``[rows, 8192]`` tensor on
                the workspace's device, or the step is being compiled. ``rows`` is the step's
                row count (by default the first this object serves).
        """
        rows = self.rows[0] if rows is None else int(rows)
        device = getattr(self.workspace, "device", residual.device)
        if (
            residual.dtype != torch.float32
            or tuple(residual.shape) != (rows, _hop.HIDDEN)
            or not residual.is_contiguous()
            or residual.device != device
            or torch.compiler.is_compiling()
        ):
            raise ValueError(
                f"[musespark_open] attention_output_into_hop: a {rows}-row step's residual is {residual.dtype} "
                f"{tuple(residual.shape)} on {residual.device} (contiguous="
                f"{residual.is_contiguous()}); the consumer hop takes a contiguous FP32 "
                f"[{rows}, {_hop.HIDDEN}] tensor on {device}, not compiled"
            )

    def arm(self, rows: Optional[int] = None) -> None:
        """Hand every layer's o_proj its slot and every join its slot, parity and this object.

        ``rows`` is the step's row count, one of ``self.rows`` (by default the first).

        Raises:
            RuntimeError: if an earlier failed step left the transport unreset.
        """
        if self.poisoned is not None:
            raise RuntimeError(
                "[musespark_open] attention_output_into_hop: the direct transport was not reset after "
                "a failed step "
                f"({self.poisoned}); its buffers may hold words no call consumed, so no "
                f"{self._label()}-row step may publish into it"
            )
        slots = self.slots_by_rows[self.rows[0] if rows is None else int(rows)]
        for index, (dispatcher, join) in enumerate(zip(self.dispatchers, self.joins)):
            dispatcher.publish = slots[index]
            join._direct = (slots[index], index % 2, self)

    def disarm(self) -> None:
        for dispatcher, join in zip(self.dispatchers, self.joins):
            dispatcher.publish = None
            join._direct = None

    def recover(self, error: BaseException) -> None:
        """After ``error`` ended an armed step: every slot back to the sentinel on every rank.

        Collective (``PostAttnDirectWorkspace.reset``); a step's exceptions come from what
        every rank shares (shapes, the configuration), so every rank arrives here. Inside a
        CUDA graph capture nothing ran, and nothing is reset. A reset that fails poisons
        this object (``arm`` then raises) and is logged; it never replaces ``error``.
        """
        try:
            if torch.cuda.is_current_stream_capturing():
                return
        except RuntimeError:
            pass
        logger.error(
            f"[musespark_open] attention_output_into_hop: a {self._label()}-row decode step raised while "
            "o_proj published into the "
            f"post-attention hop's direct transport ({error!r}); resetting the transport on "
            "every rank of the group (collective: a rank that did not raise leaves this one "
            "waiting here)"
        )
        try:
            self.workspace.reset()
        except Exception as reset_error:  # noqa: BLE001 - logged and kept; the step's error propagates
            self.poisoned = repr(reset_error)
            logger.error(
                "[musespark_open] attention_output_into_hop: the direct transport could not be reset "
                f"({reset_error!r}); every "
                f"later {self._label()}-row step raises"
            )
        else:
            logger.warning(
                "[musespark_open] attention_output_into_hop: direct transport reset on every rank "
                "after a failed step"
            )


class PostAttnHopCall:
    """What ``DecodeTarget`` holds under ``post_attention_hop``: the op, its workspace and the joins it arms.

    With ``attention_output_into_hop``, also the ``DirectPublish`` that steps of its row count arm.
    With ``wide_post_attention_hop``, also the wide transport (``wide``) that steps of
    ``MAX_ROWS + 1 .. WIDE_MAX_ROWS`` rows run on. With both and ``wide_oproj_publish``,
    also the wide ``DirectPublish`` (``wide_direct``) that steps of
    ``WIDE_PUBLISH_ROWS`` rows arm instead of the wide transport.
    """

    def __init__(
        self,
        workspace: "_hop.PostAttnHopWorkspace",
        joins: "tuple[MuseSparkOpenTepPostAttnJoin, ...]" = (),
        direct: Optional[DirectPublish] = None,
        wide: "Optional[_hop.PostAttnHopWorkspace]" = None,
        wide_direct: Optional[DirectPublish] = None,
    ) -> None:
        self.op = _hop.post_attn_hop
        self.workspace = workspace
        self.joins = tuple(joins)
        self.direct = direct
        self.wide = wide
        self.wide_direct = wide_direct

    def publication_for(self, rows: Optional[int]) -> Optional[DirectPublish]:
        """The direct publication a decode step of ``rows`` rows arms, or ``None`` (the hop)."""
        if self.direct is not None and rows == DirectPublish.ROWS:
            return self.direct
        wide_direct = getattr(self, "wide_direct", None)
        if wide_direct is not None and wide_direct.serves(rows):
            return wide_direct
        return None

    def takes_call(
        self,
        partial: torch.Tensor,
        residual: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        next_weight: torch.Tensor,
    ) -> bool:
        """Whether the armed hop computes one join call (``post_attn_hop.hop_takes``).

        On the transport of the call's row count (``workspace_for``): the 8-row one, or
        the wide one above it; a row count with no transport is not taken.
        """
        rows = partial.shape[0] if partial.ndim == 2 else 0
        workspace = self.workspace_for(rows)
        if workspace is None:
            return False
        return _hop.hop_takes(partial, residual, alpha, beta, next_weight, workspace.max_rows)

    def takes(self, rows: int) -> bool:
        """Whether a decode step of ``rows`` rows runs through the armed joins.

        Every rank of the group sees the same rows, so every rank arms or none does.
        """
        if 1 <= rows <= _hop.MAX_ROWS:
            return True
        return self.wide is not None and rows <= self.wide.max_rows

    def workspace_for(self, rows: int) -> "_hop.PostAttnHopWorkspace":
        """The transport a ``rows``-row call runs on: the 8-row one, or the wide one above it."""
        return self.workspace if rows <= _hop.MAX_ROWS else self.wide

    def join_workspace(self, rows: int) -> "_hop.PostAttnHopWorkspace":
        """The transport an armed join's call of ``rows`` rows (``takes_call`` took it) runs on."""
        return self.workspace_for(rows)

    @contextlib.contextmanager
    def armed(self, rows: Optional[int] = None, residual: Optional[torch.Tensor] = None):
        """Arm every join for the duration of one decode forward; disarm on any exit.

        A step of ``DirectPublish.ROWS`` rows (``attention_output_into_hop``) also arms the
        direct publication, and a step of ``WIDE_PUBLISH_ROWS`` rows the wide one when it is
        built (``publication_for``),
        after ``DirectPublish.check_step`` on the step's input ``residual`` (when given);
        an exception after that hands the transport to ``DirectPublish.recover`` before it
        propagates.
        """
        direct = self.publication_for(rows)
        for join in self.joins:
            join._armed = self
        direct_armed = False
        try:
            if direct is not None:
                if residual is not None:
                    direct.check_step(residual, rows)
                direct.arm(rows)
                direct_armed = True
            yield
        except Exception as error:
            if direct_armed:
                direct.recover(error)
            raise
        finally:
            if direct is not None:
                direct.disarm()
            for join in self.joins:
                join._armed = None


#: Free device memory a rank must keep beyond the 1024-row hop transport for the first
#: decode step above 512 rows to build it (``WideHopCall.takes``).
WIDE_BUILD_HEADROOM_BYTES = 64 * 2**20


#: ``MUSESPARK_OPEN_TEP8_WIDE_HOP_MAX_ROWS`` (unset: 1024, every row count the wide op takes): decode steps of more rows
#: than this run the built-in pair instead of ``post_attn_hop_wide`` -- the MNNVL o_proj all-reduce, then the built-in
#: join -- exactly as a step the wide op does not take already does (``WideHopCall.takes``). A step the direct
#: publication (``tep8_direct_hop``) takes is never declined (its peers poll the slots o_proj scattered into).
#: Numerics: the all-reduce is the same (BF16 partials with -0 cleared, FP32
#: sum in rank order from +0, one BF16 rounding); above 32 rows the built-in Triton join sums its two variance reductions
#: in a different order than the wide op (order-only, ``post_attn_hop_wide`` module notes). 256..1024.
_WIDE_HOP_MAX_ROWS_RAW = (
    __import__("os").environ.get("MUSESPARK_OPEN_TEP8_WIDE_HOP_MAX_ROWS", "").strip()
)
if not _WIDE_HOP_MAX_ROWS_RAW:
    WIDE_HOP_MAX_ROWS = _wide.WIDE_MAX_ROWS
elif _WIDE_HOP_MAX_ROWS_RAW.isdigit() and 256 <= int(_WIDE_HOP_MAX_ROWS_RAW) <= _wide.WIDE_MAX_ROWS:
    WIDE_HOP_MAX_ROWS = int(_WIDE_HOP_MAX_ROWS_RAW)
else:
    raise ValueError(
        "MUSESPARK_OPEN_TEP8_WIDE_HOP_MAX_ROWS is unset (1024) or an integer in 256..1024, got "
        + repr(_WIDE_HOP_MAX_ROWS_RAW)
    )


_WIDE_HOP_DECLINED: set = set()


def _free_device_bytes() -> int:
    """The current device's free memory as the driver reports it."""
    return torch.cuda.mem_get_info()[0]


class WideHopCall:
    """What ``DecodeTarget`` holds under ``multi_request_post_attention_hop``: the wide op, its workspaces
    and the joins it arms.

    The joins are ``post_attention_hop``'s (``MuseSparkOpenTepPostAttnJoin``): a decode step of
    ``post_attn_hop_wide.MIN_ROWS``..``WIDE_MAX_ROWS`` rows arms them with this call instead of
    the 8-row hop's, and an armed join runs ``post_attn_hop_wide`` where the 8-row hop would run,
    on ``workspace``: the served one (capacity ``MAX_ROWS``) for a step of up to ``MAX_ROWS``
    rows, the larger one for a step above. The larger workspace is built by ``wide_factory`` on
    the first step that needs it (collective: every rank of the group runs the same step), never
    inside a CUDA-graph capture; a step that would need it while capturing before it exists is
    not taken, on every rank alike. A factory that refuses (``ValueError``, agreed over the
    group before any allocation) or whose collective construction fails (``RuntimeError``,
    raised on every rank alike) declines the steps above ``MAX_ROWS`` for the rest of the run,
    on every rank alike; they run the built-in o_proj all-reduce.

    Precondition for that untaken case: it runs the built-in o_proj all-reduce, whose MNNVL
    workspace must already hold the step (two-shot buffers of ``2 * rows * hidden`` BF16
    elements), since a workspace grown inside a capture would leave earlier graphs on freed
    memory. The served runtime never reaches it: an eager forward of the same batch precedes
    every capture (the general warmup of ``max_batch_size`` requests, and the eager warmup of
    each graph), and it builds the larger workspace first.

    ``min_rows`` is the fewest rows a step it takes has: the row after the last one the
    8-row hop's call takes, its wide TP4 transport (``wide_post_attention_hop``) included,
    so a step arms one hop or the other, never both.
    """

    def __init__(
        self,
        workspace: "_wide.WideHopWorkspace",
        joins: "tuple[MuseSparkOpenTepPostAttnJoin, ...]",
        wide_factory: "Optional[Callable[[], _wide.WideHopWorkspace]]" = None,
        min_rows: int = _wide.MIN_ROWS,
    ) -> None:
        self.op = _wide.post_attn_hop_wide
        self.served = workspace
        self.workspace = workspace
        self.wide: "Optional[_wide.WideHopWorkspace]" = None
        self.wide_factory = wide_factory
        self.joins = tuple(joins)
        self.min_rows = max(int(min_rows), _wide.MIN_ROWS)
        #: The joins read ``direct`` off any armed call; the wide op has no direct publication.
        self.direct = None
        #: ``tep8_direct_hop``: the direct publication of the steps it takes
        #: (``_build_wide_direct``), or None.
        self.direct_publication = None

    @staticmethod
    def takes_call(*tensors: torch.Tensor) -> bool:
        """Whether the wide op computes one join call (``post_attn_hop_wide.wide_takes``)."""
        return _wide.wide_takes(*tensors)

    def takes(self, rows: int) -> bool:
        """Whether a decode step of ``rows`` rows runs through the joins armed with this call.

        Every rank of the group sees the same rows and the same capture state, so every rank
        arms or none does. A step of more than ``MAX_ROWS`` rows first builds the larger
        workspace (collective) when it does not exist yet and no capture is running.
        """
        if rows < self.min_rows or not _wide.wide_takes_rows(rows):
            return False
        if rows > WIDE_HOP_MAX_ROWS and not (
            self.direct_publication is not None and self.direct_publication.takes(rows)
        ):
            if rows not in _WIDE_HOP_DECLINED:
                _WIDE_HOP_DECLINED.add(rows)
                logger.info(
                    f"[musespark_open] multi_request_post_attention_hop: {rows}-row decode step above "
                    f"MUSESPARK_OPEN_TEP8_WIDE_HOP_MAX_ROWS={WIDE_HOP_MAX_ROWS}: built-in MNNVL all-reduce + join"
                )
            return False
        if _wide.capacity_for(rows) == _wide.MAX_ROWS:
            return True
        if self.wide is None:
            if self.wide_factory is None or torch.cuda.is_current_stream_capturing():
                return False
            try:
                self.wide = self.wide_factory()
            except (ValueError, RuntimeError) as error:
                self.wide_factory = None
                logger.warning(
                    f"[musespark_open] multi_request_post_attention_hop: no {_wide.WIDE_MAX_ROWS}-row "
                    f"transport ({error}); decode steps above {_wide.MAX_ROWS} rows run the "
                    f"built-in o_proj all-reduce"
                )
                return False
        return True

    def join_workspace(self, rows: int) -> "_wide.WideHopWorkspace":
        """The workspace an armed join's call runs on: the one ``armed`` chose for the step."""
        return self.workspace

    def workspace_for(self, rows: int) -> "_wide.WideHopWorkspace":
        """The workspace a step of ``rows`` rows runs on (``takes`` must have taken it)."""
        if _wide.capacity_for(rows) == _wide.MAX_ROWS:
            return self.served
        assert self.wide is not None, "takes() builds the larger workspace first"
        return self.wide

    @contextlib.contextmanager
    def armed(self, rows: Optional[int] = None, residual: Optional[torch.Tensor] = None):
        """Arm every join with this call for the duration of one decode forward; disarm on any exit.

        A step the direct publication (``tep8_direct_hop``) takes also arms it: o_proj then stores
        into the owners' scatter slots and the joins run the direct consumer; an exception after
        that resets its transport.
        """
        publication = self.direct_publication
        if publication is not None and (rows is None or not publication.takes(rows)):
            publication = None
        self.workspace = self.served if rows is None else self.workspace_for(rows)
        for join in self.joins:
            join._armed = self
        published = False
        try:
            if publication is not None:
                publication.arm(rows)
                published = True
            yield
        except Exception as error:
            if published:
                publication.recover(error)
            raise
        finally:
            if publication is not None:
                publication.disarm()
            for join in self.joins:
                join._armed = None
            self.workspace = self.served


class MuseSparkOpenTepPostAttnJoin(MuseSparkOpenGatedResidual):
    """A layer's built-in attention-side residual join, which ``DecodeTarget`` can arm.

    Never constructed directly: ``adopt`` re-classes a layer's built-in
    ``add_attn`` in place and adds two plain attributes. It is the only module
    ``post_attention_hop`` re-classes. Armed (by ``PostAttnHopCall.armed``, or by
    ``WideHopCall.armed`` on a multi-request step, for one decode forward whose layer
    calls carry ``all_reduce_params=_NO_ALLREDUCE``), the
    join receives the unreduced o_proj partial as ``branch`` and returns what
    the built-in all-reduce followed by the built-in join returns: through the
    armed call's fused op when the call fits it, through those two built-in steps
    otherwise. Unarmed it is the built-in join.

    The fused op and the built-in all-reduce are two different collectives, so
    the choice between them is made on what every rank of the group shares --
    the row count, dtypes, shapes and devices (the armed call's ``takes_call``) and the layer's
    configuration -- never on a tensor's address or strides: a rank that chose
    the other one would leave every rank waiting. A rank-local layout the
    kernel cannot read in place is copied (``readable``) rather than declined.

    With ``attention_output_into_hop`` armed for the step (``DirectPublish.arm``) the join also holds
    ``_direct``, its layer's slot, parity and the ``DirectPublish`` that armed it (the 8-row
    one or the wide one, whose op and workspace the call runs on): o_proj has already written the
    partial into that slot of every rank, so the join runs the consumer hop.
    That call cannot fall back to the built-in all-reduce (every peer polls this
    rank's slot, and nothing may read the slot's multicast address), so a call
    the hop would not take raises. A partial that is not the slot itself (a
    rank-local path that bypassed the publication) is copied into it first.
    """

    _armed: Optional[PostAttnHopCall]
    _o_proj_all_reduce: object
    _direct: Optional[tuple] = None
    #: ``tep8_direct_hop``: the layer's parity while a wide direct publication is armed, else None.
    _wide_direct: Optional[int] = None

    @classmethod
    def adopt(
        cls, join: MuseSparkOpenGatedResidual, o_proj_all_reduce
    ) -> "MuseSparkOpenTepPostAttnJoin":
        """Re-class one built-in join, given the all-reduce of its layer's o_proj.

        Raises:
            TypeError: if ``join`` is not exactly the built-in ``MuseSparkOpenGatedResidual``.
        """
        if type(join) is not MuseSparkOpenGatedResidual:
            raise TypeError(
                f"{cls.__name__} adopts the built-in MuseSparkOpenGatedResidual, "
                f"got {type(join).__name__}"
            )
        join.__class__ = cls
        join._armed = None
        # A plain attribute, not a registered submodule: the all-reduce stays a
        # child of o_proj only, and the module tree stays the built-in model's.
        object.__setattr__(join, "_o_proj_all_reduce", o_proj_all_reduce)
        return join

    def _add_after_rmsnorm_and_norm(self, residual, branch, eps, next_norm, gain=None):
        call = self._armed
        if call is None:
            return super()._add_after_rmsnorm_and_norm(residual, branch, eps, next_norm, gain)
        if self._direct is not None:
            return self._consume_published(call, residual, branch, eps, next_norm, gain)
        if self._wide_direct is not None:
            return self._consume_wide_direct(call, residual, branch, eps, next_norm, gain)
        alpha, beta = self.coefficients()
        weight = next_norm.weight
        if (
            gain is None
            and self._fused_enabled
            and next_norm.use_gemma
            and not torch.compiler.is_compiling()
            and call.takes_call(branch, residual, alpha, beta, weight)
        ):
            workspace = call.join_workspace(branch.shape[0])
            branch, residual, alpha, beta, weight = _hop.readable(
                branch, residual, alpha, beta, weight
            )
            return call.op(
                branch,
                residual,
                alpha,
                beta,
                weight,
                eps,
                next_norm.variance_epsilon,
                self._preqkv_norm_fp32,
                workspace,
            )
        # A call the hop does not take: the built-in all-reduce, then the built-in join.
        return super()._add_after_rmsnorm_and_norm(
            residual, self._o_proj_all_reduce(branch), eps, next_norm, gain
        )

    def _consume_wide_direct(self, call, residual, branch, eps, next_norm, gain):
        """``tep8_direct_hop``: the direct consumer on the slots o_proj scattered into (every peer
        polls them, so a call it does not take cannot fall back)."""
        publication = call.direct_publication
        alpha, beta = self.coefficients()
        weight = next_norm.weight
        rows = branch.shape[0] if branch.ndim == 2 else 0
        if not (
            publication is not None
            and gain is None
            and self._fused_enabled
            and next_norm.use_gemma
            and not torch.compiler.is_compiling()
            and rows == publication.rows
            and _wide.wide_takes(branch, residual, alpha, beta, weight)
        ):
            raise RuntimeError(
                "[musespark_open] tep8_direct_hop: an armed step reached a join the direct consumer does not "
                f"take (branch {tuple(branch.shape)}, gain={gain is not None}); every rank polls this call, so it "
                "cannot fall back"
            )
        residual, alpha, beta, weight = _hop.readable(residual, alpha, beta, weight)
        return publication.consume(
            self._wide_direct,
            branch,
            residual,
            alpha,
            beta,
            weight,
            eps,
            next_norm.variance_epsilon,
            self._preqkv_norm_fp32,
        )

    def _consume_published(self, call, residual, branch, eps, next_norm, gain):
        """The consumer hop on the slot o_proj published into (see the class docstring)."""
        slot, parity, direct = self._direct
        alpha, beta = self.coefficients()
        weight = next_norm.weight
        max_rows = getattr(direct.workspace, "max_rows", _hop.MAX_ROWS)
        if not (
            gain is None
            and self._fused_enabled
            and next_norm.use_gemma
            and not torch.compiler.is_compiling()
            and _hop.hop_takes(slot, residual, alpha, beta, weight, max_rows)
            and tuple(branch.shape) == tuple(slot.shape)
        ):
            raise RuntimeError(
                "[musespark_open] attention_output_into_hop: an armed direct-publication step reached "
                "a join the consumer hop "
                f"does not take (branch {tuple(branch.shape)}, slot {tuple(slot.shape)}, "
                f"gain={gain is not None}); every rank polls this call, so it cannot fall back"
            )
        if branch.data_ptr() != slot.data_ptr():
            logger.warning_once(
                "[musespark_open] attention_output_into_hop: an o_proj partial did not come from the "
                "publishing dispatcher; "
                "copied into the slot before the consumer hop",
                key="musespark_open.direct_publish.copied_partial",
            )
            _hop.publish_copy(slot, branch)
        residual, alpha, beta, weight = _hop.readable(residual, alpha, beta, weight)
        return direct.op(
            slot,
            residual,
            alpha,
            beta,
            weight,
            eps,
            next_norm.variance_epsilon,
            self._preqkv_norm_fp32,
            parity,
            direct.workspace,
        )


def post_attn_hop_refusals(layer: MuseSparkOpenDecoderLayer) -> list:
    """Why the layer's built-in hop is not the pair the fused hop reproduces, if it is not.

    That pair is the MNNVL one-shot all-reduce on o_proj (not fused into the
    GEMM) followed by the fused residual join on the cluster boundary, into a
    BF16 Gemma pre-FFN norm of width 8192. Reads the layer and changes nothing;
    the layer may be any ``MuseSparkOpenDecoderLayer``, re-classed by another
    fast path or not.

    Raises:
        TypeError: if ``layer`` is not a ``MuseSparkOpenDecoderLayer``.
    """
    if not isinstance(layer, MuseSparkOpenDecoderLayer):
        raise TypeError(
            f"post_attention_hop reads a MuseSparkOpenDecoderLayer, got {type(layer).__name__}"
        )
    all_reduce = layer.self_attn.o_proj.all_reduce
    weight = getattr(layer.pre_ffn_norm, "weight", None)
    return [
        reason
        for failed, reason in (
            (
                type(layer.add_attn) is not MuseSparkOpenGatedResidual,
                "add_attn is not the built-in MuseSparkOpenGatedResidual (got "
                f"{type(layer.add_attn).__name__})",
            ),
            (all_reduce is None, "o_proj does not all-reduce"),
            (
                getattr(layer.self_attn.o_proj, "use_fused_gemm_allreduce", False),
                "o_proj fuses its all-reduce into the GEMM",
            ),
            (
                all_reduce is not None
                and (
                    all_reduce.strategy != AllReduceStrategy.MNNVL
                    or all_reduce.mnnvl_allreduce is None
                    or all_reduce.symm_mem_allreduce is not None
                ),
                "the o_proj all-reduce is not the MNNVL one-shot "
                "(MUSESPARK_OPEN_ALLREDUCE=MNNVL on an MNNVL-capable group)",
            ),
            (
                not layer.add_attn._fused_enabled,
                "MUSESPARK_OPEN_FUSED_RESIDUAL is off (the built-in join is not the "
                "cluster boundary)",
            ),
            (not layer.pre_ffn_norm.use_gemma, "the pre-FFN norm is not Gemma-style"),
            (
                weight is None or weight.dtype != torch.bfloat16 or weight.numel() != _hop.HIDDEN,
                f"the pre-FFN norm weight is not BF16 of width {_hop.HIDDEN}",
            ),
        )
        if failed
    ]


def _build_post_attn_hop(
    model: MuseSparkOpenModel,
    early_trigger: bool = False,
    stale_poll: bool = False,
    wide: bool = False,
) -> PostAttnHopCall:
    """Take the group's one workspace (collective), then re-class every layer's ``add_attn``.

    All or nothing: every layer is checked before the workspace is built and any
    join is re-classed. The workspace comes from ``shared_workspace``, so a
    constructor that runs again reuses it. ``early_trigger`` places the hop's
    dependent-launch trigger after its last transport access; ``stale_poll`` has it
    re-read only the peer slots still stale.
    """
    if not _hop.HAS_CUTE_DSL:
        raise ValueError("[musespark_open] post_attention_hop needs the CuTe DSL")
    refused = [
        f"layer {layer.layer_idx}: " + "; ".join(reasons)
        for layer in model.layers
        for reasons in (post_attn_hop_refusals(layer),)
        if reasons
    ]
    if refused:
        raise ValueError(
            "[musespark_open] post_attention_hop: post_attn_hop cannot replace the hop of "
            + " | ".join(refused)
        )
    variants = sorted(
        {
            (
                float(layer.post_attn_norm.variance_epsilon),
                float(layer.pre_ffn_norm.variance_epsilon),
                bool(layer.add_attn._preqkv_norm_fp32),
            )
            for layer in model.layers
        }
    )
    workspace = _hop.shared_workspace(
        model.layers[0].mapping,
        variants=variants,
        early_trigger=early_trigger,
        stale_poll=stale_poll,
    )
    wide_workspace = None
    if wide:
        # wide_post_attention_hop: a second, 32-row transport (TP4) for steps of 9..32 rows.
        wide_workspace = _hop.shared_workspace(
            model.layers[0].mapping,
            variants=variants,
            early_trigger=early_trigger,
            stale_poll=stale_poll,
            max_rows=_hop.WIDE_MAX_ROWS,
        )
    joins = tuple(
        MuseSparkOpenTepPostAttnJoin.adopt(layer.add_attn, layer.self_attn.o_proj.all_reduce)
        for layer in model.layers
    )
    _hop.log_once_enabled(
        len(model.layers),
        workspace.multicast,
        early_trigger,
        stale_poll,
        wide_workspace.max_rows if wide_workspace is not None else None,
    )
    return PostAttnHopCall(workspace, joins, wide=wide_workspace)


def _build_wide_hop(
    model: MuseSparkOpenModel,
    call: PostAttnHopCall,
    cluster: int = _wide.CLUSTER,
    cluster_rows: Optional[FrozenSet[int]] = None,
) -> WideHopCall:
    """``multi_request_post_attention_hop``: take the group's wide-hop workspace (collective) for ``call``'s joins.

    ``cluster`` / ``cluster_rows`` are the row split of ``hop_cluster_split`` (the 4-CTA
    split and every row count without it), for both capacities.

    The joins are ``post_attention_hop``'s, whose refusals already read every layer; the
    wide op computes the same pair on more rows, so nothing else is checked. The workspace
    comes from ``shared_wide_workspace``, so a constructor that runs again reuses it.
    """
    if not _wide.HAS_CUTE_DSL:
        raise ValueError("[musespark_open] multi_request_post_attention_hop needs the CuTe DSL")
    if len(call.joins) != len(model.layers):
        raise ValueError(
            f"[musespark_open] multi_request_post_attention_hop: {len(call.joins)} post-attention joins "
            f"for {len(model.layers)} layers"
        )
    variants = sorted(
        {
            (
                float(layer.post_attn_norm.variance_epsilon),
                float(layer.pre_ffn_norm.variance_epsilon),
                bool(layer.add_attn._preqkv_norm_fp32),
            )
            for layer in model.layers
        }
    )
    mapping = model.layers[0].mapping
    # The TP8 hop levers (multicast, early launch, the direct publication) serve 8-rank groups; a
    # TP4 group runs the stock wide hop.
    tep8 = mapping.tp_size == _hop.MAX_RANKS
    workspace = _wide.shared_wide_workspace(
        mapping,
        multicast=_wide.SERVED_MULTICAST and tep8,
        variants=variants,
        early_launch=_wide.SERVED_EARLY_LAUNCH and tep8,
        cluster=cluster,
        cluster_rows=cluster_rows,
    )
    # The 8-row hop's call keeps every row count it takes (its wide TP4 transport's too).
    min_rows = (call.wide.max_rows if call.wide is not None else _hop.MAX_ROWS) + 1
    _wide.log_once_enabled(
        len(model.layers),
        workspace.multicast,
        workspace.two_shot_rows,
        workspace.early_launch,
        min_rows,
        r2=workspace.r2,
        r2_wide=workspace.r2_wide,
        smem_pad=workspace.smem_pad,
        cluster=cluster,
        cluster_rows=cluster_rows,
    )

    def wide_factory() -> "_wide.WideHopWorkspace":
        # The construction below is collective; a rank that cannot hold the transport refuses
        # here, agreed over the group, before any rank enters it.
        _, needed = _wide.receive_layout(
            _tp_agreement.group_size(mapping), _wide.MIN_ROWS, _wide.WIDE_MAX_ROWS
        )
        free = _free_device_bytes()
        local = None
        if free < needed + WIDE_BUILD_HEADROOM_BYTES:
            local = (
                f"{free / 2**20:.0f} MiB free, the transport needs {needed / 2**20:.0f} MiB "
                f"+ {WIDE_BUILD_HEADROOM_BYTES / 2**20:.0f} MiB of headroom"
            )
        reason = _tp_agreement.agreed_refusal(mapping, local)
        if reason is not None:
            raise ValueError(reason)
        built = _wide.shared_wide_workspace(
            mapping,
            multicast=_wide.SERVED_MULTICAST and tep8,
            variants=variants,
            early_launch=_wide.SERVED_EARLY_LAUNCH and tep8,
            max_rows=_wide.WIDE_MAX_ROWS,
            cluster=cluster,
            cluster_rows=cluster_rows,
        )
        logger.info(
            f"[musespark_open] multi_request_post_attention_hop: first decode step above "
            f"{_wide.MAX_ROWS} rows; built the {_wide.WIDE_MAX_ROWS}-row two-shot transport "
            f"(+{built.workspace_bytes / 2**20:.1f} MiB of fabric memory per rank)"
        )
        return built

    wide_call = WideHopCall(workspace, call.joins, wide_factory, min_rows=min_rows)
    if _wide.SERVED_DIRECT and tep8:
        wide_call.direct_publication = _build_wide_direct(model, call, variants)
    return wide_call


def _build_wide_direct(
    model: MuseSparkOpenModel, call: PostAttnHopCall, variants
) -> "_wide.DirectPublication":
    """``tep8_direct_hop``: the direct publication of the wide hop's two-shot (collective).

    Checked on every layer and agreed over the TP group first: an even layer count, eight
    ranks, and every o_proj on the dense GEMM dispatcher's wide64 split-K (whose kernel has
    the scatter epilogue).

    Raises:
        ValueError: on every rank alike, naming what is missing; nothing has been built then.
    """
    from .kernels.dense_gemms import dispatcher as dense_gemms

    layers = list(model.layers)
    mapping = layers[0].mapping
    reasons = []
    if len(layers) % 2:
        reasons.append(f"{len(layers)} layers: the per-layer parity needs an even count")
    if mapping.tp_size != 8:
        reasons.append(f"tp_size {mapping.tp_size}: the direct wide hop serves 8 ranks")
    if not getattr(_wide, "HAS_SCATTER_GEMM", False):
        reasons.append("no scatter producer (flashinfer's split-K kernel is unavailable)")
    if "o_proj" not in getattr(dense_gemms, "TEP8_WIDE64_SITES", ()):
        reasons.append("o_proj is not on the TEP8 wide64 split-K (tep8_wide64_splitk)")
    if len(call.joins) != len(layers):
        reasons.append(f"{len(call.joins)} post-attention joins for {len(layers)} layers")
    dispatchers = []
    for layer in layers:
        o_proj = layer.self_attn.o_proj
        if not isinstance(o_proj, dense_gemms.MuseSparkOpenTepDenseLinear):
            reasons.append(f"layer {layer.layer_idx}: o_proj is not on the dense GEMM dispatcher")
            continue
        dispatcher = o_proj._low_m_gemm_dispatcher
        if dispatcher.site.role != "o_proj":
            reasons.append(
                f"layer {layer.layer_idx}: the dispatcher's role is {dispatcher.site.role}"
            )
            continue
        dispatchers.append(dispatcher)
    refusal = _tp_agreement.agreed_refusal(
        mapping,
        "[musespark_open] tep8_direct_hop: " + " | ".join(reasons) if reasons else None,
    )
    if refusal is not None:
        raise ValueError(refusal)
    workspace = _wide.WideDirectWorkspace(
        mapping,
        multicast=True,
        variants=variants,
        early_launch=True,
        # hop128 (tep8_direct_hop's MAX_ROWS 128): a 128-row workspace, the pad only up to 64 rows.
        # DIRECT_MAX_ROWS 256 -> a 256-row workspace.
        max_rows=_wide.DIRECT_MAX_ROWS if _wide.DIRECT128 else 64,
        wide_min_rows=_wide.SERVED_DIRECT_WIDE_MIN_ROWS,
        wide_max_rows=_wide.SERVED_DIRECT_WIDE_MAX_ROWS,
        smem_pad=_wide.SERVED_DIRECT_PAD,
        pad_rows=_wide.DIRECT128_PAD_ROWS if _wide.DIRECT128 else (0, 1024),
        # tep8_direct_hop POLL_FIRST: the consumer polls before its dependency wait.
        wait_first=not _wide.DIRECT_POLL_FIRST,
        fb_layout=True,
    )
    wide = None
    if _wide.DIRECT128 and workspace.max_rows == _wide.DIRECT256_MAX_ROWS:
        # A second, 512-row workspace for the 257..512-row steps only.
        wide = _wide.WideDirectWorkspace(
            mapping,
            multicast=True,
            variants=variants,
            early_launch=True,
            max_rows=_wide.DIRECT512_MAX_ROWS,
            wide_min_rows=_wide.SERVED_DIRECT_WIDE_MIN_ROWS,
            wide_max_rows=_wide.SERVED_DIRECT_WIDE_MAX_ROWS,
            smem_pad=_wide.SERVED_DIRECT_PAD,
            pad_rows=_wide.DIRECT128_PAD_ROWS,
            wait_first=not _wide.DIRECT_POLL_FIRST,
            fb_layout=True,
        )
        logger.info(
            f"[musespark_open] tep8_direct_hop: decode steps of {workspace.max_rows + 1}.."
            f"{wide.max_rows} rows publish o_proj directly on a second {wide.max_rows}-row workspace "
            f"(+{wide.workspace_bytes / 2**20:.1f} MiB fabric per rank); the {workspace.max_rows}-row one is unchanged"
        )
    publication = _wide.DirectPublication(workspace, dispatchers, call.joins, wide)
    _wide._DIRECT_PUBLICATION = publication
    mode, stages = _wide.DIRECT128_PRODUCER
    producer = (
        f"; 65..{workspace.max_rows}-row o_proj on the {mode} producer ({stages} stages), "
        f"consumer pad up to {_wide.DIRECT128_PAD_ROWS[1]} rows"
        if _wide.DIRECT128
        else ""
    )
    last = min(_wide.SERVED_DIRECT_ROWS[1], workspace.max_rows)
    logger.info(
        "[musespark_open] tep8_direct_hop: o_proj of decode steps of "
        f"{_wide.SERVED_DIRECT_ROWS[0]}..{last} rows scatters its partial into the "
        f"owners' slots on all {len(layers)} layers (window stride {workspace.peer_stride} B, feature-block "
        f"slots, +{workspace.workspace_bytes / 2**20:.1f} MiB fabric per rank); consumer: early, multicast "
        f"gather, two rows per 512-thread CTA from {_wide.SERVED_DIRECT_WIDE_MIN_ROWS} rows, "
        f"SMEM pad {_wide.SERVED_DIRECT_PAD} B{producer}"
    )
    if _wide.DIRECT_POLL_FIRST:
        logger.info(
            "[musespark_open] tep8_direct_hop POLL_FIRST: the direct consumer polls its scatter / "
            "gather slots before griddepcontrol.wait (the wait moves before the residual load)"
        )
    return publication


def _build_direct_publish(
    model: MuseSparkOpenModel, call: PostAttnHopCall, early_trigger: bool = False
) -> DirectPublish:
    """``attention_output_into_hop``: take the group's direct workspace (collective) for ``call``'s joins.

    Checked first, on every layer, and agreed over the TP group before the workspace's
    collective construction (``tp_agreement.agreed_refusal``, itself collective): an even
    layer count (the per-layer parity), the post-attention hop's multicast transport, and
    every o_proj on the dense GEMM dispatcher with a kernel of the device's
    ``DirectPublish.PRODUCER_FAMILIES`` for ``DirectPublish.ROWS`` rows -- the kernels whose
    epilogue stores are known to publish through the multicast address (flashinfer's
    split-K and direct kernels on sm107; the device is the dense GEMM plan's).
    ``early_trigger`` gives the consumer hop the hop's early trigger placement. Every o_proj site
    then lists ``DirectPublish.ROWS`` in its ``skip_prefetch_rows``. The kernel the published
    o_proj actually runs (cuBLAS picks its own) is checked once the weights are loaded
    (``verify_direct_publish``).

    Raises:
        ValueError: on every rank alike, naming what is missing on which ranks; nothing
            has been built then.
    """
    from .kernels.dense_gemms import dispatcher as dense_gemms
    from .ops.gemm.dense_gemm import parse_kernel

    layers = list(model.layers)
    reasons = []
    if len(layers) % 2:
        reasons.append(f"{len(layers)} layers: the per-layer buffer parity needs an even count")
    if not call.workspace.multicast:
        reasons.append("the post-attention hop runs without the multicast transport")
    if len(call.joins) != len(layers):
        reasons.append(f"{len(call.joins)} post-attention hop joins for {len(layers)} layers")
    dispatchers = []
    producer_families = frozenset()
    for layer in layers:
        o_proj = layer.self_attn.o_proj
        if not isinstance(o_proj, dense_gemms.MuseSparkOpenTepDenseLinear):
            reasons.append(f"layer {layer.layer_idx}: o_proj is not on the dense GEMM dispatcher")
            continue
        dispatcher = o_proj._low_m_gemm_dispatcher
        capability = dispatcher.site.plan.capability
        families = DirectPublish.PRODUCER_FAMILIES.get(capability, frozenset())
        kernel = dispatcher.site.plan.kernels[dispatcher.site.role][DirectPublish.ROWS - 1]
        if dispatcher.site.role != "o_proj" or parse_kernel(kernel)[0] not in families:
            reasons.append(
                f"layer {layer.layer_idx}: o_proj runs {kernel} at {DirectPublish.ROWS} rows, "
                f"not a kernel family that publishes directly on SM {capability} "
                f"({sorted(families)})"
            )
            continue
        dispatchers.append(dispatcher)
        producer_families = families
    refusal = _tp_agreement.agreed_refusal(
        layers[0].mapping,
        "[musespark_open] attention_output_into_hop cannot publish o_proj directly: "
        + " | ".join(reasons)
        if reasons
        else None,
    )
    if refusal is not None:
        raise ValueError(refusal)
    # The o_proj sites' producer policy: a call of the device's producer families stores
    # into the slot, any other call's product is copied there.
    policy = dense_gemms.PublishPolicy("direct_publish", producer_families, _hop.publish_copy)
    for dispatcher in dispatchers:
        dense_gemms.claim_publish(dispatcher, policy)
    variants = sorted(
        {
            (
                float(layer.post_attn_norm.variance_epsilon),
                float(layer.pre_ffn_norm.variance_epsilon),
                bool(layer.add_attn._preqkv_norm_fp32),
            )
            for layer in layers
        }
    )
    workspace = _hop.shared_direct_workspace(
        layers[0].mapping, variants=variants, early_trigger=early_trigger
    )
    # The dense GEMM prefetch of the pool weight, forked after o_proj and joined by the pool GEMM
    # on its side stream, outlasts the shorter consumer hop and then gates the pool GEMM:
    # the published row count forks none.
    dropped = 0
    for dispatcher in dispatchers:
        site = dispatcher.site
        site.skip_prefetch_rows = frozenset(site.skip_prefetch_rows | {DirectPublish.ROWS})
        dropped += int(bool(site.plan.prefetch) and site.next_weight is not None)
    _hop.log_once_direct(len(layers), DirectPublish.ROWS, early_trigger, dropped)
    return DirectPublish(workspace, tuple(dispatchers), call.joins)


#: The row counts the wide direct publication serves: two to four requests' K = 7 verify steps.
WIDE_PUBLISH_ROWS = (16, 24, 32)
#: Whether the published wide row counts fork the o_proj -> pool-weight prefetch: as at 8 rows,
#: the consumer hop ends before the prefetch would, so none is forked.
WIDE_PUBLISH_DROPS_PREFETCH = True


def _build_wide_direct_publish(
    model: MuseSparkOpenModel, call: PostAttnHopCall, early_trigger: bool = False
) -> Tuple[Optional[DirectPublish], Optional[str]]:
    """``attention_output_into_hop`` on the wide TP4 steps (``wide_oproj_publish``).

    On a decode step of ``WIDE_PUBLISH_ROWS`` rows layer ``l``'s o_proj (the ``wide_dense_gemms``
    split-K tactic of the step's rows) stores straight into this rank's ``[rows, 8192]`` slot of
    a 32-row direct transport (``PostAttnDirectWorkspace(max_rows=WIDE_MAX_ROWS)``, buffer
    ``l mod 2``), and the join runs the consumer hop there instead of the wide hop
    (``wide_post_attention_hop``), which would load the partial and publish it itself. Same
    bits: the same tactic writes the same partial; the consumer's rank-order sum and 4-CTA
    boundary are the wide hop's statements (a published ``-0`` adds what the hop's cleared
    ``+0`` adds).

    Collective: every rank of the TP group calls it when the plan carries the lever. Builds
    on the 8-row publication (``call.direct``: its o_proj dispatchers and their producer
    policy) and the wide hop (``call.wide``: the joins take 9..32-row calls); checked first
    and agreed over the group before the workspace's collective construction: TP4, and an
    o_proj kernel of the policy's families at every served row count on every layer. A
    refusal leaves every rank on the wide hop. Returns ``(the wide publication, None)`` or
    ``(None, the agreed refusal)``.
    """
    from .ops.gemm.dense_gemm import parse_kernel

    layers = list(model.layers)
    mapping = layers[0].mapping
    direct = call.direct
    reasons = []
    if direct is None:
        reasons.append("o_proj does not publish its 8-row steps (attention_output_into_hop)")
    if call.wide is None:
        reasons.append("no wide post-attention hop transport (wide_post_attention_hop)")
    tp_size = getattr(mapping, "tp_size", None)
    if tp_size != 4:
        reasons.append(f"the wide direct transport is TP4 only, got TP{tp_size}")
    kernels = {}
    if direct is not None:
        for dispatcher in direct.dispatchers:
            policy = dispatcher.publish_policy
            plan = dispatcher.site.plan
            for rows in WIDE_PUBLISH_ROWS:
                kernel = plan.kernel_for(dispatcher.site.role, rows)
                family = None if kernel is None else parse_kernel(kernel)[0]
                if policy is None or family not in policy.direct:
                    reasons.append(
                        f"layer {dispatcher.site.layer_idx}: o_proj runs {kernel} at {rows} rows, "
                        "not a kernel family that publishes directly "
                        f"({sorted(policy.direct) if policy is not None else []})"
                    )
                kernels[rows] = kernel
            if reasons:
                break
    refusal = _tp_agreement.agreed_refusal(mapping, " | ".join(reasons) if reasons else None)
    if refusal is not None:
        return None, f"{refusal}; the wide steps keep wide_post_attention_hop"
    variants = sorted(
        {
            (
                float(layer.post_attn_norm.variance_epsilon),
                float(layer.pre_ffn_norm.variance_epsilon),
                bool(layer.add_attn._preqkv_norm_fp32),
            )
            for layer in layers
        }
    )
    workspace = _hop.shared_direct_workspace(
        mapping, variants=variants, early_trigger=early_trigger, max_rows=_hop.WIDE_MAX_ROWS
    )
    dropped = 0
    if WIDE_PUBLISH_DROPS_PREFETCH:
        for dispatcher in direct.dispatchers:
            site = dispatcher.site
            site.skip_prefetch_rows = frozenset(site.skip_prefetch_rows | set(WIDE_PUBLISH_ROWS))
            dropped += int(bool(site.plan.prefetch) and site.next_weight is not None)
    described = ", ".join(f"{kernels[rows]}@{rows}" for rows in WIDE_PUBLISH_ROWS)
    _hop.log_once_wide_direct(len(layers), WIDE_PUBLISH_ROWS, described, dropped)
    return DirectPublish(workspace, direct.dispatchers, call.joins, rows=WIDE_PUBLISH_ROWS), None


def _check_wide_publication(direct: DirectPublish, o_proj, rows: int) -> str:
    """Layer 0's real dispatcher publishes a ``rows``-row product into the wide transport's
    slot 0 inside a capture that is never replayed; the workspace checks the captured kernel
    (``check_producer``, collective). Returns its name."""
    dispatcher = direct.dispatchers[0]
    slot = direct.slots_by_rows[rows][0]
    weight = o_proj.weight
    x = torch.zeros(rows, int(weight.shape[1]), dtype=weight.dtype, device=weight.device)
    site = dispatcher.site

    def publish() -> None:
        dispatcher.publish = slot
        # The capture holds the producer only: no prefetch fork at the checked row count.
        skipped = site.skip_prefetch_rows
        site.skip_prefetch_rows = frozenset(skipped | {rows})
        try:
            with torch.inference_mode():
                dispatcher.apply(o_proj, x, weight, None)
        finally:
            dispatcher.publish = None
            site.skip_prefetch_rows = skipped

    def warm() -> None:
        # The same kernel, disarmed, into a fresh output: library state and a flashinfer
        # kernel's compilation happen outside the capture.
        with torch.inference_mode():
            dispatcher.apply(o_proj, x, weight, None)

    return direct.workspace.check_producer(publish, warm)


def verify_direct_publish(text_model: MuseSparkOpenModel) -> str:
    """``attention_output_into_hop``, once the weights are final: the kernel the published o_proj runs.

    The protocol needs the producer to store each output element exactly once, with no
    reduction through the output (``PostAttnDirectWorkspace``). cuBLAS picks its kernel by
    heuristic, so the build's check of the dense GEMM plan's family cannot see it. Here layer
    0's real dispatcher publishes a ``DirectPublish.ROWS``-row product of its real weight into slot 0
    inside a CUDA graph capture -- as the decode graph does -- that is never replayed (so
    nothing is published), and ``PostAttnDirectWorkspace.check_producer`` reads what was
    captured. Collective; the shell's ``load_weights`` calls it before any graph is
    captured. Returns the kernel's name.

    Raises:
        ValueError: on every rank, if the direct publication was not built, or any rank's
            capture is not exactly one kernel of the device's ``post_attn_hop.VALIDATED_PRODUCERS``.
    """
    call = getattr(text_model, "_post_attn_hop", None)
    direct = getattr(call, "direct", None)
    if direct is None:
        raise ValueError(
            "[musespark_open] attention_output_into_hop is planned but the model has no direct publication"
        )
    o_proj = text_model.layers[0].self_attn.o_proj
    dispatcher = direct.dispatchers[0]
    slot = direct.slots[0]
    weight = o_proj.weight
    x = torch.zeros(
        DirectPublish.ROWS, int(weight.shape[1]), dtype=weight.dtype, device=weight.device
    )

    def publish() -> None:
        dispatcher.publish = slot
        try:
            with torch.inference_mode():
                dispatcher.apply(o_proj, x, weight, None)
        finally:
            dispatcher.publish = None

    def warm() -> None:
        # The same kernel, disarmed, into a fresh output: library state and a flashinfer
        # kernel's compilation happen outside the capture.
        with torch.inference_mode():
            dispatcher.apply(o_proj, x, weight, None)

    name = direct.workspace.check_producer(publish, warm)
    wide = getattr(call, "wide_direct", None)
    if wide is not None:
        # The wide publication's tactics (one per served row count), the same check.
        for rows in wide.rows:
            _check_wide_publication(wide, o_proj, rows)
    return name


def _raise_refusal(reason: Optional[str], path: str) -> None:
    """Raise ``ValueError`` naming ``path`` when ``reason`` is not None."""
    if reason is not None:
        raise ValueError(f"[musespark_open] {path} cannot run: {reason}")


@dataclasses.dataclass
class AdoptedLayers:
    """What ``adopt_model`` installed, which the core keeps as its attributes."""

    finalize_transport: Optional[object]
    decode_attention: Optional[DecodeAttentionPlan]
    dense_gemm_plan: Optional[object]
    layer_kwargs: dict
    post_attn_hop: Optional[PostAttnHopCall]
    norm_gate_trigger: Optional[str]
    swa_block: Optional[object]
    unpool_direct: Optional[object]
    pool_direct: Optional[object]
    qkv_prefetch: Optional[object]
    router_gemm: Optional[object] = None
    wide_moe_allreduce: Optional[object] = None
    wide_hop: Optional[WideHopCall] = None
    published_projections: Optional[object] = None
    finalize_two_shot: Optional[object] = None
    batch_dense_gemms: Optional[object] = None
    row_owner_moe: Optional[object] = None


def adopt_model(
    model: MuseSparkOpenModel,
    plan: "_dispatch.Plan",
    compute_capability: Optional[Tuple[int, int]] = None,
) -> AdoptedLayers:
    """Install ``plan``'s layer-level fast paths on the built-in text model, in install order.

    ``compute_capability`` is the GPU architecture the composition was decided for; with
    a fast path of ``_attention.TRTLLM_GEN_DECODE_PATHS`` planned it selects the decode
    FMHA library of every layer (``_attention.select_decode_fmha``), which refuses any
    architecture but sm_107 (and None).

    Raises:
        ValueError: if a fast path of the plan cannot run on this model.
    """
    preattn_prep_on = plan.enabled("preattn_prep")
    decode_attention = (
        DecodeAttentionPlan(sliding_window=True, q_fp8=True)
        if plan.enabled("swa_paged_decode")
        else None
    )
    if preattn_prep_on:
        mismatch = _attention._builtin_prep_kernel_mismatch()
        if mismatch is not None:
            raise ValueError(
                "[musespark_open] preattn_prep reproduces flashinfer's CuTe-DSL RMSNorm and cos/sin-cache "
                f"RoPE, which the built-in prep does not run here: {mismatch}"
            )
    dense_gemm_plan = None
    if plan.enabled("dense_gemms"):
        # Imported only when planned: with no fast path the target imports
        # and runs nothing beyond the built-in modules. First of the re-classes, so
        # its configuration refusals leave the model untouched.
        from .kernels.dense_gemms import dispatcher as dense_gemms

        dense_gemm_plan = dense_gemms.install(
            model,
            prefetch=plan.enabled("dense_gemm_prefetch"),
            wide=plan.enabled("wide_dense_gemms"),
        )
    norm_gate_trigger = None
    early_release_on = plan.enabled("boundary_early_release")
    if early_release_on:
        # Imported only when planned, like the other installers.
        from .kernels.boundary_early_release import triggers as pdl_triggers

        norm_gate_trigger = pdl_triggers.NORM_GATE_TRIGGER
    # preattn_prep, swa_paged_decode and boundary_early_release all re-class the
    # attention: one class carries what is planned.
    attention_class = _attention_class(
        preattn_prep_on, decode_attention, norm_gate_trigger is not None
    )
    swa_block = None
    if plan.enabled("swa_block"):
        # Imported only when planned; swa_block wraps whatever class the attention
        # re-classes above picked.
        from .kernels.swa_block import attention as swa_attention_block

        long_keys = long_rows = 0
        if plan.enabled("swa_block_long_splits"):
            # swa_block_long_splits: decode steps of MIN_ROWS rows or more on KEYS-key splits.
            from .ops.attention.swa_block import LONG_SPLIT_KEYS

            long_keys = int(plan.param("swa_block_long_splits", "KEYS"))
            long_rows = int(plan.param("swa_block_long_splits", "MIN_ROWS"))
            fits = long_keys in LONG_SPLIT_KEYS
            plan.installed(
                "swa_block_long_splits",
                fits,
                f"KEYS={long_keys} is not one of {LONG_SPLIT_KEYS}",
            )
            if not fits:
                long_keys = long_rows = 0
        swa_block = swa_attention_block.SwaBlockPlan(
            fused_prep=True,
            fused_gate=True,
            long_split_keys=long_keys,
            long_split_min_rows=long_rows,
        )
        attention_class = swa_attention_block.attention_class(attention_class)
    if attention_class is not None:
        # Every layer is checked before any is re-classed: a refusal changes nothing.
        for layer in model.layers:
            attention_class.check(layer.self_attn)
        for layer in model.layers:
            attention_class.adopt(layer.self_attn)
    if plan.enabled("context_prep"):
        # context_prep depends on preattn_prep, so every attention is a
        # MuseSparkOpenTepAttention by now; the later mixins keep the instance attribute.
        for layer in model.layers:
            layer.self_attn._zero_padded_rows = True
            if plan.enabled("context_prep_rows_vec"):
                layer.self_attn._context_prep_row_vec = True
        logger.info(
            "[musespark_open] context_prep: context steps' pre-attention prep in one launch on "
            f"all {len(model.layers)} layers; a replayed prefill graph's padded rows get a zero "
            "attention output"
        )
    if any(plan.enabled(path) for path in _attention.TRTLLM_GEN_DECODE_PATHS):
        # The full-attention paths below intercept the trtllm-gen FMHA's decode call, and
        # every attention path reads its KV-pool page bound.
        selected = _attention.select_decode_fmha(model.layers, compute_capability)
        if selected:
            logger.info(
                f"[musespark_open] decode FMHA: flashinfer trtllm-gen FMHA selected for the decode "
                f"steps of {selected} of {len(model.layers)} layers on "
                f"sm{_dispatch.sm_of(compute_capability)}; prefill and mixed steps keep the "
                "built-in selection"
            )
    if plan.enabled("full_attention_prep_append"):
        # After every attention re-class: the prep append puts its mixin in front of
        # whatever class the full-attention layers carry by now.
        from .kernels.full_attention_prep_append import attention as full_attention

        full_attention.install(model)
        if plan.enabled("dense_gemm_prefetch"):
            # The full-attention layers' QKV site forks no attention output
            # prefetch behind the folded prep.
            full_attention.drop_o_proj_prefetch(model)
    if plan.enabled("full_attention_split_kv"):
        # After the prep append: the split-KV mixin goes in front of the prep append's on
        # the full-attention layers.
        # Its refusal is agreed over the TP group: collectives follow in this install.
        from .kernels.full_attention_split_kv import attention as split_kv_attention

        _tp_agreement.agreed_install(
            model.layers[0].mapping, lambda: split_kv_attention.install(model)
        )
        # The split-KV layers launch the kernel's spill-free build; agreed like the install.
        _tp_agreement.agreed_install(
            model.layers[0].mapping, lambda: split_kv_attention.install_spill_free(model)
        )
    if plan.enabled("full_attention_prep_fold"):
        # After split-KV: the prep fold's mixin goes in front of split-KV's on the
        # full-attention layers. Its refusal is agreed over the TP group, as split-KV's.
        from .kernels.full_attention_prep_fold import attention as prep_fold_attention

        _tp_agreement.agreed_install(
            model.layers[0].mapping, lambda: prep_fold_attention.install(model)
        )
    if plan.enabled("wide_full_attention"):
        # After the prep append and split-KV: their mixins take steps of 2..4 sequences too.
        full_attention.install_multi(model)
    if plan.enabled("multi_request_split_kv"):
        # After every other attention re-class but multi_request_prep_append's: its mixin
        # goes in front of them and acts only on decode steps of two or more sequences, where
        # it swaps the decode FMHA launch (``intercepting``). Agreed like split-KV's. With
        # wide_full_attention the fold owns steps of 2..MAX_REQUESTS sequences, so this
        # path takes the steps above them.
        from .kernels.multi_request_split_kv import attention as multi_request_attention
        from .ops.attention.preattn_prep_append import MAX_REQUESTS as _WIDE_MAX_REQUESTS

        min_requests = _WIDE_MAX_REQUESTS + 1 if plan.enabled("wide_full_attention") else 2
        _tp_agreement.agreed_install(
            model.layers[0].mapping,
            lambda: multi_request_attention.install(
                model, sliding=multi_request_attention.SLIDING_LAYERS, min_requests=min_requests
            ),
        )
    # tep8_wide64_splitk PREP_FOLD: the 2-CTA QKV launch runs multi_request_prep_append's prep.
    prep_fold = bool(
        plan.enabled("tep8_wide64_splitk") and plan.param("tep8_wide64_splitk", "PREP_FOLD")
    )
    if prep_fold and not plan.enabled("multi_request_prep_append"):
        raise ValueError(
            "[musespark_open] MUSESPARK_OPEN_LEVER_TEP8_WIDE64_SPLITK__PREP_FOLD folds "
            "multi_request_prep_append's decode prep into the QKV launch; that lever is off"
        )
    if plan.enabled("multi_request_prep_append"):
        # After every other attention re-class: its mixin goes in front of all of them and
        # acts only on decode steps of two or more sequences, where it swaps the generation
        # preprocess (``eliding``); the two swaps nest in either order. Agreed like the prep
        # fold's.
        from .kernels.multi_request_prep_append import attention as multi_request_append

        min_seqs = multi_request_append.MIN_SEQS
        if plan.enabled("wide_full_attention") or plan.enabled("wide_swa_block"):
            # Those paths fold the append of steps of two to MULTI_MAX_REQUESTS
            # sequences in their own calls; the prep append takes the larger steps.
            from .ops.attention.full_attention_split_kv import MULTI_MAX_REQUESTS as _full_multi_max
            from .ops.attention.swa_block import MULTI_MAX_REQUESTS as _swa_multi_max

            min_seqs = 1 + max(_full_multi_max, _swa_multi_max)
        # packed_prep_append: calls of its MIN_ROWS rows or more on the packed kernel.
        packed_min_rows = (
            plan.param("packed_prep_append", "MIN_ROWS")
            if plan.enabled("packed_prep_append")
            else None
        )
        _tp_agreement.agreed_install(
            model.layers[0].mapping,
            lambda: multi_request_append.install(model, min_seqs, packed_min_rows, prep_fold),
        )
    if preattn_prep_on:
        logger.info(
            f"[musespark_open] preattn_prep: fused pre-attention prep on the decode path of all "
            f"{len(model.layers)} layers (steps of at most {_PREATTN_PREP_MAX_ROWS} rows)"
        )
    if decode_attention is not None:
        sliding = sum(1 for layer in model.layers if layer.self_attn.is_sliding)
        logger.info(
            f"[musespark_open] swa_paged_decode: decode attention plan {decode_attention} over {sliding} "
            f"sliding-window and {len(model.layers) - sliding} full-attention layers"
        )
    if swa_block is not None:
        swa_attention_block.log_installed(model.layers, swa_block)
        if plan.enabled("wide_swa_block"):
            # swa_blocks_per_program: the split geometry of 2..4-sequence steps by their count.
            # batch_swa_block: TP4 decode steps of five to MAX_REQUESTS requests too, which the
            # prep append then leaves to swa_block; with O_PROJ_PREFETCH the split grid asks
            # the L2 for the o_proj weight.
            batch = (
                {
                    "max_requests": int(plan.param("batch_swa_block", "MAX_REQUESTS")),
                    "o_proj_prefetch": bool(plan.param("batch_swa_block", "O_PROJ_PREFETCH")),
                }
                if plan.enabled("batch_swa_block")
                else {}
            )
            swa_attention_block.install_multi(
                model,
                swa_attention_block.AUTO if plan.enabled("swa_blocks_per_program") else 1,
                **batch,
            )
    if plan.enabled("mixed_step_gen_rows"):
        # After every other attention re-class and after select_decode_fmha: the mixin goes
        # in front of all of them and acts only on mixed steps, which none of the others
        # intercept. Agreed like multi_request_split_kv's.
        from .kernels.mixed_step_gen_rows import attention as mixed_step_gen_rows

        _tp_agreement.agreed_install(
            model.layers[0].mapping, lambda: mixed_step_gen_rows.install(model)
        )
    # fmk_context_fmha's v5.3 params (SWA, PREP_APPEND, SHADOW, EX2_EMU, APPEND; all default 0)
    # select the v5.3 library (kernels/fmk_context_fmha/attention_v53: its dual-MMA context FMHA build,
    # ops/attention/context_fmha_fmk_v53); with all of them 0 the lever runs this target's library.
    fmk_v53 = plan.enabled("fmk_context_fmha") and any(
        int(plan.param("fmk_context_fmha", key))
        for key in ("SWA", "PREP_APPEND", "SHADOW", "EX2_EMU", "APPEND")
    )
    if plan.enabled("fmk_context_fmha") and fmk_v53:
        # As below, on the v5.3 library and its kernel.
        from .kernels.fmk_context_fmha import attention_v53 as fmk_context_fmha_v53

        try:
            _tp_agreement.agreed_install(
                model.layers[0].mapping,
                lambda: fmk_context_fmha_v53.install(
                    model,
                    compute_capability,
                    pure_context=bool(plan.param("fmk_context_fmha", "PURE_CONTEXT")),
                    swa=bool(plan.param("fmk_context_fmha", "SWA")),
                    prep_append=bool(plan.param("fmk_context_fmha", "PREP_APPEND")),
                    shadow=int(plan.param("fmk_context_fmha", "SHADOW")),
                    ex2_emu=int(plan.param("fmk_context_fmha", "EX2_EMU")),
                    append=bool(plan.param("fmk_context_fmha", "APPEND")),
                ),
            )
        except ValueError as refusal:
            plan.installed("fmk_context_fmha", False, str(refusal))
        else:
            plan.installed("fmk_context_fmha", True)
    elif plan.enabled("fmk_context_fmha"):
        # After mixed_step_gen_rows, whose context-phase library it replaces; agreed like
        # it. The installer checks every layer before it changes any, so a refusal leaves
        # the model on mixed_step_gen_rows' library.
        from .kernels.fmk_context_fmha import attention as fmk_context_fmha

        try:
            _tp_agreement.agreed_install(
                model.layers[0].mapping,
                lambda: fmk_context_fmha.install(
                    model,
                    compute_capability,
                    pure_context=bool(plan.param("fmk_context_fmha", "PURE_CONTEXT")),
                ),
            )
        except ValueError as refusal:
            plan.installed("fmk_context_fmha", False, str(refusal))
        else:
            plan.installed("fmk_context_fmha", True)
    if plan.enabled("fmk_pure_context_fmha") and fmk_v53:
        # The v5.3 library serves pure context steps itself (PURE_CONTEXT); this library
        # would share no workspace or plan with it.
        plan.installed(
            "fmk_pure_context_fmha",
            False,
            "fmk_context_fmha runs the v5.3 library (a v5.3 param is set), which serves pure "
            "context steps itself (PURE_CONTEXT)",
        )
    elif plan.enabled("fmk_pure_context_fmha"):
        # After fmk_context_fmha, whose workspace and step plan it shares when that is
        # installed; it needs only the thop fallback. Agreed like it; a refusal leaves the
        # pure context steps on the thop op.
        from .kernels.fmk_context_fmha import attention as fmk_context_fmha

        try:
            _tp_agreement.agreed_install(
                model.layers[0].mapping,
                lambda: fmk_context_fmha.install_pure_context(model, compute_capability),
            )
        except ValueError as refusal:
            plan.installed("fmk_pure_context_fmha", False, str(refusal))
        else:
            plan.installed("fmk_pure_context_fmha", True)
    if plan.enabled("ctx_bf16_moe_tile"):
        from .ops import bf16_moe_tile

        plan.installed(
            "ctx_bf16_moe_tile",
            bf16_moe_tile.install(min_tokens=int(plan.param("ctx_bf16_moe_tile", "MIN_TOKENS"))),
        )
    if plan.enabled("ctx_gemm_pin"):
        # Every layer's replicated MoE pooler / unpooler: a pinned shape runs cuBLASLt's pinned
        # algorithm (ops/cublaslt_pin), any other call the Linear as before.
        from .ops import cublaslt_pin

        pinned = 0
        for layer in model.layers:
            ff = getattr(layer, "feed_forward", None)
            for name in ("pooler", "unpooler"):
                module = getattr(ff, name, None)
                if module is None or getattr(module, "_cublaslt_pinned", False):
                    continue

                def _forward(x, *args, _orig=module.forward, _m=module, **kw):
                    if not args and not kw:
                        y = cublaslt_pin.pinned_linear(x, _m.weight)
                        if y is not None:
                            return y
                    return _orig(x, *args, **kw)

                module.forward = _forward
                module._cublaslt_pinned = True
                pinned += 1
        logger.info(
            f"[musespark_open] ctx_gemm_pin: {pinned} pooler / unpooler projections pin {sorted(cublaslt_pin.PINS)}"
        )
        plan.installed("ctx_gemm_pin", True)
    layer_kwargs = {}
    if plan.enabled("projection_gathers"):
        # Imported only when planned: with no fast path the target imports
        # and runs nothing beyond the built-in modules.
        from .kernels.projection_gathers import gathers as projection_gathers

        layer_kwargs = projection_gathers.install(model, unpool=True, pool=True)
    # The site decision is agreed over the TP group, so every rank raises alike.
    _refuse_unfused_sites(layer_kwargs, plan)
    # After projection_gathers: moe_prologue re-classes its MoE as the one-chain prologue.
    if plan.enabled("moe_prologue"):
        from .kernels.moe_prologue import prologue as moe_prologue

        # edge_bf16_moe_front: the BF16-expert layers' decode front through the routed chain.
        installed = moe_prologue.install(model, bf16_front=plan.enabled("edge_bf16_moe_front"))
        # None installed (the pool site not fused) is agreed over the TP group inside
        # install, before the prologue's inbox is built, so every rank raises alike.
        _refuse_uninstalled_prologue(installed)
        # The router fork: its refusals (PDL off, a stream not created) are agreed over
        # the TP group.
        moe_prologue.install_router_fork(model)
    # After the router fork (whose side stream its router shard runs on): wide_prologue hands
    # every prologue MoE and post-FFN join its wide inbox. Its refusal is agreed over the TP
    # group before the inboxes' collective construction.
    if plan.enabled("wide_prologue"):
        from .kernels.wide_prologue import prologue as wide_prologue

        wide_prologue.install(
            model,
            router_rows=plan.enabled("wide_router_per_row"),
            direct=plan.enabled("wide_direct_transports"),
        )
    router_gemm = None
    if plan.enabled("router_gemm"):
        # After moe_prologue and the router fork, which check the MoE class they re-class:
        # the router GEMM's mixin goes in front of whatever class the MoE has. The paths
        # installed later that ask for the prologue MoE (pool_into_route,
        # early_expert_ids) take a subclass of it. Agreed like the attention installs.
        from .kernels.router_gemm import router as _router_gemm

        # Where wide_prologue serves the 16..32-row steps' router, the op starts above them.
        min_rows = (
            _router_gemm.WIDE_PROLOGUE_MIN_ROWS
            if plan.enabled("wide_prologue")
            else _router_gemm.MIN_ROWS
        )
        # router_staged_epilogue: the GEMM's partials through shared memory (same bits).
        staged = "bulk" if plan.enabled("router_staged_epilogue") else None
        # The row cap: the op's MAX_ROWS, raised on a wide generation server (plan.row_cap).
        router_max_rows = plan.row_cap()
        router_gemm = _tp_agreement.agreed_install(
            model.layers[0].mapping,
            lambda: _router_gemm.install(model, min_rows, staged, router_max_rows),
        )
    if plan.enabled("pool_gemm_pin"):
        # The pool GEMM of the ROWS decode row counts on the pinned cuBLASLt algorithm (same
        # bits). After dense_gemms: its mixin goes in front of whatever class each MoE's pool
        # Linear has (dense_gemms' re-class included). Its refusals (device, library version,
        # algorithm not listed or not runnable) are agreed over the TP group.
        from .kernels.pool_gemm_pin import pin as _pool_gemm_pin

        pool_rows = tuple(plan.param("pool_gemm_pin", "ROWS"))
        _tp_agreement.agreed_install(
            model.layers[0].mapping, lambda: _pool_gemm_pin.install(model, pool_rows)
        )
    if plan.enabled("dense_gemm_pin"):
        # The SITES dense projections of their pinned decode row bands on pinned cuBLASLt
        # algorithms (same bits). After dense_gemms: its mixin goes in front of whatever class
        # each site's Linear has. Its refusals (device, library version, an algorithm not
        # listed or not runnable) are agreed over the TP group.
        from .kernels.dense_gemm_pin import pin as _dense_gemm_pin

        dense_sites = tuple(plan.param("dense_gemm_pin", "SITES"))
        if "pool" in dense_sites and plan.enabled("pool_gemm_pin"):
            raise ValueError(
                "[musespark_open] dense_gemm_pin SITES pool and pool_gemm_pin both pin the "
                "pool GEMM; set one of them"
            )
        _tp_agreement.agreed_install(
            model.layers[0].mapping, lambda: _dense_gemm_pin.install(model, dense_sites)
        )
    # The capture layers whose boundary writes the DFlash capture (capture_fold): no
    # plain capture copy follows their boundary, so boundary_early_release converts
    # their QKV edge too.
    capture_folded = frozenset()
    if plan.enabled("capture_fold"):
        from .kernels.capture_fold import fold as capture_fold

        spec_config = getattr(getattr(model, "model_config", None), "spec_config", None)
        installed = capture_fold.install(model, spec_config, wide=plan.enabled("wide_capture_fold"))
        layer_kwargs = dict(layer_kwargs, **installed)
        if installed:
            capture_folded = capture_fold.folded_layers(model, spec_config)
    if plan.enabled("multi_request_ffn_join"):
        # After projection_gathers, whose post-FFN join offers its built-in fallback to the op
        # first; capture_fold (installed or not) asks the op which calls store the capture, and
        # the op takes only those (its install defaults: 33..768 rows, clusters of 4, capture
        # layers only). The kernel is local (no collective); its refusal (a join class, an
        # NVRTC failure) is agreed over the TP group so every rank raises alike.
        from .kernels.multi_request_ffn_join import join as _mr_ffn_join
        from .kernels.projection_gathers.gathers import MuseSparkOpenTepGatedResidual

        _tp_agreement.agreed_install(
            model.layers[0].mapping,
            lambda: _mr_ffn_join.install(
                model,
                pdl=bool(_tp_agreement.LAUNCH_PDL),
                join_class=MuseSparkOpenTepGatedResidual,
            ),
            refusals=(ValueError, RuntimeError),
        )
    # post_attention_hop reads each layer (any MuseSparkOpenDecoderLayer, the
    # projection_gathers re-class included) and re-classes only add_attn, which no
    # other fast path touches.
    post_attn_hop = (
        _build_post_attn_hop(
            model,
            early_trigger=True,
            stale_poll=True,
            wide=plan.enabled("wide_post_attention_hop"),
        )
        if plan.enabled("post_attention_hop")
        else None
    )
    if early_release_on:
        # After projection_gathers (whose boundary class it reads) and dense_gemms
        # (whose prefetch it trims).
        converted, kept = pdl_triggers.install_boundary_triggers(
            model, pdl_triggers.capture_layers(model) - capture_folded
        )
        _refuse_unconverted_edges(converted, kept, len(model.layers))
        dropped = pdl_triggers.drop_converted_prefetches(
            model, dense_gemm_plan, qkv=bool(converted), wide_qkv=_wide_qkv_setting(plan)
        )
        pdl_triggers.log_installed(
            len(model.layers),
            converted,
            kept,
            norm_gate_trigger is not None,
            dropped,
        )
    qkv_prefetch = None
    if plan.enabled("next_qkv_prefetch"):
        # After dense_gemms (whose plan carries the fork) and boundary_early_release
        # (which converts the edges). Its refusal is agreed over the TP group: the
        # unpool_into_boundary, finalize_transport and attention_output_into_hop
        # collectives follow.
        from .kernels.next_qkv_prefetch import prefetch as _qkv_prefetch

        wide_qkv = _wide_qkv_setting(plan)
        qkv_prefetch = _tp_agreement.agreed_install(
            model.layers[0].mapping,
            lambda: _qkv_prefetch.install(model, dense_gemm_plan, wide=wide_qkv),
        )
        if plan.enabled("wide_qkv_prefetch"):
            # The dense_gemms plan is the same on every rank, so is this outcome.
            plan.installed(
                "wide_qkv_prefetch",
                bool(_qkv_prefetch.wide_fork_rows(dense_gemm_plan)),
                "no wide QKV kernel of the dense_gemms plan stages its weight before its wait",
            )
    unpool_direct = None
    if plan.enabled("unpool_into_boundary"):
        # After projection_gathers (whose join it re-classes), dense_gemms (whose
        # dispatcher publishes), boundary_early_release (whose trigger it keeps) and
        # capture_fold (whose capture it keeps).
        from .kernels.unpool_into_boundary import boundary as _unpool_direct

        unpool_direct = _unpool_direct.install(
            model, dense_gemm_plan, layer_kwargs, capture_folded, mapping=model.layers[0].mapping
        )
    pool_direct = None
    if plan.enabled("pool_into_route"):
        # After dense_gemms (whose pool dispatcher publishes) and the router fork
        # (whose side stream the router's publish twin runs on). Its refusal is agreed
        # over the TP group before the workspace's collective construction; the sites,
        # which need the loaded placement and the early expert ids, follow in
        # install_loaded_features.
        from .kernels.pool_into_route import route as _pool_direct

        pool_direct = _pool_direct.install(model, dense_gemm_plan, mapping=model.layers[0].mapping)
    if plan.enabled("wide_direct_transports"):
        # Both transports' wide layouts follow construction-time state wide_prologue.install
        # agreed over the TP group, so every rank reports the same.
        unbuilt = [
            name
            for name, built in (
                ("pool_into_route", pool_direct),
                ("unpool_into_boundary", unpool_direct),
            )
            if built is None or built.wide_workspace is None
        ]
        plan.installed(
            "wide_direct_transports",
            not unbuilt,
            "no wide direct transport on " + ", ".join(unbuilt),
        )
    if plan.enabled("wide_capture_fold"):
        # The capture of a wide step is stored only by a boundary armed on the wide direct
        # transport, built (or not) from the same agreed state on every rank.
        plan.installed(
            "wide_capture_fold",
            unpool_direct is not None and unpool_direct.wide_workspace is not None,
            "no wide direct transport on unpool_into_boundary",
        )
    # finalize_transport replaces only the object every MoE layer calls its fused
    # finalize on, whatever class the MoE has.
    finalize_transport = None
    if plan.enabled("finalize_transport"):
        # Imported only when planned: with no fast path the target imports
        # and runs nothing beyond the built-in modules.
        from .kernels.finalize_transport import transport as _finalize_transport

        finalize_transport = _finalize_transport.install(
            model, wide=plan.enabled("wide_finalize_transport")
        )
    wide_moe_allreduce = None
    if plan.enabled("wide_moe_allreduce"):
        # Replaces only the module every MoE layer reduces its unfused output with;
        # DecodeTarget arms it around a decode forward of 129..1024 rows. Its refusal
        # is agreed over the TP group before the MNNVL workspace's collective
        # construction.
        from .kernels.wide_moe_allreduce import allreduce as _wide_moe_allreduce

        _tp_agreement.agreed_install(
            model.layers[0].mapping, lambda: _wide_moe_allreduce.check(model)
        )
        wide_moe_allreduce = _wide_moe_allreduce.install(model)
    finalize_two_shot = None
    if plan.enabled("finalize_two_shot"):
        # After finalize_transport, whose workspace it wraps (every layer shares it), and
        # wide_moe_allreduce, which stays the reduce of every unarmed unfused finalize.
        # DecodeTarget arms it around a decode forward of 64..MAX_ROWS rows (512, raised on a
        # wide generation server: plan.row_cap). Its refusal and its row cap are agreed over
        # the TP group before the workspace's collective construction.
        from .kernels.finalize_two_shot import install as _finalize_two_shot

        finalize_max_rows = plan.row_cap()

        def _finalize_refusal() -> None:
            _finalize_two_shot.check_max_rows(finalize_max_rows)
            _raise_refusal(_finalize_two_shot.refusal(model), "finalize_two_shot")

        _tp_agreement.agreed_install(model.layers[0].mapping, _finalize_refusal)
        finalize_two_shot = _finalize_two_shot.install(model, finalize_max_rows)
    if plan.enabled("attention_output_into_hop"):
        # After dense_gemms (its o_proj dispatchers) and post_attention_hop (its joins).
        post_attn_hop.direct = _build_direct_publish(model, post_attn_hop, early_trigger=True)
        if plan.enabled("wide_oproj_publish"):
            # The wide steps' publication (a collective agreement on every rank).
            post_attn_hop.wide_direct, refusal = _build_wide_direct_publish(
                model, post_attn_hop, early_trigger=True
            )
            plan.installed("wide_oproj_publish", refusal is None, refusal or "")
    wide_hop = None
    if plan.enabled("multi_request_post_attention_hop"):
        # After post_attention_hop, whose joins it arms on 9..1024-row decode steps.
        # hop_cluster_split: the calls of its ROWS run a row on CLUSTER CTAs (same bits).
        split = plan.enabled("hop_cluster_split")
        wide_hop = _build_wide_hop(
            model,
            post_attn_hop,
            cluster=plan.param("hop_cluster_split", "CLUSTER") if split else _wide.CLUSTER,
            cluster_rows=(
                _wide.cluster_rows_of(plan.param("hop_cluster_split", "ROWS")) if split else None
            ),
        )
    row_owner_moe = None
    if plan.enabled("row_owner_moe"):
        # After the wide hop, the router GEMM and the two-shot finalize, whose decode calls of
        # its ROWS it reproduces per owner row (DecodeTarget arms it only where they are armed).
        # Its refusal is agreed over the TP group before the island's collective construction.
        from .kernels.row_owner_moe import island as _row_owner_moe

        owner_rows = tuple(plan.param("row_owner_moe", "ROWS"))
        owner_cap = plan.row_cap()
        _tp_agreement.agreed_install(
            model.layers[0].mapping,
            lambda: _raise_refusal(
                _row_owner_moe.refusal(model, owner_rows, owner_cap), "row_owner_moe"
            ),
        )
        row_owner_moe = _row_owner_moe.build(model, owner_rows)
    published_projections = None
    if plan.enabled("projection_publish"):
        # After projection_gathers, whose MoE and join classes carry its hooks. Its refusal is
        # agreed over the TP group before the collective communicator split; the transports
        # are built at the first armed (eager) forward.
        from .kernels.projection_publish import publish as _projection_publish

        _tp_agreement.agreed_install(
            model.layers[0].mapping, lambda: _projection_publish.check(model, layer_kwargs)
        )
        published_projections = _projection_publish.install(model)
    batch_dense_gemms = None
    if plan.enabled("batch_dense_gemms"):
        # After dense_gemms (whose re-classed projections and plan it arms) and every
        # attention re-class (it hands each attention the switch its PDL norm-gate reads).
        from .kernels.batch_dense_gemms import chain as _batch_dense_gemms

        batch_dense_gemms = _batch_dense_gemms.install(model, dense_gemm_plan)
    return AdoptedLayers(
        finalize_transport=finalize_transport,
        decode_attention=decode_attention,
        dense_gemm_plan=dense_gemm_plan,
        layer_kwargs=layer_kwargs,
        post_attn_hop=post_attn_hop,
        norm_gate_trigger=norm_gate_trigger,
        swa_block=swa_block,
        unpool_direct=unpool_direct,
        pool_direct=pool_direct,
        qkv_prefetch=qkv_prefetch,
        router_gemm=router_gemm,
        wide_moe_allreduce=wide_moe_allreduce,
        wide_hop=wide_hop,
        published_projections=published_projections,
        finalize_two_shot=finalize_two_shot,
        batch_dense_gemms=batch_dense_gemms,
        row_owner_moe=row_owner_moe,
    )
