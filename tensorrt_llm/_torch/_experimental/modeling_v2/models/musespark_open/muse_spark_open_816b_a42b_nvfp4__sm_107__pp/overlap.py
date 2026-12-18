# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Overlapped stage boundaries for the pp4 context stages: which work may cross a boundary, what
it costs, and the per-micro-batch cut. Pure (no torch), so the plan and the policy are decided and
tested on any host.

**The movable unit.** A decoder layer is an attention half (pre-QKV norm, attention, the
post-attention residual join and the pre-FFN norm) and a feed-forward half (the MoE, the
post-FFN residual join and the next layer's pre-QKV norm). Only the attention half reads or
writes the KV cache. So the feed-forward half of a stage's *last* layer can run on the next
stage without moving any KV: the boundary then carries the FP32 residual after the attention
join and the BF16 pre-FFN norm output instead of the FP32 residual after the layer and the BF16
pre-QKV norm output of the next layer -- tensors of the same shapes and dtypes. The receiving
stage runs the same feed-forward half with the same modules and weights, so the stage outputs
are bit for bit those of the unmoved split. The equal-full-attention rule of
``stages.partition_refusal`` is untouched: the attention half, and with it every layer's KV,
stays on the stage ``pp_partition`` gives it.

Two modes per boundary (``MUSESPARK_OPEN_PP_OVERLAP``, see ``parse_overlap_knob``):

* ``handoff`` (static): the feed-forward half of the boundary layer always runs downstream. The
  weights move with it; no stage holds a copy. This is a half-layer step of ``pp_partition``.
* ``dynamic``: both stages hold the boundary layer's feed-forward weights, and the upstream
  stage picks the cut per micro-batch (``CutPolicy``) and ships the state at that cut. The
  downstream copy costs one MoE layer of weights (``ffn_weight_bytes``), which comes out of
  that stage's KV pool; the KV cache manager syncs every stage's resumable capacity to the
  smallest stage (``kv_capacity_effect``).

Refused boundaries (``OverlapPlan.refusals``): a boundary layer that is one of the DFlash
drafter's target layers (its capture is taken at the layer's output, which would then be
produced on the other stage while ``dflash_context.route`` assigns it to this one), and a stage
that would be left without a whole layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

#: The knob: ``off`` (default) / ``handoff:<b>[,<b>...]`` / ``dynamic:<b>[,<b>...]`` where
#: ``<b>`` is a boundary index (boundary ``i`` sits between stage ``i`` and stage ``i + 1``).
KNOB = "MUSESPARK_OPEN_PP_OVERLAP"
MODES = ("handoff", "dynamic")

#: The decision a dynamic boundary takes per micro-batch.
CUT_FULL = 0  # the upstream stage runs the whole boundary layer (the unmoved split)
CUT_HALF = 1  # the upstream stage runs the attention half, the downstream stage the FFN half


@dataclass(frozen=True)
class Boundary:
    """One stage boundary of the plan: ``index`` between stage ``index`` and ``index + 1``;
    ``layer`` the upstream stage's last layer, whose feed-forward half may cross it."""

    index: int
    layer: int
    mode: str
    full_attention: bool


@dataclass(frozen=True)
class OverlapPlan:
    """The boundaries that overlap, for one split."""

    ranges: Tuple[Tuple[int, int], ...]
    boundaries: Tuple[Boundary, ...] = ()
    refusals: Tuple[Tuple[int, str], ...] = ()

    def __bool__(self) -> bool:
        return bool(self.boundaries)

    def outgoing(self, stage: int) -> Optional[Boundary]:
        """The boundary across which this stage may hand its last layer's feed-forward half."""
        for boundary in self.boundaries:
            if boundary.index == stage:
                return boundary
        return None

    def incoming(self, stage: int) -> Optional[Boundary]:
        """The boundary whose feed-forward half this stage may run first."""
        for boundary in self.boundaries:
            if boundary.index + 1 == stage:
                return boundary
        return None

    def extra_ffn_layers(self, stage: int) -> Tuple[int, ...]:
        """The layers whose feed-forward weights this stage holds beyond its own layers."""
        incoming = self.incoming(stage)
        return () if incoming is None else (incoming.layer,)

    def dropped_ffn_layers(self, stage: int) -> Tuple[int, ...]:
        """The own layers whose feed-forward weights this stage no longer needs (``handoff``)."""
        outgoing = self.outgoing(stage)
        if outgoing is None or outgoing.mode != "handoff":
            return ()
        return (outgoing.layer,)

    def describe(self) -> str:
        parts = [
            f"boundary {b.index} (layer {b.layer} FFN half, {b.mode}"
            f"{', full-attention layer' if b.full_attention else ''})"
            for b in self.boundaries
        ]
        parts += [f"boundary {i} refused: {why}" for i, why in self.refusals]
        return "; ".join(parts) if parts else "no overlapped boundary"


def parse_overlap_knob(value: Optional[str], pp_size: int) -> Dict[int, str]:
    """``{boundary: mode}`` from the knob value. Unset, empty, ``0`` or ``off`` gives ``{}``.

    Raises:
        ValueError: for an unknown mode, a malformed list or a boundary outside ``0..pp_size-2``.
    """
    if value is None:
        return {}
    value = value.strip()
    if value in ("", "0", "off"):
        return {}
    mode, sep, rest = value.partition(":")
    if not sep or mode not in MODES:
        raise ValueError(f"{KNOB}={value!r}: expected off, handoff:<b,...> or dynamic:<b,...>")
    out: Dict[int, str] = {}
    for item in rest.split(","):
        item = item.strip()
        if not item:
            continue
        if not item.isdigit():
            raise ValueError(f"{KNOB}={value!r}: boundary {item!r} is not an index")
        index = int(item)
        if not 0 <= index < pp_size - 1:
            raise ValueError(f"{KNOB}={value!r}: boundary {index} not in 0..{pp_size - 2}")
        out[index] = mode
    if not out:
        raise ValueError(f"{KNOB}={value!r}: no boundary listed")
    return out


def overlap_plan(
    ranges: Sequence[Tuple[int, int]],
    full_attention: Iterable[int],
    requested: Mapping[int, str],
    capture_layers: Iterable[int] = (),
) -> OverlapPlan:
    """The plan for the ``requested`` boundaries (``parse_overlap_knob``) over a served split.

    ``ranges`` is ``stages.stage_ranges`` of a split ``stages.partition_refusal`` accepts,
    ``full_attention`` is ``stages.full_attention_layers``; ``capture_layers`` are the DFlash
    drafter's target layers (empty without a drafter).
    """
    ranges = tuple((int(first), int(end)) for first, end in ranges)
    full = {int(layer) for layer in full_attention}
    captures = {int(layer) for layer in capture_layers}
    boundaries: List[Boundary] = []
    refusals: List[Tuple[int, str]] = []
    for index in sorted(requested):
        first, end = ranges[index]
        layer = end - 1
        if layer in captures:
            refusals.append(
                (index, f"layer {layer} is a DFlash target layer captured on stage {index}")
            )
            continue
        if end - first < 2 and requested[index] == "handoff":
            refusals.append((index, f"stage {index} would keep no whole layer"))
            continue
        boundaries.append(Boundary(index, layer, requested[index], layer in full))
    return OverlapPlan(tuple(ranges), tuple(boundaries), tuple(refusals))


# ------------------------------------------------------------------------------------------
# Memory: what a downstream copy of a feed-forward half costs in KV capacity.
# ------------------------------------------------------------------------------------------


def ffn_weight_bytes(
    hidden: int,
    expert_intermediate: int,
    num_experts: int,
    shared_intermediate: int = 0,
    bytes_per_param: float = 0.5625,
    dense_bytes_per_param: float = 2.0,
) -> int:
    """Bytes of one layer's feed-forward half: routed experts (gate, up, down) at the NVFP4
    rate (4 bits + one FP8 scale per 16 elements = 0.5625 B per parameter), the shared / dense
    projections and the router at ``dense_bytes_per_param``."""
    experts = num_experts * 3 * hidden * expert_intermediate * bytes_per_param
    dense = (3 * hidden * shared_intermediate + hidden * num_experts) * dense_bytes_per_param
    return int(experts + dense)


@dataclass(frozen=True)
class CapacityEffect:
    """Device KV pool per stage before / after the plan's weights, and the synced capacity."""

    pool_before: Tuple[float, ...]
    pool_after: Tuple[float, ...]
    synced_before: float
    synced_after: float

    @property
    def synced_loss(self) -> float:
        return 1.0 - self.synced_after / self.synced_before if self.synced_before else 0.0


def kv_capacity_effect(
    plan: OverlapPlan, pool_bytes: Sequence[float], ffn_bytes: float
) -> CapacityEffect:
    """Device KV pool per stage after the plan's feed-forward copies (``dynamic``) and moves
    (``handoff``): a ``dynamic`` boundary takes ``ffn_bytes`` from the downstream stage's pool;
    a ``handoff`` moves them from the upstream stage to the downstream one. Every stage holds
    the same number of full-attention layers, so its token capacity is proportional to its
    pool, and the KV cache manager syncs all stages to the smallest."""
    after = list(pool_bytes)
    for boundary in plan.boundaries:
        after[boundary.index + 1] -= ffn_bytes
        if boundary.mode == "handoff":
            after[boundary.index] += ffn_bytes
    return CapacityEffect(tuple(pool_bytes), tuple(after), min(pool_bytes), min(after))


# ------------------------------------------------------------------------------------------
# The per-micro-batch cut of a dynamic boundary.
# ------------------------------------------------------------------------------------------


@dataclass
class CutPolicy:
    """The upstream stage's choice for one dynamic boundary, per micro-batch.

    Inputs, in ms per micro-batch: ``own`` and ``down`` are EWMAs of the two stages' device
    time without the movable half, ``ffn`` the movable half's device time; ``backlog`` the
    micro-batches this stage has sent that the downstream stage has not taken yet (the
    buffered transport's occupied slots). The slower stage sets the period, so the half goes
    to the side where ``max(own + ffn, down)`` vs ``max(own, down + ffn)`` is smaller, with
    ``hysteresis`` against flapping, and never downstream while the downstream stage already
    has ``max_backlog`` micro-batches queued (it is the slow side right now, whatever the
    averages say).
    """

    hysteresis: float = 0.25
    max_backlog: int = 2
    alpha: float = 0.25
    own: Optional[float] = None
    down: Optional[float] = None
    ffn: Optional[float] = None
    last: int = CUT_FULL
    history: List[int] = field(default_factory=list)

    def observe(
        self, own: Optional[float] = None, down: Optional[float] = None, ffn: Optional[float] = None
    ) -> None:
        """Fold new samples into the EWMAs (None: no sample this time)."""
        a = self.alpha

        def fold(old: Optional[float], new: Optional[float]) -> Optional[float]:
            if new is None:
                return old
            return new if old is None else (1 - a) * old + a * new

        self.own = fold(self.own, own)
        self.down = fold(self.down, down)
        self.ffn = fold(self.ffn, ffn)

    def decide(self, backlog: int = 0) -> int:
        """``CUT_FULL`` or ``CUT_HALF`` for the next micro-batch."""
        if self.own is None or self.down is None or self.ffn is None:
            cut = self.last
        elif backlog >= self.max_backlog:
            cut = CUT_FULL
        else:
            keep = max(self.own + self.ffn, self.down)
            move = max(self.own, self.down + self.ffn)
            if self.last == CUT_FULL:
                cut = CUT_HALF if move < keep - self.hysteresis else CUT_FULL
            else:
                cut = CUT_FULL if keep < move - self.hysteresis else CUT_HALF
        self.last = cut
        self.history.append(cut)
        return cut


def lockstep_period(
    own: Sequence[float], down: Sequence[float], ffn: Sequence[float], cuts: Sequence[int]
) -> float:
    """Mean two-stage period for the given cuts when the stages run each micro-batch in lock
    step (no buffer): per micro-batch the slower of the two stages. The per-micro-batch cut
    targets this bound; a buffer between the stages absorbs part of the spread by itself."""
    total = 0.0
    for o, d, f, c in zip(own, down, ffn, cuts):
        total += max(o + f, d) if c == CUT_FULL else max(o, d + f)
    return total / max(1, len(cuts))
