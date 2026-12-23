# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Expert-parallel load balancing (EPLB): slot layouts, layer registration, routing and,
under online EPLB, the layer's share of moving experts between slots.

The engine owns the load balancer: the model loader creates it around the model
(`maybe_create_moe_load_balancer`) and finalizes it after the weights load, and
the executor drives it on every forward. A target takes part in three steps,
and this module is what they share:

1. `eplb_slots`: the slots of one MoE layer on this rank, that is which expert
   each local slot holds. The target allocates and loads its expert weights by
   slot. Without EPLB every expert has one slot and a rank holds a contiguous
   window of them, so a target can read its experts through `EplbSlots` either
   way.
2. `EplbLayers.register`: register the layer with the engine's balancer, at
   construction and in the order the layers run.
3. `eplb_call`: around each expert call, map the router's expert ids to slot
   ids for the expert GEMMs run inside it, which then take `num_slots` as their
   expert count and this rank's slot window as their local experts.

`eplb_call` is a context rather than a function so that a mode which places
replicas per call can hold that call's plan until the expert kernels are
enqueued. Static and online EPLB have no such plan: their slots change only
between forwards, and the plan they yield is None.

Online EPLB (`layer_updates_per_iter > 0`) moves experts between slots while the
engine serves: between two forwards the balancer copies an expert's weights from
host memory into a slot and points the routing at it. A target takes part in
four more steps:

4. `EplbLayer.share_experts`, while loading: host copies of this rank's share of
   the layer's experts, every per-slot weight of each in the slot layout.
5. `EplbLayer.bind_slots`, after loading and before any view of the slot weights
   is taken: move them to memory the balancer can write, and register each slot.
6. `EplbLayers.forward_scope`, around every forward: the balancer hands the
   layers to the GPU and back once per forward, in their order, and the scope
   keeps that order whatever the forward does, an exception included.
7. `EplbLayer.prepare` before the layer's router and `EplbLayer.release` after
   its last expert GEMM: the two ends of the hand-over, placed so that the
   balancer's side of them runs beside the forward's own work. `eplb_call` takes
   the layer on the forward's first call if `prepare` did not, and records which
   experts the tokens chose, the statistic the balancer places by. A target whose
   ranks each route their own tokens and exchange them with an alltoall registers
   the layer with `view=TokenView.ALLTOALL`, and its forward's last dispatch
   carries the statistic: `EplbLayer.local_statistic` goes into that dispatch and
   `EplbLayer.gathered` takes every rank's back.

`eplb_mode` says whether the engine runs EPLB for a deployment and in which
mode. A target declares the modes it implements with `@MoeLoadBalancer.supported`
(`_features.py`), and the resolver declines EPLB deployments in any other mode (see
the Modeling V2 README).

Adaptive EPLB (mode ``adaptive``) replicates hot experts while decoding, and a
target that launches MegaMoE itself is the layer's backend. It reaches the
balancer through `adaptive_eplb_balancer` (also the capacity check of the
configuration), `adaptive_eplb_add_layer` (registration) and `adaptive_route`
(a launch's route and statistics operands, by name). Its per-layer backend
module derives from `AdaptiveEplbBackendModule`.
"""

from __future__ import annotations

import contextlib
import enum
import weakref
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Mapping, NamedTuple, Optional, Sequence

import torch
from torch import nn

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2._router_index import moe_eplb_mode
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.transport import AdaptiveEplbModule
from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoEStaticCapability
from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import (
    SingleLayerMoeLoadBalancer,
    get_moe_load_balancer,
)


def eplb_mode(model_config) -> Optional[str]:
    """The EPLB mode the engine runs this deployment with: ``static``, ``online``,
    ``per_layer_dynamic``, or None when it creates no load balancer."""
    if getattr(model_config, "moe_load_balancer", None) is None:
        return None
    return moe_eplb_mode(model_config)


@dataclass(frozen=True)
class EplbSlots:
    """One MoE layer's expert slots on this rank.

    Attributes:
        num_experts: The layer's experts.
        num_slots: Slots over all EP ranks; ``num_experts`` without EPLB.
        slot_offset: The global id of this rank's first slot.
        slot_experts: The expert each of this rank's slots holds, in slot order.
        global_assignments: The expert each global slot holds, in slot order.
    """

    num_experts: int
    num_slots: int
    slot_offset: int
    slot_experts: tuple[int, ...]
    global_assignments: tuple[int, ...]

    @property
    def local_slots(self) -> int:
        """Slots on this rank, ``num_slots / ep_size``."""
        return len(self.slot_experts)

    @classmethod
    def from_assignments(
        cls, assignments: Sequence[int], num_experts: int, ep_size: int, ep_rank: int
    ) -> "EplbSlots":
        """The slots of ``ep_rank`` when global slot ``j`` holds expert ``assignments[j]``.

        Raises:
            ValueError: If the slots do not split evenly over the EP ranks, or do not
                hold every expert at least once and nothing else.
        """
        num_slots = len(assignments)
        if num_slots % ep_size != 0:
            raise ValueError(f"{num_slots} slots do not split evenly over {ep_size} EP ranks")
        if sorted(set(assignments)) != list(range(num_experts)):
            raise ValueError(
                f"the {num_slots} slots must hold every one of the {num_experts} experts "
                "at least once, and nothing else"
            )
        local = num_slots // ep_size
        offset = ep_rank * local
        return cls(
            num_experts=num_experts,
            num_slots=num_slots,
            slot_offset=offset,
            slot_experts=tuple(assignments[offset : offset + local]),
            global_assignments=tuple(assignments),
        )

    @classmethod
    def without_eplb(cls, num_experts: int, ep_size: int, ep_rank: int) -> "EplbSlots":
        """One slot per expert, each rank holding an equal contiguous window."""
        return cls.from_assignments(list(range(num_experts)), num_experts, ep_size, ep_rank)

    @classmethod
    def from_config(
        cls, config, layer_idx: int, num_experts: int, ep_size: int, ep_rank: int
    ) -> "EplbSlots":
        """The placement standard EPLB starts ``layer_idx`` with.

        ``config.initial_global_assignments[layer_idx]`` when the config gives
        assignments, which then has to name the layer as the built-in MoE
        requires; otherwise the built-in MoE's default, where rank ``r``'s slots
        hold the experts from ``r * num_experts // ep_size`` on, wrapping.
        """
        assignments = config.get_layer_initial_global_assignments(layer_idx)
        if assignments is None:
            if config.num_slots % ep_size != 0:
                raise ValueError(
                    f"{config.num_slots} slots do not split evenly over {ep_size} EP ranks"
                )
            local = config.num_slots // ep_size
            assignments = [
                (rank * num_experts // ep_size + slot) % num_experts
                for rank in range(ep_size)
                for slot in range(local)
            ]
        return cls.from_assignments(assignments, num_experts, ep_size, ep_rank)


def eplb_slots(model_config, layer_idx: int, num_experts: int) -> EplbSlots:
    """The slots of MoE layer ``layer_idx`` on this rank, with or without EPLB."""
    mapping = model_config.mapping
    if eplb_mode(model_config) is None:
        return EplbSlots.without_eplb(num_experts, mapping.moe_ep_size, mapping.moe_ep_rank)
    return EplbSlots.from_config(
        model_config.moe_load_balancer,
        layer_idx,
        num_experts,
        mapping.moe_ep_size,
        mapping.moe_ep_rank,
    )


class EplbRoute(OpWrapper):
    """Map each token's expert ids to the global slots that hold those experts.

    `token_selected_experts` is `[T, top_k]` int32 global expert ids, and
    `balancer_layer` the layer's handle in the engine's load balancer. The
    result is `[T, top_k]` int32 global slot ids under the layer's current
    placement.

    An expert held by one slot always maps to it. An expert with replicas maps
    to one of them: the kernel spreads an expert's occurrences over its
    replicas, and which replica it picks depends only on the input and, with
    `offset_by_ep_rank`, on the rank. Ranks that route the same gathered tokens
    with `offset_by_ep_rank=False` therefore agree on every slot, which a target
    that gathers its tokens before routing needs. An id outside
    `[0, num_experts)` maps to `num_slots`, a slot no rank holds.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="no replica: every expert held once, the kernel's direct lookup",
            spec=dict(experts=256, slots=256, ep_size=4, top_k=8, tokens=64),
        ),
        Cell(
            why="replicas: 288 slots over 256 experts at EP 4, 72 slots a rank",
            spec=dict(experts=256, slots=288, ep_size=4, top_k=8, tokens=256),
        ),
        Cell(
            why="more ids than one kernel block arbitrates (1024), so replicas are "
            "spread per block",
            spec=dict(experts=256, slots=288, ep_size=8, top_k=8, tokens=2048),
        ),
        Cell(
            why="an expert held twice on the same rank, and a hot expert held four times",
            spec=dict(experts=16, slots=32, ep_size=4, top_k=4, tokens=96, hot_replicas=4),
        ),
    )

    def __call__(
        self,
        token_selected_experts: torch.Tensor,
        balancer_layer: SingleLayerMoeLoadBalancer,
        offset_by_ep_rank: bool = False,
    ) -> torch.Tensor:
        """Route `token_selected_experts` `[T, top_k]` to global slot ids `[T, top_k]`."""
        return torch.ops.trtllm.moe_load_balance_routing(
            token_selected_experts,
            offset_by_ep_rank,
            balancer_layer.single_layer_load_balancer_ptr,
        )

    def reference(
        self,
        token_selected_experts: torch.Tensor,
        balancer_layer: SingleLayerMoeLoadBalancer,
        offset_by_ep_rank: bool = False,
    ) -> torch.Tensor:
        """The first slot that holds each expert, under the layer's current placement.

        Which replica the kernel picks is its own business (see the class
        docstring), so the test holds the op to the reference's *expert*, and
        holds the slot itself exactly only where an expert has one slot.
        `offset_by_ep_rank` changes only the replica, so it is ignored here.
        """
        placement = balancer_layer.single_layer_load_balancer_impl.get_old_rank_expert_ids()
        slot_expert = torch.tensor(
            [expert for rank in placement for expert in rank], dtype=torch.int64
        )
        num_slots = slot_expert.numel()
        num_experts = balancer_layer.expert_count
        first_slot = torch.full((num_experts,), num_slots, dtype=torch.int64)
        for slot in range(num_slots - 1, -1, -1):
            first_slot[slot_expert[slot]] = slot
        ids = token_selected_experts.cpu().to(torch.int64)
        out = torch.full_like(ids, num_slots)
        valid = (ids >= 0) & (ids < num_experts)
        out[valid] = first_slot[ids[valid]]
        return out.to(torch.int32).to(token_selected_experts.device)


eplb_route = EplbRoute()


#: Row ranges `(start, stop)` of a routed batch; see `EplbLayer.call`.
Rows = Sequence[tuple[int, int]]


def rows_within(
    rows: Optional[Rows], start: int, stop: int
) -> Optional[tuple[tuple[int, int], ...]]:
    """The parts of `rows` inside `[start, stop)`, relative to `start`: the token rows of
    one chunk of a batch whose token rows are `rows`. None stays None (every row a token)."""
    if rows is None:
        return None
    return tuple(
        (max(a, start) - start, min(b, stop) - start) for a, b in rows if a < stop and b > start
    )


def _token_rows(ids: torch.Tensor, rows: Optional[Rows]) -> Optional[torch.Tensor]:
    """The rows of `ids` that `rows` names, or None when it names none."""
    if rows is None:
        return ids
    parts = [ids[a:b] for a, b in rows if b > a]
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else torch.cat(parts)


class TokenView(enum.Enum):
    """Which tokens each rank routes in a layer's MoE round trip (see `EplbLayer`)."""

    #: Every rank routes the same rows, as under attention TP or attention DP over an
    #: allgather.
    GATHERED = "gathered"
    #: Every rank routes its own tokens, and an alltoall carries them to the ranks that
    #: hold their slots.
    ALLTOALL = "alltoall"


class EplbLayers:
    """The MoE layers a target registers with the engine's load balancer, in the order
    they run, and the scope of one forward over them.

    Under online EPLB the balancer hands the layers to the GPU in that order on every
    forward, and turns to a layer only once the forward has handed the one before it
    back (`EplbLayer.release`). The GPU waits for a layer whose turn has not come, and
    the balancer for a layer the forward leaves open -- and with it the next forward. A
    target runs every forward inside `forward_scope`, which keeps the order whatever
    the forward does:

    * A layer's first `prepare` or `call` of a forward first hands back, in order,
      every earlier layer the forward has not: one the forward did not run, as an MTP
      layer that drafted nothing, or one its target did not release.
    * Leaving the scope hands back every layer still open, in order, also when the
      forward raised -- an error the engine recovers from, as a first out-of-memory,
      then leaves no layer waiting -- and joins the balancer's stream back into the
      forward's.
    * A forward whose scope cannot hand every layer back, because a hand-back itself
      failed, leaves the balancer waiting for that layer: every later scope then fails
      at once, naming that cause, instead of running a forward the balancer cannot.

    The layers share one stream for the balancer's side of each forward, as the
    built-in MoE's layers share theirs: each layer's wait and hand-back run on it in
    the order the layers run, while the forward's stream goes on, and the forward's
    stream joins it once, at the end of the scope. Without online EPLB the scope does
    nothing.
    """

    def __init__(self) -> None:
        self._layers: list[EplbLayer] = []
        self._stream: Optional[torch.cuda.Stream] = None
        self._online = False
        # Layers [0, _next) have been handed back this forward. Scopes nest, and only
        # the outermost ends the forward.
        self._next = 0
        self._depth = 0
        # Set while a forward ends; still set after it only if handing back failed.
        self._failed = False

    def register(
        self,
        slots: EplbSlots,
        top_k: int,
        repeat_count: int = 1,
        *,
        view: TokenView = TokenView.GATHERED,
    ) -> "EplbLayer":
        """Add the next MoE layer to the engine's load balancer with its initial placement
        (`EplbLayer.register`), on the layers' shared stream under online EPLB.

        Args:
            slots: The layer's slots on this rank; its `global_assignments` are the
                initial placement.
            top_k: Experts each token selects.
            repeat_count: How many times one forward runs the layer, such as the
                draft steps of a one-model MTP layer.
            view: Which tokens each rank routes (see `EplbLayer`).

        Raises:
            RuntimeError: If no load balancer is active, which means the layer is
                built outside the model loader while the deployment runs EPLB.
        """
        balancer = get_moe_load_balancer()
        if self._stream is None and balancer is not None and not balancer.is_static_routing():
            # Made once, while the model is built: a stream created inside a graph
            # capture is not capturable.
            self._stream = torch.cuda.Stream()
        return self.add(
            EplbLayer.register(slots, top_k, repeat_count, view=view, aux_stream=self._stream)
        )

    def add(self, layer: "EplbLayer") -> "EplbLayer":
        """Append `layer`, already registered with the balancer, as the next layer a forward
        runs. `register` does both; this alone serves a layer registered another way."""
        assert layer._order is None, "the layer belongs to another EplbLayers already"
        # A weak reference: the registry holds its layers, and a layer that held the
        # registry back would keep both, and the balancer handles, alive past the
        # model until a cycle collection frees them at an arbitrary later point.
        layer._order = (weakref.ref(self), len(self._layers))
        self._layers.append(layer)
        self._online = self._online or layer.online
        return layer

    def __len__(self) -> int:
        return len(self._layers)

    def __iter__(self) -> Iterator["EplbLayer"]:
        return iter(self._layers)

    @property
    def in_scope(self) -> bool:
        """Whether a forward's scope is open."""
        return self._depth > 0

    def forward_scope(self) -> contextlib.AbstractContextManager[None]:
        """The scope of one forward (see the class docstring). Scopes nest, and only the
        outermost ends the forward, so a target can open one in its core's forward and
        another around the draft steps that follow it in the same engine step."""
        if not self._online:
            return contextlib.nullcontext()
        return self._scope()

    @contextlib.contextmanager
    def _scope(self) -> Iterator[None]:
        if self._failed:
            raise RuntimeError(
                "an earlier forward could not hand every EPLB layer back to the load "
                "balancer, which now waits for that layer, so no further forward can run "
                "under online EPLB; the error that forward raised names the cause"
            )
        self._depth += 1
        try:
            yield
        finally:
            self._depth -= 1
            if self._depth == 0:
                self._end_forward()

    def _hand_back_before(self, stop: int) -> None:
        """Hand back, in order, every layer before `stop` that this forward has not."""
        while self._next < stop:
            index = self._next
            self._layers[index].release()
            self._next = max(self._next, index + 1)

    def _handed_back(self, index: int) -> None:
        self._next = max(self._next, index + 1)

    def _end_forward(self) -> None:
        """Hand back every layer still open, join the balancer's stream, and forget the
        forward. When a hand-back fails, the layers already handed back are still joined
        and the forward is forgotten, and the registry refuses every later forward."""
        self._failed = True
        try:
            self._hand_back_before(len(self._layers))
        finally:
            try:
                for layer in self._layers:
                    layer._join()
            finally:
                for layer in self._layers:
                    layer._reset()
                self._next = 0
        self._failed = False


class EplbLayer:
    """A MoE layer registered with the engine's load balancer: its routing and, under
    online EPLB, its part in moving experts between slots.

    Built with `EplbLayers.register` while the target is constructed, inside the model
    loader's load-balancer context, once per MoE layer and in the order the layers run.

    Under online EPLB the balancer hands the layer to the GPU and back once per
    forward, in the layers' order (see `EplbLayers`). The balancer's side of both runs
    on its stream, so a target places the two ends around the layer's own work:

    1. `prepare`, before the layer's router: start waiting for the hand-over. The
       forward's first `call` prepares if this did not, at the cost of the overlap.
    2. `call` (through `eplb_call`), around each expert call: finish waiting -- the
       routing reads the placement the balancer rewrites -- record which experts the
       tokens chose, and route them to slots.
    3. `release`, after the layer's last expert GEMM of the forward: complete the
       forward's statistic and hand the layer back. The balancer may rewrite the
       layer's slots from then until the next forward takes it, so no call of the
       layer follows in this forward.

    The forward's stream joins the balancer's at the end of the forward's scope;
    `close` joins it for one layer earlier.

    How the layer sees a forward's tokens follows the target's MoE round trip, chosen
    at `register`:

    * Gathered (`TokenView.GATHERED`): every rank routes the same rows, as under attention
      TP or attention DP over an allgather. Every rank records the same expert ids,
      which is the statistic of the whole batch, and picks the same slot for each of a
      token's experts, so the replica choice ignores the rank: the ranks' slot windows
      then hold each token's experts exactly once between them.
    * Alltoall (`TokenView.ALLTOALL`): every rank routes its own tokens and an alltoall
      carries them to the ranks that hold their slots. Every rank counts its own
      tokens' experts; the forward's last dispatch carries this rank's histogram
      (`local_statistic`) and returns every rank's, which `gathered` hands the
      balancer to sum. The target offsets the replica choice by the rank
      (`offset_by_ep_rank=True`), as the built-in MoE does under attention DP, so the
      ranks' tokens spread over an expert's replicas. Every rank routes every round of
      a forward, also with no tokens of its own, so every rank carries a histogram on
      the same dispatch.

    Attributes:
        balancer_layer: The layer's handle in the engine's load balancer.
        slots: The layer's slots on this rank, as loaded; under online EPLB the
            balancer moves experts between them afterwards.
        online: Whether the balancer moves experts between slots while serving.
        view: Which tokens each rank routes (see above).
        repeat_count: How many times one forward runs the layer.
    """

    def __init__(
        self,
        balancer_layer: SingleLayerMoeLoadBalancer,
        slots: EplbSlots,
        *,
        top_k: int = 1,
        repeat_count: int = 1,
        view: TokenView = TokenView.GATHERED,
    ):
        self.balancer_layer = balancer_layer
        self.slots = slots
        self.online = balancer_layer.is_dynamic_routing()
        self.view = view
        self.repeat_count = repeat_count
        self._top_k = top_k
        # The registry and this layer's place in it, set by `EplbLayers.register`.
        self._order: Optional[tuple[weakref.ReferenceType[EplbLayers], int]] = None
        self._bound: Optional[dict[str, int]] = None
        # Alltoall: every rank's histogram of a forward that ran no tokens, made once.
        self._no_statistic: Optional[torch.Tensor] = None
        self._reset()

    def _reset(self) -> None:
        """Forget the forward: the next one takes the layer again."""
        self._prepared = self._taken = self._released = self._joined = False
        # Set when the CPU stage is issued: a hand-back that raised is not issued again.
        self._releasing = False
        self._count_closed = False
        # Alltoall: calls of this forward that ended a pass over its tokens, whether a
        # dispatch was handed this rank's histogram, and whether the balancer has the
        # forward's gathered histogram.
        self._passes = 0
        self._handed = False
        self._gathered = False
        # The ids each statistic of this forward read. The balancer may count them on its
        # own stream, which joins the forward's only when the layer is closed, so they
        # must outlive the caller's references until then.
        self._counted_ids: list[torch.Tensor] = []
        # Alltoall: the gathered histogram, which the balancer sums on its own stream.
        self._gathered_statistic: Optional[torch.Tensor] = None

    @classmethod
    def register(
        cls,
        slots: EplbSlots,
        top_k: int,
        repeat_count: int = 1,
        *,
        view: TokenView = TokenView.GATHERED,
        aux_stream: Optional[torch.cuda.Stream] = None,
    ) -> "EplbLayer":
        """Add the layer to the engine's load balancer with its initial placement. A
        target registers through `EplbLayers.register`, which keeps the layers' order
        and their shared stream.

        Args:
            slots: The layer's slots on this rank; its `global_assignments` are the
                initial placement.
            top_k: Experts each token selects.
            repeat_count: How many times one forward runs the layer, such as the
                draft steps of a one-model MTP layer.
            view: Which tokens each rank routes: the same gathered rows on every rank,
                or its own tokens that an alltoall carries to the slots' ranks (see
                the class docstring).
            aux_stream: The stream the balancer's side of the layer runs on under
                online EPLB; None gives the layer a stream of its own.

        Raises:
            RuntimeError: If no load balancer is active, which means the layer is
                built outside the model loader while the deployment runs EPLB.
        """
        balancer = get_moe_load_balancer()
        if balancer is None:
            raise RuntimeError(
                "this deployment runs EPLB, but no MoE load balancer is active: register "
                "the MoE layers while the model loader builds the model"
            )
        if repeat_count > 1:
            balancer.set_repeated_for_next_layer(repeat_count)
        balancer_layer = balancer.add_layer(
            slots.num_experts, top_k, slots.local_slots, aux_stream=aux_stream
        )
        balancer_layer.set_initial_weight_assignments(list(slots.global_assignments))
        return cls(balancer_layer, slots, top_k=top_k, repeat_count=repeat_count, view=view)

    @property
    def alltoall(self) -> bool:
        """Whether every rank routes its own tokens (`TokenView.ALLTOALL`)."""
        return self.view is TokenView.ALLTOALL

    def _in_scope(self) -> Optional[tuple["EplbLayers", int]]:
        """The registry and this layer's place in it, while one of its forward scopes is
        open."""
        if self._order is None:
            return None
        layers = self._order[0]()
        if layers is None or not layers.in_scope:
            return None
        return layers, self._order[1]

    def prepare(self) -> None:
        """Start waiting, once per forward under online EPLB, until the balancer hands
        the layer to the GPU. The wait runs on the balancer's stream while the forward
        goes on, until the layer's first `call` needs it: call this before the layer's
        router, whose work then hides the wait. Inside a forward's scope, earlier layers
        the forward has not handed back go back first, in order, so a layer is prepared
        only once the earlier layers have enqueued their last expert kernel. A no-op
        without online EPLB."""
        if not self.online or self._prepared:
            return
        order = self._in_scope()
        if order is not None:
            layers, index = order
            layers._hand_back_before(index)
        # Marked before the wait is issued: the balancer counts the wait as started
        # before it runs it, so a wait that raised is finished and handed back, not
        # started again.
        self._prepared = True
        self.balancer_layer.start_wait_gpu_stage()

    def _take(self) -> None:
        """Finish waiting, once per forward, until the balancer hands the layer to the GPU."""
        self.prepare()
        if not self._taken:
            # Marked first, as in `prepare`: the balancer counts the step before it runs it.
            self._taken = True
            self.balancer_layer.done_wait_gpu_stage()

    @contextlib.contextmanager
    def call(
        self,
        token_selected_experts: torch.Tensor,
        *,
        rows: Optional[Rows] = None,
        last: bool = False,
        offset_by_ep_rank: bool = False,
    ) -> Iterator[tuple[torch.Tensor, None]]:
        """The routing of one expert call; see `eplb_call`, which a target calls instead.

        Yields `(slot_ids, plan)`: global expert ids `[T, top_k]` int32 routed to global
        slot ids `[T, top_k]` int32 under the layer's placement. `plan` is None: the
        slots change only between forwards.

        Under online EPLB the first call of a forward takes the layer from the
        balancer, and every call records the experts its tokens chose: the same ids
        on every rank when gathered, which is the statistic of the whole batch, and
        this rank's own when alltoall.

        Args:
            token_selected_experts: The router's expert ids.
            rows: Under online EPLB, the rows of `token_selected_experts` that are
                tokens, as `(start, stop)` ranges, when the others are padding; the
                statistic leaves padding out. None means every row is a token.
            last: Under online EPLB, no token of this pass over the layer follows
                these. Gathered, it completes the statistic here rather than in
                `release`. Alltoall, the pass that completes `repeat_count` of them
                completes this rank's histogram for the dispatch that follows
                (`local_statistic`).
            offset_by_ep_rank: Offset the replica an expert's tokens go to by the rank
                (see `EplbRoute`). Ranks that route the same gathered tokens keep it
                False, so that they pick the same slots; ranks that each route their
                own tokens can set it to spread them over an expert's replicas.

        Raises:
            ValueError: If `offset_by_ep_rank` is set on a layer registered with
                `TokenView.GATHERED`: ranks would pick different slots for the same token.
            RuntimeError: Under online EPLB, if this forward has released the layer:
                the balancer may be rewriting its slots.
        """
        if offset_by_ep_rank and not self.alltoall:
            raise ValueError(
                "offset_by_ep_rank on a layer registered with TokenView.GATHERED: every rank "
                "routes the same gathered tokens and has to pick the same slots"
            )
        if self.online:
            if self._released:
                raise RuntimeError(
                    "an expert call after the layer was released this forward: the "
                    "balancer may be rewriting its slots, so release after the last call"
                )
            self._take()
            if self.alltoall:
                self._count_own(token_selected_experts, rows, last)
            else:
                ids = _token_rows(token_selected_experts, rows)
                if ids is not None:
                    first = not self._counted_ids
                    self.balancer_layer.update_statistic_with_global_ids(ids, first, last)
                    self._counted_ids.append(ids)
                    self._count_closed = last
        if token_selected_experts.shape[0] == 0:
            # No tokens this call (a rank with none this round under an alltoall): nothing to route.
            yield token_selected_experts, None
            return
        yield eplb_route(token_selected_experts, self.balancer_layer, offset_by_ep_rank), None

    def _count_own(
        self, token_selected_experts: torch.Tensor, rows: Optional[Rows], last: bool
    ) -> None:
        """Alltoall: add this rank's tokens' experts to its histogram. A call with no
        tokens of this rank still counts, no rows: the histogram has to exist on every
        rank for the dispatch that carries it."""
        ids = _token_rows(token_selected_experts, rows)
        if ids is None:
            ids = token_selected_experts[:0]
        final = last and self._passes + 1 == self.repeat_count
        self.balancer_layer.update_local_statistic(ids, not self._counted_ids, final)
        self._counted_ids.append(ids)
        self._count_closed = final
        self._passes += int(last)

    def local_statistic(self) -> Optional[torch.Tensor]:
        """Alltoall, under online EPLB: this rank's histogram of the forward's experts,
        `[num_experts]`, once the `call` that completes it has counted. The
        dispatch that follows that call carries it to every rank, and `gathered` takes
        what it returns. None on every other call, and gathered or without online EPLB.
        A tensor commits the caller to hand what the dispatch gathers to `gathered`: the
        layer refuses to go back to the balancer without it.

        Every rank routes every round, so every rank gets it on the same call."""
        if not (self.online and self.alltoall and self._count_closed and not self._gathered):
            return None
        self._handed = True
        return self.balancer_layer.get_local_statistic_tensor()

    def gathered(self, statistic: torch.Tensor) -> None:
        """Alltoall: hand the balancer every rank's histogram, `[ep_size, num_experts]`, as
        the dispatch that carried `local_statistic` returns it. The balancer places by
        their sum. The layer keeps `statistic` until it is closed, as the balancer may sum it
        on its own stream after the caller drops it."""
        assert self.alltoall and self._count_closed and not self._gathered, (
            "gathered() takes the histogram local_statistic() handed the dispatch, once"
        )
        self.balancer_layer.update_statistic_with_gathered_statistic(statistic)
        self._gathered_statistic = statistic
        self._gathered = True

    def release(self) -> None:
        """Hand the layer back to the balancer for this forward, under online EPLB, after
        its last expert GEMM: complete the forward's statistic, then let the balancer
        rewrite the layer's slots until the next forward takes it. A layer the forward
        did not run is taken first, so that the balancer goes on to the next one. The
        hand-back runs on the balancer's stream, which the forward's joins when the
        layer is closed. Once per forward: a no-op after that and without online EPLB.

        Alltoall, a forward whose histogram no dispatch carried -- no rank ran the
        layer, or ran fewer passes than `repeat_count` -- completes an empty one on
        every rank alike, rather than each rank its own.

        Raises:
            RuntimeError: Alltoall, if a dispatch was handed this rank's histogram but
                `gathered` never took what it returned, as when the forward raised in
                between: the other ranks may have handed the balancer those histograms,
                and an empty one here would place this rank's slots unlike theirs.
        """
        if not self.online or self._released:
            return
        if self._releasing:
            raise RuntimeError(
                "handing this EPLB layer back to the load balancer failed earlier in this "
                "forward, and the balancer waits for it: the forward cannot hand it back"
            )
        self._take()
        if self.alltoall:
            if self._handed and not self._gathered:
                raise RuntimeError(
                    "a dispatch carried this rank's EPLB histogram, but gathered() did not "
                    "take what it returned: the other ranks may hand the balancer those "
                    "histograms, so completing an empty one here would place this rank's "
                    "slots unlike theirs"
                )
            if not self._gathered:
                if not self._count_closed:
                    first = not self._counted_ids
                    self.balancer_layer.update_local_statistic(self._no_rows(), first, True)
                self.balancer_layer.get_local_statistic_tensor()
                self.balancer_layer.update_statistic_with_gathered_statistic(
                    self._empty_statistic()
                )
        elif self._counted_ids and not self._count_closed:
            # No rows count nothing; the call only completes the statistic.
            no_tokens = self._counted_ids[-1][:0]
            self.balancer_layer.update_statistic_with_global_ids(no_tokens, False, True)
        self._releasing = True
        self.balancer_layer.start_set_cpu_stage()
        self._released = True
        order = self._in_scope()
        if order is not None:
            layers, index = order
            layers._handed_back(index)

    def close(self) -> None:
        """Release the layer if this forward has not, and join the balancer's stream back
        into the forward's, under online EPLB. A forward's scope closes every layer when
        it ends; a target closes one itself only to join earlier, or when it runs the
        layer outside any scope, where closing also ends the layer's forward."""
        if not self.online:
            return
        self.release()
        self._join()
        if self._in_scope() is None:
            self._reset()

    @property
    def bound(self) -> bool:
        """Whether `bind_slots` has registered the layer's slot weights with the balancer,
        under online EPLB."""
        return self._bound is not None

    def _join(self) -> None:
        """The forward's stream waits for the hand-back on the balancer's."""
        if self._released and not self._joined:
            self.balancer_layer.done_set_cpu_stage()
            self._joined = True

    def _no_rows(self) -> torch.Tensor:
        """No rows of expert ids, `[0, top_k]`, on the device the layer counts on: counted,
        they count nothing but complete a stage."""
        if self._counted_ids:
            return self._counted_ids[-1][:0]
        return torch.empty((0, self._top_k), dtype=torch.int32, device=self._device())

    def _empty_statistic(self) -> torch.Tensor:
        """Every rank's histogram of a forward that ran no tokens: zeros, `[ep_size,
        num_experts]`, on the device the layer counts on."""
        if self._no_statistic is None:
            ep_size = self.slots.num_slots // self.slots.local_slots
            self._no_statistic = torch.zeros(
                (ep_size, self.slots.num_experts), dtype=torch.int32, device=self._device()
            )
        return self._no_statistic

    @staticmethod
    def _device() -> torch.device:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def host_experts(self) -> tuple[int, ...]:
        """The experts this rank keeps host copies of for the balancer under online EPLB:
        its share of the experts, split over the ranks on its node, so the node holds
        every expert once. Empty without online EPLB."""
        if not self.online:
            return ()
        return tuple(self.balancer_layer.get_load_expert_ids())

    def share_experts(
        self,
        slot_weights: Mapping[str, torch.Tensor],
        expert_weight: Callable[[str, int], torch.Tensor],
    ) -> None:
        """Hand the balancer this rank's host copies of the layer's experts, under online
        EPLB, while loading. A no-op otherwise.

        Args:
            slot_weights: Every per-slot weight of the layer by name, `[local_slots, ...]`;
                an expert's copy has the shape and dtype of one slot.
            expert_weight: `(name, expert) -> tensor`: expert `expert`'s `name` weight in
                the slot layout, on any device. Called for the experts in `host_experts`.

        The copies move to memory the ranks of the node share before this returns, so
        the private ones go with each layer rather than piling up over the model.
        """
        if not self.online:
            return
        sharer = self.balancer_layer.host_tensor_sharer
        mine = set(self.host_experts)
        for name, slot_weight in slot_weights.items():
            shape, dtype = slot_weight.shape[1:], slot_weight.dtype
            for expert in range(self.slots.num_experts):
                if expert not in mine:
                    sharer.pre_register_host_tensor_with_shape(expert, name, dtype, shape)
                    continue
                t = expert_weight(name, expert).to("cpu").contiguous()
                assert t.shape == shape and t.dtype == dtype, (
                    f"expert {expert}'s {name} is {tuple(t.shape)} {t.dtype}, a slot is "
                    f"{tuple(shape)} {dtype}"
                )
                sharer.share_host_tensor_with_shape(expert, name, t)
        sharer.finalize_layer_weights()

    def bind_slots(self, slot_weights: Mapping[str, torch.Tensor]) -> None:
        """Move the layer's per-slot weights to memory the balancer can write and register
        every slot of each, under online EPLB, after loading. A no-op otherwise.

        Args:
            slot_weights: Every per-slot weight of the layer by name, `[local_slots, ...]`
                and contiguous -- the names `share_experts` was given. A parameter
                keeps its identity and takes the new storage as its data.

        A view taken before this call keeps reading the old storage, which the
        balancer never writes: bind first, then take the views the forward reads.
        For the same reason each weight has to own its whole storage: the move
        gives the tensor bound new storage and leaves every other view of the old
        one, as a sibling slice of a shared buffer, behind.
        The slots stay registered: binding the same weights again does nothing, as
        when the model loader runs a target's post-load hook more than once.
        """
        if not self.online:
            return
        if self._bound is not None:
            assert {name: w.data_ptr() for name, w in slot_weights.items()} == self._bound, (
                "the layer's slot weights moved after the balancer registered them"
            )
            return
        for name, weight in slot_weights.items():
            data = weight.detach() if isinstance(weight, nn.Parameter) else weight
            assert data.is_contiguous() and data.shape[0] == self.slots.local_slots, (
                f"{name} {tuple(data.shape)} is not {self.slots.local_slots} contiguous slots"
            )
            own_bytes = data.numel() * data.element_size()
            assert own_bytes == data.untyped_storage().nbytes(), (
                f"{name} is {own_bytes} bytes of a {data.untyped_storage().nbytes()}-byte "
                "storage: binding moves only this tensor, and the storage's other views "
                "would keep reading the old copy"
            )
            self.balancer_layer.make_tensor_host_accessible(data)
            if isinstance(weight, nn.Parameter):
                weight.data = data
            for local in range(self.slots.local_slots):
                self.balancer_layer.register_weight_slot(local, name, data[local])
        self._bound = {name: w.data_ptr() for name, w in slot_weights.items()}


@contextlib.contextmanager
def eplb_call(
    eplb: Optional[EplbLayer],
    token_selected_experts: torch.Tensor,
    *,
    rows: Optional[Rows] = None,
    last: bool = False,
    offset_by_ep_rank: bool = False,
) -> Iterator[tuple[torch.Tensor, None]]:
    """The routing of one expert call, with or without EPLB.

    A context that yields `(slot_ids, plan)` for the expert kernels run inside it:
    `token_selected_experts`, the router's `[T, top_k]` int32 expert ids, routed to
    the global slot ids `[T, top_k]` int32 the kernels take, and the call's plan.
    Without EPLB (`eplb` None) every expert has one slot, so the slot ids are the
    expert ids. The plan is None: static and online EPLB change slots only between
    forwards. Enqueue the call's expert kernels inside the context (see the module
    docstring); under an alltoall that is the dispatch, the expert GEMMs and the
    combine. `rows` and `last` feed online EPLB's statistic, and
    `offset_by_ep_rank` picks how an expert's tokens spread over its replicas
    (`EplbLayer.call`).
    """
    if eplb is None:
        yield token_selected_experts, None
        return
    with eplb.call(
        token_selected_experts, rows=rows, last=last, offset_by_ep_rank=offset_by_ep_rank
    ) as routed:
        yield routed


def adaptive_eplb_balancer(num_experts: int) -> Optional[Any]:
    """The engine's adaptive EPLB balancer (mode ``adaptive``) when it balances, else None.

    Checks the configuration's capacity for ``num_experts`` first, also under ``balance: off``,
    as the balancer checks every layer it registers: ``off`` then needs only ``num_slots`` of at
    least ``num_experts`` (no replica is installed) and returns None, so the target builds as
    without a load balancer. Raises ``ValueError`` for a capacity the configuration cannot serve.
    """
    balancer = get_moe_load_balancer()
    config = getattr(balancer, "config", None)
    if balancer is None or getattr(config, "mode", None) != "adaptive":
        return None
    config.validate_expert_capacity(int(num_experts))
    if getattr(config, "balance", "on") == "off":
        return None
    return balancer


class AdaptiveEplbBackendModule(AdaptiveEplbModule):
    """Base of a target's adaptive EPLB backend: the module of one balanced MoE layer of a target that
    launches its MoE kernels itself and holds the layer's slot planes in its own weight table.

    The balancer finds it among the model's modules by the layer handle it keeps in
    ``layer_load_balancer`` (the one ``adaptive_eplb_add_layer`` returns); its capabilities declare
    adaptive EPLB. A subclass provides the methods of the balancer's backend protocol
    (``adaptive_eplb.transport.AdaptiveEplbBackend``): the slot planes, their slot id dtype, the
    movability check, the decode time model and the calibration's timed decode steps.
    """

    capabilities = MoEStaticCapability(supports_adaptive_eplb=True)


def adaptive_eplb_add_layer(balancer: Any, num_experts: int, top_k: int, local_slots: int) -> Any:
    """Register one MoE layer with the adaptive balancer, in the order the layers run, and return
    its handle. ``local_slots`` is ``num_slots / ep_size``: the home experts, then the replica slots."""
    return balancer.add_layer(
        expert_count=int(num_experts), top_k=int(top_k), slot_count_per_rank=int(local_slots)
    )


class AdaptiveRoute(NamedTuple):
    """One launch's adaptive route: the operands a dispatch router maps and counts expert ids with.

    Attributes:
        table: The layer's packed route table row.
        stats: Its statistics rows.
        forwards: Its forward count.
        stats_enabled: The flag under which the router keeps the routes.
        first_call: Whether the launch is the layer's first call in the forward (it counts the forward).
    """

    table: torch.Tensor
    stats: torch.Tensor
    forwards: torch.Tensor
    stats_enabled: Any
    first_call: bool


def adaptive_route(handle: Any, first: bool) -> Optional[AdaptiveRoute]:
    """The adaptive route of a launch on layer ``handle`` whose dispatch router maps the expert ids,
    or None: a batch with context requests on a balancer that does not record routed rows, which
    the route op then maps and counts. On a balancer that records routed rows the caller passes the
    launch's expert ids to ``handle.record_routed_rows`` exactly once."""
    if getattr(handle, "records_routed_rows", False):
        route = handle.router_route(first, records_rows=True)
    else:
        route = handle.router_route(first)
    return None if route is None else AdaptiveRoute(*route)
