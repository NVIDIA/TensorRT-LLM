# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MoE forward-execution schedulers.

ConfigurableMoE owns module lifecycle (backend creation, attribute sync,
weight loading delegation, comm strategy lifetime, EPLB init, repeat_idx
advancement, DWDP record). Schedulers own forward-time decisions: padding,
chunking, communication ordering, EPLB hook ordering, and backend
``run_moe`` invocation.

Schedulers are read-mostly with respect to ``ConfigurableMoE``: they may
call ``moe.X`` helpers and read ``moe.<attribute>``, but must NOT write
``moe.repeat_idx`` (advanced by the wrapper) and must only mutate
``moe.comm`` through ``moe.determine_communication_method`` (the documented
AllToAll -> AllGather fallback). See MOE_SCHEDULER_DESIGN.md for the full
contract.

Two schedulers exist today, distinguished by where the cross-rank EP
exchange runs:

- ``ExternalCommMoEScheduler``: comm lives outside the MoE kernel; the
  scheduler issues ``Communication.dispatch`` / ``Communication.combine``
  from the host with per-chunk EPLB hooks and optional multi-stream
  chunk overlap.
- ``FusedCommMoEScheduler``: comm is fused into the backend's fused
  kernel (DeepGEMM ``fp8_fp4_mega_moe``-style "MegaMoE") via NVLink
  SymmBuffer; no host comm, lockstep chunk launches.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple, Union

import torch

from tensorrt_llm._profiler import custom_region_active, custom_region_enabled, record_moe_routing
from tensorrt_llm._torch.custom_ops.router_logit_partials import RouterLogitPartials
from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream
from tensorrt_llm._torch.moe import live_rows
from tensorrt_llm._torch.moe.expert_statistic import ExpertStatistic
from tensorrt_llm._torch.route_capture import get_active_route_capture  # R3
from tensorrt_llm._torch.utils import EventType, Fp4QuantizedTensor, get_moe_graph_padding
from tensorrt_llm.logger import logger
from tensorrt_llm.tools.layer_wise_benchmarks import get_calibrator
from tensorrt_llm.tools.layer_wise_benchmarks.calibrator import Mode as CalibratorMode

from .communication import DeepEP, DeepEPLowLatency, NcclEP, NVLinkOneSided, NVLinkTwoSided
from .fused_moe_cutlass import raise_moe_lora_multichunk_unsupported
from .impl_contract import (
    MoECommPlan,
    MoEFusedRouteQuant,
    MoERoutingTables,
    MoERunContext,
    MoESortTables,
    PreroutedRouting,
)
from .interface import FORCE_SEPARATED_ROUTING, MoESchedulerKind
from .routing import DeepSeekV4MoeRoutingMethod

__all__ = [
    "MoEScheduler",
    "ExternalCommMoEScheduler",
    "FusedCommMoEScheduler",
    "create_moe_scheduler",
    "routes_padding_nowhere",
]

if TYPE_CHECKING:
    from .configurable_moe import ConfigurableMoE
    from .per_layer_dynamic_eplb.layer import PerLayerDynamicMoeLayerLoadBalancer


def _num_rows(t: Union[torch.Tensor, RouterLogitPartials]) -> int:
    """Rows of ``t``; ``RouterLogitPartials`` hold theirs in dim 1 of ``[S, M, N]``."""
    return t.parts.shape[1] if isinstance(t, RouterLogitPartials) else t.shape[0]


def _leading_rows(t: torch.Tensor, rows: int) -> torch.Tensor:
    """Return ``t[:rows]``, or ``t`` itself when it already has ``rows`` rows."""
    return t if _num_rows(t) == rows else t[:rows]


def _split_rows(t: torch.Tensor, sizes: List[int]) -> List[torch.Tensor]:
    """Return ``list(t.split(sizes))``; one chunk covering ``t`` is ``t`` itself."""
    if len(sizes) == 1 and sizes[0] == _num_rows(t):
        return [t]
    return list(t.split(sizes))


def _record_routes(
    moe: "ConfigurableMoE", routes: Optional[torch.Tensor], num_slots: int
) -> Optional[torch.Tensor]:
    """Record ``routes``, IDs in ``[0, num_slots)``, for expert statistics and
    the layer-wise calibrator.

    Returns ``routes``, or the routes the calibrator replays in their place.
    """
    if routes is not None:
        ExpertStatistic.set_layer(moe.layer_idx)
        ExpertStatistic.maybe_add_info(num_slots, routes)
    return get_calibrator().maybe_collect_or_replay_slots(num_slots, routes)


def _record_backend_slots(moe: "ConfigurableMoE", expert_ids: torch.Tensor) -> torch.Tensor:
    """Record the slots of a backend that maps ``expert_ids`` to slots itself (``maps_expert_slots``).

    Returns the expert IDs the backend runs: ``expert_ids``, or the experts of replayed slots.
    """
    if ExpertStatistic.get() is None and get_calibrator().mode not in (
        CalibratorMode.COLLECT,
        CalibratorMode.REPLAY,
    ):
        return expert_ids
    slots = moe.backend.slots_of_experts(expert_ids)
    recorded = _record_routes(moe, slots, moe.num_slots)
    return expert_ids if recorded is slots else moe.backend.experts_of_slots(recorded)


def _routes_recorded() -> bool:
    """Whether ``_record_routes`` reads or replaces the slots (expert statistics, the calibrator)."""
    return ExpertStatistic.get() is not None or get_calibrator().mode.name != "NONE"


def _wait_input_ready(event: Optional[torch.cuda.Event]) -> None:
    """Join a pending ``input_ready_event`` before the first read of ``x``.

    Returns ``None`` so callers can clear their handle in one statement.
    """
    if event is not None:
        event.wait()
    return None


@dataclasses.dataclass
class MoEForwardHooks:
    """What the caller of one ``ConfigurableMoE`` forward hands its scheduler: work to start right
    after this forward's routing (the caller's forked shared expert), and an addend (the shared
    expert's output) the combine may add itself once ``addend_ready`` fires. The scheduler sets
    ``addend_fused`` when the combine took it."""

    post_routing: Optional[Callable[[], None]] = None
    addend: Optional[torch.Tensor] = None
    addend_ready: Optional[torch.cuda.Event] = None
    addend_fused: bool = False

    def run_post_routing(self) -> None:
        """Run ``post_routing`` once: the first chunk of a chunked forward that routes runs it."""
        callback, self.post_routing = self.post_routing, None
        if callback is not None:
            callback()


def _mask_prefill_padding_routes(
    slots: torch.Tensor, padding: torch.Tensor, row_offset: Optional[int]
) -> torch.Tensor:
    if row_offset is None:
        # Empty DP chunks still participate in collectives, but send no tokens.
        return torch.full_like(slots, -1)
    end = row_offset + slots.shape[0]
    if row_offset < 0 or end > padding.shape[0]:
        raise ValueError("MoE chunk exceeds the BCG padding mask")
    return slots.masked_fill(padding[row_offset:end, None], -1)


def _get_supported_graph_padding(moe: "ConfigurableMoE") -> Optional[torch.Tensor]:
    padding = get_moe_graph_padding()
    if padding is None:
        return None
    if (
        moe.backend.capabilities.supports_graph_padding_trim
        and moe.comm is not None
        and moe.comm.supports_graph_padding_trim
    ):
        return padding
    logger.warning_once(
        f"BCG padding trim is unsupported for {type(moe.backend).__name__}/"
        f"{type(moe.comm).__name__}; padding tokens will still be computed.",
        key=("moe_graph_padding", type(moe.backend), type(moe.comm)),
    )
    return None


def routes_padding_nowhere(moe) -> bool:
    """Whether ``moe`` routes the rows its forward's ``unrouted_rows`` mask sets to no expert."""
    from .configurable_moe import ConfigurableMoE

    return (
        isinstance(moe, ConfigurableMoE)
        and isinstance(moe.scheduler, ExternalCommMoEScheduler)
        and moe.comm is not None
        and moe.comm.carries_unrouted_rows()
    )


class MoEScheduler(ABC):
    """Forward-execution strategy for ConfigurableMoE.

    Stateless w.r.t. model configuration. Holds a back-reference to the
    owning ``ConfigurableMoE`` and reads (but does not write) wrapper
    state. See module docstring for the contract.
    """

    def __init__(self, moe: "ConfigurableMoE") -> None:
        self.moe = moe
        self._profile_moe_routing = custom_region_enabled("moe")

    def _route_quant_eligible(
        self, routing_aux: Optional[torch.Tensor], *, staged_routes: bool = False
    ) -> bool:
        moe = self.moe
        return (
            routing_aux is None
            and not moe.apply_router_weight_on_input
            and not moe._using_dynamic_load_balancer()
            and bool(getattr(moe.layer_load_balancer, "stages_routes", False)) == staged_routes
            and moe.backend.fused_route_quant_enabled
        )

    def _partials_route(
        self, routing_aux: Optional[torch.Tensor]
    ) -> Optional[Callable[[RouterLogitPartials], Tuple[torch.Tensor, torch.Tensor]]]:
        """A route-only consumer leaves adaptive mapping, quantization and statistics deferred."""
        if (
            self._route_quant_eligible(routing_aux, staged_routes=True)
            and not self.moe._load_balancer_uses_replica_plan()
        ):
            if self.moe.backend.takes_router_logit_partials():
                route = getattr(self.moe.backend, "route_from_logit_partials", None)
                return route if callable(route) else None
        return None

    def _route_only(
        self,
        router_logits: Union[torch.Tensor, RouterLogitPartials],
        routing_aux: Optional[torch.Tensor],
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """The routes of the backend's route-only launch, or None to route with ``routing_method.apply``.

        Partial logits have no other consumer. Whole logits (the small-batch router GEMM's) take the
        same launch wherever partials would, as the FP32 rows ``apply`` reads: it returns ``apply``'s
        experts and weights bit for bit, in place of the separate ``gate_forward`` kernel.
        """
        route = self._partials_route(routing_aux)
        if isinstance(router_logits, RouterLogitPartials):
            if route is None:
                raise RuntimeError(
                    "router logit partials reached a routing path that does not sum them"
                )
            return route(router_logits)
        if route is None:
            return None
        return route(router_logits.to(torch.float32).contiguous())

    def _router_route(self, x, routing_aux, route_counters, first: bool) -> Optional[tuple]:
        """An adaptive balancer's route for a backend whose dispatch router maps and counts the
        routes (``routes_adaptive_in_router``), so the routing keeps the model's own one-launch
        route and quantization; or None where the separate launches are needed (a routing aux, a
        router weight on the input, a dynamic balancer or replica plan, a quantized input, warmup
        counters, a slot recorder, or a launch bucket the router does not take)."""
        moe = self.moe
        balancer = moe.layer_load_balancer
        router_route = getattr(balancer, "router_route", None)
        takes = getattr(moe.backend, "routes_adaptive_in_router", None)
        if (
            router_route is None
            or takes is None
            or routing_aux is not None
            or moe.apply_router_weight_on_input
            or moe._using_dynamic_load_balancer()
            or moe._load_balancer_uses_replica_plan()
            or not moe.backend.fused_route_quant_enabled
            or isinstance(x, Fp4QuantizedTensor)
            or route_counters is not None
            or _routes_recorded()
            or not takes(x.shape[0])
        ):
            return None
        if getattr(balancer, "records_routed_rows", False):
            # The forward passes the routed ids to record_routed_rows (FusedCommMoEScheduler), so a
            # batch with context requests keeps this launch and the decode steps' kernel.
            return router_route(first, records_rows=True)
        return router_route(first)

    def _staged_router_route(self, x, routing_aux, route_counters, first: bool) -> Optional[tuple]:
        """An adaptive balancer's route for a launch whose routes came from a separate routing
        launch, where the launch bucket's dispatch router maps and counts the staged expert ids
        (``routes_adaptive_in_router_staged``) and the route op is skipped; or None, and the route
        op stages the slots. Same guards as :meth:`_router_route` except the fused route+quant."""
        moe = self.moe
        balancer = moe.layer_load_balancer
        router_route = getattr(balancer, "router_route", None)
        takes = getattr(moe.backend, "routes_adaptive_in_router_staged", None)
        if (
            router_route is None
            or takes is None
            or routing_aux is not None
            or moe.apply_router_weight_on_input
            or moe._using_dynamic_load_balancer()
            or moe._load_balancer_uses_replica_plan()
            or isinstance(x, Fp4QuantizedTensor)
            or route_counters is not None
            or _routes_recorded()
            or not takes(x.shape[0])
        ):
            return None
        if getattr(balancer, "records_routed_rows", False):
            # The forward passes the routed ids to record_routed_rows, as after a fused route.
            return router_route(first, records_rows=True)
        return router_route(first)

    def _try_fused_route_quant(
        self,
        x: Union[torch.Tensor, Fp4QuantizedTensor],
        router_logits: torch.Tensor,
        routing_aux: Optional[torch.Tensor],
        route_counters=None,
        first: bool = True,
        adaptive: bool = False,
    ) -> Optional[MoEFusedRouteQuant]:
        """The backend's one-launch routing and input quantization (only the routing for an input
        that arrives quantized), unless a routing aux, a router weight on the input, a dynamic
        balancer or a cleared ``fused_route_quant_enabled`` needs the separate launches. A backend
        that ``counts_routes`` also adds the picks to the warmup placement's ``route_counters``.
        With ``adaptive`` (a caller that handles ``routes_mapped``), an adaptive balancer's layer
        keeps the same launch where the backend's dispatch router maps and counts its routes."""
        moe = self.moe
        router_route = (
            self._router_route(x, routing_aux, route_counters, first) if adaptive else None
        )
        if router_route is not None:
            return moe.backend.try_fused_route_quant(x, router_logits, adaptive_route=router_route)
        if not self._route_quant_eligible(routing_aux):
            return None
        if isinstance(x, Fp4QuantizedTensor):
            if route_counters is not None:
                return None
            return moe.backend.try_fused_route(x, router_logits)
        if route_counters is not None and getattr(moe.backend, "counts_routes", False):
            return moe.backend.try_fused_route_quant(
                x, router_logits, route_counters=route_counters
            )
        return moe.backend.try_fused_route_quant(x, router_logits)

    def routes_from_logit_partials(self, routing_aux: Optional[torch.Tensor]) -> bool:
        """Whether this forward routes only in the backend's fused route+quant launch, so the router
        logits may come as ``RouterLogitPartials``. A separately routed forward reads them whole."""
        return False

    @abstractmethod
    def forward(
        self,
        x: Union[torch.Tensor, Fp4QuantizedTensor],
        router_logits: torch.Tensor,
        *,
        do_finalize: bool,
        output_dtype: Optional[torch.dtype],
        all_rank_num_tokens: Optional[List[int]],
        use_dp_padding: Optional[bool],
        input_ids: Optional[torch.Tensor] = None,
        lora_params: Optional[Dict] = None,
        routing_aux: Optional[torch.Tensor] = None,
        input_ready_event: Optional[torch.cuda.Event] = None,
        moe_hooks: Optional[MoEForwardHooks] = None,
        unrouted_rows: Optional[torch.Tensor] = None,
        prerouted: Optional[PreroutedRouting] = None,
        lamport_fc2_out: Optional[torch.Tensor] = None,
        dispatch_start_event: Optional[torch.cuda.Event] = None,
    ) -> torch.Tensor:
        """``unrouted_rows`` (bool ``[rows, 1]``) marks filler rows to route to no expert, where
        ``routes_padding_nowhere`` holds; elsewhere they route like the others."""


# ============================================================================
# External-comm scheduler
# ============================================================================


class ExternalCommMoEScheduler(MoEScheduler):
    """External-comm forward path: host-side dispatch/combine + per-chunk EPLB hooks.

    Steps:

    1. Require complete DP token counts for cross-rank communication; otherwise
       fill missing counts with the local token count.
    2. Apply DP padding metadata when requested.
    3. Compute ``num_chunks`` via ``moe.calculate_num_chunks``.
    4. Validate / fallback comm strategy via
       ``moe.determine_communication_method``.
    5. Dispatch to single- or multi-chunk implementation.
    6. Truncate DP padding from outputs.

    ``repeat_idx`` advancement and DWDP record are owned by
    ``ConfigurableMoE.forward_impl`` after the scheduler returns.

    ``TRTLLM_ENABLE_DUMMY_ALLREDUCE`` is a performance-debug knob that
    injects symmetric synchronization around dispatch/combine. It helps
    separate MoE communication timing from rank skew or load-imbalance
    artifacts when analyzing traces.
    """

    def __init__(self, moe: "ConfigurableMoE") -> None:
        super().__init__(moe)
        # The EP2 pull combine, which also adds the shared expert's output, is measured on the
        # DeepSeek-V4 MoE only. Every rank builds the same layers, so the collective setup lines up.
        comm = getattr(moe, "comm", None)
        if isinstance(comm, NVLinkOneSided) and isinstance(
            getattr(moe, "routing_method", None), DeepSeekV4MoeRoutingMethod
        ):
            comm.enable_pull_combine()

    def forward(
        self,
        x: Union[torch.Tensor, Fp4QuantizedTensor],
        router_logits: torch.Tensor,
        *,
        do_finalize: bool,
        output_dtype: Optional[torch.dtype],
        all_rank_num_tokens: Optional[List[int]],
        use_dp_padding: Optional[bool],
        input_ids: Optional[torch.Tensor] = None,
        lora_params: Optional[Dict] = None,
        routing_aux: Optional[torch.Tensor] = None,
        input_ready_event: Optional[torch.cuda.Event] = None,
        moe_hooks: Optional[MoEForwardHooks] = None,
        unrouted_rows: Optional[torch.Tensor] = None,
        prerouted: Optional[PreroutedRouting] = None,
        lamport_fc2_out: Optional[torch.Tensor] = None,
        dispatch_start_event: Optional[torch.cuda.Event] = None,
    ) -> torch.Tensor:
        """``input_ready_event``: ``x`` is written on another stream. The join
        is deferred to the first kernel that reads ``x`` so routing overlaps it.
        ``prerouted``: the routing of ``x`` (single chunk, no communication).
        ``lamport_fc2_out``: see ``MoERunContext`` (single chunk).
        ``dispatch_start_event``: recorded right before ``comm.dispatch`` on the
        single-chunk path (after routing without ``comm``); the chunked path
        records it at entry.
        """
        moe = self.moe

        # ========== Step 1: Handle padding ==========
        if moe.use_dp and moe.comm is not None and moe.mapping.dp_size > 1:
            count = 0 if all_rank_num_tokens is None else len(all_rank_num_tokens)
            if count != moe.mapping.dp_size:
                raise ValueError(
                    "all_rank_num_tokens must contain one count per DP rank for MoE communication; "
                    f"expected {moe.mapping.dp_size}, got {count}"
                )
        if all_rank_num_tokens is None:
            all_rank_num_tokens = [x.shape[0]]

        all_rank_max_num_tokens = max(all_rank_num_tokens)

        if use_dp_padding:
            all_rank_num_tokens_padded = [all_rank_max_num_tokens] * len(all_rank_num_tokens)
        else:
            all_rank_num_tokens_padded = all_rank_num_tokens

        # ========== Step 2: Determine communication method ==========
        num_chunks = moe.calculate_num_chunks(all_rank_num_tokens_padded)

        if (
            num_chunks > 1
            and moe.backend.capabilities.supports_moe_lora
            and moe.backend._moe_lora_active(lora_params)
        ):
            raise_moe_lora_multichunk_unsupported(num_chunks)

        # Quantization and dispatch need a nonempty local input on every peer.
        # Give empty ranks one dummy row and keep variable-size collectives;
        # padding every rank to the maximum would route and compute unused tokens.
        # Multi-chunk execution reuses this row for subsequent empty chunks.
        # Step 4 removes the dummy outputs using the original token counts.
        if (
            moe.comm is not None
            and moe.use_dp
            and all_rank_max_num_tokens > 0
            and not use_dp_padding
            and any(t == 0 for t in all_rank_num_tokens_padded)
        ):
            all_rank_num_tokens_padded = [max(1, n) for n in all_rank_num_tokens]
            if x.shape[0] == 0:
                if isinstance(x, Fp4QuantizedTensor):
                    raise ValueError("Cannot pad an empty rank with prequantized FP4 input.")
                x = x.new_zeros((1, x.shape[1]))
                router_logits = router_logits.new_zeros((1, router_logits.shape[1]))
                if input_ids is not None:
                    input_ids = input_ids.new_zeros((1,) + input_ids.shape[1:])
                if routing_aux is not None:
                    routing_aux = routing_aux.new_zeros((1,) + routing_aux.shape[1:])
                if unrouted_rows is not None:
                    unrouted_rows = unrouted_rows.new_zeros((1,) + unrouted_rows.shape[1:])

        # May fall back AllToAll -> AllGather; this is the only sanctioned
        # mutation of ``moe.comm`` from a scheduler.
        moe.determine_communication_method(all_rank_num_tokens_padded, num_chunks)

        # ========== Step 3: Execute MoE computation ==========
        if prerouted is not None and (num_chunks > 1 or moe.comm is not None or use_dp_padding):
            raise ValueError("prerouted routing needs one chunk without communication or padding")
        if lamport_fc2_out is not None and (
            num_chunks > 1
            or moe.comm is not None
            or use_dp_padding
            or do_finalize
            or not moe.backend.takes_lamport_fc2_out
        ):
            raise ValueError(
                "a Lamport FC2 output takes one un-finalized chunk without communication or padding, "
                "of a backend that writes it"
            )
        if num_chunks == 1:
            outputs = self._forward_single_chunk(
                x,
                router_logits,
                output_dtype,
                all_rank_num_tokens_padded,
                use_dp_padding,
                do_finalize,
                input_ids,
                lora_params=lora_params,
                routing_aux=routing_aux,
                input_ready_event=input_ready_event,
                moe_hooks=moe_hooks,
                unrouted_rows=unrouted_rows,
                prerouted=prerouted,
                lamport_fc2_out=lamport_fc2_out,
                dispatch_start_event=dispatch_start_event,
            )
        else:
            input_ready_event = _wait_input_ready(input_ready_event)
            if dispatch_start_event is not None:
                dispatch_start_event.record()
            outputs = self._forward_multiple_chunks(
                x,
                router_logits,
                num_chunks,
                output_dtype,
                all_rank_num_tokens_padded,
                use_dp_padding,
                do_finalize,
                input_ids,
                lora_params=lora_params,
                routing_aux=routing_aux,
                moe_hooks=moe_hooks,
                unrouted_rows=unrouted_rows,
            )

        # ========== Step 4: Truncate DP padding ==========
        if moe.use_dp and moe.parallel_size > 1:
            outputs = outputs[: all_rank_num_tokens[moe.mapping.tp_rank]]

        return outputs

    # ------------------------------------------------------------------
    # Communication-strategy probes (used by _forward_chunk_impl to gate
    # NVLink-specific EPLB stat-gather paths)
    # ------------------------------------------------------------------
    def _is_using_nvlink_two_sided(self) -> bool:
        return isinstance(self.moe.comm, NVLinkTwoSided)

    def _is_using_nvlink_one_sided(self) -> bool:
        return isinstance(self.moe.comm, NVLinkOneSided)

    # ------------------------------------------------------------------
    # Async input quantization
    # ------------------------------------------------------------------
    def _should_quantize_input_async(self, x: torch.Tensor) -> bool:
        """Whether to fork the input quantization onto the backend's aux stream.

        Backends providing ``quantize_input_async`` (CuteDSL NVFP4) can quantize
        ``x`` on an aux stream so it overlaps routing (top-k) and the backend's
        ``moe_sort`` on the main stream; at small decode batches those
        latency-bound kernels otherwise serialize (~25 us per layer at batch 8
        on GB300). The fork and join add stream switches, event record/wait and
        ``record_stream`` calls on the host, so, like
        ``maybe_execute_in_parallel``, it only runs under multi-stream (set by
        the CUDA graph runner) or while a CUDA graph is being captured, where
        the host work is not replayed. Eager forwards are host-bound and
        quantize on the main stream.

        Requires that nothing modifies ``x`` before quantization (no
        ``apply_router_weight_on_input``) and that no comm strategy decides the
        quantize/dispatch order.
        """
        moe = self.moe
        return (
            moe.comm is None
            and not moe.apply_router_weight_on_input
            and not isinstance(x, Fp4QuantizedTensor)
            and hasattr(moe.backend, "quantize_input_async")
            and (do_multi_stream() or torch.cuda.is_current_stream_capturing())
        )

    # ------------------------------------------------------------------
    # DeepGemm workspace allocation
    # ------------------------------------------------------------------
    def _prepare_workspace_deepgemm(
        self,
        x: Union[torch.Tensor, Fp4QuantizedTensor],
        all_rank_num_tokens: List[int],
    ) -> Optional[torch.Tensor]:
        """Single-chunk workspace for backends that ask for one; else ``None``.

        Multi-chunk execution uses ``_prepare_workspaces_for_chunk`` instead.
        """
        moe = self.moe
        if not moe.backend.input_requirement.requires_run_moe_workspace:
            return None

        num_rows = x.shape[0]
        if moe.use_dp and moe.comm is not None:
            # Communication path padding: dispatch outputs are
            # ``[num_dp_ranks * max_tokens_per_rank, ...]`` (or expert-major for
            # DeepEPLowLatency). Workspace must cover that footprint.
            if isinstance(moe.comm, DeepEPLowLatency):
                num_rows = moe.num_slots * max(all_rank_num_tokens)
            else:
                num_rows = moe._dp_padded_num_rows(all_rank_num_tokens)

        workspaces = moe.backend.get_workspaces([num_rows])
        return workspaces[0]

    def _prepare_workspaces_for_chunk(
        self,
        all_rank_num_tokens_list: List[Optional[List[int]]],
        chunk_size_list: List[int],
        use_multi_stream: bool,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Multi-chunk workspaces for backends that ask for one; else ``(None, None)``.

        Single-chunk execution uses ``_prepare_workspace_deepgemm`` instead.
        """
        moe = self.moe
        workspace_0 = None
        workspace_1 = None

        if not moe.backend.input_requirement.requires_run_moe_workspace:
            return workspace_0, workspace_1

        # Always need at least workspace_0; reuse chunk_0 size for workspace_1
        # since chunk 0 is always >= subsequent chunks under split_chunk.
        # Mirror ``_prepare_workspace_deepgemm``: DeepEPLowLatency dispatches
        # expert-major outputs sized ``num_slots * max_tokens_per_rank`` per
        # rank (one shard per slot), while other comms produce
        # ``num_dp_ranks * max_tokens_per_rank``. The workspace must cover
        # every valid row for each local expert; the FP8 block-scale core
        # bounds its views by the workspace size.
        if moe.use_dp and all_rank_num_tokens_list[0] is not None:
            max_tokens = max(all_rank_num_tokens_list[0])
            if isinstance(moe.comm, DeepEPLowLatency):
                chunk_size_0 = moe.num_slots * max_tokens
            else:
                chunk_size_0 = moe._dp_padded_num_rows(all_rank_num_tokens_list[0])
        else:
            chunk_size_0 = chunk_size_list[0]
        workspace_chunk_sizes = [chunk_size_0]

        if use_multi_stream:
            workspace_chunk_sizes.append(chunk_size_0)

        workspaces = moe.backend.get_workspaces(workspace_chunk_sizes)
        workspace_0 = workspaces[0]
        if use_multi_stream:
            workspace_1 = workspaces[1]

        return workspace_0, workspace_1

    # ------------------------------------------------------------------
    # Single / multi chunk dispatch
    # ------------------------------------------------------------------
    def _forward_single_chunk(
        self,
        x: Union[torch.Tensor, Fp4QuantizedTensor],
        router_logits: torch.Tensor,
        output_dtype: Optional[torch.dtype],
        all_rank_num_tokens: List[int],
        use_dp_padding: Optional[bool],
        do_finalize: bool = True,
        input_ids: Optional[torch.Tensor] = None,
        lora_params: Optional[Dict] = None,
        routing_aux: Optional[torch.Tensor] = None,
        input_ready_event: Optional[torch.cuda.Event] = None,
        moe_hooks: Optional[MoEForwardHooks] = None,
        unrouted_rows: Optional[torch.Tensor] = None,
        prerouted: Optional[PreroutedRouting] = None,
        lamport_fc2_out: Optional[torch.Tensor] = None,
        dispatch_start_event: Optional[torch.cuda.Event] = None,
    ) -> torch.Tensor:
        moe = self.moe
        is_first_call = moe.repeat_idx == 0
        is_last_call = moe.repeat_idx == moe.repeat_count - 1

        workspace = self._prepare_workspace_deepgemm(x, all_rank_num_tokens)

        return self._forward_chunk_impl(
            x,
            router_logits,
            output_dtype,
            all_rank_num_tokens,
            use_dp_padding,
            is_first_call,
            is_last_call,
            do_finalize,
            workspace=workspace,
            input_ids=input_ids,
            lora_params=lora_params,
            routing_aux=routing_aux,
            input_ready_event=input_ready_event,
            moe_hooks=moe_hooks,
            unrouted_rows=unrouted_rows,
            prerouted=prerouted,
            lamport_fc2_out=lamport_fc2_out,
            dispatch_start_event=dispatch_start_event,
        )

    def _forward_chunk_impl(
        self,
        x: Union[torch.Tensor, Fp4QuantizedTensor],
        router_logits: torch.Tensor,
        output_dtype: Optional[torch.dtype],
        all_rank_num_tokens: List[int],
        use_dp_padding: bool,
        is_first_call: bool,
        is_last_call: bool,
        do_finalize: bool = True,
        workspace: Optional[dict] = None,
        input_ids: Optional[torch.Tensor] = None,
        lora_params: Optional[Dict] = None,
        row_offset: Optional[int] = 0,
        routing_aux: Optional[torch.Tensor] = None,
        input_ready_event: Optional[torch.cuda.Event] = None,
        moe_hooks: Optional[MoEForwardHooks] = None,
        unrouted_rows: Optional[torch.Tensor] = None,
        prerouted: Optional[PreroutedRouting] = None,
        lamport_fc2_out: Optional[torch.Tensor] = None,
        dispatch_start_event: Optional[torch.cuda.Event] = None,
    ) -> torch.Tensor:
        """Unified per-chunk execution flow for all external-comm backends.

        ``row_offset`` is the first forward row this chunk covers (Router Replay
        capture); ``None`` disables capture for the chunk (DP empty-chunk
        substitution re-runs chunk 0's rows, which are already captured).

        Flow:
          1. EPLB - Start wait GPU stage (first call only, dynamic only)
          2. Apply routing (only if backend supports routing separation)
          3. EPLB - Update statistics and route (only if EPLB enabled)
          4. Communication prepare phase (NVLINK two-sided only)
          5. Quantization + dispatch (pre/post-quant adaptive ordering)
          6. backend.run_moe
          7. EPLB - Start CPU stage (last call only, dynamic only)
          8. Communication combine
          9. EPLB - Done CPU stage (last call only, dynamic only)
        """
        moe = self.moe

        # ========== Step 1: EPLB - Start wait GPU stage ==========
        moe._load_balancer_start_wait_gpu_stage(is_first_call)

        # Async input quantization: see _should_quantize_input_async.
        async_quant = None
        x_ready_event = None
        if self._should_quantize_input_async(x):
            # The quantization stream joins input_ready_event itself.
            async_quant = moe.backend.quantize_input_async(x, input_ready_event)
            input_ready_event = None

        # ========== Step 2: Apply routing ==========
        # External dispatch (Step 5) sends per-token expert/scale payloads, so
        # routing must be precomputed whenever a comm strategy is active — even
        # for backends whose run_moe can otherwise route internally from
        # router_logits (e.g. MarlinFusedMoE under attention-DP + EP).
        requires_separated_routing = (
            moe.backend._supports_load_balancer()
            or moe.routing_method.requires_separated_routing
            or moe.comm is not None
            or FORCE_SEPARATED_ROUTING
            or routing_aux is not None
        )
        supports_post_quant = moe.comm is None or moe.comm.supports_post_quant_dispatch()
        x_sf = None
        used_fused_route_quant = False
        fused_result = None
        sort_tables = None
        sorted_ids = None
        if requires_separated_routing:
            # A fused result is already quantized, so it needs post-quant dispatch.
            if supports_post_quant:
                if (
                    isinstance(x, torch.Tensor)
                    and routing_aux is None
                    and not moe.apply_router_weight_on_input
                    and not moe._using_dynamic_load_balancer()
                ):
                    # A fused route+quant reads an unquantized x; a quantized one is only routed.
                    input_ready_event = _wait_input_ready(input_ready_event)
                fused_result = self._try_fused_route_quant(
                    x,
                    router_logits,
                    routing_aux,
                    moe._warmup_placement_route_counters(row_offset),
                )
            # A routing kernel that also sorts writes tables for the ids it
            # produced, so they hold only if those ids reach this rank as is.
            sorted_result = None
            if fused_result is None and routing_aux is None and moe.sort_routing_applies:
                sorted_result = moe.backend.try_route_with_sort(router_logits)

            if sorted_result is not None:
                token_selected_experts, token_final_scales, sort_tables = sorted_result
                # The tables describe exactly these ids; hold on to them past the
                # perfect-router hook below, which may rebind token_selected_experts.
                sorted_ids = token_selected_experts
            elif fused_result is None:
                # Separated routing: ConfigurableMoE calls routing_method.
                if routing_aux is None:
                    token_selected_experts, token_final_scales = moe.routing_method.apply(
                        router_logits, input_ids
                    )
                else:
                    token_selected_experts, token_final_scales = moe.routing_method.apply_with_aux(
                        router_logits, input_ids, routing_aux
                    )
            else:
                token_selected_experts = fused_result.token_selected_experts
                token_final_scales = fused_result.token_final_scales
                x, x_sf = fused_result.x, fused_result.x_sf
                used_fused_route_quant = True
            if moe_hooks is not None:
                moe_hooks.run_post_routing()

            token_selected_experts = moe._maybe_get_perfect_router_expert_ids(
                token_selected_experts.to(torch.int32)
            )
            if row_offset is not None:
                route_capture = get_active_route_capture()
                if route_capture is not None:  # R3: in-graph device-buffer capture
                    route_capture.capture(moe.layer_idx, token_selected_experts, row_offset)

            assert token_selected_experts.shape[1] == moe.routing_method.experts_per_token
            assert token_selected_experts.shape == token_final_scales.shape
            assert token_selected_experts.dtype == torch.int32

            if prerouted is None and self._profile_moe_routing and custom_region_active("moe"):
                record_moe_routing(moe.layer_idx, moe.num_experts, token_selected_experts)

            # Backends disagree on routing-scale precision, so the requirement
            # names the dtype instead of the backend class.
            scales_dtype = moe.backend.input_requirement.routing_scales_dtype
            if scales_dtype is not None and token_final_scales is not None:
                if scales_dtype == torch.float32:
                    # Asking for float32 is asking for routing's own
                    # full-precision output, so the cast below must be a no-op.
                    # Several routing methods take an ``output_dtype``, and one
                    # configured to a narrower type has already dropped mantissa
                    # bits that widening here cannot recover -- which is what
                    # this check catches. A narrower request (TRTLLM-Gen's
                    # bfloat16) is a deliberate conversion, not a loss.
                    assert token_final_scales.dtype == torch.float32, (
                        f"{type(moe.backend).__name__} requires float32 routing "
                        f"scales, but {type(moe.routing_method).__name__} produced "
                        f"{token_final_scales.dtype}. Casting would widen a value "
                        "that already lost precision."
                    )
                token_final_scales = token_final_scales.to(scales_dtype)

            # apply_router_weight_on_input: fuse top-k weight onto x
            if moe.apply_router_weight_on_input:
                input_ready_event = _wait_input_ready(input_ready_event)
                if isinstance(x, Fp4QuantizedTensor):
                    raise ValueError("Cannot apply router weights to prequantized FP4 input.")
                assert x.dtype != torch.float8_e4m3fn, (
                    "Current workaround for apply_router_weight_on_input does not support fp8 input"
                )
                x = x * token_final_scales.to(x.dtype)
                # These strategies need non-None token_final_scales, so feed
                # all-ones after folding the real weights into x.
                if isinstance(moe.comm, (DeepEP, DeepEPLowLatency, NcclEP)):
                    token_final_scales = torch.ones_like(token_final_scales)
                else:
                    token_final_scales = None

        else:
            # Fused routing: backend handles routing internally; EPLB must be off.
            assert not moe._using_load_balancer(), (
                f"EPLB is enabled but backend {moe.backend.__class__.__name__} "
                f"has fused routing (does not support routing separation)"
            )
            if moe._enable_perfect_router_expert_ids:
                logger.warning_once(
                    "ENABLE_PERFECT_ROUTER=expert_ids has no effect on "
                    f"{moe.backend.__class__.__name__} here: it routes inside its "
                    "kernel, so there are no routed expert ids to replace. Use "
                    "ENABLE_PERFECT_ROUTER=1 instead; for TRTLLM, setting "
                    "TLLM_TRTLLMGEN_FORCE_SEPARATED_ROUTING=1 in every compared run "
                    "also works.",
                    key="perfect_router_expert_ids_fused_routing",
                )
            token_selected_experts = None
            token_final_scales = None

        if prerouted is not None and self._profile_moe_routing and custom_region_active("moe"):
            record_moe_routing(moe.layer_idx, moe.num_experts, prerouted.topk_ids)

        # Exclude padding from EPLB without changing Router Replay's logical routes.
        graph_padding = _get_supported_graph_padding(moe)
        if graph_padding is not None and token_selected_experts is not None:
            token_selected_experts = _mask_prefill_padding_routes(
                token_selected_experts, graph_padding, row_offset
            )

        # ========== Step 3: EPLB - Update statistics and route ==========
        if moe.layer_load_balancer and token_selected_experts is not None:
            # Only a fused-comm backend's routing launch counts its own picks (routes_counted).
            moe._load_balancer_count_warmup(token_selected_experts, router_logits, row_offset)
            moe._load_balancer_done_wait_gpu_stage(is_first_call)

            # NVLink two-sided / one-sided gather EPLB stats themselves; skip the
            # base helper's own AllReduce in that case (ignore_allreduce=True).
            ignore_allreduce = (
                self._is_using_nvlink_two_sided() or self._is_using_nvlink_one_sided()
            )
            moe._load_balancer_update_statistic(
                token_selected_experts,
                is_first_call,
                is_last_call,
                ignore_allreduce=ignore_allreduce,
            )

            token_selected_slots = moe._load_balancer_route(token_selected_experts, moe.use_dp)
            # EPLB remapping can replace masked padding routes before statistics run.
            if (
                graph_padding is not None
                and token_selected_slots is not None
                and token_selected_slots is not token_selected_experts
            ):
                token_selected_slots = _mask_prefill_padding_routes(
                    token_selected_slots, graph_padding, row_offset
                )
        else:
            token_selected_slots = token_selected_experts

        if token_selected_slots is not None:
            ExpertStatistic.set_layer(moe.layer_idx)
            ExpertStatistic.maybe_add_info(moe.num_slots, token_selected_slots)
        pre_replay_slots = token_selected_slots
        token_selected_slots = get_calibrator().maybe_collect_or_replay_slots(
            moe.num_slots, token_selected_slots
        )
        # Calibration replay can replace masked routes.
        if (
            graph_padding is not None
            and token_selected_slots is not None
            and token_selected_slots is not pre_replay_slots
        ):
            token_selected_slots = _mask_prefill_padding_routes(
                token_selected_slots, graph_padding, row_offset
            )
        if (
            unrouted_rows is not None
            and token_selected_slots is not None
            and moe.comm is not None
            and moe.comm.carries_unrouted_rows()
        ):
            token_selected_slots = token_selected_slots.masked_fill(unrouted_rows, -1)
        if sort_tables is not None and token_selected_slots is not sorted_ids:
            # Replaced (perfect-router), replayed (calibrator) or masked ids: the
            # routing kernel's tables describe other ids.
            sort_tables = None

        # ========== Step 4: Communication prepare phase (NVLINK two-sided only) ==========
        local_statistic_tensor_for_dispatch = None
        if self._is_using_nvlink_two_sided():
            local_statistic_tensor = None
            if is_last_call:
                local_statistic_tensor = moe._load_balancer_get_local_statistic_tensor()

            # prepare_dispatch stores alltoall_info in _dispatch_state and returns gathered_stats
            gathered_stats = moe.comm.prepare_dispatch(
                token_selected_slots, all_rank_num_tokens, local_statistic_tensor
            )

            if gathered_stats is not None:
                gathered_stats = gathered_stats.view((moe.mapping.moe_ep_size, moe.num_experts))
                moe._load_balancer_update_statistic_with_gathered_statistic(gathered_stats)
        # NVLinkOneSided gathers EPLB stats inside dispatch, not prepare_dispatch
        elif self._is_using_nvlink_one_sided():
            if moe.layer_load_balancer and is_last_call:
                local_statistic_tensor_for_dispatch = (
                    moe._load_balancer_get_local_statistic_tensor()
                )

        # ========== Step 5: Quantization + dispatch (pre/post-quant adaptive ordering) ==========
        input_ready_event = _wait_input_ready(input_ready_event)
        use_deep_ep_direct_metadata = False
        if dispatch_start_event is not None and moe.comm is None:
            dispatch_start_event.record()
        if moe.comm is not None:
            # Debug: optional dummy AllReduce to break load-balancing artifacts
            if moe.enable_dummy_allreduce:
                moe.dummy_allreduce()

            dispatch_kwargs = {}
            if local_statistic_tensor_for_dispatch is not None:
                dispatch_kwargs["eplb_local_stats"] = local_statistic_tensor_for_dispatch
            # Only DeepEP.dispatch reads this; every other strategy absorbs it
            # through **kwargs, so the request does not need a comm-side test.
            if moe.backend.input_requirement.requires_sanitized_expert_ids:
                dispatch_kwargs["enable_sanitize_expert_ids"] = True
            if isinstance(moe.comm, DeepEPLowLatency):
                use_deep_ep_direct_metadata = moe.backend.can_use_deep_ep_direct_metadata(
                    supports_post_quant
                )
                dispatch_kwargs["use_direct_expert_metadata"] = use_deep_ep_direct_metadata
                dispatch_kwargs["remove_adapter"] = use_deep_ep_direct_metadata

            uses_internal_dispatch_quantization = moe.comm.uses_internal_dispatch_quantization()
            if supports_post_quant:
                # Quantize -> Dispatch
                if not used_fused_route_quant:
                    x, x_sf = moe.backend.quantize_input(x)

                # W4AFP8 + DeepEPLowLatency needs pre_quant_scale_1; other strategies
                # absorb the kwarg via **kwargs so unconditional passing is safe.
                if hasattr(moe, "quant_scales") and moe.quant_scales is not None:
                    if hasattr(moe.quant_scales, "pre_quant_scale_1"):
                        dispatch_kwargs["pre_quant_scale"] = moe.quant_scales.pre_quant_scale_1
                if dispatch_start_event is not None:
                    dispatch_start_event.record()
                x, x_sf, token_selected_slots, token_final_scales = moe.comm.dispatch(
                    hidden_states=x,
                    hidden_states_sf=x_sf,
                    token_selected_slots=token_selected_slots,
                    token_final_scales=token_final_scales,
                    all_rank_num_tokens=all_rank_num_tokens,
                    use_dp_padding=use_dp_padding,
                    **dispatch_kwargs,
                )
                if local_statistic_tensor_for_dispatch is not None:
                    gathered_stats = moe.comm.get_eplb_gathered_statistics()
                    moe._load_balancer_update_statistic_with_gathered_statistic(gathered_stats)
            else:
                # Dispatch -> Quantize
                if dispatch_start_event is not None:
                    dispatch_start_event.record()
                x, x_sf, token_selected_slots, token_final_scales = moe.comm.dispatch(
                    hidden_states=x,
                    hidden_states_sf=None,  # not quantized yet
                    token_selected_slots=token_selected_slots,
                    token_final_scales=token_final_scales,
                    all_rank_num_tokens=all_rank_num_tokens,
                    use_dp_padding=use_dp_padding,
                    **dispatch_kwargs,
                )
                if not uses_internal_dispatch_quantization:
                    x, x_sf = moe.backend.quantize_input(x, post_quant_comm=False)
        else:
            # No comm: just quantize (or pick up the async result forked above)
            if async_quant is not None:
                x, x_sf, x_ready_event = async_quant
            elif not used_fused_route_quant:
                x, x_sf = moe.backend.quantize_input(x, post_quant_comm=False)

        # ========== Step 6: MoE computation ==========
        # If EPLB is enabled, token_selected_slots is slot ids; otherwise expert ids.
        ctx = self._build_run_context(
            x=x,
            x_sf=x_sf,
            token_selected_slots=token_selected_slots,
            token_final_scales=token_final_scales,
            router_logits=router_logits,
            do_finalize=do_finalize,
            output_dtype=output_dtype,
            all_rank_num_tokens=all_rank_num_tokens,
            lora_params=lora_params,
            use_deep_ep_direct_metadata=use_deep_ep_direct_metadata,
            x_ready_event=x_ready_event,
            # The tables index the fused launch's own expert ids: not after a remap or dispatch.
            routing_tables=(
                fused_result.routing_tables
                if fused_result is not None
                and token_selected_slots is fused_result.token_selected_experts
                else None
            ),
            prerouted=prerouted,
            lamport_fc2_out=lamport_fc2_out,
            sort_tables=sort_tables,
        )
        final_hidden_states = moe.backend.run_moe(
            ctx,
            workspace=(
                workspace if moe.backend.input_requirement.requires_run_moe_workspace else None
            ),
        )

        # ========== Step 7: EPLB - Start CPU stage ==========
        moe._load_balancer_start_set_cpu_stage(is_last_call)

        # ========== Step 7b: Model-owned finalize, before the combine ==========
        # ``do_finalize=False`` means the backend hands back the unfinalized
        # ``(gemm2_output, expert_weights, expanded_idx_to_permuted_idx)``
        # triple. A registered ``unfinalized_combine_fn`` ALWAYS runs on it,
        # with or without a comm strategy, so the forward's return type is a
        # function of static config alone: call sites unpack either a triple
        # or a dense tensor, and ``trtllm::moe_custom_op`` fixes the return
        # type at trace time. Under a comm strategy the finalize must run here
        # anyway -- no combine can carry the triple -- and the combine then
        # reduces already-finalized partials, which is correct only because
        # the finalize is computed from one ``(token, expert)`` row at a time.
        # That is the contract a model accepts by registering the hook, and
        # ``validate_backend`` rejected every configuration it cannot hold
        # under at construction. A comm strategy with no registered hook is
        # the one combination left to refuse at runtime, inside the helper.
        if not do_finalize and (moe.unfinalized_combine_fn is not None or moe.comm is not None):
            final_hidden_states = self._finalize_before_combine(
                final_hidden_states,
                token_selected_slots=token_selected_slots,
                token_final_scales=token_final_scales,
                output_dtype=output_dtype,
            )

        # ========== Step 8: Communication combine ==========
        if moe.comm is not None:
            if moe.enable_dummy_allreduce:
                moe.dummy_allreduce()
            all_rank_max_num_tokens = max(all_rank_num_tokens)
            # The caller's addend (the shared expert's output) when the combine adds it itself.
            addend_kwargs = {}
            if (
                moe_hooks is not None
                and moe_hooks.addend is not None
                and moe.comm.combine_fuses_addend(
                    all_rank_max_num_tokens, moe_hooks.addend.shape[0]
                )
            ):
                addend_kwargs = {"addend": moe_hooks.addend, "addend_ready": moe_hooks.addend_ready}
                moe_hooks.addend_fused = True
            final_hidden_states = moe.comm.combine(
                final_hidden_states,
                all_rank_max_num_tokens=all_rank_max_num_tokens,
                **addend_kwargs,
            )
        else:
            # Non-comm path: attention TP or single rank; only AllReduce if reduce_results
            if moe.parallel_size > 1 and moe.reduce_results:
                final_hidden_states = moe.all_reduce(final_hidden_states)

        # ========== Step 9: EPLB - Done CPU stage ==========
        moe._load_balancer_done_set_cpu_stage(is_last_call)

        return final_hidden_states

    def _finalize_before_combine(
        self,
        unfinalized: Union[List[torch.Tensor], Tuple[torch.Tensor, ...]],
        *,
        token_selected_slots: Optional[torch.Tensor],
        token_final_scales: Optional[torch.Tensor],
        output_dtype: Optional[torch.dtype],
    ) -> torch.Tensor:
        """Run the model's own finalize on the dispatched rows.

        Turns the backend's unfinalized triple into the dense per-dispatched-row
        tensor ``Communication.combine`` is typed for. The row count is the
        dispatched one (``ep_size * max_tokens_per_rank``), taken from the routing
        weights. The index map may flatten token and top-k dimensions, while a
        quantized layout is free to reinterpret ``x``'s leading dimension.

        ``token_selected_slots`` and ``token_final_scales`` must be the
        POST-dispatch copies: under attention DP this rank holds rows for
        tokens it does not own, and only the dispatched copies cover them.
        """
        moe = self.moe
        finalize_fn = moe.unfinalized_combine_fn
        if finalize_fn is None:
            # Reached only with an active comm strategy: the registered-hook
            # combinations were validated at construction, so this is the one
            # refusal that stays at runtime (``do_finalize`` is a forward
            # argument, not config).
            raise NotImplementedError(
                f"{type(moe.backend).__name__} was asked for do_finalize=False while "
                f"{type(moe.comm).__name__} is active, but the model registered no "
                "ConfigurableMoE.unfinalized_combine_fn. An unfinalized expert output "
                "cannot cross a communication combine: every strategy takes a dense "
                "per-token tensor. Either finalize in the backend (do_finalize=True) "
                "or register a finalize the scheduler can run before the combine."
            )
        if not isinstance(unfinalized, (list, tuple)) or len(unfinalized) != 3:
            raise NotImplementedError(
                f"unfinalized_combine_fn is registered but {type(moe.backend).__name__} "
                f"returned {type(unfinalized).__name__} for do_finalize=False instead of "
                "the (gemm2_output, expert_weights, expanded_idx_to_permuted_idx) triple."
            )
        if token_final_scales is None:
            raise NotImplementedError(
                "unfinalized_combine_fn needs the dispatched routing weights, but "
                "token_final_scales is None (apply_router_weight_on_input folds them "
                "into the activations). The two are not combinable."
            )
        gemm2_output, _expert_weights, expanded_idx_to_permuted_idx = unfinalized
        num_tokens = token_final_scales.shape[0]
        assert expanded_idx_to_permuted_idx.numel() == token_final_scales.numel(), (
            f"dispatched routing weights cover {token_final_scales.numel()} token-expert "
            f"slots but the index map covers {expanded_idx_to_permuted_idx.numel()}"
        )
        combined = finalize_fn(
            gemm2_output=gemm2_output,
            expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
            # A per-expert transform needs to know which expert (slot) each
            # row came from; the index map alone cannot answer that.
            token_selected_slots=token_selected_slots,
            routing_weights=token_final_scales,
            num_tokens=num_tokens,
        )
        # ``gemm2_output`` is hidden-padded for some kernels and the backend
        # only slices it on its own finalize path, so the hook must hand back
        # exactly the layer's hidden size for the combine to reduce.
        assert combined.shape == (num_tokens, moe.hidden_size), (
            f"unfinalized_combine_fn returned {tuple(combined.shape)}, expected "
            f"({num_tokens}, {moe.hidden_size}); gemm2_output is hidden-padded "
            "and the hook owns the slice."
        )
        # Cast BEFORE the combine, not after: the one-sided workspace's combine
        # region is sized from (hidden_size, act_dtype), so handing it a wider
        # payload than the model output dtype would overrun that region.
        return combined if output_dtype is None else combined.to(output_dtype)

    def _forward_multiple_chunks(
        self,
        x: Union[torch.Tensor, Fp4QuantizedTensor],
        router_logits: torch.Tensor,
        num_chunks: int,
        output_dtype: Optional[torch.dtype],
        all_rank_num_tokens: List[int],
        use_dp_padding: Optional[bool],
        do_finalize: bool = True,
        input_ids: Optional[torch.Tensor] = None,
        lora_params: Optional[Dict] = None,
        routing_aux: Optional[torch.Tensor] = None,
        moe_hooks: Optional[MoEForwardHooks] = None,
        unrouted_rows: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Multiple-chunk path with optional aux-stream overlap."""
        moe = self.moe

        # ========== Chunk preparation ==========
        all_rank_chunk_size_list = None
        if moe.use_dp:
            # DP: need all ranks' token counts for reducescatter
            all_rank_chunk_size_list = [
                moe.split_chunk(val, num_chunks) for val in all_rank_num_tokens
            ]
            all_rank_num_tokens_list = [
                [val[idx_chunk] for val in all_rank_chunk_size_list]
                for idx_chunk in range(num_chunks)
            ]
            chunk_size_list = all_rank_chunk_size_list[moe.rank]

            # AllToAll cannot consume an all-zero rank; substitute 1 token.
            if moe.enable_alltoall:
                all_rank_num_tokens_list = [
                    [1 if val == 0 else val for val in val_list]
                    for val_list in all_rank_num_tokens_list
                ]
        else:
            all_rank_num_tokens_list = [None] * num_chunks
            chunk_size_list = moe.split_chunk(x.shape[0], num_chunks)

        if isinstance(x, Fp4QuantizedTensor):
            raise ValueError("Cannot split prequantized FP4 input across MoE chunks.")
        x_list = x.split(chunk_size_list)
        router_logits_list = router_logits.split(chunk_size_list)
        input_ids_list = (
            input_ids.split(chunk_size_list) if input_ids is not None else [None] * num_chunks
        )
        routing_aux_list = (
            list(routing_aux.split(chunk_size_list))
            if routing_aux is not None
            else [None] * num_chunks
        )
        unrouted_rows_list = (
            list(unrouted_rows.split(chunk_size_list))
            if unrouted_rows is not None
            else [None] * num_chunks
        )

        # A backend that reuses its buffers across calls can have only one chunk
        # in flight, and each chunk's output is gone once the next one runs.
        # A backend whose grid must be co-resident cannot overlap two chunks.
        input_requirement = moe.backend.input_requirement
        reuses_buffers = input_requirement.run_moe_reuses_buffers
        use_multi_stream = (
            not moe.enable_alltoall
            and moe.aux_stream is not None
            and not reuses_buffers
            and not input_requirement.run_moe_requires_coresident_grid
        )

        # ========== Setup auxiliary stream ==========
        if use_multi_stream:
            moe.event_dict[EventType.Main].record()
            with torch.cuda.stream(moe.aux_stream):
                moe.event_dict[EventType.Main].wait()

        # ========== DeepGemm workspaces ==========
        workspace_0, workspace_1 = self._prepare_workspaces_for_chunk(
            all_rank_num_tokens_list, chunk_size_list, use_multi_stream
        )

        # ========== Empty-chunk substitution (DP only) ==========
        # Host-only bookkeeping, so keep it in Python state. A tensor here
        # costs an allocation per call plus a Tensor.__bool__ dispatch per
        # chunk read below, on a path that runs once per MoE layer per step.
        # It is also a latent hazard: the tensor only lands on the host
        # because no device is requested, and a CUDA one would turn each read
        # into a device-to-host sync that is illegal under CUDA Graph capture.
        chunked_used = [True] * num_chunks
        if moe.use_dp:
            # The split heuristic guarantees chunk 0 has >= 1 token, so it can
            # stand in for any empty chunk on this rank. Without substitution,
            # the per-chunk dispatch would launch with 0-token shape and the
            # peers would see a barrier mismatch.
            assert x_list[0].numel() != 0, "chunk 0 shouldn't be empty"
            x_list = list(x_list)
            router_logits_list = list(router_logits_list)
            input_ids_list = list(input_ids_list)
            for idx_chunk in range(num_chunks):
                _x = x_list[idx_chunk]
                if _x.numel() == 0:
                    chunked_used[idx_chunk] = False
                    x_list[idx_chunk] = x_list[0]
                    router_logits_list[idx_chunk] = router_logits_list[0]
                    input_ids_list[idx_chunk] = input_ids_list[0]
                    routing_aux_list[idx_chunk] = routing_aux_list[0]
                    unrouted_rows_list[idx_chunk] = unrouted_rows_list[0]
            # Mirror the empty-chunk substitution above into the work list:
            # all_rank_num_tokens_list feeds the varsize collectives, so every
            # rank must patch EVERY empty entry, not just its own -- the size
            # vectors have to be identical on all ranks. all_rank_chunk_size_list
            # is the untouched ground truth used to detect the empty chunks.
            for idx_chunk in range(num_chunks):
                vec = all_rank_num_tokens_list[idx_chunk]
                for j in range(len(vec)):
                    if all_rank_chunk_size_list[j][idx_chunk] == 0:
                        vec[j] = all_rank_chunk_size_list[j][0]
            x_list = tuple(x_list)
            router_logits_list = tuple(router_logits_list)
            input_ids_list = tuple(input_ids_list)

        # ========== Execute chunking with overlap ==========
        outputs_list = []
        # Router Replay: chunk-local routing rows map to forward rows
        # [row_offset, row_offset + chunk_size); substituted empty chunks
        # (chunked_used False) recompute chunk 0 and must not be captured.
        row_offset = 0
        for idx_chunk, (
            x_chunk,
            router_logits_chunk,
            input_ids_chunk,
            routing_aux_chunk,
            unrouted_rows_chunk,
        ) in enumerate(
            zip(x_list, router_logits_list, input_ids_list, routing_aux_list, unrouted_rows_list)
        ):
            is_first_call = idx_chunk == 0 and moe.repeat_idx == 0
            is_last_call = idx_chunk == num_chunks - 1 and moe.repeat_idx == moe.repeat_count - 1
            chunk_row_offset = row_offset if chunked_used[idx_chunk] else None

            if use_multi_stream:
                # Alternate streams; each chunk fully owns its (forward + reducescatter).
                # Even chunks use aux_stream so chunk 0 is isolated from outer main-stream traffic.
                if idx_chunk % 2 == 0:
                    with torch.cuda.stream(moe.aux_stream):
                        outputs = self._forward_chunk_impl(
                            x_chunk,
                            router_logits_chunk,
                            output_dtype,
                            all_rank_num_tokens_list[idx_chunk],
                            use_dp_padding,
                            is_first_call,
                            is_last_call,
                            do_finalize,
                            workspace=workspace_0,
                            input_ids=input_ids_chunk,
                            lora_params=lora_params,
                            row_offset=chunk_row_offset,
                            routing_aux=routing_aux_chunk,
                            moe_hooks=moe_hooks,
                            unrouted_rows=unrouted_rows_chunk,
                        )
                else:
                    outputs = self._forward_chunk_impl(
                        x_chunk,
                        router_logits_chunk,
                        output_dtype,
                        all_rank_num_tokens_list[idx_chunk],
                        use_dp_padding,
                        is_first_call,
                        is_last_call,
                        do_finalize,
                        workspace=workspace_1,
                        input_ids=input_ids_chunk,
                        lora_params=lora_params,
                        row_offset=chunk_row_offset,
                        routing_aux=routing_aux_chunk,
                        moe_hooks=moe_hooks,
                        unrouted_rows=unrouted_rows_chunk,
                    )
            else:
                outputs = self._forward_chunk_impl(
                    x_chunk,
                    router_logits_chunk,
                    output_dtype,
                    all_rank_num_tokens_list[idx_chunk],
                    use_dp_padding,
                    is_first_call,
                    is_last_call,
                    do_finalize,
                    workspace=workspace_0,
                    input_ids=input_ids_chunk,
                    lora_params=lora_params,
                    row_offset=chunk_row_offset,
                    routing_aux=routing_aux_chunk,
                    moe_hooks=moe_hooks,
                    unrouted_rows=unrouted_rows_chunk,
                )

            row_offset += chunk_size_list[idx_chunk]
            if chunked_used[idx_chunk]:
                # The last chunk needs no copy: no further ``run_moe`` runs
                # before the ``torch.cat`` below, which copies it anyway.
                needs_copy = reuses_buffers and idx_chunk != num_chunks - 1
                outputs_list.append(outputs.clone() if needs_copy else outputs)

        # ========== Wait for auxiliary stream to complete ==========
        if use_multi_stream:
            with torch.cuda.stream(moe.aux_stream):
                moe.event_dict[EventType.MoeChunkingOverlap].record()
            moe.event_dict[EventType.MoeChunkingOverlap].wait()

        outputs = torch.cat(outputs_list)
        return outputs

    # ------------------------------------------------------------------
    # Backend run_moe inputs (external-comm only)
    # ------------------------------------------------------------------
    def _plan_onesided_workspace(
        self,
        all_rank_num_tokens: Optional[List[int]],
        output_dtype: Optional[torch.dtype],
        do_finalize: bool,
    ) -> Tuple[Optional[torch.Tensor], bool]:
        """Decide the NVLinkOneSided combine payload buffer for this forward.

        Returns ``(moe_output, payload_in_workspace)``. Both are decided on
        every path, including the ones that opt out, so the flag can never be
        inherited from a previous forward.
        """
        moe = self.moe
        if not isinstance(moe.comm, NVLinkOneSided):
            return None, False

        if not do_finalize:
            # The backend returns the unfinalized triple and writes nothing
            # into the combine payload buffer, so the payload is NOT in the
            # workspace however capable the backend is. Claiming otherwise
            # makes moe_a2a_combine read an unwritten workspace region and
            # reduce garbage silently, because the flag -- not the tensor
            # argument -- is what combine() believes. The finalize that runs
            # before the combine produces a fresh tensor, which has to be
            # staged like any other caller-owned payload.
            return None, False

        if not moe.backend.supports_moe_output_in_alltoall_workspace():
            # Backend emits its own output tensor; a workspace buffer would be
            # left unfilled while combine() read from it.
            return None, False

        # None means "no override": the buffer matches the model output dtype.
        workspace_dtype = moe.backend.input_requirement.onesided_workspace_dtype or output_dtype

        assert all_rank_num_tokens is not None, (
            "all_rank_num_tokens must be provided for NVLinkOneSided backend"
        )
        runtime_max_tokens_per_rank = max(all_rank_num_tokens)

        moe_output = moe.comm.get_combine_payload_tensor_in_workspace(
            runtime_max_tokens_per_rank, moe.hidden_size, workspace_dtype
        )
        return moe_output, True

    def _build_run_context(
        self,
        *,
        x: torch.Tensor,
        x_sf: Optional[torch.Tensor],
        token_selected_slots: Optional[torch.Tensor],
        token_final_scales: Optional[torch.Tensor],
        router_logits: Optional[torch.Tensor],
        do_finalize: bool,
        output_dtype: Optional[torch.dtype],
        all_rank_num_tokens: Optional[List[int]],
        lora_params: Optional[Dict],
        use_deep_ep_direct_metadata: bool = False,
        x_ready_event: Optional[torch.cuda.Event] = None,
        routing_tables: Optional[MoERoutingTables] = None,
        prerouted: Optional[PreroutedRouting] = None,
        lamport_fc2_out: Optional[torch.Tensor] = None,
        sort_tables: Optional[MoESortTables] = None,
    ) -> MoERunContext:
        """The single ``run_moe`` argument set, identical for every backend.

        The only per-backend decision left here is dropping ``lora_params``
        for backends that do not fuse routed-expert LoRA: handing them one
        would silently produce un-adapted output.
        """
        moe = self.moe
        return MoERunContext(
            token_selected_experts=token_selected_slots,
            token_final_scales=token_final_scales,
            x=x,
            x_sf=x_sf,
            x_ready_event=x_ready_event,
            output_dtype=output_dtype,
            do_finalize=do_finalize,
            lora_params=lora_params if moe.backend.capabilities.supports_moe_lora else None,
            router_logits=router_logits,
            all_rank_num_tokens=all_rank_num_tokens,
            routing_tables=routing_tables,
            comm_plan=self._build_comm_plan(
                all_rank_num_tokens,
                output_dtype,
                do_finalize,
                use_deep_ep_direct_metadata=use_deep_ep_direct_metadata,
            ),
            prerouted=prerouted,
            lamport_fc2_out=lamport_fc2_out,
            sort_tables=sort_tables,
        )

    def _build_comm_plan(
        self,
        all_rank_num_tokens: Optional[List[int]],
        output_dtype: Optional[torch.dtype],
        do_finalize: bool,
        use_deep_ep_direct_metadata: bool = False,
    ) -> MoECommPlan:
        """The comm-layer facts for this forward, derived once for every backend.

        Backends read the fields they care about and ignore the rest, so the
        set of facts no longer depends on which class is running.
        """
        moe = self.moe
        # Pre-quant dispatch: SFs arrive swizzled; post-quant dispatch: SFs
        # arrive unswizzled. Backends use this to skip a re-swizzle.
        supports_post_quant = moe.comm is not None and moe.comm.supports_post_quant_dispatch()
        moe_output, payload_in_workspace = self._plan_onesided_workspace(
            all_rank_num_tokens=all_rank_num_tokens,
            output_dtype=output_dtype,
            do_finalize=do_finalize,
        )
        if isinstance(moe.comm, NVLinkOneSided):
            # combine() still reads the flag off the strategy; the plan stays
            # the single place that decides its value.
            moe.comm.payload_in_workspace = payload_in_workspace
        recv_expert_count = None
        deep_ep_expert_capacity = None
        if use_deep_ep_direct_metadata:
            assert isinstance(moe.comm, DeepEPLowLatency)
            recv_expert_count, deep_ep_expert_capacity = (
                moe.comm.get_expert_major_dispatch_metadata()
            )
        return MoECommPlan(
            input_sf_swizzled=not supports_post_quant,
            enable_alltoall=moe.enable_alltoall,
            moe_output=moe_output,
            payload_in_workspace=payload_in_workspace,
            recv_expert_count=recv_expert_count,
            deep_ep_expert_capacity=deep_ep_expert_capacity,
            use_deep_ep_direct_metadata=use_deep_ep_direct_metadata,
            compact_dispatch_output=moe.comm is not None and moe.comm.dispatch_output_is_compact(),
        )


# ============================================================================
# Fused-comm scheduler (MegaMoE-style)
# ============================================================================


class FusedCommMoEScheduler(MoEScheduler):
    """Fused-comm scheduler: backend's fused kernel owns the EP exchange.

    Invariants (see MOE_SCHEDULER_DESIGN.md / mega_moe/CHUNKING_DESIGN.md):

    1. Reject ``Fp4QuantizedTensor`` activation; backend.quantize_input
       owns the BF16 -> FP8 conversion.
    2. Ignore ``use_dp_padding`` (no host-side cross-rank shape alignment).
    3. Use ``mapping.moe_ep_rank`` for local token count, not global rank.
    4. Strip ADP padding before splitting tensors.
    5. ``had_meta=False`` -> pass ``None`` per-chunk so inner falls back to
       ``num_tokens=x.shape[0]`` (avoids IndexError on moe_ep_rank>0).
    6. ``num_chunks = max(real_all_rank_num_tokens)`` (not the generic
       ``calculate_num_chunks``; that one falls back to ``sum()`` for
       ``comm is None`` and would diverge per rank).
    7. Launch every chunk on every EP rank, including zero-token chunks,
       so peers can cross the in-kernel NVLink barrier.
    8. No external Communication.dispatch / Communication.combine.
    9. No multi-stream chunk overlap.
    10. Reject a backend declaring ``input_requirement.run_moe_reuses_buffers``:
        chunk outputs are kept, never copied, so such a backend would alias.
    11. A launch that reads the forward's live-row word (``moe/live_rows.py``;
        the MegaMoE CuteDSL route staging does, for kernels whose top-k reduce
        masks dropped routes) must cover the rank's whole forward, rows
        request-major with padding last: launches over one
        of several chunks run inside ``live_rows.part_of_the_forward()``, and
        under Helix CP + attention DP the engine registers no word. EPLB
        statistics still count the dropped rows.

    ``repeat_idx`` advancement is done by ``ConfigurableMoE.forward_impl``
    after this scheduler returns. The scheduler must not rotate
    ``moe.repeat_idx``.
    """

    def routes_from_logit_partials(self, routing_aux: Optional[torch.Tensor]) -> bool:
        """Accept partials only for a matching fused or adaptive route-only consumer; routing aux,
        input weighting, host migration and replica plans need full logits."""
        moe = self.moe
        if moe._load_balancer_uses_replica_plan():
            return False
        return (
            self._route_quant_eligible(routing_aux) and moe.backend.takes_router_logit_partials()
        ) or self._partials_route(routing_aux) is not None

    def forward(
        self,
        x: Union[torch.Tensor, Fp4QuantizedTensor],
        router_logits: torch.Tensor,
        *,
        do_finalize: bool,
        output_dtype: Optional[torch.dtype],
        all_rank_num_tokens: Optional[List[int]],
        use_dp_padding: Optional[bool],
        input_ids: Optional[torch.Tensor],
        lora_params: Optional[Dict] = None,
        routing_aux: Optional[torch.Tensor] = None,
        input_ready_event: Optional[torch.cuda.Event] = None,
        moe_hooks: Optional[MoEForwardHooks] = None,
        unrouted_rows: Optional[torch.Tensor] = None,
        prerouted: Optional[PreroutedRouting] = None,
        lamport_fc2_out: Optional[torch.Tensor] = None,
        dispatch_start_event: Optional[torch.cuda.Event] = None,
    ) -> torch.Tensor:
        """Sequential multi-chunk path for MegaMoE-style backends.

        Single-chunk case is just ``num_chunks == 1`` -- no separate fast
        path. Invariants enforced here (see class docstring): identical
        ``num_chunks`` per rank computed from ``max()``, ADP padding
        stripped before splitting, zero-token chunks still launch the
        kernel for the cross-rank barrier.
        """
        del use_dp_padding  # MegaMoE has no host-side cross-rank shape alignment.
        del unrouted_rows  # Filler rows route like the others here.
        if prerouted is not None:
            raise ValueError("fused-comm MoE backends route in-kernel")
        if lamport_fc2_out is not None:
            raise ValueError("fused-comm MoE backends finalize in-kernel")
        _wait_input_ready(input_ready_event)
        if dispatch_start_event is not None:
            dispatch_start_event.record()

        # Fused-comm (MegaMoE) backends cannot carry LoRA adapters; routed-expert
        # MoE LoRA is supported only on the CUTLASS backend. Reject rather than
        # silently ignore.
        if lora_params:
            raise NotImplementedError(
                "Routed-expert MoE LoRA is not supported by the fused-comm "
                "(MegaMoE) scheduler; only the CUTLASS backend supports it."
            )

        if isinstance(x, Fp4QuantizedTensor):
            raise NotImplementedError(
                "Fused-comm MoE expects BF16 activation; "
                "quantization happens in backend.quantize_input."
            )

        # ``run_moe_reuses_buffers`` is an external-comm promise today: this
        # scheduler already runs its chunks on one stream, but ``_run_chunks``
        # keeps the tensor each chunk returned, so a backend whose next call
        # overwrites it would hand ``torch.cat`` the same storage num_chunks
        # times -- the last chunk's rows, silently, for every chunk. Refuse the
        # combination rather than honour half of it.
        if self.moe.backend.input_requirement.run_moe_reuses_buffers:
            raise NotImplementedError(
                f"{type(self.moe.backend).__name__} declares "
                "run_moe_reuses_buffers; the fused-comm (MegaMoE) scheduler "
                "does not copy chunk outputs and cannot drive it."
            )

        x_real, rl_real, input_ids_real, real_all_rank_num_tokens, ep_rank, had_meta = (
            self._strip_adp_padding(x, router_logits, input_ids, all_rank_num_tokens)
        )
        num_chunks, x_chunks, rl_chunks, all_rank_chunk_size_list = self._compute_chunk_layout(
            x_real, rl_real, real_all_rank_num_tokens, ep_rank
        )
        input_ids_chunks = []
        if input_ids_real is not None:
            chunk_size_list = all_rank_chunk_size_list[ep_rank]
            input_ids_chunks = (
                _split_rows(input_ids_real, chunk_size_list) if input_ids_real.numel() > 0 else []
            )
        routing_aux_chunks = []
        if routing_aux is not None and x_real.shape[0] > 0:
            routing_aux_chunks = _split_rows(
                _leading_rows(routing_aux, x_real.shape[0]), all_rank_chunk_size_list[ep_rank]
            )
        # With more than one chunk, each chunk's launches cover part of the forward's rows.
        part = live_rows.part_of_the_forward() if num_chunks > 1 else contextlib.nullcontext()
        with part:
            outputs = self._run_chunks(
                x_chunks,
                rl_chunks,
                input_ids_chunks,
                num_chunks=num_chunks,
                x_real=x_real,
                rl_real=rl_real,
                all_rank_chunk_size_list=all_rank_chunk_size_list,
                had_meta=had_meta,
                output_dtype=output_dtype,
                do_finalize=do_finalize,
                routing_aux_chunks=routing_aux_chunks,
            )
        if not outputs:
            cast_dtype = output_dtype if output_dtype is not None else x.dtype
            return x.new_empty((0, x.shape[1]), dtype=cast_dtype)
        output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
        return self._as_rank_partial_if_reduced_externally(output)

    def _as_rank_partial_if_reduced_externally(self, output: torch.Tensor) -> torch.Tensor:
        """Match the external-comm output contract under attention TP (TEP).

        With attention TP and ``reduce_results=False``, an external-comm
        backend returns a rank partial that the caller all-reduces across the
        TP group, usually together with the shared-expert partial. The fused
        kernel instead returns the globally combined routed output on every
        rank, so that same all-reduce would sum it ``tp_size`` times. Keep it
        on TP rank 0 and return zeros elsewhere; the caller's all-reduce then
        restores it exactly. Callers built with
        ``accepts_global_routed_output=True`` compose the global output
        themselves and receive it unchanged.
        """
        moe = self.moe
        if (
            moe.parallel_size <= 1
            or moe.use_dp
            or moe.reduce_results
            or moe.accepts_global_routed_output
            or moe.mapping.tp_rank == 0
        ):
            return output
        return torch.zeros_like(output)

    def _strip_adp_padding(
        self,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: Optional[torch.Tensor],
        all_rank_num_tokens: Optional[List[int]],
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], List[int], int, bool]:
        """Slice ADP padding off ``x`` / ``router_logits`` using moe_ep_rank.

        SymmBuffer exchange is EP-scoped, so we index the per-rank token count
        via ``moe.mapping.moe_ep_rank``, not ``self.rank``. ``had_meta`` lets
        the per-chunk impl fall back to ``num_tokens=x.shape[0]`` (avoids
        ``[len-1 list][moe_ep_rank>0]`` IndexError when no metadata is
        provided, e.g. dummy / single-rank forwards).
        """
        moe = self.moe
        # A single count is local (non-DP) metadata, not one entry per EP rank:
        # indexing it with moe_ep_rank > 0 would raise.
        had_meta = all_rank_num_tokens is not None and len(all_rank_num_tokens) > 1
        if had_meta:
            # Force plain Python int: downstream torch.Tensor.split and range()
            # reject torch 0-d tensor / numpy scalar elements, and the public
            # ``Optional[List[int]]`` type hint is not runtime-enforced.
            real_all_rank_num_tokens = [int(v) for v in all_rank_num_tokens]
            if len(real_all_rank_num_tokens) != moe.mapping.moe_ep_size:
                raise ValueError(
                    "Fused-comm MoE token metadata must contain one count per EP rank; "
                    f"got {len(real_all_rank_num_tokens)} counts for EP size "
                    f"{moe.mapping.moe_ep_size}."
                )
            ep_rank = moe.mapping.moe_ep_rank
        else:
            real_local = int(all_rank_num_tokens[0]) if all_rank_num_tokens else int(x.shape[0])
            real_all_rank_num_tokens = [real_local]
            ep_rank = 0
        real_local = real_all_rank_num_tokens[ep_rank]
        assert real_local <= x.shape[0], (
            f"real_local ({real_local}) > x.shape[0] ({x.shape[0]}); "
            "all_rank_num_tokens may not be indexed correctly."
        )
        # ADP padding stripped before split, else trailing rows silently
        # drift into chunk-0 or torch.split shape-errors.
        x_real = _leading_rows(x, real_local)
        rl_real = _leading_rows(router_logits, real_local)
        input_ids_real = _leading_rows(input_ids, real_local) if input_ids is not None else None
        return x_real, rl_real, input_ids_real, real_all_rank_num_tokens, ep_rank, had_meta

    def _compute_chunk_layout(
        self,
        x_real: torch.Tensor,
        rl_real: torch.Tensor,
        real_all_rank_num_tokens: List[int],
        ep_rank: int,
    ) -> Tuple[int, List[torch.Tensor], List[torch.Tensor], List[List[int]]]:
        """Compute per-rank/per-chunk shape and the actual tensor splits.

        ``num_chunks`` uses ``max()``, not ``moe.calculate_num_chunks``: the
        latter falls back to ``sum()`` when ``comm is None`` and would diverge
        per rank, breaking the in-kernel cross-rank barrier (class invariant 6).
        ``... else 0`` defends against an empty meta list (caller passing
        ``[]`` instead of ``None``); ``max([])`` would otherwise raise.

        ``all_rank_chunk_size_list[r][c]`` = tokens rank r contributes to
        chunk c. ``split_chunk`` evenly partitions ``v`` into exactly
        ``num_chunks`` pieces (zero-padded when v < num_chunks, including
        v == 0), so every row has the same length and ``chunk_size_list``
        below is this rank's row.
        """
        moe = self.moe
        real_local = real_all_rank_num_tokens[ep_rank]

        max_real = max(real_all_rank_num_tokens) if real_all_rank_num_tokens else 0
        num_chunks = max(
            1,
            (max_real + moe.moe_max_num_tokens - 1) // moe.moe_max_num_tokens,
        )

        all_rank_chunk_size_list = [
            moe.split_chunk(v, num_chunks) for v in real_all_rank_num_tokens
        ]
        chunk_size_list = all_rank_chunk_size_list[ep_rank]
        # ``else []`` shortcut for real_local == 0: equivalent to
        # x_real.split([0]*num_chunks) but skips the no-op torch call. The
        # zero-token fallback in ``_run_chunks`` then fires for every chunk.
        x_chunks = _split_rows(x_real, chunk_size_list) if real_local > 0 else []
        rl_chunks = _split_rows(rl_real, chunk_size_list) if real_local > 0 else []
        return num_chunks, x_chunks, rl_chunks, all_rank_chunk_size_list

    def _run_chunks(
        self,
        x_chunks: List[torch.Tensor],
        rl_chunks: List[torch.Tensor],
        input_ids_chunks: List[torch.Tensor],
        *,
        num_chunks: int,
        x_real: torch.Tensor,
        rl_real: torch.Tensor,
        all_rank_chunk_size_list: List[List[int]],
        had_meta: bool,
        output_dtype: Optional[torch.dtype],
        do_finalize: bool,
        routing_aux_chunks: Optional[List[torch.Tensor]] = None,
    ) -> List[torch.Tensor]:
        """Drive the per-chunk kernel launches, padding zero-token chunks.

        Standard EPLB stage hooks and statistics AllReduce only fire at the
        (first|last) chunk of the (first|last) repeat, matching the
        external-comm path. A per-layer dynamic EPLB layer instead plans every
        chunk and releases that chunk's replica plan after its kernel. The
        ``idx_chunk >= len(x_chunks)`` branch only triggers when
        ``real_local == 0`` (this rank has no tokens but peers do): class
        invariant 7 says launch every chunk on every EP rank so the in-kernel
        NVLink barrier (SymmBuffer collective) can synchronize.
        """
        moe = self.moe
        outputs: List[torch.Tensor] = []
        row_offset = 0  # Router Replay: first forward row of the current chunk
        for idx_chunk in range(num_chunks):
            is_first_call = idx_chunk == 0 and moe.repeat_idx == 0
            is_last_call = idx_chunk == num_chunks - 1 and moe.repeat_idx == moe.repeat_count - 1

            if idx_chunk < len(x_chunks):
                x_chunk = x_chunks[idx_chunk]
                rl_chunk = rl_chunks[idx_chunk]
                input_ids_chunk = input_ids_chunks[idx_chunk] if input_ids_chunks else None
                routing_aux_chunk = routing_aux_chunks[idx_chunk] if routing_aux_chunks else None
            else:
                # Shape ``(0, hidden_size)`` keeps dtype/device/column-width
                # intact so routing / quantize / run_moe execute as no-ops
                # without shape errors before reaching the barrier.
                x_chunk = x_real.new_empty((0, x_real.shape[1]))
                rl_chunk = rl_real[0:0]
                input_ids_chunk = None
                routing_aux_chunk = None

            per_chunk_all_rank = (
                [lst[idx_chunk] for lst in all_rank_chunk_size_list] if had_meta else None
            )

            # Bracket the whole chunk, not ``run_moe``: overrides of ``_forward_chunk`` (e.g. the
            # GLM Rubin direct stage) launch the kernel themselves on some ranks only.
            if moe.enable_dummy_allreduce:
                moe.dummy_allreduce()
            out_chunk = self._forward_chunk(
                x_chunk,
                rl_chunk,
                output_dtype=output_dtype,
                all_rank_num_tokens=per_chunk_all_rank,
                do_finalize=do_finalize,
                is_first_call=is_first_call,
                is_last_call=is_last_call,
                input_ids=input_ids_chunk,
                row_offset=row_offset,
                routing_aux=routing_aux_chunk,
            )
            if moe.enable_dummy_allreduce:
                moe.dummy_allreduce()
            row_offset += x_chunk.shape[0]
            outputs.append(out_chunk)
        return outputs

    def _may_fuse_route_quant(
        self, routing_aux: Optional[torch.Tensor], uses_replica_plan: Optional[bool] = None
    ) -> bool:
        """Whether the backend may be offered ``try_fused_route_quant`` for this chunk.

        A fused result stands for ``routing_method.apply`` plus ``quantize_input``. It cannot take
        an auxiliary routing input, and a replica plan remaps the routes after routing unless the
        backend's fused launch hands the planner the expert IDs (``replica_plan_fuses_route_quant``).
        Rewrites after the launch (a load balancer's slots, the perfect router, REPLAY calibration)
        are covered by the backends' restaging of the rewritten ids. ``_try_fused_route_quant``
        then applies the backend-independent conditions.
        """
        if uses_replica_plan is None:
            uses_replica_plan = self.moe._load_balancer_uses_replica_plan()
        return routing_aux is None and (
            not uses_replica_plan or self.moe.backend.replica_plan_fuses_route_quant
        )

    def _forward_chunk(
        self,
        x: Union[torch.Tensor, Fp4QuantizedTensor],
        router_logits: torch.Tensor,
        *,
        output_dtype: Optional[torch.dtype],
        all_rank_num_tokens: Optional[List[int]],
        do_finalize: bool,
        is_first_call: bool = True,
        is_last_call: bool = True,
        input_ids: Optional[torch.Tensor] = None,
        row_offset: int = 0,
        routing_aux: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run a single chunk through the fused-comm backend.

        ``row_offset`` is the first (ADP-stripped) forward row of this chunk,
        used by Router Replay capture to place chunk-local routing rows.

        Inputs are already ADP-stripped by the caller; ``x.shape[0]`` is
        the true unpadded per-rank token count for this chunk.
        ``x.shape[0] == 0`` is valid: the kernel still launches so peers
        can cross ``nvlink_barrier``.

        EPLB hook ordering (matches ``ExternalCommMoEScheduler._forward_chunk_impl``):
        ``start_wait_gpu_stage`` -> routing -> ``done_wait_gpu_stage`` ->
        ``update_statistic(ignore_allreduce=False)`` -> ``route`` ->
        quantize -> ``run_moe`` -> ``start_set_cpu_stage`` ->
        ``done_set_cpu_stage``. The statistic AllReduce runs on the load
        balancer's auxiliary stream under multi-stream and the fused kernel
        must not run alongside it: the scheduler joins it before ``run_moe``,
        except for a backend that declares ``takes_before_launch`` (CuteDSL),
        whose ``run_moe`` joins it (``MoERunContext.before_launch``) after its
        staging, right before the fused launch.
        ``start/done_set_cpu_stage`` are placed AFTER ``run_moe``; otherwise
        dynamic-EPLB weight migration would race with the fused kernel using
        those weights. A per-layer dynamic EPLB layer has no CPU stage and no
        host statistics: it only gets ``route`` and the post-``run_moe``
        ``start_set_cpu_stage``, which releases its replica plan.
        """
        moe = self.moe
        assert not moe.apply_router_weight_on_input, (
            "Fused-comm MoE does not support apply_router_weight_on_input"
        )
        assert do_finalize, "Fused-comm MoE always finalizes inside the fused kernel"

        if isinstance(x, Fp4QuantizedTensor):
            raise NotImplementedError(
                "Fused-comm MoE expects BF16 activation; "
                "quantization happens in backend.quantize_input."
            )
        if output_dtype is None:
            output_dtype = x.dtype

        # Index per moe_ep_rank, not self.rank: SymmBuffer exchange is EP-scoped.
        if all_rank_num_tokens is not None:
            num_tokens = int(all_rank_num_tokens[moe.mapping.moe_ep_rank])
        else:
            num_tokens = x.shape[0]
        assert num_tokens <= x.shape[0], f"num_tokens ({num_tokens}) > x.shape[0] ({x.shape[0]})"

        x_chunk_real = _leading_rows(x, num_tokens)
        router_logits_chunk_real = _leading_rows(router_logits, num_tokens)
        input_ids_chunk_real = (
            _leading_rows(input_ids, num_tokens) if input_ids is not None else None
        )

        # Per-layer dynamic EPLB plans on the GPU; the CPU-stage and
        # statistics hooks below are no-ops for it, so it skips them.
        uses_replica_plan = moe._load_balancer_uses_replica_plan()

        # ----- EPLB: drain previous CPU rebalance -----
        # Static EPLB early-returns inside the helper; only the dynamic
        # balancer actually waits.
        if not uses_replica_plan:
            moe._load_balancer_start_wait_gpu_stage(is_first_call)

        # CuteDSL needs the scheduler's rank-identical chunk maximum to select
        # one adaptive bucket on every EP rank; using a local token count could
        # diverge and deadlock its in-kernel NVLink barrier. Set before routing so
        # a fused route+quant launch can write straight into that bucket.
        set_adaptive = getattr(moe.backend, "set_adaptive_launch_tokens", None)
        if set_adaptive is not None:
            set_adaptive(
                max(all_rank_num_tokens) if all_rank_num_tokens else None,
                output_dtype=output_dtype,
            )

        # ----- routing -----
        # int32 matches the EPLB stats kernel contract used by the external-comm
        # path; the fused-comm backend casts to int64 internally. A replica plan
        # remaps the routes after routing, so its layers route separately unless
        # the backend's fused launch hands the planner the expert IDs.
        fuses_route_quant = not uses_replica_plan or moe.backend.replica_plan_fuses_route_quant
        # Read once, where the head reads it (only a chunk that routes in a fused launch).
        route_counters = (
            moe._warmup_placement_route_counters(row_offset)
            if num_tokens > 0 and fuses_route_quant
            else None
        )
        fused_result = (
            self._try_fused_route_quant(
                x_chunk_real,
                router_logits_chunk_real,
                routing_aux,
                route_counters,
                first=is_first_call,
                adaptive=True,
            )
            if num_tokens > 0 and fuses_route_quant
            else None
        )
        partial_routes = None
        if num_tokens > 0 and fused_result is None:
            partial_routes = self._route_only(router_logits_chunk_real, routing_aux)
        if num_tokens > 0:
            if fused_result is not None:
                token_selected_experts = fused_result.token_selected_experts
                token_final_scales = fused_result.token_final_scales
            elif partial_routes is not None:
                token_selected_experts, token_final_scales = partial_routes
            elif routing_aux is None:
                token_selected_experts, token_final_scales = moe.routing_method.apply(
                    router_logits_chunk_real, input_ids_chunk_real
                )
            else:
                token_selected_experts, token_final_scales = moe.routing_method.apply_with_aux(
                    router_logits_chunk_real,
                    input_ids_chunk_real,
                    _leading_rows(routing_aux, num_tokens),
                )
            if token_selected_experts.dtype != torch.int32:
                token_selected_experts = token_selected_experts.to(torch.int32)
            token_selected_experts = moe._maybe_get_perfect_router_expert_ids(
                token_selected_experts
            )
            route_capture = get_active_route_capture()
            if route_capture is not None:  # R3: in-graph device-buffer capture
                route_capture.capture(moe.layer_idx, token_selected_experts, row_offset)
            if token_final_scales.dtype != torch.float32:
                token_final_scales = token_final_scales.to(torch.float32)
        else:
            device = x.device
            token_selected_experts = torch.empty(
                (0, moe.routing_method.experts_per_token),
                dtype=torch.int32,
                device=device,
            )
            token_final_scales = torch.empty(
                (0, moe.routing_method.experts_per_token),
                dtype=torch.float32,
                device=device,
            )

        if self._profile_moe_routing and custom_region_active("moe"):
            record_moe_routing(moe.layer_idx, moe.num_experts, token_selected_experts)

        # An adaptive layer whose routes a separate launch produced keeps the expert ids where the
        # launch bucket's dispatch router maps and counts them, as a fused route+quant would leave
        # them; a bucket without the adaptive route keeps the balancer's route op below.
        staged_router_route = None
        if (
            num_tokens > 0
            and fused_result is None
            and not uses_replica_plan
            and getattr(moe.layer_load_balancer, "router_route", None) is not None
        ):
            staged_router_route = self._staged_router_route(
                x_chunk_real, routing_aux, route_counters, is_first_call
            )

        # ----- EPLB: update stats + remap expert ids -> slot ids -----
        # Per-layer dynamic EPLB plans from the routes that the layer-wise
        # calibrator records or replays, so they are recorded before the route,
        # as expert IDs; otherwise the recorded routes are the slots routed to.
        # With the load balancer off, slots are expert IDs, so one recording
        # drives both arms.
        statistic_allreduce_pending = False
        fused_prepare = getattr(moe.backend, "supports_fused_prepare", lambda: False)()
        deferred_route = None
        if uses_replica_plan:
            token_selected_experts = _record_routes(moe, token_selected_experts, moe.num_experts)
            token_selected_slots = moe._load_balancer_route(token_selected_experts, moe.use_dp)
            planner: "PerLayerDynamicMoeLayerLoadBalancer" = moe.layer_load_balancer
            replica_plan = planner.require_replica_plan()
        else:
            if moe.layer_load_balancer and num_tokens > 0:
                if fused_result is None or not fused_result.routes_counted:
                    moe._load_balancer_count_warmup(
                        token_selected_experts, router_logits_chunk_real, row_offset
                    )
            maps_expert_slots = getattr(moe.backend, "maps_expert_slots", False)
            if fused_result is not None and fused_result.routes_mapped:
                # The dispatch router maps the bucket's expert ids to slots and counts them; in a
                # batch with context requests the balancer counts the generation rows apart.
                moe._load_balancer_done_wait_gpu_stage(is_first_call)
                record_routed_rows = getattr(moe.layer_load_balancer, "record_routed_rows", None)
                if record_routed_rows is not None:
                    record_routed_rows(token_selected_experts)
                token_selected_slots = token_selected_experts
            elif staged_router_route is not None:
                # run_moe stages the expert ids into the launch bucket, whose dispatch router maps
                # and counts them: no statistics update, route op or slot recording here; in a
                # batch with context requests the balancer counts the generation rows apart.
                moe._load_balancer_done_wait_gpu_stage(is_first_call)
                moe.backend.set_adaptive_route_launch(staged_router_route, num_tokens)
                record_routed_rows = getattr(moe.layer_load_balancer, "record_routed_rows", None)
                if record_routed_rows is not None:
                    record_routed_rows(token_selected_experts)
                token_selected_slots = token_selected_experts
            elif moe.layer_load_balancer and not maps_expert_slots:
                statistic_allreduce_pending = True
                moe._load_balancer_done_wait_gpu_stage(is_first_call)
                # ignore_allreduce=False: the fused kernel has no side channel
                # for an external stats gather. The base helper runs its own
                # EP-wide AllReduce, gated to is_last_call=True, on the load
                # balancer's auxiliary stream under multi-stream; it is joined
                # before the fused launch (see MoE compute below).
                moe._load_balancer_update_statistic(
                    token_selected_experts,
                    is_first_call,
                    is_last_call,
                    ignore_allreduce=False,
                )
                if (
                    fused_prepare
                    and fused_result is None
                    and moe.layer_load_balancer.stages_routes
                    and not _routes_recorded()
                ):
                    # run_moe launches the route with its input staging; nothing reads the slots before.
                    deferred_route = functools.partial(
                        moe._load_balancer_route,
                        token_selected_experts,
                        moe.use_dp,
                        token_final_scales=token_final_scales,
                    )
                    token_selected_slots = token_selected_experts
                else:
                    # A recorder that may replace the slots (expert statistics, the layer-wise
                    # calibrator) gets them outside the launch bucket: run_moe then stages the
                    # slots it returns together with the gate weights.
                    token_selected_slots = moe._load_balancer_route(
                        token_selected_experts,
                        moe.use_dp,
                        token_final_scales=None if _routes_recorded() else token_final_scales,
                    )
                    token_selected_slots = _record_routes(moe, token_selected_slots, moe.num_slots)
            elif maps_expert_slots:
                # A static placement the backend applies itself (into the launch bucket when the
                # routing launch wrote it): it takes expert IDs, recorded as the slots they go to.
                token_selected_slots = _record_backend_slots(moe, token_selected_experts)
            else:
                token_selected_slots = _record_routes(moe, token_selected_experts, moe.num_slots)
            replica_plan = None

        # ----- quantize / prepare -----
        if fused_result is not None:
            moe_input, x_sf = fused_result.x, fused_result.x_sf
        elif fused_prepare:
            # MegaMoE can fuse BF16->MXFP8 quantization with the SymmBuffer
            # topk copies, so keep the original activations and let run_moe
            # prepare its workspace.
            moe_input = x_chunk_real
            x_sf = None
        elif replica_plan is None:
            # Delegate to ``backend.quantize_input`` so each fused-comm backend
            # owns its own empty-tensor layout. Both MegaMoEDeepGemm and
            # MegaMoECuteDsl short-circuit ``x.shape[0] == 0`` inside their
            # quantize_input contracts.
            moe_input, x_sf = moe.backend.quantize_input(x_chunk_real)
        else:
            # Leave the plan's SMs to its concurrent HALO-Q/TMA kernel.
            moe_input, x_sf = moe.backend.quantize_input(
                x_chunk_real, reserved_sms=replica_plan.reserved_sms
            )

        # ----- MoE compute -----
        # The fused kernel waits for the other ranks inside the kernel, so it
        # must not run alongside the statistic allreduce on the load
        # balancer's auxiliary stream (eager or replayed). A backend that
        # takes ``before_launch`` (CuteDSL) issues the wait after its staging,
        # which then overlaps the allreduce too; for any other backend the
        # wait is issued here.
        before_launch = None
        if statistic_allreduce_pending:
            if getattr(moe.backend, "takes_before_launch", False):
                before_launch = moe._load_balancer_wait_for_statistic_allreduce
            else:
                moe._load_balancer_wait_for_statistic_allreduce()
        # ``token_selected_slots`` is in [0, num_slots), matching the kernel's
        # ``num_experts`` template parameter (SymmBuffer / weights sized to
        # num_slots in quantization.py).
        # Fused-comm backends own the EP exchange, so there is no comm plan:
        # nothing outside the fused kernel decided anything about this forward.
        out = moe.backend.run_moe(
            MoERunContext(
                token_selected_experts=token_selected_slots,
                token_final_scales=token_final_scales,
                x=moe_input,
                x_sf=x_sf,
                output_dtype=output_dtype,
                replica_plan=replica_plan,
                before_launch=before_launch,
                route=deferred_route,
            )
        )

        # ----- EPLB: start/done CPU rebalance, AFTER run_moe -----
        # The external-comm path overlaps CPU stage with ``comm.combine``;
        # fused-comm has no external combine, so start_set fires
        # immediately after the fused kernel and done_set drains it. Placing
        # start_set before run_moe would let dynamic-EPLB migration race the
        # kernel.
        moe._load_balancer_start_set_cpu_stage(is_last_call)
        if not uses_replica_plan:
            moe._load_balancer_done_set_cpu_stage(is_last_call)

        return out


# ============================================================================
# Factory
# ============================================================================


def create_moe_scheduler(moe: "ConfigurableMoE") -> MoEScheduler:
    """Pick the scheduler matching ``moe.backend.scheduler_kind``."""
    kind = moe.backend.scheduler_kind
    if kind == MoESchedulerKind.FUSED_COMM:
        return FusedCommMoEScheduler(moe)
    if kind == MoESchedulerKind.EXTERNAL_COMM:
        return ExternalCommMoEScheduler(moe)
    raise ValueError(
        f"Unknown MoE scheduler kind {kind!r} on backend "
        f"{type(moe.backend).__name__}. Set ``scheduler_kind`` to one of "
        f"{[k.name for k in MoESchedulerKind]}."
    )
