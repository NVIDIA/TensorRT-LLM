# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adaptive EPLB of the dep16 generation server: its MoE layers registered with the engine's balancer, and the
adaptive route handed to MegaMoE's dispatch router.

DeepSeek-V4 gets this from the generic MoE stack (``create_moe`` + MEGAMOE_CUTEDSL). This target launches MegaMoE
itself (``kernels/moe/rubin_megamoe.py``) from its own weight table, so it supplies the same three pieces:

* **Layer registration and the backend protocol.** :func:`register_layers` adds every MoE layer to the engine's
  ``AdaptiveMoeLoadBalancer`` with ``num_slots / ep_size`` local slots (the 56 home experts, then the replica
  slots) through ``catalog/moe/eplb.py``. :class:`K31Dep16AdaptiveBackend` is the layer's ``AdaptiveEplbBackend``:
  it names the seven slot planes of the weight table (``core.w``; no copy), which the balancer moves into MNNVL
  memory and installs replicas into, and times the decode kernels for the time model.
* **The route.** A routing launch of more than 256 rows (the multi-CTA top-16) maps the expert ids to slots and
  counts them itself (:func:`route_slot_map`), with the dispatch router's device code, and the launch takes no
  adaptive route. Below that, and in a batch with context requests, :func:`router_kwargs` hands the balancer's
  ``router_route`` to the launch (the op's ``adaptive_route_*`` tail), so the dispatch router maps the expert ids
  that the bucket routing writes into the launch bucket to slots and counts them. The gate is the bucket's kernel
  capability and the balancer, not the routing method (the router reads ids only).
* **Mixed steps.** On a generation server a batch with context requests counts its generation rows only: with a
  balancer that records routed rows (``records_routed_rows``) the router maps every row without counting and
  :func:`record_routed_rows` counts them; otherwise :func:`route_fallback` maps and counts with the adaptive route
  op before the kernel without the adaptive route. On an aggregated server a step with context tokens on any rank
  counts nothing and routes by the installed table, through the same calls.

``balance: off`` registers no layer and the weight table holds the 56 home slots per rank only, so no replica slot
is allocated; ``num_slots`` is still checked against the expert count.
"""

from __future__ import annotations

import time
import weakref
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

import torch
from torch import nn

from tensorrt_llm._torch.modeling_v2.catalog.moe.eplb import AdaptiveEplbBackendModule
from tensorrt_llm.logger import logger

from .kernels.moe.rubin_megamoe import (
    TOPK_DTYPE,
    MegaMoeBucket,
    MegaMoeRouteStaging,
    MegaMoeWorkspace,
    bucket_for,
    run_in_bucket,
    select_bucket,
    stage,
)
from .ops.moe.rubin_megamoe_quantize import rubin_megamoe_quantize

#: The layer's slot planes in the weight table (``l{layer}_moe_{name}``), leading axis the local slot, and their
#: byte alignments in the MNNVL block: the four NVFP4 weight / scale planes and the three per-slot FP32 scalars
#: the kernel reads (the generic backend's seven-plane ABI).
SLOT_PLANES: Tuple[Tuple[str, int], ...] = (
    ("fc1_w", 512),
    ("fc1_s", 512),
    ("fc2_w", 512),
    ("fc2_s", 512),
    ("fc31_alpha", 16),
    ("fc2_alpha", 16),
    ("fc1_norm_const", 16),
)
TOP_K = 16


def adaptive_balancer(num_experts: int) -> Optional[Any]:
    """The engine's adaptive EPLB balancer when it balances (mode ``adaptive``, ``balance`` on), else None.

    The configuration's capacity for ``num_experts`` is checked first, under ``balance`` off too
    (``adaptive_eplb_balancer``)."""
    from tensorrt_llm._torch.modeling_v2.catalog.moe.eplb import adaptive_eplb_balancer

    return adaptive_eplb_balancer(num_experts)


def local_slots(role: str, local_experts: int, num_experts: int) -> int:
    """Weight slots per rank: the balancer's ``num_local_slots`` on a generation server it balances, else the
    home experts (also under ``balance`` off, whose capacity is checked here)."""
    balancer = adaptive_balancer(num_experts) if role == "generation" else None
    if balancer is None:
        return local_experts
    slots = int(balancer.num_local_slots)
    if slots < local_experts:
        raise ValueError(
            f"adaptive EPLB: {slots} local slots hold fewer than the {local_experts} home experts"
        )
    return slots


class K31Dep16AdaptiveBackend(AdaptiveEplbBackendModule):
    """One MoE layer's ``AdaptiveEplbBackend`` over the target's weight table (the planes are ``core.w``'s
    parameters, not copies) and MegaMoE workspace."""

    def __init__(self, core: Any, layer: int, layer_load_balancer: Any) -> None:
        super().__init__()
        self._core = weakref.ref(core)
        self.global_layer_idx = int(layer)
        self.layer_idx = int(layer_load_balancer.layer_idx)
        self.layer_load_balancer = layer_load_balancer
        # The MNNVL block the planes point into once moved (the balancer sets it).
        self.adaptive_eplb_block: Optional[object] = None
        # The bucket a calibration step's route op stages into (``route_staging``), only while it runs.
        self._calibration_bucket: Optional[MegaMoeBucket] = None
        self._staging_handed_out = False
        self._decode_tactic_source = "no lookup yet"

    # ---- the planes -------------------------------------------------------------------------------------------
    def _core_or_raise(self) -> Any:
        core = self._core()
        if core is None:
            raise RuntimeError(f"MoE layer {self.global_layer_idx}: the target was released")
        return core

    def get_parameter(self, target: str) -> nn.Parameter:
        core = self._core_or_raise()
        key = f"l{self.global_layer_idx}_moe_{target}"
        if key not in core.w:
            raise AttributeError(
                f"MoE layer {self.global_layer_idx} has no slot plane {target!r} ({key!r})"
            )
        return core.w[key]

    @property
    def slot_id_dtype(self) -> torch.dtype:
        return TOPK_DTYPE

    def slot_weight_planes(self) -> List[Tuple[str, int]]:
        return list(SLOT_PLANES)

    def check_weights_movable(self) -> None:
        if self.adaptive_eplb_block is not None:
            raise RuntimeError(
                f"MoE layer {self.global_layer_idx}: its slot planes are already in MNNVL memory"
            )

    def _experts(self) -> tuple:
        return tuple(self.get_parameter(name) for name, _ in SLOT_PLANES)

    def _workspace(self) -> MegaMoeWorkspace:
        return self._core_or_raise()._rt.megamoe

    # ---- the calibration's launches -----------------------------------------------------------------------------
    def route_staging(self, num_tokens: int, top_k: int, device: torch.device) -> Optional[Any]:
        """The calibration bucket's index and weight staging, which the route op of a timed step fills."""
        bucket = self._calibration_bucket
        if bucket is None or top_k != TOP_K or num_tokens > bucket.max_tokens:
            return None
        self._staging_handed_out = True
        return MegaMoeRouteStaging(bucket.topk_idx, bucket.topk_weights, bucket.max_tokens, None)

    def _calibration_launch(
        self,
        ws: MegaMoeWorkspace,
        bucket: MegaMoeBucket,
        experts: tuple,
        in_scale: torch.Tensor,
        x: torch.Tensor,
        gates: torch.Tensor,
        step: Callable[[], torch.Tensor],
        agree: Optional[Callable] = None,
    ) -> None:
        """One launch of a calibration step: its host part (the step's routes into the bucket, the
        quantization and staging), then the bucket's kernel. With ``agree``, every rank votes once per
        launch, which raises on every rank if any rank failed: a host part's error instead of
        launching; else at the op's last host step before the enqueue (``megamoe_before_enqueue``), or
        a launch's error before it, after the launch. None enters the kernel alone."""
        tokens, failure = int(x.shape[0]), None
        try:
            self._calibration_bucket, self._staging_handed_out = bucket, False
            try:
                slots = step()
            finally:
                self._calibration_bucket = None
            handed_out, self._staging_handed_out = self._staging_handed_out, False
            rubin_megamoe_quantize(
                x,
                in_scale,
                bucket.activation,
                bucket.activation_sf,
                bucket.topk_idx,
                bucket.topk_weights,
            )
            if not handed_out:
                stage(bucket, None, None, slots, gates, tokens, ws.top_k, False)
        except Exception as error:  # noqa: BLE001 - voted when agree is given
            failure = error
        if failure is not None:
            if agree is not None:
                agree(failure)
            raise failure
        if agree is None:
            run_in_bucket(ws, bucket, experts, tokens)
            return
        from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
            megamoe_before_enqueue,
        )

        voted = []

        def vote(error):  # once per launch, on every rank
            if not voted:
                voted.append(error)
                agree(error)

        try:
            with megamoe_before_enqueue(lambda: vote(None)):
                run_in_bucket(ws, bucket, experts, tokens)
        except Exception as error:  # noqa: BLE001 - a failure before the enqueue is voted
            vote(error)
            raise
        vote(None)  # a launch that enqueued no kernel

    def _decode_tactic(self, tokens: int) -> Optional[Tuple]:
        from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op
        from tensorrt_llm._utils import get_sm_version

        ws = self._workspace()
        bucket = select_bucket(ws, int(tokens))
        if bucket.precomputed_tactic is not None:
            # The bucket launches its explicit tactic (run_in_bucket), whether or not it ran yet.
            self._decode_tactic_source = "the bucket's explicit tactic"
            return op._unpack_tactic(op._parse_precomputed_tactic(bucket.precomputed_tactic))
        max_t = bucket.max_tokens
        key = op.megamoe_launch_key(
            ws.ep_size, ws.top_k, ws.num_local_experts, ws.hidden, ws.intermediate, max_t, "bf16"
        )
        launched = op._MEGAMOE_LAUNCHED_TACTICS.get(key)
        if launched is not None:
            self._decode_tactic_source = "a launch"
            return launched
        self._decode_tactic_source = "the default tables, no launch yet"
        return op._default_megamoe_tactic_for_problem(
            sm_version=get_sm_version(),
            max_tokens_per_rank=max_t,
            num_tokens=int(tokens),
            apply_topk_in_fc1=False,
            in_kernel_fc2_reduce=False,
            combine_format="bf16",
        )

    def record_decode_launches(self, on: bool) -> None:
        """Have the MegaMoE launches note the tactic each runs (``on``), which :meth:`_decode_tactic` reads, or
        stop; off by default, so a launch notes nothing."""
        from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

        op.record_megamoe_launched_tactics(on)

    def decode_calibration_identity(self, tokens: List[int]) -> Dict[str, object]:
        from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

        ws = self._workspace()
        core = self._core_or_raise()
        tactics, buckets, tiles = {}, {}, {}
        for t in tokens:
            try:
                buckets[str(int(t))] = int(select_bucket(ws, int(t)).max_tokens)
            except RuntimeError:
                continue
            tactic = self._decode_tactic(int(t))
            tactics[str(int(t))] = "autotune" if tactic is None else repr(tactic)
            tiles[str(int(t))] = None if tactic is None else op.megamoe_token_tile_rows(tactic)
            logger.info(
                f"Kimi K3.1 MegaMoE decode bucket of {t} tokens: tile rows {tiles[str(int(t))]}, tactic from "
                f"{self._decode_tactic_source}"
            )
        return dict(
            backend=type(self).__name__,
            combine_format="bf16",
            hidden_size=int(ws.hidden),
            intermediate_size=int(ws.intermediate),
            expand_intermediate_size=int(2 * ws.intermediate),
            num_experts=int(core.dims.num_experts),
            top_k=int(ws.top_k),
            tactics=tactics,
            launch_buckets=buckets,
            launch_ladder=[int(bucket.max_tokens) for bucket in ws.buckets],
            tile_rows=tiles,
        )

    def decode_time_model(
        self, expert_bytes: int, rates: Tuple[float, float], *, tile_rows: int
    ) -> Dict[str, float]:
        """The generic MegaMoE backend's decode time structure (``decode_time_model``) at this layer's geometry."""
        ws = self._workspace()
        bandwidth, peak = rates
        row_us = 2.0 * ws.hidden * (3 * ws.intermediate) / peak * 1e6
        return dict(
            per_active_slot_us=expert_bytes / bandwidth * 1e6,
            per_extra_tile_us=tile_rows * row_us,
            per_row_us=row_us,
            hot_slot_extra_tile_us=tile_rows / 2 * row_us,
            scale=1.0,
            tile_rows=int(tile_rows),
        )

    @staticmethod
    def max_sm_clock_mhz() -> int:
        """The GPU's maximum SM clock (NVML), which prices the calibration's device sleep."""
        import pynvml

        from tensorrt_llm._torch.utils import get_device_uuid

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByUUID(get_device_uuid(torch.cuda.current_device()))
            return pynvml.nvmlDeviceGetMaxClockInfo(handle, pynvml.NVML_CLOCK_SM)
        finally:
            pynvml.nvmlShutdown()

    def prepare_time_decode_steps(self, tokens: int, sm_clock_mhz: int) -> Callable:
        """The collective timer of decode steps of ``tokens`` tokens per GPU on this layer: each step's routes go
        into the bucket (the route op through :meth:`route_staging`, or staged slots), its fixed activation is
        quantized there, and the bucket's kernel runs on them. Every rank runs the same launches."""
        ws = self._workspace()
        device = torch.device("cuda", torch.cuda.current_device())
        tokens = int(tokens)
        bucket = bucket_for(ws, tokens, tokens)
        generator = torch.Generator(device=device)
        generator.manual_seed(int(ws.ep_rank))
        x = torch.randn(
            (tokens, ws.hidden), generator=generator, device=device, dtype=torch.bfloat16
        )
        gates = torch.full((tokens, ws.top_k), 1.0 / ws.top_k, dtype=torch.float32, device=device)
        experts = self._experts()
        in_scale = self._core_or_raise().w[f"l{self.global_layer_idx}_moe_fc31_in_scale"]

        def launch(step: Callable[[], torch.Tensor], agree: Optional[Callable] = None) -> None:
            self._calibration_launch(ws, bucket, experts, in_scale, x, gates, step, agree)

        @torch.inference_mode()
        def time_steps(
            steps: List[Callable[[], torch.Tensor]],
            *,
            warmup: int,
            iters: int,
            agree: Optional[Callable] = None,
            probes: Optional[List[Callable[[], torch.Tensor]]] = None,
        ) -> Tuple[List[float], float]:
            # As the generic MegaMoE backend: the first step, or the timer's probes with their host
            # parts voted, before the host time is taken.
            for step in probes or steps[:1]:
                launch(step, agree)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(warmup + iters):  # these and the timed launches vote too
                launch(steps[0], agree)
            host_us = (time.perf_counter() - start) * 1e6 / (warmup + iters)
            torch.cuda.synchronize()
            cycles = int(2 * host_us * (warmup + iters) * sm_clock_mhz)
            events = []
            for step in steps:
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                torch.cuda._sleep(cycles)
                for _ in range(warmup):
                    launch(step, agree)
                begin.record()
                for _ in range(iters):
                    launch(step, agree)
                end.record()
                events.append((begin, end))
            torch.cuda.synchronize()
            return [a.elapsed_time(b) * 1e3 / iters for a, b in events], host_us

        return time_steps


def register_layers(core: Any) -> Tuple[Optional[nn.ModuleList], Dict[int, Any]]:
    """Register every MoE layer of a generation server with the balancer :func:`adaptive_balancer` returns, in the
    order the layers run: ``(backends, {layer: handle})``, or ``(None, {})`` without one."""
    if getattr(core, "role", None) != "generation":
        return None, {}
    d = core.dims
    balancer = adaptive_balancer(d.num_experts)
    if balancer is None:
        return None, {}
    slots = d.local_slots or d.local_experts
    if slots != int(balancer.num_local_slots):
        raise RuntimeError(
            f"Kimi K3.1 dep16: {slots} weight slots per rank, "
            f"the balancer has {balancer.num_local_slots}"
        )
    from tensorrt_llm._torch.modeling_v2.catalog.moe.eplb import adaptive_eplb_add_layer

    backends = nn.ModuleList()
    handles: Dict[int, Any] = {}
    for layer in d.moe_layers:
        handle = adaptive_eplb_add_layer(balancer, d.num_experts, TOP_K, slots)
        backends.append(K31Dep16AdaptiveBackend(core, layer, handle))
        handles[layer] = handle
    logger.info(
        f"Kimi K3.1 dep16: adaptive EPLB balances {len(handles)} MoE layers, {slots} slots per rank "
        f"({slots - d.local_experts} replica slots)"
    )
    return backends, handles


def router_kwargs(
    handle: Any, bucket: MegaMoeBucket, num_tokens: int, *, first: bool, multi_chunk: bool = False
) -> Optional[dict]:
    """The op's ``adaptive_route_*`` tail for a launch of ``num_tokens`` rows on ``bucket`` whose topk_idx holds
    expert ids, or None (no balancer, a kernel without the adaptive route, or a batch with context requests on a
    balancer without ``records_routed_rows``): the caller then maps the ids with :func:`route_fallback`."""
    if handle is None:
        return None
    if not bucket.routes_adaptive:
        logger.info_once(
            f"Kimi K3.1 dep16 adaptive EPLB: the kernel of bucket {bucket.max_tokens} has no adaptive route in "
            "its dispatch router, so its routes go through the adaptive EPLB route op",
            key=("k31_dep16_no_adaptive_router", bucket.max_tokens),
        )
        return None
    from tensorrt_llm._torch.modeling_v2.catalog.moe.eplb import adaptive_route

    route = adaptive_route(handle, first)
    if route is None:
        return None
    from tensorrt_llm._torch.moe import live_rows

    device = bucket.combine_output.device
    # As the generic backend: a bucket whose kernel drops masked routes counts the forward's live rows only; the
    # chunks of a split step count every row they hold.
    word = (
        live_rows.current_word(device)
        if bucket.masks_invalid_routes and not multi_chunk
        else live_rows.all_rows_word(device)
    )
    return dict(
        adaptive_route_experts=int(handle.expert_count),
        adaptive_route_tables=route.table,
        adaptive_route_stats=route.stats,
        adaptive_route_forwards=route.forwards,
        adaptive_route_stats_enabled=route.stats_enabled,
        adaptive_route_live_word=word,
        adaptive_route_stats_tokens=int(num_tokens),
        adaptive_route_stats_first=bool(route.first_call),
    )


#: Routing launches of at least this many rows (the multi-CTA top-16) write slot ids themselves
#: (``ops.moe.rubin_route_topk_out``'s ``slot_map``); the cluster kernel of fewer rows has no slot map, so the
#: dispatch router maps those. A measurement that compares the two paths at one width raises it past that width.
ROUTE_SLOT_MAP_MIN_ROWS = 257


class RouteSlotMap(NamedTuple):
    """The operands of a routing launch that writes slot ids (``kernels.moe.rubin_route_slots``): the layer's packed
    route table row (int32 ``counts | starts | slots | cumulative_shares``), statistics row (float32 per expert),
    forward count (int64), recording flag (int32), live-row word (int32), the rows the launch counts at most, whether
    it is the layer's first call of the forward, this EP rank and the layer's slots (all ranks)."""

    tables: torch.Tensor
    stats: torch.Tensor
    forwards: torch.Tensor
    stats_enabled: torch.Tensor
    live_word: torch.Tensor
    stats_tokens: int
    stats_first: bool
    ep_rank: int
    num_slots: int


def route_slot_map(
    handle: Any, bucket: MegaMoeBucket, num_tokens: int, *, first: bool, multi_chunk: bool = False
) -> Optional[Any]:
    """The ``slot_map`` of the routing launch of ``num_tokens`` rows into ``bucket``, or None: the routing then
    writes expert ids and the launch maps them as before (:func:`router_kwargs`, else :func:`route_fallback`).

    None without a balancer, below ``ROUTE_SLOT_MAP_MIN_ROWS`` rows (the cluster kernel has no slot map), and in a
    batch with context requests (only its generation rows count, which the router's ``record_routed_rows`` path
    counts from the expert ids). Otherwise it takes the layer's route
    exactly as :func:`router_kwargs` would (one ``router_route`` per launch, the same live-row word rule and
    counted rows), so the slots and the statistics are the router's; the MegaMoE launch then takes no
    ``adaptive_route_*`` arguments (its kernel without the adaptive route)."""
    if handle is None or num_tokens < ROUTE_SLOT_MAP_MIN_ROWS:
        return None
    manager = getattr(handle, "manager", None)
    if manager is None or getattr(manager, "counted_rows", None) is not None:
        return None
    from tensorrt_llm._torch.modeling_v2.catalog.moe.eplb import adaptive_route
    from tensorrt_llm._torch.moe import live_rows

    route = adaptive_route(handle, first)
    if route is None:
        return None
    device = bucket.combine_output.device
    word = (
        live_rows.current_word(device)
        if bucket.masks_invalid_routes and not multi_chunk
        else live_rows.all_rows_word(device)
    )
    return RouteSlotMap(
        tables=route.table,
        stats=route.stats,
        forwards=route.forwards,
        stats_enabled=route.stats_enabled,
        live_word=word,
        stats_tokens=int(num_tokens),
        stats_first=bool(route.first_call),
        ep_rank=int(manager.ep_rank),
        num_slots=int(handle.num_slots),
    )


def record_routed_rows(handle: Any, ids: torch.Tensor) -> None:
    """After :func:`router_kwargs` gave a launch its route: count the generation rows of a batch with context
    requests (the router maps them without counting), on a balancer with ``records_routed_rows``. A no-op on
    pure decode steps and on a balancer without it. Call before the launch, while ``ids`` are the expert ids."""
    record = getattr(handle, "record_routed_rows", None)
    if record is not None:
        record(ids)


def route_fallback(handle: Any, ids: torch.Tensor, *, first: bool, last: bool) -> torch.Tensor:
    """The slots of expert ids ``ids`` through the adaptive EPLB route op, which also counts the rows that count
    (``update_local_statistic`` then ``route``): for a launch without the adaptive route."""
    handle.update_local_statistic(ids, is_first_stage=first, is_last_stage=last)
    if ids.shape[0] == 0:
        return ids
    return handle.route(ids)
