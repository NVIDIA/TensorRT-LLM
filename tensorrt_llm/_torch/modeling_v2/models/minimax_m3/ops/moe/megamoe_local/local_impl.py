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
# FORKED_FROM: tensorrt_llm/_torch/moe/fused_moe/mega_moe/mega_moe_cute_dsl_local.py@0d95ec46cc
"""Virtual-die MegaMoE CuteDSL NVFP4 backend.

``trtllm.cutedsl.mega_moe_local.nvfp4`` runs two stock MegaMoE instances per
GPU, one per locality domain, over a virtual EP world twice the real one (see
``megamoe_local_plan``). It ranks immediately ahead of the stock
``trtllm.cutedsl.mega_moe.nvfp4`` in the ``MEGAMOE_CUTEDSL`` family, so every
layer it declines resolves to stock.

The TAIL lever (``TRTLLM_M31_DISABLE_MEGAMOE_LOCAL_TAIL=1`` turns it off) lets
the model take the routed output as a :class:`MegaMoEDeferredTopkReduce` and
fold the top-k reduce into its own tail (``megamoe_topk_reduce_tail``, bitwise
the stock TopkReduce + ``add_`` and, under its gate, the next add + RMSNorm).

From 4 ranks such a launch ends with the epoch tail (``epoch_tail_launch_decline_reason``
says where): the MegaMoE kernel no longer waits for its peers and the deferred reduce waits for their arrivals
instead, so the reduce of every such launch must run before the next launch on
its workspace (enforced here).
"""

from __future__ import annotations

import dataclasses
import functools
import math
import os
from typing import Dict, List, Optional, Tuple

import torch

from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.moe.fused_moe.impl_contract import (
    MoEDeployment,
    MoEEligibility,
    MoEFusedRouteQuant,
    MoEProblem,
    MoERejectReason,
    MoEStaticCapability,
)
from tensorrt_llm._torch.moe.fused_moe.impl_identity import MoEImplDescriptor, MoEImplId
from tensorrt_llm._torch.moe.fused_moe.interface import MoESchedulerKind, _reject
from tensorrt_llm._torch.moe.fused_moe.routing import (
    DeepSeekV3MoeRoutingMethod,
    Deepseekv3RoutingImpl,
    MiniMaxM3MoeRoutingMethod,
)
from tensorrt_llm._torch.utils import ActivationType
from tensorrt_llm.logger import logger

from ....kernels.megamoe.fork import megamoe_replica_plan
from ....kernels.megamoe.fork.mega_moe_cute_dsl import MegaMoeForkNvfp4Impl
from ....kernels.megamoe.fork.megamoe_local_plan import (
    die_aware_requested,
    epoch_tail_decline_reason,
    genphase_launch_shape,
    genphase_levers,
    lever_enabled,
    megamoe_local_requested,
    vd_static_rejection,
)
from ....native import family_ops

#: Experts the route-quant fold routes over (``megamoe_route_quant_fold.RQ_FOLD_EXPERTS``).
_RQ_FOLD_EXPERTS = 128
#: The hidden size must be a whole number of 256-element warp vectors.
_RQ_FOLD_HIDDEN_MULTIPLE = 256

__all__ = [
    "MegaMoECuteDslLocal",
    "MegaMoEDeferredTopkReduce",
    "TrtllmCutedslMegaMoeLocalNvfp4Impl",
]

#: Padded (row, top-k) cells above which the route-quant launch leaves the padded tail to two fills: the launch
#: resets the tail from a single CTA, which at prefill rows outlasts the routing and quantizing CTAs.
ROUTEQ_SPLIT_TAIL_MIN_CELLS = 4096
#: Rows from which the route-quant seat is the routing launch plus FlashInfer's NVFP4 quantizer writing the stage; the
#: single fused launch is faster below it.
ROUTEQ_PORT_MIN_ROWS = 2048


#: Most local expert slots a redundant-slot plan may give a rank: a 34-slot rank builds no generation-phase kernel.
_MAX_REPLICA_SLOTS_PER_RANK = 32

#: CTAs in one generation-phase main-kernel cluster (its cluster shape is (4, 1)).
_GENPHASE_CLUSTER_CTAS = 4

#: Symmetric workspaces (data_ptr) whose last MegaMoE launch ran the epoch tail and whose deferred reduce has not
#: been launched yet: the next launch on such a workspace raises, since only that reduce's arrival wait keeps the
#: launch's peers from writing into the workspace before the launch is over on every rank.
_EPOCH_TAIL_PENDING: set = set()


def _idle_slot_skip_requested(launch_max_t: int) -> bool:
    """Whether the generation-phase kernel's ``idle_slot_skip`` lever is requested at this launch bucket (read at the
    lever module's import); its launches then pass the slot mask of the bucket's map."""
    from ....kernels.megamoe.fork.megamoe_genphase_levers import GenphaseLeverMixin

    return int(launch_max_t) in GenphaseLeverMixin.idle_slot_skip_buckets


#: Pre-reduced planes (data pointers) a fenceless-combine launch filled that no reduce has taken yet: only the reduce
#: clears their words, so the next launch onto a pending plane clears it first (stale words would read as its own).
_FENCELESS_PLANES_PENDING: set = set()


@dataclasses.dataclass(frozen=True)
class MegaMoEDeferredTopkReduce:
    """The routed output of a launch that left its top-k reduce to the caller.

    ``plane`` is the ``[T, K, H]`` BF16 view of the launch's pre-reduced plane in
    its shared workspace, which this rank's next MegaMoE launch overwrites: reduce
    it on the launch's stream before then. ``scores`` is the ``[T, K]`` FP32 top-k
    weights the reduce applies.
    """

    plane: torch.Tensor
    scores: torch.Tensor
    #: The launch ran the epoch tail: what the reduce waits on (``megamoe_topk_reduce_tail.EpochTailWait``), and the
    #: symmetric workspace it pends on.
    epoch: Optional[object] = None
    epoch_workspace: int = 0
    #: The launch sent fenceless combine words (``megamoe_fenceless_combine``): only ``add_into`` and
    #: ``add_rmsnorm_into`` decode them; read directly, the plane holds the encoded words.
    fenceless: bool = False
    #: B18: the always-routed shared expert's unweighted ``[T, H]`` BF16 rows, which
    #: the launch wrote outside the plane (``plane`` / ``scores`` then hold only the routed slots). The caller adds
    #: the reduce into these rows exactly where it adds it into the separate shared expert's output; None otherwise.
    se_output: Optional[torch.Tensor] = None

    def mark_reduced(self, words_read: bool = True) -> None:
        """Record that this launch's reduce was launched (with ``epoch``) by a caller that reduces the plane itself;
        ``words_read`` that it also took the fenceless combine words (with ``fenceless``), which it clears."""
        if self.epoch is not None:
            _EPOCH_TAIL_PENDING.discard(self.epoch_workspace)
        if words_read:
            self._consume()

    def _consume(self) -> None:
        if self.fenceless:
            _FENCELESS_PLANES_PENDING.discard(self.plane.data_ptr())

    def add_into(self, shared: torch.Tensor) -> torch.Tensor:
        """``shared.add_(routed)`` of the stock path, bitwise; returns ``shared``."""
        from ....kernels.megamoe.megamoe_topk_reduce_tail import megamoe_topk_reduce_shared_add

        self._consume()
        megamoe_topk_reduce_shared_add(
            self.plane,
            self.scores,
            shared,
            enable_pdl=get_env_enable_pdl(),
            epoch=self.epoch,
            fenceless=self.fenceless,
        )
        self.mark_reduced()
        return shared

    def drain(self) -> None:
        """Run only the epoch tail's arrival wait (a launch whose plane nobody reads); nothing without it."""
        if self.epoch is None:
            return
        from ....kernels.megamoe.megamoe_topk_reduce_tail import megamoe_topk_reduce_shared_add

        rows = self.plane[:0]
        megamoe_topk_reduce_shared_add(
            rows,
            self.scores[:0],
            torch.empty((0, rows.shape[2]), dtype=rows.dtype, device=rows.device),
            enable_pdl=get_env_enable_pdl(),
            epoch=self.epoch,
        )
        self.mark_reduced(words_read=False)

    def add_rmsnorm_into(
        self,
        shared: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        q: Optional[torch.Tensor] = None,
        sf: Optional[torch.Tensor] = None,
        capture: Optional[Tuple[torch.Tensor, int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``shared.add_(routed)`` then FlashInfer's ``fused_add_rmsnorm(shared, residual)``,
        bitwise while ``megamoe_topk_reduce_add_rmsnorm_matches_flashinfer`` holds; given ``q``
        and ``sf``, also ``trtllm::mxfp8_quantize(shared, True)`` of the normalized rows into them;
        given ``capture`` = (buffer, column), also the new residual rows into that column slice of
        the buffer (a speculative-decoding hidden-state capture, bit for bit)."""
        from ....kernels.megamoe.megamoe_topk_reduce_tail import megamoe_topk_reduce_add_rmsnorm

        self._consume()
        megamoe_topk_reduce_add_rmsnorm(
            self.plane,
            self.scores,
            shared,
            residual,
            weight,
            eps,
            enable_pdl=get_env_enable_pdl(),
            q=q,
            sf=sf,
            capture=capture,
            epoch=self.epoch,
            fenceless=self.fenceless,
        )
        self.mark_reduced()
        return shared, residual


# Routing methods whose ``apply`` on FP32 contiguous logits and bias is exactly
# ``Deepseekv3RoutingImpl.apply``, i.e. one ``noaux_tc_op`` call.
_ROUTE_QUANT_ROUTING_METHODS = (DeepSeekV3MoeRoutingMethod, MiniMaxM3MoeRoutingMethod)
# The fused route-quantize kernel's limits.
_ROUTE_QUANT_MAX_EXPERTS = 256
_ROUTE_QUANT_MAX_TOPK = 32
_ROUTE_QUANT_HIDDEN_MULTIPLE = 64


def _route_quant_key(x: torch.Tensor, router_logits: torch.Tensor) -> Tuple:
    """What identifies a route-quant seat's inputs: the memory, shape, strides and dtype of both tensors."""
    return tuple((t.data_ptr(), tuple(t.shape), t.stride(), t.dtype) for t in (x, router_logits))


def _flashinfer_nvfp4_quantizer(device: torch.device):
    """FlashInfer's NVFP4 quantizer module for the device, which writes into caller-owned outputs, or None.

    None also while a FlashInfer NVFP4 environment knob is set: those change the quantized bits.
    """
    try:
        from flashinfer.quantization import fp4_quantization
    except ImportError:
        return None
    if any(os.environ.get(name) for name in getattr(fp4_quantization, "NVFP4_QUANT_ENV_VARS", ())):
        return None
    major, minor = torch.cuda.get_device_capability(device)
    return _load_flashinfer_nvfp4_quantizer(f"{major}{minor}")


@functools.cache
def _flashinfer_nvfp4_recipe_args() -> tuple:
    """Trailing arguments of FlashInfer's ``fp4_quantize`` binding past PDL: the standard NVFP4 recipe (4over6 off)
    where the binding takes one, else none."""
    from flashinfer.quantization import fp4_quantization

    standard = getattr(fp4_quantization, "NVFP4_4OVER6_CODE_STANDARD", None)
    if standard is None and hasattr(fp4_quantization, "NVFP4_4OVER6_CODE_FROM_ENV"):
        standard = 0
    return () if standard is None else (standard,)


@functools.cache
def _load_flashinfer_nvfp4_quantizer(arch: str):
    from flashinfer.quantization import fp4_quantization

    gen = getattr(fp4_quantization, f"gen_fp4_quantization_sm{arch}_module", None)
    if gen is None:
        return None
    try:
        return gen().build_and_load()
    except Exception as e:
        logger.warning(
            f"MegaMoECuteDslLocal: FlashInfer's SM{arch} NVFP4 quantizer did not load ({e})."
        )
        return None


def _norm_emit_decline_reason(backend, launch_max_t: int) -> Optional[str]:
    """Why no routing norm can send the token communication of ``backend``'s bucket-``launch_max_t`` launch, whatever
    geometry its last launch recorded, or None (DEP_ROUTER_EMIT)."""
    if backend.ep_size < 2:
        return f"EP {backend.ep_size}"
    if backend.apply_topk_in_fc1:
        return "the top-k weights apply in FC1 (the words carry no scores)"
    if backend.tactic_autotune:
        return "tactic autotuning is on"
    if getattr(backend, "_replica_slots", None) is not None:
        # The norm's words name logical experts; the token communication maps them onto the redundant slots.
        return "redundant expert slots (the token communication maps routes onto slots)"
    if not genphase_levers(backend._lever_environ, launch_max_t, backend.ep_size)[
        "fenceless_exchange"
    ]:
        return f"the fenceless exchange is off at bucket {launch_max_t}"
    return None


def _rq_fold_bucket_decline_reason(backend, launch_max_t: int) -> Optional[str]:
    """Why the route-quant fold never runs ``backend``'s bucket-``launch_max_t`` launches, from the bucket and the
    backend's knobs alone, or None (``_rq_fold_decline_reason`` adds the per-call reasons)."""
    from ....kernels.megamoe.fork.megamoe_genphase_levers import (
        RQ_FOLD_MAX_ROWS_PER_EXCHANGE_WARP,
        RQ_FOLD_MAX_WORLD,
        RQ_FOLD_W32_MIN_BUCKET,
    )

    if backend.ep_size < 2 or backend.ep_size > RQ_FOLD_MAX_WORLD:
        return f"EP {backend.ep_size}"
    if backend.ep_size == 32 and launch_max_t < RQ_FOLD_W32_MIN_BUCKET:
        return f"bucket {launch_max_t} at EP 32 (the seat is faster below bucket {RQ_FOLD_W32_MIN_BUCKET})"
    # Each of the EP exchange CTAs routes its slice of the bucket's rows, two per warp at most.
    if -(-launch_max_t // backend.ep_size) > RQ_FOLD_MAX_ROWS_PER_EXCHANGE_WARP * 8:
        return f"bucket {launch_max_t} puts more than two rows on an exchange warp"
    from ....kernels.megamoe.fork.cute_dsl_megamoe_custom_op import megamoe_genphase_admits

    if not megamoe_genphase_admits(launch_max_t):
        return f"bucket {launch_max_t} runs no generation-phase kernel"
    if genphase_levers(backend._lever_environ, launch_max_t, backend.ep_size)["fenceless_exchange"]:
        return "the fenceless exchange is on"
    return None


class TrtllmCutedslMegaMoeLocalNvfp4Impl(MegaMoeForkNvfp4Impl):
    """``trtllm.cutedsl.mega_moe_local.nvfp4``; ``MegaMoECuteDslLocal`` is an alias.

    Tried ahead of the stock leaf unless ``TRTLLM_M31_DISABLE_MEGAMOE_LOCAL=1``,
    for layers the stock leaf admits and the virtual-die split can serve.
    """

    descriptor = MoEImplDescriptor(
        identity=MoEImplId("trtllm", "cutedsl", "mega_moe_local", "nvfp4"),
        scheduler_kind=MoESchedulerKind.FUSED_COMM,
        # Each half of a rank's experts lives in its own domain's memory, which
        # a load balancer would not migrate.
        capabilities=MoEStaticCapability(supports_eplb=False),
        input_requirement=MegaMoeForkNvfp4Impl.descriptor.input_requirement,
        doc=(
            "MegaMoE CuteDSL fused NVFP4 kernels, two instances per GPU on "
            "locality-domain partitions: NVFP4 weights and activations, SM107."
        ),
    )

    scheduler_kind = descriptor.scheduler_kind

    capabilities = descriptor.capabilities

    input_requirement = descriptor.input_requirement

    # Route-quant fold state with the fold off; ``__init__`` sets the live values. An instance built without
    # ``__init__`` (as unit tests build partial backends) keeps the seat's launch.
    _rq_fold_enabled: bool = False
    _rq_fold_pending: Optional[Dict] = None
    _rq_fold_active: Optional[Dict] = None
    _rq_fold_prestaging: bool = False
    # DEP_ROUTER_EMIT: the stage whose sends a routing norm ran for the next launch (``norm_emit_args``), and whether
    # the launch in flight takes them (``norm_emit``).
    _emit_pending: Optional[Dict] = None
    _emit_active: bool = False
    # DEP_ROUTER_EMIT: the smallest launch bucket whose stages a routing norm may send, or None
    # (``set_norm_emit_min_bucket``).
    _norm_emit_min_bucket: Optional[int] = None
    # Whether the launch in flight ends with the epoch tail (``_launch_megamoe_kernel_tail``).
    _epoch_tail_active: bool = False
    # B18: the last top-k slot is an always-routed shared expert whose rows a deferred launch writes outside the
    # plane (``set_b18_se_slot``).
    _b18_se_slot: bool = False

    # Set while _prime_ladder launches the other buckets, which leave the arming to the live launch.
    _tail_priming = False
    # Redundant expert slots (see ``_apply_replica_plan``); class defaults so partially built backends read None.
    _replica_slots: Optional[List[int]] = None
    _replica_plan = None
    _slot_maps: Optional[Dict[Tuple, torch.Tensor]] = None
    _slot_routed_masks: Optional[Dict[int, int]] = None

    # ``(max bucket, clusters, pushers)``: the generation-phase launch shape of every bucket up to ``max bucket``
    # (``set_low_band_launch``), or None (those buckets keep their plan shape).
    _low_band_launch: Optional[Tuple[int, int, int]] = None

    @classmethod
    def can_implement(cls, p: MoEProblem, d: MoEDeployment) -> MoEEligibility:
        """Check static eligibility; never raises.

        A decline by the split's own deployment checks on SM107 is logged once
        per reason, because a decline to the stock sibling resolves as
        ``pinned`` and is otherwise reported only at debug level.
        """
        environ = dict(d.env.env_flags)
        if not megamoe_local_requested(environ):
            return _reject(
                MoERejectReason.PATH_NOT_ENABLED,
                f"{DISABLE_ENV}=1 is set.",
            )
        stock = super().can_implement(p, d)
        if not stock.eligible:
            return _reject(stock.reject_reason, stock.detail)
        # Two locality domains per GPU exist on SM107 only.
        if d.env.sm != 107:
            return _reject(
                MoERejectReason.SM_UNSUPPORTED,
                f"MegaMoECuteDslLocal requires SM107; got SM{d.env.sm}.",
            )
        num_experts = d.num_slots if p.num_experts is None else p.num_experts
        detail = vd_static_rejection(
            ep_size=d.ep_size,
            num_experts=num_experts,
            num_slots=d.num_slots,
            moe_tp_size=d.tp_size,
            eplb_enabled=d.eplb_enabled,
            world_size=d.parallel_size,
        )
        if detail is not None:
            reason = (
                MoERejectReason.EPLB_UNSUPPORTED
                if d.eplb_enabled or d.num_slots != num_experts
                else MoERejectReason.TOPOLOGY_UNSUPPORTED
            )
            detail = f"MegaMoECuteDslLocal: {detail}."
            logger.warning_once(
                f"MegaMoECuteDslLocal declined ({reason.value}): {detail} "
                f"The layer runs the stock MegaMoECuteDsl.",
                key=f"megamoe_local_vd_{reason.value}",
            )
            return _reject(reason, detail)
        return MoEEligibility.ok()

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._route_quant_enabled = lever_enabled("ROUTEQ", os.environ)
        self._route_beside_shared_enabled = lever_enabled("ROUTE_BESIDE_SHARED", os.environ)
        self._route_quant_split_tail_enabled = lever_enabled("ROUTEQ_SPLIT_TAIL", os.environ)
        self._route_quant_port_enabled = lever_enabled("ROUTEQ_PORT", os.environ)
        from ....kernels.megamoe.fork.megamoe_route_quant_fold import rq_fold_enabled

        # The route-quant fold: the generation-phase token communication routes and quantizes the rows, so the seat
        # launches nothing. ``_rq_fold_pending`` is the seat a ``try_fused_route_quant`` handed to the next launch,
        # ``_rq_fold_active`` the one that launch runs.
        self._rq_fold_enabled = rq_fold_enabled(os.environ)
        self._rq_fold_pending: Optional[Dict] = None
        self._rq_fold_active: Optional[Dict] = None
        self._rq_fold_prestaging = False
        self._rq_zero_pad: Dict[Tuple, torch.Tensor] = {}
        # What ``prestage_route_quant`` launched for the next ``try_fused_route_quant``: its inputs' key and result,
        # and optionally a callable run when a call for other inputs uses the seat up (the seat's producer may have
        # left something out that the backend's own route-quant then needs, e.g. dep2ctx's DEP2CTX_NORMQ_STAGE norm).
        self._prestaged_route_quant: Optional[Tuple] = None
        self._emit_pending = None
        self._emit_active = False
        self._pad_mask: Optional[torch.Tensor] = None
        self._route_quant_empty_stage: Dict[Tuple, Tuple[torch.Tensor, ...]] = {}
        self._tail_enabled = lever_enabled("TAIL", os.environ)
        # The chunk max a request armed the next launch for, and the one the
        # scheduler set for it: the launch defers only when both are the same.
        self._tail_armed: Optional[Tuple[Optional[int]]] = None
        self._tail_chunk_max: Optional[Tuple[Optional[int]]] = None
        self._tail_planes: Dict[Tuple, Optional[Tuple[int, Tuple[int, ...]]]] = {}
        # Redundant expert slots (``megamoe_replica_plan``): this layer's global slots (logical expert per slot, -1
        # empty) once ``create_weights`` applied a plan, else None; the plan it was applied with; and the slot maps
        # per (device, map shares), one per distinct map of the launch buckets.
        self._replica_slots: Optional[List[int]] = None
        self._replica_plan = None
        self._slot_maps: Dict[Tuple, torch.Tensor] = {}
        # Per (launch bucket, rows band): the local slots of this rank that map names (``_slot_routed_mask``).
        self._slot_routed_masks: Dict[Tuple, int] = {}
        # The scheduler's lockstep chunk max (rows a rank) of the launch in flight: it picks a plan's rows band map.
        self._launch_rows: Optional[int] = None
        # Die-aware n_split: the placements of the four die-major weight tensors once transform_weights placed them,
        # else None (the layer launches the die-blind kernel on expert-major weights).
        self._die_major: Optional[List] = None
        # Whether the placement was decided; a layer whose weights reach the GPU only after transform_weights (a
        # module moved by .cuda() afterwards) decides at its first eager launch (_build_weight_view).
        self._die_major_decided = False
        if genphase_levers(self._lever_environ, None, self.ep_size)["fenceless_exchange"]:
            logger.info_once(
                "MegaMoECuteDslLocal: where the shared expert runs serially, the generation-phase top-k exchange "
                "sends tagged words without a system fence.",
                key="megamoe_local_fenceless_exchange_on",
            )
        if genphase_levers(self._lever_environ, None, self.ep_size)["sort_local_prefix"]:
            logger.info_once(
                "MegaMoECuteDslLocal: the generation-phase sort CTAs derive their own segment bases.",
                key="megamoe_local_sort_local_prefix_on",
            )
        if genphase_levers(self._lever_environ, None, self.ep_size)["tail_single_sync"]:
            logger.info_once(
                "MegaMoECuteDslLocal: the generation-phase main kernel's tail runs one grid sync.",
                key="megamoe_local_tail_single_sync_on",
            )

    def _supports_load_balancer(self) -> bool:
        return False

    def set_pad_mask(self, pad_mask: Optional[torch.Tensor]) -> None:
        """Model hook: the next launch sends the rows where ``pad_mask`` (uint8, one entry per row) is nonzero to no
        expert, with ids -1 and weights 0 as in the padded tail.

        That launch consumes the mask and must have exactly ``pad_mask.numel()`` rows, so a chunked step takes none.
        """
        if pad_mask is not None:
            reason = self.pad_mask_decline_reason()
            if reason is not None:
                raise ValueError(f"MegaMoECuteDslLocal cannot mask pad rows: {reason}")
            if pad_mask.dtype != torch.uint8 or pad_mask.dim() != 1:
                raise ValueError(
                    f"pad_mask must be a 1-D uint8 tensor, got {pad_mask.dtype} of shape {tuple(pad_mask.shape)}"
                )
        self._pad_mask = pad_mask

    def pad_mask_decline_reason(self) -> Optional[str]:
        """Why weights 0 cannot silence a pad row's stale combine slots here, or None."""
        if self.apply_topk_in_fc1:
            return "the top-k weights apply in FC1, so the reduce is unweighted"
        return None

    def _take_pad_mask(self, num_tokens: int) -> Optional[torch.Tensor]:
        pad_mask, self._pad_mask = self._pad_mask, None
        if pad_mask is not None and pad_mask.numel() != num_tokens:
            raise ValueError(f"the pad mask has {pad_mask.numel()} rows, the launch {num_tokens}")
        return pad_mask

    def set_low_band_launch(self, max_bucket: int, clusters: int, pushers: int) -> None:
        """Launch the generation-phase buckets up to ``max_bucket`` rows a rank with at most ``clusters`` main
        clusters and ``pushers`` token-comm pushers, so the main grid fits beside a side stream wider than the routed
        grid leaves.

        Placement only: a launch shape changes which SM runs a tile, never a tile's arithmetic, so the outputs are
        the full-device launch's bit for bit. Every rank must call it alike (the shape is part of the cross-rank
        kernel protocol's launch, as the co-run band is)."""
        if max_bucket <= 0 or clusters <= 0 or pushers <= 0:
            raise ValueError(
                f"set_low_band_launch needs positive values, got {max_bucket}, {clusters}, {pushers}"
            )
        self._low_band_launch = (int(max_bucket), int(clusters), int(pushers))

    def clear_low_band_launch(self) -> None:
        """Give the low buckets back their plan shape (undoes ``set_low_band_launch``)."""
        self._low_band_launch = None

    def _genphase_lever_kwargs(self, launch_max_T: int) -> Dict[str, bool]:
        """L2 evict_first routed weight loads, and the token-comm grid under PDL where the shared expert runs serially.

        Each is on unless its ``TRTLLM_M31_DISABLE_MEGAMOE_LOCAL_<LEVER>=1`` switch is set; both keep
        the plain kernel's results bit for bit.
        """
        levers = genphase_levers(self._lever_environ, launch_max_T, self.ep_size)
        shape = genphase_launch_shape(self._lever_environ, launch_max_T, self.ep_size)
        low = self._low_band_launch
        if low is not None and launch_max_T is not None and launch_max_T <= low[0]:
            shape = {
                "launch_clusters": min(shape.get("launch_clusters", low[1]), low[1]),
                "launch_pushers": low[2],
            }
        if shape:
            from ....kernels.megamoe.fork.cute_dsl_megamoe_custom_op import _max_active_clusters

            # Never more main clusters than the device holds at once (the tail barrier needs them all resident).
            shape["launch_clusters"] = min(
                shape["launch_clusters"], _max_active_clusters(_GENPHASE_CLUSTER_CTAS)
            )
            levers.update(shape)
        # The weight layout decides it, not the switch: a declined placement launches die-blind.
        levers["die_aware"] = self._die_major is not None
        if self._emit_active:
            levers["norm_emit"] = True
        if self._epoch_tail_active:
            levers["epoch_tail"] = True
        if self._replica_slots is not None:
            rows = self._launch_rows
            levers["slot_map"] = self._slot_map(
                torch.device("cuda", torch.cuda.current_device()), launch_max_T, rows
            )
            if launch_max_T is not None and _idle_slot_skip_requested(launch_max_T):
                levers["slot_routed_mask"] = self._slot_routed_mask(launch_max_T, rows)
        fold = self._rq_fold_active
        if fold is not None:
            levers.update(
                rq_router_logits=fold["logits"],
                rq_bias=fold["bias"],
                rq_hidden_states=fold["x"],
                rq_global_scale=fold["scale"],
                rq_pad_mask=fold["pad"],
                rq_scaling_factor=fold["scaling_factor"],
            )
        return levers

    # ------------------------------------------------------------------
    # Die-aware n_split (upstream)
    # ------------------------------------------------------------------
    def die_aware_decline_reason(self) -> Optional[str]:
        """Why this layer keeps expert-major weights and the die-blind kernel, or None. Never raises."""
        if not die_aware_requested(self._lever_environ):
            return "the MegaMoE-local backend is off"
        if self.tactic_autotune:
            return "tactic autotuning is on (die-aware runs the default tactic only)"
        from ....kernels.megamoe.fork.cute_dsl_megamoe_custom_op import (
            _SM107_GENERIC_KERNEL_BUCKETS,
            _SM107_GENPHASE_MAX_TOKENS_PER_RANK,
            _sm107_tactic_bucket,
        )

        # Every launch must run the generation-phase kernel: no other kernel reads die-major weights.
        for bucket in self._maxt_buckets:
            tactic_bucket = _sm107_tactic_bucket(int(bucket))
            if (
                bucket > _SM107_GENPHASE_MAX_TOKENS_PER_RANK
                or tactic_bucket is None
                or tactic_bucket in _SM107_GENERIC_KERNEL_BUCKETS
            ):
                return (
                    f"the launch ladder {list(self._maxt_buckets)} reaches bucket {bucket}, beyond the "
                    "generation-phase kernel"
                )
        from ....kernels.megamoe.fork.megamoe_die_placement import check_split_rows

        # Whole 512-row cluster tiles (128-row CTA tiles x 4-CTA clusters) per half: every served tactic.
        for name, rows in (
            ("FC1", int(self.expand_intermediate_size_per_partition)),
            ("FC2", int(self.hidden_size)),
        ):
            reason = check_split_rows(name, rows, 512)
            if reason is not None:
                return reason
        for name in (
            "mega_fc1_weight",
            "mega_fc1_weight_sf",
            "mega_fc2_weight",
            "mega_fc2_weight_sf",
        ):
            param = getattr(self, name, None)
            if param is None or not param.is_contiguous() or param.numel() == 0:
                return f"{name} is not a contiguous tensor"
        return None

    # ------------------------------------------------------------------
    # Redundant expert slots
    # ------------------------------------------------------------------
    def replica_decline_reason(self, plan) -> Optional[str]:
        """Why this layer keeps one slot per expert under ``plan``, or None. Rank-identical: every input is."""
        if self.layer_idx is None:
            return "the layer has no index"
        if not megamoe_local_requested(self._lever_environ):
            return "the MegaMoE-local backend is off"
        if getattr(self, "layer_load_balancer", None) is not None:
            return "an expert load balancer is registered"
        if int(self.expert_size_per_partition) * int(self.ep_size) != int(self.num_experts):
            return "the expert slots are already set"
        if plan.slots_per_rank > _MAX_REPLICA_SLOTS_PER_RANK:
            return (
                f"{plan.slots_per_rank} slots a rank; the generation-phase kernel is built for at most "
                f"{_MAX_REPLICA_SLOTS_PER_RANK}"
            )
        from ....kernels.megamoe.fork.cute_dsl_megamoe_custom_op import (
            _SM107_GENERIC_KERNEL_BUCKETS,
            _SM107_GENPHASE_MAX_TOKENS_PER_RANK,
            _sm107_tactic_bucket,
        )

        # Only the generation-phase token communication maps logical routes onto slots.
        for bucket in self._maxt_buckets:
            tactic_bucket = _sm107_tactic_bucket(int(bucket))
            if (
                bucket > _SM107_GENPHASE_MAX_TOKENS_PER_RANK
                or tactic_bucket is None
                or tactic_bucket in _SM107_GENERIC_KERNEL_BUCKETS
            ):
                return (
                    f"the launch ladder {list(self._maxt_buckets)} reaches bucket {bucket}, beyond the "
                    "generation-phase kernel"
                )
        return None

    def _apply_replica_plan(self) -> None:
        """Before any weight exists: give this rank the plan's slots for this layer (slot s loads logical expert
        ``initial_local_expert_ids[s]``); the top-k ids stay logical and the token communication maps each route
        onto a slot (``slot_map``)."""
        if self._replica_slots is not None:
            return
        plan = megamoe_replica_plan.plan_for(
            num_experts=int(self.num_experts), ep_size=int(self.ep_size)
        )
        if plan is None:
            return
        reason = self.replica_decline_reason(plan)
        if reason is not None:
            logger.info_once(
                f"MegaMoECuteDslLocal: redundant expert slots are off: {reason}.",
                key=f"megamoe_local_replicas_off_{reason}",
            )
            return
        from tensorrt_llm._torch.moe.fused_moe.activation import install_activation_params

        slots = plan.layer_slots(self.layer_idx)
        per_rank = plan.slots_per_rank
        self.expert_size_per_partition = per_rank
        self.num_slots = plan.num_slots
        self.slot_start = int(self.ep_rank) * per_rank
        self.slot_end = self.slot_start + per_rank
        self.initial_global_assignments = [
            e
            for rank in range(int(self.ep_size))
            for e in megamoe_replica_plan.local_experts(
                slots, rank, per_rank, int(self.num_experts)
            )
        ]
        self.initial_local_expert_ids = self.initial_global_assignments[
            self.slot_start : self.slot_end
        ]
        install_activation_params(self)
        self._replica_slots = slots
        self._replica_plan = plan
        kinds = {
            int(b): megamoe_replica_plan.layer_shares(plan, self.layer_idx, int(b))[0]
            for b in self._maxt_buckets
        }
        bands = {
            int(b): megamoe_replica_plan.row_bands(plan, int(b))
            for b in self._maxt_buckets
            if megamoe_replica_plan.row_bands(plan, int(b))
        }
        copies = sum(1 for e in slots if e >= 0) - int(self.num_experts)
        path = megamoe_replica_plan.plan_path()
        plan_file = f"{os.path.basename(path)} md5 {megamoe_replica_plan.plan_digest(path)}"
        logger.info_once(
            f"MegaMoECuteDslLocal: redundant expert slots on (plan {plan_file}): {per_rank} slots a rank, the plan's "
            "copies per layer "
            f"(layer {self.layer_idx}: {copies} beyond one per expert); routes take slot "
            f"(row + rank) % {megamoe_replica_plan.SLOT_MAP_WIDTH} of their expert's map; maps by launch bucket "
            f"{kinds} (even: every copy; plan: the plan's cost-aware shares; home: one copy an expert, below "
            f"bucket {megamoe_replica_plan.DEFAULT_MIN_BUCKET}); rows bands by bucket {bands} (a launch takes the map "
            "of the smallest band holding its lockstep rows a rank).",
            key="megamoe_local_replicas_on",
        )

    def _row_band(self, bucket: int, rows: Optional[int]) -> Optional[int]:
        return megamoe_replica_plan.row_band(self._replica_plan, self.layer_idx, int(bucket), rows)

    def _slot_map(
        self, device: torch.device, bucket: int, rows: Optional[int] = None
    ) -> torch.Tensor:
        """This layer's slot map for launches of ``bucket`` with ``rows`` rows a rank (one tensor per distinct map,
        built before capture: a rows band is keyed by the band, so a captured graph reads a prebuilt map)."""
        if self._slot_maps is None:
            self._slot_maps = {}
        band = self._row_band(bucket, rows)
        key = (str(device), int(bucket), band)
        slot_map = self._slot_maps.get(key)
        if slot_map is None:
            _, shares = megamoe_replica_plan.layer_shares(
                self._replica_plan,
                self.layer_idx,
                int(bucket),
                rows=band,
            )
            content = (str(device), None if shares is None else tuple(shares))
            slot_map = self._slot_maps.get(content)
            if slot_map is None:
                slot_map = megamoe_replica_plan.slot_map_tensor(
                    self._replica_slots, int(self.num_experts), device, shares=shares
                )
                self._slot_maps[content] = slot_map
            self._slot_maps[key] = slot_map
        return slot_map

    def _slot_routed_mask(self, bucket: int, rows: Optional[int] = None) -> int:
        """Bit ``s``: launches of ``bucket`` with ``rows`` rows a rank route rows to this rank's local slot ``s`` (its
        slot map names it). Host only, from the plan, so a launch inside a captured graph can take it."""
        if self._slot_routed_masks is None:
            self._slot_routed_masks = {}
        band = self._row_band(bucket, rows)
        mask = self._slot_routed_masks.get((int(bucket), band))
        if mask is None:
            _, shares = megamoe_replica_plan.layer_shares(
                self._replica_plan,
                self.layer_idx,
                int(bucket),
                rows=band,
            )
            entries = megamoe_replica_plan.slot_map_entries(
                self._replica_slots, int(self.num_experts), shares
            )
            mask = megamoe_replica_plan.routed_slot_mask(
                entries, int(self.ep_rank), int(self.expert_size_per_partition)
            )
            self._slot_routed_masks[(int(bucket), band)] = mask
        return mask

    def create_weights(self):
        self._apply_replica_plan()
        super().create_weights()

    def _weights_on_gpu(self) -> bool:
        names = ("mega_fc1_weight", "mega_fc1_weight_sf", "mega_fc2_weight", "mega_fc2_weight_sf")
        return all(
            getattr(self, name, None) is not None and getattr(self, name).is_cuda for name in names
        )

    def _place_die_major_weights(self) -> None:
        """Re-lay the four MegaMoE weight tensors die-major, half h in die h's HBM (``megamoe_die_placement``).

        Memory-neutral: each expert-major tensor is dropped once its die-major copy is verified, and its cached
        blocks go back to the driver. Any failure leaves every tensor expert-major and the layer die-blind. Decided
        once per layer: at transform_weights when the weights are on the GPU, else at the first eager launch.
        """
        if self._die_major_decided:
            return
        if not self._weights_on_gpu() or torch.cuda.is_current_stream_capturing():
            return
        self._die_major_decided = True
        if self._die_major is not None:
            return
        reason = self.die_aware_decline_reason()
        if reason is not None:
            logger.info_once(
                f"MegaMoECuteDslLocal: die-aware MegaMoE is off: {reason}.",
                key=f"megamoe_local_die_aware_off_{reason}",
            )
            return
        from ....kernels.megamoe.fork.megamoe_die_placement import (
            DiePlacementError,
            ensure_die_census,
            place_die_major,
        )

        ensure_die_census()
        names = ("mega_fc1_weight", "mega_fc1_weight_sf", "mega_fc2_weight", "mega_fc2_weight_sf")
        placed = {}
        try:
            # Normal tensors even when the first launch (inside inference mode) decides the placement.
            with torch.inference_mode(False):
                for name in names:
                    placed[name] = place_die_major(getattr(self, name).data)
        except (DiePlacementError, RuntimeError) as exc:
            placed.clear()
            logger.warning_once(
                f"MegaMoECuteDslLocal: die-aware MegaMoE is off: the die-major placement failed ({exc}).",
                key="megamoe_local_die_aware_placement_failed",
            )
            return
        with torch.inference_mode(False):
            for name in names:
                getattr(self, name).data = placed[name][0]
        torch.cuda.empty_cache()
        self._die_major = [info for _, info in placed.values()]
        logger.info_once(
            "MegaMoECuteDslLocal: die-aware MegaMoE on: each expert's weight rows are split by die and each "
            "cluster claims its die's half.",
            key="megamoe_local_die_aware_on",
        )

    def transform_weights(self) -> None:
        super().transform_weights()
        self._place_die_major_weights()
        weight = getattr(self, "mega_fc1_weight", None)
        if self._replica_slots is not None and weight is not None and weight.is_cuda:
            # Built here, before any capture: a launch inside a captured graph only reads them.
            for bucket in self._maxt_buckets:
                self._slot_map(weight.device, bucket)
                for band in megamoe_replica_plan.row_bands(self._replica_plan, bucket):
                    self._slot_map(weight.device, bucket, band)

    def _build_weight_view(self):
        self._place_die_major_weights()
        return super()._build_weight_view()

    def cache_derived_state(self) -> None:
        super().cache_derived_state()
        # A post-transform sharing path skips transform_weights and binds bytes that already use the runtime layout;
        # if that layout is die-major, the launches must read it as such (locality is then not verified).
        weight = getattr(self, "mega_fc1_weight", None)
        if (
            self._die_major is None
            and weight is not None
            and weight.dim() == 3
            and int(weight.shape[0]) == 2 * int(self.expert_size_per_partition)
            and int(weight.shape[1]) * 2 == int(self.expand_intermediate_size_per_partition)
        ):
            self._die_major = []
            self._die_major_decided = True

    def set_adaptive_launch_tokens(self, chunk_max_tokens: Optional[int]) -> None:
        super().set_adaptive_launch_tokens(chunk_max_tokens)
        self._tail_chunk_max = (chunk_max_tokens,)

    def tail_static_decline_reason(self) -> Optional[str]:
        """Why no launch of this layer can leave its top-k reduce to the caller, or None."""
        if not self._tail_enabled:
            return "the TAIL lever is off"
        if self.apply_topk_in_fc1:
            return "the top-k weights apply in FC1"
        if self.combine_format != "bf16":
            return f"combine format {self.combine_format}"
        if self.tactic_autotune:
            return "tactic autotuning is on"
        return None

    def tail_decline_reason(
        self, all_rank_num_tokens: Optional[List[int]], num_tokens: int
    ) -> Optional[str]:
        """Why the next forward's launch cannot leave its top-k reduce to the caller, or None.

        ``all_rank_num_tokens`` and ``num_tokens`` are what the forward hands the
        fused-comm scheduler. The answer does not depend on them, nor on tuning mode:
        once a CUDA graph captured a bucket, every launch at it must be the captured
        kernel class, since the op refuses to fence its shared workspace again. A
        chunked forward still launches stock (see :meth:`request_deferred_topk_reduce`).
        Never raises.
        """
        reason = self.tail_static_decline_reason()
        if reason is not None:
            return reason
        if not self._weights_created or self.quant_method is None:
            return "weights are not created"
        return None

    def request_deferred_topk_reduce(
        self, all_rank_num_tokens: Optional[List[int]], num_tokens: int
    ) -> Optional[str]:
        """Arm the next launch to return a :class:`MegaMoEDeferredTopkReduce`; returns why not, or None.

        Only the forward's one chunk defers: the scheduler must set the same chunk
        max that ``all_rank_num_tokens`` gives. A bucket whose kernel cannot defer
        launches as stock and returns the reduced tensor, so the caller takes
        either.
        """
        reason = self.tail_decline_reason(all_rank_num_tokens, num_tokens)
        self._tail_armed = (
            None
            if reason is not None
            else (max(all_rank_num_tokens) if all_rank_num_tokens else None,)
        )
        return reason

    def cancel_deferred_topk_reduce(self) -> None:
        """Disarm the next launch: it returns the reduced tensor."""
        self._tail_armed = None

    def set_b18_se_slot(self, enabled: bool) -> None:
        """B18: the last top-k slot of every route is an always-routed shared expert
        (the routing appends it), whose FC2 rows a deferred launch writes to their own per-call ``[T, H]`` rows
        (:attr:`MegaMoEDeferredTopkReduce.se_output`); the plane and the scores hold the other slots. Every launch
        should defer; one that cannot runs the stock reduce, which weights the shared expert's rows by their top-k
        weight, so the routing gives that slot weight 1.0. Under EP the routing must send every token's last slot to
        the shared expert's copy on the token's own rank (its rows never leave the rank)."""
        if enabled and int(self.num_experts) % int(self.ep_size) != 0:
            raise ValueError(
                f"B18 needs one shared-expert copy per EP rank: {self.num_experts} experts over {self.ep_size} ranks."
            )
        self._b18_se_slot = bool(enabled)
        self._tail_planes.clear()

    def _run_moe(self, **kwargs):
        # The base returns before any launch on a single rank with no tokens, which would leave the arming to a later
        # launch whose caller expects a tensor.
        if kwargs["num_tokens"] == 0 and self.ep_size == 1:
            self.cancel_deferred_topk_reduce()
        # The lockstep chunk max this launch's bucket is picked from (the base consumes the hint): a plan's rows band
        # map is keyed by it, so every rank takes the same map.
        self._launch_rows = self._active_launch_max_tokens
        try:
            return super()._run_moe(**kwargs)
        finally:
            # A mask the launch did not stage must not reach the next step.
            self._pad_mask = None
            self._launch_rows = None

    def _tail_plane(self, key: Tuple) -> Optional[Tuple[int, Tuple[int, ...]]]:
        """The (byte offset, shape) of the contiguous pre-reduced plane a deferred launch
        of ``key = (world_size, top_k, hidden, launch_max_T)`` leaves, or None."""
        if key not in self._tail_planes:
            from ....kernels.megamoe.fork.cute_dsl_megamoe_custom_op import (
                megamoe_pre_reduced_plane,
            )

            world_size, top_k, hidden, launch_max_t = key[:4]
            se_slot = len(key) > 4 and bool(key[4])
            swiglu = self.activation_type is ActivationType.SwigluBias
            situ = self.activation_type is ActivationType.SiTu
            plane = megamoe_pre_reduced_plane(
                world_size=world_size,
                num_topk=top_k,
                num_experts_per_rank=int(self.expert_size_per_partition),
                hidden_size=hidden,
                intermediate_size_per_partition=int(self.intermediate_size_per_partition),
                expand_intermediate_size_per_partition=int(
                    self.expand_intermediate_size_per_partition
                ),
                max_tokens_per_rank=launch_max_t,
                apply_topk_in_fc1=bool(self.apply_topk_in_fc1),
                swiglu_alpha=self.act_alpha if swiglu else None,
                swiglu_beta=self.act_beta if swiglu else None,
                gate_up_clamp=self.act_clamp,
                situ_beta=self.act_alpha if situ else None,
                situ_linear_beta=self.act_beta if situ else None,
                combine_format=self.combine_format,
                **({"se_slot_to_shared": True} if se_slot else {}),
            )
            geometry = None
            if plane is not None:
                offset, shape, strides = plane
                contiguous = tuple(strides) == (shape[1] * shape[2], shape[2], 1)
                if (
                    contiguous
                    and offset % 16 == 0
                    and tuple(shape) == (launch_max_t, top_k - int(se_slot), hidden)
                ):
                    geometry = (int(offset), tuple(int(s) for s in shape))
            self._tail_planes[key] = geometry
        return self._tail_planes[key]

    def _prime_ladder(self, **kwargs) -> None:
        # A bucket's first launch fences its workspaces for its kernel class, so each primed bucket launches the
        # class this step's arming selects, as its later launches will.
        self._tail_priming = True
        try:
            super()._prime_ladder(**kwargs)
        finally:
            self._tail_priming = False

    def _launch_megamoe_kernel(self, **kwargs):
        """Runs the route-quant fold a ``try_fused_route_quant`` handed this launch (see :meth:`_rq_fold_take`), or
        the token communication without its sends when a routing norm ran them (:meth:`_emit_take`), then
        :meth:`_launch_megamoe_kernel_tail`."""
        if self._emit_take(kwargs):
            kwargs["launch_cache"] = False
            self._emit_active = True
            try:
                return self._launch_megamoe_kernel_tail(**kwargs)
            finally:
                self._emit_active = False
        fold = self._rq_fold_take(kwargs)
        if fold is None:
            return self._launch_megamoe_kernel_tail(**kwargs)
        kwargs["launch_cache"] = False
        self._rq_fold_active = fold
        try:
            return self._launch_megamoe_kernel_tail(**kwargs)
        finally:
            self._rq_fold_active = None

    def norm_emit_args(
        self, bufs, launch_max_t: int, top_k: int, num_experts: int
    ) -> Tuple[Optional[str], Optional[Tuple]]:
        """DEP_ROUTER_EMIT: (None, the routing norm's emit arguments: peer offsets and geometry) when the
        norm that stages this launch's routing into ``bufs`` (bucket ``launch_max_t``) can also run its token
        communication's sends, else (reason, None).

        The geometry is that of the bucket's last fenceless launch on ``bufs.shared_workspace``, while the workspace
        pairing it ran on is still fenced (``megamoe_norm_emit_geometry``), so a bucket's first launch, and its first
        launch after its pairing lost the fence, sends itself; the launch that takes the sends checks that its kernel
        has the same geometry and runs on that fenced pairing.
        """
        if self._emit_pending is not None:
            raise RuntimeError(
                "MegaMoECuteDslLocal: a routing norm sent a stage that no launch took (DEP_ROUTER_EMIT)."
            )
        reason = _norm_emit_decline_reason(self, launch_max_t)
        if reason is not None:
            return reason, None
        from ....kernels.megamoe.fork.cute_dsl_megamoe_custom_op import megamoe_norm_emit_geometry

        geometry = megamoe_norm_emit_geometry(bufs.shared_workspace)
        if geometry is None:
            return (
                f"no fenceless launch on bucket {launch_max_t}'s fenced workspace pairing yet (it sends itself)",
                None,
            )
        (
            inbox,
            inbox_stride,
            act,
            act_stride,
            act_row_bytes,
            sf,
            sf_stride,
            sf_row_bytes,
            world,
            topk,
            experts_per_rank,
            experts,
            rows,
            tag_word,
        ) = geometry
        if (world, topk, experts, rows) != (self.ep_size, top_k, num_experts, launch_max_t):
            return f"the recorded launch geometry {geometry} is not this launch's", None
        base = int(bufs.shared_workspace.data_ptr())
        rank = int(self.ep_rank)
        emit_geometry = [
            base + inbox + rank * inbox_stride,
            base + act + rank * act_stride,
            base + sf + rank * sf_stride,
            act_row_bytes,
            sf_row_bytes,
            world,
            experts_per_rank,
            rows,
            tag_word,
        ]
        return None, ([int(off) for off in bufs.peer_offsets], emit_geometry)

    def norm_emit_may_run(self, launch_max_t: int) -> bool:
        """Whether a routing norm may send the token communication of a bucket-``launch_max_t`` launch: a routing
        norm takes this backend's stages from bucket ``_norm_emit_min_bucket`` (``set_norm_emit_min_bucket``) and
        nothing about the backend declines it. Depends only on the bucket, so every rank and every launch of the
        bucket agrees."""
        min_bucket = getattr(self, "_norm_emit_min_bucket", None)
        return (
            min_bucket is not None
            and launch_max_t >= min_bucket
            and _norm_emit_decline_reason(self, launch_max_t) is None
        )

    def rq_fold_may_run(self, launch_max_t: int) -> bool:
        """Whether the route-quant fold may run a bucket-``launch_max_t`` launch: the fold and the route-quant seat
        are on, the tactic is the default and nothing about the bucket declines it
        (``_rq_fold_bucket_decline_reason``). Per-call declines (tuning mode, a prestaged seat, a route capture) are
        left out, so every rank and every launch of the bucket agrees."""
        return (
            bool(getattr(self, "_rq_fold_enabled", False))
            and bool(getattr(self, "_route_quant_enabled", False))
            and not self.tactic_autotune
            and _rq_fold_bucket_decline_reason(self, launch_max_t) is None
        )

    def set_norm_emit_min_bucket(self, min_bucket: Optional[int]) -> None:
        """DEP_ROUTER_EMIT: the smallest launch bucket whose stages a routing norm may send (None: no routing norm
        sends for this backend)."""
        self._norm_emit_min_bucket = None if min_bucket is None else int(min_bucket)

    def note_norm_emit(
        self, stage: torch.Tensor, rows: int, launch_max_t: int, shared_workspace: torch.Tensor
    ):
        """DEP_ROUTER_EMIT: a routing norm sent the stage ``stage`` (``rows`` live rows, bucket ``launch_max_t``) into
        ``shared_workspace``; the next launch must be that one (:meth:`_emit_take`)."""
        self._emit_pending = {
            "stage": int(stage.data_ptr()),
            "rows": int(rows),
            "bucket": int(launch_max_t),
            "workspace": int(shared_workspace.data_ptr()),
        }

    def _emit_take(self, kwargs) -> bool:
        """Whether this launch takes the sends a routing norm ran (``note_norm_emit``); raises when a launch other than
        the one they were for comes first. A priming launch leaves them pending."""
        if self._emit_pending is None or self._tail_priming:
            return False
        pending, self._emit_pending = self._emit_pending, None
        if (
            kwargs["topk_idx"].data_ptr() == pending["stage"]
            and kwargs["num_tokens"] == pending["rows"]
            and kwargs["launch_max_T"] == pending["bucket"]
            and kwargs["shared_workspace"].data_ptr() == pending["workspace"]
        ):
            return True
        raise RuntimeError(
            "MegaMoECuteDslLocal: the launch after a routing norm's sends is not the one they were for "
            f"({pending}; launch rows {kwargs['num_tokens']}, bucket {kwargs['launch_max_T']})."
        )

    def _rq_fold_take(self, kwargs) -> Optional[Dict]:
        """The pending fold when this launch is the one it staged for (same stage, rows and bucket), else None.

        A pending fold no launch takes runs the seat's launch first, so its stage is written either way.
        """
        fold, self._rq_fold_pending = self._rq_fold_pending, None
        if fold is None:
            return None
        if (
            kwargs["topk_idx"].data_ptr() == fold["stage"]
            and kwargs["num_tokens"] == fold["rows"]
            and kwargs["launch_max_T"] == fold["bucket"]
            and not self._tail_priming
        ):
            return fold
        self._rq_fold_flush(fold)
        return None

    def _rq_fold_flush(self, fold: Dict) -> None:
        """Launch the route-quant seat for a fold that did not run, writing the stage it promised."""
        logger.warning_once(
            "MegaMoECuteDslLocal: a route-quant fold was not taken by its launch; the seat launches instead.",
            key="megamoe_local_rq_fold_flushed",
        )
        family_ops().noaux_tc_fp4_quantize_stage_out(
            fold["logits"],
            fold["bias"],
            fold["x"],
            fold["scale"],
            fold["top_k"],
            fold["scaling_factor"],
            fold["rows"],
            *fold["stage_tensors"],
            *self._route_quant_empty(fold["x"].device, fold["top_k"], fold["x"].shape[1]),
            **({} if fold["pad_mask"] is None else {"pad_mask": fold["pad_mask"]}),
        )

    def _rq_fold_decline_reason(
        self, x: torch.Tensor, router_logits: torch.Tensor, launch_max_t: int
    ) -> Optional[str]:
        """Why the seat launches instead of handing the routing and quantization to the token communication."""
        if not self._rq_fold_enabled:
            return "the fold is off"
        if self._rq_fold_prestaging:
            return "a prestaged seat launches beside the shared expert"
        if router_logits.shape[1] != _RQ_FOLD_EXPERTS or x.shape[1] % _RQ_FOLD_HIDDEN_MULTIPLE != 0:
            return f"{router_logits.shape[1]} experts, hidden {x.shape[1]}"
        if x.data_ptr() % 16 != 0 or router_logits.data_ptr() % 16 != 0:
            return "unaligned inputs"
        reason = _rq_fold_bucket_decline_reason(self, launch_max_t)
        if reason is not None:
            return reason
        from tensorrt_llm._torch.route_capture import get_active_route_capture

        if get_active_route_capture() is not None:
            return "a route capture reads the ids before the launch"
        return None

    def _rq_pad(self, pad_mask: Optional[torch.Tensor], device, launch_max_t: int) -> torch.Tensor:
        if pad_mask is not None:
            return pad_mask
        key = (str(device), launch_max_t)
        if key not in self._rq_zero_pad:
            self._rq_zero_pad[key] = torch.zeros(launch_max_t, dtype=torch.uint8, device=device)
        return self._rq_zero_pad[key]

    def _launch_megamoe_kernel_tail(self, **kwargs):
        """Leaves the top-k reduce to the caller when a request armed this launch; see
        :meth:`request_deferred_topk_reduce`. A launch of :meth:`_prime_ladder` keeps the arming."""
        if int(kwargs["shared_workspace"].data_ptr()) in _EPOCH_TAIL_PENDING:
            raise RuntimeError(
                "MegaMoECuteDslLocal: the deferred reduce of the last epoch-tail launch on this workspace has not "
                "run (the epoch tail needs every such launch reduced before the next one)."
            )
        armed, chunk_max = self._tail_armed, self._tail_chunk_max
        if not self._tail_priming:
            self._tail_armed = self._tail_chunk_max = None
        b18 = self._b18_se_slot

        def _stock(why: str):
            if b18:
                # The stock reduce weights the shared expert's rows by their top-k weight: the routing gives it 1.0.
                logger.warning_once(
                    f"MegaMoECuteDslLocal B18: a launch did not defer its top-k reduce ({why}); the stock reduce "
                    "adds the shared expert's rows with their top-k weight.",
                    key=f"megamoe_local_b18_stock_{why}",
                )
            return super(TrtllmCutedslMegaMoeLocalNvfp4Impl, self)._launch_megamoe_kernel(**kwargs)

        if armed is None or armed != chunk_max or kwargs["output_dtype"] != torch.bfloat16:
            return _stock("the launch is not armed to defer")
        num_tokens = kwargs["num_tokens"]
        workspace = kwargs["shared_workspace"]
        top_k = kwargs["top_k"]
        scores = kwargs["topk_weights"][:num_tokens]
        if b18:
            # The fold and the reduce weight the routed slots only.
            scores = scores[:, : top_k - 1].contiguous()
        geometry = self._tail_plane(
            (kwargs["world_size"], top_k, kwargs["hidden"], kwargs["launch_max_T"])
            + ((True,) if b18 else ())
        )
        if (
            geometry is None
            or workspace.dtype != torch.uint8
            or not workspace.is_contiguous()
            or workspace.data_ptr() % 16 != 0
            or scores.dtype != torch.float32
            or not scores.is_contiguous()
        ):
            return _stock("no contiguous plane for this bucket")
        offset, shape = geometry
        nbytes = 2 * math.prod(shape)
        if offset + nbytes > workspace.numel():
            return _stock("the plane exceeds the workspace")
        se_output = None
        if b18:
            # Per call: the fold turns these rows into the next residual in place, past this rank's next launch.
            se_output = torch.empty(
                (max(num_tokens, 1), 1, kwargs["hidden"]),
                dtype=torch.bfloat16,
                device=workspace.device,
            )
            kwargs = dict(
                kwargs,
                combine_key=kwargs["combine_output"],
                combine_output=se_output,
                se_slot_to_shared=True,
            )
            if "b18_logged" not in self.__dict__:
                self.b18_logged = True
                logger.info(
                    "MegaMoECuteDslLocal B18: the shared expert runs as the always-routed NVFP4 expert of the last "
                    f"top-k slot; its rows go to their own [T, H] output (layer {self.layer_idx}, bucket "
                    f"{kwargs['launch_max_T']})."
                )
        epoch_reason = self.epoch_tail_launch_decline_reason(
            kwargs["launch_max_T"], kwargs["world_size"]
        )
        epoch_tail = epoch_reason is None
        if epoch_tail:
            logger.info_once(
                "MegaMoECuteDslLocal: deferred-reduce launches end with the epoch tail; the reduce waits for the "
                "peers' arrivals.",
                key="megamoe_local_epoch_tail_on",
            )
        else:
            logger.info_once(
                f"MegaMoECuteDslLocal: the epoch tail is off for bucket {kwargs['launch_max_T']} ({epoch_reason}).",
                key=f"megamoe_local_epoch_tail_declined_{kwargs['launch_max_T']}_{epoch_reason}",
            )
        plane = workspace.view(-1)[offset : offset + nbytes].view(torch.bfloat16).view(shape)
        fenceless = self._fenceless_combine(kwargs)
        if fenceless and plane.data_ptr() in _FENCELESS_PLANES_PENDING:
            # No reduce took the previous launch's words. Clear them on the stream before this launch: every peer row
            # of the previous launch landed before its reduce or drain (the arrival wait) or its own tail completed,
            # and this launch's rows follow its own token sends.
            logger.warning_once(
                "MegaMoECuteDslLocal: a fenceless-combine plane was read without one of the two reduce forms; the "
                "next launch clears it first (the reader saw encoded words).",
                key="megamoe_local_fenceless_combine_unreduced",
            )
            plane.zero_()
            _FENCELESS_PLANES_PENDING.discard(plane.data_ptr())
        self._epoch_tail_active = epoch_tail
        try:
            super()._launch_megamoe_kernel(**kwargs, defer_topk_reduce=True)
        finally:
            self._epoch_tail_active = False
        epoch = None
        if epoch_tail:
            from ....kernels.megamoe.fork.cute_dsl_megamoe_custom_op import megamoe_epoch_tail_words
            from ....kernels.megamoe.megamoe_topk_reduce_tail import EpochTailWait

            words = megamoe_epoch_tail_words(workspace)
            if words is None:
                raise RuntimeError(
                    "MegaMoECuteDslLocal: an epoch-tail launch recorded no epoch-tail words."
                )
            epoch = EpochTailWait(
                parity=words[0], arrivals=words[1], world_size=int(kwargs["world_size"])
            )
            _EPOCH_TAIL_PENDING.add(int(workspace.data_ptr()))
        if fenceless and not self._tail_priming:
            _FENCELESS_PLANES_PENDING.add(plane.data_ptr())
        result = MegaMoEDeferredTopkReduce(
            plane=plane[:num_tokens],
            scores=scores,
            epoch=epoch,
            epoch_workspace=int(workspace.data_ptr()),
            fenceless=fenceless and not self._tail_priming,
            se_output=None
            if se_output is None
            else se_output[:num_tokens].view(num_tokens, kwargs["hidden"]),
        )
        if self._tail_priming:
            # A primed bucket's plane is never read, but its arrivals must be.
            result.drain()
            if fenceless:
                # Nor are its combine words: clear them on the stream once every peer's rows landed (after the drain's
                # arrival wait, or the barrier tail) and before this rank's next launch on the bucket, which every
                # peer's next rows follow.
                plane.zero_()
        return result

    def epoch_tail_launch_decline_reason(self, launch_max_t: int, world_size: int) -> Optional[str]:
        """Why a deferred-reduce launch of bucket ``launch_max_t`` keeps the barrier tail, or None (it ends with the
        epoch tail). Also declines where the kernel could turn on a token-communication form the epoch tail does not
        cover (``flpay``) or that keeps the barrier tail; the kernel refuses a request it declines."""
        reason = epoch_tail_decline_reason(
            self._lever_environ,
            launch_max_t,
            self.ep_size,
            deferred=True,
            norm_emit=self._emit_active,
            route_quant_fold=self._rq_fold_active is not None,
        )
        if reason is not None:
            return reason
        if TrtllmCutedslMegaMoeLocalNvfp4Impl.norm_emit_may_run(self, launch_max_t):
            # Every launch of the bucket keeps the barrier tail, the ones that send themselves included: the two
            # tails are two fence pairings of one workspace pair, so switching between them re-fences it, which
            # zeroes the words a routing norm sent (and cannot run under capture).
            return f"a routing norm may send bucket {launch_max_t}'s token communication (DEP_ROUTER_EMIT)"
        if TrtllmCutedslMegaMoeLocalNvfp4Impl.rq_fold_may_run(self, launch_max_t):
            # Likewise where the route-quant fold may run: a fold launch keeps the barrier tail, and the bucket's
            # launches that run the seat instead (tuning mode declines the fold) must stay on its fenced pairing, which
            # a captured bucket cannot re-fence.
            return f"the route-quant fold may run bucket {launch_max_t} (DEP_RQ_FOLD)"
        from ....kernels.megamoe.fork.cute_dsl_megamoe_custom_op import megamoe_genphase_admits

        if not megamoe_genphase_admits(launch_max_t):
            return f"bucket {launch_max_t} runs no generation-phase kernel"
        from ....kernels.megamoe.fork.megamoe_genphase_levers import GenphaseLeverMixin

        for lever in ("flpay",):
            min_world = getattr(GenphaseLeverMixin, f"{lever}_min_world")
            if min_world is not None and world_size >= min_world:
                return f"{lever} may run at {world_size} ranks"
        return None

    def _fenceless_combine(self, kwargs) -> bool:
        """Whether this deferred launch sends fenceless combine words: the generation-phase kernel decides it the same
        way (``megamoe_fenceless_combine``), from the world size alone, for every deferred launch of its class."""
        from ....kernels.megamoe.fork.cute_dsl_megamoe_custom_op import megamoe_genphase_admits
        from ....kernels.megamoe.fork.megamoe_fenceless_combine import fenceless_combine_runs_at

        return fenceless_combine_runs_at(int(kwargs["world_size"])) and megamoe_genphase_admits(
            int(kwargs["launch_max_T"])
        )

    def _route_quant_decline_reason(
        self, x: torch.Tensor, router_logits: torch.Tensor
    ) -> Optional[str]:
        """Why ``try_fused_route_quant`` must decline, or None if the fused launch is exact.

        Never raises. The routing checks come first and need no device.
        """
        if not self._route_quant_enabled:
            return "the ROUTEQ lever is off"
        routing_method = self.routing_method
        if self._b18_se_slot:
            # B18: the plain routing under the appended shared-expert column (the seat's route stage appends it).
            routing_method = getattr(routing_method, "route_quant_base", routing_method)
        if type(routing_method) not in _ROUTE_QUANT_ROUTING_METHODS:
            return f"routing method {type(routing_method).__name__}"
        impl = getattr(routing_method, "routing_impl", None)
        if type(impl) is not Deepseekv3RoutingImpl or not impl.is_fused:
            return "routing is not the fused Deepseekv3RoutingImpl"
        if impl.n_group != 1 or impl.topk_group != 1:
            return f"n_group {impl.n_group}, topk_group {impl.topk_group}"
        if getattr(routing_method, "output_dtype", torch.float32) != torch.float32:
            return "routing output dtype is not float32"
        if not isinstance(router_logits, torch.Tensor) or router_logits.dtype != torch.float32:
            return "router logits are not float32"
        bias = routing_method.e_score_correction_bias
        if not isinstance(bias, torch.Tensor) or bias.dtype != torch.float32:
            return "e_score_correction_bias is not float32"
        if router_logits.ndim != 2 or router_logits.shape[1] > _ROUTE_QUANT_MAX_EXPERTS:
            return f"router logits shape {tuple(router_logits.shape)}"
        if impl.top_k > _ROUTE_QUANT_MAX_TOPK:
            return f"top_k {impl.top_k}"
        if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16:
            return "the activation is not bf16"
        num_tokens, hidden = x.shape if x.ndim == 2 else (0, 0)
        if (
            num_tokens == 0
            or hidden != self.hidden_size
            or hidden % _ROUTE_QUANT_HIDDEN_MULTIPLE != 0
            or router_logits.shape[0] != num_tokens
            or bias.ndim != 1
            or bias.numel() != router_logits.shape[1]
        ):
            return "shapes"
        scale = self.fc31_input_scale
        if not all(
            isinstance(t, torch.Tensor) and t.is_cuda and t.device == x.device
            for t in (x, router_logits, bias, scale)
        ):
            return "a tensor is not on the activation's CUDA device"
        # The first AutoTuner.get() builds the tuner, which needs a CUDA device.
        if self.tactic_autotune or AutoTuner.get().is_tuning_mode:
            return "autotuning"
        if scale.dtype != torch.float32 or scale.numel() < 1:
            return "the input scale is not a float32 tensor"
        if not (x.is_contiguous() and router_logits.is_contiguous() and bias.is_contiguous()):
            return "non-contiguous inputs"
        if self._topk_idx_dtype != torch.int32:
            return "the kernel's top-k ids are not int32"
        if not self._weights_created or self.quant_method is None:
            return "weights are not created"
        chunk_max = self._active_launch_max_tokens
        if chunk_max is not None and chunk_max > self._maxt_buckets[-1]:
            return "the chunk exceeds the top bucket"
        launch_max_t = self._select_launch_max_tokens(chunk_max)
        if num_tokens > launch_max_t:
            return "more rows than the bucket"
        # B18: the launch also carries the appended shared-expert column.
        launch_top_k = impl.top_k + int(self._b18_se_slot)
        if self.ep_size > 1 and (
            launch_max_t not in self._symm_providers
            or self._symm_providers[launch_max_t].num_topk != launch_top_k
        ):
            return "no symmetric provider for the bucket and top_k"
        return None

    # The warmup expert placement's route counters are counted by the scheduler from the returned ids (the original
    # scheduler never handed this leaf its counters); the fork's stock-copied ``counts_routes = True`` would have the
    # scheduler pass them to ``try_fused_route_quant``.
    counts_routes = False

    def try_fused_route_quant(
        self, x: torch.Tensor, router_logits: torch.Tensor, route_counters=None
    ) -> Optional[MoEFusedRouteQuant]:
        """The scheduler's fused route+quant offer (``MoEImplBase.try_fused_route_quant``).

        The four staged tensors of :meth:`_fused_route_quant_staged` (ids, weights, NVFP4 rows, scale rows) as a
        ``MoEFusedRouteQuant``, or None. A call that hands route counters is declined (the routing path counts)."""
        if route_counters is not None:
            return None
        staged = self._fused_route_quant_staged(x, router_logits)
        return None if staged is None else MoEFusedRouteQuant(*staged)

    def _fused_route_quant_staged(
        self, x: torch.Tensor, router_logits: torch.Tensor
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Route, quantize and stage in one launch, straight into the bucket's kernel buffers.

        The launch writes what ``noaux_tc_op``, ``quantize_input`` and ``_stage_inputs``
        would, byte for byte, including the padded tail (ids -1, weights 0) and the
        rows of a pending ``set_pad_mask``. A seat ``prestage_route_quant`` launched for
        these same tensors is taken instead of a second launch. Above
        ``ROUTEQ_SPLIT_TAIL_MIN_CELLS`` padded cells the launch stages only the live rows
        and two fills write the same tail bytes
        (``TRTLLM_M31_DISABLE_MEGAMOE_LOCAL_ROUTEQ_SPLIT_TAIL=1`` keeps the tail in the launch).
        From ``ROUTEQ_PORT_MIN_ROWS`` rows the routing launch alone writes the ids, weights and
        tail, and FlashInfer's NVFP4 quantizer the activations
        (``TRTLLM_M31_DISABLE_MEGAMOE_LOCAL_ROUTEQ_PORT=1`` keeps the fused launch).
        """
        prestaged = self._take_prestaged_route_quant(x, router_logits)
        if prestaged is not None:
            return prestaged
        if self._b18_se_slot:
            # B18: only the boundary's seat writes the appended shared-expert column; otherwise the routing method
            # (which appends it) and quantize_input run.
            return None
        stale, self._rq_fold_pending = self._rq_fold_pending, None
        if stale is not None:
            self._rq_fold_flush(stale)
        if self._route_quant_decline_reason(x, router_logits) is not None:
            return None
        num_tokens, hidden = x.shape
        impl = self.routing_method.routing_impl
        top_k = impl.top_k
        launch_max_t = self._select_launch_max_tokens(self._active_launch_max_tokens)
        bufs = self._acquire_buffers(
            top_k=top_k,
            hidden=hidden,
            device=x.device,
            output_dtype=x.dtype,
            launch_max_T=launch_max_t,
        )
        if bufs.activation_sf.shape[1] != hidden // 16:
            return None
        topk_weights = bufs.topk_weights[:, :top_k]
        pad_mask = self._take_pad_mask(num_tokens)
        masked = {} if pad_mask is None else {"pad_mask": pad_mask}
        quantizer = self._route_quant_port_quantizer(x, bufs, num_tokens)
        if quantizer is not None:
            family_ops().noaux_tc_route_stage_out(
                router_logits,
                self.routing_method.e_score_correction_bias,
                top_k,
                impl.routed_scaling_factor,
                bufs.topk_idx_local,
                topk_weights,
                **masked,
            )
            quantizer.fp4_quantize(
                x,
                self.fc31_input_scale,
                bufs.activation[:num_tokens],
                bufs.activation_sf[:num_tokens],
                16,
                False,
                False,
                False,
                False,
                get_env_enable_pdl(),
                *_flashinfer_nvfp4_recipe_args(),
            )
            logger.info_once(
                f"MegaMoECuteDslLocal: from {ROUTEQ_PORT_MIN_ROWS} rows the route-quant seat is the routing launch "
                "and FlashInfer's NVFP4 quantizer (TRTLLM_M31_DISABLE_MEGAMOE_LOCAL_ROUTEQ_PORT=1 turns it off).",
                key="megamoe_local_routeq_port",
            )
            return self._staged_route_quant(bufs, topk_weights, launch_max_t, num_tokens)
        split_tail = self._route_quant_split_tail_enabled and (
            (bufs.topk_idx_local.shape[0] - num_tokens) * top_k > ROUTEQ_SPLIT_TAIL_MIN_CELLS
        )
        stage_rows = num_tokens if split_tail else bufs.topk_idx_local.shape[0]
        if not split_tail and self._rq_fold_decline_reason(x, router_logits, launch_max_t) is None:
            # The launch's token communication routes and quantizes into this stage (route-quant fold).
            self._rq_fold_pending = {
                "stage": bufs.topk_idx_local.data_ptr(),
                "rows": num_tokens,
                "bucket": launch_max_t,
                "top_k": top_k,
                "logits": router_logits,
                "bias": self.routing_method.e_score_correction_bias,
                "x": x,
                "scale": self.fc31_input_scale,
                "pad_mask": pad_mask,
                "pad": self._rq_pad(pad_mask, x.device, launch_max_t),
                "scaling_factor": float(impl.routed_scaling_factor),
                "stage_tensors": (
                    bufs.topk_idx_local[:stage_rows],
                    topk_weights[:stage_rows],
                    bufs.activation,
                    bufs.activation_sf,
                ),
            }
            logger.info_once(
                "MegaMoECuteDslLocal: the generation-phase token communication routes and quantizes the decode rows "
                "(route-quant fold).",
                key="megamoe_local_rq_fold_on",
            )
            return self._staged_route_quant(bufs, topk_weights, launch_max_t, num_tokens)
        family_ops().noaux_tc_fp4_quantize_stage_out(
            router_logits,
            self.routing_method.e_score_correction_bias,
            x,
            self.fc31_input_scale,
            top_k,
            impl.routed_scaling_factor,
            num_tokens,
            bufs.topk_idx_local[:stage_rows],
            topk_weights[:stage_rows],
            bufs.activation,
            bufs.activation_sf,
            *self._route_quant_empty(x.device, top_k, hidden),
            **masked,
        )
        if split_tail:
            bufs.topk_idx_local[num_tokens:, :top_k].fill_(-1)
            topk_weights[num_tokens:].zero_()
            logger.info_once(
                f"MegaMoECuteDslLocal: the route-quant launch staged {num_tokens} of "
                f"{bufs.topk_idx_local.shape[0]} rows and two fills reset the padded tail "
                "(TRTLLM_M31_DISABLE_MEGAMOE_LOCAL_ROUTEQ_SPLIT_TAIL=1 turns it off).",
                key="megamoe_local_routeq_split_tail",
            )
        return self._staged_route_quant(bufs, topk_weights, launch_max_t, num_tokens)

    def _staged_route_quant(
        self, bufs, topk_weights: torch.Tensor, launch_max_t: int, num_tokens: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        self._last_staged_T[launch_max_t] = num_tokens
        return (
            bufs.topk_idx_local[:num_tokens],
            topk_weights[:num_tokens],
            bufs.activation[:num_tokens],
            bufs.activation_sf[:num_tokens],
        )

    def _route_quant_port_quantizer(self, x: torch.Tensor, bufs, num_tokens: int):
        """FlashInfer's NVFP4 quantizer when the seat runs as the routing launch plus that quantizer, else None.

        The quantizer writes linear scale factors in 16-row blocks and treats its outputs as contiguous rows,
        so the stage must hold the whole last block in contiguous buffers.
        """
        if not self._route_quant_port_enabled or num_tokens < ROUTEQ_PORT_MIN_ROWS:
            return None
        if (
            self.fc31_input_scale.numel() != 1
            or -(-num_tokens // 16) * 16 > bufs.activation_sf.shape[0]
            or not (bufs.activation.is_contiguous() and bufs.activation_sf.is_contiguous())
        ):
            return None
        return _flashinfer_nvfp4_quantizer(x.device)

    def route_beside_shared(self, max_tokens_per_rank: Optional[int]) -> bool:
        """Whether a step whose shared expert runs serially routes and stages beside it on the aux stream instead.

        Neither the router GEMM nor the route-quant seat reads the shared expert's output, so both can run beside it,
        and the routed launch starts after the two. Off with ``TRTLLM_M31_DISABLE_MEGAMOE_LOCAL_ROUTE_BESIDE_SHARED=1``.
        """
        return self._route_beside_shared_enabled and self.shared_expert_serial(max_tokens_per_rank)

    def prestage_route_quant(
        self, x: torch.Tensor, router_logits: torch.Tensor, chunk_max_tokens: Optional[int]
    ) -> None:
        """Launch the route-quant seat for ``x`` now, at the bucket the scheduler picks for ``chunk_max_tokens``
        (``set_adaptive_launch_tokens``); the next ``try_fused_route_quant`` with the same tensors takes its result."""
        hint = self._active_launch_max_tokens
        self._active_launch_max_tokens = chunk_max_tokens
        self._rq_fold_prestaging = True
        try:
            result = self._fused_route_quant_staged(x, router_logits)
        finally:
            self._active_launch_max_tokens = hint
            self._rq_fold_prestaging = False
        if result is not None:
            self._prestaged_route_quant = (_route_quant_key(x, router_logits), result)

    def _take_prestaged_route_quant(
        self, x: torch.Tensor, router_logits: torch.Tensor
    ) -> Optional[Tuple[torch.Tensor, ...]]:
        """The prestaged seat's result when it was launched for these tensors, else None; either way it is used up."""
        prestaged, self._prestaged_route_quant = self._prestaged_route_quant, None
        if prestaged is None:
            return None
        rows = int(x.shape[0])
        if prestaged[0] != _route_quant_key(x, router_logits):
            on_miss = prestaged[2] if len(prestaged) > 2 else None
            if on_miss is not None:
                on_miss()
            logger.warning_once(
                f"MegaMoECuteDslLocal: at {rows} rows the routed call missed the route-quant seat staged beside the "
                "shared expert (it was for other inputs) and launches its own.",
                key=f"megamoe_local_route_beside_shared_missed_{rows}",
            )
            return None
        logger.info_once(
            f"MegaMoECuteDslLocal: at {rows} rows the routed call took the route-quant seat staged beside the serial "
            "shared expert (TRTLLM_M31_DISABLE_MEGAMOE_LOCAL_ROUTE_BESIDE_SHARED=1 turns it off).",
            key=f"megamoe_local_route_beside_shared_taken_{rows}",
        )
        return prestaged[1]

    def _route_quant_empty(self, device, top_k: int, hidden: int) -> Tuple[torch.Tensor, ...]:
        key = (str(device), top_k, hidden)
        if key not in self._route_quant_empty_stage:
            self._route_quant_empty_stage[key] = (
                torch.empty((0, top_k), dtype=torch.int32, device=device),
                torch.empty((0, top_k), dtype=torch.float32, device=device),
                torch.empty((0, hidden // 2), dtype=torch.uint8, device=device),
                torch.empty((0, hidden // 16), dtype=torch.uint8, device=device),
            )
        return self._route_quant_empty_stage[key]

    def _stage_inputs(
        self, *, bufs, x, x_sf, topk_idx, topk_weights, num_tokens, top_k, stage_activation
    ) -> None:
        """Skips what ``try_fused_route_quant`` already wrote into these buffers."""
        staged = (
            num_tokens > 0
            and topk_idx.data_ptr() == bufs.topk_idx_local.data_ptr()
            and x.data_ptr() == bufs.activation.data_ptr()
            and x_sf.data_ptr() == bufs.activation_sf.data_ptr()
        )
        if not staged:
            super()._stage_inputs(
                bufs=bufs,
                x=x,
                x_sf=x_sf,
                topk_idx=topk_idx,
                topk_weights=topk_weights,
                num_tokens=num_tokens,
                top_k=top_k,
                stage_activation=stage_activation,
            )
            pad_mask = self._take_pad_mask(num_tokens)
            if pad_mask is not None:
                pad = pad_mask.bool().unsqueeze(1)
                bufs.topk_idx_local[:num_tokens, :top_k].masked_fill_(pad, -1)
                bufs.topk_weights[:num_tokens, :top_k].masked_fill_(pad, 0.0)
            return
        if topk_weights.data_ptr() != bufs.topk_weights.data_ptr():
            bufs.topk_weights[:num_tokens, :top_k].copy_(topk_weights, non_blocking=True)
        self._last_staged_T[bufs.topk_idx_local.shape[0]] = num_tokens


MegaMoECuteDslLocal = TrtllmCutedslMegaMoeLocalNvfp4Impl


#: The switch that keeps every layer on the stock leaf (read by the MoE environment the resolution builds).
DISABLE_ENV = "TRTLLM_M31_DISABLE_MEGAMOE_LOCAL"


def register() -> bool:
    """Make the backend selectable: its identity registered, ranked immediately ahead of the shared stock leaf in the
    ``MEGAMOE_CUTEDSL`` family, and its disable switch part of the MoE environment the resolution reads. Idempotent;
    returns True.

    The leaf is the family fork (``MegaMoeForkNvfp4Impl``), not a subclass of the stock leaf, so it is registered as a
    virtual subclass of it (``abc`` registration: no stock method or state is inherited). ``create_moe_backend`` then
    builds it through the stock MegaMoE constructor branch with the same arguments, as the original subclass was."""
    from tensorrt_llm._torch.moe.fused_moe.impl_environment import register_optional_env_flag
    from tensorrt_llm._torch.moe.fused_moe.mega_moe import TrtllmCutedslMegaMoeNvfp4Impl
    from tensorrt_llm._torch.moe.fused_moe.moe_resolution import register_impl_ahead_of

    register_optional_env_flag(DISABLE_ENV)
    TrtllmCutedslMegaMoeNvfp4Impl.register(TrtllmCutedslMegaMoeLocalNvfp4Impl)
    register_impl_ahead_of(
        TrtllmCutedslMegaMoeLocalNvfp4Impl,
        ahead_of=TrtllmCutedslMegaMoeNvfp4Impl,
        family="MEGAMOE_CUTEDSL",
    )
    return True


register()
