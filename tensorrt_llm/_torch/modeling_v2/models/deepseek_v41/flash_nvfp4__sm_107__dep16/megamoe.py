# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep16 target's routed experts on MegaMoE (`moe_config.backend: MEGAMOE_CUTEDSL`): the load-time facts, the
shared launch buckets and the per-layer module; the 1024-row bucket takes the NVFP4 combine wire when requested."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.limits import megamoe_combine_format
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.cute_dsl_megamoe_nvfp4 import (  # noqa: E501
    cute_dsl_megamoe_nvfp4,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.dsv4_route_nvfp4_quant import (
    dsv4_route_nvfp4_quant,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.dsv4_router_logits import (
    dsv4_router_logits,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.megamoe_expert_slots import (
    megamoe_check_placement,
    megamoe_default_placement,
    megamoe_slot_table,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.megamoe_placement import (
    megamoe_placement_register,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.megamoe_polled_reduce import (
    MegaMoePolledRows,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.megamoe_scale_codes import (
    encode as encode_scale_codes,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.megamoe_scale_codes import (
    fold_base,
    unblock_scales,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.megamoe_stage_inputs import (
    megamoe_stage_inputs,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.megamoe_workspace import (
    megamoe_ep_process_group,
    megamoe_pick_bucket,
    megamoe_shared_workspace_bytes,
    megamoe_symm_regions,
    megamoe_token_buckets,
    megamoe_topk_idx_buffer,
)
from tensorrt_llm.logger import logger

from ..limits import MEGAMOE_NVFP4_WIRE_BUCKET

BACKEND = "MEGAMOE_CUTEDSL"
_SF_VEC = 16  # NVFP4 activation scale group
_SM_VERSION = 107  # the bucket ladder's GPU
# Two epilogue warpgroups at this bucket only: its launches end in the FC2 epilogues' combine push.
_TWO_EPILOGUE_WARPGROUP_BUCKET = 1024


@dataclass(frozen=True)
class MegaMoeConfig:
    """What the engine's config fixes for the MegaMoE path (identical on every rank)."""

    ep_size: int
    ep_rank: int
    num_experts: int
    num_slots: int
    top_k: int
    hidden: int
    inter: int
    clamp: float  # `swiglu_limit`, in real units (not divided by the FC1 scalar as `fp4_block_scale_moe_runner` wants)
    combine_format: str
    max_tokens: int  # the per-rank cap the bucket ladder is built from
    # buckets that take the NVFP4 combine wire (see the module doc)
    wire_buckets: frozenset = frozenset()

    @property
    def local_slots(self) -> int:
        return self.num_slots // self.ep_size


def resolve_megamoe_config(model_config, cfg) -> MegaMoeConfig:
    """The MegaMoE deployment of this engine; raises `NoTarget` on every rank alike for what routing declines first
    (`limits.dep_refused`)."""
    if getattr(model_config, "moe_backend", None) != BACKEND:
        raise NoTarget(f"SM107 DEP16 requires a resolved {BACKEND} backend")
    mapping = model_config.mapping
    if not (
        mapping.enable_attention_dp
        and mapping.moe_tp_size == 1
        and mapping.moe_ep_size == mapping.world_size
    ):
        raise NoTarget(
            f"{BACKEND} needs pure DEP (attention DP, moe_tp 1, moe_ep == world size: the kernel's barrier fence runs "
            f"on WORLD); got world_size={mapping.world_size} moe_tp={mapping.moe_tp_size} "
            f"moe_ep={mapping.moe_ep_size} attention_dp={mapping.enable_attention_dp}"
        )
    ep, experts = mapping.moe_ep_size, cfg.n_routed_experts
    balancer = getattr(model_config, "moe_load_balancer", None)
    mode = getattr(balancer, "mode", "standard")
    if mode != "standard":
        raise NoTarget(
            f"moe_config.load_balancer.mode={mode!r}: this target implements the static placement only"
        )
    num_slots = int(getattr(balancer, "num_slots", None) or experts)
    if num_slots % ep or num_slots < experts:
        raise NoTarget(
            f"load_balancer.num_slots {num_slots} must be a multiple of EP {ep} and >= {experts}"
        )
    if balancer is not None and getattr(balancer, "layer_updates_per_iter", 0) > 0:
        raise NoTarget(
            f"moe_config.load_balancer.layer_updates_per_iter={balancer.layer_updates_per_iter}: "
            "this target implements "
            f"the static placement and the warmup placement (warmup_placement), not the online balancer"
        )
    combine = megamoe_combine_format(model_config, cfg, sm_version=_SM_VERSION)
    # The engine's ladder cap: the MoE cap and the engine's per-rank token cap, whichever is smaller.
    cap = int(getattr(model_config, "moe_max_num_tokens", 0) or 0)
    engine_cap = int(getattr(model_config, "max_num_tokens", 0) or 0)
    if 0 < cap < engine_cap:
        # this target launches every step whole: a step past the ladder's cap would have no bucket
        raise NoTarget(
            f"{BACKEND}: moe_config.max_num_tokens {cap} is below the engine's per-rank max_num_tokens {engine_cap}; "
            f"this target launches each step whole (no MoE chunking), so leave moe_config.max_num_tokens unset or "
            f">= max_num_tokens"
        )
    if engine_cap > 0:
        cap = min(cap, engine_cap) if cap > 0 else engine_cap
    wire_buckets = frozenset()
    if model_config.use_low_precision_moe_combine:
        # where the wire does not apply the target refuses the request (`limits._megamoe_refused`)
        wire_buckets = frozenset({MEGAMOE_NVFP4_WIRE_BUCKET})
    return MegaMoeConfig(
        ep_size=ep,
        ep_rank=mapping.moe_ep_rank,
        num_experts=experts,
        num_slots=num_slots,
        top_k=cfg.num_experts_per_tok,
        hidden=cfg.hidden_size,
        inter=cfg.moe_intermediate_size,
        clamp=float(cfg.swiglu_limit),
        combine_format=combine,
        max_tokens=cap,
        wire_buckets=wire_buckets,
    )


def layer_assignments(mc: MegaMoeConfig) -> List[int]:
    """Slot -> expert of every layer: the default placement."""
    assign = megamoe_default_placement(mc.num_experts, mc.num_slots, mc.ep_size)
    megamoe_check_placement(assign, mc.num_experts, mc.ep_size)
    return list(assign)


class MegaMoeBuild:
    """Process-wide build state shared by every MoE layer (layers run one after another): the buckets, their
    symmetric regions and top-k index buffers."""

    def __init__(self, mc: MegaMoeConfig, mapping, device):
        from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
            megamoe_weight_scale_codes_supported,
        )

        self.mc = mc
        pg = megamoe_ep_process_group(mapping)
        self.buckets = megamoe_token_buckets(mc.max_tokens, _SM_VERSION)
        # Every launch takes the weight scale codes, or none does: all buckets must run the generation-phase kernel.
        shape = (mc.hidden, mc.inter, mc.top_k)
        self.scale_codes = all(megamoe_weight_scale_codes_supported(b, shape) for b in self.buckets)
        self.regions, self.idx = {}, {}
        # The generation-phase kernel's buckets: there a launch may leave its polled top-k reduce to the caller.
        self.genphase_buckets: set = set()
        # Collective and ordered: every rank walks the same buckets in the same order.
        for b in self.buckets:
            shared_bytes, genphase = megamoe_shared_workspace_bytes(
                world_size=mc.ep_size,
                num_topk=mc.top_k,
                num_experts_per_rank=mc.local_slots,
                hidden_size=mc.hidden,
                intermediate_size=mc.inter,
                max_tokens_per_rank=b,
                gate_up_clamp=mc.clamp,
                combine_format=mc.combine_format,
                fc2_wire_nvfp4=b in mc.wire_buckets,
            )
            if genphase:
                self.genphase_buckets.add(b)
            self.regions[b] = megamoe_symm_regions(
                process_group=pg,
                world_size=mc.ep_size,
                rank=mc.ep_rank,
                hidden_size=mc.hidden,
                max_tokens_per_rank=b,
                num_topk=mc.top_k,
                combine_format=mc.combine_format,
                shared_workspace_bytes=shared_bytes,
            )
            self.idx[b] = megamoe_topk_idx_buffer(b, mc.top_k, device)
        # The NVFP4 combine wire's store runs on one epilogue warpgroup.
        self.two_epilogue_warpgroup_buckets = frozenset(
            b
            for b in self.genphase_buckets
            if b == _TWO_EPILOGUE_WARPGROUP_BUCKET and b not in mc.wire_buckets
        )
        logger.info(
            f"modeling_v2 deepseek_v41: MegaMoE built: ep={mc.ep_size} slots={mc.num_slots} "
            f"({mc.local_slots}/rank) buckets={self.buckets} combine={mc.combine_format} "
            f"scale_codes={self.scale_codes} "
            f"nvfp4_wire_buckets={sorted(mc.wire_buckets)} "
            f"two_epilogue_warpgroup_buckets={sorted(self.two_epilogue_warpgroup_buckets)}"
        )


class _MegaMoe(nn.Module):
    """Routed experts of one layer through the MegaMoE kernel: every rank passes its own rows and gets them back (the
    kernel exchanges the tokens)."""

    def __init__(self, cfg, mc: MegaMoeConfig, layer_idx: int):
        super().__init__()
        self.cfg, self.mc, self.layer_idx = cfg, mc, layer_idx
        self.topk = mc.top_k
        self.assignments = layer_assignments(mc)
        self.gate_weight = nn.Parameter(
            torch.empty(mc.num_experts, mc.hidden, dtype=torch.bfloat16), requires_grad=False
        )
        self.gate_bias = nn.Parameter(
            torch.empty(mc.num_experts, dtype=torch.float32), requires_grad=False
        )
        self.build: Optional[MegaMoeBuild] = None
        self.scale_codes = False  # set at load (set_experts) when the codes serve every launch
        # The engine's warmup placement (when configured) learns this layer: registered in layer order on every rank.
        self.placement = megamoe_placement_register(
            self,
            mc.num_experts,
            mc.top_k,
            mc.local_slots,
            self.assignments,
            self._placement_changed,
        )

    def _placement_changed(self, assignments: List[int]) -> None:
        """The warmup placement moved this layer's experts (per-slot
        tensors already in place): route to the new slots."""
        megamoe_check_placement(assignments, self.mc.num_experts, self.mc.ep_size)
        self.assignments = list(assignments)
        self.table.copy_(
            megamoe_slot_table(
                self.assignments, self.mc.num_experts, self.mc.ep_rank, self.table.device
            )
        )

    # ---- state attached at load (see weights.load_megamoe_experts) ----------------
    def set_experts(
        self, fc1, fc1_sf, fc2, fc2_sf, scalars: Dict[str, torch.Tensor], device
    ) -> None:
        for name, t in (("fc1", fc1), ("fc1_sf", fc1_sf), ("fc2", fc2), ("fc2_sf", fc2_sf)):
            self.register_buffer(name, t, persistent=False)
        for name in ("fc1_alpha", "fc2_alpha", "fc1_norm_const", "input_global_scale"):
            self.register_buffer(name, scalars[name], persistent=False)
        # One table per layer at a fixed address; rewritten in place when a controller moves experts.
        self.register_buffer(
            "table",
            megamoe_slot_table(self.assignments, self.mc.num_experts, self.mc.ep_rank, device),
            persistent=False,
        )
        self.scale_codes = False
        if self.build is not None and self.build.scale_codes:
            codes = self._encode_scale_codes()
            if codes is not None:
                # per-slot state like the scales they encode (megamoe_placement.SLOT_NAMES)
                for name, t in codes.items():
                    self.register_buffer(f"codes_{name}", t, persistent=False)
                self.scale_codes = True

    def _encode_scale_codes(self) -> Optional[Dict[str, torch.Tensor]]:
        """The routed weights' scales as 4-bit exponent codes with their folded alphas, or None unless every rank's
        scales are representable (a collective: every rank calls it for every layer, in layer order)."""
        import torch.distributed as dist

        mc = self.mc
        fc1 = encode_scale_codes(unblock_scales(self.fc1_sf, 2 * mc.inter, mc.hidden // _SF_VEC))
        fc2 = encode_scale_codes(unblock_scales(self.fc2_sf, mc.hidden, mc.inter // _SF_VEC))
        codes = None
        if fc1 is not None and fc2 is not None:
            codes = dict(
                fc1=fc1[0].contiguous(),
                fc2=fc2[0].contiguous(),
                fc1_alpha=fold_base(self.fc1_alpha, fc1[1]).contiguous(),
                fc2_alpha=fold_base(self.fc2_alpha, fc2[1]).contiguous(),
            )
        ok = torch.tensor([0 if codes is None else 1], dtype=torch.int32, device=self.fc1_sf.device)
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(ok, op=dist.ReduceOp.MIN)
        return codes if int(ok.item()) else None

    # ---- forward ----------------------------------------------------------------------------------------
    def _route(self, x: torch.Tensor):
        """The torch routing of the same rows (the oracle `dsv4_route_nvfp4_quant`
        is checked against; not on the hot path)."""
        logits = cublas_mm(x, self.gate_weight.t(), None, torch.float32)
        scores = torch.sqrt(F.softplus(logits))
        ids = torch.topk(scores + self.gate_bias, self.topk, dim=-1)[1]
        w = torch.gather(scores, 1, ids)
        w = w / (torch.sum(w, dim=-1, keepdim=True) + 1e-20)  # norm_topk_prob
        return (w * self.cfg.routed_scaling_factor).contiguous(), ids.to(torch.int32)

    def forward(
        self,
        x: torch.Tensor,
        all_rank_num_tokens: Sequence[int],
        polled: bool = False,
    ):
        """x [n, H] bf16 -> [n, H] bf16 (routed experts); `polled` (generation-phase buckets): the unreduced
        `MegaMoePolledRows` for the consumer to reduce and clear."""
        assert all_rank_num_tokens is not None, (
            "MegaMoE picks its launch bucket from every rank's row count"
        )
        bucket = megamoe_pick_bucket(self.build.buckets, max(int(c) for c in all_rank_num_tokens))
        polled = bool(
            polled
            and x.shape[0] > 0
            and bucket in self.build.genphase_buckets
            and bucket not in self.mc.wire_buckets
        )
        return self.run(x, bucket, polled=polled)

    def run(self, x: torch.Tensor, bucket: int, polled: bool = False):
        mc, bd = self.mc, self.build
        n, hidden, dev = x.shape[0], mc.hidden, x.device
        r = bd.regions[bucket]
        if n > 0:
            # One launch routes, quantizes (NVFP4) and writes the bucket's inputs (expert slots, weights, activation
            # rows); rows past `n` get slot -1 and weight 0.
            x = x.contiguous()
            # fp32 K-chunk partials at 65..1280 rows; each route launch below is a PDL dependent that waits first
            logits = dsv4_router_logits(x, self.gate_weight, partials=True)
            counters = None if self.placement is None else self.placement.counters()
            replicas = self.table.numel() > mc.num_experts
            dsv4_route_nvfp4_quant(
                logits, self.gate_bias, x, self.input_global_scale, self.topk,
                self.cfg.routed_scaling_factor, torch.float32,
                staged=(bd.idx[bucket], r.topk_weights, r.activation, r.activation_sf),
                slot_of_expert=self.table, replicas=replicas,
                mxfp8=None, counters=counters, pdl=True,
            )  # fmt: skip
        else:  # an idle rank still takes part in every launch
            slots = torch.empty((0, self.topk), dtype=torch.int32, device=dev)
            weights = torch.empty((0, self.topk), dtype=torch.float32, device=dev)
            x_fp4 = torch.empty((0, hidden // 2), dtype=torch.uint8, device=dev)
            x_sf = torch.empty((0, hidden // _SF_VEC), dtype=torch.uint8, device=dev)
            megamoe_stage_inputs(
                slots,
                weights,
                bd.idx[bucket],
                r.topk_weights,
                x_fp4,
                x_sf,
                r.activation,
                r.activation_sf,
            )
        opts = {}
        if self.scale_codes:
            fc1_alpha, fc2_alpha = self.codes_fc1_alpha, self.codes_fc2_alpha
            opts.update(fc1_scale_codes=self.codes_fc1, fc2_scale_codes=self.codes_fc2)
        else:
            fc1_alpha, fc2_alpha = self.fc1_alpha, self.fc2_alpha
        if bucket in mc.wire_buckets:
            opts.update(fc2_wire_nvfp4=True)
        if bucket in bd.two_epilogue_warpgroup_buckets:
            opts.update(epilogue_warpgroups=2)
        if polled:
            opts.update(topk_reduce=False)
        out = cute_dsl_megamoe_nvfp4(
            r.activation, r.activation_sf, bd.idx[bucket], r.topk_weights,
            self.fc1, self.fc1_sf, self.fc2, self.fc2_sf,
            fc1_alpha, fc2_alpha, self.fc1_norm_const,
            r.shared_workspace, r.peer_offsets,
            world_size=mc.ep_size, local_rank=mc.ep_rank, max_tokens_per_rank=bucket, num_tokens=n,
            gate_up_clamp=mc.clamp, combine_format=mc.combine_format, **opts,
        )  # fmt: skip
        if not polled:
            return out
        from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
            megamoe_unreduced_views,
        )

        cells, _ = megamoe_unreduced_views(r.shared_workspace)
        return MegaMoePolledRows(cells[:n], bd.idx[bucket][:n], mc.num_slots, out)


def attach_build(core) -> None:
    """Collective, first thing in weight loading: build the shared state and hand it to every layer."""
    build = MegaMoeBuild(core.mega_cfg, core.mapping, torch.device("cuda"))
    core.mega_build = build
    for layer in core.layers:
        layer.moe.build = build


def prime(core) -> None:
    """Compile and fence every bucket's kernel with zero live rows at load, on every rank (the engine's ladder priming,
    moved from the first launch); the first layer stands for all."""
    layer0 = core.layers[0].moe
    empty = torch.empty((0, core.mega_cfg.hidden), dtype=torch.bfloat16, device="cuda")
    for b in core.mega_build.buckets:
        layer0.run(empty, b)
    torch.cuda.synchronize()
    logger.info(f"modeling_v2 deepseek_v41: MegaMoE primed buckets {core.mega_build.buckets}")
