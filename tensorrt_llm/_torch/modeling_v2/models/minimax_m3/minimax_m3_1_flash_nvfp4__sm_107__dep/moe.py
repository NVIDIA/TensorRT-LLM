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
"""Routed experts and shared-expert scheduling for the MiniMax generation target."""

from __future__ import annotations

import itertools
import os
import weakref
from typing import TYPE_CHECKING, Callable

import torch
from torch import nn

from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.distributed import AllReduce
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2._native import namespace_of
from tensorrt_llm._torch.modeling_v2.catalog.moe.megamoe_cutedsl_nvfp4 import megamoe_cutedsl_nvfp4
from tensorrt_llm._torch.modeling_v2.catalog.moe.noaux_tc_op import noaux_tc_op
from tensorrt_llm._torch.modules import linear as _linear
from tensorrt_llm._torch.modules.multi_stream_utils import (
    maybe_execute_in_parallel,
    maybe_execute_in_parallel_deferred_join,
)
from tensorrt_llm._torch.moe import live_rows
from tensorrt_llm._torch.moe.core.mega_moe.cutedsl import (
    MegaMoeBuffers,
    MegaMoECuteDslWeightView,
    MegaMoeLaunchBucket,
    MegaMoeProblem,
    bind_cutedsl_megamoe_nvfp4,
)
from tensorrt_llm._torch.moe.core.mega_moe.workspace import (
    SymmWorkspace,
    plan_fused_comm,
    select_capacity,
    token_buckets,
)
from tensorrt_llm._torch.moe.expert_statistic import ExpertStatistic
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.logger import logger
from tensorrt_llm.tools.layer_wise_benchmarks import get_calibrator
from tensorrt_llm.tools.layer_wise_benchmarks.calibrator import Mode

from ..ops.moe.megamoe_local import local_plan
from ..ops.moe.megamoe_local.impl_delta import SharedExpertPlanMixin
from ..ops.moe.megamoe_local.local_runner import bind_local_kernel
from ..ops.moe.megamoe_local.route_quant import (
    ROUTEQ_PORT_MIN_ROWS,
    _flashinfer_fp4_quantize_tail_args,
    _flashinfer_nvfp4_quantizer,
    route_quant,
)
from ..routing import m31_dep_combine_format
from . import se_side
from .weights import ExpertWeights

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends import AttentionMetadata
    from tensorrt_llm._torch.model_config import ModelConfig

    from .pad_mask import PadMask


# Compiled graphs must neither own a layer's buffers nor pick up a new layer
# with the same checkpoint index after the original model is gone.
_LAYER_KEYS = itertools.count()
_LAYERS: weakref.WeakValueDictionary[int, DepMoE] = weakref.WeakValueDictionary()


@torch.library.custom_op(f"{namespace_of(__name__)}::routed_experts", mutates_args=())
def _compiled_routed(
    key: int, x: torch.Tensor, counts: list[int], mask: torch.Tensor | None
) -> torch.Tensor:
    """Keep staging, local runner selection and consumption of aliased buffers in one op."""
    layer = _LAYERS[key]
    return layer._forward_experts(x, counts, mask, None, routed_only=True)


@_compiled_routed.register_fake
def _fake_routed(
    key: int, x: torch.Tensor, counts: list[int], mask: torch.Tensor | None
) -> torch.Tensor:
    return x.new_empty(x.shape)


def _on_pinned_mxfp8(
    compute_shared: Callable[[], torch.Tensor], bucket: int, kernel: str
) -> Callable[[], torch.Tensor]:
    """Pin the shared expert's MXFP8 GEMMs only while its callback runs on the aux stream."""
    cute_dsl = kernel == "cute_dsl"
    scope = getattr(
        _linear, "mxfp8_cute_dsl_dispatch" if cute_dsl else "mxfp8_native_dispatch", None
    )
    if scope is None:
        return compute_shared

    def run() -> torch.Tensor:
        logger.info_once(
            f"[M3.1 DEP] shared corun pin {'cute_dsl' if cute_dsl else 'cutlass_tuned'} bucket={bucket}",
            key=f"m31_shared_corun_pin_{bucket}",
        )
        with scope():
            return compute_shared()

    return run


class DepMoE(SharedExpertPlanMixin, nn.Module):
    """The gate and shared MLP keep their checkpoint names. Only routed weights are sharded."""

    routed_output_is_global = True

    def __init__(
        self,
        model_config: ModelConfig,
        layer_idx: int,
        aux_stream: torch.cuda.Stream,
        gate: nn.Module,
        shared_experts: nn.Module | None,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.mapping = model_config.mapping
        self.ep_size = self.mapping.moe_ep_size
        self.gate = gate
        self.shared_experts = shared_experts
        self.aux_stream = aux_stream
        self.events = (torch.cuda.Event(), torch.cuda.Event())
        cfg = model_config.pretrained_config
        slots, remainder = divmod(cfg.num_local_experts, self.ep_size)
        if remainder or not slots:
            raise ValueError("MiniMax DEP requires equal, nonempty expert partitions")
        self.problem = MegaMoeProblem(
            world_size=self.ep_size,
            local_rank=self.mapping.moe_ep_rank,
            top_k=cfg.num_experts_per_tok,
            local_experts=slots,
            hidden=cfg.hidden_size,
            intermediate=cfg.intermediate_size,
            apply_topk_in_fc1=False,
            gate_up_clamp=float(getattr(cfg, "swiglu_limit", 7.0)),
            swiglu_alpha=float(getattr(cfg, "swiglu_alpha", 1.702)),
            swiglu_beta=1.0,
            combine_format=m31_dep_combine_format(),
        )
        self.factor = float(getattr(cfg, "routed_scaling_factor", 1.0))
        self.moe_max_num_tokens = min(model_config.max_num_tokens, model_config.moe_max_num_tokens)
        self._maxt_buckets = token_buckets(self.moe_max_num_tokens, 107)
        self.dummy_all_reduce = None
        if os.environ.get("TRTLLM_ENABLE_DUMMY_ALLREDUCE", "0") == "1":
            self.dummy_all_reduce = AllReduce(
                mapping=self.mapping, strategy=AllReduceStrategy.NCCL, dtype=cfg.torch_dtype
            )
        self._init_shared_expert_plan()
        self.local = local_plan.megamoe_local_requested(os.environ)
        self._prestage = local_plan.lever_enabled("ROUTE_BESIDE_SHARED", os.environ)
        self._route_quant = local_plan.lever_enabled("ROUTEQ", os.environ)
        self._split_tail = local_plan.lever_enabled("ROUTEQ_SPLIT_TAIL", os.environ)
        self._use_port = local_plan.lever_enabled("ROUTEQ_PORT", os.environ)
        # Prime all buckets during tuning unless the deployment opts out of warmup work.
        self._prime = os.environ.get("MEGAMOE_PRIME_LADDER", "1") == "1"
        self.padding: PadMask | None = None
        self.workspace: SymmWorkspace | None = None
        self._weights: MegaMoECuteDslWeightView | None = None
        self._layer_key = next(_LAYER_KEYS)
        _LAYERS[self._layer_key] = self

    def bind(self, w: ExpertWeights) -> None:
        """Bind only resident Parameters, including after a read-only GMS load."""
        self._weights, self._input_scale, self._pre_scale = w.bind_layer(self.layer_idx)
        self._quantizer = None
        self._tail_args = ()
        self._enable_pdl = get_env_enable_pdl()
        if self._use_port and self.moe_max_num_tokens >= ROUTEQ_PORT_MIN_ROWS:
            self._quantizer = _flashinfer_nvfp4_quantizer(self._input_scale.device)
            if self._quantizer is not None:
                self._tail_args = _flashinfer_fp4_quantize_tail_args()
        # FASTLAUNCH recordings and CuTe views retain the old parameter storage.
        # Rebind layer-local handles only. The group retains its shared providers.
        if self.workspace is not None:
            self.workspace.close()
        self.workspace = SymmWorkspace(
            self.mapping,
            problem=self.problem,
            max_num_tokens=self.moe_max_num_tokens,
            sm=107,
            bind_kernel=bind_local_kernel if self.local else bind_cutedsl_megamoe_nvfp4,
        )

    def _select_launch_max_tokens(self, rows: int | None) -> int:
        return select_capacity(self._maxt_buckets, rows)

    def _can_fuse(self, x: torch.Tensor, logits: torch.Tensor) -> bool:
        # Statistics and replay require independent, unmodified logical IDs.
        return (
            self._route_quant
            and x.shape[0] > 0
            and self._pre_scale is None
            and x.is_contiguous()
            and logits.is_contiguous()
            and not ExpertStatistic.should_record()
            and get_calibrator().mode is Mode.NONE
        )

    def _fence(self, x: torch.Tensor) -> None:
        if self.dummy_all_reduce is not None:
            self.dummy_all_reduce(x.new_zeros((4,), dtype=torch.float32))

    def _launch(
        self,
        x: torch.Tensor,
        logits: torch.Tensor,
        bucket: MegaMoeLaunchBucket,
        mask: torch.Tensor | None,
        *,
        allow_fused: bool = True,
        gate_ready: torch.cuda.Event | None = None,
    ) -> torch.Tensor:
        rows = x.shape[0]
        bufs = bucket.bufs
        word = None
        if allow_fused and self._can_fuse(x, logits):
            ids, scores = bufs.topk_idx_local, bufs.topk_weights

            def fused_stage(
                data: torch.Tensor, scale: torch.Tensor, inputs: MegaMoeBuffers
            ) -> None:
                def produce() -> None:
                    route_quant(
                        data,
                        logits,
                        self.gate.e_score_correction_bias,
                        scale,
                        self.factor,
                        inputs,
                        mask,
                        self._split_tail,
                        self._quantizer,
                        self._tail_args,
                        self._enable_pdl,
                    )

                if gate_ready is None:
                    produce()
                else:
                    # Extend the gate's fork through staging. Join before either collective.
                    with torch.cuda.stream(self.aux_stream):
                        produce()
                        gate_ready.record()
                    gate_ready.wait()
                self._fence(data)

        else:
            fused_stage = None
            if gate_ready is not None:
                gate_ready.wait()
            if rows:
                scores, ids = noaux_tc_op(
                    logits.contiguous(),
                    self.gate.e_score_correction_bias,
                    1,
                    1,
                    self.problem.top_k,
                    self.factor,
                )
            else:
                ids, scores = bufs.topk_idx_local[:0], bufs.topk_weights[:0]
            experts = self.problem.local_experts * self.ep_size
            ExpertStatistic.set_layer(self.layer_idx)
            ExpertStatistic.maybe_add_info(experts, ids)
            ids = get_calibrator().maybe_collect_or_replay_slots(experts, ids)
            if mask is not None:
                pad = mask.bool().unsqueeze(1)
                ids, scores = ids.masked_fill(pad, -1), scores.masked_fill(pad, 0)
            if self._pre_scale is not None:
                x = x * self._pre_scale
            if bucket.kernel.properties.masks_invalid_routes:
                word = live_rows.current_word(x.device)
            self._fence(x)

        output = megamoe_cutedsl_nvfp4(
            bucket=bucket,
            x=x,
            x_sf=None,
            topk_idx=ids,
            topk_weights=scores,
            weight_view=self._weights,
            num_tokens=rows,
            apply_topk_in_fc1=False,
            input_scale=self._input_scale,
            fused_stage=fused_stage,
            live_row_word=word,
        )
        self._fence(x)
        return output

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        final_all_reduce_params: object | None = None,
        lora_params: dict | None = None,
    ) -> torch.Tensor:
        counts = attn_metadata.all_rank_num_tokens
        mask = self.padding.for_rows(hidden_states.shape[0]) if self.padding else None
        if torch.compiler.is_compiling():
            # The provider's mixed-dtype views cannot be functionalized by AOT.
            # Keep the shared MLP and its LoRA inputs visible to the compiler.
            contribution = _compiled_routed(self._layer_key, hidden_states, counts or [], mask)
            if self.shared_experts is None:
                return contribution
            return self.shared_experts(hidden_states, lora_params=lora_params) + contribution
        return self._forward_experts(hidden_states, counts, mask, lora_params)

    def _forward_experts(
        self,
        hidden_states: torch.Tensor,
        counts: list[int] | None,
        mask: torch.Tensor | None,
        lora_params: dict | None,
        *,
        routed_only: bool = False,
    ) -> torch.Tensor:
        ws = self.workspace
        if ws is None or self._weights is None:
            raise RuntimeError("MiniMax DEP requires bound expert weights before forward")
        chunks = plan_fused_comm(
            hidden_states.shape[0],
            counts,
            ep_size=self.ep_size,
            ep_rank=self.problem.local_rank,
            max_tokens=self.moe_max_num_tokens,
        )
        single = len(chunks) == 1
        first = ws.select_bucket(chunks[0].max_rank_tokens)
        if self._prime and AutoTuner.get().is_tuning_mode:
            ws.prime(first, self._weights)
        if not single or chunks[0].local_tokens != hidden_states.shape[0]:
            mask = None

        def gate() -> torch.Tensor:
            return (
                self.gate(hidden_states)
                if hidden_states.shape[0]
                else hidden_states.new_empty(
                    (0, self.problem.local_experts * self.ep_size), dtype=torch.float32
                )
            )

        def routed(
            logits: torch.Tensor | None = None, gate_ready: torch.cuda.Event | None = None
        ) -> torch.Tensor:
            if logits is None:
                logits = gate()
            if single:
                n = chunks[0].local_tokens
                return self._launch(
                    hidden_states[:n],
                    logits[:n],
                    first,
                    mask,
                    allow_fused=n == hidden_states.shape[0],
                    gate_ready=gate_ready,
                )
            if gate_ready is not None:
                gate_ready.wait()
            # The next launch can reuse this same symmetric output allocation.
            result = hidden_states.new_empty(
                (sum(c.local_tokens for c in chunks), hidden_states.shape[1])
            )
            with live_rows.part_of_the_forward():
                for chunk in chunks:
                    sl = slice(chunk.offset, chunk.offset + chunk.local_tokens)
                    bucket = ws.select_bucket(chunk.max_rank_tokens)
                    result[sl].copy_(self._launch(hidden_states[sl], logits[sl], bucket, None))
            return result

        if routed_only or self.shared_experts is None:
            values = routed()
            if values.shape[0] == hidden_states.shape[0]:
                # A single launch returns a view overwritten by the next layer.
                return values.clone() if routed_only and single else values
            result = torch.zeros_like(hidden_states)
            result[: values.shape[0]].copy_(values)
            return result

        def shared() -> torch.Tensor:
            return self.shared_experts(hidden_states, lora_params=lora_params)

        max_rows = max(counts) if counts and len(counts) > 1 else None
        side = se_side.placement(self, max_rows, hidden_states.shape[0])
        if side is se_side.SERIAL or (self.local and self.shared_expert_serial(max_rows)):
            if side is not se_side.SERIAL and self._prestage:
                out, logits, gate_ready = maybe_execute_in_parallel_deferred_join(
                    shared, gate, *self.events, self.aux_stream, disable_on_compile=True
                )
                contribution = routed(logits, gate_ready)
            else:
                contribution, out = routed(), shared()
        else:
            compute_shared = shared
            if side is not None:

                def on_side() -> torch.Tensor:
                    with se_side.side_calls():
                        return shared()

                compute_shared = on_side
            elif self.local and self.shared_corun_pin(max_rows):
                compute_shared = _on_pinned_mxfp8(
                    shared, self.megamoe_launch_bucket(max_rows), self.shared_corun_pin_kernel()
                )
            contribution, out = maybe_execute_in_parallel(
                routed,
                compute_shared,
                *self.events,
                side if side is not None else self.aux_stream,
                disable_on_compile=True,
            )
        out[: contribution.shape[0]].add_(contribution)
        return out
