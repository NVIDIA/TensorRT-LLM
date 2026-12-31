# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import enum
import os
import threading
from contextlib import nullcontext
from dataclasses import replace
from functools import lru_cache
from typing import ClassVar, List, Mapping, Optional, Tuple, Union

import torch
import triton  # type: ignore[import]
from torch._higher_order_ops.effects import _EffectType, _register_effectful_op

import tensorrt_llm.quantization.utils.fp4_utils as fp4_utils
from tensorrt_llm import deep_gemm
from tensorrt_llm._errors import UnsupportedError
from tensorrt_llm._torch.distributed.allreduce_helper import \
    CustomAllReduceHelper
from tensorrt_llm._utils import get_sm_version, is_sm_100f, is_sm_120f
from tensorrt_llm.functional import AllReduceFusionOp, AllReduceStrategy
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.utils import fp8_quantize

from ..autotuner import (AutoTuner, BuildStrategy, ConstraintSpec,
                         DistributedTuningStrategy, DynamicTensorSpec,
                         OptimizationProfile, TunableRunner, TuningConfig,
                         autotune)
from ..cublaslt_utils import IS_CUBLASLT_AVAILABLE
from ..cute_dsl_utils import (IS_CUTLASS_DSL_AVAILABLE,
                              IS_CUTLASS_DSL_RUBIN_AVAILABLE)
from ..flashinfer_utils import IS_FLASHINFER_AVAILABLE, get_env_enable_pdl
from ..modules.low_m_gemm import (LOWM_FP8_MMA_MAX_M, sm103_mhc_build_available,
                                  sm103_router_supported)
from . import mxfp8_cute_pinned_tactics as _mxfp8_cute_pinned
from .fast_custom_op import fast_custom_op
from .mxfp8_gemm import MXFP8_DEFAULT_BACKENDS, MXFP8GemmUnifiedRunner

if IS_FLASHINFER_AVAILABLE:
    from flashinfer import SfLayout
    from flashinfer import autotune as _flashinfer_autotune
    from flashinfer import mm_mxfp8 as _flashinfer_mm_mxfp8
    from flashinfer import mxfp8_quantize as _flashinfer_mxfp8_quantize
    from flashinfer.fp4_quantization import nvfp4_quantize as _flashinfer_nvfp4_quantize

from ..modules.multi_stream_utils import _record_stream, do_multi_stream
from ..modules.swiglu import silu_and_mul_2in_kernel, silu_and_mul_kernel
from ..utils import (ActivationType, deep_gemm_jit_warmup_buckets,
                     fp4_scale_infer_shape,
                     get_last_power_of_2_num_tokens_buckets,
                     get_power_of_2_num_tokens_buckets,
                     is_nvfp4_marlin_supported_sm, is_torch_compiling,
                     last_positive_power_of_2, next_positive_power_of_2)

if IS_CUTLASS_DSL_AVAILABLE:
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
        CuteDSLNVFP4BlackwellRunner, _nvmmh_tactic_space_key)

if IS_CUTLASS_DSL_RUBIN_AVAILABLE:
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import \
        CuteDSLNVFP4RubinLinear

# BufferKind is bound from C++; see cpp/tensorrt_llm/thop/outputTensor.h (torch_ext::BufferKind).
from tensorrt_llm.bindings.internal.thop import BufferKind

IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE = (IS_FLASHINFER_AVAILABLE
                                          and IS_CUTLASS_DSL_AVAILABLE)


# Used to WAR an issue in torch.bmm that it would break the graph when the out is not contiguous.
# disable_grad because torch.bmm rejects out= when grad mode is on and an input requires grad.
@fast_custom_op("trtllm::bmm_out",
                mutates_args=("out", ),
                device_types=None,
                disable_grad=True)
def bmm_out(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    torch.bmm(a, b, out=out)


@bmm_out.register_fake
def _(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    return None


class MoERunner(TunableRunner):
    # avoid overhead of creating a new runner in forward pass
    runner_dict = dict()

    @staticmethod
    def clear_all_workspaces():
        """Release internal GPU workspace buffers from all cached MoE runners.

        Call this to reclaim GPU memory held by the C++ FusedMoeRunner
        instances. Workspaces are re-allocated automatically on the next
        run_moe or run_gemm_profile call.
        """
        for runner in MoERunner.runner_dict.values():
            runner.clear_workspaces()

    tuning_config = TuningConfig(
        dynamic_tensor_specs=(DynamicTensorSpec(
            0, 0, get_last_power_of_2_num_tokens_buckets,
            last_positive_power_of_2), ),
        tune_max_num_tokens=8192,
        distributed_tuning_strategy=DistributedTuningStrategy.PARALLEL,
    )

    def __init__(
        self,
        x_dtype: torch.dtype,
        weight_dtype: torch.dtype,
        output_dtype: torch.dtype,
        top_k: int,
        tp_size: int,
        tp_rank: int,
        ep_size: int,
        ep_rank: int,
        cluster_size: int,
        cluster_rank: int,
        use_deepseek_fp8_block_scale: bool,
        use_w4_group_scaling: bool,
        use_int8_woq_per_channel: bool,
        use_mxfp8_act_scaling: bool,
        min_latency_mode: bool,
        use_fused_finalize: bool,
        activation_type: ActivationType,
        unpadded_hidden_size: Optional[int] = None,
        use_mxfp8_weight_scaling: bool = False,
    ):
        self.x_dtype = x_dtype
        self.weight_dtype = weight_dtype
        self.output_dtype = output_dtype
        self.top_k = top_k
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self.cluster_size = cluster_size
        self.cluster_rank = cluster_rank
        # The best tactic is estimated as if alltoall is disabled
        self.enable_alltoall = False
        self.use_deepseek_fp8_block_scale = use_deepseek_fp8_block_scale
        self.use_w4_group_scaling = use_w4_group_scaling
        self.use_int8_woq_per_channel = use_int8_woq_per_channel
        self.use_mxfp8_act_scaling = use_mxfp8_act_scaling
        self.use_mxfp8_weight_scaling = use_mxfp8_weight_scaling
        self.min_latency_mode = min_latency_mode
        self.use_fused_finalize = use_fused_finalize
        self.activation_type = activation_type
        self.unpadded_hidden_size = unpadded_hidden_size if unpadded_hidden_size is not None else 0

        instance_key = (x_dtype, weight_dtype, output_dtype,
                        use_deepseek_fp8_block_scale, use_w4_group_scaling,
                        use_int8_woq_per_channel, use_mxfp8_act_scaling,
                        use_mxfp8_weight_scaling)

        if instance_key not in MoERunner.runner_dict:
            MoERunner.runner_dict[
                instance_key] = torch.classes.trtllm.FusedMoeRunner(
                    x_dtype, weight_dtype, output_dtype,
                    use_deepseek_fp8_block_scale, use_w4_group_scaling,
                    use_int8_woq_per_channel, use_mxfp8_act_scaling,
                    use_mxfp8_weight_scaling, use_fused_finalize)
        self.fused_moe_runner = MoERunner.runner_dict[instance_key]

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:
        return range(self.fused_moe_runner.get_tactic_num(kwargs["gemm_idx"]))

    def _resolve_fallback_tactic(self, tactic: int, gemm_idx: int) -> int:
        if (tactic == -1 and get_sm_version() == 107
                and self.x_dtype == torch.bfloat16
                and self.weight_dtype == torch.bfloat16):
            # MoeGemmRunner appends the SM80-style grouped-GEMM tactics after
            # the TMA-WS tactics. Its final tactic is a shape-safe fallback on
            # SM107, where the first SM100 TMA-WS tactic can fail to initialize.
            return self.fused_moe_runner.get_tactic_num(gemm_idx) - 1
        return tactic

    def unique_id(self):
        return (
            self.x_dtype,
            self.weight_dtype,
            self.output_dtype,
            self.top_k,
            self.tp_size,
            self.ep_size,
            self.cluster_size,
            self.enable_alltoall,
            self.use_deepseek_fp8_block_scale,
            self.use_w4_group_scaling,
            self.use_int8_woq_per_channel,
            self.use_mxfp8_act_scaling,
            self.min_latency_mode,
            self.use_fused_finalize,
            self.activation_type,
            self.unpadded_hidden_size,
            self.use_mxfp8_weight_scaling,
        )

    def forward(
        self,
        inputs: List[torch.Tensor],
        gemm_idx: int = 0,
        tactic: int = -1,
        do_preparation: bool = False,
    ):
        x, fc1_expert_weights, fc1_expert_biases, fc2_expert_weights, fc2_expert_biases = inputs
        tactic = self._resolve_fallback_tactic(tactic, gemm_idx)
        self.fused_moe_runner.run_gemm_profile(
            x,
            fc1_expert_weights,
            fc1_expert_biases,
            fc2_expert_weights,
            fc2_expert_biases,
            self.top_k,
            self.tp_size,
            self.tp_rank,
            self.ep_size,
            self.ep_rank,
            self.cluster_size,
            self.cluster_rank,
            self.enable_alltoall,
            self.min_latency_mode,
            gemm_idx,
            tactic,
            do_preparation,
            self.activation_type,
            self.unpadded_hidden_size,
        )


@fast_custom_op("trtllm::fused_moe", mutates_args=(), device_types=None)
def fused_moe(
    input: torch.Tensor,
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    fc1_expert_weights: torch.Tensor,
    fc1_expert_biases: Optional[torch.Tensor],
    fc2_expert_weights: torch.Tensor,
    fc2_expert_biases: Optional[torch.Tensor],
    output_dtype: torch.dtype,
    quant_scales: List[torch.Tensor],
    input_sf: Optional[torch.Tensor] = None,
    swizzled_input_sf: bool = True,
    swiglu_alpha: Optional[torch.Tensor] = None,
    swiglu_beta: Optional[torch.Tensor] = None,
    swiglu_limit: Optional[torch.Tensor] = None,
    tp_size: int = 1,
    tp_rank: int = 0,
    ep_size: int = 1,
    ep_rank: int = 0,
    cluster_size: int = 1,
    cluster_rank: int = 0,
    enable_alltoall: bool = False,
    use_deepseek_fp8_block_scale: bool = False,
    use_w4_group_scaling: bool = False,
    use_int8_woq_per_channel: bool = False,
    use_mxfp8_act_scaling: bool = False,
    min_latency_mode: bool = False,
    use_fused_finalize: bool = True,
    tune_max_num_tokens: int = 8192,
    tuner_num_tokens: Optional[int] = None,
    tuner_top_k: Optional[int] = None,
    activation_type: int = int(ActivationType.Swiglu),
    unpadded_hidden_size: Optional[int] = None,
    out_tensor: Optional[torch.Tensor] = None,
    use_dynamic_fc2_scale: bool = False,
    use_mxfp8_weight_scaling: bool = False,
    # Routed-expert LoRA inputs (all optional; presence of fc1_lora_ranks activates LoRA).
    # Each *_ranks   : CPU int32  [num_seqs]
    # Each *_weights : CPU int64  [num_seqs, 3], holding (A_ptr, B_ptr, DoRA_ptr); DoRA unused.
    fc1_lora_ranks: Optional[torch.Tensor] = None,
    fc1_lora_weight_ptrs: Optional[torch.Tensor] = None,
    fc2_lora_ranks: Optional[torch.Tensor] = None,
    fc2_lora_weight_ptrs: Optional[torch.Tensor] = None,
    gated_lora_ranks: Optional[torch.Tensor] = None,
    gated_lora_weight_ptrs: Optional[torch.Tensor] = None,
    host_request_types: Optional[torch.Tensor] = None,
    host_context_lengths: Optional[torch.Tensor] = None,
    lora_max_low_rank: int = 0,
    lora_dtype: Optional[torch.dtype] = None,
    # Slot-indexed CUDA-graph LoRA inputs (mutually exclusive with the per-request
    # tensors above). When fc1_slot_lora_ranks is provided, the per-token expansion
    # is performed inside the op via token_to_slot indexed into the slot tables.
    fc1_slot_lora_ranks: Optional[torch.Tensor] = None,
    fc1_slot_lora_weight_ptrs: Optional[torch.Tensor] = None,
    fc2_slot_lora_ranks: Optional[torch.Tensor] = None,
    fc2_slot_lora_weight_ptrs: Optional[torch.Tensor] = None,
    gated_slot_lora_ranks: Optional[torch.Tensor] = None,
    gated_slot_lora_weight_ptrs: Optional[torch.Tensor] = None,
    token_to_slot: Optional[torch.Tensor] = None,
    swiglu_clamp_after_silu: bool = False,
) -> List[torch.Tensor]:
    tuner = AutoTuner.get()
    # Only the non-alltoall case is considered for profiling in the warmup phase.
    # Therefore, to get the correct tactics during the actual inference, the inputs to the tuner should be the same as when not using alltoall.
    if enable_alltoall:
        assert tuner_num_tokens is not None
        assert tuner_top_k is not None
        tuner_input = input[:tuner_num_tokens]
    else:
        assert tuner_num_tokens is None
        assert tuner_top_k is None
        tuner_input = input
        tuner_top_k = token_selected_experts.size(1)

    # allocate workspace for profiling
    moe_runner = MoERunner(
        x_dtype=input.dtype,
        weight_dtype=fc1_expert_weights.dtype,
        output_dtype=output_dtype,
        top_k=tuner_top_k,
        tp_size=tp_size,
        tp_rank=tp_rank,
        ep_size=ep_size,
        ep_rank=ep_rank,
        cluster_size=cluster_size,
        cluster_rank=cluster_rank,
        use_deepseek_fp8_block_scale=use_deepseek_fp8_block_scale,
        use_w4_group_scaling=use_w4_group_scaling,
        use_int8_woq_per_channel=use_int8_woq_per_channel,
        use_mxfp8_act_scaling=use_mxfp8_act_scaling,
        min_latency_mode=min_latency_mode,
        use_fused_finalize=use_fused_finalize,
        activation_type=activation_type,
        unpadded_hidden_size=unpadded_hidden_size,
        use_mxfp8_weight_scaling=use_mxfp8_weight_scaling,
    )

    MoERunner.tuning_config.tune_max_num_tokens = tune_max_num_tokens

    _, gemm_tactic_1 = tuner.choose_one(
        "trtllm::fused_moe::gemm1",
        [moe_runner],
        MoERunner.tuning_config,
        [
            tuner_input, fc1_expert_weights, fc1_expert_biases,
            fc2_expert_weights, fc2_expert_biases
        ],
        gemm_idx=1,
    )

    _, gemm_tactic_2 = tuner.choose_one(
        "trtllm::fused_moe::gemm2",
        [moe_runner],
        MoERunner.tuning_config,
        [
            tuner_input, fc1_expert_weights, fc1_expert_biases,
            fc2_expert_weights, fc2_expert_biases
        ],
        gemm_idx=2,
    )

    gemm_tactic_1 = moe_runner._resolve_fallback_tactic(gemm_tactic_1, 1)
    gemm_tactic_2 = moe_runner._resolve_fallback_tactic(gemm_tactic_2, 2)

    lora_active = (fc1_lora_ranks is not None) or (fc1_slot_lora_ranks
                                                   is not None)
    if min_latency_mode and lora_active:
        # Mirror the C++ rejection so the error surfaces before the kernel allocates anything.
        raise RuntimeError(
            "MoE LoRA is not supported in min-latency mode. Disable min_latency_mode or pass no LoRA tensors."
        )
    if min_latency_mode and out_tensor is not None:
        # The min-latency path returns its outputs, so writing them into
        # out_tensor would make the op return an alias of an input.
        raise RuntimeError(
            "fused_moe: out_tensor is not supported with min_latency_mode.")
    if (fc1_lora_ranks is not None) and (fc1_slot_lora_ranks is not None):
        raise RuntimeError(
            "MoE LoRA: per-request and slot-indexed input schemas are mutually exclusive. "
            "Provide either (fc1_lora_ranks, ...) or (fc1_slot_lora_ranks, ..., token_to_slot), not both."
        )
    run_moe = moe_runner.fused_moe_runner.run_moe_min_latency if min_latency_mode else moe_runner.fused_moe_runner.run_moe
    # Both run_moe overloads share this positional prefix. The TorchBind schemas
    # do not honor C++ default arguments, so every positional must be supplied.
    run_moe_args = [
        input, token_selected_experts, token_final_scales, fc1_expert_weights,
        fc1_expert_biases, fc2_expert_weights, fc2_expert_biases, quant_scales,
        input_sf, swizzled_input_sf, swiglu_alpha, swiglu_beta, swiglu_limit,
        tp_size, tp_rank, ep_size, ep_rank, cluster_size,
        cluster_rank, enable_alltoall, min_latency_mode,
        [gemm_tactic_1, gemm_tactic_2
         ], activation_type, unpadded_hidden_size, tuner_num_tokens, out_tensor
    ]
    if not min_latency_mode:
        # run_moe takes use_dynamic_fc2_scale plus the eager (per-request) and
        # CUDA-graph (slot-indexed) LoRA tensor families; run_moe_min_latency
        # stops at out_tensor.
        run_moe_args += [
            use_dynamic_fc2_scale, fc1_lora_ranks, fc1_lora_weight_ptrs,
            fc2_lora_ranks, fc2_lora_weight_ptrs, gated_lora_ranks,
            gated_lora_weight_ptrs, host_request_types, host_context_lengths,
            lora_max_low_rank, lora_dtype, fc1_slot_lora_ranks,
            fc1_slot_lora_weight_ptrs, fc2_slot_lora_ranks,
            fc2_slot_lora_weight_ptrs, gated_slot_lora_ranks,
            gated_slot_lora_weight_ptrs, token_to_slot
        ]
    run_moe_args.append(swiglu_clamp_after_silu)
    try:
        output = run_moe(*run_moe_args)
    except RuntimeError as e:
        error_msg = str(e)
        if "DeepGEMM only supports Hopper" in error_msg:
            raise UnsupportedError(
                f"{error_msg}"
                "Note: This is the Cutlass backend with DeepGemm JIT path. "
                "For Blackwell (SM100+) support, please use the DEEPGEMM backend instead."
            ) from e
        raise

    # When out_tensor is provided, the result is written in-place to out_tensor.
    # The schema declares no output that aliases an input, so return an empty
    # list rather than out_tensor itself.
    # Callers should use out_tensor directly when they provide it.
    if out_tensor is not None:
        return []

    return output if min_latency_mode else [output]


@torch.library.register_fake("trtllm::fused_moe")
def _(input: torch.Tensor,
      token_selected_experts: torch.Tensor,
      token_final_scales: torch.Tensor,
      fc1_expert_weights: torch.Tensor,
      fc1_expert_biases: Optional[torch.Tensor],
      fc2_expert_weights: torch.Tensor,
      fc2_expert_biases: Optional[torch.Tensor],
      output_dtype: torch.dtype,
      quant_scales: List[torch.Tensor],
      input_sf: Optional[torch.Tensor] = None,
      swizzled_input_sf: bool = True,
      swiglu_alpha: Optional[torch.Tensor] = None,
      swiglu_beta: Optional[torch.Tensor] = None,
      swiglu_limit: Optional[torch.Tensor] = None,
      tp_size: int = 1,
      tp_rank: int = 0,
      ep_size: int = 1,
      ep_rank: int = 0,
      cluster_size: int = 1,
      cluster_rank: int = 0,
      enable_alltoall: bool = False,
      use_deepseek_fp8_block_scale: bool = False,
      use_w4_group_scaling: bool = False,
      use_int8_woq_per_channel: bool = False,
      use_mxfp8_act_scaling: bool = False,
      min_latency_mode: bool = False,
      use_fused_finalize: bool = True,
      tune_max_num_tokens: int = 8192,
      tuner_num_tokens: Optional[int] = None,
      tuner_top_k: Optional[int] = None,
      activation_type: ActivationType = ActivationType.Swiglu,
      unpadded_hidden_size: Optional[int] = None,
      out_tensor: Optional[torch.Tensor] = None,
      use_dynamic_fc2_scale: bool = False,
      use_mxfp8_weight_scaling: bool = False,
      fc1_lora_ranks: Optional[torch.Tensor] = None,
      fc1_lora_weight_ptrs: Optional[torch.Tensor] = None,
      fc2_lora_ranks: Optional[torch.Tensor] = None,
      fc2_lora_weight_ptrs: Optional[torch.Tensor] = None,
      gated_lora_ranks: Optional[torch.Tensor] = None,
      gated_lora_weight_ptrs: Optional[torch.Tensor] = None,
      host_request_types: Optional[torch.Tensor] = None,
      host_context_lengths: Optional[torch.Tensor] = None,
      lora_max_low_rank: int = 0,
      lora_dtype: Optional[torch.dtype] = None,
      fc1_slot_lora_ranks: Optional[torch.Tensor] = None,
      fc1_slot_lora_weight_ptrs: Optional[torch.Tensor] = None,
      fc2_slot_lora_ranks: Optional[torch.Tensor] = None,
      fc2_slot_lora_weight_ptrs: Optional[torch.Tensor] = None,
      gated_slot_lora_ranks: Optional[torch.Tensor] = None,
      gated_slot_lora_weight_ptrs: Optional[torch.Tensor] = None,
      token_to_slot: Optional[torch.Tensor] = None,
      swiglu_clamp_after_silu: bool = False):
    if out_tensor is not None:
        if min_latency_mode:
            raise RuntimeError(
                "fused_moe: out_tensor is not supported with min_latency_mode.")
        return []
    seq_len = input.shape[0]
    if use_int8_woq_per_channel:
        # Note: The weight shape for INT8 weight only quantization is different, i.e.,
        # fc2_expert_weights: [num_experts, inter_size, hidden_size]
        hidden_size = fc2_expert_weights.shape[2]
    else:
        hidden_size = fc2_expert_weights.shape[1]

    if min_latency_mode:
        num_experts_on_rank = fc2_expert_weights.shape[0]
        output_shape = [seq_len * num_experts_on_rank, hidden_size]
        experts_to_token_score_shape = [num_experts_on_rank, seq_len]
        active_expert_global_ids_shape = [num_experts_on_rank]
        return [
            input.new_empty(output_shape, dtype=output_dtype),
            input.new_empty([1], dtype=torch.int32),
            input.new_empty(experts_to_token_score_shape, dtype=torch.float32),
            input.new_empty(active_expert_global_ids_shape, dtype=torch.int32),
        ]
    else:
        return [input.new_empty([seq_len, hidden_size], dtype=output_dtype)]


class FP8RowwiseGemmRunner(TunableRunner):
    runner_dict = dict()
    tuning_config = TuningConfig(
        dynamic_tensor_specs=(DynamicTensorSpec(
            0, 0, get_last_power_of_2_num_tokens_buckets,
            last_positive_power_of_2), ),
        constraint_specs=(
            ConstraintSpec(2, 0, lambda shapes: shapes[0][0]),
            ConstraintSpec(3, 0, lambda shapes: shapes[1][0]),
        ))

    def __init__(
        self,
        output_buffer_kind: int,
        output_dtype: torch.dtype,
        group: Optional[List[int]] = None,
    ):
        self.output_buffer_kind = int(output_buffer_kind)
        self.output_dtype = output_dtype
        self.group = group
        instance_key = (output_dtype, )
        if instance_key not in FP8RowwiseGemmRunner.runner_dict:
            FP8RowwiseGemmRunner.runner_dict[
                instance_key] = torch.classes.trtllm.FP8RowwiseGemmRunner(
                    output_dtype)
        self.fp8_rowwise_gemm_runner = FP8RowwiseGemmRunner.runner_dict[
            instance_key]

    def unique_id(self):
        return (
            self.output_buffer_kind,
            self.output_dtype,
            tuple(self.group) if self.group is not None else None,
        )

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:
        return list(range(self.fp8_rowwise_gemm_runner.get_num_configs()))

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: int = -1,
    ) -> torch.Tensor:
        mat1, mat2, mat1_scale, mat2_scale = inputs
        return self.fp8_rowwise_gemm_runner.run_gemm(
            mat1,
            mat2,
            mat1_scale,
            mat2_scale,
            self.output_buffer_kind,
            tactic,
            self.group,
        )


@fast_custom_op("trtllm::fp8_rowwise_gemm", mutates_args=(), device_types=None)
def fp8_rowwise_gemm(
    act: torch.Tensor,
    weight: torch.Tensor,
    act_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    output_dtype: torch.dtype,
    output_buffer_kind: int = int(BufferKind.DEFAULT),
    group: Optional[List[int]] = None,
) -> torch.Tensor:

    tuner = AutoTuner.get()

    # allocate workspace for profiling
    fp8_rowwise_gemm_runner = FP8RowwiseGemmRunner(output_buffer_kind,
                                                   output_dtype,
                                                   group=group)

    _, best_tactic = tuner.choose_one(
        "trtllm::fp8_rowwise_gemm::gemm",
        [fp8_rowwise_gemm_runner],
        FP8RowwiseGemmRunner.tuning_config,
        [act, weight, act_scale, weight_scale],
    )

    return fp8_rowwise_gemm_runner(
        inputs=[act, weight, act_scale, weight_scale], tactic=best_tactic)


@fp8_rowwise_gemm.register_fake
def _(
    act: torch.Tensor,
    weight: torch.Tensor,
    act_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    output_dtype: torch.dtype,
    output_buffer_kind: int = int(BufferKind.DEFAULT),
    group: Optional[List[int]] = None,
) -> torch.Tensor:
    return act.new_empty((act.size(0), weight.size(0)), dtype=output_dtype)


_MXFP8_AUTOTUNED_OP = "trtllm::mxfp8_mxfp8_gemm_autotuned::gemm"
_MXFP8_QUANTIZE_AUTOTUNED_OP = "trtllm::mxfp8_quantize_autotuned::quantize"
_MXFP8_GEMM_AUTOTUNED_OP = "trtllm::mxfp8_gemm_autotuned::gemm_v3"


def _map_to_mxfp8_large_m_bucket(num_tokens: int) -> int:
    """Map known large-M bands to stable native autotuning profiles."""
    for (lower_bound,
         upper_bound), bucket in zip(MXFP8GemmRunner._LARGE_M_BANDS,
                                     MXFP8GemmRunner._LARGE_M_BUCKETS):
        if lower_bound <= num_tokens <= upper_bound:
            return bucket
    return num_tokens


def _get_mxfp8_large_m_tuning_buckets(max_num_tokens: int) -> tuple[int, ...]:
    """Return large-M profiles reachable by the configured token limit, and every
    row count registered with ``MXFP8GemmRunner.tune_exact_rows``."""
    mapped_max = _map_to_mxfp8_large_m_bucket(max_num_tokens)
    return tuple(bucket for bucket in MXFP8GemmRunner._LARGE_M_BUCKETS
                 if bucket <= mapped_max) + tuple(
                     sorted(MXFP8GemmRunner._EXACT_ROWS))


def _mxfp8_scale_infer_shape(input_shapes: List[List[int]]) -> int:
    """Infer the swizzled MXFP8 activation-scale storage size."""
    _, scale_shape = fp4_utils.get_fp4_shape(input_shapes[0], sf_vec_size=32)
    return scale_shape


class MXFP8GemmRunner(TunableRunner):
    """Autotunable native MXFP8 GEMM runner with a serving tactic cache.

    Args:
        output_dtype: Output element type. Supported types are FP16, BF16, and
            FP32.
    """

    # The 8K-input workload produces one-, two-, and three/four-request
    # context batches in these bands; their endpoints are validated on SM100
    # and SM103.
    _LARGE_M_BUCKETS = (8192, 16384, 32768)
    _LARGE_M_BANDS = ((6553, 8192), (13106, 16384), (19659, 32768))
    # Exact row counts (CUDA-graph row buckets) profiled in every tuning pass: the
    # serving cache keys rows below the bands exactly.
    _EXACT_ROWS: ClassVar[set] = set()
    # (runner id, N, K) whose exact row counts were looked up in this process.
    _EXACT_ROWS_TUNED: ClassVar[set] = set()

    runner_dict = dict()
    tuning_config = TuningConfig(dynamic_tensor_specs=(DynamicTensorSpec(
        0, 0, _get_mxfp8_large_m_tuning_buckets,
        _map_to_mxfp8_large_m_bucket), ),
                                 constraint_specs=(ConstraintSpec(
                                     1, 0, _mxfp8_scale_infer_shape), ),
                                 use_cuda_graph=False)

    def __init__(self, output_dtype: torch.dtype) -> None:
        self.output_dtype = output_dtype
        self.sm_version = get_sm_version()
        instance_key = (output_dtype, self.sm_version)
        if instance_key not in MXFP8GemmRunner.runner_dict:
            MXFP8GemmRunner.runner_dict[
                instance_key] = torch.classes.trtllm.MXFP8GemmRunner(
                    output_dtype)
        self.mxfp8_gemm_runner = MXFP8GemmRunner.runner_dict[instance_key]

    def unique_id(self) -> tuple[torch.dtype, int]:
        """Return the native tactic-cache identity for this runner."""
        return (self.output_dtype, self.sm_version)

    @classmethod
    def tune_exact_rows(cls, rows) -> None:
        """Profile these row counts below the large-M bands in every later tuning pass."""
        new = {int(row)
               for row in rows
               if 0 < row < cls._LARGE_M_BANDS[0][0]} - cls._EXACT_ROWS
        if new:
            cls._EXACT_ROWS.update(new)
            cls._EXACT_ROWS_TUNED.clear()

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:
        """Return the generic fallback followed by every compiled tactic."""
        return [-1, *range(self.mxfp8_gemm_runner.get_num_configs())]

    def tactic_name(self, tactic: int) -> Optional[str]:
        """The CUTLASS config of a native tactic; "fallback" for -1."""
        if tactic == -1:
            return "fallback"
        return self.mxfp8_gemm_runner.get_config_name(int(tactic))

    @classmethod
    def sync_all_tactic_caches(cls, tuner: AutoTuner) -> None:
        """Register every profiled MXFP8 tactic in the native serving cache."""
        cache = tuner.profiling_cache.get_specific_custom_op(
            _MXFP8_AUTOTUNED_OP)
        runners = {str(key): runner for key, runner in cls.runner_dict.items()}
        for cache_key, (_runner_id, tactic, _min_time) in cache.items():
            _, cached_runner_name, cached_unique_id, profile = cache_key
            if cached_runner_name != cls.__name__:
                continue
            native_runner = runners.get(cached_unique_id)
            if native_runner is None:
                continue
            m, k = profile[0]
            n, weight_k = profile[2]
            if k != weight_k:
                raise ValueError(
                    f"MXFP8 autotuner cache has mismatched K dimensions: "
                    f"activation K={k}, weight K={weight_k}")
            native_runner.register_tactic(m, n, k, tactic)

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: int = -1,
    ) -> torch.Tensor:
        act, act_scale, weight, weight_scale, global_scale = inputs
        return self.mxfp8_gemm_runner.run_gemm(
            act,
            act_scale,
            weight,
            weight_scale,
            global_scale,
            tactic,
        )


@torch.library.custom_op("trtllm::mxfp8_mxfp8_gemm_autotuned", mutates_args=())
def mxfp8_mxfp8_gemm_autotuned(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    global_scale: torch.Tensor,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Run an autotuned native MXFP8-by-MXFP8 matrix multiplication.

    Args:
        act: Row-major MXFP8 activation tensor with shape ``[M, K]``.
        act_scale: Swizzled UE8M0 activation scales.
        weight: MXFP8 weight tensor with logical shape ``[N, K]`` and the
            column-major storage expected by CUTLASS.
        weight_scale: Swizzled UE8M0 weight scales.
        global_scale: FP32 scalar tensor applied by the GEMM epilogue.
        output_dtype: Output element type. Supported types are FP16, BF16, and
            FP32.

    Returns:
        Output tensor with shape ``[M, N]`` and dtype ``output_dtype``.
    """
    tuner = AutoTuner.get()
    runner = MXFP8GemmRunner(output_dtype)
    inputs = [act, act_scale, weight, weight_scale, global_scale]
    if tuner.is_tuning_mode:
        _tune_mxfp8_exact_rows(tuner, runner, inputs)
    _, best_tactic = tuner.choose_one(
        _MXFP8_AUTOTUNED_OP,
        [runner],
        MXFP8GemmRunner.tuning_config,
        inputs,
    )
    return runner(inputs=inputs, tactic=best_tactic)


def _tune_mxfp8_exact_rows(tuner: AutoTuner, runner: MXFP8GemmRunner,
                           inputs: List[torch.Tensor]) -> None:
    """Profile every registered exact row count for this GEMM shape.

    ``choose_one`` profiles no bucket when the call's own row count is cached
    (a loaded cache file), so each row count is also looked up as a call's own.
    """
    act, act_scale, weight, weight_scale, global_scale = inputs
    key = (runner.unique_id(), weight.shape[0], act.shape[1])
    if key in MXFP8GemmRunner._EXACT_ROWS_TUNED:
        return
    for rows in sorted(MXFP8GemmRunner._EXACT_ROWS):
        probe = [
            act.new_empty((rows, act.shape[1])),
            act_scale.new_empty(_mxfp8_scale_infer_shape([[rows,
                                                           act.shape[1]]])),
            weight, weight_scale, global_scale
        ]
        tuner.choose_one(_MXFP8_AUTOTUNED_OP, [runner],
                         MXFP8GemmRunner.tuning_config, probe)
    MXFP8GemmRunner._EXACT_ROWS_TUNED.add(key)


@mxfp8_mxfp8_gemm_autotuned.register_fake
def _(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    global_scale: torch.Tensor,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    return act.new_empty((act.size(0), weight.size(0)), dtype=output_dtype)


class MXFP8QuantizeRunner(TunableRunner):
    """Profile the native and FlashInfer CuTeDSL MXFP8 activation quantizers."""

    TRTLLM = -1  # -1 is the AutoTuner fallback tactic.
    CUTE_DSL = 0

    tuning_config = TuningConfig(dynamic_tensor_specs=(DynamicTensorSpec(
        0, 0, get_power_of_2_num_tokens_buckets, next_positive_power_of_2), ))

    def __init__(self, input_dtype: torch.dtype) -> None:
        self.input_dtype = input_dtype

    def unique_id(self) -> Tuple[torch.dtype]:
        return (self.input_dtype, )

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:
        return [self.TRTLLM, self.CUTE_DSL]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: int = TRTLLM,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        activation = inputs[0]
        if tactic == self.CUTE_DSL:
            return _flashinfer_mxfp8_quantize(
                activation,
                is_sf_swizzled_layout=True,
                alignment=32,
                enable_pdl=None,
                backend="cute-dsl",
            )
        return torch.ops.trtllm.mxfp8_quantize(activation, True)


class FlashInferMXFP8GemmRunner(TunableRunner):
    """Profile the FlashInfer CUTLASS and CuTeDSL MXFP8 GEMMs."""

    CUTLASS = -1  # -1 is the AutoTuner fallback tactic.
    CUTE_DSL = 0

    tuning_config = TuningConfig(
        dynamic_tensor_specs=(DynamicTensorSpec(
            0, 0, get_power_of_2_num_tokens_buckets,
            next_positive_power_of_2), ),
        constraint_specs=(ConstraintSpec(1, 0, _mxfp8_scale_infer_shape), ),
    )

    def __init__(self, output_dtype: torch.dtype) -> None:
        self.output_dtype = output_dtype

    def unique_id(self) -> Tuple[torch.dtype]:
        return (self.output_dtype, )

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:
        return [self.CUTLASS, self.CUTE_DSL]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: int = CUTLASS,
    ) -> torch.Tensor:
        act, act_scale, weight, weight_scale = inputs
        if tactic == self.CUTLASS:
            backend = "cutlass"
            context = nullcontext()
        else:
            # Above 32 rows on SM107, for a model that opts in: the pinned tuned tactic (bitwise the
            # heuristic's output, faster); see mxfp8_cute_pinned_tactics. Otherwise, or with no entry:
            # FlashInfer's heuristic config.
            pinned = _mxfp8_cute_pinned.run(act, act_scale, weight,
                                            weight_scale, self.output_dtype)
            if pinned is not None:
                return pinned
            # Skip FlashInfer's CuTeDSL config sweep; use its heuristic config.
            backend = "cute-dsl"
            context = _flashinfer_autotune(tune_mode=False,
                                           skip_ops="mxfp8_gemm")
        with context:
            return _flashinfer_mm_mxfp8(
                act,
                weight.t(),
                act_scale,
                weight_scale,
                out_dtype=self.output_dtype,
                use_8x4_sf_layout=False,
                backend=backend,
            )


def _choose_mxfp8_tactic(custom_op: str,
                         runner: Union[MXFP8GemmUnifiedRunner,
                                       MXFP8QuantizeRunner],
                         inputs: List[torch.Tensor],
                         tune: Optional[bool] = None):
    """Pick this token bucket's tactic; ``tune`` profiles on a cache miss (None: inside
    ``flashinfer_mxfp8_autotune``)."""
    if tune is None:
        from ..modules.linear import _FLASHINFER_MXFP8_AUTOTUNE_ACTIVE
        tune = _FLASHINFER_MXFP8_AUTOTUNE_ACTIVE.get()
    # One tuning context per call of the op: its start and end log at debug level.
    with autotune(tune_mode=tune, skip_dynamic_tuning_buckets=True, quiet=True):
        _, tactic = AutoTuner.get().choose_one(custom_op, [runner],
                                               runner.tuning_config, inputs)
    return tactic


def mxfp8_gemm_autotuned(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    output_dtype: torch.dtype,
    allowed_backends: Tuple[str, ...] = MXFP8_DEFAULT_BACKENDS,
    tune: Optional[bool] = None,
) -> torch.Tensor:
    """The GEMM half of mxfp8_quantize_gemm_autotuned for an activation already in MXFP8.

    Same runner, op key and tuning-cache entries as the decode-graph MXFP8 GEMM: one concrete
    tactic per token bucket among ``allowed_backends``.
    """
    inputs = [act, act_scale, weight, weight_scale]
    runner = MXFP8GemmUnifiedRunner(output_dtype, allowed_backends)
    return runner(inputs,
                  tactic=_choose_mxfp8_tactic(_MXFP8_GEMM_AUTOTUNED_OP, runner,
                                              inputs, tune))


def mxfp8_quantize_autotuned(
        input: torch.Tensor,
        tune: Optional[bool] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """The quantize half of ``mxfp8_quantize_gemm_autotuned``: MXFP8 activation and scales,
    on this token bucket's tuned quantize backend."""
    quantize_runner = MXFP8QuantizeRunner(input.dtype)
    quantize_inputs = [input]
    return quantize_runner(quantize_inputs,
                           tactic=_choose_mxfp8_tactic(
                               _MXFP8_QUANTIZE_AUTOTUNED_OP, quantize_runner,
                               quantize_inputs, tune))


def mxfp8_quantize_gemm_autotuned(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    output_dtype: torch.dtype,
    allowed_backends: Tuple[str, ...] = MXFP8_DEFAULT_BACKENDS,
    quantized: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    tune: Optional[bool] = None,
) -> torch.Tensor:
    """MXFP8 quantize + GEMM with each stage's tuned backend for this bucket.

    ``quantized`` (the activation and swizzled scales of ``input``) skips the quantize stage.
    """
    act, act_scale = (quantized if quantized is not None else
                      mxfp8_quantize_autotuned(input, tune))
    return mxfp8_gemm_autotuned(act, act_scale, weight, weight_scale,
                                output_dtype, allowed_backends, tune)


def flashinfer_mxfp8_gemm_cute_dsl(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    output_dtype: torch.dtype,
    sweep_configs: bool,
) -> torch.Tensor:
    """FlashInfer's CuTeDSL MXFP8 GEMM for an activation its producer already quantized.

    Unlike ``mxfp8_quantize_gemm_autotuned``, the backend is fixed rather than
    chosen per token bucket: the AutoTuner profiles with the weight L2-resident,
    where CUTLASS can edge out CuTeDSL, while a decode step streams it cold.

    ``sweep_configs`` runs FlashInfer's own CuTeDSL config sweep: it profiles
    the configs for this shape while ``flashinfer_mxfp8_autotune`` is active
    (the warmup tuning pass) and replays the cached best one afterwards;
    without it the heuristic config runs.
    """
    if sweep_configs:
        from ..modules.linear import flashinfer_mxfp8_autotune_active
        context = _flashinfer_autotune(
            tune_mode=flashinfer_mxfp8_autotune_active())
    else:
        context = _flashinfer_autotune(tune_mode=False, skip_ops="mxfp8_gemm")
    with context:
        return _flashinfer_mm_mxfp8(
            act,
            weight.t(),
            act_scale,
            weight_scale,
            out_dtype=output_dtype,
            use_8x4_sf_layout=False,
            backend="cute-dsl",
        )


class FP4GemmRunner(TunableRunner):
    runner_dict = dict()
    tuning_config = TuningConfig(dynamic_tensor_specs=(DynamicTensorSpec(
        0, 0, get_last_power_of_2_num_tokens_buckets,
        last_positive_power_of_2), ),
                                 constraint_specs=(ConstraintSpec(
                                     2, 0, fp4_scale_infer_shape), ))

    def __init__(
        self,
        fp4_gemm_type: fp4_utils.FP4GemmType,
        output_buffer_kind: int,
        output_dtype: torch.dtype,
        group: Optional[List[int]] = None,
    ):
        self.fp4_gemm_type = fp4_gemm_type
        self.output_dtype = output_dtype
        self.output_buffer_kind = int(output_buffer_kind)
        self.group = group
        instance_key = (output_dtype, int(fp4_gemm_type))
        if instance_key not in FP4GemmRunner.runner_dict:
            FP4GemmRunner.runner_dict[
                instance_key] = torch.classes.trtllm.FP4GemmRunner(
                    output_dtype, int(fp4_gemm_type))
        self.fp4_gemm_runner = FP4GemmRunner.runner_dict[instance_key]

    def unique_id(self):
        return (
            self.output_buffer_kind,
            self.output_dtype,
        )

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:
        return list(range(self.fp4_gemm_runner.get_num_configs()))

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: int = -1,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        mat1, mat2, mat1_scale, mat2_scale, global_scale = inputs
        out = self.fp4_gemm_runner.run_gemm(
            mat1,
            mat2,
            mat1_scale,
            mat2_scale,
            global_scale,
            self.output_buffer_kind,
            tactic,
            self.group,
            bias,
        )
        return out


class CublasLtFP4GemmRunner(TunableRunner):
    """CublasLt-based FP4 GEMM runner with auto-tuning support.

    Uses cuBLASLt's heuristic to discover and tune across multiple algorithms.
    """
    runner_dict = dict()
    tuning_config = TuningConfig(dynamic_tensor_specs=(DynamicTensorSpec(
        0, 0, get_last_power_of_2_num_tokens_buckets,
        last_positive_power_of_2), ),
                                 constraint_specs=(ConstraintSpec(
                                     2, 0, fp4_scale_infer_shape), ))

    def __init__(
        self,
        output_buffer_kind: int,
        output_dtype: torch.dtype,
        group: Optional[List[int]] = None,
    ):
        self.output_dtype = output_dtype
        self.output_buffer_kind = int(output_buffer_kind)
        self.group = group
        instance_key = (output_dtype, )

        if instance_key not in CublasLtFP4GemmRunner.runner_dict:
            CublasLtFP4GemmRunner.runner_dict[
                instance_key] = torch.classes.trtllm.CublasLtFP4GemmRunner(
                    output_dtype)

        self.cublaslt_runner = CublasLtFP4GemmRunner.runner_dict[instance_key]

    def unique_id(self):
        return (
            self.output_buffer_kind,
            self.output_dtype,
        )

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:
        """Get all valid tactics (algorithms) from cuBLASLt heuristic."""
        mat1, mat2, mat1_scale, mat2_scale, alpha = inputs
        # Pass actual scale tensors to avoid creating dummy tensors in C++
        num_algos = self.cublaslt_runner.get_num_heuristic_algos(
            mat1, mat2, mat1_scale, mat2_scale)
        return list(range(num_algos))

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: int = -1,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        mat1, mat2, mat1_scale, mat2_scale, alpha = inputs
        result = self.cublaslt_runner.run_gemm(
            mat1,
            mat2,
            mat1_scale,
            mat2_scale,
            alpha,
            self.output_buffer_kind,
            tactic,
            self.group,
            bias,
        )
        return result


class CudaCoreNVFP4Runner(TunableRunner):
    """
    CUDA Core-based NVFP4 GEMM runner.

    This runner is available on:
    - SM >= 100 (Blackwell)
    - M <= 8 (small batch size limitation from kernel template)
    """

    # Shared tuning config (no tactics needed, single implementation)
    tuning_config = TuningConfig()

    # Minimum supported architecture: SM100 (Blackwell)
    MIN_SM_VERSION = 100
    # Maximum M dimension (from cudaCoreGemmTemplateMaxM in C++ kernel)
    MAX_M_DIMENSION = 8

    def __init__(self,
                 output_buffer_kind: int,
                 output_dtype: torch.dtype,
                 group: Optional[List[int]] = None):
        super().__init__()
        self.output_buffer_kind = int(output_buffer_kind)
        self.output_dtype = output_dtype
        self.group = group

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:
        """Return [0] if architecture and shape requirements are met, otherwise []."""
        # Check architecture support at runtime
        if torch.cuda.is_available():
            capability = torch.cuda.get_device_capability(
                torch.device('cuda:0'))
            sm_version = capability[0] * 10 + capability[1]
            if sm_version < self.MIN_SM_VERSION:
                return []
        else:
            return []

        # Check M dimension limitation (kernel template constraint)
        act_fp4, weight, act_sf, weight_scale, alpha = inputs
        m = act_fp4.shape[0]
        if m > self.MAX_M_DIMENSION:
            return []

        # Single tactic (no config variations)
        return [0]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: int = -1,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        act_fp4, weight, act_sf, weight_scale, alpha = inputs

        # Unswizzle the activation scale factors
        # act_sf is swizzled, need to reverse it for cuda_core_nvfp4_gemm
        m = act_fp4.shape[0]
        act_sf_unswizzled = torch.ops.trtllm.block_scale_interleave_reverse(
            act_sf.view((m + 128 - 1) // 128 * 128, -1))

        result = torch.ops.trtllm.cuda_core_nvfp4_gemm(
            act_fp4,
            weight,
            scale_a=act_sf_unswizzled,
            scale_b=weight_scale,
            alpha=alpha,
            bias=bias,
            out_dtype=self.output_dtype,
            output_buffer_kind=self.output_buffer_kind,
            group=self.group,
        )
        return result


class MarlinNVFP4Runner(TunableRunner):
    """Marlin-based NVFP4 GEMM for SM89 (Ada, e.g. L40S) and SM90 (Hopper).

    Weights are eagerly repacked to Marlin tiled format during
    ``get_valid_tactics`` (before CUDA graph capture) so that ``forward()`` does
    not allocate any memory.
    """

    tuning_config = TuningConfig()  # single tactic, no tuning

    NVFP4_SCALE_VECTOR_SIZE = 16

    def __init__(self, output_buffer_kind: int, output_dtype: torch.dtype):
        super().__init__()
        self.output_buffer_kind = int(output_buffer_kind)
        self.output_dtype = output_dtype

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:
        if not torch.cuda.is_available():
            return []
        if not is_nvfp4_marlin_supported_sm():
            return []

        # Eagerly prepare Marlin weights so that forward() never allocates
        # memory (safe for CUDA graph capture).
        _, weight, _, weight_scale, _ = inputs
        self._prepare_marlin_weights(weight, weight_scale)

        return [0]

    @classmethod
    def _prepare_marlin_weights(
        cls, weight: torch.Tensor, weight_scale: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        """Convert raw NVFP4 weights + scales to Marlin format."""
        from tensorrt_llm.math_utils import pad_up
        from tensorrt_llm.quantization.utils import marlin_utils

        assert torch.iinfo(weight.dtype).bits == 8
        # weight: [N, K/2] FP4 packed as int8/uint8; view as int32 repacks to
        # the int32-based Marlin tiled layout.
        size_n = weight.shape[0]
        size_k = weight.shape[1] * 2

        qweight_int32 = weight.view(torch.int32)
        qweight_int32 = qweight_int32.T.contiguous()
        perm = torch.empty(0, dtype=torch.int32, device=weight.device)
        marlin_weight = torch.ops.trtllm.gptq_marlin_repack(
            b_q_weight=qweight_int32,
            perm=perm,
            size_k=size_k,
            size_n=size_n,
            num_bits=4,
            is_a_8bit=False,
        )

        num_groups = size_k // cls.NVFP4_SCALE_VECTOR_SIZE
        n_padded = pad_up(size_n, 128)
        scale_unswizzled = torch.ops.trtllm.block_scale_interleave_reverse(
            weight_scale.view(n_padded, -1))
        scale_2d = scale_unswizzled[:size_n, :num_groups].view(
            torch.float8_e4m3fn).T.contiguous()
        marlin_scale = marlin_utils.marlin_permute_scales(
            scale_2d.to(torch.half),
            size_k,
            size_n,
            group_size=cls.NVFP4_SCALE_VECTOR_SIZE)
        marlin_scale = marlin_utils.nvfp4_marlin_process_scales(marlin_scale)

        marlin_global_scale = marlin_utils.nvfp4_marlin_process_global_scale(
            torch.tensor(1.0, dtype=torch.bfloat16, device=weight.device))

        return marlin_weight, marlin_scale, marlin_global_scale, size_n, size_k

    def forward(
        self,
        /,
        inputs: List[torch.Tensor],
        tactic: int = -1,
        do_preparation: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        act_fp4, weight, act_sf, weight_scale, alpha = inputs

        (marlin_weight, marlin_scale, marlin_global_scale, size_n,
         size_k) = self._prepare_marlin_weights(weight, weight_scale)

        m = act_fp4.shape[0]
        m_padded = (m + 128 - 1) // 128 * 128
        act_sf_unswizzled = torch.ops.trtllm.block_scale_interleave_reverse(
            act_sf.view(m_padded, -1)).flatten()

        result = torch.ops.trtllm.marlin_nvfp4_gemm(
            act_fp4,
            marlin_weight,
            scale_a=act_sf_unswizzled,
            scale_b=marlin_scale,
            alpha=alpha,
            weight_global_scale=marlin_global_scale,
            bias=None,
            out_dtype=self.output_dtype,
            size_n=size_n,
            size_k=size_k,
            output_buffer_kind=self.output_buffer_kind,
        )
        return result


@torch.library.custom_op("trtllm::nvfp4_gemm_cublaslt", mutates_args=())
def nvfp4_gemm_cublaslt(
    act_fp4: torch.Tensor,
    weight: torch.Tensor,
    act_sf: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    output_dtype: torch.dtype,
    output_buffer_kind: int = int(BufferKind.DEFAULT),
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """cuBLASLt-based NVFP4 GEMM with heuristic-based auto-tuning.

    Args:
        bias: Optional per-N bias [N], fused via CUBLASLT_EPILOGUE_BIAS.

    Note:
        This function is primarily used internally by nvfp4_gemm.
        Direct usage is discouraged. Consider using nvfp4_gemm instead
        for automatic backend selection with better performance.
    """
    tuner = AutoTuner.get()

    # Use CublasLt runner with heuristic-based tuning
    nvfp4_gemm_runner = CublasLtFP4GemmRunner(output_buffer_kind, output_dtype)

    runner_type = type(nvfp4_gemm_runner).__name__
    op_key = f"trtllm::fp4_gemm_cublaslt::gemm::{runner_type}"

    _, best_tactic = tuner.choose_one(
        op_key,
        [nvfp4_gemm_runner],
        nvfp4_gemm_runner.tuning_config,
        [act_fp4, weight, act_sf, weight_scale, alpha],
        bias=bias,
    )

    result = nvfp4_gemm_runner(
        inputs=[act_fp4, weight, act_sf, weight_scale, alpha],
        tactic=best_tactic,
        bias=bias)

    return result


@nvfp4_gemm_cublaslt.register_fake
def _(
    act_fp4: torch.Tensor,
    weight: torch.Tensor,
    act_sf: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    output_dtype: torch.dtype,
    output_buffer_kind: int = int(BufferKind.DEFAULT),
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return act_fp4.new_empty((act_fp4.size(0), weight.size(0)),
                             dtype=output_dtype)


@torch.library.custom_op("trtllm::nvfp4_gemm_cutlass", mutates_args=())
def nvfp4_gemm_cutlass(
    act_fp4: torch.Tensor,
    weight: torch.Tensor,
    act_sf: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    output_dtype: torch.dtype,
    output_buffer_kind: int = int(BufferKind.DEFAULT),
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """CUTLASS-based NVFP4 GEMM with auto-tuning.

    Args:
        bias: Optional per-N bias [N], fused via the CUTLASS
            LinCombPerColBias epilogue.

    Note:
        This function is primarily used internally by nvfp4_gemm.
        Direct usage is discouraged. Consider using nvfp4_gemm instead
        for automatic backend selection with better performance.
    """
    tuner = AutoTuner.get()

    # Use Cutlass runner with predefined configs
    nvfp4_gemm_runner = FP4GemmRunner(fp4_utils.FP4GemmType.W4A4_NVFP4_NVFP4,
                                      output_buffer_kind, output_dtype)

    runner_type = type(nvfp4_gemm_runner).__name__
    _, best_tactic = tuner.choose_one(
        f"trtllm::fp4_gemm::gemm::{runner_type}",
        [nvfp4_gemm_runner],
        nvfp4_gemm_runner.tuning_config,
        [act_fp4, weight, act_sf, weight_scale, alpha],
        bias=bias,
    )

    return nvfp4_gemm_runner(
        inputs=[act_fp4, weight, act_sf, weight_scale, alpha],
        tactic=best_tactic,
        bias=bias)


@nvfp4_gemm_cutlass.register_fake
def _(
    act_fp4: torch.Tensor,
    weight: torch.Tensor,
    act_sf: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    output_dtype: torch.dtype,
    output_buffer_kind: int = int(BufferKind.DEFAULT),
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return act_fp4.new_empty((act_fp4.size(0), weight.size(0)),
                             dtype=output_dtype)


class NVFP4GemmUnifiedRunner(TunableRunner):
    runner_dict = dict()
    tuning_config = TuningConfig(
        dynamic_tensor_specs=(DynamicTensorSpec(
            0, 0, get_last_power_of_2_num_tokens_buckets,
            last_positive_power_of_2), ),
        constraint_specs=(ConstraintSpec(2, 0, fp4_scale_infer_shape), ),
        distributed_tuning_strategy=DistributedTuningStrategy.PARALLEL,
    )

    def __init__(self,
                 output_buffer_kind: int,
                 output_dtype: torch.dtype,
                 allowed_backends: List[str],
                 group: Optional[List[int]] = None):
        super().__init__()
        self.output_buffer_kind = int(output_buffer_kind)
        self.output_dtype = output_dtype
        self.allowed_backends = allowed_backends
        self.group = group

    def unique_id(self):
        """Include allowed_backends in cache key to avoid sharing cache across different backend configs."""
        # Convert list to tuple for hashability
        allowed_tuple = tuple(self.allowed_backends)
        return (self.output_buffer_kind, self.output_dtype, allowed_tuple)

    def tactic_space_key(self) -> Optional[Tuple]:
        """The CuTe DSL backend's tactics are pruned when nvMMH is enabled."""
        if IS_CUTLASS_DSL_AVAILABLE and self._is_backend_allowed("cutedsl"):
            return _nvmmh_tactic_space_key()
        return None

    def _is_backend_allowed(self, backend_name: str) -> bool:
        """Check if a backend is allowed based on allowed_backends list."""
        return backend_name in self.allowed_backends

    def _is_only_backend(self, backend_name: str) -> bool:
        """Check if this is the only backend in allowed_backends (explicitly forced)."""
        return self.allowed_backends == [backend_name]

    def _get_cutedsl_runner(self,
                            *,
                            required: bool = False) -> Optional[TunableRunner]:
        """Select a CuTe DSL runner compatible with the device and output allocation."""
        sm_version = get_sm_version()
        if not IS_CUTLASS_DSL_AVAILABLE:
            error = "CuteDSL backend is not available. Please check CuteDSL installation."
        elif sm_version in (100, 103):
            return CuteDSLNVFP4BlackwellRunner(self.output_dtype,
                                               self.output_buffer_kind,
                                               self.group)
        elif sm_version == 107:
            if not IS_CUTLASS_DSL_RUBIN_AVAILABLE:
                error = "CuteDSL NVFP4 SM107 backend requires Rubin CuTe DSL support."
            elif self.output_dtype != torch.bfloat16:
                error = "CuteDSL NVFP4 SM107 backend only supports bfloat16 output."
            elif self.output_buffer_kind not in (int(BufferKind.DEFAULT),
                                                 int(BufferKind.USERBUFFERS)):
                error = (
                    "CuteDSL NVFP4 SM107 backend only supports DEFAULT and "
                    "USERBUFFERS output buffers.")
            else:
                return CuteDSLNVFP4RubinLinear(
                    self.output_dtype,
                    to_userbuffers=self.output_buffer_kind == int(
                        BufferKind.USERBUFFERS))
        else:
            error = (
                "CuteDSL NVFP4 backend requires SM 100 (B200), SM 103 (B300), "
                f"or SM 107 (Rubin), but got SM {sm_version}.")

        if required or self._is_only_backend("cutedsl"):
            raise ValueError(error +
                             " Please add other backends to allowed_backends.")
        return None

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile,
                          **kwargs) -> List[Tuple[str, int]]:
        # return valid nvfp4 gemm implementations from allowed_backends
        tactics = []
        act_fp4, weight, act_sf, weight_scale, alpha = inputs

        # Add Marlin tactics (SM89 Ada / SM90 Hopper) — users must opt-in explicitly
        # by listing "marlin" in ``allowed_backends``.
        if self._is_backend_allowed("marlin"):
            marlin_runner = MarlinNVFP4Runner(self.output_buffer_kind,
                                              self.output_dtype)
            marlin_tactics = marlin_runner.get_valid_tactics(inputs, profile)
            if marlin_tactics:
                tactics.extend([("marlin", tactic)
                                for tactic in marlin_tactics])
            elif self._is_only_backend("marlin"):
                sm_version = get_sm_version()
                raise ValueError(
                    f"Marlin backend requires SM 89-99 (Ada L40S or Hopper), but got SM "
                    f"{sm_version}. Please add other backends to "
                    "allowed_backends.")

        # Add CUDA Core tactics if available
        if self._is_backend_allowed("cuda_core"):
            is_cuda_core_supported = False
            m = act_fp4.shape[0]
            sm_version = None

            if torch.cuda.is_available():
                capability = torch.cuda.get_device_capability(
                    torch.device('cuda:0'))
                sm_version = capability[0] * 10 + capability[1]
                # Check both SM version and M dimension constraints
                is_cuda_core_supported = (
                    sm_version >= CudaCoreNVFP4Runner.MIN_SM_VERSION
                    and m <= CudaCoreNVFP4Runner.MAX_M_DIMENSION)

            if is_cuda_core_supported:
                cuda_core_runner = CudaCoreNVFP4Runner(self.output_buffer_kind,
                                                       self.output_dtype,
                                                       group=self.group)
                cuda_core_tactics = cuda_core_runner.get_valid_tactics(
                    inputs, profile)
                tactics.extend([("cuda_core", tactic)
                                for tactic in cuda_core_tactics])
            elif self._is_only_backend("cuda_core"):
                # Explicitly forced but conditions not met - raise error
                error_msg = f"CUDA Core backend requires SM >= {CudaCoreNVFP4Runner.MIN_SM_VERSION} and M <= {CudaCoreNVFP4Runner.MAX_M_DIMENSION}. "
                error_msg += f"Current: SM={sm_version if sm_version else 'N/A'}, M={m}. "
                error_msg += "Please add other backends to allowed_backends."
                raise ValueError(error_msg)

        # Add CUTLASS tactics if available
        if self._is_backend_allowed("cutlass"):
            cutlass_runner = FP4GemmRunner(
                fp4_utils.FP4GemmType.W4A4_NVFP4_NVFP4,
                self.output_buffer_kind,
                self.output_dtype,
                group=self.group)
            cutlass_tactics = cutlass_runner.get_valid_tactics(inputs, profile)
            tactics.extend([("cutlass", tactic) for tactic in cutlass_tactics])

        # Add cuBLASLt tactics if available
        if self._is_backend_allowed("cublaslt"):
            if IS_CUBLASLT_AVAILABLE:
                cublaslt_runner = CublasLtFP4GemmRunner(self.output_buffer_kind,
                                                        self.output_dtype,
                                                        group=self.group)
                cublaslt_tactics = cublaslt_runner.get_valid_tactics(
                    inputs, profile)
                tactics.extend([("cublaslt", tactic)
                                for tactic in cublaslt_tactics])
            elif self._is_only_backend("cublaslt"):
                raise ValueError(
                    "cuBLASLt backend is not available. "
                    "Please check cuBLASLt installation or add other backends to allowed_backends."
                )

        # Add CuteDSL tactics if available
        if self._is_backend_allowed("cutedsl"):
            cutedsl_runner = self._get_cutedsl_runner()
            if cutedsl_runner is not None:
                # The Blackwell runner applies opt-in nvMatmulHeuristics
                # pruning before returning its tactics.
                cutedsl_tactics = cutedsl_runner.get_valid_tactics(
                    inputs, profile)
                if cutedsl_tactics:
                    tactics.extend([("cutedsl", tactic)
                                    for tactic in cutedsl_tactics])
                elif self._is_only_backend("cutedsl"):
                    m, n, k = inputs[0].shape[0], inputs[1].shape[
                        0], inputs[0].shape[1] * 2
                    raise ValueError(
                        f"CuteDSL backend does not support the current shape:\n"
                        f"  M={m}, N={n}, K={k}\n"
                        f"CuteDSL requires 16-byte alignment for major (contiguous) dimensions:\n"
                        f"  - K must be divisible by 32 (FP4 K-major layout): K%32={'0✓' if k % 32 == 0 else str(k%32)+'✗'}\n"
                        f"  - Or the combination of (M, N, K, tiling, cluster shape) is not supported\n"
                        f"Please add other backends to allowed_backends.")

        return tactics

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Union[
            Tuple,
            int] = -1,  # tuple: (backend name, sub_tactic_id), or int: -1 for fallback
        bias: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        # Handle fallback tactic on cache miss
        if tactic == -1:
            # Prefer marlin on Ada/Hopper (SM89-99) when explicitly allowed, cutlass
            # otherwise, falling back to whatever backend is available.
            assert len(
                self.allowed_backends) > 0, "No allowed backends available"
            if ("marlin" in self.allowed_backends
                    and is_nvfp4_marlin_supported_sm()):
                tactic = ("marlin", -1)
            elif "cutlass" in self.allowed_backends:
                tactic = ("cutlass", -1)
            else:
                tactic = (self.allowed_backends[0], -1)

        backend, sub_tactic = tactic
        if backend == "cuda_core":
            return CudaCoreNVFP4Runner(self.output_buffer_kind,
                                       self.output_dtype,
                                       group=self.group)(inputs,
                                                         tactic=sub_tactic,
                                                         bias=bias)
        elif backend == "cutlass":
            return FP4GemmRunner(fp4_utils.FP4GemmType.W4A4_NVFP4_NVFP4,
                                 self.output_buffer_kind,
                                 self.output_dtype,
                                 group=self.group)(inputs,
                                                   tactic=sub_tactic,
                                                   bias=bias)
        elif backend == "cublaslt":
            return CublasLtFP4GemmRunner(self.output_buffer_kind,
                                         self.output_dtype,
                                         group=self.group)(inputs,
                                                           tactic=sub_tactic,
                                                           bias=bias)
        elif backend == "cutedsl":
            cutedsl_runner = self._get_cutedsl_runner(required=True)
            assert cutedsl_runner is not None
            return cutedsl_runner(inputs, tactic=sub_tactic, bias=bias)
        elif backend == "marlin":
            return MarlinNVFP4Runner(self.output_buffer_kind,
                                     self.output_dtype)(inputs,
                                                        tactic=sub_tactic)
        else:
            raise ValueError(f"Invalid tactic: {tactic}")


@fast_custom_op("trtllm::nvfp4_gemm", mutates_args=())
def nvfp4_gemm(
    act_fp4: torch.Tensor,
    weight: torch.Tensor,
    act_sf: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    output_dtype: torch.dtype,
    output_buffer_kind: int = int(BufferKind.DEFAULT),
    allowed_backends: str = "cutlass,cublaslt,cutedsl,cuda_core",
    group: Optional[List[int]] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Unified NVFP4 GEMM with automatic backend selection.

    This function automatically chooses the best backend from the allowed list:
    - CUTLASS: Predefined CUTLASS configurations with auto-tuning
    - cuBLASLt: Heuristic-based algorithms from cuBLASLt library
    - CuteDSL: Blackwell/Rubin persistent kernels (when available and inputs are valid)
    - CUDA Core: CUDA Core implementation (requires SM >= 100 and M <= 8)
    - Marlin: Ada/Hopper W4A16 NVFP4 implementation (requires SM 89-99)

    The AutoTuner profiles all available backends during the first run and caches
    the best choice for each input shape. Subsequent calls use the cached selection
    with zero overhead.

    Args:
        act_fp4: Activation tensor [m, k] in FP4 format (packed in uint8)
        weight: Weight tensor [n, k] in FP4 format (packed in uint8)
        act_sf: Activation scale factors
        weight_scale: Weight scale factors
        alpha: Scaling factor (as torch.Tensor for CUTLASS/cuBLASLt compatibility)
        output_dtype: Output data type
        output_buffer_kind: Output buffer allocation kind (default/userbuffers/nccl_window)
        allowed_backends: Comma-separated list of backends to consider for auto-selection.
            Default: "cutlass,cublaslt,cutedsl,cuda_core".
            CuTeDSL candidates may increase first-launch compilation time.
            Valid backends: 'cutlass', 'cublaslt', 'cutedsl', 'cuda_core', 'marlin'.

    Returns:
        Output tensor [m, n] with dtype=output_dtype

    Raises:
        ValueError: If backend is invalid/unavailable
    """

    valid_individual_backends = {
        'cutlass', 'cublaslt', 'cutedsl', 'cuda_core', 'marlin'
    }

    # Parse comma-separated string to list
    backends_list = [
        b.strip() for b in allowed_backends.split(',') if b.strip()
    ]

    # Validate allowed_backends
    invalid_backends = set(backends_list) - valid_individual_backends
    if invalid_backends:
        raise ValueError(
            f"Invalid backends in allowed_backends: {invalid_backends}. "
            f"Valid backends are: {sorted(valid_individual_backends)}.")
    if not backends_list:
        raise ValueError(
            f"allowed_backends cannot be empty. "
            f"Valid backends are: {sorted(valid_individual_backends)}.")

    # Build runner with allowed backends
    runner = NVFP4GemmUnifiedRunner(output_buffer_kind,
                                    output_dtype,
                                    backends_list,
                                    group=group)

    # Use AutoTuner to select best runner and tactic
    # - For 'auto' mode: compare across all backends, find global optimum
    # - For forced backend: only one backend in list, but still find its best tactic
    tuner = AutoTuner.get()

    try:
        _, best_tactic = tuner.choose_one(
            "trtllm::nvfp4_gemm::gemm",
            [runner],
            NVFP4GemmUnifiedRunner.
            tuning_config,  # All runners use the same tuning_config
            [act_fp4, weight, act_sf, weight_scale, alpha],
            bias=bias,
        )
    except IndexError as e:
        # Provide more helpful error message
        logger.error(
            f"shapes: M={act_fp4.shape[0]}, K={act_fp4.shape[1]*2}, N={weight.shape[0]}"
        )
        raise RuntimeError(
            f"AutoTuner failed to find a valid (runner, tactic) pair. "
            f"Input shape: M={act_fp4.shape[0]}, K={act_fp4.shape[1]*2}, N={weight.shape[0]}"
        ) from e

    return runner(
        inputs=[act_fp4, weight, act_sf, weight_scale, alpha],
        tactic=best_tactic,
        bias=bias,
    )


@nvfp4_gemm.register_fake
def _(
    act_fp4: torch.Tensor,
    weight: torch.Tensor,
    act_sf: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    output_dtype: torch.dtype,
    output_buffer_kind: int = int(BufferKind.DEFAULT),
    allowed_backends: str = "cutlass,cublaslt,cutedsl,cuda_core",
    group: Optional[List[int]] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fake implementation for torch.compile support."""
    return act_fp4.new_empty((act_fp4.size(0), weight.size(0)),
                             dtype=output_dtype)


class FP8BatchedGemmRunner(TunableRunner):
    runner_dict = dict()
    tuning_config = None

    def __init__(self, output_dtype: torch.dtype, use_deep_seek_fp8: bool,
                 low_latency_kernel: bool, tile_size: int,
                 epilogue_tile_m: int):

        self.output_dtype = output_dtype
        self.use_deep_seek_fp8 = use_deep_seek_fp8
        self.low_latency_kernel = low_latency_kernel
        self.tile_size = tile_size
        self.epilogue_tile_m = epilogue_tile_m
        FP8BatchedGemmRunner.tuning_config = FP8BatchedGemmRunner.get_tuning_config(
            use_deep_seek_fp8, tile_size)

        instance_key = (output_dtype, use_deep_seek_fp8, low_latency_kernel,
                        tile_size, epilogue_tile_m)

        if instance_key not in FP8BatchedGemmRunner.runner_dict:
            FP8BatchedGemmRunner.runner_dict[
                instance_key] = torch.classes.trtllm.FP8BatchedGemmRunner(
                    output_dtype, use_deep_seek_fp8, low_latency_kernel,
                    tile_size, epilogue_tile_m)

        self.kernel_runner = FP8BatchedGemmRunner.runner_dict[instance_key]

    def unique_id(self):
        return (
            self.output_dtype,
            self.use_deep_seek_fp8,
            self.low_latency_kernel,
            self.tile_size,
            self.epilogue_tile_m,
        )

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: int = -1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the batched GEMM operation with the given inputs and tactic.
        """

        mat1, mat2, dq_sfs_a, dq_sfs_b, scale_c = inputs

        out_tensors = self.kernel_runner.run_batched_gemm(
            mat1,
            mat2,
            dq_sfs_a,
            dq_sfs_b,
            scale_c,
            tactic,
        )

        return out_tensors

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:

        mat1, mat2, _, _, _ = inputs

        b = mat1.shape[0]
        m = mat1.shape[1]
        n = mat2.shape[1]
        k = mat1.shape[2]

        tactics = self.kernel_runner.get_valid_configs(b, m, n, k)

        return tactics

    @classmethod
    def get_dynamic_tensor_specs(cls) -> Tuple[DynamicTensorSpec, ...]:
        """Get the dynamic tensor specs for use with the AutoTuner."""

        # These indices correspond to the 0th input tensor and its first dimension
        # i.e. we are tuning M where the first input tensor is of shape [B, M, K]

        MAT1_IDX = 0
        TUNED_DIM = 1

        # Starting at 8 as M % tile size == 0 is required
        m_values = (8, 16, 32, 64, 128, 256, 512, 1024, 2048)
        round_rule = last_positive_power_of_2

        specs = (DynamicTensorSpec(MAT1_IDX, TUNED_DIM, m_values, round_rule), )

        return specs

    @classmethod
    def get_constraint_specs(cls, use_deep_seek_fp8: bool,
                             tile_size: int) -> Tuple[ConstraintSpec, ...]:
        """Get the constraint specs for the dynamic tensors for use with the AutoTuner.
        """

        # When using deepseek fp8, the dq_sfs_a and dq_sfs_b tensors are expected to
        # have specific dimensions. As we are only tuning M, we need only constrain
        # dimension 1 of dq_sfs_a
        if not use_deep_seek_fp8:
            constraint_dq_sfs_a = ()
        else:

            def _constrain_dq_sfs_a_dim1(shapes: Tuple[torch.Size]) -> int:
                b = shapes[0][0]
                m = shapes[0][1]

                m_padded = (m + tile_size - 1) // tile_size
                result = m_padded * tile_size * b

                return result

            SFS_A_IDX = 2
            CONSTRAINED_DIM = 1

            constraint_dq_sfs_a = (ConstraintSpec(SFS_A_IDX, CONSTRAINED_DIM,
                                                  _constrain_dq_sfs_a_dim1), )

        return constraint_dq_sfs_a

    @classmethod
    @lru_cache(maxsize=None)
    def get_tuning_config(cls, use_deep_seek_fp8: bool,
                          tile_size: int) -> TuningConfig:
        """Get the tuning configuration for the AutoTuner."""

        dynamic_tensor_specs = cls.get_dynamic_tensor_specs()
        constraint_specs = cls.get_constraint_specs(use_deep_seek_fp8,
                                                    tile_size)

        tuning_config = TuningConfig(dynamic_tensor_specs=dynamic_tensor_specs,
                                     constraint_specs=constraint_specs)

        return tuning_config


@torch.library.custom_op("trtllm::fp8_batched_gemm_trtllmgen", mutates_args=())
def fp8_batched_gemm_trtllmgen(
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    tile_size: int,
    use_deep_seek_fp8: Optional[bool] = False,
    low_latency: Optional[bool] = False,
    epilogue_tile_m: Optional[int] = 0,
    dq_sfs_a: Optional[torch.Tensor] = None,
    dq_sfs_b: Optional[torch.Tensor] = None,
    scale_c: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = torch.half
) -> Tuple[torch.Tensor, torch.Tensor]:

    kernel_runner = FP8BatchedGemmRunner(output_dtype=out_dtype,
                                         use_deep_seek_fp8=use_deep_seek_fp8,
                                         low_latency_kernel=low_latency,
                                         tile_size=tile_size,
                                         epilogue_tile_m=epilogue_tile_m)

    tuner = AutoTuner.get()

    inputs = [mat1, mat2, dq_sfs_a, dq_sfs_b, scale_c]

    _, best_tactic = tuner.choose_one(
        "trtllm::fp8_batched_gemm_trtllmgen::batched_gemm",
        [kernel_runner],
        FP8BatchedGemmRunner.tuning_config,
        inputs,
    )

    return kernel_runner(
        inputs=inputs,
        tactic=best_tactic,
    )


# Allows the tunable TRTLLM-Gen FP8 batched GEMM to be
# used with torch.compile
@fp8_batched_gemm_trtllmgen.register_fake
def _(
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    tile_size: int,
    use_deep_seek_fp8: Optional[bool] = False,
    low_latency: Optional[bool] = False,
    epilogue_tile_m: Optional[int] = 0,
    dq_sfs_a: Optional[torch.Tensor] = None,
    dq_sfs_b: Optional[torch.Tensor] = None,
    scale_c: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None
) -> Tuple[torch.Tensor, torch.Tensor]:

    b = mat1.size(0)
    m = mat1.size(1)
    n = mat2.size(1)

    fake_out = mat1.new_empty((b, m, n), dtype=out_dtype)

    if use_deep_seek_fp8:
        ds_fp8_quant_block_size = 128
        dim0_size = n // ds_fp8_quant_block_size
        dim1_size = b * m
        fake_dq_sfs_c = torch.empty((dim0_size, dim1_size), dtype=torch.float32)
    else:
        fake_dq_sfs_c = torch.empty((0, 0), dtype=torch.float32)

    return (fake_out, fake_dq_sfs_c)


@fast_custom_op("trtllm::w4a8_mxfp4_fp8_gemm",
                mutates_args=(),
                device_types=None)
def w4a8_mxfp4_fp8_gemm(
        act_fp8: torch.Tensor,
        weight: torch.Tensor,
        act_sf: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        output_dtype: torch.dtype,
        output_buffer_kind: int = int(BufferKind.DEFAULT),
) -> torch.Tensor:

    tuner = AutoTuner.get()

    # allocate workspace for profiling
    w4a8_mxfp4_fp8_gemm_runner = FP4GemmRunner(
        fp4_utils.FP4GemmType.W4A8_MXFP4_MXFP8, output_buffer_kind,
        output_dtype)

    _, best_tactic = tuner.choose_one(
        "trtllm::w4a8_mxfp4_fp8_gemm::gemm",
        [w4a8_mxfp4_fp8_gemm_runner],
        FP4GemmRunner.tuning_config,
        [act_fp8, weight, act_sf, weight_scale, alpha],
    )

    return w4a8_mxfp4_fp8_gemm_runner(
        inputs=[act_fp8, weight, act_sf, weight_scale, alpha],
        tactic=best_tactic)


@w4a8_mxfp4_fp8_gemm.register_fake
def _(
        act_fp4: torch.Tensor,
        weight: torch.Tensor,
        act_sf: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        output_dtype: torch.dtype,
        output_buffer_kind: int = int(BufferKind.DEFAULT),
) -> torch.Tensor:
    return act_fp4.new_empty((act_fp4.size(0), weight.size(0)),
                             dtype=output_dtype)


class WeightOnlyQuantGemmRunner(TunableRunner):
    runner_dict = dict()
    tuning_config = TuningConfig(dynamic_tensor_specs=(
        DynamicTensorSpec(0, 0, get_last_power_of_2_num_tokens_buckets,
                          last_positive_power_of_2), ))

    def __init__(
            self,
            activation_dtype: torch.dtype,
            weight_dtype: torch.dtype,
            output_dtype: torch.dtype,
            output_buffer_kind: int = int(BufferKind.DEFAULT),
    ):
        self.output_dtype = output_dtype
        self.output_buffer_kind = output_buffer_kind
        instance_key = (activation_dtype, weight_dtype)
        if instance_key not in WeightOnlyQuantGemmRunner.runner_dict:
            WeightOnlyQuantGemmRunner.runner_dict[
                instance_key] = torch.classes.trtllm.WeightOnlyQuantGemmRunner(
                    activation_dtype, weight_dtype)
        self.weight_only_quant_gemm_runner = WeightOnlyQuantGemmRunner.runner_dict[
            instance_key]

    def unique_id(self):
        return (
            self.output_dtype,
            self.output_buffer_kind,
        )

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:
        return list(range(self.weight_only_quant_gemm_runner.get_num_configs()))

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: int = -1,
    ) -> torch.Tensor:
        activation, weight, weight_scale = inputs
        return self.weight_only_quant_gemm_runner.run_gemm(
            activation,
            weight,
            weight_scale,
            tactic,
            self.output_buffer_kind,
            self.output_dtype,
        )


@fast_custom_op("trtllm::weight_only_quant_gemm",
                mutates_args=(),
                device_types=None)
def weight_only_quant_gemm(
        activation: torch.Tensor,
        weight: torch.Tensor,
        weight_dtype: torch.dtype,
        weight_scale: torch.Tensor,
        output_dtype: torch.dtype,
        output_buffer_kind: int = int(BufferKind.DEFAULT),
) -> torch.Tensor:

    tuner = AutoTuner.get()

    # allocate workspace for profiling
    weight_only_quant_gemm_runner = WeightOnlyQuantGemmRunner(
        activation.dtype, weight_dtype, output_dtype, output_buffer_kind)

    _, best_tactic = tuner.choose_one(
        "trtllm::weight_only_quant_gemm::gemm",
        [weight_only_quant_gemm_runner],
        WeightOnlyQuantGemmRunner.tuning_config,
        [activation, weight, weight_scale],
    )

    return weight_only_quant_gemm_runner(
        inputs=[activation, weight, weight_scale], tactic=best_tactic)


@weight_only_quant_gemm.register_fake
def _(
        activation: torch.Tensor,
        weight: torch.Tensor,
        weight_type: torch.dtype,
        weight_scale: torch.Tensor,
        output_dtype: torch.dtype = None,
        output_buffer_kind: int = int(BufferKind.DEFAULT),
) -> torch.Tensor:
    dtype = output_dtype if output_dtype is not None else activation.dtype
    return activation.new_empty((activation.size(0), weight.size(1)),
                                dtype=dtype)


class FinegrainedMixedDtypeGemm(TunableRunner):
    _runner_dict = dict()
    MAX_SUPPORTED_SM_VERSION_W4A8 = 103
    # W4A16 (FP16/BF16 activation): SM120/121 dispatch via cutlass::arch::Sm80.
    MAX_SUPPORTED_SM_VERSION_W4A16 = 121

    def __init__(self, activation_dtype: torch.dtype, output_dtype: torch.dtype,
                 quant_mode: int):
        self.activation_dtype = activation_dtype
        self.output_dtype = output_dtype
        self.quant_mode = quant_mode
        instance_key = (activation_dtype, output_dtype, quant_mode)
        if instance_key not in FinegrainedMixedDtypeGemm._runner_dict:
            FinegrainedMixedDtypeGemm._runner_dict[
                instance_key] = torch.classes.trtllm.finegrainedMixedDtypeGemmRunner(
                    activation_dtype, output_dtype, quant_mode)
        self._finegrained_mixed_dtype_gemm_runner = FinegrainedMixedDtypeGemm._runner_dict[
            instance_key]

    def unique_id(self):
        return (
            self.activation_dtype,
            self.output_dtype,
            self.quant_mode,
        )

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:
        return list(
            range(self._finegrained_mixed_dtype_gemm_runner.get_num_configs()))

    def forward(self,
                inputs: List[torch.Tensor],
                tactic: int = -1,
                do_preparation: bool = False,
                **kwargs) -> torch.Tensor:

        sm = get_sm_version()
        if (self.activation_dtype == torch.float8_e4m3fn
                and sm > self.MAX_SUPPORTED_SM_VERSION_W4A8):
            raise ValueError(
                f"SM version {sm} is not supported for W4A8 finegrained mixed dtype GEMM"
            )
        if (self.activation_dtype in (torch.float16, torch.bfloat16)
                and sm > self.MAX_SUPPORTED_SM_VERSION_W4A16):
            raise ValueError(
                f"SM version {sm} is not supported for W4A16 finegrained mixed dtype GEMM"
            )

        activation, weights_packed, scales = inputs

        alpha = 1.0 if kwargs.get("alpha") is None else kwargs["alpha"]

        return self._finegrained_mixed_dtype_gemm_runner.run_gemm(
            activation, weights_packed, scales, kwargs["group_size"], tactic,
            kwargs["bias"], kwargs["zeros"], alpha)


@fast_custom_op("trtllm::finegrained_mixed_dtype_gemm",
                mutates_args=(),
                device_types=None)
def finegrained_mixed_dtype_gemm(
        input: torch.Tensor,
        weight: torch.Tensor,
        scales: torch.Tensor,
        group_size: int,
        has_zero_point: bool,
        output_dtype: torch.dtype,
        alpha: Optional[float] = None,
        bias: Optional[torch.Tensor] = None,
        zeros: Optional[torch.Tensor] = None) -> torch.Tensor:

    assert not has_zero_point or zeros is not None, "Expected 'zeros' tensor when has_zero_point is True"

    tuner = AutoTuner.get()

    tuning_config = TuningConfig(dynamic_tensor_specs=(
        # For tensor index 0 (input A), tune dimension 0 (M dimension)
        DynamicTensorSpec(0, 0, (8192, 4096, 2048, 1024, 512, 256, 128, 64, 32,
                                 16, 8, 4, 2, 1), last_positive_power_of_2), ))

    # NOTE: qunant_mode equals 0 it means we use scale only (FINEGRAINED_SCALE_ONLY), zeros is not used, else we use scale and zero point
    quant_mode = 1 if has_zero_point else 0
    if quant_mode == 0:
        assert zeros is None, "When quant_mode is 0 (FINEGRAINED_SCALE_ONLY), zeros must be None"

    finegrained_mixed_dtype_gemm_runner = FinegrainedMixedDtypeGemm(
        input.dtype, output_dtype, quant_mode)

    kwargs = {
        "group_size": group_size,
        "zeros": zeros,
        "bias": bias,
        "alpha": alpha
    }

    _, best_tactic = tuner.choose_one(
        "trtllm::finegrained_mixed_dtype_gemm::gemm",
        [finegrained_mixed_dtype_gemm_runner], tuning_config,
        [input, weight, scales], **kwargs)

    return finegrained_mixed_dtype_gemm_runner(inputs=[input, weight, scales],
                                               tactic=best_tactic,
                                               **kwargs)


@finegrained_mixed_dtype_gemm.register_fake
def _(
    input: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    has_zero_point: bool,
    output_dtype: torch.dtype,
    alpha: Optional[float] = None,
    bias: Optional[torch.Tensor] = None,
    zeros: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # For a typical GEMM: input [M, K] @ weight [K, N] -> output [M, N]
    # Weight is typically packed, so we need to infer the output dimension
    M = input.size(0)
    # Assuming weight is packed and the output dimension can be inferred from weight.size(1)
    N = weight.size(1) if weight.dim() > 1 else weight.size(0)
    return input.new_empty((M, N), dtype=output_dtype)


_USE_FUSED_FP8_QUANT_PACK = os.environ.get("TRTLLM_FUSED_FP8_QUANT_PACK",
                                           "1") == "1"


def _fp8_quantize_1x128_ue8m0(input: torch.Tensor, tactic: int):
    """Dispatch FP8 1x128 quantization to CUDA or Triton kernel.

    On SM100/SM103/SM107 with ``TRTLLM_FUSED_FP8_QUANT_PACK=1``, the fused
    ``fp8_quantize_1x128_packed_ue8m0`` op already emits the legacy packed-UE8M0
    (int32) layout deep_gemm expects, so the follow-on
    ``get_mn_major_tma_aligned_packed_ue8m0_tensor`` call is skipped.
    """
    TACTIC_TRITON = 1
    if tactic == TACTIC_TRITON:
        a, a_sf = fp8_quantize.triton_fp8_quantize_1x128(input, use_ue8m0=True)
        a_sf = deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor(
            a_sf.transpose(0, 1))
        return a, a_sf
    if _USE_FUSED_FP8_QUANT_PACK and get_sm_version() >= 100:
        # Legacy MN-major packed layout, requested explicitly.
        a, a_sf = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(input, False)
        return a, a_sf
    a, a_sf = torch.ops.trtllm.fp8_quantize_1x128(input, use_ue8m0=True)
    a_sf = deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor(
        a_sf.transpose(0, 1))
    return a, a_sf


class Fp8QuantKernelRunner(TunableRunner):
    """Profiles only the FP8 1x128 quantization kernel (no GEMM).

    Selects between CUDA and Triton quantization backends.
    Uses empty gen_tuning_buckets so only actual M values are profiled.
    """

    TACTIC_CUDA = 0
    TACTIC_TRITON = 1

    tuning_config = TuningConfig(dynamic_tensor_specs=(DynamicTensorSpec(
        0, 0, ()), ), )

    def get_valid_tactics(
        self,
        inputs: List[torch.Tensor],
        profile: OptimizationProfile,
    ) -> List[int]:
        return [self.TACTIC_CUDA, self.TACTIC_TRITON]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: int = -1,
    ) -> torch.Tensor:
        input = inputs[0]
        a, a_sf = _fp8_quantize_1x128_ue8m0(input, tactic)
        return a


# The deep_gemm package compiles each layout with nvcc and releases the GIL
# meanwhile (its kernel caches are only touched with the GIL held), so the
# autotuner drives the JIT of a sweep's distinct layouts on a thread pool
# (TuningConfig.parallel_jit_warmup; -1 sizes it from this rank's CPUs).
_DEEP_GEMM_JIT_WARMUP_THREADS = -1


class fp8SwapABGemmRunner(TunableRunner):
    """Runs quantize + DeepGemm FP8 GEMM. Single tactic for JIT warmup."""

    # DeepGemm performs JIT compilation as a side effect of the tuning
    # call. If we let the autotuner persist this op's tactic to disk, a
    # subsequent process startup loads the cached tactic and skips the
    # tuning path entirely — meaning the DeepGemm JIT warmup never runs
    # and inference falls back to a slower uncompiled path.
    # `exclude_from_cache=True` keeps the in-process cache working but
    # ensures the tuning (and the JIT warmup it triggers) repeats on
    # every process startup. `build_strategy=BuildStrategy.SHARED` lets the
    # ranks split those builds, instead of each running them on its thread
    # pool, when they share JIT builds (TLLM_JIT_SHARE_DIR, or by default the
    # launch's directory on each node).
    tuning_config = TuningConfig(
        dynamic_tensor_specs=(DynamicTensorSpec(
            0, 0, deep_gemm_jit_warmup_buckets), ),
        exclude_from_cache=True,
        parallel_jit_warmup=_DEEP_GEMM_JIT_WARMUP_THREADS,
        build_strategy=BuildStrategy.SHARED,
    )

    def __init__(self, output_dtype: torch.dtype, disable_ue8m0_cast: bool,
                 quant_tactic: int):
        self.output_dtype = output_dtype
        self.disable_ue8m0_cast = disable_ue8m0_cast
        self.quant_tactic = quant_tactic

    def unique_id(self):
        return (
            self.output_dtype,
            self.disable_ue8m0_cast,
        )

    def get_valid_tactics(
        self,
        inputs: List[torch.Tensor],
        profile: OptimizationProfile,
    ) -> List[int]:
        return [0]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: int = -1,
    ) -> torch.Tensor:
        input, weight, weight_scale = inputs
        a, a_sf = _fp8_quantize_1x128_ue8m0(input, self.quant_tactic)
        output = torch.empty(
            (input.size(0), weight.size(0)),
            device=input.device,
            dtype=self.output_dtype,
        )

        deep_gemm.fp8_gemm_nt(
            (a, a_sf),
            (weight, weight_scale),
            output,
            disable_ue8m0_cast=self.disable_ue8m0_cast,
        )
        return output


class Fp8PrequantizedSwapABGemmRunner(TunableRunner):
    """Runs DeepGemm with pre-quantized FP8 activations and packed scales."""

    # The same step-16 grid as the other two DeepGemm runners: a layout no
    # bucket selects is compiled mid-inference instead.
    tuning_config = TuningConfig(
        dynamic_tensor_specs=(DynamicTensorSpec(
            0, 0, deep_gemm_jit_warmup_buckets), ),
        constraint_specs=(ConstraintSpec(
            1, 0, lambda input_shapes: input_shapes[0][0]), ),
        exclude_from_cache=True,
        parallel_jit_warmup=_DEEP_GEMM_JIT_WARMUP_THREADS,
        build_strategy=BuildStrategy.SHARED,
    )

    def __init__(self, output_dtype: torch.dtype,
                 disable_ue8m0_cast: bool) -> None:
        self.output_dtype = output_dtype
        self.disable_ue8m0_cast = disable_ue8m0_cast

    def unique_id(self):
        return (
            self.output_dtype,
            self.disable_ue8m0_cast,
        )

    def get_valid_tactics(
        self,
        inputs: List[torch.Tensor],
        profile: OptimizationProfile,
    ) -> List[int]:
        return [0]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: int = -1,
    ) -> torch.Tensor:
        del tactic
        activation, activation_scale, weight, weight_scale = inputs
        scale_m_aligned = fp4_utils.pad_up(activation_scale.size(0), 4)
        if activation_scale.stride() != (1, scale_m_aligned):
            # Dynamic autotuning recreates constrained integer tensors with a
            # contiguous layout. Restore the MN-major packed-scale stride that
            # the real quantizers return and DeepGemm requires.
            normalized_scale = torch.empty_strided(
                activation_scale.shape, (1, scale_m_aligned),
                dtype=activation_scale.dtype,
                device=activation_scale.device)
            normalized_scale.copy_(activation_scale)
            activation_scale = normalized_scale
        output = torch.empty(
            (activation.size(0), weight.size(0)),
            device=activation.device,
            dtype=self.output_dtype,
        )
        deep_gemm.fp8_gemm_nt(
            (activation, activation_scale),
            (weight, weight_scale),
            output,
            disable_ue8m0_cast=self.disable_ue8m0_cast,
        )
        return output


@torch.library.custom_op("trtllm::fp8_prequantized_swap_ab_gemm",
                         mutates_args=())
def fp8_prequantized_swap_ab_gemm(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    output_dtype: torch.dtype = torch.bfloat16,
    disable_ue8m0_cast: bool = False,
) -> torch.Tensor:
    runner = Fp8PrequantizedSwapABGemmRunner(output_dtype, disable_ue8m0_cast)
    _, best_tactic = AutoTuner.get().choose_one(
        "trtllm::fp8_prequantized_swap_ab_gemm",
        [runner],
        Fp8PrequantizedSwapABGemmRunner.tuning_config,
        [activation, activation_scale, weight, weight_scale],
    )
    return runner(
        inputs=[activation, activation_scale, weight, weight_scale],
        tactic=best_tactic,
    )


@fp8_prequantized_swap_ab_gemm.register_fake
def _(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    output_dtype: torch.dtype = torch.bfloat16,
    disable_ue8m0_cast: bool = False,
) -> torch.Tensor:
    del activation_scale, weight_scale, disable_ue8m0_cast
    return activation.new_empty((activation.size(0), weight.size(0)),
                                dtype=output_dtype)


@torch.library.custom_op("trtllm::token_sharded_fp8_ce_gather_gemms",
                         mutates_args=())
def token_sharded_fp8_ce_gather_gemms(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    weights: List[torch.Tensor],
    weight_scales: List[torch.Tensor],
    group_name: str,
    tp_rank: int,
    tp_size: int,
    batch_size: int,
    seq_len: int,
    padded_seq_len: int,
) -> List[torch.Tensor]:
    """Gather FP8 rows and packed UE8M0 scales once for several column GEMMs.

    Each source chunk feeds every weight before its pool slot is released.
    Returns one bf16 [batch_size * seq_len, N_local] tensor per weight;
    biases are applied by the caller. The rank-symmetric call ordering and
    hidden transport effects are those of token_sharded_fp8_ce_gather_gemm.
    """
    from tensorrt_llm._torch.visual_gen.parallel.token_sharded_ce_gather import \
        ce_gather_gemms_impl
    return ce_gather_gemms_impl(x_fp8, x_sf, weights, weight_scales, group_name,
                                tp_rank, tp_size, batch_size, seq_len,
                                padded_seq_len)


@token_sharded_fp8_ce_gather_gemms.register_fake
def _(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    weights: List[torch.Tensor],
    weight_scales: List[torch.Tensor],
    group_name: str,
    tp_rank: int,
    tp_size: int,
    batch_size: int,
    seq_len: int,
    padded_seq_len: int,
) -> List[torch.Tensor]:
    del x_sf, group_name, tp_rank, tp_size, padded_seq_len
    if not weights or len(weights) != len(weight_scales):
        raise ValueError(
            "shared gather needs a nonempty weight list and one scale per weight"
        )
    return [
        x_fp8.new_empty((batch_size * seq_len, w.shape[0]),
                        dtype=torch.bfloat16) for w in weights
    ]


@torch.library.custom_op("trtllm::token_sharded_fp8_ce_gather_gemm",
                         mutates_args=())
def token_sharded_fp8_ce_gather_gemm(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    w_fp8: torch.Tensor,
    w_sf: torch.Tensor,
    group_name: str,
    tp_rank: int,
    tp_size: int,
    batch_size: int,
    seq_len: int,
    padded_seq_len: int,
) -> torch.Tensor:
    """Token-sharded TP: copy-engine all-gather of this rank's FP8 block-scale
    rows fused with the consumer's DeepGEMM, one GEMM per source rank.

    ``x_fp8`` ``[m, K]`` float8_e4m3fn and ``x_sf`` ``[m, P]`` int32 packed
    UE8M0 scales are this rank's quantized rows (``m = batch_size *
    padded_seq_len / tp_size``), ``w_fp8`` / ``w_sf`` the consumer Linear's
    weight and packed weight scale. Returns ``[batch_size * seq_len, N]``
    bf16: the GEMM output of every rank's real rows (pad rows dropped), the
    same bytes ``trtllm::fp8_prequantized_swap_ab_gemm`` produces on the
    NCCL-gathered input; the bias is added by the caller.

    Hidden side effects (the op is registered without mutated args so a
    compiled block stays one graph): it pushes the rows into every peer's
    region of the TP group's symmetric-memory pool and runs signal kernels;
    the slot protocol relies on every rank calling it in the same order.
    The data dependency through the block orders consecutive boundaries and
    the output is always consumed, so Inductor neither reorders nor drops
    a call. ``group_name`` is the TP group's c10d name, identical for every
    block, and the plan ints are the ones the graph already specializes on.
    """
    from tensorrt_llm._torch.visual_gen.parallel.token_sharded_ce_gather import \
        ce_gather_gemm_impl
    return ce_gather_gemm_impl(x_fp8, x_sf, w_fp8, w_sf, group_name, tp_rank,
                               tp_size, batch_size, seq_len, padded_seq_len)


@token_sharded_fp8_ce_gather_gemm.register_fake
def _(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    w_fp8: torch.Tensor,
    w_sf: torch.Tensor,
    group_name: str,
    tp_rank: int,
    tp_size: int,
    batch_size: int,
    seq_len: int,
    padded_seq_len: int,
) -> torch.Tensor:
    del x_sf, w_sf, group_name, tp_rank, tp_size, padded_seq_len
    return x_fp8.new_empty((batch_size * seq_len, w_fp8.shape[0]),
                           dtype=torch.bfloat16)


@torch.library.custom_op("trtllm::token_sharded_fp8_ce_gemm_reduce_scatter",
                         mutates_args=())
def token_sharded_fp8_ce_gemm_reduce_scatter(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    w_fp8: torch.Tensor,
    w_sf: torch.Tensor,
    bias: Optional[torch.Tensor],
    group_name: str,
    tp_rank: int,
    tp_size: int,
    batch_size: int,
    seq_len: int,
    padded_seq_len: int,
) -> torch.Tensor:
    """Token-sharded TP: the row Linear's FP8 block-scale DeepGEMM per
    destination block fused with a copy-engine reduce-scatter.

    ``x_fp8`` ``[B * S_pad, K_local]`` float8_e4m3fn and ``x_sf``
    ``[B * S_pad, P]`` int32 packed UE8M0 scales are the quantized padded
    row-path input of all tokens, ``w_fp8`` / ``w_sf`` the row Linear's weight
    and packed weight scale, ``bias`` its ``[N]`` bf16 bias, passed on every
    rank (None when the Linear has none). Returns this rank's reduced
    rows ``[B * S_pad / tp_size, N]`` bf16 (pad rows kept, as the NCCL
    reduce-scatter's output): the fp32 fixed-source-order sum of the same bf16
    K-partials, rounded once, with the bias added in bf16 to source 0's partial
    where the NCCL path's rank-0 Linear adds it.

    Hidden side effects (the op is registered without mutated args so a
    compiled block stays one graph): it pushes the remote blocks into every
    peer's region of the TP group's reduce-scatter symmetric-memory pool and
    runs signal kernels; the slot protocol relies on every rank calling it in
    the same order. The data dependency through the block orders consecutive
    boundaries and the output is always consumed, so Inductor neither reorders
    nor drops a call. ``group_name`` is the TP group's c10d name, identical for
    every block, and the plan ints are the ones the graph already specializes
    on; ``bias`` is a graph input (a block without a bias traces a second graph
    shared by every block of that pattern).
    """
    from tensorrt_llm._torch.visual_gen.parallel.token_sharded_ce_reduce_scatter import \
        ce_gemm_reduce_scatter_impl
    return ce_gemm_reduce_scatter_impl(x_fp8, x_sf, w_fp8, w_sf, bias,
                                       group_name, tp_rank, tp_size, batch_size,
                                       seq_len, padded_seq_len)


@token_sharded_fp8_ce_gemm_reduce_scatter.register_fake
def _(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    w_fp8: torch.Tensor,
    w_sf: torch.Tensor,
    bias: Optional[torch.Tensor],
    group_name: str,
    tp_rank: int,
    tp_size: int,
    batch_size: int,
    seq_len: int,
    padded_seq_len: int,
) -> torch.Tensor:
    del x_sf, w_sf, bias, group_name, tp_rank, seq_len
    return x_fp8.new_empty(
        (batch_size * padded_seq_len // tp_size, w_fp8.shape[0]),
        dtype=torch.bfloat16)


@fast_custom_op("trtllm::fp8_swap_ab_gemm",
                mutates_args=(),
                device_types=None,
                disable_grad=True)
def fp8_swap_ab_gemm(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    output_dtype: torch.dtype = torch.bfloat16,
    disable_ue8m0_cast: bool = False,
) -> torch.Tensor:
    tuner = AutoTuner.get()

    # Step 1: Select best quantization kernel (CUDA vs Triton).
    # Profiles only _quantize (no GEMM), with empty M-buckets.
    quant_runner = Fp8QuantKernelRunner()
    _, quant_tactic = tuner.choose_one(
        "trtllm::fp8_quant_1x128_tactic",
        [quant_runner],
        Fp8QuantKernelRunner.tuning_config,
        [input],
    )

    # Step 2: Run quantize + GEMM. Single tactic triggers DeepGemm JIT
    # warmup across M-buckets without re-profiling the quant kernel.
    gemm_runner = fp8SwapABGemmRunner(
        output_dtype,
        disable_ue8m0_cast,
        quant_tactic=quant_tactic,
    )
    _, best_tactic = tuner.choose_one(
        "trtllm::fp8_swap_ab_gemm",
        [gemm_runner],
        fp8SwapABGemmRunner.tuning_config,
        [input, weight, weight_scale],
    )
    return gemm_runner(
        inputs=[input, weight, weight_scale],
        tactic=best_tactic,
    )


@fp8_swap_ab_gemm.register_fake
def _(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    output_dtype: torch.dtype = torch.bfloat16,
    disable_ue8m0_cast: bool = False,
) -> torch.Tensor:
    return input.new_empty((input.size(0), weight.size(0)), dtype=output_dtype)


class FP8BlockScaleGemmRunner(TunableRunner):
    """BF16 activations times 128x128 block-scaled FP8 weights.

    Tactic -1 quantizes the activations for the configured backend; tactic 0 runs the small-M warp-MMA kernel
    on the weights' FP32 block scales, which dequantizes the weights in registers instead.
    """

    tuning_config = TuningConfig(
        # Every bucket the small-M kernel serves is tuned from any warmup shape.
        dynamic_tensor_specs=(DynamicTensorSpec(0, 0, (1, 2, 4, 8, 16, 32, 64),
                                                next_positive_power_of_2), ),
        # Decode weights are not L2-resident.
        use_cold_l2_cache=True,
        # Ranks replicating a projection must pick the same kernel.
        distributed_tuning_strategy=DistributedTuningStrategy.PARALLEL,
    )

    def __init__(self,
                 output_dtype: torch.dtype,
                 *,
                 use_cute_dsl_rubin: bool = False) -> None:
        self.output_dtype = output_dtype
        self.use_cute_dsl_rubin = use_cute_dsl_rubin

    def unique_id(self) -> Tuple[torch.dtype, bool]:
        return (self.output_dtype, self.use_cute_dsl_rubin)

    def small_m_applies(self, inputs: List[Optional[torch.Tensor]]) -> bool:
        input, weight, _, block_scale = inputs
        return (self.weight_applies(input.shape[0], weight, block_scale)
                and input.dtype == torch.bfloat16 and input.is_contiguous()
                and input.data_ptr() % 16 == 0
                and input.shape[1] == weight.shape[1])

    def weight_applies(self, num_tokens: int, weight: torch.Tensor,
                       block_scale: Optional[torch.Tensor]) -> bool:
        if block_scale is None:
            return False
        from ..modules.low_m_gemm import lowm_fp8_mma_fits
        n, k = weight.shape
        # Row count first: it rejects every prefill-sized call.
        return (lowm_fp8_mma_fits(num_tokens, n, k)
                and self.output_dtype == torch.bfloat16
                and weight.dtype == torch.float8_e4m3fn
                and weight.is_contiguous() and n % 128 == 0 and k % 128 == 0
                and block_scale.shape == (n // 128, k // 128)
                and block_scale.is_contiguous())

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:
        return [-1, 0] if self.small_m_applies(inputs) else [-1]

    def forward(self,
                inputs: List[torch.Tensor],
                tactic: int = -1) -> torch.Tensor:
        input, weight, weight_scale, block_scale = inputs
        if tactic == -1:
            # The quantized candidate reuses its own tuning.
            with autotune(tune_mode=False):
                return self.run_quantized(input, weight, weight_scale)
        from ..modules.low_m_gemm import fp8_grouped_lowm
        return fp8_grouped_lowm(input, weight, block_scale, 0)

    def run_quantized(self, input: torch.Tensor, weight: torch.Tensor,
                      weight_scale: torch.Tensor) -> torch.Tensor:
        if self.use_cute_dsl_rubin:
            activation, activation_scale = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(
                input)
            return torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
                activation, weight, activation_scale, weight_scale)
        return torch.ops.trtllm.fp8_swap_ab_gemm(input,
                                                 weight,
                                                 weight_scale,
                                                 self.output_dtype,
                                                 disable_ue8m0_cast=True)


class RouterGemmRunner(TunableRunner):
    """FP32 router logits of BF16 activations and BF16 weights.

    Tactic -1 is ``dsv3_router_gemm_op`` (its per-shape kernel, else cuBLAS); tactic 0 runs the
    small-M warp-MMA kernel.
    """

    tuning_config = TuningConfig(
        dynamic_tensor_specs=(DynamicTensorSpec(0, 0, (1, 2, 4, 8, 16, 32, 64),
                                                next_positive_power_of_2), ),
        use_cold_l2_cache=True,
        distributed_tuning_strategy=DistributedTuningStrategy.PARALLEL,
    )

    def small_m_applies(self, inputs: List[torch.Tensor]) -> bool:
        from ..modules.low_m_gemm import lowm_fp8_mma_fits
        input, weight = inputs
        n, k = weight.shape
        return (input.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16
                and input.shape[1] == k and input.is_contiguous()
                and weight.is_contiguous() and input.data_ptr() % 16 == 0
                and weight.data_ptr() % 16 == 0
                and lowm_fp8_mma_fits(input.shape[0], n, k))

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:
        return [-1, 0] if self.small_m_applies(inputs) else [-1]

    def forward(self,
                inputs: List[torch.Tensor],
                tactic: int = -1) -> torch.Tensor:
        input, weight = inputs
        if tactic == -1:
            return torch.ops.trtllm.dsv3_router_gemm_op(input,
                                                        weight.t(),
                                                        bias=None,
                                                        out_dtype=torch.float32)
        from ..modules.low_m_gemm import bf16_lowm_linear
        return bf16_lowm_linear(input, weight, torch.float32)


def _sm103_router_bucket(m: int) -> int:
    # Isolate M=6 without rounding a five-row call up to a native-only shape.
    return m if m in (5, 6) else next_positive_power_of_2(m)


class Sm103RouterGemmRunner(RouterGemmRunner):
    """Profile the native tactic at exactly two and six rows, retaining both alternatives."""

    tuning_config = replace(RouterGemmRunner.tuning_config,
                            dynamic_tensor_specs=(DynamicTensorSpec(
                                0, 0, (1, 2, 4, 5, 6, 8, 16, 32, 64),
                                _sm103_router_bucket), ))

    @staticmethod
    def _native_applies(inputs: List[torch.Tensor]) -> bool:
        x, weight = inputs
        return (weight.shape == (384, 5120) and weight.dtype == torch.bfloat16
                and sm103_router_supported(x, weight))

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:
        tactics = super().get_valid_tactics(inputs, profile, **kwargs)
        if self._native_applies(inputs):
            tactics.append(1)
        return tactics

    def forward(self,
                inputs: List[torch.Tensor],
                tactic: int = -1) -> torch.Tensor:
        if tactic == 1:
            # Cached tactics can outlive the alignment or PDL setting used to tune them.
            if self._native_applies(inputs):
                return torch.ops.trtllm.low_m_router_sm103(*inputs)
            tactic = 0 if self.small_m_applies(inputs) else -1
        return super().forward(inputs, tactic)


_ROUTER_GEMM_AUTOTUNED_OP = "trtllm::router_gemm_autotuned::gemm"


def small_m_applies_on_tuning_group(
        runner: Union[FP8BlockScaleGemmRunner, RouterGemmRunner,
                      "FP8BlockScaleSwigluGemmRunner"],
        inputs: List[Optional[torch.Tensor]]) -> bool:
    """``runner.small_m_applies(inputs)``; while tuning, on every rank of the tuning group, whose
    ``choose_one`` all-gathers and so must run on all of them or none."""
    applies = runner.small_m_applies(inputs)
    tuner = AutoTuner.get()
    if tuner.is_tuning_mode and tuner._needs_rank_agreement(
            runner.tuning_config.distributed_tuning_strategy):
        applies = all(tuner._dist.tp_cp_allgather(obj=bool(applies)))
    return applies


def router_gemm_autotuned(input: torch.Tensor,
                          weight: torch.Tensor,
                          *,
                          use_sm103_low_m: bool = False) -> torch.Tensor:
    """FP32 ``input @ weight.T`` for an MoE router on this bucket's faster kernel.

    ``use_sm103_low_m`` opts DeepSeek V4.1 into the PDL-only SM103 candidate
    and its separate tuning buckets. Other models keep their existing cache keys.
    """
    if is_torch_compiling() or (use_sm103_low_m
                                and torch.compiler.is_compiling()):
        return torch.ops.trtllm.dsv3_router_gemm_op(input,
                                                    weight.t(),
                                                    bias=None,
                                                    out_dtype=torch.float32)
    tuner = AutoTuner.get()
    if not tuner.is_tuning_mode and not (0 < input.shape[0] <=
                                         LOWM_FP8_MMA_MAX_M):
        return torch.ops.trtllm.dsv3_router_gemm_op(input,
                                                    weight.t(),
                                                    bias=None,
                                                    out_dtype=torch.float32)
    op = _ROUTER_GEMM_AUTOTUNED_OP
    runner = RouterGemmRunner()
    if use_sm103_low_m and weight.shape == (384, 5120):
        if sm103_mhc_build_available(input.device) and get_env_enable_pdl():
            runner = Sm103RouterGemmRunner()
            op += "::sm103"
    inputs = [input, weight]
    capturing = (use_sm103_low_m and input.is_cuda
                 and torch.cuda.is_current_stream_capturing())
    # Graph capture cannot run tuning collectives or start another capture.
    applies = (runner.small_m_applies(inputs) if capturing else
               small_m_applies_on_tuning_group(runner, inputs))
    if not applies:
        return runner(inputs)
    _, tactic = tuner.choose_one(op, [runner],
                                 runner.tuning_config,
                                 inputs,
                                 lookup_only=capturing)
    if tactic == 1 and isinstance(runner, Sm103RouterGemmRunner):
        return runner(inputs, tactic=1)
    return runner(inputs, tactic=tactic if tactic in (-1, 0) else -1)


_FP8_BLOCK_SCALE_GEMM_AUTOTUNED_OP = "trtllm::fp8_block_scale_gemm_autotuned::gemm"


class FP8BlockScaleSwigluGemmRunner(TunableRunner):
    """SwiGLU of a gate_up output, then its 128x128 block-scaled FP8 down projection.

    Tactic -1 fuses SwiGLU with the 1x128 FP8 quantization and runs the configured backend;
    tactic 0 runs SwiGLU to BF16 and the small-M kernel. Each tactic times its own activation.
    """

    tuning_config = FP8BlockScaleGemmRunner.tuning_config

    def __init__(self,
                 swiglu_limit: Optional[float],
                 *,
                 use_cute_dsl_rubin: bool = False) -> None:
        self.swiglu_limit = swiglu_limit
        self.use_cute_dsl_rubin = use_cute_dsl_rubin

    def unique_id(self) -> Tuple[Optional[float], bool]:
        return (self.swiglu_limit, self.use_cute_dsl_rubin)

    def small_m_applies(self, inputs: List[Optional[torch.Tensor]]) -> bool:
        gate_up, weight, _, block_scale = inputs
        return (FP8BlockScaleGemmRunner(torch.bfloat16).weight_applies(
            gate_up.shape[0], weight, block_scale)
                and gate_up.dtype == torch.bfloat16
                and gate_up.shape[1] == 2 * weight.shape[1])

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:
        return [-1, 0] if self.small_m_applies(inputs) else [-1]

    def forward(self,
                inputs: List[torch.Tensor],
                tactic: int = -1) -> torch.Tensor:
        gate_up, weight, weight_scale, block_scale = inputs
        if tactic == -1:
            # The quantized candidate reuses its own tuning.
            with autotune(tune_mode=False):
                return self.run_quantized(gate_up, weight, weight_scale)
        from ..modules.low_m_gemm import fp8_grouped_lowm
        from ..modules.swiglu import swiglu
        return fp8_grouped_lowm(swiglu(gate_up, swiglu_limit=self.swiglu_limit),
                                weight, block_scale, 0)

    def run_quantized(self, gate_up: torch.Tensor, weight: torch.Tensor,
                      weight_scale: torch.Tensor) -> torch.Tensor:
        activation, activation_scale = (
            torch.ops.trtllm.silu_and_mul_fp8_quantize_1x128_packed_ue8m0(
                gate_up, self.swiglu_limit, self.use_cute_dsl_rubin))
        if self.use_cute_dsl_rubin:
            return torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
                activation, weight, activation_scale, weight_scale)
        return torch.ops.trtllm.fp8_prequantized_swap_ab_gemm(
            activation,
            activation_scale,
            weight,
            weight_scale,
            disable_ue8m0_cast=True)


_FP8_BLOCK_SCALE_SWIGLU_GEMM_AUTOTUNED_OP = (
    "trtllm::fp8_block_scale_swiglu_gemm_autotuned::gemm")


def fp8_block_scale_swiglu_prefers_bf16(
        gate_up: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        block_scale: Optional[torch.Tensor],
        swiglu_limit: Optional[float],
        *,
        use_cute_dsl_rubin: bool = False) -> bool:
    """Whether SwiGLU of ``gate_up`` should feed this down projection BF16 rows (the small-M
    kernel) rather than its fused FP8 quantization for the configured backend.

    While tuning, races both paths for the batch and returns True, so the BF16 GEMM race of
    the down projection is tuned as well.
    """
    tuner = AutoTuner.get()
    if not tuner.is_tuning_mode and (
            block_scale is None
            or not (0 < gate_up.shape[0] <= LOWM_FP8_MMA_MAX_M)):
        return False
    runner = FP8BlockScaleSwigluGemmRunner(
        swiglu_limit, use_cute_dsl_rubin=use_cute_dsl_rubin)
    inputs = [gate_up, weight, weight_scale, block_scale]
    if not small_m_applies_on_tuning_group(runner, inputs):
        return False
    if tuner.is_tuning_mode:
        # Tunes and compiles the quantized candidate before the race.
        runner.run_quantized(gate_up, weight, weight_scale)
        tuner.choose_one(_FP8_BLOCK_SCALE_SWIGLU_GEMM_AUTOTUNED_OP, [runner],
                         runner.tuning_config, inputs)
        return True
    hit, _, tactic, _ = tuner.profiling_cache.search_cache(
        _FP8_BLOCK_SCALE_SWIGLU_GEMM_AUTOTUNED_OP, [runner],
        tuple(tensor.size() for tensor in inputs), runner.tuning_config)
    return hit and tactic == 0


def fp8_block_scale_gemm_autotuned(
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        block_scale: Optional[torch.Tensor],
        *,
        use_cute_dsl_rubin: bool = False) -> torch.Tensor:
    """BF16 ``input @ dequant(weight).T`` on this bucket's faster path: quantize + GEMM or
    the small-M kernel. ``weight_scale`` uses the configured backend's layout, ``block_scale``
    holds FP32 ``[N/128, K/128]`` scales (None: quantized backend only)."""
    runner = FP8BlockScaleGemmRunner(torch.bfloat16,
                                     use_cute_dsl_rubin=use_cute_dsl_rubin)
    inputs = [input, weight, weight_scale, block_scale]
    if not small_m_applies_on_tuning_group(runner, inputs):
        return runner.run_quantized(input, weight, weight_scale)
    tuner = AutoTuner.get()
    if tuner.is_tuning_mode:
        # Tunes and compiles the quantized candidate before the race.
        runner.run_quantized(input, weight, weight_scale)
    _, tactic = tuner.choose_one(_FP8_BLOCK_SCALE_GEMM_AUTOTUNED_OP, [runner],
                                 runner.tuning_config, inputs)
    # A cache written for another tactic space falls back to the quantized backend.
    return runner(inputs, tactic=tactic if tactic in (-1, 0) else -1)


# The runner is used to trigger deepgemm jit during autotune. Only Hopper has
# work to do: on SM100 this GEMM dispatches to TrtllmGenGemmRunner's prebuilt
# cubins and compiles nothing.
class Fp8BlockScalingGemmRunner(TunableRunner):
    # Without exclude_from_cache, a warm disk cache short-circuits tuning and
    # the JIT warmup never runs. The warmup stays serial (no
    # parallel_jit_warmup): on Hopper the kernels come from the C++ DeepGEMM
    # JIT in cpp/include/tensorrt_llm/deep_gemm, whose runtime cache is not
    # safe to use from several threads, and the op runs without the GIL.
    tuning_config = TuningConfig(
        dynamic_tensor_specs=(DynamicTensorSpec(
            0, 0, deep_gemm_jit_warmup_buckets), ),
        tune_max_num_tokens=4096,
        exclude_from_cache=True,
    )

    def get_valid_tactics(
        self,
        inputs: List[torch.Tensor],
        profile: OptimizationProfile,
    ) -> List[int]:
        return [0]

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: int = -1,
    ) -> torch.Tensor:
        a, b, a_scale, b_scale = inputs
        return torch.ops.trtllm.fp8_block_scaling_gemm_impl(
            a, b, a_scale, b_scale)


def _fp8_block_scaling_gemm_sm100_constraint(inputs: List[List[int]]) -> int:
    return inputs[0][0]


def _fp8_block_scaling_gemm_sm120_constraint(inputs: List[List[int]]) -> int:
    # SM120 activation scales are [padded_m, k // 512].
    return fp4_utils.pad_up(inputs[0][0], 4)


def _fp8_quantize_1x128_sm90_constraint(inputs: List[List[int]]) -> int:
    # The implementation aligns with the fp8_quantize_1x128 custom op.
    pad_m = fp4_utils.pad_up(inputs[0][0], 4)
    blocked_n = (inputs[0][1] + 127) // 128
    return fp4_utils.pad_up(pad_m * blocked_n * 4, 128) // 4


@lru_cache(maxsize=None)
def _get_fp8_block_scaling_gemm_constraint_spec(
        sm_version: int) -> Tuple[ConstraintSpec, ...]:
    if is_sm_120f(sm_version):
        return (ConstraintSpec(2, 0,
                               _fp8_block_scaling_gemm_sm120_constraint), )
    if is_sm_100f(sm_version):
        return (ConstraintSpec(2, 1,
                               _fp8_block_scaling_gemm_sm100_constraint), )
    if sm_version in (89, 90):
        return (ConstraintSpec(2, 0, _fp8_quantize_1x128_sm90_constraint), )

    raise NotImplementedError(f"Unsupported GPU architecture: {sm_version}")


def get_fp8_block_scaling_gemm_constraint_spec() -> Tuple[ConstraintSpec, ...]:
    return _get_fp8_block_scaling_gemm_constraint_spec(get_sm_version())


@torch.library.custom_op("trtllm::fp8_block_scaling_gemm", mutates_args=())
def fp8_block_scaling_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    tune_max_num_tokens: int = 4096,
) -> torch.Tensor:
    tuner = AutoTuner.get()
    fp8_block_scaling_gemm_runner = Fp8BlockScalingGemmRunner()
    Fp8BlockScalingGemmRunner.tuning_config.tune_max_num_tokens = tune_max_num_tokens

    Fp8BlockScalingGemmRunner.tuning_config.constraint_specs = get_fp8_block_scaling_gemm_constraint_spec(
    )

    _, best_tactic = tuner.choose_one(
        "trtllm::fp8_block_scaling_gemm",
        [fp8_block_scaling_gemm_runner],
        Fp8BlockScalingGemmRunner.tuning_config,
        [a, b, a_scale, b_scale],
    )
    return fp8_block_scaling_gemm_runner(
        inputs=[a, b, a_scale, b_scale],
        tactic=best_tactic,
    )


@fp8_block_scaling_gemm.register_fake
def _(a, b, a_scale, b_scale, tune_max_num_tokens=4096):
    m = a.shape[0]
    n = b.shape[0]
    return a.new_empty((m, n), dtype=torch.bfloat16)


@fast_custom_op("trtllm::silu_and_mul", mutates_args=(), device_types=None)
def silu_and_mul(x: torch.Tensor,
                 scale: Optional[torch.Tensor] = None,
                 dtype: Optional[torch.dtype] = None,
                 swiglu_limit: Optional[float] = None,
                 swiglu_alpha: Optional[float] = None,
                 swiglu_beta: Optional[float] = None) -> torch.Tensor:
    b, n = x.shape

    assert n % 2 == 0
    d = n // 2

    o_dtype = dtype or x.dtype
    o = torch.empty((b, d), dtype=o_dtype, device=x.device)

    def grid(meta: Mapping[str, int]) -> tuple[int, int]:
        return (b, triton.cdiv(d, meta["BLOCK_SIZE"]))

    silu_and_mul_kernel[grid](
        o_ptr=o,
        o_stride=o.stride(0),
        o_scale_ptr=scale,
        x_ptr=x,
        x_stride=x.stride(0),
        d=d,
        swiglu_limit=swiglu_limit or 0.0,
        swiglu_alpha=swiglu_alpha if swiglu_alpha is not None else 1.0,
        swiglu_beta=swiglu_beta if swiglu_beta is not None else 0.0,
        BLOCK_SIZE=1024,
        HAS_O_SCALE=scale is not None,
        HAS_SWIGLU_LIMIT=swiglu_limit is not None and swiglu_limit > 0.0,
    )

    return o


@silu_and_mul.register_fake
def _(
    x: torch.Tensor,
    scale: Optional[torch.Tensor] = None,
    dtype: Optional[torch.dtype] = None,
    swiglu_limit: Optional[float] = None,
    swiglu_alpha: Optional[float] = None,
    swiglu_beta: Optional[float] = None,
) -> torch.Tensor:
    b, n = x.shape

    assert n % 2 == 0
    d = n // 2

    o_dtype = dtype or x.dtype
    return x.new_empty((b, d), dtype=o_dtype)


# Launch parameters for silu_and_mul_2in_kernel, keyed on SM version, as
# (block_elements, num_warps) per output dtype. ``block_elements`` is how many
# elements one Triton program handles -- Triton's BLOCK_SIZE -- not a thread
# count; threads are num_warps * 32.
#
# The output dtype sets the read/write balance: an FP8 output writes one byte
# per element where BF16 writes two, leaving the FP8 case more read-dominated
# and better served by more elements in flight. From a sweep over block_elements
# {1024..8192} x num_warps {2, 4, 8} at the Cosmos3 shapes on sm_100, FP8 output
# was ~5% faster at 4096 than at 2048, while the BF16 candidates tied within
# 0.6%. An sm_103 sweep landed within 0.4% of the same configuration, so it
# shares the row rather than carrying a copy.
_SILU_AND_MUL_2IN_LAUNCH_PARAMS = {
    100: {
        torch.float8_e4m3fn: (4096, 4),
        None: (2048, 4)
    },
}
_SILU_AND_MUL_2IN_LAUNCH_PARAMS[103] = _SILU_AND_MUL_2IN_LAUNCH_PARAMS[100]
# Untuned SM versions borrow this row. They are not rejected and no performance
# claim is made for them; tune one by adding its own entry above.
_SILU_AND_MUL_2IN_FALLBACK_SM = 100


@lru_cache(maxsize=None)
def _silu_and_mul_2in_launch_params(sm_version: int,
                                    out_dtype: torch.dtype) -> Tuple[int, int]:
    row = _SILU_AND_MUL_2IN_LAUNCH_PARAMS.get(
        sm_version,
        _SILU_AND_MUL_2IN_LAUNCH_PARAMS[_SILU_AND_MUL_2IN_FALLBACK_SM])
    return row.get(out_dtype, row[None])


@torch.library.custom_op("trtllm::silu_and_mul_2in", mutates_args=())
def silu_and_mul_2in(gate: torch.Tensor,
                     up: torch.Tensor,
                     scale: Optional[torch.Tensor] = None,
                     dtype: Optional[torch.dtype] = None,
                     swiglu_limit: Optional[float] = None,
                     swiglu_alpha: Optional[float] = None,
                     swiglu_beta: Optional[float] = None) -> torch.Tensor:
    """silu_and_mul for gate and up held in separate tensors.

    Equivalent to silu_and_mul(cat([gate, up], -1), ...) with no concatenation.
    """
    # Rank-agnostic: the kernel walks a flat run of numel() elements, so any
    # matching contiguous shape works. Models carry rank-3 [batch, seq, hidden]
    # activations, and requiring rank 2 here would force callers to reshape.
    # Raises rather than asserts: assert statements are not emitted under
    # `python -O`, and every condition below is one the kernel cannot detect for
    # itself. Skipping them does not surface an error later, it reads the wrong
    # memory and returns plausible garbage.
    if gate.shape != up.shape:
        raise ValueError(
            f"gate and up must have the same shape, got {tuple(gate.shape)} and "
            f"{tuple(up.shape)}")
    if gate.dtype != up.dtype:
        raise ValueError(
            f"gate and up must have the same dtype, got {gate.dtype} and {up.dtype}"
        )
    if gate.device != up.device:
        raise ValueError(
            f"gate and up must be on the same device, got {gate.device} and "
            f"{up.device}")
    # The kernel indexes both operands as flat contiguous runs, so a strided
    # view would read the wrong addresses and silently return garbage. Linear
    # outputs are contiguous; reject anything else rather than copying.
    if not (gate.is_contiguous() and up.is_contiguous()):
        raise ValueError(
            f"gate and up must be contiguous, got strides {gate.stride()} and "
            f"{up.stride()} for shape {tuple(gate.shape)}")

    o_dtype = dtype or gate.dtype
    o = torch.empty(gate.shape, dtype=o_dtype, device=gate.device)

    block_elements, num_warps = _silu_and_mul_2in_launch_params(
        get_sm_version(), o_dtype)
    n_elements = gate.numel()

    silu_and_mul_2in_kernel[(triton.cdiv(n_elements, block_elements), )](
        o_ptr=o,
        o_scale_ptr=scale,
        gate_ptr=gate,
        up_ptr=up,
        n_elements=n_elements,
        swiglu_limit=swiglu_limit or 0.0,
        swiglu_alpha=swiglu_alpha if swiglu_alpha is not None else 1.0,
        swiglu_beta=swiglu_beta if swiglu_beta is not None else 0.0,
        BLOCK_SIZE=block_elements,
        HAS_O_SCALE=scale is not None,
        HAS_SWIGLU_LIMIT=swiglu_limit is not None and swiglu_limit > 0.0,
        num_warps=num_warps,
    )

    return o


@silu_and_mul_2in.register_fake
def _(
    gate: torch.Tensor,
    up: torch.Tensor,
    scale: Optional[torch.Tensor] = None,
    dtype: Optional[torch.dtype] = None,
    swiglu_limit: Optional[float] = None,
    swiglu_alpha: Optional[float] = None,
    swiglu_beta: Optional[float] = None,
) -> torch.Tensor:
    o_dtype = dtype or gate.dtype
    return gate.new_empty(gate.shape, dtype=o_dtype)


# The AllReduce tuner profiles NCCL_SYMMETRIC by pre-allocating two NCCL window buffers of [2 x max_num_tokens, hidden]
# (plus registration) inside the memory-profiling warm-up, so they shrink the KV pool even where NCCL_SYMMETRIC never
# wins (agg TP2: only NCCL / ONESHOT are picked; ~1.24 GiB per rank of KV, GEMM-AR 803388).
# TRTLLM_AR_TUNE_NCCL_SYMMETRIC=0 leaves it out of the candidates (no windows) and makes plain NCCL the cache-miss
# fallback; the default keeps stock behavior.
_AR_TUNE_NCCL_SYMMETRIC = os.environ.get("TRTLLM_AR_TUNE_NCCL_SYMMETRIC",
                                         "1") == "1"
_AR_TUNE_NCCL_SYMMETRIC_LOGGED = False


class AllReduceRunner(TunableRunner):
    _prealloc_lock: ClassVar[threading.Lock] = threading.Lock()
    # Set from AllReduce.__init__ via extra_attrs when the model is built.
    _prealloc_max_num_tokens: ClassVar[Optional[int]] = None
    _prealloc_hidden_size: ClassVar[Optional[int]] = None
    _prealloc_dtype: ClassVar[Optional[torch.dtype]] = None
    # Populate buckets at engine configuration or first standalone use, not import.
    tuning_config = TuningConfig(
        constraint_specs=(ConstraintSpec(1, 0, lambda shapes: shapes[0][0]), ),
        distributed_tuning_strategy=DistributedTuningStrategy.MERGE,
    )

    @classmethod
    def configure_tuning_buckets(cls, max_num_tokens: int) -> None:
        """Set the process-wide profiling range before warmup and graph capture."""
        cls._set_tuning_buckets(
            torch.ops.trtllm.configure_allreduce_tuning_buckets(max_num_tokens))

    @classmethod
    def _set_tuning_buckets(cls, buckets: List[int]) -> None:
        cls.tuning_config = replace(
            cls.tuning_config,
            dynamic_tensor_specs=(DynamicTensorSpec(
                0, 0, tuple(buckets),
                torch.ops.trtllm.map_to_allreduce_tuning_bucket.default), ),
            tune_max_num_tokens=buckets[-1],
        )

    def __init__(
        self,
        tp_size: int,
        group: List[int],
        input_dtype: torch.dtype,
        op: int,
        eps: float,
        trigger_completion_at_end: bool,
        input_uses_nccl_window: bool = False,
        exclude_nccl_symmetric: bool = False,
    ):
        """``exclude_nccl_symmetric``: NCCL_SYMMETRIC is neither tuned nor run (plain NCCL instead)."""
        if not self.tuning_config.dynamic_tensor_specs:
            self._set_tuning_buckets(
                torch.ops.trtllm.get_allreduce_tuning_buckets())
        self.tp_size = tp_size
        self.op = op
        self.group = group
        self.input_dtype = input_dtype
        self.eps = eps
        self.trigger_completion_at_end = trigger_completion_at_end
        self.input_uses_nccl_window = input_uses_nccl_window
        self.exclude_nccl_symmetric = exclude_nccl_symmetric

    def unique_id(
        self
    ) -> Tuple[int, Tuple[int, ...], torch.dtype, int, bool, bool, Tuple[int,
                                                                         ...]]:
        return (
            self.tp_size,
            # Keep Python cache entries aligned with the native tactic cache:
            # groups with the same size can use distinct communicators/topologies.
            tuple(self.group),
            self.input_dtype,
            self.op,
            self.input_uses_nccl_window,
            self.exclude_nccl_symmetric or not _AR_TUNE_NCCL_SYMMETRIC,
            # A hit from a shorter profiling range must not skip the new buckets.
            tuple(self.tuning_config.dynamic_tensor_specs[0].gen_tuning_buckets
                  ),
        )

    @classmethod
    def _maybe_preallocate_buffers(cls,
                                   input_tensor: torch.Tensor,
                                   group: List[int],
                                   do_preparation: bool = False,
                                   max_num_tokens: Optional[int] = None,
                                   hidden_size: Optional[int] = None,
                                   dtype: Optional[torch.dtype] = None) -> None:
        if not do_preparation:
            return
        if not hasattr(torch.ops.trtllm, "preallocate_nccl_window_buffer"):
            return
        preallocate = getattr(torch.ops.trtllm.preallocate_nccl_window_buffer,
                              "bytes", None)
        if preallocate is None:
            return
        if input_tensor.numel() == 0 or input_tensor.size(0) == 0:
            return
        # Size the windows from model metadata without allocating a dummy tensor.
        # The existing input tensor supplies the custom op's CUDA dispatch key.
        if max_num_tokens is not None and hidden_size is not None:
            prealloc_dtype = dtype if dtype is not None else input_tensor.dtype
            element_size = prealloc_dtype.itemsize
            buffer_size = 2 * max_num_tokens * hidden_size * element_size
        else:
            buffer_size = input_tensor.numel() * input_tensor.element_size()
        if buffer_size <= 0:
            return
        with cls._prealloc_lock:
            logger.debug(
                "[tunable_allreduce] Pre-allocating NCCL window buffers: "
                "bytes=%d group=%s", buffer_size, list(group))
            # The native allocator reuses eligible buffers and replenishes those
            # claimed by another graph pool. Prior success does not imply availability.
            preallocate(input_tensor, group, 2, buffer_size)

    def get_valid_tactics(
        self,
        inputs: List[torch.Tensor],
        profile: OptimizationProfile,
        **kwargs,
    ) -> List[int]:
        global _AR_TUNE_NCCL_SYMMETRIC_LOGGED
        valid_strategies = [AllReduceStrategy.NCCL.value]
        if _AR_TUNE_NCCL_SYMMETRIC:
            valid_strategies.insert(0, AllReduceStrategy.NCCL_SYMMETRIC.value)
        elif not _AR_TUNE_NCCL_SYMMETRIC_LOGGED:
            _AR_TUNE_NCCL_SYMMETRIC_LOGGED = True
            logger.info(
                "[tunable_allreduce] AR tuner: NCCL_SYMMETRIC left out (no NCCL window buffers "
                "pre-allocated); cache-miss fallback is NCCL (TRTLLM_AR_TUNE_NCCL_SYMMETRIC=0)"
            )
        if self.exclude_nccl_symmetric:
            valid_strategies = [AllReduceStrategy.NCCL.value]
        # Fallback in allreduceOp is set to NCCL_SYMMETRIC as default
        # So we need to check if the workspace size is too large to avoid hanging.
        workspace_size = inputs[0].numel() * inputs[0].element_size()
        max_workspace_size = CustomAllReduceHelper.max_workspace_size_auto(
            self.tp_size,
            support_deterministic=False,
        )
        if workspace_size > max_workspace_size:
            return valid_strategies

        valid_strategies.append(AllReduceStrategy.ONESHOT.value)

        # Additional restrictions for TWOSHOT strategy
        if inputs[0].shape[0] >= self.tp_size:
            valid_strategies.append(AllReduceStrategy.TWOSHOT.value)

        return valid_strategies

    def _register_native_tactics(self, inputs: List[torch.Tensor]) -> None:
        input, residual, norm_weight, scale, bias, workspace = inputs
        custom_op = "trtllm::tunable_allreduce::allreduce"
        tuning_buckets = self.tuning_config.dynamic_tensor_specs[
            0].gen_tuning_buckets
        tuner = AutoTuner.get()
        cache = tuner.profiling_cache
        input_shapes = tuple(tuner._get_input_sizes(inputs))
        # Look up the configured allreduce buckets directly instead of
        # scanning unrelated custom-op and profile entries in the full cache.
        for bucket in tuning_buckets:
            bucket_input_shapes = list(input_shapes)
            bucket_input_shapes[0] = torch.Size((bucket, *input_shapes[0][1:]))
            cache_key = cache.get_cache_key(
                custom_op,
                self,
                tuple(bucket_input_shapes),
                self.tuning_config,
                apply_map_to_tuning_buckets=False,
            )
            cache_entry = cache.cache.get(cache_key)
            if cache_entry is None:
                continue
            _, tactic, _ = cache_entry
            if ((self.exclude_nccl_symmetric or not _AR_TUNE_NCCL_SYMMETRIC)
                    and tactic == AllReduceStrategy.NCCL_SYMMETRIC.value):
                tactic = AllReduceStrategy.NCCL.value
            torch.ops.trtllm.register_allreduce_tactic(input, residual,
                                                       norm_weight, scale, bias,
                                                       workspace, self.group,
                                                       self.op, bucket,
                                                       int(tactic))

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: int = -1,
        do_preparation: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        input, residual, norm_weight, scale, bias, workspace = inputs
        if do_preparation:
            valid_tactics = self.get_valid_tactics(inputs,
                                                   OptimizationProfile(),
                                                   **kwargs)
            if AllReduceStrategy.NCCL_SYMMETRIC.value in valid_tactics:
                self._maybe_preallocate_buffers(
                    input,
                    self.group,
                    do_preparation=True,
                    max_num_tokens=AllReduceRunner._prealloc_max_num_tokens,
                    hidden_size=AllReduceRunner._prealloc_hidden_size,
                    dtype=AllReduceRunner._prealloc_dtype,
                )
            return input
        if tactic == -1:
            # tactic == -1 means the autotuner cache missed for this shape.
            # Honor the environment policy; asymmetric ncclMemAlloc failures are handled
            # by a cross-rank barrier in NCCLWindowAllocator which falls back
            # to plain NCCL.
            tactic = (AllReduceStrategy.NCCL_SYMMETRIC.value if
                      _AR_TUNE_NCCL_SYMMETRIC else AllReduceStrategy.NCCL.value)
        if ((self.exclude_nccl_symmetric or not _AR_TUNE_NCCL_SYMMETRIC)
                and tactic == AllReduceStrategy.NCCL_SYMMETRIC.value):
            tactic = AllReduceStrategy.NCCL.value

        return torch.ops.trtllm.allreduce(
            input,
            residual,
            norm_weight,
            scale,
            bias,
            workspace,
            self.group,
            tactic,
            self.op,
            self.eps,
            self.trigger_completion_at_end,
        )


@torch.library.register_fake("trtllm::preallocate_nccl_window_buffer")
def _(
    input: torch.Tensor,
    group: List[int],
    count: int,
) -> None:
    return None


@torch.library.register_fake("trtllm::preallocate_nccl_window_buffer.bytes")
def _(
    input: torch.Tensor,
    group: List[int],
    count: int,
    size_bytes: int,
) -> bool:
    return False


@torch.library.register_fake("trtllm::begin_nccl_window_tensor_scope")
def _(inputs: List[torch.Tensor]) -> None:
    return None


@torch.library.register_fake("trtllm::end_nccl_window_tensor_scope")
def _(inputs: List[torch.Tensor], outputs: List[torch.Tensor],
      failed: bool) -> None:
    return None


@torch.library.register_fake("trtllm::release_nccl_window_tensor_scope_leases")
def _fake_release_nccl_window_tensor_scope_leases(
    inputs: List[torch.Tensor],
    outputs: List[torch.Tensor],
) -> None:
    return None


# These operations modify host-side allocator state. Ordered effects keep the
# runtime boundaries in AOT graphs without marking model tensors as mutable.
_NCCL_WINDOW_EFFECT_HANDLES = (
    _register_effectful_op(
        torch.ops.trtllm.begin_nccl_window_tensor_scope.default,
        _EffectType.ORDERED,
    ),
    _register_effectful_op(
        torch.ops.trtllm.end_nccl_window_tensor_scope.default,
        _EffectType.ORDERED,
    ),
)


# Host-side predicate for custom-op implementations only. Do not call this
# directly from model forward code or compiled graphs; it returns a Python bool
# and is intended only to let another custom op gate its setup logic.
@torch.library.register_fake("trtllm::is_nccl_window_buffer")
def _(input: torch.Tensor, group: List[int]) -> bool:
    raise AssertionError(
        "trtllm::is_nccl_window_buffer should only be called inside another "
        "custom op runtime implementation, not from fake/tracing execution.")


@torch.library.custom_op("trtllm::tunable_allreduce", mutates_args=())
def tunable_allreduce(
    input: torch.Tensor,
    residual: Optional[torch.Tensor],
    norm_weight: Optional[torch.Tensor],
    scale: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    workspace: Optional[torch.Tensor],
    group: List[int],
    strategy: int,
    op: int,
    eps: float,
    trigger_completion_at_end: bool,
    exclude_nccl_symmetric: bool = False,
) -> List[torch.Tensor]:

    tuner = AutoTuner.get()
    group_list = list(group)

    def _uses_nccl_symmetric_memory_window(input_tensor: torch.Tensor) -> bool:
        # Keep is_nccl_window_buffer scoped inside this custom op. Calling it
        # from normal model code would expose a host-side bool predicate to the
        # graph instead of using it only to configure autotune execution.
        return (isinstance(input_tensor, torch.Tensor) and input_tensor.is_cuda
                and torch.ops.trtllm.is_nccl_window_buffer(
                    input_tensor, group_list))

    input_uses_nccl_window = _uses_nccl_symmetric_memory_window(input)
    allreduce_runner = AllReduceRunner(
        len(group),
        group,
        input.dtype,
        op,
        eps,
        trigger_completion_at_end,
        input_uses_nccl_window,
        exclude_nccl_symmetric,
    )

    def _inputs_pre_hook_register_nccl_symmetric_memory_window(
            inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        if not inputs:
            return inputs
        input_tensor = inputs[0]
        if not input_uses_nccl_window:
            return inputs
        if not isinstance(input_tensor,
                          torch.Tensor) or not input_tensor.is_cuda:
            return inputs
        nccl_symmetric_memory_window_tensor, actual_kind = torch.ops.trtllm.allocate_output(
            input_tensor, int(BufferKind.NCCL_WINDOW), group_list)
        if actual_kind != int(BufferKind.NCCL_WINDOW):
            return inputs
        nccl_symmetric_memory_window_tensor.copy_(input_tensor)
        new_inputs = list(inputs)
        new_inputs[0] = nccl_symmetric_memory_window_tensor
        return new_inputs

    tuning_config = allreduce_runner.tuning_config
    if input_uses_nccl_window:
        tuning_config = replace(
            allreduce_runner.tuning_config,
            inputs_pre_hook=
            _inputs_pre_hook_register_nccl_symmetric_memory_window)

    inputs = [input, residual, norm_weight, scale, bias, workspace]
    _, best_tactic = tuner.choose_one(
        "trtllm::tunable_allreduce::allreduce",
        [allreduce_runner],
        tuning_config,
        inputs,
    )
    allreduce_runner._register_native_tactics(inputs)

    return allreduce_runner(inputs, tactic=best_tactic)


@tunable_allreduce.register_fake
def _(
    input: torch.Tensor,
    residual: Optional[torch.Tensor],
    norm_weight: Optional[torch.Tensor],
    scale: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    workspace: Optional[torch.Tensor],
    group: List[int],
    strategy: int,
    op: int,
    eps: float,
    trigger_completion_at_end: bool,
    exclude_nccl_symmetric: bool = False,
) -> List[torch.Tensor]:
    if op == int(AllReduceFusionOp.NONE):
        return [torch.empty_like(input)]
    elif op == int(AllReduceFusionOp.RESIDUAL_RMS_NORM):
        norm_out = torch.empty_like(input)
        residual_out = torch.empty_like(input)
        return [norm_out, residual_out]
    elif op == int(AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_FP8):
        quant_out = torch.empty_like(input, dtype=torch.float8_e4m3fn)
        residual_out = torch.empty_like(input)
        return [quant_out, residual_out]
    elif op == int(AllReduceFusionOp.RESIDUAL_RMS_NORM_OUT_QUANT_FP8):
        norm_out = torch.empty_like(input)
        quant_out = torch.empty_like(input, dtype=torch.float8_e4m3fn)
        residual_out = torch.empty_like(input)
        return [norm_out, quant_out, residual_out]
    elif op == int(AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_NVFP4):
        fp4_shape, scale_shape = fp4_utils.get_fp4_shape(input.shape, 16)
        quant_fp4 = input.new_empty(fp4_shape, dtype=torch.uint8)
        scale_fp4 = input.new_empty(scale_shape, dtype=torch.uint8)
        residual_out = torch.empty_like(input)
        return [quant_fp4, scale_fp4, residual_out]
    elif op == int(AllReduceFusionOp.RESIDUAL_RMS_NORM_OUT_QUANT_NVFP4):
        fp4_shape, scale_shape = fp4_utils.get_fp4_shape(input.shape, 16)
        quant_fp4 = input.new_empty(fp4_shape, dtype=torch.uint8)
        scale_fp4 = input.new_empty(scale_shape, dtype=torch.uint8)
        norm_out = torch.empty_like(input)
        residual_out = torch.empty_like(input)
        return [norm_out, quant_fp4, scale_fp4, residual_out]
    else:
        return [torch.empty_like(input)]


def get_event(event_idx: int):
    from ..utils import get_model_extra_attrs
    extra_attrs = get_model_extra_attrs()
    assert "events" in extra_attrs, "Missing Event Book"
    return extra_attrs["events"]()[event_idx]


def get_stream(stream_id: int):
    from ..utils import get_model_extra_attrs
    extra_attrs = get_model_extra_attrs()
    if stream_id == 0:
        return extra_attrs["global_stream"]
    assert "aux_streams" in extra_attrs, "Missing Aux Streams"
    return extra_attrs["aux_streams"]()[stream_id - 1]


@torch.library.custom_op("trtllm::set_stream", mutates_args=())
def set_stream(stream_id: int) -> None:
    if not do_multi_stream():
        return
    stream = get_stream(stream_id)
    assert stream is not None
    torch.cuda.set_stream(stream)


@torch.library.custom_op("trtllm::record_event", mutates_args=())
def record_event(event_idx: int) -> None:
    if not do_multi_stream():
        return
    event = get_event(event_idx)
    event.record()


@torch.library.custom_op("trtllm::wait_event", mutates_args=())
def wait_event(event_idx: int) -> None:
    if not do_multi_stream():
        return
    event = get_event(event_idx)
    event.wait()


@torch.library.custom_op("trtllm::record_stream", mutates_args=())
def record_stream(tensor: torch.Tensor, stream_id: int) -> None:
    if not do_multi_stream():
        return
    stream = get_stream(stream_id)
    assert stream is not None
    _record_stream(tensor, stream)


class GemmAllreduceRunner:
    """Bound TorchDist runner for FP16 or BF16 GEMM + all-reduce.

    The C++ custom class owns the ProcessGroup, so callers need not pass a
    non-Tensor distributed object through every compiled forward.

    Call prepare() collectively during model setup to bind the width and tactic
    before inference or capture. Prepared calls use no host collectives and may
    use different streams on each rank. All ranks must still issue fused calls
    in matching order with matching row counts, including calls using different
    groups on the same device. Eager calls are ordered across device streams;
    callers must explicitly order graph replays against eager collectives and
    other collective graphs with stream dependencies.

    Unprepared runners retain checked host rendezvous on every eager call and
    require collective warmup on each capture stream. Workspaces have immutable
    group/width/dtype/tactic bindings (also stream-bound when unprepared), retained
    for captured graphs. At most 16 bindings per device are retained; prepare()
    returns False collectively at that limit or on TorchDist allocation OOM.
    Each binding retains the configured output capacity (128 MiB by default)
    plus the persistent staging/barrier workspace. Unprepared calls raise on
    slot or allocation exhaustion.
    """

    runner_dict = dict()

    def __init__(self,
                 output_dtype: torch.dtype,
                 process_group: torch.distributed.ProcessGroup,
                 device: torch.device,
                 input_dtype: Optional[torch.dtype] = None) -> None:
        device = torch.device(device)
        if device.index is None:
            device = torch.device(device.type, torch.cuda.current_device())
        self.device = device
        self._prepared_token: Optional[int] = None
        input_dtype = input_dtype or output_dtype
        instance_key = (input_dtype, output_dtype, device.index, process_group)
        if instance_key not in self.runner_dict:
            with torch.cuda.device(device):
                self.runner_dict[
                    instance_key] = torch.classes.trtllm.GemmAllreduceRunner(
                        input_dtype, output_dtype, process_group.boxed())
        self.runner = self.runner_dict[instance_key]

    def prepare(self, columns: int, tactic: int = -1) -> bool:
        """Collectively prepare an immutable binding before inference or capture.

        Args:
            columns: Positive shared output width N, matching all ranks and
                subsequent calls.
            tactic: Launch-configuration index; negative values select
                configuration 0. The effective configuration must match across
                ranks and subsequent prepared calls.

        Returns:
            False if every rank agreed to fall back because no binding slot or
            TorchDist allocation memory is available. Other setup failures raise.
        """
        token = self.runner.prepare_gemm(columns, self.device.index, tactic)
        self._prepared_token = token if token >= 0 else None
        return self._prepared_token is not None

    def __call__(self,
                 mat1: torch.Tensor,
                 mat2: torch.Tensor,
                 tactic: int = -1) -> torch.Tensor:
        if self._prepared_token is not None:
            return self.runner.run_prepared(mat1, mat2, tactic,
                                            self._prepared_token)
        return self.runner.run_gemm(mat1, mat2, tactic)


class Fp8BlockScaleGemmAllreduceRunner:
    """ProcessGroup-bound FP8 block-scaled GEMM + all-reduce runner.

    Uses the collective ordering and workspace lifetime contract documented by
    :class:`GemmAllreduceRunner`.
    """

    runner_dict = dict()

    def __init__(self, output_dtype: torch.dtype,
                 process_group: torch.distributed.ProcessGroup,
                 device: torch.device) -> None:
        device = torch.device(device)
        if device.index is None:
            device = torch.device(device.type, torch.cuda.current_device())
        self.device = device
        self._prepared_token: Optional[int] = None
        instance_key = (output_dtype, device.index, process_group)
        if instance_key not in self.runner_dict:
            with torch.cuda.device(device):
                self.runner_dict[instance_key] = (
                    torch.classes.trtllm.Fp8BlockScaleGemmAllreduceRunner(
                        output_dtype, process_group.boxed()))
        self.runner = self.runner_dict[instance_key]

    def prepare(self, columns: int, tactic: int = -1) -> bool:
        """Collectively prepare an immutable binding before inference or capture.

        Args:
            columns: Positive shared output width N, matching all ranks and
                subsequent calls.
            tactic: Launch-configuration index; negative values select
                configuration 0. The effective configuration must match across
                ranks and subsequent prepared calls.

        Returns:
            False if every rank agreed to fall back because no binding slot or
            TorchDist allocation memory is available. Other setup failures raise.
        """
        token = self.runner.prepare_gemm(columns, self.device.index, tactic)
        self._prepared_token = token if token >= 0 else None
        return self._prepared_token is not None

    def __call__(self,
                 mat1: torch.Tensor,
                 mat2: torch.Tensor,
                 mat1_scale: torch.Tensor,
                 mat2_scale: torch.Tensor,
                 tactic: int = -1) -> torch.Tensor:
        if self._prepared_token is not None:
            return self.runner.run_prepared(mat1, mat2, mat1_scale, mat2_scale,
                                            tactic, self._prepared_token)
        return self.runner.run_gemm(mat1, mat2, mat1_scale, mat2_scale, tactic)


class Fp8RowwiseGemmAllreduceRunner:
    """ProcessGroup-bound FP8 rowwise GEMM + all-reduce runner (SM90).

    One kernel computes ``AllReduce(act_scale[m] * weight_scale[n] *
    act @ weight.T + bias[n])``. Only group rank 0 adds ``bias``.

    The collective ordering and workspace lifetime rules of
    :class:`GemmAllreduceRunner` apply. Call prepare() on all ranks together
    before inference or capture. All ranks must issue calls in the same order,
    with the same row count and tactic. A prepared binding fixes its tactic.
    All GEMM + all-reduce runners share the 16 bindings of each device.
    """

    runner_dict = dict()

    def __init__(self, output_dtype: torch.dtype,
                 process_group: torch.distributed.ProcessGroup,
                 device: torch.device) -> None:
        """Bind the runner to a process group and a device.

        Args:
            output_dtype: ``torch.bfloat16`` or ``torch.float16``.
            process_group: Group of two to eight ranks to reduce over. It needs
                a CPU collective backend, such as Gloo, next to NCCL for CUDA.
            device: CUDA device of the operands. A device without an index
                resolves to the current CUDA device.
        """
        device = torch.device(device)
        if device.index is None:
            device = torch.device(device.type, torch.cuda.current_device())
        self.device = device
        self._prepared_token: Optional[int] = None
        instance_key = (output_dtype, device.index, process_group)
        if instance_key not in self.runner_dict:
            with torch.cuda.device(device):
                self.runner_dict[instance_key] = (
                    torch.classes.trtllm.Fp8RowwiseGemmAllreduceRunner(
                        output_dtype, process_group.boxed()))
        self.runner = self.runner_dict[instance_key]

    def prepare(self, columns: int, tactic: int = -1) -> bool:
        """Collectively prepare an immutable binding before inference or capture.

        Args:
            columns: Positive shared output width N, matching all ranks and
                subsequent calls. N must be a multiple of 8.
            tactic: Launch-configuration index; negative values select this
                runner's default, the configuration with the largest tile
                along the rows of ``act``. The effective configuration must
                match across ranks and subsequent prepared calls.

        Returns:
            False if every rank agreed to fall back because no binding slot or
            TorchDist allocation memory is available. Other setup failures raise.
        """
        token = self.runner.prepare_gemm(columns, self.device.index, tactic)
        self._prepared_token = token if token >= 0 else None
        return self._prepared_token is not None

    def __call__(self,
                 act: torch.Tensor,
                 weight: torch.Tensor,
                 act_scale: torch.Tensor,
                 weight_scale: torch.Tensor,
                 bias: Optional[torch.Tensor] = None,
                 tactic: int = -1,
                 prepared_token: int = -1) -> torch.Tensor:
        """Run the fused GEMM + all-reduce on the current stream.

        All tensors must be on one CUDA device. Every rank must pass the same
        M, N and ``tactic``.

        Args:
            act: ``torch.float8_e4m3fn`` activations of shape [M, K],
                contiguous and 16-byte aligned. K must be a multiple of 16.
            weight: ``torch.float8_e4m3fn`` weights of shape [N, K], contiguous
                and 16-byte aligned. N must be a multiple of 8.
            act_scale: float32 per-token scales with M elements.
            weight_scale: float32 per-channel scales with N elements.
            bias: Optional bias with N elements in the output dtype. Only
                group rank 0 adds it.
            tactic: Launch-configuration index. A negative value selects the
                runner's default, as in prepare().
            prepared_token: Token of a prepared binding. A negative value uses
                the binding of this runner's prepare(). Without one, the call
                takes the checked unprepared path.

        Returns:
            The reduced output of shape [M, N] in the output dtype.
        """
        if prepared_token < 0 and self._prepared_token is not None:
            prepared_token = self._prepared_token
        if prepared_token >= 0:
            return self.runner.run_prepared(act, weight, act_scale,
                                            weight_scale, bias, tactic,
                                            prepared_token)
        return self.runner.run_gemm(act, weight, act_scale, weight_scale, bias,
                                    tactic)


@torch.library.custom_op("trtllm::fp8_rowwise_gemm_allreduce", mutates_args=())
def fp8_rowwise_gemm_allreduce(
    act: torch.Tensor,
    weight: torch.Tensor,
    act_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    output_dtype: torch.dtype,
    group_name: str,
    bias: Optional[torch.Tensor] = None,
    tactic: int = -1,
    prepared_token: int = -1,
) -> torch.Tensor:
    """All-reduce of a row-parallel FP8 rowwise GEMM over ``group_name``.

    See :class:`Fp8RowwiseGemmAllreduceRunner` for the collective rules. Every
    rank must pass the same M, N and ``tactic``. Taking the group by name lets
    a compiled forward trace this op without a graph break. The op runs any M
    that fits the workspace. ``Linear`` sends FP8 rowwise calls with fewer than
    128 rows to the unfused path instead.

    Args:
        act: ``torch.float8_e4m3fn`` activations of shape [M, K], contiguous
            and 16-byte aligned. K must be a multiple of 16.
        weight: ``torch.float8_e4m3fn`` weights of shape [N, K], contiguous and
            16-byte aligned. N must be a multiple of 8.
        act_scale: float32 per-token scales with M elements.
        weight_scale: float32 per-channel scales with N elements.
        output_dtype: ``torch.bfloat16`` or ``torch.float16``.
        group_name: Name of the process group to reduce over. The group must
            meet the requirements of :class:`Fp8RowwiseGemmAllreduceRunner`.
        bias: Optional bias with N elements in ``output_dtype``. Only group
            rank 0 adds it.
        tactic: Launch-configuration index. A negative value selects the
            runner's default.
        prepared_token: Token that :meth:`Fp8RowwiseGemmAllreduceRunner.prepare`
            bound for this group, width and tactic. A negative value runs the
            checked unprepared path.

    Returns:
        The reduced output of shape [M, N] in ``output_dtype``.
    """
    # Key on the group object: c10d reuses names after a group is destroyed.
    process_group = torch.distributed.distributed_c10d._resolve_process_group(
        group_name)
    runner = Fp8RowwiseGemmAllreduceRunner(output_dtype, process_group,
                                           act.device)
    return runner(act, weight, act_scale, weight_scale, bias, tactic,
                  prepared_token)


@fp8_rowwise_gemm_allreduce.register_fake
def _(
    act: torch.Tensor,
    weight: torch.Tensor,
    act_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    output_dtype: torch.dtype,
    group_name: str,
    bias: Optional[torch.Tensor] = None,
    tactic: int = -1,
    prepared_token: int = -1,
) -> torch.Tensor:
    return act.new_empty((act.size(0), weight.size(0)), dtype=output_dtype)


class Fp4GemmAllreduceRunner(TunableRunner):
    """FP4 runner using GemmAllreduceRunner's collective preparation contract.

    MPI and TorchDist callers may prepare a fixed width/tactic collectively
    before inference. Unprepared runners retain checked execution for profiling
    different tactics and require warmup on every capture stream.
    """

    runner_dict = dict()
    tuning_config = TuningConfig(dynamic_tensor_specs=(DynamicTensorSpec(
        0, 0, get_last_power_of_2_num_tokens_buckets,
        last_positive_power_of_2), ),
                                 constraint_specs=(ConstraintSpec(
                                     2, 0, fp4_scale_infer_shape), ))

    def __init__(
        self,
        output_dtype: torch.dtype,
        tp_rank: Optional[int] = None,
        tp_group: Optional[List[int]] = None,
        process_group: Optional[torch.distributed.ProcessGroup] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.output_dtype = output_dtype
        device = (torch.device("cuda", torch.cuda.current_device())
                  if device is None else torch.device(device))
        if device.index is None:
            device = torch.device(device.type, torch.cuda.current_device())
        self.device = device
        self._prepared_token: Optional[int] = None
        if process_group is not None:
            self.tp_rank = process_group.rank()
            self.tp_group_str = f"pg:{id(process_group)}"
            instance_key = (output_dtype, device.index, process_group)
            if instance_key not in self.runner_dict:
                with torch.cuda.device(device):
                    runner = torch.classes.trtllm.Fp4GemmAllreduceRunner(
                        output_dtype, process_group.rank(),
                        list(range(process_group.size())))
                    runner.set_process_group(process_group.boxed())
                    self.runner_dict[instance_key] = runner
        else:
            if tp_rank is None or tp_group is None:
                raise ValueError(
                    "Either process_group or both tp_rank and tp_group are required"
                )
            self.tp_rank = tp_rank
            self.tp_group_str = '-'.join(str(g) for g in tp_group)
            instance_key = (output_dtype, device.index, self.tp_group_str)
            if instance_key not in self.runner_dict:
                with torch.cuda.device(device):
                    self.runner_dict[instance_key] = (
                        torch.classes.trtllm.Fp4GemmAllreduceRunner(
                            output_dtype, tp_rank, tp_group))
        self.fp4_gemm_all_reduce_runner = self.runner_dict[instance_key]
        self._instance_key = instance_key

    def unique_id(self):
        return self._instance_key

    def prepare(self, columns: int, tactic: int = -1) -> bool:
        """Collectively bind a width/tactic; return False on agreed exhaustion.

        Exhaustion covers binding slots and TorchDist allocation OOM.
        All subsequent prepared calls must use the same effective tactic.
        Use a separate unprepared wrapper to profile other tactics.
        """
        token = self.fp4_gemm_all_reduce_runner.prepare_gemm(
            columns, self.device.index, tactic)
        self._prepared_token = token if token >= 0 else None
        return self._prepared_token is not None

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:
        return list(range(self.fp4_gemm_all_reduce_runner.get_num_configs()))

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: int = 0,
        prepared_token: int = -1,
    ) -> torch.Tensor:
        mat1, mat2, mat1_scale, mat2_scale, global_scale = inputs
        if prepared_token < 0 and self._prepared_token is not None:
            prepared_token = self._prepared_token
        if prepared_token >= 0:
            return self.fp4_gemm_all_reduce_runner.run_prepared(
                mat1, mat2, mat1_scale, mat2_scale, global_scale, tactic,
                prepared_token)
        return self.fp4_gemm_all_reduce_runner.run_gemm(
            mat1,
            mat2,
            mat1_scale,
            mat2_scale,
            global_scale,
            tactic,
        )


@torch.library.custom_op("trtllm::nvfp4_gemm_allreduce", mutates_args=())
def nvfp4_gemm_allreduce(
    act_fp4: torch.Tensor,
    weight_fp4: torch.Tensor,
    act_sf: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    output_dtype: torch.dtype,
    tp_rank: int,
    tp_group: List[int],
    prepared_token: int = -1,
) -> torch.Tensor:
    AutoTuner.get()

    # Use Cutlass runner with predefined configs
    nvfp4_gemm_allreduce_runner = Fp4GemmAllreduceRunner(output_dtype,
                                                         tp_rank,
                                                         tp_group,
                                                         device=act_fp4.device)

    # TODO: Enable auto-tuning
    # runner_type = type(nvfp4_gemm_allreduce_runner).__name__
    # _, best_tactic = tuner.choose_one(
    #     f"trtllm::nvfp4_gemm_allreduce::{runner_type}",
    #     [nvfp4_gemm_allreduce_runner],
    #     nvfp4_gemm_allreduce_runner.tuning_config,
    #     [act_fp4, weight, act_sf, weight_scale, alpha],
    # )

    best_tactic = -1

    return nvfp4_gemm_allreduce_runner(
        inputs=[act_fp4, weight_fp4, act_sf, weight_scale, alpha],
        tactic=best_tactic,
        prepared_token=prepared_token)


@nvfp4_gemm_allreduce.register_fake
def _(
    act_fp4: torch.Tensor,
    weight_fp4: torch.Tensor,
    act_sf: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    output_dtype: torch.dtype,
    tp_rank: int,
    tp_group: List[int],
    prepared_token: int = -1,
) -> torch.Tensor:
    return act_fp4.new_empty((act_fp4.size(0), weight_fp4.size(0)),
                             dtype=output_dtype)


class QuantizeE4M3PerTensorRunner(TunableRunner):
    """
    Runner for FP8 E4M3 per-tensor quantization with auto-tuning between backends.

    Supports two backends:
    - "trtllm": TensorRT-LLM's native implementation
    - "te": Transformer Engine's implementation
    """

    tuning_config = TuningConfig(
        dynamic_tensor_specs=(DynamicTensorSpec(
            0, -2, get_last_power_of_2_num_tokens_buckets,
            last_positive_power_of_2), ),
        tune_max_num_tokens=8192,
    )

    # Lazy init for TE to avoid import errors if not installed
    _te_available = None
    _te_quantizer = None

    def __init__(self):
        super().__init__()

    @classmethod
    def _check_te_available(cls):
        """Check if Transformer Engine is available (cached)."""
        if cls._te_available is None:
            try:
                import transformer_engine_torch as tex
                from transformer_engine.pytorch.tensor.float8_tensor import \
                    Float8CurrentScalingQuantizer
                cls._te_available = True
                # Initialize quantizer once
                cls._te_quantizer = Float8CurrentScalingQuantizer(
                    fp8_dtype=tex.DType.kFloat8E4M3, device="cuda")
            except ImportError:
                cls._te_available = False
                logger.warning(
                    "Transformer Engine not available. Only TRTLLM backend will be used for FP8 quantization."
                )
        return cls._te_available

    def get_valid_tactics(self, inputs: List[torch.Tensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:
        """Return list of available backend indices."""
        tactics = ["trtllm"]

        if self._check_te_available():
            tactics.append("te")

        return tactics

    def forward(self,
                inputs: List[torch.Tensor],
                tactic: str = "trtllm") -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with backend selection.

        Args:
            inputs: [input_tensor]
            tactic: "trtllm" or "te"

        Returns:
            (quantized_tensor, scale)
        """
        input_tensor = inputs[0]

        # Call the appropriate backend
        if tactic == "te":
            return self._quantize_te(input_tensor)
        else:
            return self._quantize_trtllm(input_tensor)

    def _quantize_trtllm(
            self, input: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """TensorRT-LLM backend."""
        quantized_data, scale = torch.ops.tensorrt_llm.quantize_e4m3_per_tensor(
            input)
        return quantized_data, scale.to(torch.float32)

    def _quantize_te(self,
                     input: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Transformer Engine backend."""
        # Ensure TE is initialized
        if not self._check_te_available():
            raise RuntimeError("Transformer Engine is not available")

        # Use cached quantizer
        fp8_tensor = self.__class__._te_quantizer.quantize(input)

        # Extract data and scale from TE's Float8Tensor
        # TE stores data as uint8, need to view as float8_e4m3fn
        quantized_data = fp8_tensor._data.view(torch.float8_e4m3fn)

        scale_shape = [1] * input.dim()
        scale = fp8_tensor._scale_inv.to(torch.float32).reshape(scale_shape)

        return quantized_data, scale


@torch.library.custom_op("trtllm::quantize_e4m3_per_tensor", mutates_args=())
def quantize_e4m3_per_tensor(
    input: torch.Tensor, ) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    FP8 E4M3 per-tensor quantization with automatic backend selection.

    Args:
        input: Input tensor to quantize

    Returns:
        (quantized_tensor, scale): Quantized FP8 tensor and FP32 per-tensor scale

    Note:
        - AutoTuner will profile all backends and select the faster one
        - Results are cached per input shape for zero-overhead selection
        - Must be called within autotune() context for initial profiling
    """
    tuner = AutoTuner.get()

    quantize_runner = QuantizeE4M3PerTensorRunner()

    _, best_tactic = tuner.choose_one(
        "trtllm::quantize_e4m3_per_tensor",
        [quantize_runner],
        QuantizeE4M3PerTensorRunner.tuning_config,
        [input],
    )

    return quantize_runner(inputs=[input], tactic=best_tactic)


@quantize_e4m3_per_tensor.register_fake
def _(input: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fake implementation for torch.compile."""
    scale_shape = [1] * input.dim()
    return (
        input.new_empty(input.shape, dtype=torch.float8_e4m3fn),
        input.new_empty(scale_shape, dtype=torch.float32),
    )


# =============================================================================
# Tunable FP4 Quantization: selects between TRTLLM and FlashInfer kernels
# =============================================================================


class Fp4QuantTactic(enum.IntEnum):
    """FP4 quantization backend selection."""

    TRTLLM = -1
    FLASHINFER = 1


def _fp4_quantize_dispatch(input: torch.Tensor, input_scale: torch.Tensor,
                           scaling_vector_size: int, sf_use_ue8m0: bool,
                           is_sf_swizzled_layout: bool,
                           tactic: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dispatch FP4 quantization to TRTLLM or FlashInfer kernel."""
    if tactic == Fp4QuantTactic.FLASHINFER and IS_FLASHINFER_AVAILABLE:
        assert not sf_use_ue8m0, (
            "FlashInfer FP4 tactic does not support sf_use_ue8m0=True; "
            "force the TRTLLM tactic.")
        sf_layout = (SfLayout.layout_128x4
                     if is_sf_swizzled_layout else SfLayout.layout_linear)
        act_fp4, act_sf = _flashinfer_nvfp4_quantize(
            input,
            input_scale,
            sfLayout=sf_layout,
            do_shuffle=False,
            sf_vec_size=scaling_vector_size,
            enable_pdl=get_env_enable_pdl(),
        )
        _, expected_sf_shape = fp4_utils.get_fp4_shape(input.shape,
                                                       scaling_vector_size,
                                                       is_sf_swizzled_layout)
        act_sf = act_sf.reshape(expected_sf_shape)
        return act_fp4, act_sf
    else:
        return torch.ops.trtllm.fp4_quantize(input, input_scale,
                                             scaling_vector_size, sf_use_ue8m0,
                                             is_sf_swizzled_layout)


class Fp4QuantKernelRunner(TunableRunner):
    """Profiles FP4 quantization kernels: TRTLLM vs FlashInfer.

    Selects between TRTLLM CUDA and FlashInfer quantization backends.
    Uses empty gen_tuning_buckets so only actual M values are profiled.
    CUDA graph is disabled for profiling because the FlashInfer TMA
    kernel may cache internal state (e.g. TMA descriptors) that references
    memory from the graph pool; after graph destruction, this stale state
    causes TMA encoding failures on the subsequent real call.
    """

    tuning_config = TuningConfig(
        dynamic_tensor_specs=(DynamicTensorSpec(0, 0, ()), ),
        use_cuda_graph=False,
    )

    def __init__(self,
                 scaling_vector_size: int = 16,
                 sf_use_ue8m0: bool = False,
                 is_sf_swizzled_layout: bool = True):
        self.scaling_vector_size = scaling_vector_size
        self.sf_use_ue8m0 = sf_use_ue8m0
        self.is_sf_swizzled_layout = is_sf_swizzled_layout

    def unique_id(self):
        return (self.scaling_vector_size, self.sf_use_ue8m0,
                self.is_sf_swizzled_layout)

    def get_valid_tactics(
        self,
        inputs: List[torch.Tensor],
        profile: OptimizationProfile,
    ) -> List[int]:
        tactics = [Fp4QuantTactic.TRTLLM]
        # FlashInfer FP4 kernel has no UE8M0 / MXFP4 mode.
        if IS_FLASHINFER_AVAILABLE and not self.sf_use_ue8m0:
            tactics.append(Fp4QuantTactic.FLASHINFER)
        return tactics

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: int = Fp4QuantTactic.TRTLLM,
    ) -> torch.Tensor:
        input, input_scale = inputs
        act_fp4, act_sf = _fp4_quantize_dispatch(input, input_scale,
                                                 self.scaling_vector_size,
                                                 self.sf_use_ue8m0,
                                                 self.is_sf_swizzled_layout,
                                                 tactic)
        return act_fp4


@fast_custom_op("trtllm::tunable_fp4_quantize", mutates_args=())
def tunable_fp4_quantize(
    input: torch.Tensor,
    input_scale: torch.Tensor,
    scaling_vector_size: int = 16,
    sf_use_ue8m0: bool = False,
    is_sf_swizzled_layout: bool = True,
) -> List[torch.Tensor]:
    """FP4 quantization with autotuning between TRTLLM and FlashInfer kernels.

    During warmup, the AutoTuner profiles both backends and caches the
    fastest one per input shape. Subsequent calls use the cached selection
    with zero overhead.

    Args:
        input: Activation tensor [M, K] in bf16/fp16
        input_scale: Global scale factor tensor
        scaling_vector_size: Block size for scale factors (default: 16)
        sf_use_ue8m0: MXFP4 (UE8M0 SF) when True; NVFP4 (UE4M3 SF) when
            False. FlashInfer tactic does not support True.
        is_sf_swizzled_layout: Emit SWIZZLED 128x4 FP8 e4m3 SF layout when
            True (default).

    Returns:
        List of [act_fp4, act_sf] - quantized activation and scale factors
    """
    tuner = AutoTuner.get()

    quant_runner = Fp4QuantKernelRunner(scaling_vector_size, sf_use_ue8m0,
                                        is_sf_swizzled_layout)

    _, best_tactic = tuner.choose_one(
        "trtllm::fp4_quantize_tactic",
        [quant_runner],
        Fp4QuantKernelRunner.tuning_config,
        [input, input_scale],
    )

    try:
        act_fp4, act_sf = _fp4_quantize_dispatch(input, input_scale,
                                                 scaling_vector_size,
                                                 sf_use_ue8m0,
                                                 is_sf_swizzled_layout,
                                                 best_tactic)
    except Exception:
        if best_tactic != Fp4QuantTactic.TRTLLM:
            logger.warning(f"FlashInfer FP4 quantize failed for input shape "
                           f"{input.shape}, falling back to TRTLLM kernel.")
            act_fp4, act_sf = _fp4_quantize_dispatch(input, input_scale,
                                                     scaling_vector_size,
                                                     sf_use_ue8m0,
                                                     is_sf_swizzled_layout,
                                                     Fp4QuantTactic.TRTLLM)
        else:
            raise
    return [act_fp4, act_sf]


@tunable_fp4_quantize.register_fake
def _(
    input: torch.Tensor,
    input_scale: torch.Tensor,
    scaling_vector_size: int = 16,
    sf_use_ue8m0: bool = False,
    is_sf_swizzled_layout: bool = True,
) -> List[torch.Tensor]:
    """Fake implementation for torch.compile support."""
    del sf_use_ue8m0
    output_shape, scale_shape = fp4_utils.get_fp4_shape(input.shape,
                                                        scaling_vector_size,
                                                        is_sf_swizzled_layout)

    return [
        input.new_empty(output_shape, dtype=torch.uint8),
        input_scale.new_empty(scale_shape, dtype=torch.uint8),
    ]


class Fp8PerTokenQuantTactic(enum.IntEnum):
    """FP8 per-token quantization backend selection."""

    TRTLLM = 0
    VECTORIZED = 1
    WARP_PDL = 2


# Saved tactic IDs are only valid for these ordered definitions.
_FP8_QUANT_TACTIC_SET = tuple((t.name, int(t)) for t in Fp8PerTokenQuantTactic)


def _fp8_warp_quant_eligible(x: torch.Tensor) -> bool:
    """Whether the tuner offers WARP_PDL for ``x``.

    The warp kernel reads whole 16-byte vectors; on any other width the launcher
    runs the vectorized kernel instead. With one warp per row and 8 rows per CTA,
    WARP_PDL is offered only from 16 rows (2 CTAs) per SM. The launcher also falls
    back on an unaligned pointer, which the tuner cannot see.
    """
    rows = x.numel() // x.shape[-1]
    sm_count = torch.cuda.get_device_properties(x.device).multi_processor_count
    return x.shape[-1] % (16 // x.element_size()) == 0 and rows >= 16 * sm_count


class Fp8PerTokenQuantRunner(TunableRunner):
    """Profiles the TRTLLM, VECTORIZED and WARP_PDL FP8 per-token quantization kernels."""

    tuning_config = TuningConfig(
        dynamic_tensor_specs=(DynamicTensorSpec(0, 0, ()), ),
        use_cuda_graph=False,
    )

    def unique_id(self):
        # Saved tactic IDs are only valid for this tactic set.
        return (_FP8_QUANT_TACTIC_SET, )

    def get_valid_tactics(
        self,
        inputs: List[torch.Tensor],
        profile: OptimizationProfile,
        **kwargs,
    ) -> List[int]:
        tactics = [
            Fp8PerTokenQuantTactic.TRTLLM, Fp8PerTokenQuantTactic.VECTORIZED
        ]
        if _fp8_warp_quant_eligible(inputs[0]):
            tactics.append(Fp8PerTokenQuantTactic.WARP_PDL)
        return tactics

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: int = -1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = inputs[0]
        if tactic == Fp8PerTokenQuantTactic.WARP_PDL:
            qx, scale = torch.ops.tensorrt_llm.warp_per_token_fp8_quant(x)
        elif tactic == Fp8PerTokenQuantTactic.TRTLLM:
            qx, scale = torch.ops.tensorrt_llm.quantize_e4m3_activation(x)
        else:  # VECTORIZED, or -1: no profile for this token count
            qx, scale = torch.ops.tensorrt_llm.vectorized_per_token_fp8_quant(x)
        return qx, scale.float()


@fast_custom_op("trtllm::tunable_fp8_per_token_quant", mutates_args=())
def tunable_fp8_per_token_quant(x: torch.Tensor) -> List[torch.Tensor]:
    """FP8 per-token quantization autotuned across TRTLLM, VECTORIZED and WARP_PDL.

    A token count the warmup did not profile runs VECTORIZED (the AutoTuner's -1).
    TRTLLM_FP8_QUANT_TACTIC=trtllm|vectorized|warp_pdl forces a tactic (any other
    value raises ValueError); TRTLLM_ENABLE_PDL=0 disables PDL for the warp kernel.

    Returns:
        [qx, scale] — fp8_e4m3fn tensor + float32 per-token scales [..., 1]
    """
    runner = Fp8PerTokenQuantRunner()

    forced = os.environ.get("TRTLLM_FP8_QUANT_TACTIC", "")
    if forced:
        try:
            best_tactic = Fp8PerTokenQuantTactic[forced.upper()]
        except KeyError:
            accepted = ", ".join(t.name.lower() for t in Fp8PerTokenQuantTactic)
            raise ValueError(
                f"TRTLLM_FP8_QUANT_TACTIC={forced!r} is not a tactic; use one of "
                f"{accepted}, or leave it unset to autotune") from None
    else:
        tuner = AutoTuner.get()
        _, best_tactic = tuner.choose_one(
            "trtllm::fp8_per_token_quant_tactic",
            [runner],
            Fp8PerTokenQuantRunner.tuning_config,
            [x],
        )
    qx, scale = runner(inputs=[x], tactic=best_tactic)
    return [qx, scale]


@tunable_fp8_per_token_quant.register_fake
def _(x: torch.Tensor) -> List[torch.Tensor]:
    scale_shape = list(x.shape[:-1]) + [1]
    return [
        x.new_empty(x.shape, dtype=torch.float8_e4m3fn),
        x.new_empty(scale_shape, dtype=torch.float32),
    ]
