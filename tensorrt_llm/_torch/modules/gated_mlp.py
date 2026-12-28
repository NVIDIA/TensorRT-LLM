# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from typing import Optional, Union

import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._utils import get_sm_version, is_sm_100f
from tensorrt_llm.logger import logger

from ..cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE
from ..distributed import AllReduceParams
from ..model_config import ModelConfig
from ..peft.lora.layer import LoraLayer, LoraModuleType
from ..utils import Fp4QuantizedTensor
from .linear import (Linear, TensorParallelMode, WeightMode,
                     WeightsLoadingConfig, is_static_nvfp4_input_eligible)
from .swiglu import swiglu, swiglu_2in


class GatedMLP(nn.Module):

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        bias: bool,
        activation: Callable[[torch.Tensor], torch.Tensor] = F.silu,
        dtype: Optional[torch.dtype] = None,
        config: Optional[ModelConfig] = None,
        overridden_tp_size: Optional[int] = None,
        reduce_output: bool = True,
        layer_idx: Optional[int] = None,
        use_cute_dsl_blockscaling_mm: bool = False,
        disable_deep_gemm: bool = False,
        use_custom_cublas_mm: bool = False,
        is_shared_expert: bool = False,
        swiglu_limit: Optional[float] = None,
        swiglu_alpha: Optional[float] = None,
        swiglu_beta: Optional[float] = None,
        split_gate_up: bool = False,
        enable_locality_domain_bf16_linear: bool = False,
    ):

        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.activation = activation
        self.use_cute_dsl_blockscaling_mm = use_cute_dsl_blockscaling_mm
        # Keeps each projection's own calibrated scale, which fusing would
        # discard. Off by default.
        self.split_gate_up = split_gate_up
        # Whether gate and up may consume one quantized activation. Decided by
        # post_load_weights() from the loaded scales, so a model whose loader
        # never reaches GatedMLP simply does not share. Necessary, not
        # sufficient: _can_share_gate_up_quantization() adds the per-call gates.
        self._maybe_share_gate_up_quantize = False
        self.swiglu_limit = float(
            swiglu_limit) if swiglu_limit is not None else None
        # SwiGLU-OAI shape parameters, left None for plain SwiGLU, where the
        # kernel defaults to alpha=1.0 and beta=0.0.
        self.swiglu_alpha = float(
            swiglu_alpha) if swiglu_alpha is not None else None
        self.swiglu_beta = float(
            swiglu_beta) if swiglu_beta is not None else None

        config = config or ModelConfig()
        self._fp8_block_gate_up = None
        enable_fp8_block_gate_up = getattr(config.pretrained_config,
                                           "use_fp8_block_gate_up", False)
        if type(enable_fp8_block_gate_up) is not bool:
            raise ValueError("use_fp8_block_gate_up must be a bool")
        if enable_fp8_block_gate_up:
            from .fp8_block_fusion import single_rank_projection
            from .fp8_block_gate_up import Fp8BlockGateUp, log_gate_up_fallback
            if single_rank_projection(config.mapping):
                self._fp8_block_gate_up = Fp8BlockGateUp()
            else:
                log_gate_up_fallback("the parallel mapping is unsupported")
        locality_domain_policy = getattr(config, "locality_domain_policy", None)
        use_cute_dsl_bf16_gemm = getattr(config, "use_cute_dsl_bf16_gemm",
                                         False)
        self.mapping = config.mapping
        if overridden_tp_size is not None:
            assert config.mapping.tp_size % overridden_tp_size == 0
            # All-reduce within smaller groups of ranks.
            mapping = config.mapping.split_tp(
                config.mapping.tp_size // overridden_tp_size,
                enable_attention_dp=self.mapping.enable_attention_dp)
        else:
            mapping = config.mapping

        # Calculate local intermediate size after tensor parallel sharding
        local_intermediate_start = Linear._calc_shard(self.intermediate_size,
                                                      mapping.tp_size,
                                                      mapping.tp_rank)
        local_intermediate_end = Linear._calc_shard(self.intermediate_size,
                                                    mapping.tp_size,
                                                    mapping.tp_rank + 1)
        local_intermediate_size = local_intermediate_end - local_intermediate_start

        self._uneven_tp_blocks_lora = (mapping.tp_size > 1
                                       and self.intermediate_size %
                                       mapping.tp_size != 0)

        # gateup_shard_indices_mapping is the local offset and size for each sub-weight
        # in this rank's concatenated (gate || up) buffer.
        # override_tp_sharding is the absolute range of the global weight from which
        # this rank pulls each sub-weight.
        gateup_shard_indices_mapping = {
            'gate': (0, local_intermediate_size),
            'up': (local_intermediate_size, local_intermediate_size),
        }

        override_tp_sharding = {
            'gate': (local_intermediate_start, local_intermediate_end),
            'up': (local_intermediate_start, local_intermediate_end),
        }

        _common_proj_kwargs = dict(
            bias=bias,
            dtype=dtype,
            mapping=mapping,
            tensor_parallel_mode=TensorParallelMode.COLUMN,
            quant_config=config.get_quant_config(),
            reduce_output=False,
            skip_create_weights_in_init=config.skip_create_weights_in_init,
            allreduce_strategy=config.allreduce_strategy,
            force_dynamic_quantization=config.force_dynamic_quantization,
            use_cute_dsl_blockscaling_mm=use_cute_dsl_blockscaling_mm,
            # The fused CuteDSL NVFP4 SwiGLU epilogue applies no clamp, so a
            # layer carrying a real ``swiglu_limit`` must stay on the Triton
            # kernel. ``_is_plain_swiglu`` deliberately covers only alpha/beta;
            # the limit is gated here (as on ``rubin-advance``). Without this
            # the clamp is silently dropped -- wrong numerics, no error.
            use_cute_dsl_nvfp4_swiglu_blackwell=(
                use_cute_dsl_blockscaling_mm and activation == F.silu
                and not bias
                and (swiglu_limit is None or swiglu_limit == float("inf"))
                and self._is_plain_swiglu()),
            use_cute_dsl_bf16_gemm=use_cute_dsl_bf16_gemm,
            enable_locality_domain_bf16_linear=(
                use_cute_dsl_bf16_gemm and enable_locality_domain_bf16_linear),
            locality_domain_policy=locality_domain_policy,
            disable_deep_gemm=disable_deep_gemm,
            use_custom_cublas_mm=use_custom_cublas_mm,
        )

        if self.split_gate_up:
            # Each Linear owns one checkpoint tensor and its own scale, so no
            # fused weight mode, no shard-index mapping, and no gate/up-keyed
            # override_tp_sharding -- Linear asserts that a dict tp_sharding
            # only ever reaches a fused weight mode.
            self.gate_proj = Linear(self.hidden_size, self.intermediate_size,
                                    **_common_proj_kwargs)
            self.up_proj = Linear(self.hidden_size, self.intermediate_size,
                                  **_common_proj_kwargs)
        else:
            self.gate_up_proj = Linear(
                self.hidden_size,
                self.intermediate_size * 2,
                weights_loading_config=WeightsLoadingConfig(
                    weight_mode=WeightMode.FUSED_GATE_UP_LINEAR),
                fused_weight_shard_indices_mapping=gateup_shard_indices_mapping,
                override_tp_sharding=override_tp_sharding,
                **_common_proj_kwargs,
            )

        if is_shared_expert:
            down_type = LoraModuleType.SHARED_EXPERT_4H_TO_H
            h_to_4h_type = LoraModuleType.SHARED_EXPERT_H_TO_4H
            gate_type = LoraModuleType.SHARED_EXPERT_GATE
        else:
            down_type = LoraModuleType.MLP_4H_TO_H
            h_to_4h_type = LoraModuleType.MLP_H_TO_4H
            gate_type = LoraModuleType.MLP_GATE

        self.down_lora = LoraLayer([down_type], [self.hidden_size])

        self.down_proj = Linear(
            self.intermediate_size,
            self.hidden_size,
            bias=bias,
            dtype=dtype,
            mapping=mapping,
            tensor_parallel_mode=TensorParallelMode.ROW,
            quant_config=config.get_quant_config(),
            reduce_output=reduce_output,
            skip_create_weights_in_init=config.skip_create_weights_in_init,
            lora=self.down_lora,
            allreduce_strategy=config.allreduce_strategy,
            force_dynamic_quantization=config.force_dynamic_quantization,
            use_cute_dsl_blockscaling_mm=use_cute_dsl_blockscaling_mm,
            use_cute_dsl_bf16_gemm=use_cute_dsl_bf16_gemm,
            enable_locality_domain_bf16_linear=(
                use_cute_dsl_bf16_gemm and enable_locality_domain_bf16_linear),
            locality_domain_policy=locality_domain_policy,
            disable_deep_gemm=disable_deep_gemm,
            use_custom_cublas_mm=use_custom_cublas_mm,
        )

        # These two modules are mutually exclusive - either splitted_gate_up_lora or fused_gate_up_lora will be used,
        # but never both at the same time. splitted_gate_up_lora handles gate and up separately while fused_gate_up_lora
        # handles them as a single fused operation.
        self.splitted_gate_up_lora = LoraLayer([h_to_4h_type, gate_type], [
            self.intermediate_size // mapping.tp_size,
            self.intermediate_size // mapping.tp_size
        ])
        self.fused_gate_up_lora = LoraLayer(
            [LoraModuleType.MLP_GATE_UP],
            [2 * self.intermediate_size // mapping.tp_size])

    def _apply_activation(self, x, *, has_lora: bool = False):
        if self.activation == F.silu:
            if self.down_proj.has_fp8_qdq or self.down_proj.has_w4a8_nvfp4_fp8:
                if has_lora:
                    # NOTE: This is a WAR, since LoRA grouped_gemm does not support FP8 yet.
                    # TODO: Remove this path when LoRA grouped_gemm supports FP8
                    # see: cpp/tensorrt_llm/thop/loraOp.cpp::lora_grouped_gemm
                    logger.warning(
                        f"GatedMLP._apply_activation: LoRA path active; forcing non-FP8 activation dtype bf16/fp16, layer_idx={self.layer_idx}"
                    )
                    return swiglu(x,
                                  swiglu_limit=self.swiglu_limit,
                                  swiglu_alpha=self.swiglu_alpha,
                                  swiglu_beta=self.swiglu_beta)
                else:
                    return swiglu(x,
                                  quant_scale=self.down_proj.input_scale,
                                  quant_type=torch.float8_e4m3fn,
                                  swiglu_limit=self.swiglu_limit,
                                  swiglu_alpha=self.swiglu_alpha,
                                  swiglu_beta=self.swiglu_beta)
            else:
                return swiglu(x,
                              swiglu_limit=self.swiglu_limit,
                              swiglu_alpha=self.swiglu_alpha,
                              swiglu_beta=self.swiglu_beta)
        elif callable(self.activation):
            return self.activation(x)
        elif self.activation is None:
            return x
        else:
            raise NotImplementedError(
                f"Activation {self.activation} not yet implemented for fused GatedMLP"
            )

    def _is_plain_swiglu(self):
        """True when the SwiGLU has no alpha gain or (up + beta) offset.

        The fused CuteDSL GEMM+SwiGLU epilogue implements plain silu(gate) * up
        only; a swigluoai-style alpha/beta must use the Triton swiglu kernel.
        """
        return ((self.swiglu_alpha is None or self.swiglu_alpha == 1.0)
                and (self.swiglu_beta is None or self.swiglu_beta == 0.0))

    def _apply_activation_2in(self, gate, up):
        """Activation for the split path: gate and up arrive as two tensors.

        Mirrors _apply_activation, including emitting FP8 directly when down_proj
        consumes FP8 -- concatenating the pair first would cost a full
        intermediate-sized copy.
        """
        if self.activation is not F.silu:
            raise NotImplementedError(
                f"split_gate_up requires SwiGLU activation, got {self.activation}"
            )
        # As in _can_share_gate_up_quantization: a method running this call in
        # higher precision needs a 16-bit activation, so do not emit FP8 for it.
        down_proj_is_fp8 = (
            self.down_proj.has_fp8_qdq or self.down_proj.has_w4a8_nvfp4_fp8
        ) and not self.down_proj.requires_unquantized_activation
        if down_proj_is_fp8:
            return swiglu_2in(gate,
                              up,
                              quant_scale=self.down_proj.input_scale,
                              quant_type=torch.float8_e4m3fn,
                              swiglu_limit=self.swiglu_limit,
                              swiglu_alpha=self.swiglu_alpha,
                              swiglu_beta=self.swiglu_beta)
        return swiglu_2in(gate,
                          up,
                          swiglu_limit=self.swiglu_limit,
                          swiglu_alpha=self.swiglu_alpha,
                          swiglu_beta=self.swiglu_beta)

    def _can_share_gate_up_quantization(self, x) -> bool:
        """Whether gate and up can consume one quantized activation.

        Reads no tensor values: that would sync the device every forward and
        make the graph data-dependent. Scale equality is checked at load.
        """
        if not self._maybe_share_gate_up_quantize:
            return False
        if isinstance(x, Fp4QuantizedTensor) or x.dtype == torch.float8_e4m3fn:
            return False
        # requires_unquantized_activation is per-call state rather than a
        # property of the checkpoint.
        return not self.gate_proj.requires_unquantized_activation

    def _split_gate_up_forward(self, x):
        """Run the split projections, quantizing their shared input once.

        gate and up consume the same activation. With static per-tensor FP8 each
        Linear would otherwise quantize it again, so quantize once here and hand
        both the FP8 tensor -- FP8QDQLinearMethod.apply passes a pre-quantized
        input straight through.
        """
        if self._can_share_gate_up_quantization(x):
            shape = x.shape
            x2d = x.reshape(-1, shape[-1]) if x.dim() > 2 else x
            qx, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
                x2d, self.gate_proj.input_scale)
            x = qx.reshape(*shape[:-1], shape[-1]) if x.dim() > 2 else qx
        return self._apply_activation_2in(self.gate_proj(x), self.up_proj(x))

    def post_load_weights(self) -> None:
        """Settle the shared-activation decision here, never in forward().

        gate and up each apply their own input_scale in the GEMM epilogue, so
        quantizing once with gate's scale is only correct when both agree.
        Reading the scales on the hot path would sync the device and break
        fullgraph compilation, so it happens once, here.

        A checkpoint whose scales disagree quantizes each projection instead
        of loading incorrectly.
        """
        if self._fp8_block_gate_up is not None:
            self.cache_derived_state()
        self._maybe_share_gate_up_quantize = False
        # Sharing hands both GEMMs a tensor quantized with the stored scale, so
        # a dynamic scale computed per call has no way to reach them.
        if not (self.split_gate_up and self.gate_proj.has_fp8_qdq
                and self.up_proj.has_fp8_qdq
                and not self.gate_proj.force_dynamic_quantization):
            return
        gate_scale, up_scale = (self.gate_proj.input_scale,
                                self.up_proj.input_scale)
        if gate_scale is None or up_scale is None:
            return
        if not torch.equal(gate_scale, up_scale):
            logger.warning(
                "gate/up carry different calibrated input_scales "
                f"({gate_scale.item()} vs {up_scale.item()}) at layer_idx="
                f"{self.layer_idx}; quantizing each projection separately "
                "instead of sharing one quantized activation.")
            return
        self._maybe_share_gate_up_quantize = True

    def cache_derived_state(self) -> None:
        """Refresh the optional epilogue layout after post-transform sharing."""
        if self._fp8_block_gate_up is None:
            return
        if self._can_fuse_fp8_block_gate_up():
            self._fp8_block_gate_up.refresh(self.gate_up_proj)
        else:
            from .fp8_block_gate_up import log_gate_up_fallback
            self._fp8_block_gate_up.reset()
            log_gate_up_fallback("the MLP cannot consume packed SwiGLU output")

    def _can_fuse_fp8_block_gate_up(self) -> bool:
        # Avoid a second weight layout when the down projection cannot use it.
        return (not self.split_gate_up and self.swiglu_limit is None
                and self._can_fuse_swiglu_fp8_quant() and getattr(
                    self.down_proj, "weight_scale_block128", None) is None)

    def pre_reload_weights(self) -> None:
        """Drop optional epilogue buffers before loading new source weights."""
        if self._fp8_block_gate_up is not None:
            self._fp8_block_gate_up.reset()

    def _can_fuse_gate_up_swiglu(self) -> bool:
        """Check if fused GEMM + SwiGLU path is available.

        The projection owns the capability predicate because weight loading
        must make exactly the same decision as forward dispatch.
        """
        if self.split_gate_up:  # no fused projection to fuse into
            return False
        return (self.activation == F.silu and self._is_plain_swiglu()
                and self.gate_up_proj.can_use_cute_dsl_nvfp4_swiglu_blackwell())

    def _can_fuse_gate_up_swiglu_fp4out(self):
        """Check if fused GEMM + SwiGLU with FP4 output path is available.

        Extends _can_fuse_gate_up_swiglu with additional conditions:
        - down_proj also uses NVFP4 (so it can consume FP4 input)
        - down_proj has static input_scale (needed as norm_const for SFC)
        - down_proj does not use dynamic quantization
        """
        if not self._can_fuse_gate_up_swiglu():
            return False
        return is_static_nvfp4_input_eligible(self.down_proj)

    def _can_fuse_swiglu_fp8_quant(self) -> bool:
        """Check whether down projection can consume fused SwiGLU FP8 output."""
        # silu_and_mul_fp8_quantize_1x128_packed_ue8m0 takes the limit but has
        # no alpha/beta, so a parameterized SwiGLU must stay unfused. MiniMax
        # M3 SwiGLU-OAI reaches here with plain F.silu plus swiglu_alpha and
        # swiglu_beta, so the activation check alone does not exclude it.
        if not (self.activation == F.silu and self._is_plain_swiglu()
                and self.down_proj.has_fp8_block_scales):
            return False
        if get_sm_version() == 107:
            return (IS_CUTLASS_DSL_RUBIN_AVAILABLE
                    and (self.down_proj.use_cute_dsl_blockscaling_mm
                         or self.down_proj.disable_deep_gemm))
        return (is_sm_100f() and not self.down_proj.use_cute_dsl_blockscaling_mm
                and not self.down_proj.disable_deep_gemm)

    def _can_fuse_swiglu_nvfp4_quant(self) -> bool:
        return (get_sm_version() >= 100 and self.activation == F.silu
                and self._is_plain_swiglu() and self.swiglu_limit is None
                and is_static_nvfp4_input_eligible(self.down_proj))

    def _fused_gate_up_swiglu(self, x, fp4_out=False):
        """Fused FC1 GEMM + SwiGLU using CuteDSL dense kernel.

        Bypasses the separate gate_up_proj GEMM and swiglu Triton kernel,
        fusing them into a single CuteDSL kernel with SwiGLU in the epilogue.

        Args:
            x: Input tensor or Fp4QuantizedTensor.
            fp4_out: If True, produce FP4 output with scale factors,
                eliminating the bf16→fp4 requantization between FC1 and FC2.

        Returns:
            If fp4_out is False: Output tensor [m, intermediate_size/tp] in bfloat16.
            If fp4_out is True: Fp4QuantizedTensor with fused SwiGLU output.
        """
        module = self.gate_up_proj

        # Handle multi-dimensional inputs (e.g., 3D: batch, seq, hidden)
        original_shape = None
        if not isinstance(x, (tuple, Fp4QuantizedTensor)) and x.dim() > 2:
            original_shape = x.shape
            x = x.reshape(-1, x.shape[-1])
        elif isinstance(x, Fp4QuantizedTensor) and x.fp4_tensor.dim() > 2:
            # Fused GEMM needs a 2D mat1: flatten a rank-3 fp4 activation's data
            # to [M, D/2] (its SF is already flat-M, so reuse it); unflatten below.
            original_shape = x.fp4_tensor.shape
            x = Fp4QuantizedTensor(
                fp4_tensor=x.fp4_tensor.reshape(-1, x.fp4_tensor.shape[-1]),
                scaling_factor=x.scaling_factor,
                is_sf_swizzled=x.is_sf_swizzled,
            )

        # Get quantized inputs from Linear's NVFP4 pipeline
        act_fp4, act_sf, alpha = module.quant_method._input_prepare(module, x)

        if fp4_out:
            # FC2's input_scale serves as norm_const for SFC quantization
            global_sf = self.down_proj.input_scale
            fp4_output, out_sf = torch.ops.trtllm.cute_dsl_nvfp4_dense_gemm_swiglu_fp4out_blackwell(
                act_fp4, module.weight, act_sf, module.weight_scale, alpha,
                global_sf)
            if original_shape is not None:
                fp4_output = fp4_output.reshape(*original_shape[:-1],
                                                fp4_output.shape[-1])
            return Fp4QuantizedTensor(fp4_output, out_sf)

        # BF16 output path
        output = torch.ops.trtllm.cute_dsl_nvfp4_dense_gemm_swiglu_blackwell(
            act_fp4, module.weight, act_sf, module.weight_scale, alpha,
            module.dtype)

        # Trim padding if weight was padded beyond logical out_features
        expected_out = module.out_features // 2
        if output.shape[-1] > expected_out:
            output = output[..., :expected_out].contiguous()

        if original_shape is not None:
            output = output.reshape(*original_shape[:-1], output.shape[-1])

        return output

    # Minimum M dimension for the fp4out CuTe DSL kernel.
    # Below this, the kernel's SFC epilogue may write out-of-bounds
    # because the CTA tile height exceeds the output allocation.
    _FP4OUT_MIN_M = 128

    def forward(
        self,
        x: Union[torch.Tensor, Fp4QuantizedTensor],
        all_rank_num_tokens=None,
        final_all_reduce_params: Optional[AllReduceParams] = None,
        lora_params: Optional[dict] = None,
        **kwargs,
    ) -> torch.Tensor:
        if bool(lora_params):
            if self.split_gate_up:
                # forward_lora fuses gate/up LoRA into one projection, which the
                # split path does not have. Not implemented rather than
                # unsupported-by-accident: FP8 LoRA already falls back to BF16
                # activation (see _apply_activation), so a split FP8 + LoRA path
                # would need the FP8 LoRA grouped GEMM first.
                raise NotImplementedError(
                    "GatedMLP: LoRA is not supported with split_gate_up=True "
                    f"(layer_idx={self.layer_idx}); build the fused topology "
                    "if LoRA is required")
            return self.forward_lora(x, all_rank_num_tokens,
                                     final_all_reduce_params, lora_params)

        if self.split_gate_up:
            h2 = self._split_gate_up_forward(x)
            return self.down_proj(h2,
                                  all_reduce_params=final_all_reduce_params,
                                  layer_idx=self.layer_idx)

        fused_output_shape = None
        block_fp8 = None
        if (self._fp8_block_gate_up is not None
                and self._can_fuse_fp8_block_gate_up()):
            block_fp8 = self._fp8_block_gate_up(self.gate_up_proj, x)
        if block_fp8 is not None:
            h2 = block_fp8
        elif self._can_fuse_gate_up_swiglu_fp4out():
            # During torch.compile the token dim is a SymInt, so `m >= MIN_M`
            # would create a SymBool guard that breaks piecewise CUDA graph
            # capture. The kernel internally pads m up to the CTA tile height,
            # so the fp4out path is safe at any m while compiling.
            if torch.compiler.is_compiling():
                fp4_out = True
            else:
                t = x.fp4_tensor if isinstance(x, Fp4QuantizedTensor) else (
                    x[0] if isinstance(x, tuple) else x)
                m = t.reshape(
                    -1, t.shape[-1]).shape[0] if t.dim() > 2 else t.shape[0]
                fp4_out = m >= GatedMLP._FP4OUT_MIN_M
            h2 = self._fused_gate_up_swiglu(x, fp4_out=fp4_out)
        elif self._can_fuse_gate_up_swiglu():
            h2 = self._fused_gate_up_swiglu(x)
        else:
            h1 = self.gate_up_proj(x)
            if self._can_fuse_swiglu_fp8_quant(
            ) and not self.down_proj.prefers_bf16_swiglu_input(
                    h1.reshape(-1, h1.shape[-1]), self.swiglu_limit):
                if h1.dim() > 2:
                    fused_output_shape = h1.shape[:-1]
                    h1 = h1.reshape(-1, h1.shape[-1])
                use_r128c4_layout = get_sm_version() == 107
                h2 = torch.ops.trtllm.silu_and_mul_fp8_quantize_1x128_packed_ue8m0(
                    h1, self.swiglu_limit, use_r128c4_layout)
            elif self._can_fuse_swiglu_nvfp4_quant():
                if h1.dim() > 2:
                    fused_output_shape = h1.shape[:-1]
                    h1 = h1.reshape(-1, h1.shape[-1])
                h2_fp4, h2_sf = torch.ops.trtllm.swiglu_nvfp4_quantize(
                    h1, self.down_proj.input_scale)
                h2 = Fp4QuantizedTensor(h2_fp4.view(torch.uint8), h2_sf)
            else:
                h2 = self._apply_activation(h1)

        output = self.down_proj(h2,
                                all_reduce_params=final_all_reduce_params,
                                layer_idx=self.layer_idx)
        if fused_output_shape is not None:
            output = output.reshape(*fused_output_shape, output.shape[-1])
        return output

    def forward_lora(
        self,
        x: Union[torch.Tensor, Fp4QuantizedTensor],
        all_rank_num_tokens=None,
        final_all_reduce_params: Optional[AllReduceParams] = None,
        lora_params: Optional[dict] = None,
    ) -> torch.Tensor:
        assert lora_params is not None
        assert self.layer_idx is not None, "layer_idx is required for lora"
        if self._uneven_tp_blocks_lora:
            raise NotImplementedError(
                "LoRA is not supported with uneven TP for GatedMLP "
                "(intermediate_size not divisible by tp_size).")

        h1 = LoraLayer.forward_with_base(
            lambda: self.gate_up_proj(x),
            (self.splitted_gate_up_lora, self.fused_gate_up_lora),
            x,
            lora_params,
            self.layer_idx,
        )

        h2 = self._apply_activation(h1, has_lora=True)
        output = self.down_proj(h2,
                                all_reduce_params=final_all_reduce_params,
                                lora_params=lora_params,
                                layer_idx=self.layer_idx)

        return output
