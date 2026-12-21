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

import json
import math
import re
from collections import Counter
from typing import Dict, List, NamedTuple, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.embeddings import PixArtAlphaTextProjection, TimestepEmbedding, Timesteps
from tqdm import tqdm

from tensorrt_llm._torch.models.hf_parameter_utils import get_parameter_device
from tensorrt_llm._torch.modules.layer_norm import LayerNorm
from tensorrt_llm._torch.modules.linear import Linear, TensorParallelMode
from tensorrt_llm._torch.modules.mlp import MLP
from tensorrt_llm._torch.utils import Fp4QuantizedTensor, gelu_tanh
from tensorrt_llm._torch.visual_gen.attention.attention import (
    FP8_CROSS_ATTENTION_Q_MAX_AMAX,
    FP8_CROSS_ATTENTION_Q_MIN_AMAX,
    Attention,
    QKVMode,
)
from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.models.modeling import BaseDiffusionModel
from tensorrt_llm._torch.visual_gen.models.wan.utils_wan import (
    WanPerTokenAdaLN,
    WanPerTokenAdaLNRuntime,
    apply_fused_layernorm_adaln_quant,
    apply_fused_layernorm_affine_quant,
    get_nvfp4_input_scale,
)
from tensorrt_llm._torch.visual_gen.modules.residual_norm_quant import (
    ResidualNormMode,
    residual_norm_quant,
)
from tensorrt_llm._torch.visual_gen.modules.rms_norm import RMSNormTPAware
from tensorrt_llm._torch.visual_gen.quantization.loader import DynamicLinearWeightLoader
from tensorrt_llm._torch.visual_gen.token_order import TokenReorder, resolve_token_order
from tensorrt_llm._torch.visual_gen.utils import SequenceSharder
from tensorrt_llm.logger import logger
from tensorrt_llm.models.modeling_utils import QuantConfig

# =========================================================================
# 1. Rotary Positional Embeddings
# =========================================================================


class WanRotaryPosEmbed(nn.Module):
    def __init__(
        self,
        attention_head_dim: int,
        patch_size: Tuple[int, int, int],
        max_seq_len: int,
        theta: float = 10000.0,
    ):
        super().__init__()
        self.patch_size = patch_size

        # Split logic matches Hugging Face exactly
        self.h_dim = 2 * (attention_head_dim // 6)
        self.w_dim = 2 * (attention_head_dim // 6)
        self.t_dim = attention_head_dim - self.h_dim - self.w_dim

        freqs_cos, freqs_sin = [], []

        # Order: Time, Height, Width
        for dim in [self.t_dim, self.h_dim, self.w_dim]:
            # High precision generation
            freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
            t = torch.arange(max_seq_len, dtype=torch.float64)
            freqs = torch.outer(t, freqs)

            # Interleaved Pattern [c0, c0, c1, c1]
            freqs_cos.append(freqs.cos().repeat_interleave(2, dim=-1).float())
            freqs_sin.append(freqs.sin().repeat_interleave(2, dim=-1).float())

        self.register_buffer("freqs_cos", torch.cat(freqs_cos, dim=1), persistent=False)
        self.register_buffer("freqs_sin", torch.cat(freqs_sin, dim=1), persistent=False)

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Robust shape unpacking
        b, c, f, h, w = hidden_states.shape
        p_t, p_h, p_w = self.patch_size
        ppf, pph, ppw = f // p_t, h // p_h, w // p_w

        split_sizes = [self.t_dim, self.h_dim, self.w_dim]
        freqs_cos = self.freqs_cos.split(split_sizes, dim=1)
        freqs_sin = self.freqs_sin.split(split_sizes, dim=1)

        # Broadcast frequencies to 3D grid: [Time, Height, Width]
        f_cos_t = freqs_cos[0][:ppf].view(ppf, 1, 1, -1).expand(ppf, pph, ppw, -1)
        f_sin_t = freqs_sin[0][:ppf].view(ppf, 1, 1, -1).expand(ppf, pph, ppw, -1)

        f_cos_h = freqs_cos[1][:pph].view(1, pph, 1, -1).expand(ppf, pph, ppw, -1)
        f_sin_h = freqs_sin[1][:pph].view(1, pph, 1, -1).expand(ppf, pph, ppw, -1)

        f_cos_w = freqs_cos[2][:ppw].view(1, 1, ppw, -1).expand(ppf, pph, ppw, -1)
        f_sin_w = freqs_sin[2][:ppw].view(1, 1, ppw, -1).expand(ppf, pph, ppw, -1)

        # Concatenate and flatten for Attention [1, SeqLen, 1, Dim] (SHD format)
        # New Attention module applies RoPE in [B, S, H, D] layout before reshaping to [B, H, S, D]
        return (
            torch.cat([f_cos_t, f_cos_h, f_cos_w], dim=-1).flatten(0, 2).unsqueeze(0).unsqueeze(2),
            torch.cat([f_sin_t, f_sin_h, f_sin_w], dim=-1).flatten(0, 2).unsqueeze(0).unsqueeze(2),
        )


# =========================================================================
# 2. Embeddings & Attention
# =========================================================================


class WanImageEmbedding(nn.Module):
    """Image embedding for I2V models (Wan 2.1/2.2)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        pos_embed_seq_len: int = None,
        model_config: DiffusionModelConfig = None,
    ):
        super().__init__()
        dtype = model_config.torch_dtype if model_config else None
        # LayerNorm weights in fp32 (matches internal float32 normalization; avoids bf16/fp32 mismatch).
        self.norm1 = LayerNorm(
            hidden_size=in_features, eps=1e-5, dtype=torch.float32, has_weights=True, has_bias=True
        )

        # Match HF FeedForward structure: Linear(in, in) → GELU → Linear(in, out)
        self.ff_in = Linear(
            in_features,
            in_features,
            bias=True,
            dtype=dtype,
            mapping=model_config.mapping if model_config else None,
            quant_config=model_config.quant_config if model_config else None,
            skip_create_weights_in_init=model_config.skip_create_weights_in_init
            if model_config
            else False,
            force_dynamic_quantization=model_config.force_dynamic_quantization
            if model_config
            else False,
            reduce_output=False,
        )
        self.ff_out = Linear(
            in_features,
            out_features,
            bias=True,
            dtype=dtype,
            mapping=model_config.mapping if model_config else None,
            quant_config=model_config.quant_config if model_config else None,
            skip_create_weights_in_init=model_config.skip_create_weights_in_init
            if model_config
            else False,
            force_dynamic_quantization=model_config.force_dynamic_quantization
            if model_config
            else False,
            reduce_output=False,
        )

        self.norm2 = LayerNorm(
            hidden_size=out_features, eps=1e-5, dtype=torch.float32, has_weights=True, has_bias=True
        )

        if pos_embed_seq_len is not None:
            self.pos_embed = nn.Parameter(torch.zeros(1, pos_embed_seq_len, in_features))
        else:
            self.pos_embed = None

    def forward(self, encoder_hidden_states_image: torch.Tensor) -> torch.Tensor:
        if self.pos_embed is not None:
            batch_size, seq_len, embed_dim = encoder_hidden_states_image.shape
            encoder_hidden_states_image = encoder_hidden_states_image.view(
                -1, 2 * seq_len, embed_dim
            )
            encoder_hidden_states_image = encoder_hidden_states_image + self.pos_embed

        hidden_states = self.norm1(encoder_hidden_states_image)
        hidden_states = self.ff_in(hidden_states)
        hidden_states = F.gelu(hidden_states)
        hidden_states = self.ff_out(hidden_states)
        hidden_states = self.norm2(hidden_states)
        return hidden_states


class WanTimeTextImageEmbedding(nn.Module):
    def __init__(
        self,
        dim,
        time_freq_dim,
        time_proj_dim,
        text_embed_dim,
        model_config: DiffusionModelConfig,
        image_embed_dim: int = None,
        pos_embed_seq_len: int = None,
    ):
        super().__init__()
        dtype = model_config.torch_dtype
        quant_config = model_config.quant_config
        skip_create_weights = model_config.skip_create_weights_in_init
        force_dynamic_quant = model_config.force_dynamic_quantization

        self.timesteps_proj = Timesteps(
            num_channels=time_freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0
        )
        self.time_embedder = TimestepEmbedding(in_channels=time_freq_dim, time_embed_dim=dim)
        self.act_fn = nn.SiLU()

        self.time_proj = Linear(
            dim,
            time_proj_dim,
            dtype=dtype,
            mapping=model_config.mapping,
            quant_config=quant_config,
            skip_create_weights_in_init=skip_create_weights,
            force_dynamic_quantization=force_dynamic_quant,
            reduce_output=False,
        )
        self.text_embedder = PixArtAlphaTextProjection(text_embed_dim, dim, act_fn="gelu_tanh")

        self.image_embedder = None
        if image_embed_dim is not None:
            self.image_embedder = WanImageEmbedding(
                image_embed_dim, dim, pos_embed_seq_len=pos_embed_seq_len, model_config=model_config
            )

    def forward(
        self,
        timestep,
        encoder_hidden_states,
        encoder_hidden_states_image=None,
        timestep_seq_len=None,
    ):
        timestep = self.timesteps_proj(timestep)

        # Unflatten timestep if seq_len is provided
        if timestep_seq_len is not None:
            timestep = timestep.unflatten(0, (-1, timestep_seq_len))

        # Get time_embedder dtype
        time_embedder_dtype = next(iter(self.time_embedder.parameters())).dtype
        if timestep.dtype != time_embedder_dtype and time_embedder_dtype not in [
            torch.float8_e4m3fn,
            torch.float8_e5m2,
        ]:
            timestep = timestep.to(time_embedder_dtype)

        temb = self.time_embedder(timestep).type_as(encoder_hidden_states)

        temb_proj = self.time_proj(self.act_fn(temb))

        encoder_hidden_states = self.text_embedder(encoder_hidden_states)

        if encoder_hidden_states_image is not None and self.image_embedder is not None:
            encoder_hidden_states_image = self.image_embedder(encoder_hidden_states_image)

        return temb, temb_proj, encoder_hidden_states, encoder_hidden_states_image


class WanFfnResidual(NamedTuple):
    """A static-FP8 block's FFN gated residual, x + gate * (y + y_bias), left to the next block.

    The next block applies it in its AdaLN1 row pass instead of a separate residual pass.
    """

    y: torch.Tensor
    y_bias: Optional[torch.Tensor]
    gate: torch.Tensor

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """x + gate * (y + y_bias) in its own residual pass."""
        x_out, _ = residual_norm_quant(
            x,
            ResidualNormMode.RESIDUAL_ONLY,
            x.shape[1],
            y=self.y,
            y_bias=self.y_bias,
            gate=self.gate,
        )
        return x_out


def _default_vsa_gate(linear: Linear, bias_value: float) -> None:
    """Default a VSA gate Linear absent from the checkpoint: weight=0, bias=bias_value
    (G_c=0 / G_f=1, preserving dense behavior at sparsity=0)."""
    if not linear._weights_created:
        linear.create_weights()
    if linear.weight.is_meta:
        return
    with torch.no_grad():
        linear.weight.zero_()
        if linear.bias is not None:
            linear.bias.fill_(bias_value)


class WanBlock(nn.Module):
    def __init__(
        self,
        model_config: DiffusionModelConfig,
        _layer_idx: int,
        added_kv_proj_dim: int = None,
    ):
        super().__init__()
        config = model_config.pretrained_config

        if hasattr(config, "hidden_size"):
            hidden_size = config.hidden_size
        elif hasattr(config, "attention_head_dim") and hasattr(config, "num_attention_heads"):
            hidden_size = config.attention_head_dim * config.num_attention_heads
        else:
            hidden_size = 1536

        # Wan 2.1 1.3B defaults
        num_heads = getattr(config, "num_attention_heads", 12)
        head_dim = getattr(config, "attention_head_dim", 128)
        ffn_dim = getattr(config, "ffn_dim", 8960)
        eps = getattr(config, "eps", 1e-6)
        cross_attn_norm = getattr(config, "cross_attn_norm", True)

        dtype = model_config.torch_dtype
        quant_config = model_config.quant_config
        skip_create_weights = model_config.skip_create_weights_in_init
        force_dynamic_quant = model_config.force_dynamic_quantization

        # Store for I2V reshaping logic
        self.num_heads = num_heads
        self.head_dim = head_dim

        # LayerNorm weights in fp32 (matches internal float32 normalization; avoids bf16/fp32 mismatch).
        self.norm1 = LayerNorm(
            hidden_size=hidden_size, eps=eps, dtype=torch.float32, has_weights=False, has_bias=False
        )

        # Self-attention with fused QKV. All WAN variants (1.3B 12h, 5B 24h,
        # 14B 40h) fit the default fused_dit_qk_norm_rope op's full-dim
        # template now that the num_heads cap is 64 (post-survey 2026-05).
        # However, this kernel does not support TP due to the cross-head
        # normalization being a collective op. Thus, we must disable it if
        # using TP.
        # When ulysses_size > 1 AND parallel.async_ulysses is set, switch
        # to SEPARATE_QKV so V/Q/K projections can stream-pipeline through
        # the async ulysses A2A path.
        tp_size = model_config.mapping.tp_size if model_config.mapping else 1
        vgm_self = model_config.visual_gen_mapping
        ulysses_size_self = vgm_self.ulysses_size if vgm_self is not None else 1
        _async_a2a = model_config.parallel.async_ulysses if model_config is not None else False
        self._use_async_ulysses = bool(ulysses_size_self > 1) and _async_a2a
        _qkv_mode_self = QKVMode.SEPARATE_QKV if self._use_async_ulysses else QKVMode.FUSE_QKV
        self.attn1 = Attention(
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            head_dim=head_dim,
            qkv_mode=_qkv_mode_self,
            qk_norm=True,
            eps=eps,
            # fuse_qk_norm_rope=True drives the packed kernel on sync (FUSE_QKV)
            # and the split kernel on async (SEPARATE_QKV via forward_async).
            # Disabled when TP>1 since the fused kernel lacks cross-rank
            # all-reduce for the cross-head RMSNorm variance.
            fuse_qk_norm_rope=(tp_size == 1),
            config=model_config,
            layer_idx=_layer_idx,
            async_ulysses=self._use_async_ulysses,
            separate_qkv_is_self_attention=True,
            module_name=f"blocks.{_layer_idx}.attn1",
        )

        # Cross-attention with separate Q, K, V
        self.attn2 = Attention(
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            head_dim=head_dim,
            qkv_mode=QKVMode.SEPARATE_QKV,
            qk_norm=True,
            eps=eps,
            config=model_config,
            layer_idx=_layer_idx,
            module_name=f"blocks.{_layer_idx}.attn2",
            enable_sequence_parallel=False,
        )

        if cross_attn_norm:
            self.norm2 = LayerNorm(
                hidden_size=hidden_size,
                eps=eps,
                dtype=torch.float32,
                has_weights=True,
                has_bias=True,
            )
        else:
            self.norm2 = nn.Identity()
        self.norm3 = LayerNorm(
            hidden_size=hidden_size, eps=eps, dtype=torch.float32, has_weights=False, has_bias=False
        )

        # FP4 input scales propagated from downstream Linear modules in post_load_weights().
        # None until post_load_weights is called; fusion is skipped when None.
        self._norm1_fp4_scale: Optional[torch.Tensor] = None
        self._norm2_fp4_scale: Optional[torch.Tensor] = None
        self._norm3_fp4_scale: Optional[torch.Tensor] = None
        self._fused_ln_supported = hidden_size == 5120
        # Static-FP8 block fusions, decided by plan_fp8_fusions() after weights are loaded.
        self._fp8_block = False
        self._fp8_deferred_rescale = False
        # Why plan_fp8_fusions() left this block unfused (empty when it fused or never ran).
        self.fp8_fusion_blockers: list[str] = []
        self._tp_size = tp_size
        # expand_timesteps (e.g. TI2V-5B) always hands blocks a per-token [B, S, 6, H] temb,
        # which the fused path does not take.
        self._expand_timesteps = bool(getattr(config, "expand_timesteps", False))

        self._pertoken_adaln = WanPerTokenAdaLN(
            hidden_size,
            dtype,
            competing_fusion=self._fused_ln_supported,
        )

        self.ffn = MLP(
            hidden_size=hidden_size,
            intermediate_size=ffn_dim,
            bias=True,
            activation=gelu_tanh,  # named (not a lambda) so MLP can detect+fuse GELU+NVFP4
            dtype=dtype,
            config=model_config,
            layer_idx=_layer_idx,
            reduce_output=(tp_size != 1),
            enable_gemm_allreduce_fusion=not model_config.parallel.token_sharded_tp,
        )

        # VSA gates are shared by the backend-specific fine-stage implementations.
        # G_c weights the coarse branch; G_f weights the fine branch.
        self.to_gate_compress = None
        self.to_gate_fine = None
        _attn_cfg = getattr(model_config, "attention", None)
        _sa_cfg = getattr(_attn_cfg, "sparse_attention_config", None) if _attn_cfg else None
        _is_vsa = (
            _attn_cfg is not None
            and _sa_cfg is not None
            and getattr(_sa_cfg, "algorithm", None) == "vsa"
        )
        if _is_vsa and model_config.parallel.token_sharded_tp:
            raise ValueError(
                "Token-sharded TP does not support Video Sparse Attention yet: the VSA gates are "
                "projected from the token-sharded block input. Unset parallel_config.tp_layout "
                "or disable VSA."
            )
        if _is_vsa:
            q_dim = num_heads * head_dim
            gate_tp_mode = TensorParallelMode.COLUMN if tp_size > 1 else None
            self.to_gate_compress = Linear(
                hidden_size,
                q_dim,
                bias=True,
                dtype=dtype,
                mapping=model_config.mapping,
                quant_config=quant_config,
                skip_create_weights_in_init=skip_create_weights,
                force_dynamic_quantization=force_dynamic_quant,
                tensor_parallel_mode=gate_tp_mode,
                reduce_output=False,
                override_tp_sharding=(
                    self.attn1.local_q_dim_start,
                    self.attn1.local_q_dim_end,
                ),
            )
            self.to_gate_fine = Linear(
                hidden_size,
                q_dim,
                bias=True,
                dtype=dtype,
                mapping=model_config.mapping,
                quant_config=quant_config,
                skip_create_weights_in_init=skip_create_weights,
                force_dynamic_quantization=force_dynamic_quant,
                tensor_parallel_mode=gate_tp_mode,
                reduce_output=False,
                override_tp_sharding=(
                    self.attn1.local_q_dim_start,
                    self.attn1.local_q_dim_end,
                ),
            )

        # I2V: Additional K/V projections for image embeddings.
        self.add_k_proj = self.add_v_proj = None
        self.norm_added_k = None
        if added_kv_proj_dim is not None:
            tp_mode = TensorParallelMode.COLUMN if tp_size > 1 else None
            self.add_k_proj = Linear(
                added_kv_proj_dim,
                hidden_size,
                dtype=dtype,
                mapping=model_config.mapping,
                quant_config=quant_config,
                skip_create_weights_in_init=skip_create_weights,
                force_dynamic_quantization=force_dynamic_quant,
                tensor_parallel_mode=tp_mode,
                reduce_output=False,
                override_tp_sharding=(self.attn2.local_kv_dim_start, self.attn2.local_kv_dim_end),
            )
            self.add_v_proj = Linear(
                added_kv_proj_dim,
                hidden_size,
                dtype=dtype,
                mapping=model_config.mapping,
                quant_config=quant_config,
                skip_create_weights_in_init=skip_create_weights,
                force_dynamic_quantization=force_dynamic_quant,
                tensor_parallel_mode=tp_mode,
                reduce_output=False,
                override_tp_sharding=(self.attn2.local_kv_dim_start, self.attn2.local_kv_dim_end),
            )
            self.norm_added_k = RMSNormTPAware(
                hidden_size=hidden_size,
                eps=eps,
                dtype=dtype,
                has_weights=True,
                enable_tp=(tp_size > 1),
                mapping=model_config.mapping,
                override_tp_sharding=(self.attn2.local_kv_dim_start, self.attn2.local_kv_dim_end),
            )

        # Use torch.empty().normal_(std=...) instead of torch.randn()/scale for MetaInitMode compatibility
        self.scale_shift_table = nn.Parameter(
            torch.empty(1, 6, hidden_size).normal_(std=hidden_size**-0.5)
        )

    def plan_fp8_fusions(
        self,
        log: bool = False,
        cross_attention_q_amax: Optional[float] = None,
        lossy_attention: bool = False,
    ) -> bool:
        """Enable the static-FP8 fusions when every site supports them; returns whether it did.

        The sites: AdaLN1/LayerNorm2/AdaLN3 + FP8 quantization in one row kernel with the
        preceding gated residual, the projection biases in GEMM epilogues or the next row kernel,
        the FFN up-projection GELU with FP8 output, and FP8 attention output into to_out.

        ``lossy_attention`` (pipeline_config enable_fp8_lossy_attention) also enables the lossy
        attention steps where supported: the deferred FP8 self-attention output rescale (on the
        fused path only) and the static-scale FP8 cross-attention Q (with
        ``cross_attention_q_amax``, a calibrated Q maximum, when given).
        """
        attn1, attn2, ffn = self.attn1, self.attn2, self.ffn
        # Start from the unfused state, so a rejected or failed plan leaves no fusion enabled.
        self._disable_fp8_fusions()
        linears = {
            "attn1.qkv_proj": getattr(attn1, "qkv_proj", None),
            "attn1.to_out": attn1.to_out[0],
            "attn2.to_q": getattr(attn2, "to_q", None),
            "attn2.to_out": attn2.to_out[0],
            "ffn.up_proj": ffn.up_proj,
            "ffn.down_proj": ffn.down_proj,
        }
        reasons = []
        if not torch.ops.trtllm.fused_residual_norm_quant_supported(attn1.hidden_size):
            reasons.append(f"no row kernel for hidden size {attn1.hidden_size}")
        not_fp8 = [
            name
            for name, linear in linears.items()
            if linear is None or not linear.quant_method.supports_cublas_epilogues(linear)
        ]
        if not_fp8:
            reasons.append(f"not static FP8 on the cuBLAS path: {', '.join(not_fp8)}")
        if self._tp_size > 1:
            reasons.append(f"tensor parallelism (tp_size={self._tp_size})")
        if self._expand_timesteps:
            reasons.append("expand_timesteps (per-token temb)")
        if self._use_async_ulysses:
            reasons.append("async Ulysses")
        if self.add_k_proj is not None:
            reasons.append("image cross-attention")
        if self.to_gate_compress is not None:
            reasons.append("video sparse attention gates")
        if not isinstance(self.norm2, LayerNorm) or self.norm2.weight is None:
            reasons.append("norm2 without affine weights")
        try:
            if not reasons and not ffn.enable_fp8_gelu_fusion():
                reasons.append("FFN GELU epilogue unsupported")
            self.fp8_fusion_blockers = reasons
            if reasons:
                self._disable_fp8_fusions()
                if log:
                    logger.info(f"Wan FP8 block fusions off: {'; '.join(reasons)}.")
                return False
            linears["attn1.qkv_proj"].enable_fp8_bias_epilogue()
            linears["attn2.to_q"].enable_fp8_bias_epilogue()
            fp8_attention_out = attn1.enable_fp8_output()
            deferred_rescale = lossy_attention and attn1.defer_fp8_rescale(True)
            # Raises for a rejected calibrated maximum.
            fp8_cross_attention = lossy_attention and attn2.enable_fp8_cross_attention(
                cross_attention_q_amax
            )
        except Exception:
            self._disable_fp8_fusions()
            raise
        self._fp8_block = True
        self._fp8_deferred_rescale = deferred_rescale
        if log:
            logger.info(
                f"Wan FP8 block fusions on; FP8 attention output: {fp8_attention_out}; "
                f"deferred FP8 attention rescale: {deferred_rescale}; "
                f"static-FP8 cross-attention: {fp8_cross_attention}."
            )
        return True

    def _disable_fp8_fusions(self) -> None:
        """Back to the unfused block: no GEMM epilogue, FP8 output or cross-attention fusion."""
        attn1, attn2 = self.attn1, self.attn2
        self._fp8_block = False
        self._fp8_deferred_rescale = False
        self.ffn._use_fp8_gelu_fusion = False
        attn1._fp8_output = False
        attn1.defer_fp8_rescale(False)
        attn2.disable_fp8_cross_attention()
        for linear in (getattr(attn1, "qkv_proj", None), getattr(attn2, "to_q", None)):
            if linear is not None:
                linear._fp8_fuse_bias = False

    def takes_fp8_block_path(self, temb: torch.Tensor, batch_size: int) -> bool:
        """Whether forward() runs the static-FP8 fusions for this temb: per-batch modulation with
        one row per batch entry of x (the fused row kernels index it by batch)."""
        return self._fp8_block and temb.ndim == 3 and temb.shape[0] == batch_size

    def _fused_adaln_quant(self, x, scale_msa, shift_msa, temb, fp4_scale, eps):
        """Shared norm1/norm3 path: flatten x to 2D, build the per-token or
        per-batch modulation rows, and run the fused LayerNorm+AdaLN+NVFP4 op.

        Returns the 2D fused result (Fp4QuantizedTensor when quantizing,
        else a dense tensor). The caller reshapes it back to 3D (norm1) or
        feeds it straight to the MLP's 2D fused-GELU kernel (norm3).
        """
        _x_2d = x.reshape(-1, x.shape[-1])
        if temb.ndim == 4:
            # scale/shift are [B, S, D] here; flatten per-token so each row of
            # _x_2d gets its own modulation row (seq_len_per_batch=1).
            _scale_2d = scale_msa.reshape(-1, scale_msa.shape[-1])
            _shift_2d = shift_msa.reshape(-1, shift_msa.shape[-1])
            _seq_len_per_batch = 1
        else:
            # scale/shift are [B, D] here; one modulation row per batch element.
            _batch_size = temb.shape[0]
            _scale_2d = scale_msa.reshape(_batch_size, -1)
            _shift_2d = shift_msa.reshape(_batch_size, -1)
            _seq_len_per_batch = _x_2d.shape[0] // _batch_size
        return apply_fused_layernorm_adaln_quant(
            _x_2d,
            _scale_2d,
            _shift_2d,
            _seq_len_per_batch,
            fp4_scale,
            eps=eps,
        )

    @staticmethod
    def _reshape_fused_output(normed, shape):
        """Reshape a fused-op output (Fp4QuantizedTensor or dense) from the
        2D op layout back to shape."""
        if isinstance(normed, Fp4QuantizedTensor):
            return Fp4QuantizedTensor(
                normed.fp4_tensor.reshape(*shape[:-1], normed.fp4_tensor.shape[-1]),
                normed.scaling_factor,
                normed.is_sf_swizzled,
            )
        return normed.reshape(shape)

    def forward(
        self,
        x: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        freqs_cos: Optional[torch.Tensor],
        freqs_sin: Optional[torch.Tensor],
        timestep: Optional[torch.Tensor] = None,
        ffn_residual: Optional[WanFfnResidual] = None,
        defer_ffn_residual: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, WanFfnResidual]]:
        """One Wan block on x [B, S, D].

        ffn_residual: the previous block's deferred FFN residual; x is then that block's residual
        stream before it. defer_ffn_residual: on the static-FP8 path, return (x, WanFfnResidual)
        with this block's FFN residual left to the next block; otherwise x.
        """
        if self.takes_fp8_block_path(temb, x.shape[0]):
            return self._forward_fp8(
                x,
                encoder_hidden_states,
                temb,
                freqs_cos,
                freqs_sin,
                timestep,
                ffn_residual,
                defer_ffn_residual,
            )
        if ffn_residual is not None:
            # Only the static-FP8 AdaLN1 pass takes the residual; apply it on its own.
            x = ffn_residual.apply(x)
        pertoken_adaln = self._pertoken_adaln.prepare(x, temb, self.scale_shift_table)
        shift_msa = scale_msa = gate_msa = None
        c_shift_msa = c_scale_msa = c_gate_msa = None
        if pertoken_adaln is None:
            if temb.ndim == 4:
                # temb: batch_size, seq_len, 6, hidden_size
                shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                    self.scale_shift_table.unsqueeze(0).float() + temb.float()
                ).chunk(6, dim=2)
                # batch_size, seq_len, 1, hidden_size -> batch_size, seq_len, hidden_size
                shift_msa = shift_msa.squeeze(2)
                scale_msa = scale_msa.squeeze(2)
                gate_msa = gate_msa.squeeze(2)
                c_shift_msa = c_shift_msa.squeeze(2)
                c_scale_msa = c_scale_msa.squeeze(2)
                c_gate_msa = c_gate_msa.squeeze(2)
            else:
                # temb: batch_size, 6, hidden_size
                shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                    self.scale_shift_table.float() + temb.float()
                ).chunk(6, dim=1)

        if self._fused_ln_supported:
            # x is [B, S, D]; flatten to 2D for the fused op, reshape output back.
            normed = self._fused_adaln_quant(
                x, scale_msa, shift_msa, temb, self._norm1_fp4_scale, self.norm1.variance_epsilon
            )
            normed = self._reshape_fused_output(normed, x.shape)
        elif pertoken_adaln is not None:
            normed = self._pertoken_adaln.normalize_input(
                x, pertoken_adaln, self.norm1.variance_epsilon
            )
        else:
            normed = self.norm1(x.float()) * (1 + scale_msa) + shift_msa
            normed = normed.to(x.dtype)

        # Prepare frequencies for Attention
        freqs = (freqs_cos, freqs_sin) if freqs_cos is not None and freqs_sin is not None else None

        attn1_kwargs = {}
        if self.to_gate_compress is not None:
            attn1_kwargs["gate_compress"] = self.to_gate_compress(normed)
        if self.to_gate_fine is not None:
            attn1_kwargs["gate_fine"] = self.to_gate_fine(normed)

        # Self-attention with RoPE. Async-ulysses dispatches to forward_async
        # so each V/Q/K GEMM + norm + RoPE overlaps with the peer push on the
        # side stream; both paths return 3D [B, S, H*D].
        if self._use_async_ulysses:
            attn1_out = self.attn1.forward_async(
                normed,
                freqs=freqs,
                timestep=timestep,
                **attn1_kwargs,
            )
        else:
            attn1_out = self.attn1(normed, freqs=freqs, timestep=timestep, **attn1_kwargs)

        fused_norm2 = (
            self._pertoken_adaln.add_self_attention_and_normalize(
                x, attn1_out, pertoken_adaln, self.norm2
            )
            if pertoken_adaln is not None
            else None
        )
        if fused_norm2 is not None:
            norm_x, x = fused_norm2
        else:
            if pertoken_adaln is not None:
                gate_msa = self._pertoken_adaln.self_attention_gate(pertoken_adaln)
            x = (x.float() + attn1_out.float() * gate_msa).to(x.dtype)

            if (
                self._fused_ln_supported
                and isinstance(self.norm2, LayerNorm)
                and self.norm2.weight is not None
            ):
                _x_2d = x.reshape(-1, x.shape[-1])
                norm_x = apply_fused_layernorm_affine_quant(
                    _x_2d,
                    self.norm2.weight,
                    self.norm2.bias,
                    self._norm2_fp4_scale,
                    eps=self.norm2.variance_epsilon,
                )
                norm_x = self._reshape_fused_output(norm_x, x.shape)
            else:
                norm_x = self.norm2(x.float()).to(x.dtype)

        # I2V: Split encoder_hidden_states into image and text parts if needed
        encoder_hidden_states_img = None
        encoder_hidden_states_text = encoder_hidden_states
        if self.add_k_proj is not None:
            image_context_length = encoder_hidden_states.shape[1] - 512
            encoder_hidden_states_img = encoder_hidden_states[:, :image_context_length]
            encoder_hidden_states_text = encoder_hidden_states[:, image_context_length:]

        # Text cross-attention
        batch_size, seq_len = norm_x.shape[:2]
        q, k, v = self.attn2.get_qkv(norm_x, encoder_hidden_states_text)
        q, k = self.attn2.apply_qk_norm(q, k)
        attn2_output = self.attn2._attn_impl(
            q,
            k,
            v,
            batch_size=batch_size,
            seq_len=seq_len,
            kv_seq_len=encoder_hidden_states_text.shape[1],
            timestep=timestep,
        )

        # I2V: image cross-attention
        if encoder_hidden_states_img is not None:
            key_img = self.add_k_proj(encoder_hidden_states_img)
            value_img = self.add_v_proj(encoder_hidden_states_img)
            key_img = self.norm_added_k(key_img)
            attn_img_output = self.attn2._attn_impl(
                q,
                key_img,
                value_img,
                batch_size=batch_size,
                seq_len=seq_len,
                kv_seq_len=encoder_hidden_states_img.shape[1],
                timestep=timestep,
            )
            attn2_output = attn2_output + attn_img_output

        # Apply to_out once to the combined (text + image) attention output
        attn2_proj = self.attn2.to_out[0](attn2_output)

        # 3. Feed-forward. Mirrors norm1: fused LN+AdaLN (with optional NVFP4
        # quant) reshaped back to [B, S, D]; self.ffn consumes it.
        if self._fused_ln_supported:
            x = x + attn2_proj
            normed = self._fused_adaln_quant(
                x,
                c_scale_msa,
                c_shift_msa,
                temb,
                self._norm3_fp4_scale,
                self.norm3.variance_epsilon,
            )
            normed = self._reshape_fused_output(normed, x.shape)
        elif pertoken_adaln is not None:
            normed, x = self._pertoken_adaln.add_cross_attention_and_normalize(
                x,
                attn2_proj,
                pertoken_adaln,
                self.norm3.variance_epsilon,
            )
        else:
            x = x + attn2_proj
            normed = self.norm3(x.float()) * (1 + c_scale_msa) + c_shift_msa
            normed = normed.to(x.dtype)
        ffn_out = self.ffn(normed)

        if pertoken_adaln is not None:
            c_gate_msa = self._pertoken_adaln.ffn_gate(pertoken_adaln)
        x = (x.float() + ffn_out.float() * c_gate_msa).to(x.dtype)

        return x

    def _forward_fp8(
        self,
        x: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        freqs_cos: Optional[torch.Tensor],
        freqs_sin: Optional[torch.Tensor],
        timestep: Optional[torch.Tensor],
        ffn_residual: Optional[WanFfnResidual],
        defer_ffn_residual: bool,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, WanFfnResidual]]:
        """The block on the static-FP8 path planned by plan_fp8_fusions().

        Each row kernel adds the bias the previous projection deferred, applies the gated
        residual, normalizes and quantizes to FP8 for the next projection, so the steps only work
        together: AdaLN1 (after the previous block's FFN residual, when handed over) for the QKV
        projection, LayerNorm2 after self-attention for the cross-attention Q, and AdaLN3 after
        cross-attention for the FFN up-projection. The planner rules out per-token temb, async
        Ulysses, VSA gates and image cross-attention, so none of them appear here.
        """
        # temb: batch_size, 6, hidden_size
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
            self.scale_shift_table.float() + temb.float()
        ).chunk(6, dim=1)
        batch_size, seq_len = x.shape[:2]

        # (Previous block's FFN residual +) AdaLN1 + FP8 quantization for the QKV projection.
        y, y_bias, gate = ffn_residual or (None, None, None)
        x_updated, normed = residual_norm_quant(
            x,
            ResidualNormMode.ADA_LAYER_NORM,
            seq_len,
            y=y,
            y_bias=y_bias,
            gate=gate,
            weight=scale_msa,
            bias=shift_msa,
            eps=self.norm1.variance_epsilon,
            inv_out_scale=self.attn1.qkv_proj.inv_input_scale,
        )
        if x_updated is not None:
            x = x_updated

        freqs = (freqs_cos, freqs_sin) if freqs_cos is not None and freqs_sin is not None else None
        # Only this path may take the deferred FP8 rescale that the planner enabled; forward()'s
        # unfused path calls attn1 without it.
        attn1_out = self.attn1(
            normed,
            freqs=freqs,
            timestep=timestep,
            defer_out_bias=True,
            allow_deferred_fp8_rescale=True,
        )

        # to_out bias + gated residual + LayerNorm2 + FP8 quantization for the cross-attn Q.
        x, norm_x = residual_norm_quant(
            x,
            ResidualNormMode.LAYER_NORM,
            seq_len,
            y=attn1_out,
            y_bias=self.attn1.to_out[0].bias,
            gate=gate_msa,
            weight=self.norm2.weight,
            bias=self.norm2.bias,
            eps=self.norm2.variance_epsilon,
            inv_out_scale=self.attn2.to_q.inv_input_scale,
        )

        q, k, v = self.attn2.get_qkv(norm_x, encoder_hidden_states)
        kv_seq_len = encoder_hidden_states.shape[1]
        if self.attn2.static_fp8_cross_attention:
            # Static-FP8 Q (norm_q + quantization in one kernel); e4m3 output for to_out.
            attn2_output = self.attn2.fp8_cross_attention(
                q,
                k,
                v,
                batch_size=batch_size,
                seq_len=seq_len,
                kv_seq_len=kv_seq_len,
                timestep=timestep,
            )
        else:
            q, k = self.attn2.apply_qk_norm(q, k)
            attn2_output = self.attn2._attn_impl(
                q,
                k,
                v,
                batch_size=batch_size,
                seq_len=seq_len,
                kv_seq_len=kv_seq_len,
                timestep=timestep,
            )
        attn2_proj = self.attn2.to_out[0].forward_without_bias(attn2_output)

        # to_out bias + residual + AdaLN3 + FP8 quantization for the FFN up-projection.
        x, normed = residual_norm_quant(
            x,
            ResidualNormMode.ADA_LAYER_NORM,
            seq_len,
            y=attn2_proj,
            y_bias=self.attn2.to_out[0].bias,
            weight=c_scale_msa,
            bias=c_shift_msa,
            eps=self.norm3.variance_epsilon,
            inv_out_scale=self.ffn.up_proj.inv_input_scale,
        )

        # down_proj bias + gated residual, here or in the next block's AdaLN1 pass.
        ffn_out = self.ffn(normed, defer_down_bias=True)
        residual = WanFfnResidual(ffn_out, self.ffn.down_proj.bias, c_gate_msa)
        if defer_ffn_residual:
            return x, residual
        return residual.apply(x)


def load_cross_attention_q_amax(path: str) -> Dict[str, float]:
    """Calibrated cross-attention Q maxima, ``{module name: amax * margin}``, from a JSON file.

    The file holds ``{"margin": m, "amax": {"transformer.blocks.0.attn2": a, ...}}``: the maximum
    of |norm_q(q)| per cross-attention layer over a calibration set, and the headroom factor
    applied on top. An empty path returns no entries, so every layer derives its scale from
    the RMSNorm bound.
    """
    if not isinstance(path, str):
        raise ValueError(f"fp8_cross_attention_q_amax must be a file path, got {path!r}")
    if not path:
        return {}
    with open(path, encoding="utf-8") as f:
        table = json.load(f)
    if not isinstance(table, dict) or not isinstance(table.get("amax"), dict):
        raise ValueError(f"{path}: expected an object with an 'amax' object of layer maxima")
    margin = table.get("margin", 1.0)
    if not _is_finite_number(margin) or margin < 1.0:
        raise ValueError(f"{path}: margin must be a number of at least 1, got {margin!r}")
    # The maximum with its margin must keep the e4m3 scale and its reciprocal finite.
    invalid = sorted(
        name
        for name, amax in table["amax"].items()
        if not _is_finite_number(amax)
        or not FP8_CROSS_ATTENTION_Q_MIN_AMAX
        <= float(amax) * margin
        <= FP8_CROSS_ATTENTION_Q_MAX_AMAX
    )
    if invalid:
        raise ValueError(
            f"{path}: maxima times the margin must be numbers between "
            f"{FP8_CROSS_ATTENTION_Q_MIN_AMAX} and {FP8_CROSS_ATTENTION_Q_MAX_AMAX}; "
            f"invalid entries: {invalid}"
        )
    return {name: float(amax) * margin for name, amax in table["amax"].items()}


_COMPONENT_PREFIX = re.compile(r"transformer(_2)?\.")


def _is_finite_number(value: object) -> bool:
    """A JSON number (not a bool) that is finite."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _modulation_kernel_applies(
    x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, out_dtype: torch.dtype
) -> bool:
    """Whether bf16(x * (1 + scale) + shift) runs as trtllm::dit_ada_modulate (per-batch fp32
    rows, hidden a multiple of 8)."""
    return bool(
        x.is_cuda
        and x.numel() > 0
        and x.shape[-1] % 8 == 0
        and x.dtype == torch.bfloat16
        and out_dtype == torch.bfloat16
        and x.dim() == 3
        and x.is_contiguous()
        and scale.dtype == torch.float32
        and shift.dtype == torch.float32
        and scale.device == x.device
        and shift.device == x.device
        and scale.shape == shift.shape == (x.shape[0], 1, x.shape[-1])
    )


class WanTransformer3DModel(BaseDiffusionModel):
    _supports_gradient_checkpointing = True
    _supports_token_sharded_tp = True
    _supports_token_order = True

    def __init__(
        self,
        model_config: DiffusionModelConfig,
    ):
        super().__init__(model_config)

        vgm = model_config.visual_gen_mapping

        num_heads = getattr(model_config.pretrained_config, "num_attention_heads", 12)
        self.sharder = SequenceSharder.from_vgm(vgm, num_attention_heads=num_heads)

        config = model_config.pretrained_config

        dtype = model_config.torch_dtype
        quant_config = model_config.quant_config
        skip_create_weights = model_config.skip_create_weights_in_init
        force_dynamic_quant = model_config.force_dynamic_quantization

        if hasattr(config, "hidden_size"):
            hidden_size = config.hidden_size
        elif hasattr(config, "attention_head_dim") and hasattr(config, "num_attention_heads"):
            hidden_size = config.attention_head_dim * config.num_attention_heads
        else:
            hidden_size = 1536  # Wan 1.3B default

        num_layers = getattr(config, "num_layers", 30)
        attention_head_dim = getattr(config, "attention_head_dim", 128)
        in_channels = getattr(config, "in_channels", 16)
        out_channels = getattr(config, "out_channels", 16)
        text_dim = getattr(config, "text_dim", 4096)
        freq_dim = getattr(config, "freq_dim", 256)
        patch_size = getattr(config, "patch_size", [1, 2, 2])
        image_embed_dim = getattr(config, "image_dim", None)  # e.g., 1280 for I2V
        added_kv_proj_dim = getattr(config, "added_kv_proj_dim", None)
        pos_embed_seq_len = getattr(config, "pos_embed_seq_len", None)

        # Calculate FFN Dim
        ffn_dim = getattr(config, "ffn_dim", None)
        if ffn_dim is None:
            ffn_dim = (
                13824
                if hidden_size == 5120
                else (8960 if hidden_size == 1536 else int(hidden_size * 4))
            )

        # Store config for unpatchify and pipeline compatibility
        self.config = type(
            "Config",
            (),
            {
                "patch_size": patch_size,
                "hidden_size": hidden_size,
                "image_dim": image_embed_dim,
                "in_channels": in_channels,
                "out_channels": out_channels,
                "num_layers": num_layers,
                "expand_timesteps": getattr(config, "expand_timesteps", False),
            },
        )()

        self.patch_embedding = nn.Conv3d(
            in_channels,
            hidden_size,
            kernel_size=patch_size,
            stride=patch_size,
            dtype=dtype,  # use model's target dtype (bf16)
        )

        self.condition_embedder = WanTimeTextImageEmbedding(
            dim=hidden_size,
            time_freq_dim=freq_dim,
            time_proj_dim=hidden_size * 6,
            text_embed_dim=text_dim,
            model_config=model_config,
            image_embed_dim=image_embed_dim,
            pos_embed_seq_len=pos_embed_seq_len,
        )

        self.blocks = nn.ModuleList(
            [
                WanBlock(
                    model_config=model_config,
                    _layer_idx=i,
                    added_kv_proj_dim=added_kv_proj_dim,
                )
                for i in range(num_layers)
            ]
        )
        self._pertoken_adaln_runtime = WanPerTokenAdaLNRuntime(
            [block._pertoken_adaln for block in self.blocks]
        )

        self.rope = WanRotaryPosEmbed(attention_head_dim, patch_size, max_seq_len=1024)

        # Optional Z-order token permutation around the block stack, for
        # block-sparse attention (SolAttentionConfig.token_order="morton").
        _attn_cfg = getattr(model_config, "attention", None)
        _sa_cfg = getattr(_attn_cfg, "sparse_attention_config", None) if _attn_cfg else None
        self._token_reorder = TokenReorder(resolve_token_order(_sa_cfg))

        # LayerNorm weights in fp32 (matches internal float32 normalization; avoids bf16/fp32 mismatch).
        self.norm_out = LayerNorm(
            hidden_size=hidden_size,
            eps=1e-6,
            dtype=torch.float32,
            has_weights=False,
            has_bias=False,
        )

        self.proj_out = Linear(
            hidden_size,
            out_channels * math.prod(patch_size),
            dtype=dtype,
            mapping=model_config.mapping,
            quant_config=quant_config,
            skip_create_weights_in_init=skip_create_weights,
            force_dynamic_quantization=force_dynamic_quant,
            reduce_output=False,
        )
        # Use torch.empty().normal_(std=...) instead of torch.randn()/scale for MetaInitMode compatibility
        self.scale_shift_table = nn.Parameter(
            torch.empty(1, 2, hidden_size).normal_(std=hidden_size**-0.5)
        )
        # One-pass output-head modulation; post_load_weights turns it on with the planned
        # static-FP8 block fusions, so other runs keep the eager ops.
        self._fused_output_modulation = False

        self.__post_init__()
        self._apply_tp_layout()

    @property
    def device(self):
        return get_parameter_device(self)

    def __post_init__(self):
        self.apply_quant_config_exclude_modules()

        for _, module in self.named_modules():
            if callable(getattr(module, "create_weights", None)):
                module.create_weights()

    def apply_quant_config_exclude_modules(self):
        quant_config = self.model_config.quant_config
        if quant_config is None or quant_config.exclude_modules is None:
            return

        kv_cache_quant_algo = quant_config.kv_cache_quant_algo if quant_config else None
        no_quant_config = QuantConfig(kv_cache_quant_algo=kv_cache_quant_algo)

        for name, module in self.named_modules():
            if isinstance(module, Linear):
                is_excluded = quant_config.is_module_excluded_from_quantization(name)
                if is_excluded and getattr(module, "quant_config", None) is not None:
                    module.quant_config = no_quant_config

    def unpatchify(self, x, original_shape):
        N, C, T, H, W = original_shape
        pt, ph, pw = self.config.patch_size
        gt, gh, gw = T // pt, H // ph, W // pw
        # Use output channels instead of input channels for unpatchifying
        out_channels = self.proj_out.out_features // (pt * ph * pw)
        return (
            x.view(N, gt, gh, gw, pt, ph, pw, out_channels)
            .permute(0, 7, 1, 4, 2, 5, 3, 6)
            .reshape(N, out_channels, T, H, W)
        )

    def forward(
        self,
        hidden_states,
        timestep: Optional[torch.Tensor] = None,
        encoder_hidden_states=None,
        encoder_hidden_states_image=None,
        **kwargs,
    ):
        """
        Forward pass with optional sequence parallelism (Ring, Ulysses, or Attention2D).

        When sharder is active:
            1. Shard input sequence (and matching RoPE) across ranks: [B, S] -> [B, S/P]
            2. Each block's attention handles cross-rank communication internally
            3. All-gather output sequence: [B, S/P] -> [B, S]

        When TeaCache is enabled, TeaCacheHook intercepts and replaces this call.

        Args:
            timestep: Normalized scheduler timestep tensor in [0, 1].
        """
        original_shape = hidden_states.shape
        B, C, T, H, W = original_shape
        pt, ph, pw = self.config.patch_size

        # Generate WAN RoPE frequencies
        freqs_cos, freqs_sin = self.rope(hidden_states)

        # Patchify and flatten: [B, C, T, H, W] -> [B, S, hidden_size]
        x = self.patch_embedding(hidden_states).flatten(2).transpose(1, 2)

        # Reorder tokens and RoPE together; the inverse is applied after the
        # block stack (no-op for the native order).
        self._token_reorder.prepare((T // pt, H // ph, W // pw), x.device)
        x = self._token_reorder.permute(x, dim=1)
        freqs_cos = self._token_reorder.permute(freqs_cos, dim=1)
        freqs_sin = self._token_reorder.permute(freqs_sin, dim=1)

        # Shard sequence + matching RoPE across ranks (no-op when sharder is inactive).
        seq_len = x.shape[1]
        x = self.sharder.shard(x, dim=1)
        rope = self.sharder.shard_rope((freqs_cos, freqs_sin), seq_len=seq_len, seq_dim=1)
        if rope is not None:
            freqs_cos, freqs_sin = rope
        # Token-sharded TP: x holds this rank's [n, g, D] sample groups; RoPE stays whole.
        token_sharded = self.sharder.token_sharded_tp

        # Time and text/image embeddings. WAN timestep embeddings use the
        # scheduler's 1000-step scale internally.
        timestep_for_embedding = timestep * 1000
        # Timestep shape: [batch_size] or [batch_size, seq_len]
        if timestep_for_embedding.ndim == 2:
            ts_seq_len = timestep_for_embedding.shape[1]
            timestep_for_embedding = timestep_for_embedding.flatten()
        else:
            ts_seq_len = None

        temb, temb_proj, encoder_hidden_states, encoder_hidden_states_image = (
            self.condition_embedder(
                timestep_for_embedding,
                encoder_hidden_states,
                encoder_hidden_states_image,
                timestep_seq_len=ts_seq_len,
            )
        )
        # Reshape temb_proj based on whether timesteps were expanded
        if ts_seq_len is not None:
            # batch_size, seq_len, 6, hidden_size
            temb_proj = temb_proj.unflatten(2, (6, self.config.hidden_size))
            if self._token_reorder.active and temb_proj.shape[1] != seq_len:
                raise ValueError(
                    f"token_order={self._token_reorder.order!r} needs one timestep per "
                    f"token: got {temb_proj.shape[1]} timesteps for {seq_len} tokens."
                )
            temb_proj = self._token_reorder.permute(temb_proj, dim=1)
            # Shard per-patch temb_proj to match the local sequence chunk
            temb_proj = self.sharder.shard(temb_proj, dim=1, expected_seq_len=seq_len)
        else:
            # batch_size, 6, hidden_size
            temb_proj = temb_proj.unflatten(1, (6, self.config.hidden_size))
            if self.config.expand_timesteps and not token_sharded:
                # x is already sequence-sharded; uniform T2V timesteps only need
                # a local broadcast view for fused AdaLN.
                temb_proj = temb_proj.unsqueeze(1).expand(-1, x.shape[1], -1, -1)
            # Token-sharded TP: the entries of this rank's sample groups (no-op otherwise).
            temb_proj = self.sharder.shard_per_sample(temb_proj)

        # I2V: Concatenate image and text embeddings if image embeddings are provided
        if encoder_hidden_states_image is not None:
            # Handle CFG: duplicate image embeddings if batch dimension is doubled
            if encoder_hidden_states_image.shape[0] != encoder_hidden_states.shape[0]:
                batch_multiplier = (
                    encoder_hidden_states.shape[0] // encoder_hidden_states_image.shape[0]
                )
                encoder_hidden_states_image = encoder_hidden_states_image.repeat(
                    batch_multiplier, 1, 1
                )
            encoder_hidden_states = torch.cat(
                [encoder_hidden_states_image, encoder_hidden_states], dim=1
            )

        if not token_sharded:  # per-token AdaLN kernels stay off on token shards
            x = self._pertoken_adaln_runtime.prepare(x, temb_proj)

        # Transformer blocks (attention handles distributed communication internally). Between
        # two static-FP8 blocks the FFN residual of the first runs in the AdaLN1 pass of the second.
        # Each result is unpacked and its holders deleted at once, so the last block's output tuple
        # and the previous FFN residual (a bf16 [B, S, hidden] tensor each) are not kept alive
        # through the remaining blocks and proj_out.
        handoff = self._ffn_residual_handoff(temb_proj, x.shape[0])
        ffn_residual = None
        for idx, block in enumerate(self.blocks):
            block_kwargs = {}
            if ffn_residual is not None:
                block_kwargs["ffn_residual"] = ffn_residual
            if handoff[idx]:
                block_kwargs["defer_ffn_residual"] = True
            out = block(
                x,
                encoder_hidden_states,
                temb_proj,
                freqs_cos,
                freqs_sin,
                timestep=timestep,
                **block_kwargs,
            )
            x, ffn_residual = out if isinstance(out, tuple) else (out, None)
            del out, block_kwargs

        # All-gather sequence from all ranks: [B, S/P] -> [B, S] (no-op when inactive).
        x = self.sharder.gather(x, dim=1)
        x = self._token_reorder.restore(x, dim=1)

        # Output projection and unpatchify
        if temb.ndim == 3:
            # batch_size, seq_len, hidden_size
            shift, scale = (self.scale_shift_table.unsqueeze(0) + temb.unsqueeze(2)).chunk(2, dim=2)
            shift = shift.squeeze(2)
            scale = scale.squeeze(2)
        else:
            # batch_size, hidden_size
            shift, scale = (self.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)
        if self._fused_output_modulation:
            x = self._modulate_output(self.norm_out(x), scale, shift, hidden_states.dtype)
        else:
            x = self.norm_out(x) * (1 + scale) + shift
            x = x.to(hidden_states.dtype)

        return self.unpatchify(self.proj_out(x), original_shape)

    def _modulate_output(
        self, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        """(x * (1 + scale) + shift).to(out_dtype), in one kernel when the layout allows."""
        if _modulation_kernel_applies(x, scale, shift, out_dtype):
            # One pass with the eager rounding of each operation. scale / shift are [B, 1, D]
            # chunks of the modulation table; the op takes contiguous [B, D] rows.
            batch = x.shape[0]
            return torch.ops.trtllm.dit_ada_modulate(
                x,
                scale.reshape(batch, -1).contiguous(),
                shift.reshape(batch, -1).contiguous(),
                x.shape[1],
            )
        return (x * (1 + scale) + shift).to(out_dtype)

    def _ffn_residual_handoff(self, temb: torch.Tensor, batch_size: int) -> List[bool]:
        """Per block, whether it leaves its FFN residual to the next block for this temb and batch.

        Both blocks must be the planned WanBlocks (possibly behind torch.compile) and both must take
        the static-FP8 path; blocks wrapped by anything else keep their own residual pass.
        """
        blocks = [getattr(block, "_orig_mod", block) for block in self.blocks]
        fp8 = [isinstance(b, WanBlock) and b.takes_fp8_block_path(temb, batch_size) for b in blocks]
        return [fp8[i] and fp8[i + 1] for i in range(len(blocks) - 1)] + [False]

    def load_weights(self, weights: dict) -> None:
        # Remap checkpoint keys to match model structure
        remapped_weights = {}
        for key, value in weights.items():
            # Remap transformer block FFN keys
            if ".ffn.net.0.proj." in key:
                new_key = key.replace(".ffn.net.0.proj.", ".ffn.up_proj.")
                remapped_weights[new_key] = value
            elif ".ffn.net.2." in key:
                new_key = key.replace(".ffn.net.2.", ".ffn.down_proj.")
                remapped_weights[new_key] = value
            # Remap image embedder FF keys
            elif ".image_embedder.ff.net.0.proj." in key:
                new_key = key.replace(".image_embedder.ff.net.0.proj.", ".image_embedder.ff_in.")
                remapped_weights[new_key] = value
            elif ".image_embedder.ff.net.2." in key:
                new_key = key.replace(".image_embedder.ff.net.2.", ".image_embedder.ff_out.")
                remapped_weights[new_key] = value
            # Remap I2V attention keys
            elif ".attn2.add_k_proj." in key:
                new_key = key.replace(".attn2.add_k_proj.", ".add_k_proj.")
                remapped_weights[new_key] = value
            elif ".attn2.add_v_proj." in key:
                new_key = key.replace(".attn2.add_v_proj.", ".add_v_proj.")
                remapped_weights[new_key] = value
            elif ".attn2.norm_added_k." in key:
                new_key = key.replace(".attn2.norm_added_k.", ".norm_added_k.")
                remapped_weights[new_key] = value
            else:
                remapped_weights[key] = value

        weights = remapped_weights

        # Handle root-level parameters (filter_weights doesn't work for empty prefix)
        for param_name, param in self._parameters.items():
            if param is not None and param_name in weights:
                param.data.copy_(weights[param_name].to(self.model_config.torch_dtype))

        params_map = {
            "qkv_proj": ["to_q", "to_k", "to_v"],
        }
        loader = DynamicLinearWeightLoader(self.model_config, params_map=params_map)

        for name, module in tqdm(self.named_modules(), desc="Loading weights"):
            if len(module._parameters) == 0:
                continue

            if isinstance(module, Linear):
                weight_dicts = loader.get_linear_weights(module, name, weights)

                if weight_dicts:
                    loader.load_linear_weights(module, name, weight_dicts)
                # VSA gates absent from the checkpoint default to G_c=0 / G_f=1
                # (dense behavior at sparsity=0).
                elif name.endswith(".to_gate_compress"):
                    _default_vsa_gate(module, 0.0)
                elif name.endswith(".to_gate_fine"):
                    _default_vsa_gate(module, 1.0)
                elif "add_k_proj" in name or "add_v_proj" in name:
                    logger.info(f"[Weight Loading] No weights found for I2V module: {name}")
            elif isinstance(module, RMSNormTPAware):
                module_weights = loader.filter_weights(name, weights)
                module.load_weights(module_weights)
            else:
                module_weights = loader.filter_weights(name, weights)
                for param_name, param in module._parameters.items():
                    if param is not None and param_name in module_weights:
                        param.data.copy_(
                            module_weights[param_name].to(self.model_config.torch_dtype)
                        )

    def post_load_weights(self) -> None:
        """Call post_load_weights on all Linear modules and convert embedders to target dtype."""
        # Convert condition_embedder components to target dtype
        target_dtype = self.model_config.torch_dtype
        if hasattr(self.condition_embedder, "time_embedder"):
            self.condition_embedder.time_embedder.to(target_dtype)
        if hasattr(self.condition_embedder, "text_embedder"):
            self.condition_embedder.text_embedder.to(target_dtype)

        # Call post_load_weights on all Linear modules
        for _, module in self.named_modules():
            if isinstance(module, Linear):
                module.post_load_weights()

        # Wire each norm's fp4_scale from the first downstream Linear that consumes its output.
        for block in self.blocks:
            if not isinstance(block, WanBlock):
                continue
            # qkv_proj exists in FUSE_QKV mode; fall back to to_q in SEPARATE_QKV (async Ulysses).
            attn1_qkv = getattr(block.attn1, "qkv_proj", None) or getattr(block.attn1, "to_q", None)
            block._norm1_fp4_scale = get_nvfp4_input_scale(attn1_qkv)
            block._norm2_fp4_scale = get_nvfp4_input_scale(getattr(block.attn2, "to_q", None))
            block._norm3_fp4_scale = get_nvfp4_input_scale(getattr(block.ffn, "up_proj", None))

        # Blocks of a static per-tensor FP8 checkpoint fuse their GEMM epilogues and residual +
        # norm + quantization; the others keep the unfused path.
        self._fused_output_modulation = False
        extra_attrs = self.model_config.extra_attrs
        block_fusions = extra_attrs.get("enable_fp8_block_fusions")
        if block_fusions is not None and not isinstance(block_fusions, bool):
            raise ValueError(
                f"enable_fp8_block_fusions must be true or false, got {block_fusions!r}"
            )
        q_amax_path = extra_attrs.get("fp8_cross_attention_q_amax")
        if q_amax_path is not None and not isinstance(q_amax_path, str):
            raise ValueError(f"fp8_cross_attention_q_amax must be a file path, got {q_amax_path!r}")
        q_amax_path = q_amax_path or ""
        lossy_attention = extra_attrs.get("enable_fp8_lossy_attention", False)
        if q_amax_path and not lossy_attention:
            logger.warning(
                "fp8_cross_attention_q_amax is set but enable_fp8_lossy_attention is off; "
                "the calibrated maxima are unused."
            )
        if block_fusions is False:
            # Explicit opt-out: every block keeps the unfused path, as before planning.
            logger.info("Wan FP8 block fusions off: enable_fp8_block_fusions is false.")
            if lossy_attention:
                logger.warning(
                    "enable_fp8_lossy_attention is set but enable_fp8_block_fusions is false; "
                    "it is ignored."
                )
            return
        self._plan_fp8_block_fusions(q_amax_path, lossy_attention)

    def _check_q_amax_names(self, q_amax: Dict[str, float], q_amax_path: str) -> None:
        """Every calibrated name must be one of this transformer's cross-attention layers; with a
        component name, names under other components' prefixes belong to other transformers."""
        component = self.model_config.component_name
        layer_names = {
            block.attn2.module_name for block in self.blocks if isinstance(block, WanBlock)
        }
        # Names of the other transformer components are valid here, so only the shape of the prefix
        # can be checked: an unprefixed or misspelled name belongs to no transformer.
        unmatched = sorted(
            name
            for name in q_amax
            if name not in layer_names
            and (
                component is None
                or name.startswith(f"{component}.")
                or not _COMPONENT_PREFIX.match(name)
            )
        )
        if unmatched:
            raise ValueError(
                f"fp8_cross_attention_q_amax ({q_amax_path}): no cross-attention layer named "
                f"{unmatched}; layer names look like {sorted(layer_names)[:1]}."
            )
        if q_amax and not layer_names.intersection(q_amax):
            logger.warning(
                f"fp8_cross_attention_q_amax: none of its {len(q_amax)} layer names match "
                "this transformer's cross-attention layers (e.g. "
                f"{min(layer_names, default='none')}); every layer uses the RMSNorm bound."
            )

    def _plan_fp8_block_fusions(self, q_amax_path: str, lossy_attention: bool) -> None:
        """Plan the static-FP8 fusions of every WanBlock once and log which blocks run fused.
        ``lossy_attention`` adds the lossy attention steps (enable_fp8_lossy_attention). Their
        cross-attention Q scale comes from the RMSNorm bound; the calibrated maxima in
        ``q_amax_path`` replace it afterwards, and the file is read only when a fused block can
        use it. A bad calibration leaves every block unfused."""
        planned = [
            isinstance(block, WanBlock) and block.plan_fp8_fusions(lossy_attention=lossy_attention)
            for block in self.blocks
        ]
        wan_blocks = [
            (block, fused)
            for block, fused in zip(self.blocks, planned)
            if isinstance(block, WanBlock)
        ]
        fused_blocks = [block for block, fused in wan_blocks if fused]
        if fused_blocks and len(fused_blocks) < len(wan_blocks):
            blockers = Counter(
                reason
                for block, fused in wan_blocks
                if not fused
                for reason in block.fp8_fusion_blockers
            )
            details = "; ".join(f"{reason} ({count} blocks)" for reason, count in blockers.items())
            logger.warning(
                f"Wan FP8 block fusions on {len(fused_blocks)} of {len(wan_blocks)} blocks; the "
                f"others run unfused: {details or 'not planned'}."
            )
        elif fused_blocks:
            logger.info(f"Wan FP8 block fusions on all {len(wan_blocks)} blocks.")
        self._fused_output_modulation = bool(fused_blocks)
        if not lossy_attention:
            return
        if not fused_blocks:
            logger.warning(
                "enable_fp8_lossy_attention is set but no Wan block runs the static-FP8 fusions; "
                "it is ignored."
            )
            return
        static_q = [block for block in fused_blocks if block.attn2.static_fp8_cross_attention]
        q_amax: Dict[str, float] = {}
        if static_q and q_amax_path != "":
            try:
                q_amax = load_cross_attention_q_amax(q_amax_path)
                self._check_q_amax_names(q_amax, q_amax_path)
                for block in static_q:
                    if block.attn2.module_name in q_amax:
                        block.attn2.enable_fp8_cross_attention(q_amax[block.attn2.module_name])
            except Exception:
                for block in self.blocks:
                    if isinstance(block, WanBlock):
                        block._disable_fp8_fusions()
                self._fused_output_modulation = False
                raise
        deferred = sum(block._fp8_deferred_rescale for block in fused_blocks)
        logger.info(
            f"Wan deferred FP8 attention rescale on {deferred} of {len(fused_blocks)} fused blocks."
        )
        calibrated = [block for block in static_q if block.attn2.module_name in q_amax]
        logger.info(
            f"Wan static-FP8 cross-attention on {len(static_q)} of {len(fused_blocks)} "
            f"fused blocks ({len(calibrated)} with a calibrated Q maximum); the others "
            "run their cross-attention backend without static FP8 I/O."
        )
