# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FLUX Transformer model implementation.

FLUX Architecture:
- 19 dual-stream blocks (FluxTransformerBlock): Separate processing for image/text
- 38 single-stream blocks (FluxSingleTransformerBlock): Joint processing
- Joint attention mechanism with QK normalization
- 2D RoPE position embeddings

Forward Pass Flow:
1. Embed inputs: x_embedder(latents), context_embedder(text), time_text_embed(timestep, pooled)
2. Compute RoPE from position IDs
3. Run 19 dual-stream blocks: (hidden_states, encoder_hidden_states) processed separately
4. Run 38 single-stream blocks: Concatenate, process, split
5. norm_out + proj_out -> noise prediction
"""

from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
from diffusers.models.embeddings import PixArtAlphaTextProjection as TextProjection
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from tqdm import tqdm

from tensorrt_llm._torch.modules.layer_norm import LayerNorm
from tensorrt_llm._torch.modules.linear import Linear, TensorParallelMode
from tensorrt_llm._torch.modules.mlp import (
    MLP,
    fused_nvfp4_gemm_gelu,
    is_nvfp4_gemm_gelu_fusion_eligible,
)
from tensorrt_llm._torch.utils import Fp4QuantizedTensor, gelu_tanh, maybe_compile
from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.models.flux.attention import FluxJointAttention
from tensorrt_llm._torch.visual_gen.models.flux.joint_proj import FluxJointAttnMLPProj
from tensorrt_llm._torch.visual_gen.models.flux.pos_embed_flux import FluxPosEmbed
from tensorrt_llm._torch.visual_gen.models.modeling import BaseDiffusionModel
from tensorrt_llm._torch.visual_gen.quantization.loader import DynamicLinearWeightLoader
from tensorrt_llm._torch.visual_gen.utils import Modality, SequenceSharder, modality_tags
from tensorrt_llm.logger import logger
from tensorrt_llm.models.modeling_utils import QuantConfig

# HF checkpoint key → our module attribute name
_WEIGHT_KEY_REMAPS = [
    ("net.0.proj.", "up_proj."),  # GELU(proj=Linear) → up_proj Linear
    ("net.2.", "down_proj."),  # net[2] output Linear → down_proj
]


def _remap_checkpoint_keys(weights: dict) -> dict:
    """Remap HuggingFace checkpoint keys to our module attribute names.

    HF diffusers uses nn.ModuleList wrappers that add numeric indices to
    weight key paths. Our simplified module structure uses plain attributes,
    so we translate the keys at load time.
    """
    remapped = {}
    for key, value in weights.items():
        new_key = key
        for old, new in _WEIGHT_KEY_REMAPS:
            new_key = new_key.replace(old, new)
        remapped[new_key] = value
    return remapped


class _FluxLayerNorm(LayerNorm):
    """LayerNorm with a FLUX-local deterministic compilation policy.

    When inlined, the enclosing compiled caller supplies the compiler options.
    """

    @maybe_compile(dynamic=True, options={"deterministic": True})
    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor] = ...,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        return super().forward(hidden_states, residual)


class _AdaLayerNormBase(nn.Module):
    """Base class for adaptive layer normalization variants.

    All variants share the same structure: silu → linear → chunk → norm*scale+shift.
    Subclasses only differ in the number of modulation parameters (num_chunks)
    and how they parse the chunks in forward().
    """

    def __init__(
        self,
        embedding_dim: int,
        num_chunks: int,
        conditioning_embedding_dim: Optional[int] = None,
        eps: float = 1e-5,
        elementwise_affine: bool = False,
        bias: bool = True,
        dtype: torch.dtype = None,
        quant_config=None,
        skip_create_weights: bool = False,
        force_dynamic_quant: bool = False,
    ):
        super().__init__()
        self.silu = nn.SiLU()
        in_dim = (
            conditioning_embedding_dim if conditioning_embedding_dim is not None else embedding_dim
        )
        self.linear = Linear(
            in_dim,
            num_chunks * embedding_dim,
            bias=bias,
            dtype=dtype,
            quant_config=quant_config,
            skip_create_weights_in_init=skip_create_weights,
            force_dynamic_quantization=force_dynamic_quant,
            reduce_output=False,
        )
        self.norm = _FluxLayerNorm(
            hidden_size=embedding_dim,
            eps=eps,
            has_weights=elementwise_affine,
            has_bias=elementwise_affine,
            dtype=dtype,
        )


class AdaLayerNormZero(_AdaLayerNormBase):
    """Adaptive Layer Normalization for dual-stream DiT blocks.

    Returns 5 modulation parameters: (norm_x, gate_msa, shift_mlp, scale_mlp, gate_mlp).
    """

    def __init__(self, embedding_dim: int, num_embeddings: Optional[int] = None, **kwargs):
        super().__init__(embedding_dim, num_chunks=6, **kwargs)

    @maybe_compile(dynamic=True, options={"deterministic": True})
    def forward(
        self, x: torch.Tensor, emb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        emb = self.linear(self.silu(emb))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = emb.chunk(6, dim=1)
        x = self.norm(x) * (1 + scale_msa[:, None]) + shift_msa[:, None]
        return x, gate_msa, shift_mlp, scale_mlp, gate_mlp


class AdaLayerNormZeroSingle(_AdaLayerNormBase):
    """Adaptive Layer Normalization for single-stream blocks.

    Returns 2 modulation parameters: (norm_x, gate).
    """

    def __init__(self, embedding_dim: int, **kwargs):
        super().__init__(embedding_dim, num_chunks=3, **kwargs)

    @maybe_compile(dynamic=True, options={"deterministic": True})
    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.linear(self.silu(emb))
        shift, scale, gate = emb.chunk(3, dim=1)
        x = self.norm(x) * (1 + scale[:, None]) + shift[:, None]
        return x, gate


class AdaLayerNormContinuous(_AdaLayerNormBase):
    """Continuous adaptive layer normalization for output projection.

    Shared by FLUX.1 and FLUX.2. Returns modulated tensor (scale+shift only, no gate).
    """

    def __init__(self, embedding_dim: int, conditioning_embedding_dim: int, **kwargs):
        super().__init__(
            embedding_dim,
            num_chunks=2,
            conditioning_embedding_dim=conditioning_embedding_dim,
            **kwargs,
        )

    @maybe_compile(dynamic=True, options={"deterministic": True})
    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        emb = self.linear(self.silu(emb))
        scale, shift = emb.unsqueeze(1).chunk(2, dim=-1)
        x = self.norm(x) * (1 + scale) + shift
        return x


class CombinedTimestepTextProjEmbeddings(nn.Module):
    """Combined timestep and text projection embeddings (for schnell).

    Uses diffusers embedding classes for compatibility. These small layers
    don't need quantization - the bulk of compute is in transformer blocks.
    Note: Dtype conversion happens via model.to(dtype) after weight loading.
    """

    def __init__(
        self,
        embedding_dim: int,
        pooled_projection_dim: int,
        **kwargs,  # Accept but ignore dtype/quant params for API compatibility
    ):
        super().__init__()
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)
        self.text_embedder = TextProjection(pooled_projection_dim, embedding_dim, act_fn="silu")

    def forward(
        self,
        timestep: torch.Tensor,
        pooled_projection: torch.Tensor,
    ) -> torch.Tensor:
        return self.combine(timestep, *self.embed_conditions(pooled_projection))

    def embed_conditions(self, pooled_projection: torch.Tensor) -> Tuple[torch.Tensor]:
        """Step-invariant part: the pooled-text projection."""
        return (self.text_embedder(pooled_projection),)

    def combine(self, timestep: torch.Tensor, pooled_projections: torch.Tensor) -> torch.Tensor:
        """Add the timestep embedding to the embed_conditions() output."""
        timesteps_proj = self.time_proj(timestep)
        timesteps_emb = self.timestep_embedder(timesteps_proj.to(dtype=pooled_projections.dtype))
        return timesteps_emb + pooled_projections


class CombinedTimestepGuidanceTextProjEmbeddings(nn.Module):
    """Combined timestep, guidance, and text projection embeddings (for dev).

    Uses diffusers embedding classes for compatibility. These small layers
    don't need quantization - the bulk of compute is in transformer blocks.
    Note: Dtype conversion happens via model.to(dtype) after weight loading.
    """

    def __init__(
        self,
        embedding_dim: int,
        pooled_projection_dim: int,
        **kwargs,  # Accept but ignore dtype/quant params for API compatibility
    ):
        super().__init__()
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)
        self.guidance_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)
        self.text_embedder = TextProjection(pooled_projection_dim, embedding_dim, act_fn="silu")

    def forward(
        self,
        timestep: torch.Tensor,
        guidance: torch.Tensor,
        pooled_projection: torch.Tensor,
    ) -> torch.Tensor:
        return self.combine(timestep, *self.embed_conditions(pooled_projection, guidance))

    def embed_conditions(
        self, pooled_projection: torch.Tensor, guidance: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Step-invariant parts: the guidance embedding and the pooled-text projection."""
        guidance_proj = self.time_proj(guidance)
        guidance_emb = self.guidance_embedder(guidance_proj.to(dtype=pooled_projection.dtype))
        return guidance_emb, self.text_embedder(pooled_projection)

    def combine(
        self,
        timestep: torch.Tensor,
        guidance_emb: torch.Tensor,
        pooled_projections: torch.Tensor,
    ) -> torch.Tensor:
        """Add the timestep embedding to the embed_conditions() outputs."""
        timesteps_proj = self.time_proj(timestep)
        timesteps_emb = self.timestep_embedder(timesteps_proj.to(dtype=pooled_projections.dtype))
        return timesteps_emb + guidance_emb + pooled_projections


# Inductor's fused GELU kernel introduces per-element numerical drift in BF16
# that compounds through residual transformer blocks, causing ~6.6 dB PSNR loss
# over 50 denoising steps. Keep the unfused fallback in eager mode while exposing
# gelu_tanh through __wrapped__ for NVFP4 GEMM+GELU fusion eligibility.
# See: pytorch/pytorch#145213
_gelu_tanh_eager = torch.compiler.disable(gelu_tanh)


class FluxTransformerBlock(nn.Module):
    """Dual-stream transformer block for FLUX.

    Processes image and text tokens separately, combines via joint attention,
    then applies separate FFNs.

    Architecture:
    1. AdaLN for image (norm1) and text (norm1_context)
    2. Joint attention (FluxJointAttention with added_kv_proj_dim)
    3. Residual + gated attention output
    4. LayerNorm + modulation for FFN
    5. Separate FFNs for image (ff) and text (ff_context)
    """

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        qk_norm: str = "rms_norm",
        eps: float = 1e-6,
        dtype: torch.dtype = None,
        quant_config=None,
        skip_create_weights: bool = False,
        force_dynamic_quant: bool = False,
        config: Optional[DiffusionModelConfig] = None,
        layer_idx: int = 0,
    ):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx

        tp_size = config.mapping.tp_size if config and config.mapping else 1

        # AdaLN for image and text
        self.norm1 = AdaLayerNormZero(
            dim,
            eps=eps,
            dtype=dtype,
            quant_config=quant_config,
            skip_create_weights=skip_create_weights,
            force_dynamic_quant=force_dynamic_quant,
        )
        self.norm1_context = AdaLayerNormZero(
            dim,
            eps=eps,
            dtype=dtype,
            quant_config=quant_config,
            skip_create_weights=skip_create_weights,
            force_dynamic_quant=force_dynamic_quant,
        )

        # Joint attention
        self.attn = FluxJointAttention(
            hidden_size=dim,
            num_attention_heads=num_attention_heads,
            head_dim=attention_head_dim,
            added_kv_proj_dim=dim,
            bias=True,
            eps=eps,
            config=config,
            layer_idx=layer_idx,
            module_name=f"transformer_blocks.{layer_idx}.attn",
        )

        # FFN normalization (TRT-LLM LayerNorm)
        self.norm2 = _FluxLayerNorm(
            hidden_size=dim, eps=1e-6, has_weights=False, has_bias=False, dtype=dtype
        )
        self.norm2_context = _FluxLayerNorm(
            hidden_size=dim, eps=1e-6, has_weights=False, has_bias=False, dtype=dtype
        )

        # FFN layers (shared TRT-LLM MLP module)
        # HF key remapping (net.0.proj.* → up_proj.*, net.2.* → down_proj.*) in load_weights()
        self.ff = MLP(
            hidden_size=dim,
            intermediate_size=int(dim * 4.0),
            bias=True,
            activation=_gelu_tanh_eager,
            dtype=dtype,
            config=config,
            layer_idx=layer_idx,
            reduce_output=(tp_size != 1),
            nvfp4_gelu_fusion_requires_static_input=True,
        )
        self.ff_context = MLP(
            hidden_size=dim,
            intermediate_size=int(dim * 4.0),
            bias=True,
            activation=_gelu_tanh_eager,
            dtype=dtype,
            config=config,
            layer_idx=layer_idx,
            reduce_output=(tp_size != 1),
            nvfp4_gelu_fusion_requires_static_input=True,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            hidden_states: Image tokens (batch, img_seq, dim)
            encoder_hidden_states: Text tokens (batch, txt_seq, dim)
            temb: Timestep embedding (batch, dim)
            image_rotary_emb: RoPE (cos, sin) tuple
            joint_attention_kwargs: Additional kwargs for attention

        Returns:
            Tuple of (encoder_hidden_states, hidden_states)
        """
        # Image: AdaLN modulation
        norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(
            hidden_states, emb=temb
        )

        # Text: AdaLN modulation
        norm_encoder_hidden_states, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = (
            self.norm1_context(encoder_hidden_states, emb=temb)
        )

        # Joint attention
        joint_attention_kwargs = joint_attention_kwargs or {}
        attn_output, context_attn_output = self.attn(
            hidden_states=norm_hidden_states,
            encoder_hidden_states=norm_encoder_hidden_states,
            image_rotary_emb=image_rotary_emb,
            **joint_attention_kwargs,
        )

        # Image: Gated residual for attention
        attn_output = gate_msa.unsqueeze(1) * attn_output
        hidden_states = hidden_states + attn_output

        # Image: FFN with modulation
        norm_hidden_states = self.norm2(hidden_states)
        norm_hidden_states = norm_hidden_states * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        ff_output = self.ff(norm_hidden_states)
        ff_output = gate_mlp.unsqueeze(1) * ff_output
        hidden_states = hidden_states + ff_output

        # Text: Gated residual for attention
        context_attn_output = c_gate_msa.unsqueeze(1) * context_attn_output
        encoder_hidden_states = encoder_hidden_states + context_attn_output

        # Text: FFN with modulation
        norm_encoder_hidden_states = self.norm2_context(encoder_hidden_states)
        norm_encoder_hidden_states = (
            norm_encoder_hidden_states * (1 + c_scale_mlp[:, None]) + c_shift_mlp[:, None]
        )
        context_ff_output = self.ff_context(norm_encoder_hidden_states)
        encoder_hidden_states = encoder_hidden_states + c_gate_mlp.unsqueeze(1) * context_ff_output

        # FP16 overflow protection
        if encoder_hidden_states.dtype == torch.float16:
            encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)

        return encoder_hidden_states, hidden_states


class FluxSingleTransformerBlock(nn.Module):
    """Single-stream transformer block for FLUX.

    Concatenates image and text tokens, processes together,
    then splits back.

    Architecture:
    1. Concatenate encoder_hidden_states + hidden_states
    2. AdaLayerNormZeroSingle
    3. Parallel attention + MLP branches
    4. proj_out(concat(attn, mlp))
    5. Gated residual
    6. Split back into image and text
    """

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        mlp_ratio: float = 4.0,
        dtype: torch.dtype = None,
        quant_config=None,
        skip_create_weights: bool = False,
        force_dynamic_quant: bool = False,
        config: Optional[DiffusionModelConfig] = None,
        layer_idx: int = 0,
        module_name: Optional[str] = None,
    ):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.mlp_hidden_dim = int(dim * mlp_ratio)

        # AdaLN
        self.norm = AdaLayerNormZeroSingle(
            dim,
            dtype=dtype,
            quant_config=quant_config,
            skip_create_weights=skip_create_weights,
            force_dynamic_quant=force_dynamic_quant,
        )

        # MLP branch (TRT-LLM Linear for quantization support)
        self.proj_mlp = Linear(
            dim,
            self.mlp_hidden_dim,
            bias=True,
            dtype=dtype,
            quant_config=quant_config,
            skip_create_weights_in_init=skip_create_weights,
            force_dynamic_quantization=force_dynamic_quant,
            mapping=config.mapping,
            tensor_parallel_mode=TensorParallelMode.COLUMN if config.mapping.tp_size > 1 else None,
            reduce_output=False,
        )
        self.act_mlp = _gelu_tanh_eager
        self._use_fused_mlp_gelu = False
        self._share_nvfp4_quantize = False

        # Attention (no added_kv_proj_dim since tokens are already concatenated)
        self.attn = FluxJointAttention(
            hidden_size=dim,
            num_attention_heads=num_attention_heads,
            head_dim=attention_head_dim,
            bias=True,
            eps=1e-6,
            pre_only=True,  # No output projection in attention
            config=config,
            layer_idx=layer_idx,
            module_name=module_name or f"single_transformer_blocks.{layer_idx}.attn",
        )

        # MLP + Attn Output projection, requires special handling for TP
        self.proj_out = FluxJointAttnMLPProj(
            attn_dim=self.attn.q_dim,
            mlp_dim=self.mlp_hidden_dim,
            out_dim=dim,
            bias=True,
            dtype=dtype,
            quant_config=quant_config,
            skip_create_weights_in_init=skip_create_weights,
            force_dynamic_quantization=force_dynamic_quant,
            config=config,
            # need explicit shard because we are aligned on head boundaries
            attn_shard=(self.attn.local_q_dim_start, self.attn.local_q_dim_end),
        )

    def configure_fused_mlp_gelu(self) -> bool:
        """Enable the fused NVFP4 MLP projection and GELU path after loading."""
        self._use_fused_mlp_gelu = bool(
            is_nvfp4_gemm_gelu_fusion_eligible(self.proj_mlp, self.act_mlp)
            and hasattr(getattr(self.proj_mlp, "quant_method", None), "_input_prepare")
        )
        return self._use_fused_mlp_gelu

    def _project_mlp(
        self, projection_input: Union[torch.Tensor, Fp4QuantizedTensor]
    ) -> torch.Tensor:
        if self._use_fused_mlp_gelu:
            output = fused_nvfp4_gemm_gelu(self.proj_mlp, projection_input)
            assert isinstance(output, torch.Tensor)
            return output
        return self.act_mlp(self.proj_mlp(projection_input))

    def configure_shared_nvfp4_quantize(self) -> bool:
        """Enable one activation quantization for MLP and fused QKV projections.

        This runs once after weight loading so scale comparisons never enter
        the compiled forward path. Sharing is safe only for static NVFP4
        projections with identical input scales and no pre-quant scaling.
        """
        qkv_proj = getattr(self.attn, "qkv_proj", None)
        projections = (self.proj_mlp, qkv_proj)
        self._share_nvfp4_quantize = bool(
            self.attn.fuse_qk_norm_rope
            and qkv_proj is not None
            and all(
                getattr(projection, "has_nvfp4_activation_quantization", False)
                and projection.input_scale is not None
                and projection.pre_quant_scale is None
                and not projection.force_dynamic_quantization
                for projection in projections
            )
            and self.proj_mlp.scaling_vector_size == qkv_proj.scaling_vector_size
            and torch.equal(self.proj_mlp.input_scale, qkv_proj.input_scale)
        )
        return self._share_nvfp4_quantize

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            hidden_states: Image tokens (batch, img_seq, dim)
            encoder_hidden_states: Text tokens (batch, txt_seq, dim)
            temb: Timestep embedding (batch, dim)
            image_rotary_emb: RoPE (cos, sin) tuple
            joint_attention_kwargs: Additional kwargs for attention

        Returns:
            Tuple of (encoder_hidden_states, hidden_states)
        """
        text_seq_len = encoder_hidden_states.shape[1]

        # Concatenate text + image
        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)

        residual = hidden_states

        # AdaLN
        norm_hidden_states, gate = self.norm(hidden_states, emb=temb)

        projection_input = norm_hidden_states
        if self._share_nvfp4_quantize:
            input_shape = norm_hidden_states.shape
            fp4, sf = torch.ops.trtllm.tunable_fp4_quantize(
                norm_hidden_states.reshape(-1, input_shape[-1]),
                self.proj_mlp.input_scale,
                self.proj_mlp.scaling_vector_size,
                False,
            )
            projection_input = Fp4QuantizedTensor(
                fp4.reshape(*input_shape[:-1], fp4.shape[-1]),
                sf,
                is_sf_swizzled=False,
            )

        # MLP branch
        mlp_hidden_states = self._project_mlp(projection_input)

        # Attention branch
        joint_attention_kwargs = joint_attention_kwargs or {}
        attn_output = self.attn(
            hidden_states=norm_hidden_states,
            qkv_hidden_states=(projection_input if self._share_nvfp4_quantize else None),
            image_rotary_emb=image_rotary_emb,
            **joint_attention_kwargs,
        )

        # Concat and project
        hidden_states = self.proj_out(attn_output, mlp_hidden_states)
        gate = gate.unsqueeze(1)
        hidden_states = gate * hidden_states

        # Residual
        hidden_states = residual + hidden_states

        # FP16 overflow protection
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)

        # Split back into text and image
        encoder_hidden_states, hidden_states = (
            hidden_states[:, :text_seq_len],
            hidden_states[:, text_seq_len:],
        )

        return encoder_hidden_states, hidden_states


class FluxTransformer2DModel(BaseDiffusionModel):
    """FLUX Transformer model for text-to-image generation.

    This is the native TRT-LLM implementation of FLUX transformer.
    Supports FP8/NVFP4 quantization for optimized inference.

    Architecture:
    - pos_embed: FluxPosEmbed for 2D RoPE
    - time_text_embed: Combined timestep + guidance + text projection embeddings
    - context_embedder: Linear projection for T5 text embeddings
    - x_embedder: Linear projection for latent inputs
    - transformer_blocks: 19 dual-stream FluxTransformerBlock
    - single_transformer_blocks: 38 single-stream FluxSingleTransformerBlock
    - norm_out: AdaLayerNormContinuous
    - proj_out: Linear projection to output
    """

    def __init__(self, model_config: DiffusionModelConfig):
        super().__init__(model_config)

        vgm = model_config.visual_gen_mapping
        num_heads = getattr(model_config.pretrained_config, "num_attention_heads", 24)
        self.sharder = SequenceSharder.from_vgm(vgm, num_attention_heads=num_heads)
        self._ulysses_size = vgm.ulysses_size if vgm is not None else 1

        # Extract pretrained config from model_config
        pretrained_config = model_config.pretrained_config

        # Extract dtype and quantization config for Linear modules (following Wan pattern)
        dtype = model_config.torch_dtype
        quant_config = model_config.quant_config
        skip_create_weights = model_config.skip_create_weights_in_init
        force_dynamic_quant = model_config.force_dynamic_quantization

        # Extract FLUX-specific parameters from pretrained config
        num_attention_heads = getattr(pretrained_config, "num_attention_heads", 24)
        attention_head_dim = getattr(pretrained_config, "attention_head_dim", 128)
        in_channels = getattr(pretrained_config, "in_channels", 64)
        out_channels = getattr(pretrained_config, "out_channels", None) or in_channels
        num_layers = getattr(pretrained_config, "num_layers", 19)
        num_single_layers = getattr(pretrained_config, "num_single_layers", 38)
        joint_attention_dim = getattr(pretrained_config, "joint_attention_dim", 4096)
        pooled_projection_dim = getattr(pretrained_config, "pooled_projection_dim", 768)
        guidance_embeds = getattr(pretrained_config, "guidance_embeds", False)
        patch_size = getattr(pretrained_config, "patch_size", 1)
        axes_dims_rope = getattr(pretrained_config, "axes_dims_rope", [16, 56, 56])
        theta_rope = getattr(pretrained_config, "theta", 10000)

        # Compute inner dimension
        self.inner_dim = num_attention_heads * attention_head_dim
        self.out_channels = out_channels
        self.in_channels = in_channels
        self.guidance_embeds = guidance_embeds

        # Store config for compatibility
        self.config = type(
            "Config",
            (),
            {
                "num_attention_heads": num_attention_heads,
                "attention_head_dim": attention_head_dim,
                "in_channels": in_channels,
                "out_channels": out_channels,
                "num_layers": num_layers,
                "num_single_layers": num_single_layers,
                "joint_attention_dim": joint_attention_dim,
                "pooled_projection_dim": pooled_projection_dim,
                "guidance_embeds": guidance_embeds,
                "patch_size": patch_size,
                "axes_dims_rope": axes_dims_rope,
                "theta_rope": theta_rope,
                "inner_dim": self.inner_dim,
            },
        )()

        # Position embeddings
        self.pos_embed = FluxPosEmbed(theta=theta_rope, axes_dim=list(axes_dims_rope))
        # Step-invariant embeddings of the current request (see _step_invariant_embeddings).
        self._step_invariant_cache = None

        # Time + text embeddings
        if guidance_embeds:
            self.time_text_embed = CombinedTimestepGuidanceTextProjEmbeddings(
                embedding_dim=self.inner_dim,
                pooled_projection_dim=pooled_projection_dim,
                dtype=dtype,
                quant_config=quant_config,
                skip_create_weights=skip_create_weights,
                force_dynamic_quant=force_dynamic_quant,
            )
        else:
            self.time_text_embed = CombinedTimestepTextProjEmbeddings(
                embedding_dim=self.inner_dim,
                pooled_projection_dim=pooled_projection_dim,
                dtype=dtype,
                quant_config=quant_config,
                skip_create_weights=skip_create_weights,
                force_dynamic_quant=force_dynamic_quant,
            )

        # Input embedders (TRT-LLM Linear for quantization support)
        self.context_embedder = Linear(
            joint_attention_dim,
            self.inner_dim,
            bias=True,
            dtype=dtype,
            quant_config=quant_config,
            skip_create_weights_in_init=skip_create_weights,
            force_dynamic_quantization=force_dynamic_quant,
            reduce_output=False,
        )
        # NOTE: x_embedder quantization is excluded when in_channels < 128.
        # FLUX.1 has in_channels=64, which is below the 128-block size required by
        # fp8_block_scaling_gemm (causes NVRTC compilation failure). This layer runs
        # once per forward pass (not in the block loop), so the perf impact is negligible.
        if in_channels < 128 and quant_config is not None:
            if quant_config.exclude_modules is None:
                quant_config.exclude_modules = []
            if "*x_embedder*" not in quant_config.exclude_modules:
                quant_config.exclude_modules.append("*x_embedder*")
        self.x_embedder = Linear(
            in_channels,
            self.inner_dim,
            bias=True,
            dtype=dtype,
            quant_config=quant_config,
            skip_create_weights_in_init=skip_create_weights,
            force_dynamic_quantization=force_dynamic_quant,
            reduce_output=False,
        )

        # Dual-stream transformer blocks
        self.transformer_blocks = nn.ModuleList(
            [
                FluxTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    dtype=dtype,
                    quant_config=quant_config,
                    skip_create_weights=skip_create_weights,
                    force_dynamic_quant=force_dynamic_quant,
                    config=model_config,
                    layer_idx=i,
                )
                for i in range(num_layers)
            ]
        )

        # Single-stream transformer blocks
        self.single_transformer_blocks = nn.ModuleList(
            [
                FluxSingleTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    dtype=dtype,
                    quant_config=quant_config,
                    skip_create_weights=skip_create_weights,
                    force_dynamic_quant=force_dynamic_quant,
                    config=model_config,
                    layer_idx=num_layers + i,  # Continue numbering from dual-stream blocks
                    module_name=f"single_transformer_blocks.{i}.attn",
                )
                for i in range(num_single_layers)
            ]
        )

        # Output layers
        self.norm_out = AdaLayerNormContinuous(
            self.inner_dim,
            self.inner_dim,
            elementwise_affine=False,
            eps=1e-6,
            dtype=dtype,
            quant_config=quant_config,
            skip_create_weights=skip_create_weights,
            force_dynamic_quant=force_dynamic_quant,
        )
        # TRT-LLM Linear for quantization support
        self.proj_out = Linear(
            self.inner_dim,
            patch_size * patch_size * self.out_channels,
            bias=True,
            dtype=dtype,
            quant_config=quant_config,
            skip_create_weights_in_init=skip_create_weights,
            force_dynamic_quantization=force_dynamic_quant,
            reduce_output=False,
        )

        self.__post_init__()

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

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        pooled_projections: torch.Tensor = None,
        timestep: torch.Tensor = None,
        img_ids: torch.Tensor = None,
        txt_ids: torch.Tensor = None,
        guidance: torch.Tensor = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        return_dict: bool = True,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor]]:
        """Forward pass.

        Args:
            hidden_states: Latent image tokens (batch, seq_len, in_channels)
            encoder_hidden_states: T5 text embeddings (batch, txt_seq_len, joint_attention_dim)
            pooled_projections: CLIP pooled text embeddings (batch, pooled_projection_dim)
            timestep: Normalized timestep tensor in [0, 1], shape (batch,)
            img_ids: Image position IDs (seq_len, 3) or (batch, seq_len, 3)
            txt_ids: Text position IDs (txt_seq_len, 3) or (batch, txt_seq_len, 3)
            guidance: Guidance scale tensor (batch,) for FLUX.1-dev
            joint_attention_kwargs: Additional kwargs for attention
            return_dict: Whether to return dict or tuple

        Returns:
            Noise prediction tensor of shape (batch, seq_len, patch_size^2 * out_channels)
        """
        joint_attention_kwargs = dict(joint_attention_kwargs or {})
        joint_attention_kwargs["timestep"] = timestep

        # Embed inputs (contiguous needed for FP8 quantize ops)
        hidden_states = self.x_embedder(hidden_states.contiguous())

        # Scale timestep (FLUX convention: multiply by 1000)
        timestep = timestep.to(hidden_states.dtype) * 1000

        # Text, guidance and RoPE embeddings: the same on every denoise step of a request.
        encoder_hidden_states, image_rotary_emb, conditions = self._step_invariant_embeddings(
            encoder_hidden_states,
            pooled_projections,
            guidance,
            txt_ids,
            img_ids,
            hidden_states.dtype,
        )
        temb = self.time_text_embed.combine(timestep, *conditions)

        # Shard image tokens (no-op when sharder is inactive).
        hidden_states = self.sharder.shard(hidden_states, dim=1)
        # Ulysses gathers the [text | image] shards of all ranks in rank order.
        joint_attention_kwargs = {
            **(joint_attention_kwargs or {}),
            "token_tags": modality_tags(
                *[
                    (Modality.TEXT, encoder_hidden_states.shape[1]),
                    (Modality.VISUAL, hidden_states.shape[1]),
                ]
                * self._ulysses_size,
                device=hidden_states.device,
            ),
        }

        # Dual-stream blocks
        for block in self.transformer_blocks:
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=joint_attention_kwargs,
            )

        # Single-stream blocks
        for block in self.single_transformer_blocks:
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=joint_attention_kwargs,
            )

        # All-gather hidden states across ranks (no-op when sharder is inactive).
        hidden_states = self.sharder.gather(hidden_states, dim=1)

        # Output projection
        hidden_states = self.norm_out(hidden_states, temb)
        output = self.proj_out(hidden_states)

        if not return_dict:
            return (output,)

        return {"sample": output}

    def _step_invariant_embeddings(
        self,
        encoder_hidden_states: torch.Tensor,
        pooled_projections: torch.Tensor,
        guidance: Optional[torch.Tensor],
        txt_ids: torch.Tensor,
        img_ids: torch.Tensor,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, ...]]:
        """Text, guidance and RoPE embeddings, computed once per request.

        The pipeline passes the same, unmodified tensors on every denoise step, so the result
        is reused while the inputs are the same tensor objects. Not cached during CUDA graph
        capture, where the graph must compute them itself.
        """
        inputs = (encoder_hidden_states, pooled_projections, guidance, txt_ids, img_ids)
        capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        cache = self._step_invariant_cache
        if not capturing and cache is not None and all(a is b for a, b in zip(cache[0], inputs)):
            return cache[1]

        if isinstance(self.time_text_embed, CombinedTimestepGuidanceTextProjEmbeddings):
            if guidance is None:
                raise ValueError("guidance is required for a FLUX model with guidance embeddings")
            conditions = self.time_text_embed.embed_conditions(
                pooled_projections, guidance.to(dtype) * 1000
            )
        else:
            conditions = self.time_text_embed.embed_conditions(pooled_projections)

        # Handle 3D IDs (batch dimension) - deprecated format
        if txt_ids.ndim == 3:
            txt_ids = txt_ids[0]
        if img_ids.ndim == 3:
            img_ids = img_ids[0]

        # Shard text tokens and position IDs before RoPE (no-op when sharder is inactive).
        encoder_hidden_states = self.sharder.shard(
            self.context_embedder(encoder_hidden_states), dim=1
        )
        ids = torch.cat(
            (self.sharder.shard(txt_ids, dim=0), self.sharder.shard(img_ids, dim=0)), dim=0
        )
        image_rotary_emb = self.pos_embed(ids)

        outputs = (encoder_hidden_states, image_rotary_emb, conditions)
        if not capturing:
            # Holding the inputs keeps their identities from being reused by new tensors.
            self._step_invariant_cache = (inputs, outputs)
        return outputs

    def load_weights(self, weights: dict) -> None:
        """Load weights into the transformer.

        Args:
            weights: Dictionary of parameter name -> tensor
        """

        # Remap HF checkpoint keys to our module attribute names
        weights = _remap_checkpoint_keys(weights)

        static_e4m3_attention_layers = 0
        for module_name, module in self.named_modules():
            if not isinstance(module, FluxJointAttention):
                continue
            if not module.requires_static_e4m3_attention:
                continue

            scale_keys = {
                operand_name: f"{module_name}.{operand_name}_bmm_quantizer._amax"
                for operand_name in ("q", "k", "v")
            }
            missing = [key for key in scale_keys.values() if key not in weights]
            if missing:
                raise ValueError(
                    "Static CUTEDSL FP8 attention requires ModelOpt --quantize-mha "
                    f"Q/K/V scales for {module_name}; missing keys: {missing}."
                )
            module.load_static_e4m3_attention_scales(
                weights[scale_keys["q"]],
                weights[scale_keys["k"]],
                weights[scale_keys["v"]],
            )
            static_e4m3_attention_layers += 1

        if static_e4m3_attention_layers:
            logger.info(
                "Loaded calibrated static E4M3 Q/K/V attention scales for "
                f"{static_e4m3_attention_layers} FLUX layers"
            )

        # Map fused QKV layer names to original HF checkpoint names
        # HF checkpoint has separate to_q, to_k, to_v / add_q_proj, add_k_proj, add_v_proj
        # We fuse them into qkv_proj / add_qkv_proj for better performance
        params_map = {
            "add_qkv_proj": ["add_q_proj", "add_k_proj", "add_v_proj"],
            "qkv_proj": ["to_q", "to_k", "to_v"],
        }

        loader = DynamicLinearWeightLoader(self.model_config, params_map=params_map)

        # Track prefixes of wrapper projectors whose sub-Linears are loaded
        # by the parent's load_weights — the generic Linear loader must skip
        # them (their FUSED weight modes would look for nonexistent checkpoint
        # keys via params_map and error).
        managed_prefixes = set()

        for name, module in tqdm(self.named_modules(), desc="Loading weights"):
            if any(name.startswith(p) for p in managed_prefixes):
                continue

            # Create weights for modules with skip_create_weights_in_init=True
            # This must be done before loading weights (following Wan pattern)
            if callable(getattr(module, "create_weights", None)):
                module.create_weights()

            # Wrapper modules have no direct _parameters; handle before the guard.
            if isinstance(module, FluxJointAttnMLPProj):
                managed_prefixes.add(name + ".")
                module_weights = loader.filter_weights(name, weights)
                module.load_weights(module_weights, loader)
                continue

            if len(module._parameters) == 0:
                continue

            if isinstance(module, Linear):
                weight_dicts = loader.get_linear_weights(module, name, weights)

                if weight_dicts:
                    loader.load_linear_weights(module, name, weight_dicts)
            else:
                module_weights = loader.filter_weights(name, weights)
                for param_name, param in module._parameters.items():
                    if param is not None and param_name in module_weights:
                        param.data.copy_(
                            module_weights[param_name].to(self.model_config.torch_dtype)
                        )

    def post_load_weights(self) -> None:
        """Call post_load_weights on all Linear modules and convert embedders to target dtype."""
        # Convert time_text_embed components to target dtype
        target_dtype = self.model_config.torch_dtype
        if hasattr(self, "time_text_embed"):
            if hasattr(self.time_text_embed, "timestep_embedder"):
                self.time_text_embed.timestep_embedder.to(target_dtype)
            if hasattr(self.time_text_embed, "text_embedder"):
                self.time_text_embed.text_embedder.to(target_dtype)
            if hasattr(self.time_text_embed, "guidance_embedder"):
                self.time_text_embed.guidance_embedder.to(target_dtype)

        # Call post_load_weights on all Linear modules
        for _, module in self.named_modules():
            if isinstance(module, Linear):
                module.post_load_weights()

        fused_mlp_gelu_blocks = sum(
            block.configure_fused_mlp_gelu() for block in self.single_transformer_blocks
        )
        if fused_mlp_gelu_blocks:
            logger.info(
                "Fusing NVFP4 MLP projection and GELU in "
                f"{fused_mlp_gelu_blocks} FLUX single-stream blocks"
            )

        shared_quantize_blocks = sum(
            block.configure_shared_nvfp4_quantize() for block in self.single_transformer_blocks
        )
        if shared_quantize_blocks:
            logger.info(
                "Sharing MLP/QKV NVFP4 activation quantization in "
                f"{shared_quantize_blocks} FLUX single-stream blocks"
            )
