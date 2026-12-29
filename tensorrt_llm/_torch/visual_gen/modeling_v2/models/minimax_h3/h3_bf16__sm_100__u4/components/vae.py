# Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.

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

import types
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field

import torch
from diffusers.models.attention_dispatch import dispatch_attention_fn

from tensorrt_llm.logger import logger

from .....catalog.gemm.gate_up_swiglu_quack import (
    gate_up_swiglu_quack_available,
    gate_up_swiglu_quack_fp16,
    gate_up_swiglu_quack_shape_ok,
    pack_interleaved_swiglu_for_quack,
)
from ...packing import (
    MINIMAX_H3_PIXEL_MEAN,
    MINIMAX_H3_PIXEL_STD,
    unpack_audio_tokens,
    unpatchify_video_tokens,
)
from ..ops.vae import (
    get_vae_after_first_block_callback,
    h3_vae_attention,
    h3_vae_gate_up_swiglu,
    h3_vae_prologue_cat_rmsnorm,
    h3_vae_qk_norm_rope,
    h3_vae_qkv_qk_rope,
    h3_vae_rmsnorm,
    h3_vae_scale_res_add,
    h3_vae_scale_res_layernorm,
    h3_vae_scale_res_rmsnorm,
    h3_vae_scale_res_rmsnorm_fast,
    h3_vae_swiglu,
    h3_vae_unpatchify_fp16,
    h3_vae_video_to_uint8,
    is_vae_fast_decode_active,
    vae_bf16_residual_enabled,
    vae_decoder_fusion_enabled,
    vae_rmsnorm_cute_available,
    vae_rmsnorm_mode_name,
)
from ..ops.vae_linear import cleanup_vae_pinned_linear_caches, install_pinned_vae_projections
from .tiled_vae import TiledAutoencoderKLMiniMaxH3

_ROPE_CACHE_MAX_ENTRIES = 16
# At M >= 89,000 (N=4 asymmetric B=50, M=89,850), default QuACK 256x256 c2x1 clc1 hits
# a tile-wave cliff; tuned=True recovers latency losslessly while B <= 49 stays on default.
_QUACK_SWIGLU_TUNED_MIN_ROWS = 89000


class MiniMaxH3FusedVideoAttnProcessor:
    """Fused attention processor using SM100+ CuTe-DSL QKV+QK-Norm+RoPE with Triton fallback."""

    def __init__(self, attention_backend=None, parallel_config=None, attn=None) -> None:
        self._attention_backend = attention_backend
        self._parallel_config = parallel_config
        self._use_qkv_cute = (
            h3_vae_qkv_qk_rope.supports_module(attn)
            if attn is not None
            else h3_vae_qkv_qk_rope.available()
        )

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if hidden_states.dtype != torch.float16:
            hidden_states = hidden_states.to(torch.float16)

        if h3_vae_qkv_qk_rope.can_use(
            enabled=self._use_qkv_cute,
            weight_device=attn.to_qkv.weight.device,
            hidden_states=hidden_states,
            rotary_emb=rotary_emb,
        ):
            assert rotary_emb is not None
            cos, sin = rotary_emb
            query, key, value = h3_vae_qkv_qk_rope(
                hidden_states,
                attn.to_qkv.weight,
                attn.to_qkv.bias,
                cos,
                sin,
            )
        else:
            qkv = attn.to_qkv(hidden_states)
            hd = attn.heads * attn.dim_head
            value = qkv[..., 2 * hd :].unflatten(2, (attn.heads, attn.dim_head))

            if rotary_emb is not None:
                cos, sin = rotary_emb
                query, key = h3_vae_qk_norm_rope(
                    qkv, cos, sin, attn.norm_q.eps, attn.heads, attn.dim_head
                )
            else:
                query = qkv[..., :hd].unflatten(2, (attn.heads, attn.dim_head))
                key = qkv[..., hd : 2 * hd].unflatten(2, (attn.heads, attn.dim_head))
                query = attn.norm_q(query.float()).to(query.dtype)
                key = attn.norm_k(key.float()).to(key.dtype)

        if (
            is_vae_fast_decode_active()
            and self._attention_backend is None
            and self._parallel_config is None
            and h3_vae_attention.can_use(query, key, value)
        ):
            hidden_states = h3_vae_attention(query, key, value)
        else:
            hidden_states = dispatch_attention_fn(
                query,
                key,
                value,
                attn_mask=None,
                backend=self._attention_backend,
                parallel_config=self._parallel_config,
            )
        hidden_states = hidden_states.flatten(2, 3)
        return attn.to_out[0](hidden_states)


class MiniMaxH3FusedVideoTransformerBlock(torch.nn.Module):
    """Fused wrapper around MiniMaxH3VideoTransformerBlock preserving its parameter hierarchy.

    Uses custom FP16-output Triton RMSNorm and fused scaled-residual+RMSNorm ops (R1_w4) and
    optionally defers the block-exit ``hidden_states + ff_out * scale2`` so block ``i+1`` fuses it
    with ``norm1`` in a single pass.
    """

    def __init__(self, block: torch.nn.Module, *, defer_ff_residual: bool = False) -> None:
        super().__init__()
        self.norm1 = block.norm1
        self.attn = block.attn
        self.scale1 = block.scale1
        self.norm2 = block.norm2
        self.ff = block.ff
        self.scale2 = block.scale2
        self._defer_ff_residual = bool(defer_ff_residual)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        prev_ff_out: torch.Tensor | None = None,
        prev_scale2: torch.Tensor | None = None,
        pre_normed_x: torch.Tensor | None = None,
    ):
        rmsnorm_op = (
            h3_vae_scale_res_rmsnorm_fast
            if (is_vae_fast_decode_active() and vae_rmsnorm_mode_name() != "stock")
            else h3_vae_scale_res_rmsnorm
        )
        if pre_normed_x is not None:
            norm_hidden_states = pre_normed_x
        elif prev_ff_out is not None and prev_scale2 is not None:
            hidden_states, norm_hidden_states = rmsnorm_op(
                hidden_states,
                prev_ff_out,
                prev_scale2,
                self.norm1.weight,
                self.norm1.eps,
            )
        else:
            norm_hidden_states = h3_vae_rmsnorm(hidden_states, self.norm1.weight, self.norm1.eps)

        attn_out = self.attn(norm_hidden_states, rotary_emb)
        hidden_states, norm_hidden_states = rmsnorm_op(
            hidden_states,
            attn_out,
            self.scale1,
            self.norm2.weight,
            self.norm2.eps,
        )
        ff_out = self.ff(norm_hidden_states)

        if self._defer_ff_residual:
            return hidden_states, ff_out
        return h3_vae_scale_res_add(hidden_states, ff_out, self.scale2)


def _get_cached_vae_rope(
    decoder,
    batch_size: int,
    num_frames: int,
    height: int,
    width: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute and cache contiguous 3D ``[B, T, 48]`` FP32 RoPE tables once per ``(B, F, H, W, device)``.

    Pre-expanding and materializing contiguous ``[B, T, 48]`` FP32 buffers once per batch size
    satisfies ``vae_qkv_qk_rope_cute``'s ``cos.view(-1, 48)`` contract with zero per-block expansion
    cost across all 36 decoder blocks while reusing the cached 2D ``[T, 48]`` trigonometry across
    tile-batch sizes (e.g. ``B=16`` and ``B=12``).
    """
    cache_3d = getattr(decoder, "_cached_rope_tables", None)
    if cache_3d is None:
        cache_3d = {}
        decoder._cached_rope_tables = cache_3d
    key_3d = (batch_size, num_frames, height, width, device)
    entry_3d = cache_3d.get(key_3d)
    if entry_3d is not None and entry_3d[0].device == device:
        return entry_3d

    cache_2d = getattr(decoder, "_cached_rope_tables_2d", None)
    if cache_2d is None:
        cache_2d = {}
        decoder._cached_rope_tables_2d = cache_2d
    key_2d = (num_frames, height, width, device)
    entry_2d = cache_2d.get(key_2d)
    if entry_2d is None or entry_2d[0].device != device:
        grids = [
            2.0 * (torch.arange(0.5, size, dtype=torch.float32, device=device) / size) - 1.0
            for size in (num_frames, height, width)
        ]
        position_ids = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).flatten(0, 2)
        position_ids = position_ids.unsqueeze(0)
        suffix_ids = position_ids.new_zeros((1, decoder.num_register_tokens + 1, 3))
        position_ids = torch.cat([position_ids, suffix_ids], dim=1)
        cos_4d, sin_4d = decoder.rope(position_ids)
        cos_2d = cos_4d[0, :, 0, :].to(torch.float32).contiguous()
        sin_2d = sin_4d[0, :, 0, :].to(torch.float32).contiguous()
        if len(cache_2d) >= _ROPE_CACHE_MAX_ENTRIES:
            cache_2d.clear()
        cache_2d[key_2d] = (cos_2d, sin_2d)
    else:
        cos_2d, sin_2d = entry_2d

    cos_3d = cos_2d.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
    sin_3d = sin_2d.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
    if len(cache_3d) >= _ROPE_CACHE_MAX_ENTRIES:
        cache_3d.clear()
    cache_3d[key_3d] = (cos_3d, sin_3d)
    return cos_3d, sin_3d


def _fused_decoder_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """MiniMaxH3VideoViTDecoder3d forward with cached 3D RoPE, cross-block & prologue/epilogue fusion."""
    if torch.is_grad_enabled() and self.gradient_checkpointing:
        return self._stock_decoder_forward(hidden_states)

    batch_size, num_channels, num_frames, height, width = hidden_states.shape

    hidden_states = hidden_states.permute(0, 2, 3, 4, 1).reshape(
        batch_size, num_frames * height * width, num_channels
    )
    hidden_states = self.proj_in(hidden_states)
    num_patches = hidden_states.shape[1]

    fast_active = is_vae_fast_decode_active()
    decoder_fusion = fast_active and vae_decoder_fusion_enabled()

    block0_pre_norm: torch.Tensor | None = None
    if decoder_fusion and len(self.transformer_blocks) > 0:
        b0 = getattr(self.transformer_blocks[0], "_orig_mod", self.transformer_blocks[0])
        if h3_vae_prologue_cat_rmsnorm.can_use(
            hidden_states, self.register_tokens, b0.norm1.weight, b0.norm1.eps
        ):
            hidden_states, block0_pre_norm = h3_vae_prologue_cat_rmsnorm(
                hidden_states,
                self.register_tokens,
                b0.norm1.weight,
                b0.norm1.eps,
                use_bf16_residual=vae_bf16_residual_enabled(),
            )
    if block0_pre_norm is None:
        register_tokens = self.register_tokens.expand(batch_size, -1, -1)
        cls_token = torch.zeros_like(hidden_states[:, :1, :])
        hidden_states = torch.cat([hidden_states, register_tokens, cls_token], dim=1)

    rotary_emb = _get_cached_vae_rope(
        self, batch_size, num_frames, height, width, hidden_states.device
    )

    prev_ff = None
    prev_scale2 = None
    for block_idx, block in enumerate(self.transformer_blocks):
        orig = getattr(block, "_orig_mod", block)
        pre_norm = block0_pre_norm
        block0_pre_norm = None
        if getattr(orig, "_defer_ff_residual", False):
            if pre_norm is not None:
                hidden_states, prev_ff = block(hidden_states, rotary_emb, pre_normed_x=pre_norm)
            elif prev_ff is None:
                hidden_states, prev_ff = block(hidden_states, rotary_emb)
            else:
                hidden_states, prev_ff = block(hidden_states, rotary_emb, prev_ff, prev_scale2)
            prev_scale2 = orig.scale2
        else:
            if pre_norm is not None:
                hidden_states = block(hidden_states, rotary_emb, pre_normed_x=pre_norm)
            elif prev_ff is None:
                hidden_states = block(hidden_states, rotary_emb)
            else:
                hidden_states = block(hidden_states, rotary_emb, prev_ff, prev_scale2)
                prev_ff = None
                prev_scale2 = None
        if block_idx == 0:
            after_b0 = get_vae_after_first_block_callback()
            if after_b0 is not None:
                after_b0()

    if prev_ff is not None and prev_scale2 is not None:
        norm_out = self.norm_out
        if (
            decoder_fusion
            and isinstance(norm_out, torch.nn.LayerNorm)
            and h3_vae_scale_res_layernorm.can_use(
                hidden_states,
                prev_ff,
                prev_scale2,
                norm_out.weight,
                norm_out.bias,
                norm_out.eps,
                num_patches,
            )
        ):
            hidden_states = h3_vae_scale_res_layernorm(
                hidden_states,
                prev_ff,
                prev_scale2,
                norm_out.weight,
                norm_out.bias,
                norm_out.eps,
                num_patches,
            )
        else:
            hidden_states = h3_vae_scale_res_add(hidden_states, prev_ff, prev_scale2)
            hidden_states = norm_out(hidden_states[:, :num_patches, :])
    else:
        hidden_states = self.norm_out(hidden_states[:, :num_patches, :])

    hidden_states = self.proj_out(hidden_states)

    patch_size, patch_size_t = self.patch_size, self.patch_size_t
    if decoder_fusion and h3_vae_unpatchify_fp16.can_use(hidden_states, patch_size):
        return h3_vae_unpatchify_fp16(
            hidden_states,
            num_frames,
            height,
            width,
            self.out_channels,
            patch_size_t,
            patch_size,
            patch_size,
        )

    hidden_states = hidden_states.view(
        batch_size,
        num_frames,
        height,
        width,
        self.out_channels,
        patch_size_t,
        patch_size,
        patch_size,
    )
    hidden_states = hidden_states.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
    return hidden_states.reshape(
        batch_size,
        self.out_channels,
        num_frames * patch_size_t,
        height * patch_size,
        width * patch_size,
    )


def _is_eligible_for_fused_vae_norms(decoder) -> bool:
    blocks = getattr(decoder, "transformer_blocks", None)
    if not blocks or len(blocks) == 0:
        return False
    rope = getattr(decoder, "rope", None)
    if rope is None or not hasattr(rope, "inv_freq"):
        return False
    # MiniMaxH3VideoRotaryPosEmbed builds inv_freq of length rotary_dim // (2 * 3).
    if int(rope.inv_freq.numel()) * 6 != 48:
        return False
    first_param = next(decoder.parameters(), None)
    if first_param is None or first_param.device.type != "cuda":
        return False

    block = blocks[0]
    attn = getattr(block, "attn", None)
    if attn is None:
        return False
    if getattr(attn, "dim_head", None) != 64:
        return False
    heads = getattr(attn, "heads", 0)
    dim = heads * 64
    if heads < 4 or heads % 4 != 0 or dim < 128 or dim % 128 != 0:
        return False
    if not all(
        hasattr(attn, attr) and getattr(attn, attr) is not None for attr in ("to_q", "to_k", "to_v")
    ):
        return False
    norm_q = getattr(attn, "norm_q", None)
    norm_k = getattr(attn, "norm_k", None)
    if (
        not isinstance(norm_q, torch.nn.RMSNorm)
        or not isinstance(norm_k, torch.nn.RMSNorm)
        or norm_q.weight is not None
        or norm_k.weight is not None
    ):
        return False
    norm1 = getattr(block, "norm1", None)
    norm2 = getattr(block, "norm2", None)
    if (
        not isinstance(norm1, torch.nn.RMSNorm)
        or not isinstance(norm2, torch.nn.RMSNorm)
        or norm1.weight is None
        or norm2.weight is None
    ):
        return False
    return True


def install_fused_vae_norms(decoder, *, cross_block_fusion: bool = True) -> bool:
    """Install packed QKV + SM100+ CuTe-DSL QKV+QK-Norm+RoPE + R1_w4 Triton norms + cached RoPE."""
    if getattr(decoder, "_fused_vae_norms_installed", False):
        return True
    if not _is_eligible_for_fused_vae_norms(decoder):
        return False

    blocks = decoder.transformer_blocks
    num_blocks = len(blocks)
    fused_blocks = []

    for idx, block in enumerate(blocks):
        attn = block.attn
        has_bias = attn.to_q.bias is not None
        in_features = attn.to_q.in_features
        out_features = attn.to_q.out_features
        device = attn.to_q.weight.device
        dtype = attn.to_q.weight.dtype

        to_qkv = torch.nn.Linear(
            in_features, 3 * out_features, bias=has_bias, device=device, dtype=dtype
        )
        with torch.no_grad():
            to_qkv.weight.copy_(
                torch.cat((attn.to_q.weight, attn.to_k.weight, attn.to_v.weight), dim=0)
            )
            if has_bias:
                to_qkv.bias.copy_(
                    torch.cat((attn.to_q.bias, attn.to_k.bias, attn.to_v.bias), dim=0)
                )
        attn.to_qkv = to_qkv
        del attn.to_q
        del attn.to_k
        del attn.to_v

        old_proc = attn.processor
        attn.processor = MiniMaxH3FusedVideoAttnProcessor(
            attention_backend=getattr(old_proc, "_attention_backend", None),
            parallel_config=getattr(old_proc, "_parallel_config", None),
            attn=attn,
        )

        can_fuse_epilogue_ln = isinstance(getattr(decoder, "norm_out", None), torch.nn.LayerNorm)
        defer = cross_block_fusion and (idx < num_blocks - 1 or can_fuse_epilogue_ln)
        fused_blocks.append(MiniMaxH3FusedVideoTransformerBlock(block, defer_ff_residual=defer))

    decoder.transformer_blocks = torch.nn.ModuleList(fused_blocks)
    decoder._stock_decoder_forward = decoder.forward
    decoder._cached_rope_tables = {}
    decoder._cached_rope_tables_2d = {}
    decoder.forward = types.MethodType(_fused_decoder_forward, decoder)
    decoder._fused_vae_norms_installed = True
    rmsnorm_label = (
        f"CuTe-DSL ({vae_rmsnorm_mode_name()}) Resid/RMSNorm + Prologue/Epilogue/Unpatchify"
        if vae_rmsnorm_cute_available()
        else "Triton R1_w4 Resid/RMSNorm"
    )
    logger.info(
        f"MiniMax-H3 Video VAE: installed packed QKV + Blackwell CuTe-DSL QKV+QK-Norm+RoPE "
        f"(available={h3_vae_qkv_qk_rope.available()}) + {rmsnorm_label} "
        f"(cross_block_fusion={cross_block_fusion}) + cached contiguous 3D RoPE on {num_blocks} blocks."
    )
    return True


class MiniMaxH3FusedSwiGLU(torch.nn.Module):
    """Drop-in replacement for diffusers ``SwiGLU`` in Video VAE ViT decoder blocks.

    Supports three backends (selected internally by architecture and shape eligibility):
      - ``"cute"``: SM100+ CuTe-DSL FP16+bias fused SwiGLU (``preferred_cluster=(4,1)``,
        ``nsub=2``, ``a_collector=True``, ``group_n=16``, ``hold=4``) reading native ``[up; gate]``
        weights and bias directly with zero load-time repacking and TVM-FFI env-stream CUDA-graph safety.
      - ``"quack"``: SM100 QuACK FP16 ``gemm_act(activation="swiglu", bias=...)`` with
        pre-interleaved ``[g0, u0, ...]`` weight and bias (eliminates the ``[M, 16384]``
        pre-activation HBM round-trip completely; ``tuned=False`` uses default 256x256 c2x1 clc1,
        while ``M >= 89,000`` switches to ``tuned=True``).
      - ``"triton"``: FP16 ``nn.Linear`` followed by custom vectorized Triton
        ``vae_swiglu_fp16`` (``a * silu(gate)``).
    """

    def __init__(
        self,
        proj: torch.nn.Linear,
        *,
        backend: str = "quack",
        tuned: bool = False,
    ) -> None:
        super().__init__()
        if backend not in ("cute", "quack", "triton"):
            raise ValueError(f"Unsupported fused SwiGLU backend: {backend!r}")
        self.backend = backend
        self.tuned = bool(tuned)

        if backend == "cute":
            with torch.no_grad():
                w_fp16 = proj.weight.data.to(torch.float16).contiguous()
                b_fp16 = (
                    proj.bias.data.to(torch.float16).contiguous() if proj.bias is not None else None
                )
            self.weight = torch.nn.Parameter(w_fp16, requires_grad=False)
            if b_fp16 is not None:
                self.bias = torch.nn.Parameter(b_fp16, requires_grad=False)
            else:
                self.register_parameter("bias", None)
            self.proj = None
        elif backend == "quack":
            with torch.no_grad():
                w_interleaved, b_interleaved = pack_interleaved_swiglu_for_quack(
                    proj.weight.data,
                    proj.bias.data if proj.bias is not None else None,
                    gate_first=False,
                )
            self.weight = torch.nn.Parameter(w_interleaved, requires_grad=False)
            if b_interleaved is not None:
                self.bias = torch.nn.Parameter(b_interleaved, requires_grad=False)
            else:
                self.register_parameter("bias", None)
            self.proj = None
        else:
            self.proj = proj
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.backend == "cute":
            if hidden_states.dtype != torch.float16:
                hidden_states = hidden_states.to(torch.float16)
            return h3_vae_gate_up_swiglu(hidden_states, self.weight, self.bias)
        if self.backend == "quack":
            if hidden_states.dtype != torch.float16:
                hidden_states = hidden_states.to(torch.float16)
            use_tuned = self.tuned or (
                hidden_states.numel() // hidden_states.shape[-1] >= _QUACK_SWIGLU_TUNED_MIN_ROWS
            )
            return gate_up_swiglu_quack_fp16(hidden_states, self.weight, self.bias, tuned=use_tuned)
        y = self.proj(hidden_states)
        if y.dtype != torch.float16:
            y = y.to(torch.float16)
        return h3_vae_swiglu(y)


def _is_eligible_for_fused_vae_ffn(decoder) -> bool:
    blocks = getattr(decoder, "transformer_blocks", None)
    if not blocks or len(blocks) == 0:
        return False
    first_param = next(decoder.parameters(), None)
    if first_param is None or first_param.device.type != "cuda":
        return False

    block = blocks[0]
    ff = getattr(block, "ff", None)
    net = getattr(ff, "net", None)
    if net is None or len(net) == 0:
        return False
    act_mod = net[0]
    proj = getattr(act_mod, "proj", None)
    activation = getattr(act_mod, "activation", None)
    if not isinstance(proj, torch.nn.Linear) or not isinstance(activation, torch.nn.SiLU):
        return False
    if proj.weight.dtype != torch.float16:
        return False
    if proj.out_features % 2 != 0:
        return False
    hidden_size = proj.in_features
    intermediate_size = proj.out_features // 2
    if hidden_size < 128 or intermediate_size < 128:
        return False
    return gate_up_swiglu_quack_shape_ok(hidden_size, intermediate_size)


def install_fused_vae_ffn(
    decoder,
    *,
    backend: str = "auto",
    tuned: bool = False,
) -> str | None:
    """Install fused Video VAE FFN SwiGLU (SM100+ CuTe-DSL, QuACK FP16, or Triton fallback)."""
    if getattr(decoder, "_fused_vae_ffn_backend", None) is not None:
        return decoder._fused_vae_ffn_backend
    if not _is_eligible_for_fused_vae_ffn(decoder):
        return None

    blocks = decoder.transformer_blocks
    cute_ok = all(
        h3_vae_gate_up_swiglu.supports_module(getattr(block, "_orig_mod", block).ff.net[0].proj)
        for block in blocks
    )

    if backend == "auto":
        if cute_ok:
            selected = "cute"
        elif gate_up_swiglu_quack_available():
            selected = "quack"
        else:
            selected = "triton"
    elif backend == "cute":
        if not cute_ok:
            raise RuntimeError("SM100+ CuTe-DSL Video VAE SwiGLU is unavailable for this decoder.")
        selected = "cute"
    elif backend == "quack":
        if not gate_up_swiglu_quack_available():
            raise RuntimeError("QuACK FP16 gemm_act is unavailable on this device.")
        selected = "quack"
    elif backend == "triton":
        selected = "triton"
    else:
        raise ValueError(
            f"Unsupported backend={backend!r}; expected 'auto', 'cute', 'quack', or 'triton'."
        )

    if selected == "cute":
        # Pre-compile dynamic-M TVM-FFI kernel binary outside CUDA-graph capture.
        seen_warm: set[tuple[torch.device, bool]] = set()
        for block in blocks:
            orig = getattr(block, "_orig_mod", block)
            proj = orig.ff.net[0].proj
            warm_key = (proj.weight.device, proj.bias is not None)
            if warm_key not in seen_warm:
                h3_vae_gate_up_swiglu.warmup(proj.weight.device, has_bias=proj.bias is not None)
                seen_warm.add(warm_key)

    for block in blocks:
        orig = getattr(block, "_orig_mod", block)
        proj = orig.ff.net[0].proj
        orig.ff.net[0] = MiniMaxH3FusedSwiGLU(proj, backend=selected, tuned=tuned)

    decoder._fused_vae_ffn_backend = selected
    logger.info(
        f"MiniMax-H3 Video VAE: installed fused FFN SwiGLU backend={selected} "
        f"(tuned={tuned}) on {len(blocks)} blocks."
    )
    return selected


def _prepare_vae_decoder(vae: TiledAutoencoderKLMiniMaxH3) -> None:
    """Prepare the FP16 video decoder, install fused CuTe-DSL/Triton/QuACK kernels + pinned cuBLASLt projections, and
    calibrate tile batches.
    """
    for module in vae.decoder.modules():
        if isinstance(module, torch.nn.Linear):
            module.to(torch.float16)
    install_fused_vae_norms(vae.decoder, cross_block_fusion=True)
    install_fused_vae_ffn(vae.decoder, backend="auto", tuned=False)
    install_pinned_vae_projections(vae.decoder)
    vae.calibrate_tile_decode_memory()


def _audio_vae_mode() -> str:
    """Active Audio VAE execution mode (default ``fp32_fused``)."""
    return "fp32_fused"


def _is_eligible_audio_activation1d(module: torch.nn.Module) -> bool:
    """Check whether ``module`` is BigVGAN ``Activation1d(SnakeBeta, ratio=2, k=12)``."""
    upsample = getattr(module, "upsample", None)
    downsample = getattr(module, "downsample", None)
    act = getattr(module, "act", None)
    if upsample is None or downsample is None or act is None:
        return False
    lowpass = getattr(downsample, "lowpass", None)
    if lowpass is None:
        return False
    up_filter = getattr(upsample, "filter", None)
    down_filter = getattr(lowpass, "filter", None)
    alpha = getattr(act, "alpha", None)
    beta = getattr(act, "beta", None)
    if not all(isinstance(t, torch.Tensor) for t in (up_filter, down_filter, alpha, beta)):
        return False
    return (
        getattr(upsample, "ratio", None) == 2
        and getattr(upsample, "stride", None) == 2
        and getattr(upsample, "pad", None) == 5
        and getattr(upsample, "pad_left", None) == 15
        and getattr(upsample, "pad_right", None) == 15
        and up_filter.numel() == 12
        and getattr(lowpass, "stride", None) == 2
        and getattr(lowpass, "pad_left", None) == 5
        and getattr(lowpass, "pad_right", None) == 6
        and down_filter.numel() == 12
        and alpha.ndim == 1
        and beta.shape == alpha.shape
    )


class MiniMaxH3FusedAudioActivation1d(torch.nn.Module):
    """Single-pass FP32 Triton replacement for BigVGAN ``Activation1d(SnakeBeta)``.

    Preserves the original child hierarchy (``upsample``, ``act``, ``downsample``) while
    precomputing ``exp(alpha)``, ``1 / (exp(beta) + 1e-9)``, and scaled 12-tap Kaiser
    filters once at load time.
    """

    def __init__(self, orig: torch.nn.Module) -> None:
        super().__init__()
        self.upsample = orig.upsample
        self.act = orig.act
        self.downsample = orig.downsample
        with torch.no_grad():
            alpha_exp = torch.exp(orig.act.alpha.detach().float()).contiguous()
            inv_beta = (torch.exp(orig.act.beta.detach().float()) + 1e-9).reciprocal().contiguous()
            up_filter = (2.0 * orig.upsample.filter.detach().float().reshape(12)).contiguous()
            down_filter = orig.downsample.lowpass.filter.detach().float().reshape(12).contiguous()
        self.register_buffer("alpha_exp", alpha_exp, persistent=False)
        self.register_buffer("inv_beta", inv_beta, persistent=False)
        self.register_buffer("up_filter", up_filter, persistent=False)
        self.register_buffer("down_filter", down_filter, persistent=False)
        self._use_fused = _audio_vae_mode() != "stock"

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._use_fused and hidden_states.is_cuda and hidden_states.ndim == 3:
            return torch.ops.trtllm.minimax_h3_v2_audio_activation1d_snake_beta(
                hidden_states, self.alpha_exp, self.inv_beta, self.up_filter, self.down_filter
            )
        hidden_states = self.upsample(hidden_states)
        hidden_states = self.act(hidden_states)
        return self.downsample(hidden_states)


def install_fused_audio_vae_activations(audio_vae) -> int:
    """Wrap all eligible BigVGAN ``Activation1d(SnakeBeta)`` modules in fused Triton ops."""
    decoder = getattr(audio_vae, "decoder", None)
    if not isinstance(decoder, torch.nn.Module):
        return 0
    if getattr(decoder, "_fused_audio_activations_installed", False):
        return 0
    replaced = 0

    def _replace_in(parent: torch.nn.Module) -> None:
        nonlocal replaced
        for name, child in list(parent.named_children()):
            if isinstance(child, MiniMaxH3FusedAudioActivation1d):
                continue
            if _is_eligible_audio_activation1d(child):
                setattr(parent, name, MiniMaxH3FusedAudioActivation1d(child))
                replaced += 1
            else:
                _replace_in(child)

    _replace_in(decoder)
    decoder._fused_audio_activations_installed = True
    if replaced:
        logger.info(
            f"MiniMax-H3 audio VAE: installed fused FP32 Triton Activation1d(SnakeBeta) "
            f"on {replaced} BigVGAN activation modules."
        )
    return replaced


def _prepare_audio_vae_decoder(audio_vae) -> int:
    """Fold ``weight_norm`` hooks and install fused FP32 BigVGAN ``Activation1d(SnakeBeta)`` ops."""
    if not isinstance(audio_vae, torch.nn.Module):
        return 0
    removed = 0
    with torch.no_grad():
        for module in audio_vae.modules():
            if hasattr(module, "weight_g") and hasattr(module, "weight_v"):
                torch.nn.utils.remove_weight_norm(module)
                if hasattr(module, "weight") and isinstance(module.weight, torch.nn.Parameter):
                    module.weight.requires_grad_(False)
                removed += 1
            elif hasattr(module, "parametrizations") and "weight" in getattr(
                module, "parametrizations", {}
            ):
                torch.nn.utils.parametrize.remove_parametrizations(
                    module, "weight", leave_parametrized=True
                )
                removed += 1
    install_fused_audio_vae_activations(audio_vae)
    return removed


_AUDIO_CG_CACHE_MAX = 8


@dataclass
class _AudioGraphState:
    cache: dict[tuple, object] = field(default_factory=dict)
    pool: object | None = None
    stream: torch.cuda.Stream | None = None


_DEFER_AUDIO_CLONE_VAE: ContextVar[object | None] = ContextVar(
    "_h3_defer_audio_clone_vae", default=None
)


def _get_audio_graph_state(audio_vae, *, create: bool) -> _AudioGraphState | None:
    from ..runtime_state import get_u4_runtime_state

    rt = get_u4_runtime_state()
    if rt is None:
        return _AudioGraphState() if create else None
    key = id(audio_vae)
    state = rt.audio_graph_states.get(key)
    if state is None and create:
        state = _AudioGraphState()
        rt.audio_graph_states[key] = state
    return state


@contextmanager
def defer_audio_vae_clone(audio_vae) -> Iterator[None]:
    """Defer Audio VAE CUDA-graph output cloning until caller syncs onto its primary stream."""
    token = _DEFER_AUDIO_CLONE_VAE.set(audio_vae)
    try:
        yield
    finally:
        _DEFER_AUDIO_CLONE_VAE.reset(token)


def cleanup_vae_caches(vae=None) -> None:
    """Release cached latent normalization tensors and pinned linear caches for ``vae`` (or all)."""
    from ..runtime_state import get_u4_runtime_state

    cleanup_vae_pinned_linear_caches(vae)
    rt = get_u4_runtime_state()
    if rt is None:
        return
    if vae is None:
        rt.latents_norm_cache.clear()
        return
    rt.latents_norm_cache.pop(id(vae), None)


def cleanup_audio_vae_graphs(audio_vae=None) -> None:
    """Release private CUDA graphs, static buffers, pools, and graph-off compiled decoders."""
    from ..runtime_state import get_u4_runtime_state

    _rt = get_u4_runtime_state()
    if _rt is None:
        return
    if audio_vae is None:
        for state in list(_rt.audio_graph_states.values()):
            state.cache.clear()
            state.pool = None
            state.stream = None
        _rt.audio_graph_states.clear()
        for tracked_vae in []:
            comp_cache = getattr(tracked_vae, "_h3_graph_off_compiled_decoders", None)
            if isinstance(comp_cache, dict):
                comp_cache.clear()
        _rt.audio_compiled_vaes.clear()
        return
    try:
        state = _rt.audio_graph_states.pop(id(audio_vae), None)
    except TypeError:
        state = None
    if state is not None:
        state.cache.clear()
        state.pool = None
        state.stream = None
    comp_cache = getattr(audio_vae, "_h3_graph_off_compiled_decoders", None)
    if isinstance(comp_cache, dict):
        comp_cache.clear()
    try:
        _rt.audio_compiled_vaes.discard(id(audio_vae))
    except TypeError:
        pass


def _get_cached_latents_norm(
    vae, device: torch.device, view_shape: tuple[int, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device, view_shape)
    from ..runtime_state import get_u4_runtime_state

    _rt_l = get_u4_runtime_state()
    if _rt_l is not None:
        cache = _rt_l.latents_norm_cache.get(id(vae))
        if cache is None:
            cache = {}
            _rt_l.latents_norm_cache[id(vae)] = cache
    else:
        cache = None
    if cache is not None and key in cache:
        return cache[key]
    mean = torch.tensor(vae.config.latents_mean, device=device).view(*view_shape)
    std = torch.tensor(vae.config.latents_std, device=device).view(*view_shape)
    entry = (mean, std)
    if cache is not None:
        cache[key] = entry
    return entry


def _has_offload_hook(module) -> bool:
    return getattr(module, "_hf_hook", None) is not None


def _audio_graph_key(
    audio_vae, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> tuple | None:
    # Graph-off control: no audio capture/replay; decode_audio_graphed takes its
    # existing audio_vae.decode fallback. FP32 fused decoder preparation is unchanged.
    return None


def _ensure_audio_graph_entry(
    audio_vae, sample_latents: torch.Tensor, capture_stream: torch.cuda.Stream | None = None
):
    """Return cached ``(graph, static_in, static_out)`` or ``False``, capturing once on miss."""
    device = sample_latents.device
    key = _audio_graph_key(audio_vae, tuple(sample_latents.shape), sample_latents.dtype, device)
    if key is None or torch.is_grad_enabled() or torch.cuda.is_current_stream_capturing():
        return None

    state = _get_audio_graph_state(audio_vae, create=True)
    if state is None:
        return None

    entry = state.cache.get(key)
    if entry is not None:
        return entry

    if len(state.cache) >= _AUDIO_CG_CACHE_MAX:
        state.cache.clear()
    if state.pool is None:
        state.pool = torch.cuda.graph_pool_handle()

    current_stream = torch.cuda.current_stream(device)
    default_stream = torch.cuda.default_stream(device)
    if capture_stream is not None:
        stream = capture_stream
        use_side_stream = stream != current_stream
    elif current_stream == default_stream:
        if state.stream is None or not _same_cuda_device(state.stream.device, device):
            state.stream = torch.cuda.Stream(device=device)
        stream = state.stream
        use_side_stream = True
    else:
        stream = current_stream
        use_side_stream = False

    if use_side_stream:
        stream.wait_stream(current_stream)

    decoder_dtype = next(audio_vae.decoder.parameters()).dtype
    audio_mode = _audio_vae_mode()
    autocast_dtype = (
        torch.float16
        if audio_mode == "fp16_conv"
        else (torch.bfloat16 if audio_mode == "bf16_conv" else None)
    )
    decoder_fn = audio_vae.decoder
    if audio_mode == "fp32_fused_compile":
        decoder_fn = torch.compile(audio_vae.decoder, mode="default", fullgraph=False)

    def _run_audio_body(inp: torch.Tensor) -> torch.Tensor:
        ac_ctx = (
            torch.autocast(device_type="cuda", dtype=autocast_dtype)
            if autocast_dtype is not None
            else nullcontext()
        )
        with ac_ctx:
            out = decoder_fn(audio_vae.dec_in_proj(inp.to(decoder_dtype)))
        if out.dtype != torch.float32:
            out = out.float()
        return out

    prev_cudnn_bench = torch.backends.cudnn.benchmark
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    if audio_mode == "fp32_fused_cudnn_bench":
        torch.backends.cudnn.benchmark = True
    elif audio_mode == "fp32_fused_notf32":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    try:
        static_in = torch.zeros_like(sample_latents)
        with torch.inference_mode(), torch.cuda.stream(stream):
            for _ in range(2):
                _run_audio_body(static_in)
        stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph, pool=state.pool, stream=stream):
            static_out = _run_audio_body(static_in)
        stream.synchronize()
        if use_side_stream:
            current_stream.wait_stream(stream)
        entry = (graph, static_in, static_out)
        state.cache[key] = entry
        logger.info(
            f"MiniMax-H3 audio VAE: captured CUDA graph for latents {tuple(sample_latents.shape)}."
        )
        return entry
    except Exception as exc:
        logger.warning(
            f"MiniMax-H3 audio VAE CUDA graph capture failed ({exc}); falling back to eager."
        )
        state.cache[key] = False
        return False
    finally:
        torch.backends.cudnn.benchmark = prev_cudnn_bench
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32


_AUDIO_VAE_GRAPH_OFF_COMPILE_OPTIONS: dict[str, object] = {
    "triton.cudagraphs": False,
    "triton.cudagraph_trees": False,
    "max_autotune": False,
    "max_autotune_gemm": False,
    "max_autotune_pointwise": False,
    "coordinate_descent_tuning": False,
    "cpp_wrapper": True,
}


def _same_cuda_device(a: torch.device | None, b: torch.device | None) -> bool:
    if a is None or b is None:
        return a == b
    if a.type != b.type:
        return False
    if a.type != "cuda":
        return a == b
    idx_a = a.index if a.index is not None else torch.cuda.current_device()
    idx_b = b.index if b.index is not None else torch.cuda.current_device()
    return int(idx_a) == int(idx_b)


def set_audio_vae_graph_off_compile_enabled(audio_vae, enabled: bool) -> None:
    """Explicitly opt ``audio_vae`` into (or out of) graph-off Inductor compilation."""
    if audio_vae is None:
        return
    setattr(audio_vae, "_h3_graph_off_compile_enabled", bool(enabled))


def _audio_vae_compile_graph_off_enabled(audio_vae=None) -> bool:
    return audio_vae is not None and bool(
        getattr(audio_vae, "_h3_graph_off_compile_enabled", False)
    )


def _get_or_compile_audio_decoder_graph_off(
    audio_vae,
    sample_latents: torch.Tensor,
    *,
    stream: torch.cuda.Stream | None = None,
):
    if (
        not _audio_vae_compile_graph_off_enabled(audio_vae)
        or not sample_latents.is_cuda
        or torch.is_grad_enabled()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    cache = getattr(audio_vae, "_h3_graph_off_compiled_decoders", None)
    if cache is None:
        cache = {}
        setattr(audio_vae, "_h3_graph_off_compiled_decoders", cache)
    try:
        from ..runtime_state import get_u4_runtime_state

        _rt_c = get_u4_runtime_state()
        if _rt_c is not None:
            _rt_c.audio_compiled_vaes.add(id(audio_vae))
    except TypeError:
        pass
    dev_idx = (
        sample_latents.device.index
        if sample_latents.device.index is not None
        else torch.cuda.current_device()
    )
    decoder_dtype = next(audio_vae.decoder.parameters()).dtype
    key = (dev_idx, decoder_dtype, tuple(int(d) for d in sample_latents.shape))
    if key in cache:
        return cache[key]
    try:
        compiled = torch.compile(
            audio_vae.decoder,
            dynamic=False,
            fullgraph=False,
            options=dict(_AUDIO_VAE_GRAPH_OFF_COMPILE_OPTIONS),
        )
        run_stream = (
            stream if stream is not None else torch.cuda.current_stream(sample_latents.device)
        )
        with (
            torch.inference_mode(),
            torch.cuda.stream(run_stream),
            torch.autocast(device_type="cuda", enabled=False),
        ):
            warm_in = audio_vae.dec_in_proj(sample_latents.to(decoder_dtype))
            for _ in range(2):
                _ = compiled(warm_in)
        run_stream.synchronize()
        cache[key] = compiled
        logger.info(
            f"MiniMax-H3 audio VAE: compiled graph-off Inductor decoder for latents {tuple(sample_latents.shape)}."
        )
        return compiled
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            f"MiniMax-H3 audio VAE graph-off compile failed ({exc}); falling back to eager decoder."
        )
        cache[key] = False
        return False


def ensure_audio_vae_graph_captured(
    audio_vae,
    device: torch.device,
    rows: torch.Tensor,
    num_audio_latents: int,
    stream: torch.cuda.Stream | None = None,
) -> None:
    """Pre-capture Audio VAE CUDA graph (or warm graph-off Inductor decoder) before decode."""
    if audio_vae is None or device.type != "cuda" or not rows.is_cuda:
        return
    shape = (2, int(rows.shape[-1]), int(num_audio_latents))
    key = _audio_graph_key(audio_vae, shape, rows.dtype, device)
    if key is None:
        if _audio_vae_compile_graph_off_enabled(audio_vae):
            cache = getattr(audio_vae, "_h3_graph_off_compiled_decoders", None)
            dev_idx = device.index if device.index is not None else torch.cuda.current_device()
            decoder_dtype = next(audio_vae.decoder.parameters()).dtype
            ckey = (dev_idx, decoder_dtype, shape)
            if cache is None or ckey not in cache:
                sample = torch.zeros(shape, dtype=rows.dtype, device=device)
                _get_or_compile_audio_decoder_graph_off(audio_vae, sample, stream=stream)
        return
    state = _get_audio_graph_state(audio_vae, create=False)
    if state is not None and key in state.cache:
        return
    sample = torch.zeros(shape, dtype=rows.dtype, device=device)
    _ensure_audio_graph_entry(audio_vae, sample, capture_stream=stream)


def decode_audio_graphed(
    audio_vae,
    denorm_latents: torch.Tensor,
    *,
    defer_clone: bool = False,
) -> torch.Tensor:
    """Replay a captured CUDA Graph (or graph-off Inductor decoder) of the BigVGAN audio decoder."""
    ac_ctx = (
        torch.autocast(device_type="cuda", enabled=False)
        if denorm_latents.is_cuda
        else nullcontext()
    )
    with ac_ctx:
        entry = _ensure_audio_graph_entry(audio_vae, denorm_latents)
        if not entry:
            if _audio_vae_compile_graph_off_enabled(audio_vae) and denorm_latents.is_cuda:
                compiled = _get_or_compile_audio_decoder_graph_off(audio_vae, denorm_latents)
                if callable(compiled):
                    try:
                        decoder_dtype = next(audio_vae.decoder.parameters()).dtype
                        out = compiled(audio_vae.dec_in_proj(denorm_latents.to(decoder_dtype)))
                        if out.dtype != torch.float32:
                            out = out.float()
                        return out
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            f"MiniMax-H3 audio VAE graph-off compiled run failed ({exc}); falling back to eager."
                        )
            return audio_vae.decode(denorm_latents, return_dict=False)[0]
        graph, static_in, static_out = entry
        static_in.copy_(denorm_latents)
        graph.replay()
        if defer_clone or _DEFER_AUDIO_CLONE_VAE.get() is audio_vae:
            return static_out
        return static_out.clone()


def decode_video(
    vae,
    offloader,
    device,
    patch_size,
    rows: torch.Tensor,
    num_condition_rows: int,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
) -> torch.Tensor:
    latents = unpatchify_video_tokens(
        rows[num_condition_rows:],
        num_latent_frames,
        latent_height,
        latent_width,
        vae.config.latent_channels,
        patch_size,
    )
    latents_mean, latents_std = _get_cached_latents_norm(vae, device, (1, -1, 1, 1, 1))
    latents = latents * latents_std + latents_mean
    uint8_ctx = (
        vae.uint8_output_context(MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD)
        if hasattr(vae, "uint8_output_context")
        else nullcontext()
    )
    with (
        offloader.context_if_requested("vae"),
        torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ),
        uint8_ctx,
    ):
        video = vae.decode(latents, return_dict=False)[0]
    if video.dtype == torch.uint8 and video.ndim == 5 and video.shape[-1] == 3:
        return video
    if h3_vae_video_to_uint8.can_use(video):
        return h3_vae_video_to_uint8(video, MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD)
    return h3_vae_video_to_uint8.reference(video, MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD)


def decode_audio(
    vae,
    offloader,
    device,
    rows: torch.Tensor,
    num_audio_latents: int,
    *,
    defer_clone: bool = False,
) -> torch.Tensor:
    is_cuda = bool(rows.is_cuda) or (isinstance(device, torch.device) and device.type == "cuda")
    ac_ctx = torch.autocast(device_type="cuda", enabled=False) if is_cuda else nullcontext()
    with ac_ctx:
        latents = unpack_audio_tokens(rows, num_audio_latents)
        latents_mean, latents_std = _get_cached_latents_norm(vae, device, (1, -1, 1))
        denorm_latents = latents * latents_std + latents_mean
        with offloader.context_if_requested("audio_vae"):
            audio = decode_audio_graphed(vae, denorm_latents, defer_clone=defer_clone)
        return audio.float().permute(1, 0, 2)
