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

"""MiniMax-H3 Video & Audio VAE fused decoder wiring (FP16 & BF16; FA4/cuDNN/FlashInfer)."""

import os
import types

import torch
from diffusers.models.attention_dispatch import dispatch_attention_fn

from tensorrt_llm.logger import logger

from .....catalog.gemm.gate_up_swiglu_quack import (
    gate_up_swiglu_quack_available,
    gate_up_swiglu_quack_bf16_bias,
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
from ..kernels.fused_vae import (
    apply_audio_vae_lowpass1d,
    apply_audio_vae_upsample1d,
    apply_audio_vae_upsample1d_snake_beta,
    apply_vae_pixel_denorm_to_uint8_nhwc,
)
from ..kernels.vae_qkv_qk_rope_cute import VAE_QKV_HEAD_DIM
from ..ops.vae import (
    h3_vae_attn_cute,
    h3_vae_cudnn_sdpa,
    h3_vae_fa4,
    h3_vae_flashinfer,
    h3_vae_qk_norm_rope,
    h3_vae_qkv_qk_rope,
    h3_vae_rmsnorm,
    h3_vae_scale_res_add,
    h3_vae_scale_res_rmsnorm,
    h3_vae_swiglu,
)
from .tiled_vae import TiledAutoencoderKLMiniMaxH3

_ROPE_CACHE_MAX_ENTRIES = 16

_FLASHINFER_BACKEND_ALIASES: dict[str, str] = {
    "flashinfer": "auto",
    "flashinfer_auto": "auto",
    "flashinfer_fa2": "fa2",
    "flashinfer_fa3": "fa3",
    "flashinfer_cudnn": "cudnn",
    "flashinfer_trtllm": "trtllm-gen",
    "flashinfer_trtllm_gen": "trtllm-gen",
}

# SM100 CuTe-DSL D=64 attention aliases ->
#   (two_cta, bounded_qk, legacy_2cta, persistent, poly_mode, prescaled_q).
_CUTE_ATTN_BACKEND_ALIASES: dict[str, tuple[bool, bool, bool, bool, str, bool]] = {
    "cute": (False, False, False, False, "v2_deg2", False),
    "cute_1cta": (False, False, False, False, "v2_deg2", False),
    "cute_1cta_online": (False, False, False, False, "v2_deg2", False),
    "cute_1cta_bounded": (False, True, False, False, "v2_deg2", False),
    "cute_1cta_pers_v2_deg2_prescaled": (False, True, False, True, "v2_deg2", True),
    "cute_1cta_pers_v2_deg2": (False, True, False, True, "v2_deg2", False),
    "cute_1cta_pers_v2_deg3_prescaled": (False, True, False, True, "v2_deg3", True),
    "cute_1cta_pers_v2_deg3": (False, True, False, True, "v2_deg3", False),
    "cute_2cta": (True, False, False, False, "v2_deg2", False),
    "cute_2cta_online": (True, False, False, False, "v2_deg2", False),
    "cute_2cta_bounded": (True, True, False, False, "v2_deg2", False),
    "cute_legacy_2cta": (True, False, True, False, "v2_deg2", False),
}


def _resolve_vae_compute_dtype(default: torch.dtype = torch.float16) -> torch.dtype:
    """Select Video VAE compute precision, preserving stock ``torch.float16`` by default."""
    raw = os.environ.get("TRTLLM_H3_VAE_DTYPE", "").strip().lower()
    if not raw:
        return default
    if raw in ("fp16", "float16", "half"):
        return torch.float16
    if raw in ("bf16", "bfloat16"):
        return torch.bfloat16
    raise ValueError(f"Unsupported TRTLLM_H3_VAE_DTYPE={raw!r}; expected 'fp16' or 'bf16'.")


def _resolve_vae_cute_fma_pairs(*, default: int = 4) -> int:
    """Resolve hybrid FMA-poly pair count (0..8) for CuTe-DSL D=64 attention."""
    raw = os.environ.get("TRTLLM_H3_VAE_CUTE_FMA_PAIRS", "").strip()
    if not raw:
        return max(0, min(8, int(default)))
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported TRTLLM_H3_VAE_CUTE_FMA_PAIRS={raw!r}; expected integer in 0..8."
        ) from exc
    return max(0, min(8, val))


def _resolve_vae_attn_backend(
    compute_dtype: torch.dtype,
    attn_backend: str | None = None,
) -> tuple[str, str | None]:
    """Resolve ``(backend, subbackend)`` for Video VAE blocks (defaults to stock ``sdpa``)."""
    raw = os.environ.get("TRTLLM_H3_VAE_ATTN_BACKEND", "").strip().lower()
    if not raw and attn_backend is not None:
        raw = str(attn_backend).strip().lower()
    if not raw and compute_dtype == torch.bfloat16:
        raw = os.environ.get("TRTLLM_H3_VAE_BF16_ATTN", "").strip().lower()
    if not raw:
        return "sdpa", None
    if raw in ("fa4", "cudnn", "sdpa"):
        return raw, None
    if raw in _CUTE_ATTN_BACKEND_ALIASES:
        return "cute", raw
    if raw in _FLASHINFER_BACKEND_ALIASES:
        return "flashinfer", _FLASHINFER_BACKEND_ALIASES[raw]
    valid = ", ".join(
        f"'{name}'"
        for name in (
            "cudnn",
            "fa4",
            "sdpa",
            *_FLASHINFER_BACKEND_ALIASES.keys(),
            *_CUTE_ATTN_BACKEND_ALIASES.keys(),
        )
    )
    raise ValueError(f"Unsupported TRTLLM_H3_VAE_ATTN_BACKEND={raw!r}; expected one of {valid}.")


def _attn_has_weightless_qk_rmsnorm(attn) -> bool:
    """Return True iff ``attn`` applies weightless ``torch.nn.RMSNorm`` to both Q and K."""
    if attn is None:
        return False
    norm_q = getattr(attn, "norm_q", None)
    norm_k = getattr(attn, "norm_k", None)
    return (
        isinstance(norm_q, torch.nn.RMSNorm)
        and isinstance(norm_k, torch.nn.RMSNorm)
        and getattr(norm_q, "weight", None) is None
        and getattr(norm_k, "weight", None) is None
    )


def _reuse_out_buffer_enabled() -> bool:
    raw = os.environ.get("TRTLLM_H3_VAE_REUSE_OUT_BUF", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def _audio_vae_channels_last_enabled() -> bool:
    return False


def _audio_vae_fast_depthwise_enabled() -> bool:
    raw = os.environ.get("TRTLLM_H3_AUDIO_VAE_FAST_DEPTHWISE", "0").strip().lower()
    return raw not in ("0", "false", "off", "no")


class MiniMaxH3FusedVideoAttnProcessor:
    """Fused attention processor using SM100+ CuTe-DSL QKV+QK-Norm+RoPE + cuDNN/CuTe/FA4/FI."""

    def __init__(
        self,
        attention_backend=None,
        parallel_config=None,
        attn=None,
        *,
        compute_dtype: torch.dtype = torch.float16,
        attn_mode: str | None = None,
        flashinfer_backend: str | None = None,
    ) -> None:
        self._attention_backend = attention_backend
        self._parallel_config = parallel_config
        self._compute_dtype = compute_dtype
        self._use_qkv_cute = (
            h3_vae_qkv_qk_rope.supports_module(attn)
            if attn is not None
            else h3_vae_qkv_qk_rope.available()
        )
        if attn_mode is None:
            resolved_mode, resolved_sub = _resolve_vae_attn_backend(compute_dtype)
        else:
            resolved_mode = attn_mode
            resolved_sub = flashinfer_backend
        self._attn_mode = resolved_mode
        self._flashinfer_backend = resolved_sub if resolved_mode == "flashinfer" else None
        self._cute_variant = resolved_sub if resolved_mode == "cute" else None
        (
            cute_two_cta,
            cute_bounded_qk,
            cute_legacy_2cta,
            cute_persistent,
            cute_poly_mode,
            cute_prescaled_q,
        ) = _CUTE_ATTN_BACKEND_ALIASES.get(
            self._cute_variant or "cute_1cta",
            (False, False, False, False, "v2_deg2", False),
        )
        explicit_env_override = bool(
            os.environ.get("TRTLLM_H3_VAE_ATTN_BACKEND", "").strip()
            or os.environ.get("TRTLLM_H3_VAE_BF16_ATTN", "").strip()
            or attn_mode is not None
        )
        weightless_qk_ok = attn is None or _attn_has_weightless_qk_rmsnorm(attn)
        if cute_bounded_qk and not weightless_qk_ok:
            logger.warning(
                "MiniMax-H3 Video VAE: disabling bounded_qk/persistent CuTe-DSL attention "
                "because attn.norm_q/norm_k are not verified weightless RMSNorm."
            )
            cute_bounded_qk = False
            cute_persistent = False
            cute_prescaled_q = False
            if not explicit_env_override and compute_dtype == torch.bfloat16:
                resolved_mode = "cudnn"
                self._attn_mode = "cudnn"
                self._cute_variant = None
        self._cute_two_cta = cute_two_cta
        self._cute_bounded_qk = cute_bounded_qk
        self._cute_legacy_2cta = cute_legacy_2cta
        self._cute_persistent = cute_persistent and h3_vae_attn_cute.persistent_available()
        self._cute_poly_mode = cute_poly_mode
        self._cute_prescaled_q = cute_prescaled_q and self._cute_persistent
        self._cute_fma_pairs = _resolve_vae_cute_fma_pairs(
            default=3 if self._cute_persistent else 4
        )
        self._use_cute_attn = resolved_mode == "cute" and h3_vae_attn_cute.available()
        self._use_flashinfer = resolved_mode == "flashinfer" and h3_vae_flashinfer.available()
        fallback_to_cudnn = (
            resolved_mode == "cute" and not self._use_cute_attn and compute_dtype == torch.bfloat16
        )
        self._use_cudnn_sdpa = (
            resolved_mode == "cudnn" or fallback_to_cudnn
        ) and h3_vae_cudnn_sdpa.available()
        self._use_fa4 = (
            resolved_mode == "fa4"
            and not self._use_cute_attn
            and not self._use_flashinfer
            and not self._use_cudnn_sdpa
            and h3_vae_fa4.available()
        )

    @property
    def use_fa4(self) -> bool:
        """Whether SM100 FlashAttention-4 is enabled for this attention processor."""
        return self._use_fa4

    @use_fa4.setter
    def use_fa4(self, value: bool) -> None:
        self._use_fa4 = bool(value)

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if hidden_states.dtype != self._compute_dtype:
            hidden_states = hidden_states.to(self._compute_dtype)

        will_use_pers_cute = (
            self._use_cute_attn
            and self._cute_persistent
            and h3_vae_attn_cute.persistent_available()
            and self._attention_backend is None
            and self._parallel_config is None
            and hidden_states.is_cuda
            and hidden_states.dtype in (torch.float16, torch.bfloat16)
            and hidden_states.ndim == 3
            and hidden_states.shape[0] > 0
            and hidden_states.shape[1] > 0
            and attn.heads > 0
            and attn.dim_head == VAE_QKV_HEAD_DIM
        )
        q_is_prescaled = False
        if h3_vae_qkv_qk_rope.can_use(
            enabled=self._use_qkv_cute,
            weight_device=attn.to_qkv.weight.device,
            hidden_states=hidden_states,
            rotary_emb=rotary_emb,
        ):
            assert rotary_emb is not None
            cos, sin = rotary_emb
            use_prescaled_qkv = bool(will_use_pers_cute and self._cute_prescaled_q)
            query, key, value = h3_vae_qkv_qk_rope(
                hidden_states,
                attn.to_qkv.weight,
                attn.to_qkv.bias,
                cos,
                sin,
                prescale_q_log2=use_prescaled_qkv,
            )
            q_is_prescaled = use_prescaled_qkv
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

        if h3_vae_attn_cute.can_use(
            query,
            key,
            value,
            enabled=self._use_cute_attn,
            attn_mask=None,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        ):
            hidden_states = h3_vae_attn_cute(
                query,
                key,
                value,
                two_cta=self._cute_two_cta,
                bounded_qk=self._cute_bounded_qk,
                fma_pairs=self._cute_fma_pairs,
                legacy_2cta=self._cute_legacy_2cta,
                persistent=self._cute_persistent,
                poly_mode=self._cute_poly_mode,
                prescaled_q=q_is_prescaled,
            )
        elif h3_vae_flashinfer.can_use(
            query,
            key,
            value,
            enabled=self._use_flashinfer,
            attn_mask=None,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        ):
            hidden_states = h3_vae_flashinfer(query, key, value, backend=self._flashinfer_backend)
        elif h3_vae_cudnn_sdpa.can_use(
            query,
            key,
            value,
            enabled=self._use_cudnn_sdpa,
            attn_mask=None,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        ):
            hidden_states = h3_vae_cudnn_sdpa(query, key, value)
        elif h3_vae_fa4.can_use(
            query,
            key,
            value,
            enabled=self._use_fa4,
            attn_mask=None,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        ):
            hidden_states = h3_vae_fa4(query, key, value)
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

    Uses custom FP16/BF16-output Triton RMSNorm and fused scaled-residual+RMSNorm ops (R1_w4) and
    optionally defers the block-exit ``hidden_states + ff_out * scale2`` so block ``i+1`` fuses it
    with ``norm1`` in a single pass while preserving the FP32 residual stream.
    """

    def __init__(
        self,
        block: torch.nn.Module,
        *,
        defer_ff_residual: bool = False,
        compute_dtype: torch.dtype = torch.float16,
        use_cute_norm: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = block.norm1
        self.attn = block.attn
        self.scale1 = block.scale1
        self.norm2 = block.norm2
        self.ff = block.ff
        self.scale2 = block.scale2
        self._defer_ff_residual = bool(defer_ff_residual)
        self._compute_dtype = compute_dtype
        self._use_cute_norm = bool(use_cute_norm)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        prev_ff_out: torch.Tensor | None = None,
        prev_scale2: torch.Tensor | None = None,
    ):
        if prev_ff_out is not None and prev_scale2 is not None:
            hidden_states, norm_hidden_states = h3_vae_scale_res_rmsnorm(
                hidden_states,
                prev_ff_out,
                prev_scale2,
                self.norm1.weight,
                self.norm1.eps,
                out_dtype=self._compute_dtype,
                use_cute_norm=self._use_cute_norm,
            )
        else:
            norm_hidden_states = h3_vae_rmsnorm(
                hidden_states,
                self.norm1.weight,
                self.norm1.eps,
                out_dtype=self._compute_dtype,
            )

        attn_out = self.attn(norm_hidden_states, rotary_emb)
        hidden_states, norm_hidden_states = h3_vae_scale_res_rmsnorm(
            hidden_states,
            attn_out,
            self.scale1,
            self.norm2.weight,
            self.norm2.eps,
            out_dtype=self._compute_dtype,
            use_cute_norm=self._use_cute_norm,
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
    """Compute and cache contiguous 3D ``[B, T, 48]`` FP32 RoPE tables once per ``(B, F, H, W, device)``."""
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
    """MiniMaxH3VideoViTDecoder3d forward with cached contiguous 3D RoPE and cross-block fusion."""
    if torch.is_grad_enabled() and self.gradient_checkpointing:
        return self._stock_decoder_forward(hidden_states)

    batch_size, num_channels, num_frames, height, width = hidden_states.shape

    hidden_states = hidden_states.permute(0, 2, 3, 4, 1).reshape(
        batch_size, num_frames * height * width, num_channels
    )
    hidden_states = self.proj_in(hidden_states)
    num_patches = hidden_states.shape[1]

    register_tokens = self.register_tokens.expand(batch_size, -1, -1)
    cls_token = torch.zeros_like(hidden_states[:, :1, :])
    hidden_states = torch.cat([hidden_states, register_tokens, cls_token], dim=1)

    rotary_emb = _get_cached_vae_rope(
        self, batch_size, num_frames, height, width, hidden_states.device
    )

    prev_ff = None
    prev_scale2 = None
    for block in self.transformer_blocks:
        orig = getattr(block, "_orig_mod", block)
        if getattr(orig, "_defer_ff_residual", False):
            if prev_ff is None:
                hidden_states, prev_ff = block(hidden_states, rotary_emb)
            else:
                hidden_states, prev_ff = block(hidden_states, rotary_emb, prev_ff, prev_scale2)
            prev_scale2 = orig.scale2
        else:
            if prev_ff is None:
                hidden_states = block(hidden_states, rotary_emb)
            else:
                hidden_states = block(hidden_states, rotary_emb, prev_ff, prev_scale2)
                prev_ff = None
                prev_scale2 = None

    hidden_states = self.norm_out(hidden_states)
    hidden_states = self.proj_out(hidden_states)
    hidden_states = hidden_states[:, :num_patches, :]

    patch_size, patch_size_t = self.patch_size, self.patch_size_t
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


def install_fused_vae_norms(
    decoder,
    *,
    cross_block_fusion: bool = True,
    compute_dtype: torch.dtype | None = None,
    attn_backend: str | None = None,
    use_cute_norm: bool = False,
) -> bool:
    """Install packed QKV + SM100+ CuTe-DSL QKV+QK-Norm+RoPE + R1_w4 Triton norms + cached RoPE."""
    if getattr(decoder, "_fused_vae_norms_installed", False):
        return True
    if not _is_eligible_for_fused_vae_norms(decoder):
        return False

    blocks = decoder.transformer_blocks
    num_blocks = len(blocks)
    if compute_dtype is None:
        compute_dtype = blocks[0].attn.to_q.weight.dtype
        if compute_dtype not in (torch.float16, torch.bfloat16):
            compute_dtype = torch.float16
    attn_mode, fi_backend = _resolve_vae_attn_backend(compute_dtype, attn_backend=attn_backend)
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
            compute_dtype=compute_dtype,
            attn_mode=attn_mode,
            flashinfer_backend=fi_backend,
        )

        defer = cross_block_fusion and (idx < num_blocks - 1)
        fused_blocks.append(
            MiniMaxH3FusedVideoTransformerBlock(
                block,
                defer_ff_residual=defer,
                compute_dtype=compute_dtype,
                use_cute_norm=use_cute_norm,
            )
        )

    decoder.transformer_blocks = torch.nn.ModuleList(fused_blocks)
    decoder._stock_decoder_forward = decoder.forward
    decoder._cached_rope_tables = {}
    decoder._cached_rope_tables_2d = {}
    decoder._vae_compute_dtype = compute_dtype
    decoder._vae_attn_backend = attn_mode
    decoder.forward = types.MethodType(_fused_decoder_forward, decoder)
    decoder._fused_vae_norms_installed = True
    logger.info(
        f"MiniMax-H3 Video VAE: installed packed QKV + Blackwell CuTe-DSL QKV+QK-Norm+RoPE "
        f"(dtype={compute_dtype}, attn={attn_mode}, fi_backend={fi_backend}, "
        f"qkv_cute_avail={h3_vae_qkv_qk_rope.available()}) + Triton R1_w4 Resid/RMSNorm "
        f"(cross_block_fusion={cross_block_fusion}) + cached 3D RoPE on {num_blocks} blocks."
    )
    return True


class MiniMaxH3FusedSwiGLU(torch.nn.Module):
    """Drop-in replacement for diffusers ``SwiGLU`` in Video VAE ViT decoder blocks (FP16 or BF16)."""

    def __init__(
        self,
        proj: torch.nn.Linear,
        *,
        backend: str = "quack",
        tuned: bool = False,
    ) -> None:
        super().__init__()
        if backend not in ("quack", "triton"):
            raise ValueError(f"Unsupported fused SwiGLU backend: {backend!r}")
        self.backend = backend
        self.tuned = bool(tuned)
        self._compute_dtype = proj.weight.dtype

        if backend == "quack":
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
        if self.backend == "quack":
            if hidden_states.dtype != self._compute_dtype:
                hidden_states = hidden_states.to(self._compute_dtype)
            if self._compute_dtype == torch.bfloat16:
                return gate_up_swiglu_quack_bf16_bias(
                    hidden_states, self.weight, self.bias, tuned=self.tuned
                )
            return gate_up_swiglu_quack_fp16(
                hidden_states, self.weight, self.bias, tuned=self.tuned
            )
        y = self.proj(hidden_states)
        if y.dtype != self._compute_dtype:
            y = y.to(self._compute_dtype)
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
    if proj.weight.dtype not in (torch.float16, torch.bfloat16):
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
    """Install fused Video VAE FFN SwiGLU (QuACK FP16/BF16 or Triton fallback) on decoder blocks."""
    if getattr(decoder, "_fused_vae_ffn_backend", None) is not None:
        return decoder._fused_vae_ffn_backend
    if not _is_eligible_for_fused_vae_ffn(decoder):
        return None

    if backend == "auto":
        selected = "quack" if gate_up_swiglu_quack_available() else "triton"
    elif backend == "quack":
        if not gate_up_swiglu_quack_available():
            raise RuntimeError("QuACK gemm_act is unavailable on this device.")
        selected = "quack"
    elif backend == "triton":
        selected = "triton"
    else:
        raise ValueError(f"Unsupported backend={backend!r}; expected 'auto', 'quack', or 'triton'.")

    blocks = decoder.transformer_blocks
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


def _prepare_vae_decoder(
    vae: TiledAutoencoderKLMiniMaxH3,
    *,
    compute_dtype: torch.dtype = torch.float16,
    attn_backend: str | None = None,
    use_cute_norm: bool = False,
) -> None:
    """Prepare the video decoder with stock FP16/exact-attention defaults unless opted in."""
    if getattr(vae, "_vae_decoder_prepared", False):
        return
    eff_dtype = _resolve_vae_compute_dtype(default=compute_dtype)
    for module in vae.decoder.modules():
        if isinstance(module, torch.nn.Linear):
            module.to(eff_dtype)
    vae._vae_compute_dtype = eff_dtype
    install_fused_vae_norms(
        vae.decoder,
        cross_block_fusion=True,
        compute_dtype=eff_dtype,
        attn_backend=attn_backend,
        use_cute_norm=use_cute_norm,
    )
    install_fused_vae_ffn(vae.decoder, backend="auto", tuned=False)
    vae.calibrate_tile_decode_memory(autocast_dtype=eff_dtype)
    vae._vae_decoder_prepared = True


def _match_audio_upsample1d(mod: torch.nn.Module) -> bool:
    return (
        not isinstance(mod, _FastAudioUpSample1d)
        and isinstance(getattr(mod, "filter", None), torch.Tensor)
        and getattr(mod, "filter").ndim == 3
        and getattr(mod, "filter").shape[0] == 1
        and getattr(mod, "filter").shape[1] == 1
        and isinstance(getattr(mod, "ratio", None), (int, float))
        and isinstance(getattr(mod, "stride", None), int)
        and isinstance(getattr(mod, "pad", None), int)
        and isinstance(getattr(mod, "pad_left", None), int)
        and isinstance(getattr(mod, "pad_right", None), int)
        and getattr(mod, "stride") > 0
        and getattr(mod, "pad") >= 0
        and getattr(mod, "pad_left") >= 0
        and getattr(mod, "pad_right") >= 0
    )


def _match_audio_lowpass1d(mod: torch.nn.Module) -> bool:
    return (
        not isinstance(mod, _FastAudioLowPassFilter1d)
        and isinstance(getattr(mod, "filter", None), torch.Tensor)
        and getattr(mod, "filter").ndim == 3
        and getattr(mod, "filter").shape[0] == 1
        and getattr(mod, "filter").shape[1] == 1
        and isinstance(getattr(mod, "stride", None), int)
        and isinstance(getattr(mod, "pad_left", None), int)
        and isinstance(getattr(mod, "pad_right", None), int)
        and not hasattr(mod, "ratio")
        and getattr(mod, "stride") > 0
        and getattr(mod, "pad_left") >= 0
        and getattr(mod, "pad_right") >= 0
    )


def _match_audio_snake_beta(mod: torch.nn.Module) -> bool:
    alpha = getattr(mod, "alpha", None)
    beta = getattr(mod, "beta", None)
    return (
        isinstance(alpha, torch.Tensor)
        and isinstance(beta, torch.Tensor)
        and alpha.ndim == 1
        and beta.ndim == 1
        and alpha.shape == beta.shape
        and alpha.numel() > 0
    )


def _extract_lowpass_module(downsample: torch.nn.Module) -> torch.nn.Module | None:
    if _match_audio_lowpass1d(downsample):
        return downsample
    inner = getattr(downsample, "lowpass", None)
    if isinstance(inner, torch.nn.Module) and _match_audio_lowpass1d(inner):
        return inner
    return None


def _match_audio_activation1d(mod: torch.nn.Module) -> bool:
    if isinstance(mod, _FusedAudioActivation1d):
        return False
    up = getattr(mod, "upsample", None)
    act = getattr(mod, "act", None)
    down = getattr(mod, "downsample", None)
    return (
        isinstance(up, torch.nn.Module)
        and isinstance(act, torch.nn.Module)
        and isinstance(down, torch.nn.Module)
        and _match_audio_upsample1d(up)
        and _match_audio_snake_beta(act)
        and _extract_lowpass_module(down) is not None
    )


class _FastAudioUpSample1d(torch.nn.Module):
    """Drop-in FP32 Triton ``UpSample1d`` preserving contiguous NCL layout and ``state_dict``."""

    def __init__(self, orig: torch.nn.Module) -> None:
        super().__init__()
        self.orig = orig
        self._ratio = float(orig.ratio)
        self._stride = int(orig.stride)
        self._pad = int(orig.pad)
        self._pad_left = int(orig.pad_left)
        self._pad_right = int(orig.pad_right)
        self.register_buffer(
            "_filt_1d",
            orig.filter.detach().float().reshape(-1).contiguous(),
            persistent=False,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.is_cuda
            and hidden_states.ndim == 3
            and hidden_states.dtype == torch.float32
            and hidden_states.is_contiguous()
        ):
            return apply_audio_vae_upsample1d(
                hidden_states,
                self._filt_1d,
                ratio=self._ratio,
                stride=self._stride,
                pad=self._pad,
                pad_left=self._pad_left,
                pad_right=self._pad_right,
            )
        return self.orig(hidden_states)


class _FastAudioLowPassFilter1d(torch.nn.Module):
    """Drop-in FP32 Triton ``LowPassFilter1d`` preserving contiguous NCL layout and ``state_dict``."""

    def __init__(self, orig: torch.nn.Module) -> None:
        super().__init__()
        self.orig = orig
        self._stride = int(orig.stride)
        self._pad_left = int(orig.pad_left)
        self._pad_right = int(orig.pad_right)
        self._do_pad = (self._pad_left > 0) or (self._pad_right > 0)
        self.register_buffer(
            "_filt_1d",
            orig.filter.detach().float().reshape(-1).contiguous(),
            persistent=False,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.is_cuda
            and hidden_states.ndim == 3
            and hidden_states.dtype == torch.float32
            and hidden_states.is_contiguous()
        ):
            return apply_audio_vae_lowpass1d(
                hidden_states,
                self._filt_1d,
                stride=self._stride,
                pad_left=self._pad_left,
                pad_right=self._pad_right,
                do_pad=self._do_pad,
            )
        return self.orig(hidden_states)


class _FusedAudioActivation1d(torch.nn.Module):
    """Fused FP32 Triton ``Activation1d`` (``UpSample1d+SnakeBeta`` -> ``LowPassFilter1d``).

    Preserves ``upsample``, ``act``, and ``downsample`` child attributes so ``state_dict()``
    keys and CPU fallback semantics remain identical to stock ``MiniMaxH3AudioActivation1d``.
    """

    def __init__(self, orig: torch.nn.Module) -> None:
        super().__init__()
        lowpass = _extract_lowpass_module(orig.downsample)
        assert lowpass is not None
        self.act = orig.act
        self.upsample = orig.upsample
        self.downsample = orig.downsample
        self._up_ratio = float(orig.upsample.ratio)
        self._up_stride = int(orig.upsample.stride)
        self._up_pad = int(orig.upsample.pad)
        self._up_pad_left = int(orig.upsample.pad_left)
        self._up_pad_right = int(orig.upsample.pad_right)
        self._down_stride = int(lowpass.stride)
        self._down_pad_left = int(lowpass.pad_left)
        self._down_pad_right = int(lowpass.pad_right)
        self._down_do_pad = (self._down_pad_left > 0) or (self._down_pad_right > 0)
        with torch.no_grad():
            up_f = orig.upsample.filter.detach().float().reshape(-1).contiguous()
            down_f = lowpass.filter.detach().float().reshape(-1).contiguous()
            alpha_exp = torch.exp(orig.act.alpha.detach().float()).contiguous()
            inv_beta = (torch.exp(orig.act.beta.detach().float()) + 1e-9).reciprocal().contiguous()
        self.register_buffer("_up_filt", up_f, persistent=False)
        self.register_buffer("_down_filt", down_f, persistent=False)
        self.register_buffer("_alpha_exp", alpha_exp, persistent=False)
        self.register_buffer("_inv_beta", inv_beta, persistent=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.is_cuda
            and hidden_states.ndim == 3
            and hidden_states.dtype == torch.float32
            and hidden_states.is_contiguous()
        ):
            up_act = apply_audio_vae_upsample1d_snake_beta(
                hidden_states,
                self._up_filt,
                self._alpha_exp,
                self._inv_beta,
                ratio=self._up_ratio,
                stride=self._up_stride,
                pad=self._up_pad,
                pad_left=self._up_pad_left,
                pad_right=self._up_pad_right,
            )
            return apply_audio_vae_lowpass1d(
                up_act,
                self._down_filt,
                stride=self._down_stride,
                pad_left=self._down_pad_left,
                pad_right=self._down_pad_right,
                do_pad=self._down_do_pad,
            )
        hidden_states = self.upsample(hidden_states)
        hidden_states = self.act(hidden_states)
        return self.downsample(hidden_states)


def _probe_fused_audio_activation_parity(
    orig: torch.nn.Module, fused: _FusedAudioActivation1d
) -> bool:
    """Verify exact FP32 NCL parity on a tiny CUDA tensor before swapping Activation1d modules."""
    dev = fused._alpha_exp.device
    if dev.type != "cuda":
        return True
    channels = int(fused._alpha_exp.numel())
    try:
        with torch.no_grad():
            probe_x = torch.randn((1, channels, 16), dtype=torch.float32, device=dev)
            ref_y = orig(probe_x)
            got_y = fused(probe_x)
            if ref_y.shape != got_y.shape or ref_y.dtype != got_y.dtype:
                return False
            max_err = float((ref_y - got_y).abs().max().item())
            if not (max_err < 1e-4):
                logger.warning(
                    f"MiniMax-H3 audio VAE: skipping fused Activation1d (probe max_err={max_err:.3e})."
                )
                return False
    except Exception as exc:
        logger.warning(
            f"MiniMax-H3 audio VAE: fused Activation1d probe failed ({exc!r}); skipping."
        )
        return False
    return True


def install_audio_vae_optimizations(
    audio_vae: torch.nn.Module,
    *,
    channels_last: bool = False,
    fast_depthwise: bool = False,
) -> dict[str, int]:
    """Install opt-in fused NCL Triton Activation1d/depthwise kernels on Audio VAE decoder."""
    del channels_last
    stats = {
        "fused_activation1d": 0,
        "fast_upsample1d": 0,
        "fast_lowpass1d": 0,
    }
    if not fast_depthwise:
        return stats
    decoder = getattr(audio_vae, "decoder", None)
    if not isinstance(decoder, torch.nn.Module):
        return stats
    decoder = getattr(decoder, "_orig_mod", decoder)
    if getattr(decoder, "_h3_audio_opt_installed", False):
        return stats

    probe_state = {"checked": False, "ok": True}

    def _rewrite(mod: torch.nn.Module) -> None:
        for name, child in list(mod.named_children()):
            if _match_audio_activation1d(child):
                if probe_state["ok"]:
                    fused = _FusedAudioActivation1d(child)
                    if not probe_state["checked"]:
                        probe_state["checked"] = True
                        probe_state["ok"] = _probe_fused_audio_activation_parity(child, fused)
                    if probe_state["ok"]:
                        setattr(mod, name, fused)
                        stats["fused_activation1d"] += 1
                        continue
            if probe_state["ok"] and _match_audio_upsample1d(child):
                setattr(mod, name, _FastAudioUpSample1d(child))
                stats["fast_upsample1d"] += 1
                continue
            if probe_state["ok"] and _match_audio_lowpass1d(child):
                setattr(mod, name, _FastAudioLowPassFilter1d(child))
                stats["fast_lowpass1d"] += 1
                continue
            _rewrite(child)

    with torch.no_grad():
        _rewrite(decoder)

    decoder._h3_audio_opt_installed = True
    decoder._h3_audio_opt_stats = dict(stats)
    return stats


def _install_audio_vae_fast_path(
    audio_vae: torch.nn.Module,
    *,
    fast_depthwise: bool = False,
) -> dict[str, int]:
    """Install opt-in Audio VAE fused NCL depthwise path (default OFF in shared code)."""
    env_raw = os.environ.get("TRTLLM_H3_AUDIO_VAE_FAST_DEPTHWISE")
    if env_raw is not None and env_raw.strip() != "":
        use_fast_dw = env_raw.strip().lower() not in ("0", "false", "off", "no")
    else:
        use_fast_dw = bool(fast_depthwise)
    stats = install_audio_vae_optimizations(
        audio_vae,
        channels_last=False,
        fast_depthwise=use_fast_dw,
    )
    if any(stats.values()):
        logger.info(
            "MiniMax-H3 audio VAE decoder optimizations installed: "
            f"fused_activation1d={stats['fused_activation1d']}, "
            f"fast_upsample1d={stats['fast_upsample1d']}, "
            f"fast_lowpass1d={stats['fast_lowpass1d']}"
        )
    return stats


def _prepare_audio_vae_decoder(audio_vae, *, fast_depthwise: bool = False) -> int:
    """Fold ``weight_norm`` hooks; optionally install fused NCL Triton depthwise kernels."""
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
    _install_audio_vae_fast_path(audio_vae, fast_depthwise=fast_depthwise)
    return removed


_PIXEL_NORM_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
_LATENT_NORM_CACHE: dict[
    tuple[torch.device, tuple[int, ...], tuple[float, ...], tuple[float, ...]],
    tuple[torch.Tensor, torch.Tensor],
] = {}


def _get_cached_pixel_norm(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache pixel denormalization constants on device to avoid pageable H2D stream syncs."""
    dev = torch.device(device)
    entry = _PIXEL_NORM_CACHE.get(dev)
    if entry is None:
        with torch.inference_mode(False), torch.no_grad():
            pixel_mean = torch.tensor(MINIMAX_H3_PIXEL_MEAN, dtype=torch.float32, device=dev).view(
                1, -1, 1, 1, 1
            )
            pixel_std = torch.tensor(MINIMAX_H3_PIXEL_STD, dtype=torch.float32, device=dev).view(
                1, -1, 1, 1, 1
            )
        entry = (pixel_mean, pixel_std)
        _PIXEL_NORM_CACHE[dev] = entry
    return entry


def _get_cached_latent_norm(
    vae,
    device: torch.device,
    shape: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache latent normalization constants on device to avoid pageable H2D syncs."""
    dev = torch.device(device)
    mean_vals = tuple(vae.config.latents_mean)
    std_vals = tuple(vae.config.latents_std)
    key = (dev, shape, mean_vals, std_vals)
    entry = _LATENT_NORM_CACHE.get(key)
    if entry is None:
        with torch.inference_mode(False), torch.no_grad():
            mean_t = torch.tensor(mean_vals, dtype=torch.float32, device=dev).view(shape)
            std_t = torch.tensor(std_vals, dtype=torch.float32, device=dev).view(shape)
        entry = (mean_t, std_t)
        if len(_LATENT_NORM_CACHE) >= 16:
            _LATENT_NORM_CACHE.clear()
        _LATENT_NORM_CACHE[key] = entry
    return entry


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
    *,
    on_allreduce_done=None,
) -> torch.Tensor:
    latents = unpatchify_video_tokens(
        rows[num_condition_rows:],
        num_latent_frames,
        latent_height,
        latent_width,
        vae.config.latent_channels,
        patch_size,
    )
    latents_mean, latents_std = _get_cached_latent_norm(vae, device, (1, -1, 1, 1, 1))
    latents = latents * latents_std + latents_mean
    decode_kwargs: dict[str, object] = {"return_dict": False}
    if on_allreduce_done is not None:
        decode_kwargs["on_allreduce_done"] = on_allreduce_done
    if isinstance(vae, TiledAutoencoderKLMiniMaxH3) and _reuse_out_buffer_enabled():
        # Safe: decode_video always converts `video` into a freshly allocated uint8 NHWC tensor
        # before returning, so the persistent FP16/BF16 stitched buffer never escapes to callers.
        decode_kwargs["reuse_out_buffer"] = True
    compute_dtype = getattr(vae, "_vae_compute_dtype", torch.float16)
    with (
        offloader.context_if_requested("vae"),
        torch.autocast(
            device_type=device.type,
            dtype=compute_dtype,
            enabled=device.type == "cuda",
        ),
    ):
        video = vae.decode(latents, **decode_kwargs)[0]
    if video.numel() == 0:
        return video.permute(0, 2, 3, 4, 1).to(torch.uint8)
    if (
        video.is_cuda
        and video.ndim == 5
        and video.shape[1] == 3
        and video.dtype in (torch.float16, torch.bfloat16)
        and len(MINIMAX_H3_PIXEL_MEAN) == 3
        and len(MINIMAX_H3_PIXEL_STD) == 3
    ):
        return apply_vae_pixel_denorm_to_uint8_nhwc(
            video, MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD
        )
    pixel_mean, pixel_std = _get_cached_pixel_norm(device)
    video = (video.float() * pixel_std + pixel_mean).clamp(0, 1)
    return (video.permute(0, 2, 3, 4, 1) * 255).round().to(torch.uint8)


def decode_audio(
    vae,
    offloader,
    device,
    rows: torch.Tensor,
    num_audio_latents: int,
) -> torch.Tensor:
    latents = unpack_audio_tokens(rows, num_audio_latents)
    latents_mean, latents_std = _get_cached_latent_norm(vae, device, (1, -1, 1))
    with offloader.context_if_requested("audio_vae"):
        audio = vae.decode(
            latents * latents_std + latents_mean,
            return_dict=False,
        )[0]
    return audio.float().permute(1, 0, 2)
