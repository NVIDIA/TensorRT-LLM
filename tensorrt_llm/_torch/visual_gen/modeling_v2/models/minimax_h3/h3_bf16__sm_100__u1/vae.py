# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM100 BF16 world_size=1 Video VAE target subclass and fused decoder helpers."""

from __future__ import annotations

import types

import torch
import torch.distributed as dist
from diffusers.models.attention_dispatch import dispatch_attention_fn

from tensorrt_llm.logger import logger

from ....catalog.gemm.gate_up_swiglu_quack import (
    gate_up_swiglu_quack_available,
    gate_up_swiglu_quack_fp16,
    gate_up_swiglu_quack_shape_ok,
    pack_interleaved_swiglu_for_quack,
)
from ..components.tiled_vae import TiledAutoencoderKLMiniMaxH3
from ..packing import MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD, unpatchify_video_tokens
from .kernels.vae_post_stitch_cute import (
    h3_vae_append_tokens_norm_triton,
    h3_vae_gather_latent_tiles_triton,
    h3_vae_norm_out_fp16_triton,
    h3_vae_stitch_2d_triton,
    h3_vae_stitch_temporal_clips_triton,
    h3_vae_unpatchify_stitch_2d_triton,
)
from .ops.vae import (
    h3_vae_attn,
    h3_vae_ffn_swiglu,
    h3_vae_gemm_res_add,
    h3_vae_gemm_res_norm,
    h3_vae_pixel_to_uint8,
    h3_vae_qk_norm_rope,
    h3_vae_qkv_qk_rope,
    h3_vae_rmsnorm,
    h3_vae_scale_res_add,
    h3_vae_scale_res_rmsnorm,
    h3_vae_swiglu,
)

_ROPE_CACHE_MAX_ENTRIES = 16


class H3Bf16Sm100U1TiledVAE(TiledAutoencoderKLMiniMaxH3):
    """Tiled Video VAE subclass with always-on CUDA Triton tile/clip stitching."""

    def _stitch_tiles(
        self,
        tiles: list[list[torch.Tensor]],
        height_overlaps: list[int],
        width_overlaps: list[int],
    ) -> torch.Tensor:
        if tiles and tiles[0] and tiles[0][0].is_cuda and tiles[0][0].ndim == 5:
            n_rows = len(tiles)
            n_cols = len(tiles[0])
            ref_shape = tuple(tiles[0][0].shape)
            if all(
                len(row) == n_cols and all(tuple(tile.shape) == ref_shape for tile in row)
                for row in tiles
            ):
                flat = [tile for row in tiles for tile in row]
                tiles_5d = torch.cat(flat, dim=0)
                return h3_vae_stitch_2d_triton(
                    tiles_5d,
                    n_rows,
                    n_cols,
                    height_overlaps,
                    width_overlaps,
                    batch_size=ref_shape[0],
                    blend_mode="arange_div",
                )
        return super()._stitch_tiles(tiles, height_overlaps, width_overlaps)

    def _decode_clip(self, z: torch.Tensor) -> torch.Tensor:
        if not self.use_tiling:
            return super()._decode_clip(z)
        tiles, columns, y_overlaps, x_overlaps = self._tile_geometry(z)
        group = self.tile_parallel_group
        world_size = 1 if group is None else dist.get_world_size(group)
        if world_size == 1 or len(tiles) < world_size:
            if (
                z.is_cuda
                and z.shape[0] == 1
                and len(tiles) > 0
                and len(tiles) % columns == 0
                and hasattr(self.decoder, "_forward_to_proj_out")
                and not (torch.is_grad_enabled() and self.decoder.gradient_checkpointing)
            ):
                y0, h0, x0, w0 = tiles[0]
                if all(h == h0 and w == w0 for _, h, _, w in tiles):
                    sample_tile = z[..., y0 : y0 + h0, x0 : x0 + w0]
                    if self._tiles_per_decoder_call(sample_tile, len(tiles)) >= len(tiles):
                        chunk = h3_vae_gather_latent_tiles_triton(z, tiles)
                        proj_out, _, f_lat, h_lat, w_lat = self.decoder._forward_to_proj_out(
                            self.post_quant_conv(chunk)
                        )
                        return h3_vae_unpatchify_stitch_2d_triton(
                            proj_out,
                            len(tiles) // columns,
                            columns,
                            f_lat,
                            h_lat,
                            w_lat,
                            self.decoder.out_channels,
                            self.decoder.patch_size_t,
                            self.decoder.patch_size,
                            self.decoder.patch_size,
                            y_overlaps,
                            x_overlaps,
                            batch_size=1,
                            blend_mode="arange_div",
                        )
            decoded = self._decode_tiles_batched(z, tiles)
        else:
            decoded = self._decode_tiles_distributed(z, tiles, group)
        rows = [decoded[idx : idx + columns] for idx in range(0, len(tiles), columns)]
        return self._stitch_tiles(rows, y_overlaps, x_overlaps)

    def _decode(self, z: torch.Tensor) -> torch.Tensor:
        if not z.is_cuda or self.config.token_drop <= 0:
            return super()._decode(z)

        tokens_chunk_size = self.tokens_chunk_size
        token_drop = self.config.token_drop
        temporal_ratio = self.temporal_compression_ratio
        chunk_num_frames = tokens_chunk_size * temporal_ratio

        num_tokens = z.shape[2] + token_drop
        pad_tokens = (-num_tokens) % tokens_chunk_size
        num_chunks = (num_tokens + pad_tokens) // tokens_chunk_size - 1
        if num_chunks < 2:
            return super()._decode(z)
        if pad_tokens > 0:
            z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)

        clips = [
            self._decode_clip(
                z[
                    :,
                    :,
                    idx * tokens_chunk_size : idx * tokens_chunk_size
                    + tokens_chunk_size
                    + self.token_overlap,
                ]
            )
            for idx in range(num_chunks)
        ]

        pad_frames = 0
        if pad_tokens > 0:
            intra_tail = self.config.clip_length % temporal_ratio
            num_tokens_before_pad = z.shape[2] - pad_tokens
            pad_frames = sum(
                intra_tail
                if intra_tail and (num_tokens_before_pad + offset) % tokens_chunk_size == 0
                else temporal_ratio
                for offset in range(pad_tokens)
            )

        if clips[0].is_cuda and clips[0].dtype == torch.float16:
            return h3_vae_stitch_temporal_clips_triton(
                clips,
                chunk_num_frames=chunk_num_frames,
                frame_pre_padding=self.frame_pre_padding,
                frame_overlap=self.frame_overlap,
                pad_frames=pad_frames,
                blend_mode="arange_div",
            )

        decoded_chunks = []
        overlap = None
        for clip in clips:
            for half_idx in range(2):
                frame_start = half_idx * chunk_num_frames
                chunk = clip[:, :, frame_start : frame_start + chunk_num_frames]
                chunk = chunk[:, :, self.frame_pre_padding :]
                if half_idx == 0:
                    if overlap is not None:
                        chunk = self._blend(overlap, chunk, self.frame_overlap, dim=-3)
                    decoded_chunks.append(chunk)
                else:
                    overlap = chunk
        if overlap is not None:
            decoded_chunks.append(overlap)
        dec = torch.cat(decoded_chunks, dim=2)
        if pad_frames > 0:
            dec = dec[:, :, :-pad_frames]
        return dec


class H3Bf16Sm100U1VideoAttnProcessor:
    """Fused attention processor: SM100 CuTe QKV+QK-Norm+RoPE and BSHD D=64 attention."""

    def __init__(
        self,
        attention_backend=None,
        parallel_config=None,
        attn=None,
        *,
        defer_to_out: bool = False,
    ) -> None:
        self._attention_backend = attention_backend
        self._parallel_config = parallel_config
        self._defer_to_out = bool(defer_to_out)
        self._use_qkv_cute = (
            h3_vae_qkv_qk_rope.supports_module(attn)
            if attn is not None
            else h3_vae_qkv_qk_rope.available()
        )
        self._use_vae_attn_cute = (
            attention_backend is None and parallel_config is None and h3_vae_attn.available()
        )

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if hidden_states.dtype != torch.float16:
            hidden_states = hidden_states.to(torch.float16)

        if attn.to_qkv.bias is not None and h3_vae_qkv_qk_rope.can_use(
            enabled=self._use_qkv_cute,
            weight_device=attn.to_qkv.weight.device,
            hidden_states=hidden_states,
            rotary_emb=rotary_emb,
            weight=attn.to_qkv.weight,
            bias=attn.to_qkv.bias,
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
            self._use_vae_attn_cute
            and query.is_cuda
            and key.device == query.device
            and value.device == query.device
            and query.dtype in (torch.float16, torch.bfloat16)
            and key.dtype == query.dtype
            and value.dtype == query.dtype
            and not (torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value)))
        ):
            hidden_states = h3_vae_attn(query, key, value)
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
        if self._defer_to_out:
            return hidden_states
        return attn.to_out[0](hidden_states)


class H3Bf16Sm100U1VideoTransformerBlock(torch.nn.Module):
    """Fused wrapper around MiniMaxH3VideoTransformerBlock preserving its parameter hierarchy."""

    def __init__(
        self,
        block: torch.nn.Module,
        *,
        defer_ff_residual: bool = False,
        use_fused_to_out: bool = False,
        use_fused_down_proj: bool = False,
        fuse_down_next_norm1: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = block.norm1
        self.attn = block.attn
        self.scale1 = block.scale1
        self.norm2 = block.norm2
        self.ff = block.ff
        self.scale2 = block.scale2
        self._defer_ff_residual = bool(defer_ff_residual)
        self._use_fused_to_out = bool(use_fused_to_out)
        self._use_fused_down_proj = bool(use_fused_down_proj)
        self._fuse_down_next_norm1 = bool(fuse_down_next_norm1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        prev_ff_out: torch.Tensor | None = None,
        prev_scale2: torch.Tensor | None = None,
        pre_norm1: torch.Tensor | None = None,
        next_norm1_weight: torch.Tensor | None = None,
        next_norm1_eps: float = 1e-5,
    ):
        if pre_norm1 is not None:
            norm_hidden_states = pre_norm1
        elif prev_ff_out is not None and prev_scale2 is not None:
            hidden_states, norm_hidden_states = h3_vae_scale_res_rmsnorm(
                hidden_states,
                prev_ff_out,
                prev_scale2,
                self.norm1.weight,
                self.norm1.eps,
            )
        else:
            norm_hidden_states = h3_vae_rmsnorm(hidden_states, self.norm1.weight, self.norm1.eps)

        attn_out = self.attn(norm_hidden_states, rotary_emb)
        if self._use_fused_to_out:
            if attn_out.dtype != torch.float16:
                attn_out = attn_out.to(torch.float16)
            to_out = self.attn.to_out[0]
            hidden_states, norm_hidden_states = h3_vae_gemm_res_norm(
                attn_out,
                to_out.weight,
                to_out.bias,
                hidden_states,
                self.scale1,
                self.norm2.weight,
                float(self.norm2.eps),
            )
        else:
            hidden_states, norm_hidden_states = h3_vae_scale_res_rmsnorm(
                hidden_states,
                attn_out,
                self.scale1,
                self.norm2.weight,
                self.norm2.eps,
            )

        if self._use_fused_down_proj and not torch.is_grad_enabled():
            ff_mid = self.ff.net[0](norm_hidden_states)
            if ff_mid.dtype != torch.float16:
                ff_mid = ff_mid.to(torch.float16)
            down = self.ff.net[2]
            if self._fuse_down_next_norm1 and next_norm1_weight is not None:
                return h3_vae_gemm_res_norm(
                    ff_mid,
                    down.weight,
                    down.bias,
                    hidden_states,
                    self.scale2,
                    next_norm1_weight,
                    float(next_norm1_eps),
                )
            return h3_vae_gemm_res_add(
                ff_mid,
                down.weight,
                down.bias,
                hidden_states,
                self.scale2,
            )

        ff_out = self.ff(norm_hidden_states)
        if self._fuse_down_next_norm1 and next_norm1_weight is not None:
            return h3_vae_scale_res_rmsnorm(
                hidden_states,
                ff_out,
                self.scale2,
                next_norm1_weight,
                float(next_norm1_eps),
            )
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


def _fused_decoder_forward_to_proj_out(
    self, hidden_states: torch.Tensor
) -> tuple[torch.Tensor, int, int, int, int]:
    """Run MiniMaxH3VideoViTDecoder3d up through ``proj_out`` (pre-unpatchify) with fused kernels."""
    batch_size, num_channels, num_frames, height, width = hidden_states.shape

    hidden_states = hidden_states.permute(0, 2, 3, 4, 1).reshape(
        batch_size, num_frames * height * width, num_channels
    )
    hidden_states = self.proj_in(hidden_states)
    num_patches = hidden_states.shape[1]

    blocks = self.transformer_blocks
    num_blocks = len(blocks)
    use_post_fused = hidden_states.is_cuda and num_blocks > 0

    pre_norm1 = None
    if use_post_fused:
        first_orig = getattr(blocks[0], "_orig_mod", blocks[0])
        hidden_states, pre_norm1 = h3_vae_append_tokens_norm_triton(
            hidden_states,
            self.register_tokens,
            first_orig.norm1.weight,
            float(first_orig.norm1.eps),
        )
    else:
        register_tokens = self.register_tokens.expand(batch_size, -1, -1)
        cls_token = torch.zeros_like(hidden_states[:, :1, :])
        hidden_states = torch.cat([hidden_states, register_tokens, cls_token], dim=1)

    rotary_emb = _get_cached_vae_rope(
        self, batch_size, num_frames, height, width, hidden_states.device
    )

    prev_ff = None
    prev_scale2 = None
    for idx, block in enumerate(blocks):
        orig = getattr(block, "_orig_mod", block)
        if getattr(orig, "_fuse_down_next_norm1", False) and idx + 1 < num_blocks:
            next_orig = getattr(blocks[idx + 1], "_orig_mod", blocks[idx + 1])
            if pre_norm1 is not None:
                hidden_states, pre_norm1 = block(
                    hidden_states,
                    rotary_emb,
                    pre_norm1=pre_norm1,
                    next_norm1_weight=next_orig.norm1.weight,
                    next_norm1_eps=float(next_orig.norm1.eps),
                )
            elif prev_ff is not None:
                hidden_states, pre_norm1 = block(
                    hidden_states,
                    rotary_emb,
                    prev_ff,
                    prev_scale2,
                    next_norm1_weight=next_orig.norm1.weight,
                    next_norm1_eps=float(next_orig.norm1.eps),
                )
                prev_ff = None
                prev_scale2 = None
            else:
                hidden_states, pre_norm1 = block(
                    hidden_states,
                    rotary_emb,
                    next_norm1_weight=next_orig.norm1.weight,
                    next_norm1_eps=float(next_orig.norm1.eps),
                )
        elif getattr(orig, "_defer_ff_residual", False):
            if pre_norm1 is not None:
                hidden_states, prev_ff = block(hidden_states, rotary_emb, pre_norm1=pre_norm1)
                pre_norm1 = None
            elif prev_ff is None:
                hidden_states, prev_ff = block(hidden_states, rotary_emb)
            else:
                hidden_states, prev_ff = block(hidden_states, rotary_emb, prev_ff, prev_scale2)
            prev_scale2 = orig.scale2
        elif pre_norm1 is not None:
            hidden_states = block(hidden_states, rotary_emb, pre_norm1=pre_norm1)
            pre_norm1 = None
        else:
            if prev_ff is None:
                hidden_states = block(hidden_states, rotary_emb)
            else:
                hidden_states = block(hidden_states, rotary_emb, prev_ff, prev_scale2)
                prev_ff = None
                prev_scale2 = None

    if use_post_fused:
        hidden_states = h3_vae_norm_out_fp16_triton(
            hidden_states,
            getattr(self.norm_out, "weight", None),
            getattr(self.norm_out, "bias", None),
            float(self.norm_out.eps),
            num_patches=num_patches,
            is_rmsnorm=isinstance(self.norm_out, torch.nn.RMSNorm),
        )
        proj_out = self.proj_out(hidden_states)
    else:
        hidden_states = self.norm_out(hidden_states)
        proj_out = self.proj_out(hidden_states)[:, :num_patches, :]
    return proj_out, batch_size, num_frames, height, width


def _fused_decoder_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """MiniMaxH3VideoViTDecoder3d forward with cached 3D RoPE and full cross-block fusion."""
    if torch.is_grad_enabled() and self.gradient_checkpointing:
        return self._stock_decoder_forward(hidden_states)

    hidden_states, batch_size, num_frames, height, width = _fused_decoder_forward_to_proj_out(
        self, hidden_states
    )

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


def _block_supports_fused_to_out(block: torch.nn.Module) -> bool:
    to_out_list = getattr(block.attn, "to_out", None)
    if to_out_list is None or len(to_out_list) == 0:
        return False
    to_out = to_out_list[0]
    if not isinstance(to_out, torch.nn.Linear):
        return False
    if to_out.weight.dtype != torch.float16:
        return False
    if to_out.bias is not None and to_out.bias.dtype not in (torch.float16, torch.float32):
        return False
    return h3_vae_gemm_res_norm.available() and h3_vae_gemm_res_norm.to_out_shape_ok(
        to_out.in_features, to_out.out_features
    )


def _block_supports_fused_down_proj(block: torch.nn.Module) -> bool:
    ff = getattr(block, "ff", None)
    net = getattr(ff, "net", None)
    if net is None or len(net) != 3:
        return False
    drop = net[1]
    if not isinstance(drop, torch.nn.Dropout) or float(drop.p) != 0.0:
        return False
    down = net[2]
    if not isinstance(down, torch.nn.Linear):
        return False
    if down.weight.dtype != torch.float16:
        return False
    if down.bias is not None and down.bias.dtype not in (torch.float16, torch.float32):
        return False
    return h3_vae_gemm_res_norm.available() and h3_vae_gemm_res_norm.down_proj_shape_ok(
        down.in_features, down.out_features
    )


def install_u1_vae_norms(decoder, *, cross_block_fusion: bool = True) -> bool:
    """Install packed QKV, SM100 CuTe QKV/Attn/Proj+Res+Norm, and cached 3D RoPE."""
    if getattr(decoder, "_fused_vae_norms_installed", False):
        return True
    if not _is_eligible_for_fused_vae_norms(decoder):
        return False

    blocks = decoder.transformer_blocks
    num_blocks = len(blocks)
    fused_blocks = []
    fused_to_out_count = 0
    fused_down_count = 0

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

        use_fused_to_out = _block_supports_fused_to_out(block)
        use_fused_down_proj = _block_supports_fused_down_proj(block)
        fuse_down_next_norm1 = bool(
            cross_block_fusion and use_fused_down_proj and (idx < num_blocks - 1)
        )
        defer = bool(cross_block_fusion and not use_fused_down_proj and (idx < num_blocks - 1))
        if use_fused_to_out:
            fused_to_out_count += 1
        if use_fused_down_proj:
            fused_down_count += 1

        old_proc = attn.processor
        attn.processor = H3Bf16Sm100U1VideoAttnProcessor(
            attention_backend=getattr(old_proc, "_attention_backend", None),
            parallel_config=getattr(old_proc, "_parallel_config", None),
            attn=attn,
            defer_to_out=use_fused_to_out,
        )

        fused_blocks.append(
            H3Bf16Sm100U1VideoTransformerBlock(
                block,
                defer_ff_residual=defer,
                use_fused_to_out=use_fused_to_out,
                use_fused_down_proj=use_fused_down_proj,
                fuse_down_next_norm1=fuse_down_next_norm1,
            )
        )

    decoder.transformer_blocks = torch.nn.ModuleList(fused_blocks)
    decoder._stock_decoder_forward = decoder.forward
    decoder._cached_rope_tables = {}
    decoder._cached_rope_tables_2d = {}
    decoder._forward_to_proj_out = types.MethodType(_fused_decoder_forward_to_proj_out, decoder)
    decoder.forward = types.MethodType(_fused_decoder_forward, decoder)
    decoder._fused_vae_norms_installed = True
    logger.info(
        f"MiniMax-H3 SM100 u1 Video VAE: installed fused decoder "
        f"(qkv_cute={h3_vae_qkv_qk_rope.available()}, attn_cute={h3_vae_attn.available()}, "
        f"fused_to_out={fused_to_out_count}/{num_blocks}, "
        f"fused_down_proj={fused_down_count}/{num_blocks}, "
        f"cross_block_fusion={cross_block_fusion}) on {num_blocks} blocks."
    )
    return True


class H3Bf16Sm100U1FusedSwiGLU(torch.nn.Module):
    """Drop-in replacement for diffusers ``SwiGLU`` in Video VAE ViT decoder blocks."""

    def __init__(
        self,
        proj: torch.nn.Linear,
        *,
        backend: str = "cute",
        tuned: bool = False,
    ) -> None:
        super().__init__()
        if backend not in ("cute", "quack", "triton"):
            raise ValueError(f"Unsupported fused SwiGLU backend: {backend!r}")
        self.backend = backend
        self.tuned = bool(tuned)

        if backend == "cute":
            self.weight = torch.nn.Parameter(proj.weight.data.contiguous(), requires_grad=False)
            if proj.bias is not None:
                self.bias = torch.nn.Parameter(proj.bias.data.contiguous(), requires_grad=False)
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
            return h3_vae_ffn_swiglu(
                hidden_states,
                self.weight,
                self.bias,
                gate_first=False,
            )
        if self.backend == "quack":
            if hidden_states.dtype != torch.float16:
                hidden_states = hidden_states.to(torch.float16)
            return gate_up_swiglu_quack_fp16(
                hidden_states, self.weight, self.bias, tuned=self.tuned
            )
        proj_out = self.proj(hidden_states)
        if proj_out.dtype != torch.float16:
            proj_out = proj_out.to(torch.float16)
        return h3_vae_swiglu(proj_out)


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
    return h3_vae_ffn_swiglu.shape_ok(
        tuple(proj.weight.shape), hidden_size
    ) or gate_up_swiglu_quack_shape_ok(hidden_size, intermediate_size)


def install_u1_vae_ffn(
    decoder,
    *,
    backend: str = "auto",
    tuned: bool = False,
) -> str | None:
    """Install fused Video VAE FFN SwiGLU (SM100 CuTe FP16 default, QuACK, or Triton fallback)."""
    if getattr(decoder, "_fused_vae_ffn_backend", None) is not None:
        return decoder._fused_vae_ffn_backend
    if not _is_eligible_for_fused_vae_ffn(decoder):
        return None

    blocks = decoder.transformer_blocks
    first_orig = getattr(blocks[0], "_orig_mod", blocks[0])
    first_proj = first_orig.ff.net[0].proj
    cute_ok = h3_vae_ffn_swiglu.available() and h3_vae_ffn_swiglu.shape_ok(
        tuple(first_proj.weight.shape), first_proj.in_features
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
            raise RuntimeError("CuTe-DSL FP16 Video VAE FFN SwiGLU is unavailable on this device.")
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

    for block in blocks:
        orig = getattr(block, "_orig_mod", block)
        proj = orig.ff.net[0].proj
        orig.ff.net[0] = H3Bf16Sm100U1FusedSwiGLU(proj, backend=selected, tuned=tuned)

    decoder._fused_vae_ffn_backend = selected
    logger.info(
        f"MiniMax-H3 SM100 u1 Video VAE: installed fused FFN SwiGLU backend={selected} "
        f"(tuned={tuned}) on {len(blocks)} blocks."
    )
    return selected


def prepare_u1_vae_decoder(vae: TiledAutoencoderKLMiniMaxH3) -> None:
    """Prepare the FP16 video decoder, install fused SM100 kernels, and calibrate tile memory."""
    for module in vae.decoder.modules():
        if isinstance(module, torch.nn.Linear):
            module.to(torch.float16)
    install_u1_vae_norms(vae.decoder, cross_block_fusion=True)
    install_u1_vae_ffn(vae.decoder, backend="auto", tuned=False)
    vae.calibrate_tile_decode_memory()


def decode_u1_video(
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
    latents_mean = torch.tensor(
        vae.config.latents_mean,
        device=device,
    ).view(1, -1, 1, 1, 1)
    latents_std = torch.tensor(
        vae.config.latents_std,
        device=device,
    ).view(1, -1, 1, 1, 1)
    latents = latents * latents_std + latents_mean
    with (
        offloader.context_if_requested("vae"),
        torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ),
    ):
        video = vae.decode(latents, return_dict=False)[0]
    if video.is_cuda and video.ndim == 5 and video.shape[1] == 3:
        return h3_vae_pixel_to_uint8(video, MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD)
    pixel_mean = torch.tensor(MINIMAX_H3_PIXEL_MEAN, device=device).view(1, -1, 1, 1, 1)
    pixel_std = torch.tensor(MINIMAX_H3_PIXEL_STD, device=device).view(1, -1, 1, 1, 1)
    video = (video.float() * pixel_std + pixel_mean).clamp(0, 1)
    return (video.permute(0, 2, 3, 4, 1) * 255).round().to(torch.uint8)


__all__ = [
    "H3Bf16Sm100U1FusedSwiGLU",
    "H3Bf16Sm100U1TiledVAE",
    "H3Bf16Sm100U1VideoAttnProcessor",
    "H3Bf16Sm100U1VideoTransformerBlock",
    "decode_u1_video",
    "install_u1_vae_ffn",
    "install_u1_vae_norms",
    "prepare_u1_vae_decoder",
]
