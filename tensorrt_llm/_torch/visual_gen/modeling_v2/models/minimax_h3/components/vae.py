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

import torch
from diffusers.models.attention_dispatch import dispatch_attention_fn

from tensorrt_llm.logger import logger

from ....catalog.gemm.gate_up_swiglu_quack import (
    gate_up_swiglu_quack_fp16,
    gate_up_swiglu_quack_fp16_available,
    gate_up_swiglu_quack_shape_ok,
    pack_interleaved_swiglu_for_quack,
)
from ..ops.vae import (
    h3_vae_qk_norm_rope,
    h3_vae_qkv_qk_rope,
    h3_vae_rmsnorm,
    h3_vae_scale_res_add,
    h3_vae_scale_res_rmsnorm,
    h3_vae_swiglu,
)
from ..ops.vae_fp8_conversion import prepare_fp8_decoder
from ..packing import (
    MINIMAX_H3_PIXEL_MEAN,
    MINIMAX_H3_PIXEL_STD,
    unpack_audio_tokens,
    unpatchify_video_tokens,
)
from .tiled_vae import TiledAutoencoderKLMiniMaxH3

_ROPE_CACHE_MAX_ENTRIES = 16
_SUPPORTED_VAE_CAPABILITIES = frozenset(((10, 3), (10, 7)))
_DEFAULT_VAE_GRAPH_MAX_SHAPES = 2
_VAE_FP8_TILE = (16, 1024, 8)
_VAE_FP8_QTILE_U1 = (32, 8, 8)
_VAE_FP8_QTILE_U4 = (64, 4, 8)


def _is_supported_fp8_vae_cuda(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device) in _SUPPORTED_VAE_CAPABILITIES
    )


def configure_u4_video_vae_pre_load(
    vae, device: torch.device, *, max_shapes: int | None = None
) -> bool:
    """Enable VAE decoder chunk CUDA graphs on SM103/SM107 before ``super().post_load_weights()``."""
    if vae is None or not _is_supported_fp8_vae_cuda(device):
        return False
    shapes = int(_DEFAULT_VAE_GRAPH_MAX_SHAPES if max_shapes is None else max_shapes)
    vae.decoder_graph_max_shapes = shapes
    logger.info(f"MiniMax-H3 FP8 U4 VAE decoder_graph_max_shapes={shapes}")
    return True


def configure_u4_video_vae_post_load(
    vae,
    device: torch.device,
    *,
    ulysses_size: int = 4,
    enable_fp8: bool = True,
) -> bool:
    """Convert Video VAE decoder transformer Linears to tiled FP8 on SM103/SM107 after weights load."""
    if not enable_fp8 or vae is None or not _is_supported_fp8_vae_cuda(device):
        return False
    if getattr(vae.decoder, "_h3_fp8_prepared", False):
        return True
    if getattr(vae.decoder, "_fused_vae_norms_installed", False):
        raise ValueError("FP8 VAE preparation requires the original separate Q/K/V modules")
    qtile = _VAE_FP8_QTILE_U4 if int(ulysses_size) >= 4 else _VAE_FP8_QTILE_U1
    prepare_fp8_decoder(vae.decoder, mlp_tile=_VAE_FP8_TILE, q_tile=qtile)
    vae.decoder._h3_fp8_prepared = True
    logger.info(f"MiniMax-H3 FP8 U4 Video VAE decoder converted to FP8 (ulysses={ulysses_size})")
    return True


class AudioDecodeGraph:
    """Bounded per-shape CUDA graph replay wrapper for Audio VAE decode (bitwise exact)."""

    def __init__(self, original, *, max_shapes: int = 2):
        self._original = original
        self._max_shapes = int(max_shapes)
        self._cache: dict[tuple, tuple[torch.Tensor, torch.cuda.CUDAGraph, torch.Tensor]] = {}

    def __call__(self, latent: torch.Tensor, *, return_dict: bool = True):
        if (
            return_dict is not False
            or not latent.is_cuda
            or torch.is_grad_enabled()
            or torch.cuda.is_current_stream_capturing()
        ):
            return self._original(latent, return_dict=return_dict)
        stream = torch.cuda.current_stream(latent.device)
        if stream.cuda_stream == 0:
            return self._original(latent, return_dict=return_dict)
        autocast_enabled = torch.is_autocast_enabled("cuda")
        autocast_dtype = torch.get_autocast_dtype("cuda") if autocast_enabled else None
        key = (
            tuple(latent.shape),
            latent.dtype,
            latent.device,
            stream.cuda_stream,
            autocast_enabled,
            autocast_dtype,
        )
        entry = self._cache.get(key)
        if entry is None:
            if len(self._cache) >= self._max_shapes:
                return self._original(latent, return_dict=return_dict)
            buf = latent.clone()
            self._original(buf, return_dict=False)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                (out,) = self._original(buf, return_dict=False)
            entry = (buf, graph, out)
            self._cache[key] = entry
        buf, graph, out = entry
        buf.copy_(latent)
        graph.replay()
        return (out.clone(),)


def install_audio_vae_cuda_graph(audio_vae, device: torch.device) -> bool:
    """Wrap ``audio_vae.decode`` with per-shape CUDA graph replay on SM103/SM107."""
    if audio_vae is None or not _is_supported_fp8_vae_cuda(device):
        return False
    if isinstance(getattr(audio_vae, "decode", None), AudioDecodeGraph):
        return True
    audio_vae.decode = AudioDecodeGraph(audio_vae.decode)
    logger.info("MiniMax-H3 FP8 Audio VAE CUDA graph replay enabled")
    return True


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
    ):
        if prev_ff_out is not None and prev_scale2 is not None:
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
        hidden_states, norm_hidden_states = h3_vae_scale_res_rmsnorm(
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


def _compute_vae_rope_2d(
    decoder,
    num_frames: int,
    height: int,
    width: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    grids = [
        2.0 * (torch.arange(0.5, size, dtype=torch.float32, device=device) / size) - 1.0
        for size in (num_frames, height, width)
    ]
    position_ids = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).flatten(0, 2)
    position_ids = position_ids.unsqueeze(0)
    suffix_ids = position_ids.new_zeros((1, decoder.num_register_tokens + 1, 3))
    position_ids = torch.cat([position_ids, suffix_ids], dim=1)
    cos_4d, sin_4d = decoder.rope(position_ids)
    return (
        cos_4d[0, :, 0, :].to(torch.float32).contiguous(),
        sin_4d[0, :, 0, :].to(torch.float32).contiguous(),
    )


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
    tile-batch sizes (e.g. ``B=16`` and ``B=12``). Under sleep or CPU offload, caching is bypassed
    so request-time GPU allocations are not retained in plain dictionaries.
    """
    if not getattr(decoder, "_cache_rope_tables", True):
        cos_2d, sin_2d = _compute_vae_rope_2d(decoder, num_frames, height, width, device)
        return (
            cos_2d.unsqueeze(0).expand(batch_size, -1, -1).contiguous(),
            sin_2d.unsqueeze(0).expand(batch_size, -1, -1).contiguous(),
        )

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
        cos_2d, sin_2d = _compute_vae_rope_2d(decoder, num_frames, height, width, device)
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

        defer = cross_block_fusion and (idx < num_blocks - 1)
        fused_blocks.append(MiniMaxH3FusedVideoTransformerBlock(block, defer_ff_residual=defer))

    decoder.transformer_blocks = torch.nn.ModuleList(fused_blocks)
    decoder._stock_decoder_forward = decoder.forward
    decoder._cached_rope_tables = {}
    decoder._cached_rope_tables_2d = {}
    decoder.forward = types.MethodType(_fused_decoder_forward, decoder)
    decoder._fused_vae_norms_installed = True
    logger.info(
        f"MiniMax-H3 Video VAE: installed packed QKV + Blackwell CuTe-DSL QKV+QK-Norm+RoPE "
        f"(available={h3_vae_qkv_qk_rope.available()}) + Triton R1_w4 Resid/RMSNorm "
        f"(cross_block_fusion={cross_block_fusion}) + cached contiguous 3D RoPE on {num_blocks} blocks."
    )
    return True


class MiniMaxH3FusedSwiGLU(torch.nn.Module):
    """Drop-in replacement for diffusers ``SwiGLU`` in Video VAE ViT decoder blocks.

    Supports two backends (selected internally by architecture and shape eligibility):
      - ``"quack"``: SM100 QuACK FP16 ``gemm_act(activation="swiglu", bias=...)`` with
        pre-interleaved ``[g0, u0, ...]`` weight and bias (eliminates the ``[M, 16384]``
        pre-activation HBM round-trip completely; ``tuned=False`` uses default 256x256 c2x1 clc1,
        which outperforms ``tuned=True`` by -121 ms/req on GB200).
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
        if backend not in ("quack", "triton"):
            raise ValueError(f"Unsupported fused SwiGLU backend: {backend!r}")
        self.backend = backend
        self.tuned = bool(tuned)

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
            if hidden_states.dtype != torch.float16:
                hidden_states = hidden_states.to(torch.float16)
            return gate_up_swiglu_quack_fp16(
                hidden_states, self.weight, self.bias, tuned=self.tuned
            )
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
    """Install fused Video VAE FFN SwiGLU (QuACK FP16 or Triton fallback) on decoder blocks."""
    if getattr(decoder, "_fused_vae_ffn_backend", None) is not None:
        return decoder._fused_vae_ffn_backend
    if not _is_eligible_for_fused_vae_ffn(decoder):
        return None

    if backend == "auto":
        selected = "quack" if gate_up_swiglu_quack_fp16_available() else "triton"
    elif backend == "quack":
        if not gate_up_swiglu_quack_fp16_available():
            raise RuntimeError("QuACK FP16 gemm_act is unavailable on this device.")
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
    cache_rope: bool = True,
    fp8_ulysses_size: int | None = None,
    fp8_tiling: bool = False,
) -> None:
    """Prepare the FP16 video decoder, install fused CuTe-DSL/Triton/QuACK kernels, and calibrate tile batches."""
    vae.decoder._cache_rope_tables = cache_rope
    for module in vae.decoder.modules():
        if isinstance(module, torch.nn.Linear):
            module.to(torch.float16)
    if fp8_ulysses_size is None:
        install_fused_vae_norms(vae.decoder, cross_block_fusion=True)
        install_fused_vae_ffn(vae.decoder, backend="auto", tuned=False)
    else:
        device = next(vae.decoder.parameters()).device
        configure_u4_video_vae_pre_load(vae, device)
        if not configure_u4_video_vae_post_load(vae, device, ulysses_size=fp8_ulysses_size):
            raise ValueError("The admitted FP8 scenario requires a resident SM103/SM107 VAE")
        if fp8_ulysses_size == 1 or fp8_tiling:
            vae.enable_tiling(
                tile_sample_min_height=288,
                tile_sample_min_width=272,
                tile_sample_min_overlap_height=32,
                tile_sample_min_overlap_width=32,
            )
    vae.calibrate_tile_decode_memory()


def _prepare_audio_vae_decoder(audio_vae) -> int:
    """Fold ``weight_norm`` hooks into static weights once after loading.

    Eliminates per-call ``weight_norm`` forward pre-hooks and kernel launches across
    the BigVGAN Conv1d/ConvTranspose1d stack while remaining bit-exact.
    """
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
    return removed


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
    pixel_mean = torch.tensor(MINIMAX_H3_PIXEL_MEAN, device=device).view(1, -1, 1, 1, 1)
    pixel_std = torch.tensor(MINIMAX_H3_PIXEL_STD, device=device).view(1, -1, 1, 1, 1)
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
    latents_mean = torch.tensor(
        vae.config.latents_mean,
        device=device,
    ).view(1, -1, 1)
    latents_std = torch.tensor(
        vae.config.latents_std,
        device=device,
    ).view(1, -1, 1)
    with offloader.context_if_requested("audio_vae"):
        audio = vae.decode(
            latents * latents_std + latents_mean,
            return_dict=False,
        )[0]
    return audio.float().permute(1, 0, 2)
