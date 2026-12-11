# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""27-layer SigLIP2-like vision tower and RMSNorm/MLP patch merger for Hy4-Flash.

Implements :class:`Hy4FlashVisionTower` for ``hy4_flash_fp8__sm_103__unified`` matching
HuggingFace PR #50903 ``HYV4VLVisionModel`` (``transformers.models.hy_v4_vl.modeling_hy_v4_vl``):

- Patch embedding via target-local :func:`vit_patch_embed`: ``Conv2d(3 -> 1152, k=16, s=16, bias)``
  plus learned 128x128 spatial positional embeddings (row-0 CLS skipped from ``[16385, 1152]``,
  interpolated in FP32 via bilinear ``scale_factor=((h + 0.1) / 128, (w + 0.1) / 128)``; NO 2D RoPE).
- 27 pre-norm transformer blocks (``hidden_size=1152``, ``num_attention_heads=16``, ``head_dim=72``,
  ``intermediate_size=4304``, exact ``GELU``, ``eps=1e-5``):
  - LayerNorm via target-local :func:`flashinfer_layernorm` (guarded for ``M > 0``).
  - Fused QKV, output projection, and MLP linear projections via catalog :func:`cublas_mm` with
    fused BF16 biases.
  - Per-frame bidirectional variable-length self-attention via catalog :func:`thop_attention`
    (encoder-only no-KV-cache mode, ``mask_type=0``, ``num_heads=num_kv_heads=16``, ``head_size=72``).
- 2x2 spatial patch merger via target-local :func:`vit_patch_merger`: pre-RMSNorm
  (``vit.perceive.norm.weight`` / HF ``before_rms``, ``eps=1e-5``), ``Conv2d(1152 -> 4608, k=2, s=2)``,
  exact ``GELU``, ``Conv2d(4608 -> 3072, k=1)``, and per-row ``image_newline`` (``[3072]``) append
  along width, emitting ``T * (H // 2) * (W // 2 + 1)`` visual tokens per item.

Every rank holds the full BF16 tower (~0.93 GB) and runs it eagerly outside CUDA graphs,
splitting large batches/videos along whole-frame boundaries at ``VISION_CALL_MAX_PATCHES = 32768``.
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm.inputs.multimodal import get_multimodal_item_metadata

from ..input_processor import num_frame_tokens
from .ops.norm.flashinfer_layernorm import flashinfer_layernorm
from .ops.vision.vit_patch_embed import HIDDEN_SIZE as VIT_HIDDEN_SIZE
from .ops.vision.vit_patch_embed import NUM_CHANNELS as VIT_NUM_CHANNELS
from .ops.vision.vit_patch_embed import PATCH_SIZE as VIT_PATCH_SIZE
from .ops.vision.vit_patch_embed import vit_patch_embed
from .ops.vision.vit_patch_merger import CKPT_OUT_HIDDEN_SIZE as VIT_OUT_HIDDEN_SIZE
from .ops.vision.vit_patch_merger import CKPT_RMS_NORM_EPS as VIT_RMS_NORM_EPS
from .ops.vision.vit_patch_merger import CKPT_SPATIAL_MERGE_SIZE as VIT_SPATIAL_MERGE_SIZE
from .ops.vision.vit_patch_merger import vit_patch_merger

__all__ = [
    "DEVICE_PATHS",
    "MEDIA_KEYS",
    "VISION_CALL_MAX_PATCHES",
    "VIT_CHECKPOINT_PREFIX",
    "WARM_UP_GRIDS",
    "Hy4FlashVisionTower",
    "encode_multimodal_params",
    "load_vit_state_dict_from_checkpoint",
    "multimodal_embeds",
    "validate_multimodal_request_data",
]

#: Checkpoint tensor prefix for all 441 vision tower weights.
VIT_CHECKPOINT_PREFIX = "vit."

#: Certified max patch rows per single vision tower call (matches ``thop_attention``,
#: ``flashinfer_layernorm``, ``vit_patch_embed``, ``vit_patch_merger``, and ``cublas_mm``).
VISION_CALL_MAX_PATCHES = 32768

#: Tiny zero-pixel grids run during ``warm_up()`` to pre-compile JIT kernels before serving.
WARM_UP_GRIDS: Tuple[Tuple[Tuple[int, int, int], ...], ...] = (
    ((1, 4, 4),),
    ((1, 2, 2),),
)

#: ``mask_type=0``: bidirectional padding attention within each frame segment.
_VISION_MASK_PADDING = 0

#: Constant kwargs for ``thop_attention`` in encoder-only (no-KV-cache, packed-QKV) mode.
#: ``update_kv_cache=True`` is required by the op even when all KV pool pointers are ``None``.
_VISION_CALL_CONSTANTS: Dict[str, Any] = dict(
    k=None,
    v=None,
    output_sf=None,
    kv_cache_block_offsets=None,
    host_kv_cache_pool_pointers=None,
    host_kv_cache_pool_mapping=None,
    tokens_per_block=None,
    use_paged_context_fmha=False,
    is_fused_qkv=True,
    update_kv_cache=True,
    predicted_tokens_per_seq=1,
    local_layer_idx=0,
    max_context_q_len_override=None,
    cache_indirection=None,
    kv_scale_orig_quant=None,
    kv_scale_quant_orig=None,
    out_scale=None,
    quant_mode=0,
    beam_width=1,
    mask_type=_VISION_MASK_PADDING,
    q_scaling=1.0,
    # Hy4-Flash ViT applies NO 2D RoPE (learned 128x128 pos_embed only).
    position_embedding_type=0,
    rotary_inv_freq=None,
    rotary_cos_sin=None,
    rope_dim=0,
    rope_base=10000.0,
    rope_scale_type=0,
    rope_scale=1.0,
    rope_short_m_scale=1.0,
    rope_long_m_scale=1.0,
    rope_max_positions=1024,
    rope_original_max_positions=1024,
    attention_input_type=0,
    is_mla_enable=False,
    chunked_prefill_buffer_batch_size=1,
    attention_sinks=None,
    block_ids_per_seq=None,
    latent_cache=None,
    q_pe=None,
    q_lora_rank=None,
    kv_lora_rank=None,
    qk_nope_head_dim=None,
    qk_rope_head_dim=None,
    v_head_dim=None,
    rope_append=None,
    attention_chunk_size=None,
    softmax_stats_tensor=None,
    is_spec_decoding_enabled=False,
    use_spec_decoding=False,
    is_spec_dec_tree=False,
    spec_decoding_generation_lengths=None,
    spec_decoding_position_offsets=None,
    spec_decoding_packed_mask=None,
    spec_decoding_bl_tree_mask_offset=None,
    spec_decoding_bl_tree_mask=None,
    spec_bl_tree_first_sparse_mask_offset_kv=None,
    sparse_kv_indices=None,
    sparse_kv_offsets=None,
    sparse_attn_indices=None,
    sparse_attn_offsets=None,
    sparse_attn_indices_block_size=0,
    mrope_rotary_cos_sin=None,
    mrope_position_deltas=None,
    helix_position_offsets=None,
    helix_is_inactive_rank=None,
    is_cross=False,
    cross_kv=None,
    relative_attention_bias=None,
    relative_attention_max_distance=0,
    kv_norm_weight=None,
    kv_norm_eps=1e-6,
    skip_correction_threshold=0.0,
)

#: Per modality: ``multimodal_data`` keys of flat patch rows and host ``(t, h, w)`` grids.
MEDIA_KEYS: Dict[str, Tuple[str, str]] = {
    "image": ("pixel_values", "image_grid_thw"),
    "video": ("pixel_values_videos", "video_grid_thw"),
}

#: ``multimodal_data`` tensor paths copied to device; grids remain on host for sync-free reads.
DEVICE_PATHS: Tuple[str, ...] = (
    "image.pixel_values",
    "video.pixel_values_videos",
    "mrope_config.mrope_position_ids",
    "mrope_config.mrope_position_deltas",
)

#: 3D MRoPE axis count (T, H, W).
_POSITION_AXES = 3

#: Request-local cache key for chunked-prefill tower outputs across chunks of one request.
_TOWER_ROWS_KEY = "hyv4_flash_tower_rows"


class _VisionBlockViews(NamedTuple):
    """Pre-transposed ``.t()`` GEMM views and LayerNorm weights for one ViT block."""

    n1_w: torch.Tensor
    n1_b: torch.Tensor
    qkv_w_t: torch.Tensor
    qkv_b: torch.Tensor
    o_w_t: torch.Tensor
    o_b: torch.Tensor
    n2_w: torch.Tensor
    n2_b: torch.Tensor
    fc1_w_t: torch.Tensor
    fc1_b: torch.Tensor
    fc2_w_t: torch.Tensor
    fc2_b: torch.Tensor


def _safe_layernorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Call ``flashinfer_layernorm`` with an explicit ``M > 0`` guard.

    FlashInfer's CuTe DSL ``LayerNormKernel`` launches ``grid=[M, 1, 1]`` and raises
    ``CUDA_LAUNCH_INVALID_CONFIG`` on 0-row inputs.
    """
    if x.shape[0] == 0:
        return x.new_empty(x.shape)
    return flashinfer_layernorm(x, weight, bias, eps)


def _normalize_grids(
    grid_thw: Union[Sequence[Sequence[int]], torch.Tensor],
    *,
    spatial_merge_size: int,
) -> List[Tuple[int, int, int]]:
    """Validate and convert ``grid_thw`` to host ``[(t, h, w), ...]`` tuples."""
    raw = grid_thw.tolist() if isinstance(grid_thw, torch.Tensor) else grid_thw
    grids: List[Tuple[int, int, int]] = []
    for row in raw:
        if len(row) != 3:
            raise ValueError(f"Each grid_thw entry must have 3 elements (t, h, w), got {row!r}")
        t, h, w = int(row[0]), int(row[1]), int(row[2])
        if t <= 0 or h <= 0 or w <= 0:
            raise ValueError(f"grid_thw dims must be positive, got {(t, h, w)}")
        if h % spatial_merge_size != 0 or w % spatial_merge_size != 0:
            raise ValueError(
                f"grid_thw spatial dims (h={h}, w={w}) must be divisible by "
                f"spatial_merge_size={spatial_merge_size}"
            )
        grids.append((t, h, w))
    return grids


def _frame_calls(
    grids: Sequence[Tuple[int, int, int]],
    max_rows: int,
) -> List[List[Tuple[int, int, int]]]:
    """Split ``grids`` along whole-frame boundaries so each call has ``<= max_rows`` patches."""
    if not grids:
        return []
    calls: List[List[Tuple[int, int, int]]] = [[]]
    room = max_rows
    for frames, height, width in grids:
        rows_per_frame = height * width
        if rows_per_frame > max_rows:
            raise ValueError(
                f"Single frame {height}x{width}={rows_per_frame} patches exceeds "
                f"VISION_CALL_MAX_PATCHES={max_rows}"
            )
        remaining = frames
        while remaining > 0:
            take = min(remaining, room // rows_per_frame)
            if take == 0:
                calls.append([])
                room = max_rows
                continue
            calls[-1].append((take, height, width))
            room -= take * rows_per_frame
            remaining -= take
    return calls


class _Hy4FlashVisionBlockParams(nn.Module):
    """Parameter container for one Hy4-Flash ViT transformer block (fused QKV + MLP)."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        self.input_layernorm_weight = nn.Parameter(
            torch.empty(hidden_size, dtype=dtype, device=device), requires_grad=False
        )
        self.input_layernorm_bias = nn.Parameter(
            torch.empty(hidden_size, dtype=dtype, device=device), requires_grad=False
        )
        self.qkv_weight = nn.Parameter(
            torch.empty(3 * hidden_size, hidden_size, dtype=dtype, device=device),
            requires_grad=False,
        )
        self.qkv_bias = nn.Parameter(
            torch.empty(3 * hidden_size, dtype=dtype, device=device), requires_grad=False
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(hidden_size, hidden_size, dtype=dtype, device=device), requires_grad=False
        )
        self.o_proj_bias = nn.Parameter(
            torch.empty(hidden_size, dtype=dtype, device=device), requires_grad=False
        )
        self.post_attention_layernorm_weight = nn.Parameter(
            torch.empty(hidden_size, dtype=dtype, device=device), requires_grad=False
        )
        self.post_attention_layernorm_bias = nn.Parameter(
            torch.empty(hidden_size, dtype=dtype, device=device), requires_grad=False
        )
        self.fc1_weight = nn.Parameter(
            torch.empty(intermediate_size, hidden_size, dtype=dtype, device=device),
            requires_grad=False,
        )
        self.fc1_bias = nn.Parameter(
            torch.empty(intermediate_size, dtype=dtype, device=device), requires_grad=False
        )
        self.fc2_weight = nn.Parameter(
            torch.empty(hidden_size, intermediate_size, dtype=dtype, device=device),
            requires_grad=False,
        )
        self.fc2_bias = nn.Parameter(
            torch.empty(hidden_size, dtype=dtype, device=device), requires_grad=False
        )

    def make_views(self) -> _VisionBlockViews:
        return _VisionBlockViews(
            n1_w=self.input_layernorm_weight,
            n1_b=self.input_layernorm_bias,
            qkv_w_t=self.qkv_weight.t(),
            qkv_b=self.qkv_bias,
            o_w_t=self.o_proj_weight.t(),
            o_b=self.o_proj_bias,
            n2_w=self.post_attention_layernorm_weight,
            n2_b=self.post_attention_layernorm_bias,
            fc1_w_t=self.fc1_weight.t(),
            fc1_b=self.fc1_bias,
            fc2_w_t=self.fc2_weight.t(),
            fc2_b=self.fc2_bias,
        )


def load_vit_state_dict_from_checkpoint(
    checkpoint_path: str,
    *,
    prefix: str = VIT_CHECKPOINT_PREFIX,
) -> Dict[str, torch.Tensor]:
    """Read only ``vit.*`` tensors from a sharded or single-file safetensors checkpoint."""
    index_path = os.path.join(checkpoint_path, "model.safetensors.index.json")
    result: Dict[str, torch.Tensor] = {}
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as fh:
            weight_map: Dict[str, str] = json.load(fh)["weight_map"]
        by_shard: Dict[str, List[str]] = defaultdict(list)
        for key, shard in weight_map.items():
            if key.startswith(prefix):
                by_shard[shard].append(key)
        for shard, keys in sorted(by_shard.items()):
            shard_path = os.path.join(checkpoint_path, shard)
            with safe_open(shard_path, framework="pt", device="cpu") as sf:
                for key in keys:
                    result[key] = sf.get_tensor(key)
        return result

    single_path = os.path.join(checkpoint_path, "model.safetensors")
    if os.path.isfile(single_path):
        with safe_open(single_path, framework="pt", device="cpu") as sf:
            for key in sf.keys():
                if key.startswith(prefix):
                    result[key] = sf.get_tensor(key)
        return result

    raise FileNotFoundError(
        f"No model.safetensors.index.json or model.safetensors found in {checkpoint_path}"
    )


class Hy4FlashVisionTower(nn.Module):
    """27-layer SigLIP2-like vision encoder + 2x2 RMSNorm/MLP patch merger for Hy4-Flash.

    Forward sequence:
    1. :func:`vit_patch_embed` (Conv2d 3->1152 k=16 s=16 + bilinear 128x128 pos_embed with
       row-0 CLS skip and explicit ``scale_factor=((h+0.1)/128, (w+0.1)/128)``; NO 2D RoPE).
    2. 27 pre-norm transformer blocks using :func:`flashinfer_layernorm`, :func:`cublas_mm`
       (fused QKV, output projection, MLP fc1/fc2 with BF16 biases), :func:`thop_attention`
       (encoder-only no-KV-cache bidirectional per-frame attention), and exact ``GELU``.
    3. :func:`vit_patch_merger` (``before_rms`` / ``vit.perceive.norm.weight``, 2x2 stride-2
       Conv2d 1152->4608, exact ``GELU``, 1x1 Conv2d 4608->3072, per-row ``image_newline``).
    """

    def __init__(
        self,
        vision_config: Any,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        self.vision_config = vision_config
        self.num_layers = int(getattr(vision_config, "num_hidden_layers", 27))
        self.hidden_size = int(getattr(vision_config, "hidden_size", VIT_HIDDEN_SIZE))
        self.intermediate_size = int(getattr(vision_config, "intermediate_size", 4304))
        self.num_heads = int(getattr(vision_config, "num_attention_heads", 16))
        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_heads})"
            )
        self.head_dim = self.hidden_size // self.num_heads
        self.num_channels = int(getattr(vision_config, "num_channels", VIT_NUM_CHANNELS))
        self.patch_size = int(getattr(vision_config, "patch_size", VIT_PATCH_SIZE))
        self.spatial_merge_size = int(
            getattr(vision_config, "spatial_merge_size", VIT_SPATIAL_MERGE_SIZE)
        )
        self.temporal_patch_size = int(getattr(vision_config, "temporal_patch_size", 1))
        self.out_hidden_size = int(
            getattr(
                vision_config,
                "out_hidden_size",
                getattr(vision_config, "text_hidden_size", VIT_OUT_HIDDEN_SIZE),
            )
        )
        self.rms_norm_eps = float(getattr(vision_config, "rms_norm_eps", VIT_RMS_NORM_EPS))
        self.interpolate_mode = str(getattr(vision_config, "interpolate_mode", "bilinear"))
        self.max_image_size = int(getattr(vision_config, "max_image_size", 2048))
        self.position_edge = self.max_image_size // self.patch_size
        self.num_positions = self.position_edge * self.position_edge + 1
        self.merge_hidden_size = self.hidden_size * (self.spatial_merge_size**2)
        self.pixel_width = (
            self.num_channels * self.temporal_patch_size * self.patch_size * self.patch_size
        )
        self.target_dtype = dtype

        # Patch & learned spatial position embeddings (`vit.embeddings.*`)
        self.patch_embedding_weight = nn.Parameter(
            torch.empty(
                self.hidden_size,
                self.num_channels,
                self.patch_size,
                self.patch_size,
                dtype=dtype,
                device=device,
            ),
            requires_grad=False,
        )
        self.patch_embedding_bias = nn.Parameter(
            torch.empty(self.hidden_size, dtype=dtype, device=device),
            requires_grad=False,
        )
        self.position_embedding_weight = nn.Parameter(
            torch.empty(self.num_positions, self.hidden_size, dtype=dtype, device=device),
            requires_grad=False,
        )

        # 27 transformer blocks (`vit.layers.{0..26}.*`)
        self.blocks = nn.ModuleList(
            [
                _Hy4FlashVisionBlockParams(
                    self.hidden_size,
                    self.intermediate_size,
                    dtype=dtype,
                    device=device,
                )
                for _ in range(self.num_layers)
            ]
        )

        # RMSNorm/MLP 2x2 spatial patch merger (`vit.perceive.*`)
        self.perceive_norm_weight = nn.Parameter(
            torch.empty(self.hidden_size, dtype=dtype, device=device),
            requires_grad=False,
        )
        self.perceive_proj0_weight = nn.Parameter(
            torch.empty(
                self.merge_hidden_size,
                self.hidden_size,
                self.spatial_merge_size,
                self.spatial_merge_size,
                dtype=dtype,
                device=device,
            ),
            requires_grad=False,
        )
        self.perceive_proj0_bias = nn.Parameter(
            torch.empty(self.merge_hidden_size, dtype=dtype, device=device),
            requires_grad=False,
        )
        self.perceive_proj2_weight = nn.Parameter(
            torch.empty(
                self.out_hidden_size,
                self.merge_hidden_size,
                1,
                1,
                dtype=dtype,
                device=device,
            ),
            requires_grad=False,
        )
        self.perceive_proj2_bias = nn.Parameter(
            torch.empty(self.out_hidden_size, dtype=dtype, device=device),
            requires_grad=False,
        )
        self.perceive_image_newline = nn.Parameter(
            torch.empty(self.out_hidden_size, dtype=dtype, device=device),
            requires_grad=False,
        )

        self._block_views: List[_VisionBlockViews] = []
        self._ws: Optional[torch.Tensor] = None
        self.post_load_weights()

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embedding_weight.dtype

    @property
    def device(self) -> torch.device:
        return self.patch_embedding_weight.device

    def post_load_weights(self) -> None:
        """Refresh pre-transposed ``.t()`` views for ``cublas_mm`` after loading or moving."""
        self._block_views = [block.make_views() for block in self.blocks]
        self._ws = None

    def _apply(self, fn):
        out = super()._apply(fn)
        self.post_load_weights()
        return out

    @torch.no_grad()
    def load_vit_weights(
        self,
        weights: Mapping[str, torch.Tensor],
        *,
        prefix: str = VIT_CHECKPOINT_PREFIX,
        strict: bool = True,
    ) -> int:
        """Load checkpoint ``vit.*`` tensors into this tower, fusing Q/K/V per block.

        Accepts either raw checkpoint naming (``vit.perceive.norm.weight``,
        ``vit.perceive.proj.{0,2}.{weight,bias}``, ``vit.layers.{i}.mlp.dense_*``) or
        prefix-stripped keys (pass ``prefix=""``). Returns the number of source tensors consumed.
        """
        dev = self.device
        dt = self.dtype
        loaded = 0

        def _get(suffix: str, *alt_suffixes: str) -> torch.Tensor:
            nonlocal loaded
            for cand in (suffix, *alt_suffixes):
                key = f"{prefix}{cand}"
                if key in weights:
                    loaded += 1
                    return weights[key].to(device=dev, dtype=dt)
            raise KeyError(
                f"Missing vision weight '{prefix}{suffix}'"
                + (f" (alternates: {[prefix + a for a in alt_suffixes]})" if alt_suffixes else "")
            )

        self.patch_embedding_weight.copy_(_get("embeddings.patch_embedding.weight"))
        self.patch_embedding_bias.copy_(_get("embeddings.patch_embedding.bias"))
        self.position_embedding_weight.copy_(_get("embeddings.position_embedding.weight"))

        for i, block in enumerate(self.blocks):
            lp = f"layers.{i}."
            block.input_layernorm_weight.copy_(
                _get(f"{lp}input_layernorm.weight", f"{lp}layer_norm1.weight")
            )
            block.input_layernorm_bias.copy_(
                _get(f"{lp}input_layernorm.bias", f"{lp}layer_norm1.bias")
            )
            q_w = _get(f"{lp}self_attn.q_proj.weight")
            k_w = _get(f"{lp}self_attn.k_proj.weight")
            v_w = _get(f"{lp}self_attn.v_proj.weight")
            block.qkv_weight.copy_(torch.cat([q_w, k_w, v_w], dim=0))
            q_b = _get(f"{lp}self_attn.q_proj.bias")
            k_b = _get(f"{lp}self_attn.k_proj.bias")
            v_b = _get(f"{lp}self_attn.v_proj.bias")
            block.qkv_bias.copy_(torch.cat([q_b, k_b, v_b], dim=0))
            block.o_proj_weight.copy_(_get(f"{lp}self_attn.o_proj.weight"))
            block.o_proj_bias.copy_(_get(f"{lp}self_attn.o_proj.bias"))
            block.post_attention_layernorm_weight.copy_(
                _get(f"{lp}post_attention_layernorm.weight", f"{lp}layer_norm2.weight")
            )
            block.post_attention_layernorm_bias.copy_(
                _get(f"{lp}post_attention_layernorm.bias", f"{lp}layer_norm2.bias")
            )
            block.fc1_weight.copy_(_get(f"{lp}mlp.dense_h_to_4h.weight", f"{lp}mlp.fc1.weight"))
            block.fc1_bias.copy_(_get(f"{lp}mlp.dense_h_to_4h.bias", f"{lp}mlp.fc1.bias"))
            block.fc2_weight.copy_(_get(f"{lp}mlp.dense_4h_to_h.weight", f"{lp}mlp.fc2.weight"))
            block.fc2_bias.copy_(_get(f"{lp}mlp.dense_4h_to_h.bias", f"{lp}mlp.fc2.bias"))

        self.perceive_norm_weight.copy_(
            _get(
                "perceive.norm.weight",
                "perceive.before_rms.weight",
                "patch_merger.before_rms.weight",
            )
        )
        self.perceive_proj0_weight.copy_(
            _get("perceive.proj.0.weight", "patch_merger.proj_conv.weight")
        )
        self.perceive_proj0_bias.copy_(_get("perceive.proj.0.bias", "patch_merger.proj_conv.bias"))
        self.perceive_proj2_weight.copy_(
            _get("perceive.proj.2.weight", "patch_merger.proj_out.weight")
        )
        self.perceive_proj2_bias.copy_(_get("perceive.proj.2.bias", "patch_merger.proj_out.bias"))
        self.perceive_image_newline.copy_(
            _get("perceive.image_newline", "patch_merger.image_newline")
        )

        expected = 3 + self.num_layers * 16 + 6
        if strict and loaded != expected:
            raise RuntimeError(f"Expected {expected} vit weights, loaded {loaded}")
        self.post_load_weights()
        return loaded

    @torch.no_grad()
    def load_vit_weights_from_checkpoint(
        self,
        checkpoint_path: str,
        *,
        strict: bool = True,
    ) -> int:
        """Load all 441 ``vit.*`` tensors directly from ``checkpoint_path``."""
        raw = load_vit_state_dict_from_checkpoint(checkpoint_path)
        return self.load_vit_weights(raw, strict=strict)

    @torch.no_grad()
    def warm_up(self) -> None:
        """Run tiny zero-pixel grids to pre-compile FlashInfer LayerNorm / cuBLAS / FMHA."""
        dev = self.device
        if dev.type != "cuda":
            return
        dt = self.dtype
        for grids in WARM_UP_GRIDS:
            rows = sum(t * h * w for t, h, w in grids)
            self._run_chunk(
                torch.zeros((rows, self.pixel_width), dtype=dt, device=dev),
                list(grids),
            )

    def _run_chunk(
        self,
        pixel_values: torch.Tensor,
        grids: List[Tuple[int, int, int]],
    ) -> torch.Tensor:
        """Run patch embed -> 27 transformer blocks -> patch merger on one ``<= 32768``-row chunk."""
        num_patches = int(pixel_values.shape[0])
        if num_patches == 0:
            return torch.empty((0, self.out_hidden_size), dtype=self.dtype, device=self.device)
        if not pixel_values.is_cuda:
            raise ValueError("Hy4FlashVisionTower requires CUDA pixel_values")

        dt = self.dtype
        dev = pixel_values.device
        if pixel_values.dtype != dt:
            pixel_values = pixel_values.to(dtype=dt)

        # 1. Patch embedding + bilinear 128x128 pos_embed (row-0 CLS skipped, NO 2D RoPE).
        h = vit_patch_embed(
            pixel_values=pixel_values,
            patch_weight=self.patch_embedding_weight,
            patch_bias=self.patch_embedding_bias,
            position_weight=self.position_embedding_weight,
            grid_thw=grids,
            interpolate_mode=self.interpolate_mode,
        )

        # Per-frame bidirectional attention metadata (a video's frames do not attend across frames).
        seg_lens: List[int] = []
        for frames, grid_h, grid_w in grids:
            seg_lens.extend([grid_h * grid_w] * frames)
        num_segments = len(seg_lens)
        max_seg = max(seg_lens)

        host_lens = torch.tensor(seg_lens, dtype=torch.int32)
        host_types = torch.zeros([num_segments], dtype=torch.int32)
        host_total = torch.tensor([num_patches, 0], dtype=torch.int32)
        dev_lens = host_lens.to(dev)

        if self._ws is None or self._ws.device != dev or self._ws.is_inference():
            with torch.inference_mode(False):
                self._ws = torch.empty([0], dtype=torch.int8, device=dev)
        attn_out = torch.empty((num_patches, self.hidden_size), dtype=dt, device=dev)

        # 2. 27 pre-norm ViT transformer blocks.
        eps = self.rms_norm_eps
        num_heads = self.num_heads
        head_dim = self.head_dim
        for block in self._block_views:
            norm1 = _safe_layernorm(h, block.n1_w, block.n1_b, eps)
            qkv = cublas_mm(norm1, block.qkv_w_t, block.qkv_b)
            attn_out = thop_attention(
                q=qkv,
                output=attn_out,
                workspace=self._ws,
                sequence_length=dev_lens,
                host_past_key_value_lengths=host_lens,
                host_total_kv_lens=host_total,
                context_lengths=dev_lens,
                host_context_lengths=host_lens,
                host_request_types=host_types,
                max_num_requests=num_segments,
                max_context_length=max_seg,
                max_seq_len=max_seg,
                attention_window_size=max_seg,
                num_contexts=num_segments,
                num_ctx_tokens=num_patches,
                num_heads=num_heads,
                num_kv_heads=num_heads,
                head_size=head_dim,
                **_VISION_CALL_CONSTANTS,
            )
            h = h + cublas_mm(attn_out, block.o_w_t, block.o_b)

            norm2 = _safe_layernorm(h, block.n2_w, block.n2_b, eps)
            mlp_mid = F.gelu(cublas_mm(norm2, block.fc1_w_t, block.fc1_b), approximate="none")
            h = h + cublas_mm(mlp_mid, block.fc2_w_t, block.fc2_b)

        # 3. RMSNorm/MLP 2x2 spatial patch merger + per-row image_newline append.
        return vit_patch_merger(
            hidden_states=h,
            proj_conv_weight=self.perceive_proj0_weight,
            proj_conv_bias=self.perceive_proj0_bias,
            proj_out_weight=self.perceive_proj2_weight,
            proj_out_bias=self.perceive_proj2_bias,
            image_newline=self.perceive_image_newline,
            grids=grids,
            norm_weight=self.perceive_norm_weight,
            rms_norm_eps=eps,
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_thw: Union[Sequence[Sequence[int]], torch.Tensor],
    ) -> torch.Tensor:
        """Encode packed ``pixel_values`` ``[N, 3*16*16]`` into ``[M, 3072]`` visual tokens,
        where ``M = sum(t * (h // 2) * (w // 2 + 1) for t, h, w in grid_thw)``."""
        grids = _normalize_grids(grid_thw, spatial_merge_size=self.spatial_merge_size)
        if not grids:
            if pixel_values.shape[0] != 0:
                raise ValueError(
                    f"Empty grid_thw with non-empty pixel_values ({tuple(pixel_values.shape)})"
                )
            return torch.empty((0, self.out_hidden_size), dtype=self.dtype, device=self.device)

        if pixel_values.ndim != 2 or pixel_values.shape[1] != self.pixel_width:
            raise ValueError(
                f"pixel_values must have shape [N, {self.pixel_width}], got "
                f"{tuple(pixel_values.shape)}"
            )
        expected_patches = sum(t * h * w for t, h, w in grids)
        if pixel_values.shape[0] != expected_patches:
            raise ValueError(
                f"pixel_values has {pixel_values.shape[0]} patch rows, but grid_thw describes "
                f"{expected_patches}"
            )

        if not self._block_views:
            self.post_load_weights()

        chunks = _frame_calls(grids, VISION_CALL_MAX_PATCHES)
        if len(chunks) == 1:
            return self._run_chunk(pixel_values, chunks[0])

        outputs: List[torch.Tensor] = []
        offset = 0
        for chunk_grids in chunks:
            chunk_rows = sum(t * h * w for t, h, w in chunk_grids)
            outputs.append(self._run_chunk(pixel_values[offset : offset + chunk_rows], chunk_grids))
            offset += chunk_rows
        return torch.cat(outputs, dim=0)

    def forward_split(
        self,
        pixel_values: torch.Tensor,
        grid_thw: Union[Sequence[Sequence[int]], torch.Tensor],
    ) -> Tuple[torch.Tensor, ...]:
        """Encode and split visual embeddings per item in ``grid_thw`` (matches HF ``get_image_features``)."""
        grids = _normalize_grids(grid_thw, spatial_merge_size=self.spatial_merge_size)
        merged = self.forward(pixel_values, grids)
        split_sizes = [t * num_frame_tokens(h, w, self.spatial_merge_size) for t, h, w in grids]
        return tuple(torch.split(merged, split_sizes, dim=0))


# ---------------------------------------------------------------------------
# Multimodal runtime splice helpers (for upcoming modeling.py integration)
# ---------------------------------------------------------------------------


def _items_in_prompt_order(
    params: Any,
    data: Mapping[str, Any],
) -> List[Tuple[torch.Tensor, int, Tuple[int, int, int]]]:
    """Return ``[(pixel_values_tensor, patch_offset, (t, h, w)), ...]`` in prompt order."""
    media_buckets: Dict[str, Tuple[torch.Tensor, List[Tuple[int, int, int]], List[int]]] = {}
    for modality, (px_key, grid_key) in MEDIA_KEYS.items():
        bucket = data.get(modality)
        if not isinstance(bucket, Mapping) or bucket.get(px_key) is None:
            continue
        px = bucket[px_key]
        raw_grid = bucket[grid_key]
        grid_rows = [
            (int(t), int(h), int(w))
            for t, h, w in (raw_grid.tolist() if isinstance(raw_grid, torch.Tensor) else raw_grid)
        ]
        offsets: List[int] = []
        cursor = 0
        for t, h, w in grid_rows:
            offsets.append(cursor)
            cursor += t * h * w
        media_buckets[modality] = (px, grid_rows, offsets)

    meta = get_multimodal_item_metadata(data)
    if meta is not None and meta.item_refs:
        order = [(mod, int(idx)) for mod, idx in meta.item_refs if mod in media_buckets]
    else:
        order = []
        for modality in ("image", "video"):
            if modality in media_buckets:
                _, grid_rows, _ = media_buckets[modality]
                order.extend((modality, i) for i in range(len(grid_rows)))

    items: List[Tuple[torch.Tensor, int, Tuple[int, int, int]]] = []
    for modality, idx in order:
        px, grid_rows, offsets = media_buckets[modality]
        items.append((px, offsets[idx], grid_rows[idx]))
    return items


def _tower_rows(
    tower: Hy4FlashVisionTower,
    items: Sequence[Tuple[torch.Tensor, int, Tuple[int, int, int]]],
    want_start: int,
    want_end: int,
) -> Tuple[int, torch.Tensor]:
    """Encode only the frames whose output rows overlap ``[want_start, want_end)``."""
    merge = tower.spatial_merge_size
    selected_px: List[torch.Tensor] = []
    selected_grids: List[Tuple[int, int, int]] = []
    out_cursor = 0
    first_emitted_row: Optional[int] = None

    for px, patch_offset, (t, h, w) in items:
        rows_per_frame = num_frame_tokens(h, w, merge)
        item_out_rows = t * rows_per_frame
        item_end = out_cursor + item_out_rows
        if item_end <= want_start or out_cursor >= want_end:
            out_cursor = item_end
            continue
        first_frame = max(0, (want_start - out_cursor) // rows_per_frame)
        last_frame = min(t, math.ceil((want_end - out_cursor) / rows_per_frame))
        if first_emitted_row is None:
            first_emitted_row = out_cursor + first_frame * rows_per_frame
        f_start = patch_offset + first_frame * h * w
        f_end = patch_offset + last_frame * h * w
        selected_px.append(px[f_start:f_end])
        selected_grids.append((last_frame - first_frame, h, w))
        out_cursor = item_end

    if not selected_px or first_emitted_row is None:
        return want_start, torch.empty(
            (0, tower.out_hidden_size), dtype=tower.dtype, device=tower.device
        )
    packed_px = selected_px[0] if len(selected_px) == 1 else torch.cat(selected_px, dim=0)
    return first_emitted_row, tower(packed_px, selected_grids)


def encode_multimodal_params(
    tower: Optional[Hy4FlashVisionTower],
    multimodal_params: Sequence[Any],
) -> torch.Tensor:
    """Encode a sequence of ``MultimodalParams`` via ``tower`` into a single ``[R, 3072]`` tensor.

    Used by ``MultimodalModelMixin.encode_multimodal_inputs`` (including KV-cache memory profiling
    where ``get_dummy_mm_data`` supplies image/video payloads without ``mrope_config``).
    """
    if tower is None:
        raise RuntimeError("Hy4FlashVisionTower is None (disable_mm_encoder=True)")
    rows: List[torch.Tensor] = []
    for params in multimodal_params:
        data = getattr(params, "multimodal_data", None) or {}
        if data.get("image") is None and data.get("video") is None:
            continue
        items = _items_in_prompt_order(params, data)
        if not items:
            continue
        total = sum(
            t * num_frame_tokens(h, w, tower.spatial_merge_size) for _, _, (t, h, w) in items
        )
        rows.append(_tower_rows(tower, items, 0, total)[1])
    if not rows:
        return torch.empty((0, tower.out_hidden_size), dtype=tower.dtype, device=tower.device)
    return rows[0] if len(rows) == 1 else torch.cat(rows, dim=0)


def validate_multimodal_request_data(
    tower: Optional[Hy4FlashVisionTower],
    mm_data: Mapping[str, Any],
) -> None:
    """Admission-time validation for a Hy4-Flash multimodal request payload."""
    if not mm_data:
        return
    has_media = mm_data.get("image") is not None or mm_data.get("video") is not None
    has_precomputed = mm_data.get("multimodal_embedding") is not None
    if has_media and not has_precomputed and tower is None:
        raise ValueError(
            "Hy4-Flash received raw image/video input while the vision encoder is disabled "
            "(disable_mm_encoder=True)"
        )
    merge_size = tower.spatial_merge_size if tower is not None else VIT_SPATIAL_MERGE_SIZE
    for modality, (px_key, grid_key) in MEDIA_KEYS.items():
        bucket = mm_data.get(modality)
        if not isinstance(bucket, Mapping):
            continue
        raw_grid = bucket.get(grid_key)
        if raw_grid is None:
            continue
        grids = _normalize_grids(raw_grid, spatial_merge_size=merge_size)
        for t, h, w in grids:
            if h * w > VISION_CALL_MAX_PATCHES:
                raise ValueError(
                    f"Hy4-Flash {modality} frame {h}x{w}={h * w} patches exceeds "
                    f"VISION_CALL_MAX_PATCHES={VISION_CALL_MAX_PATCHES}"
                )
        px = bucket.get(px_key)
        if px is not None:
            expected_patches = sum(t * h * w for t, h, w in grids)
            if int(px.shape[0]) != expected_patches:
                raise ValueError(
                    f"Hy4-Flash {modality} {px_key} has {int(px.shape[0])} patches, "
                    f"expected {expected_patches} from {grid_key}"
                )


def _runtime_cached_mm_tokens(runtime: Any) -> int:
    """Read past/cached multimodal token count from ``MultimodalRuntimeData`` or test doubles."""
    val = getattr(runtime, "num_cached_mm_tokens", None)
    if val is not None:
        return int(val)
    return int(getattr(runtime, "total_mm_tokens_in_past", 0))


def multimodal_embeds(
    tower: Optional[Hy4FlashVisionTower],
    kwargs: Mapping[str, Any],
    *,
    input_ids: Optional[torch.Tensor] = None,
    mm_token_ids: Optional[Sequence[int]] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Run ``tower`` on media requests in ``kwargs['multimodal_params']`` and return
    ``(visual_embeds [R, 3072], mm_token_indices [R])``, or ``None`` for text-only steps.

    Supports chunked prefill by encoding only frames overlapping the current chunk and caching
    frame-aligned boundary rows on ``params.multimodal_data[_TOWER_ROWS_KEY]``.
    Prefers executor-shipped ``kwargs['mm_token_indices']`` (sync-free CPU precomputation via
    ``model.multimodal_token_ids``), falling back to ``runtime.mm_token_indices`` or
    ``input_ids`` lookup for direct unit-test calls.
    """
    mm_params = kwargs.get("multimodal_params") or []
    if not mm_params:
        return None

    rows: List[torch.Tensor] = []
    runtime_indices: List[torch.Tensor] = []
    for params in mm_params:
        data = getattr(params, "multimodal_data", None) or {}
        precomputed = data.get("multimodal_embedding")
        has_media = data.get("image") is not None or data.get("video") is not None
        if precomputed is None and not has_media:
            continue

        runtime = getattr(params, "multimodal_runtime", None)
        if runtime is not None and int(runtime.num_mm_tokens_in_chunk) == 0:
            continue

        if precomputed is not None:
            emb = precomputed
            if isinstance(emb, (list, tuple)):
                emb = emb[0] if len(emb) == 1 else torch.cat(list(emb), dim=0)
            if runtime is not None:
                want_start = _runtime_cached_mm_tokens(runtime)
                want_end = want_start + int(runtime.num_mm_tokens_in_chunk)
                emb = emb[want_start:want_end]
            rows.append(emb)
        else:
            mrope_ids = (data.get("mrope_config") or {}).get("mrope_position_ids")
            if mrope_ids is None or mrope_ids.ndim != 3 or mrope_ids.shape[0] != _POSITION_AXES:
                raise ValueError(
                    f"Hy4-Flash media request requires mrope_config.mrope_position_ids of shape "
                    f"[{_POSITION_AXES}, 1, L]; got "
                    f"{None if mrope_ids is None else tuple(mrope_ids.shape)}"
                )
            if tower is None:
                raise RuntimeError("Hy4FlashVisionTower is None on a multimodal request")

            items = _items_in_prompt_order(params, data)
            total = sum(
                t * num_frame_tokens(h, w, tower.spatial_merge_size) for _, _, (t, h, w) in items
            )
            if runtime is None:
                rows.append(_tower_rows(tower, items, 0, total)[1])
            else:
                want_start = _runtime_cached_mm_tokens(runtime)
                want_end = want_start + int(runtime.num_mm_tokens_in_chunk)
                cached = data.get(_TOWER_ROWS_KEY)
                chunk_rows: Optional[torch.Tensor] = None
                if cached is not None:
                    c_start, c_rows = cached
                    c_end = c_start + int(c_rows.shape[0])
                    if c_start <= want_start and want_end <= c_end:
                        chunk_rows = c_rows[want_start - c_start : want_end - c_start]
                        if want_end >= c_end:
                            data.pop(_TOWER_ROWS_KEY, None)
                if chunk_rows is None:
                    emitted_start, emitted = _tower_rows(tower, items, want_start, want_end)
                    emitted_end = emitted_start + int(emitted.shape[0])
                    chunk_rows = emitted[want_start - emitted_start : want_end - emitted_start]
                    if emitted_end > want_end:
                        data[_TOWER_ROWS_KEY] = (emitted_start, emitted)
                    else:
                        data.pop(_TOWER_ROWS_KEY, None)
                rows.append(chunk_rows)

        if runtime is not None and getattr(runtime, "mm_token_indices", None) is not None:
            runtime_indices.append(runtime.mm_token_indices)

    if not rows:
        return None
    packed_rows = rows[0] if len(rows) == 1 else torch.cat(rows, dim=0)

    kw_indices = kwargs.get("mm_token_indices")
    if kw_indices is not None:
        packed_idx = kw_indices.to(device=packed_rows.device, dtype=torch.long)
    elif runtime_indices:
        packed_idx = (
            runtime_indices[0] if len(runtime_indices) == 1 else torch.cat(runtime_indices, dim=0)
        ).to(device=packed_rows.device, dtype=torch.long)
    elif input_ids is not None and mm_token_ids is not None:
        flat_ids = input_ids.reshape(-1)
        mask = torch.zeros_like(flat_ids, dtype=torch.bool)
        for tid in mm_token_ids:
            mask |= flat_ids == int(tid)
        packed_idx = (
            torch.nonzero(mask, as_tuple=False)
            .reshape(-1)
            .to(device=packed_rows.device, dtype=torch.long)
        )
    else:
        packed_idx = torch.arange(packed_rows.shape[0], dtype=torch.long, device=packed_rows.device)

    if packed_idx.shape[0] != packed_rows.shape[0]:
        raise ValueError(
            f"Hy4-Flash multimodal placeholder count ({packed_idx.shape[0]}) does not match "
            f"vision tower output rows ({packed_rows.shape[0]})"
        )
    return packed_rows, packed_idx
