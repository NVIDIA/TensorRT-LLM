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
"""Pixtral vision tower and patch-merge projector for Mistral 5 Flash."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from tensorrt_llm._torch.configs.mistral_5_flash import Mistral5FlashVisionConfig
from tensorrt_llm.inputs.multimodal import MultimodalParams

VISION_WEIGHT_PREFIXES = (
    "vision_encoder.",
    "pre_mm_projector_norm.",
    "patch_merger.",
    "vision_language_adapter.",
)


def vision_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute RMSNorm in FP32 and cast back to the input dtype."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * weight


def build_pixtral_rope_2d_freqs(
    grid_h: int,
    grid_w: int,
    head_dim: int,
    theta: float,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build interleaved 2D cosine and sine tables of shape ``[grid_h * grid_w, head_dim // 2]``."""
    inv_freqs = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    h_freqs = inv_freqs[0::2]
    w_freqs = inv_freqs[1::2]
    rows = torch.arange(grid_h, device=device, dtype=torch.float32)
    cols = torch.arange(grid_w, device=device, dtype=torch.float32)
    row_angles = torch.outer(rows, h_freqs)[:, None, :].expand(grid_h, grid_w, -1)
    col_angles = torch.outer(cols, w_freqs)[None, :, :].expand(grid_h, grid_w, -1)
    angles = torch.cat((row_angles, col_angles), dim=-1).reshape(grid_h * grid_w, head_dim // 2)
    return angles.cos(), angles.sin()


def apply_pixtral_rope_2d(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Pixtral GPT-J interleaved 2D RoPE to ``[tokens, heads, head_dim]`` tensors."""
    cos_f = cos.float().unsqueeze(1)
    sin_f = sin.float().unsqueeze(1)
    qf, kf = q.float(), k.float()
    q_even, q_odd = qf[..., 0::2], qf[..., 1::2]
    k_even, k_odd = kf[..., 0::2], kf[..., 1::2]
    q_rot = torch.stack((q_even * cos_f - q_odd * sin_f, q_even * sin_f + q_odd * cos_f), dim=-1)
    k_rot = torch.stack((k_even * cos_f - k_odd * sin_f, k_even * sin_f + k_odd * cos_f), dim=-1)
    return q_rot.flatten(-2).to(q.dtype), k_rot.flatten(-2).to(k.dtype)


def unfold_patch_merge(
    features: torch.Tensor,
    grid_h: int,
    grid_w: int,
    spatial_merge_size: int,
) -> torch.Tensor:
    """Flatten 2D patch tiles into ``[merged_tokens, hidden * merge^2]`` in channel-major order.

    Matches Pixtral ``PatchMerger`` using ``F.unfold`` on ``[1, C, H, W]`` where
    each merged tile lays out ``(channel, tile_row, tile_col)`` across the last
    dimension.
    """
    if grid_h % spatial_merge_size != 0 or grid_w % spatial_merge_size != 0:
        raise ValueError(
            f"Patch grid ({grid_h}, {grid_w}) is not divisible by spatial_merge_size={spatial_merge_size}."
        )
    hidden = features.shape[-1]
    grid = features.view(grid_h, grid_w, hidden).permute(2, 0, 1).unsqueeze(0)
    unfolded = F.unfold(grid, kernel_size=spatial_merge_size, stride=spatial_merge_size)
    return unfolded.squeeze(0).transpose(0, 1).contiguous()


def projector_gelu(x: torch.Tensor, *, tanh_approximate: bool = True) -> torch.Tensor:
    """Apply GELU activation for the vision-language adapter."""
    return F.gelu(x, approximate="tanh" if tanh_approximate else "none")


def extract_vision_weights(
    weights: Mapping[str, torch.Tensor],
    *,
    num_layers: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Load and fuse Pixtral vision encoder, patch merger, and adapter weights."""
    out: dict[str, torch.Tensor] = {}

    def _get(name: str) -> torch.Tensor:
        return weights[name].to(device=device, dtype=dtype, non_blocking=True).contiguous()

    out["patch_conv"] = _get("vision_encoder.patch_conv.weight")
    out["ln_pre"] = _get("vision_encoder.ln_pre.weight")
    for layer_idx in range(num_layers):
        src = f"vision_encoder.transformer.layers.{layer_idx}."
        dst = f"layers.{layer_idx}."
        out[f"{dst}attn_norm"] = _get(f"{src}attention_norm.weight")
        out[f"{dst}qkv"] = torch.cat(
            (
                _get(f"{src}attention.wq.weight"),
                _get(f"{src}attention.wk.weight"),
                _get(f"{src}attention.wv.weight"),
            ),
            dim=0,
        ).contiguous()
        out[f"{dst}wo"] = _get(f"{src}attention.wo.weight")
        out[f"{dst}ffn_norm"] = _get(f"{src}ffn_norm.weight")
        out[f"{dst}gate_up"] = torch.cat(
            (
                _get(f"{src}feed_forward.w1.weight"),
                _get(f"{src}feed_forward.w3.weight"),
            ),
            dim=0,
        ).contiguous()
        out[f"{dst}w2"] = _get(f"{src}feed_forward.w2.weight")

    out["pre_proj_norm"] = _get("pre_mm_projector_norm.weight")
    out["patch_merge"] = _get("patch_merger.merging_layer.weight")
    out["adapter_in"] = _get("vision_language_adapter.w_in.weight")
    out["adapter_out"] = _get("vision_language_adapter.w_out.weight")
    if "vision_language_adapter.w_in.bias" in weights:
        out["adapter_in_bias"] = _get("vision_language_adapter.w_in.bias")
    if "vision_language_adapter.w_out.bias" in weights:
        out["adapter_out_bias"] = _get("vision_language_adapter.w_out.bias")
    return out


def required_vision_weight_keys(num_layers: int, *, adapter_bias: bool = False) -> set[str]:
    """Return the exact set of checkpoint keys consumed by the vision frontend."""
    keys = {
        "vision_encoder.patch_conv.weight",
        "vision_encoder.ln_pre.weight",
        "pre_mm_projector_norm.weight",
        "patch_merger.merging_layer.weight",
        "vision_language_adapter.w_in.weight",
        "vision_language_adapter.w_out.weight",
    }
    if adapter_bias:
        keys.add("vision_language_adapter.w_in.bias")
        keys.add("vision_language_adapter.w_out.bias")
    for layer_idx in range(num_layers):
        prefix = f"vision_encoder.transformer.layers.{layer_idx}."
        keys.update(
            {
                f"{prefix}attention_norm.weight",
                f"{prefix}attention.wq.weight",
                f"{prefix}attention.wk.weight",
                f"{prefix}attention.wv.weight",
                f"{prefix}attention.wo.weight",
                f"{prefix}ffn_norm.weight",
                f"{prefix}feed_forward.w1.weight",
                f"{prefix}feed_forward.w2.weight",
                f"{prefix}feed_forward.w3.weight",
            }
        )
    return keys


class Mistral5FlashVisionFrontend(nn.Module):
    """Replicated Pixtral vision encoder, channel-major patch merger, and GELU-tanh adapter."""

    supports_encoder_cache = True
    supports_mm_encoder_item_scheduling = False
    supports_vision_gpu_normalize = False
    supported_encoder_attention_backends = frozenset()
    multimodal_data_device_paths = ("image.pixel_values", "multimodal_embedding")

    def __init__(
        self,
        vision_config: Mistral5FlashVisionConfig | Mapping[str, Any],
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if isinstance(vision_config, Mapping):
            vision_config = Mistral5FlashVisionConfig.from_dict(dict(vision_config))
        self.config = vision_config
        self.dtype = dtype
        self.hidden_size = vision_config.hidden_size
        self.num_layers = vision_config.num_hidden_layers
        self.num_heads = vision_config.num_attention_heads
        self.head_dim = vision_config.head_dim
        self.patch_size = vision_config.patch_size
        self.spatial_merge_size = vision_config.spatial_merge_size
        self.rope_theta = vision_config.rope_theta
        self.rms_norm_eps = vision_config.rms_norm_eps
        self.tanh_approximate = vision_config.projector_gelu_tanh_approximate
        self.w: dict[str, torch.Tensor] = {}

    def load_weights(self, weights: Mapping[str, torch.Tensor]) -> None:
        """Load vision tower and multimodal projector tensors onto the active device."""
        device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.w = extract_vision_weights(
            weights,
            num_layers=self.num_layers,
            device=device,
            dtype=self.dtype,
        )

    def _prepare_image(self, image: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Stage an image tensor on ``device`` and ``self.dtype`` without redundant copies."""
        if image.ndim != 3:
            raise ValueError(f"Expected 3D [C, H, W] image tensor, got shape {tuple(image.shape)}.")
        if image.device == device and image.dtype == self.dtype:
            return image
        return image.to(device=device, dtype=self.dtype, non_blocking=True)

    def _embed_patches(
        self,
        images: Sequence[torch.Tensor],
        device: torch.device,
    ) -> tuple[torch.Tensor, list[tuple[int, int]], list[int]]:
        """Run patch convolution across images and return packed ``[total_patches, hidden]``."""
        staged = [self._prepare_image(image, device) for image in images]
        patch_weight = self.w["patch_conv"]
        first_shape = staged[0].shape
        if all(img.shape == first_shape for img in staged[1:]):
            batch = staged[0].unsqueeze(0) if len(staged) == 1 else torch.stack(staged, dim=0)
            patches = F.conv2d(batch, patch_weight, stride=self.patch_size)
            num_images, hidden, grid_h, grid_w = patches.shape
            x = patches.flatten(2).transpose(1, 2).reshape(num_images * grid_h * grid_w, hidden)
            return x, [(grid_h, grid_w)] * num_images, [grid_h * grid_w] * num_images

        patch_tokens: list[torch.Tensor] = []
        grid_sizes: list[tuple[int, int]] = []
        patch_counts: list[int] = []
        for img in staged:
            patches = F.conv2d(img.unsqueeze(0), patch_weight, stride=self.patch_size)
            _, _, grid_h, grid_w = patches.shape
            patch_tokens.append(patches.flatten(2).transpose(1, 2).squeeze(0))
            grid_sizes.append((grid_h, grid_w))
            patch_counts.append(grid_h * grid_w)
        return torch.cat(patch_tokens, dim=0), grid_sizes, patch_counts

    def _build_packed_rope(
        self,
        grid_sizes: Sequence[tuple[int, int]],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build concatenated 2D RoPE cosine and sine tables across all images."""
        rope_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        cos_parts: list[torch.Tensor] = []
        sin_parts: list[torch.Tensor] = []
        for grid_h, grid_w in grid_sizes:
            key = (grid_h, grid_w)
            table = rope_cache.get(key)
            if table is None:
                table = build_pixtral_rope_2d_freqs(
                    grid_h, grid_w, self.head_dim, self.rope_theta, device=device
                )
                rope_cache[key] = table
            cos_parts.append(table[0])
            sin_parts.append(table[1])
        if len(cos_parts) == 1:
            return cos_parts[0], sin_parts[0]
        return torch.cat(cos_parts, dim=0), torch.cat(sin_parts, dim=0)

    @staticmethod
    def _build_block_diagonal_mask(
        patch_counts: Sequence[int],
        device: torch.device,
    ) -> torch.Tensor:
        """Build a ``[1, 1, total_patches, total_patches]`` boolean mask isolating each image."""
        doc_ids = torch.repeat_interleave(
            torch.arange(len(patch_counts), device=device, dtype=torch.int32),
            torch.tensor(patch_counts, device=device, dtype=torch.int32),
        )
        total = int(doc_ids.numel())
        return (doc_ids.unsqueeze(0) == doc_ids.unsqueeze(1)).view(1, 1, total, total)

    def _merge_patches(
        self,
        features: torch.Tensor,
        grid_sizes: Sequence[tuple[int, int]],
        patch_counts: Sequence[int],
    ) -> torch.Tensor:
        """Run channel-major spatial patch merge across all packed images."""
        merge = self.spatial_merge_size
        hidden = features.shape[-1]
        if len(set(grid_sizes)) == 1:
            grid_h, grid_w = grid_sizes[0]
            if grid_h % merge != 0 or grid_w % merge != 0:
                raise ValueError(
                    f"Patch grid ({grid_h}, {grid_w}) is not divisible by "
                    f"spatial_merge_size={merge}."
                )
            grid = features.view(len(grid_sizes), grid_h, grid_w, hidden).permute(0, 3, 1, 2)
            unfolded = F.unfold(grid, kernel_size=merge, stride=merge)
            return unfolded.transpose(1, 2).reshape(-1, hidden * merge * merge).contiguous()

        merged_parts = [
            unfold_patch_merge(chunk, grid_h, grid_w, merge)
            for chunk, (grid_h, grid_w) in zip(features.split(patch_counts, dim=0), grid_sizes)
        ]
        return torch.cat(merged_parts, dim=0)

    def build_batched_input(self, params: Sequence[MultimodalParams]) -> dict[str, Any]:
        """Collect unpadded ``[C, H, W]`` image tensors across requests."""
        images: list[torch.Tensor] = []
        for request in params:
            mm_data = request.multimodal_data
            if not mm_data or "image" not in mm_data:
                continue
            image_data = mm_data["image"]
            pixel_values = image_data["pixel_values"]
            image_sizes = image_data.get("image_sizes")
            if isinstance(pixel_values, torch.Tensor) and pixel_values.ndim == 4:
                items = [pixel_values[i] for i in range(pixel_values.shape[0])]
            elif isinstance(pixel_values, torch.Tensor) and pixel_values.ndim == 3:
                items = [pixel_values]
            else:
                items = list(pixel_values)
            for idx, tensor in enumerate(items):
                if image_sizes is not None and idx < len(image_sizes):
                    height, width = int(image_sizes[idx][0]), int(image_sizes[idx][1])
                    tensor = tensor[:, :height, :width]
                images.append(tensor)
        return {"images": images}

    def forward(self, images: Sequence[torch.Tensor] = ()) -> torch.Tensor:
        """Encode packed images into concatenated language-model embeddings."""
        if not images:
            raise ValueError("Mistral5FlashVisionFrontend requires at least one image.")

        device = self.w["patch_conv"].device
        x, grid_sizes, patch_counts = self._embed_patches(images, device)
        total_patches, hidden = x.shape
        num_images = len(patch_counts)
        x = vision_rms_norm(x, self.w["ln_pre"], self.rms_norm_eps)
        cos, sin = self._build_packed_rope(grid_sizes, device)

        uniform_seq_len = len(set(patch_counts)) == 1
        attn_mask = (
            None if uniform_seq_len else self._build_block_diagonal_mask(patch_counts, device)
        )

        for layer_idx in range(self.num_layers):
            prefix = f"layers.{layer_idx}."
            normed = vision_rms_norm(x, self.w[f"{prefix}attn_norm"], self.rms_norm_eps)
            qkv = F.linear(normed, self.w[f"{prefix}qkv"])
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(total_patches, self.num_heads, self.head_dim)
            k = k.view(total_patches, self.num_heads, self.head_dim)
            v = v.view(total_patches, self.num_heads, self.head_dim)
            q, k = apply_pixtral_rope_2d(q, k, cos, sin)
            if uniform_seq_len:
                seq_len = patch_counts[0]
                attn_out = F.scaled_dot_product_attention(
                    q.view(num_images, seq_len, self.num_heads, self.head_dim).transpose(1, 2),
                    k.view(num_images, seq_len, self.num_heads, self.head_dim).transpose(1, 2),
                    v.view(num_images, seq_len, self.num_heads, self.head_dim).transpose(1, 2),
                    is_causal=False,
                )
                attn_out = attn_out.transpose(1, 2).reshape(total_patches, hidden)
            else:
                attn_out = F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    k.transpose(0, 1).unsqueeze(0),
                    v.transpose(0, 1).unsqueeze(0),
                    attn_mask=attn_mask,
                    is_causal=False,
                )
                attn_out = attn_out.squeeze(0).transpose(0, 1).reshape(total_patches, hidden)
            x = x + F.linear(attn_out, self.w[f"{prefix}wo"])

            ffn_in = vision_rms_norm(x, self.w[f"{prefix}ffn_norm"], self.rms_norm_eps)
            gate, up = F.linear(ffn_in, self.w[f"{prefix}gate_up"]).chunk(2, dim=-1)
            x = x + F.linear(F.silu(gate) * up, self.w[f"{prefix}w2"])

        if self.config.add_pre_mm_projector_layer_norm:
            x = vision_rms_norm(x, self.w["pre_proj_norm"], self.rms_norm_eps)
        merged = self._merge_patches(x, grid_sizes, patch_counts)
        merged = F.linear(merged, self.w["patch_merge"])
        proj = F.linear(merged, self.w["adapter_in"], self.w.get("adapter_in_bias"))
        proj = projector_gelu(proj, tanh_approximate=self.tanh_approximate)
        return F.linear(proj, self.w["adapter_out"], self.w.get("adapter_out_bias"))
