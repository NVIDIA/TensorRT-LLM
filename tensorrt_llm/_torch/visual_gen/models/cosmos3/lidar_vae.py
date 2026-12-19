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
"""LiDAR range-view VAE of Cosmos3-Nano-Transfer-Auto (inference only).

The checkpoint's ``lidar_vae/`` folder holds a hierarchical transformer VAE over
``[B, 3, S, 128, 1808]`` range images (metric range, unit intensity, validity mask) with a
``[B, 128, S, 8, 113]`` latent: 16x spatial compression, no temporal compression. This module
ports the network and its tokenizer interface for the one topology the checkpoint uses:

* encoder: patch embedding, three down levels of neighborhood-attention spatial blocks (causal
  temporal-attention blocks from level 1 on) with 2x2 patch merging, a causal joint 3D attention
  bottleneck with 3D RoPE, and a Gaussian head whose posterior mean is the latent;
* decoder: the mirror image, ending in a per-pixel linear unpatchify;
* streaming: clips are encoded and decoded in chunks of ``streaming_chunk_frames`` frames with
  causal K/V caches trimmed to ``streaming_context_frames`` total frames, exactly like the
  reference interface. For clips longer than one chunk the result is not equal to a single pass.

Neighborhood attention is computed in plain PyTorch (:func:`neighborhood_attention_2d`) with the
window rule of NATTEN ``na2d`` (non-causal, stride 1, dilation 1); the azimuth (W) axis is made
periodic by circular padding before the call and cropping after it, as the reference does.

Weights load from the diffusers-layout ``diffusion_pytorch_model.safetensors`` whose keys equal the
module names here plus ``latent_mean`` / ``latent_std``; loading is strict in both directions.
"""

import contextlib
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import einops
import torch
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from safetensors.torch import load_file
from torch import nn

KVCache = Dict[str, Tuple[torch.Tensor, torch.Tensor]]

LIDAR_CHANNELS = 3  # metric range, unit intensity, validity mask
INVALID_NORMALIZED_VALUE = -1.0
WEIGHTS_NAME = "diffusion_pytorch_model.safetensors"
CONFIG_NAME = "config.json"
# The only dtype ``LidarVAEConfig`` accepts; parameters, buffers and inputs are cast to it.
LIDAR_VAE_DTYPE = torch.float32

# Upper bound on the gathered K (and, separately, V) elements per neighborhood-attention call;
# larger batches are processed in slices. 2**28 fp32 elements is 1 GiB.
_NA_MAX_GATHERED_ELEMENTS = 1 << 28

# Batch limit of the temporal-attention SDPA calls (CUDA grid limit), as in the reference.
_SDPA_MAX_BATCH = 65535

# ---------------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------------

# Every architecture-defining network_config key must be present; these must hold exactly the
# value of the shipped checkpoint because only that topology is ported.
_FIXED_NETWORK_VALUES: Dict[str, Any] = {
    "formulation": "VAE",
    "positional_embedding": "learnable_embedding",
    "bottleneck_3d": True,
    "bottleneck_3d_causal_time": True,
    "bottleneck_3d_rope": True,
    "temporal_mixer": "attention",
    "predict_validity": False,
    "mask_as_input": False,
    "temporal_first_frame_special": False,
    "temporal_expand_wan_style": False,
    "out_patch_size": None,
    "decoder_depths": None,
    "decoder_num_heads": None,
    "decoder_dilation": None,
    "decoder_temporal_upsample": None,
}
_VARIABLE_NETWORK_KEYS = (
    "resolution",
    "in_channels",
    "out_channels",
    "z_dim",
    "base_channels",
    "patch_size",
    "window_size",
    "depths",
    "num_heads",
    "dilation",
    "temporal_downsample",
    "temporal_upsample",
    "mlp_ratio",
    "bottleneck_3d_max_t",
    "circular_padding",
)
# Accepted but without effect on inference with this topology.
_IGNORED_NETWORK_KEYS = (
    "dropout",
    "mapping_depth",
    "mask_input_eps",
    "mask_input_min_value",
    "temporal_conv_kernel",
    "freeze_encoder",
    "gradient_checkpointing",
)
_KNOWN_TOP_LEVEL_KEYS = (
    "apply_validity_mask",
    "dtype",
    "fps",
    "latent_channels",
    "network_config",
    "range_projection",
    "sample_posterior",
    "spatial_compression",
    "streaming_chunk_frames",
    "streaming_context_frames",
    "temporal_compression_factor",
)

# range_projection keys with the reference defaults (range_projection.py:25-44); absent keys take
# these values. The fixed ones describe the range-view contract this port implements: Pandar128
# rows, nearest-return pooling, unit intensity, invalid rays reading 0 m, symmetric circular
# azimuth padding, and the azimuth grid of ``generate_polar_coords`` (180 deg to -180 deg,
# endpoint excluded).
_FIXED_RANGE_PROJECTION_VALUES: Dict[str, Any] = {
    "sensor": "pandar128",
    "model_width_transform": "circular_pad",
    "azimuth_start_degrees": 180.0,
    "azimuth_end_degrees": -180.0,
    "azimuth_endpoint": False,
    "return_selection": "nearest",
    "intensity_encoding": "unit",
    "invalid_range_m": 0.0,
    "coordinate_system": "x_forward_y_left_z_up",
}
_RANGE_PROJECTION_DEFAULTS: Dict[str, Any] = {
    **_FIXED_RANGE_PROJECTION_VALUES,
    "native_height": 128,
    "native_width": 3600,
    "semantic_height": 128,
    "semantic_width": 3600,
    "model_width": 3600,
    "min_range_m": 5.0,
    "max_range_m": 100.0,
    "validity_threshold": 0.5,
}


def _as_int(name: str, value: Any) -> int:
    """Return ``value`` as an int; accept ints and whole floats, reject bools and fractions."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not float(value).is_integer()
    ):
        raise ValueError(f"LiDAR VAE config {name} must be an integer, got {value!r}")
    return int(value)


def parse_range_projection(value: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate ``range_projection`` like the reference (range_projection.py:46-96, :108-110).

    Returns the network ``shape`` ``(native_height, model_width)``, the range-view widths
    (``native_height``, ``native_width``, ``semantic_width``, ``model_width``), the metric span
    and the validity threshold. Raises on unknown keys and on any value outside the contract
    this port implements.
    """
    unknown = sorted(set(value) - set(_RANGE_PROJECTION_DEFAULTS))
    if unknown:
        raise ValueError(f"Unsupported LiDAR VAE range_projection keys: {unknown}")
    projection = {**_RANGE_PROJECTION_DEFAULTS, **value}
    for key, expected in _FIXED_RANGE_PROJECTION_VALUES.items():
        if type(projection[key]) is bool or type(expected) is bool:
            supported = projection[key] is expected
        else:
            supported = projection[key] == expected
        if not supported:
            raise ValueError(
                f"LiDAR VAE range_projection[{key!r}]={projection[key]!r} is not supported "
                f"(only {expected!r} is implemented)"
            )
    native_h, native_w, semantic_h, semantic_w, model_w = (
        _as_int(f"range_projection.{key}", projection[key])
        for key in (
            "native_height",
            "native_width",
            "semantic_height",
            "semantic_width",
            "model_width",
        )
    )
    if native_h < 1 or native_w < 1:
        raise ValueError(f"Native range-view dimensions must be positive, got {native_h, native_w}")
    if semantic_h != native_h:
        raise ValueError("range_projection semantic_height must equal native_height")
    if semantic_w < 1 or native_w % semantic_w:
        raise ValueError(
            f"range_projection semantic_width {semantic_w} must divide native_width {native_w}"
        )
    if model_w < semantic_w or (model_w - semantic_w) % 2:
        raise ValueError(
            f"range_projection model_width {model_w} must be semantic_width {semantic_w} plus an "
            "even circular padding"
        )
    min_range = float(projection["min_range_m"])
    max_range = float(projection["max_range_m"])
    if max_range <= min_range:
        raise ValueError(f"max_range_m must exceed min_range_m, got {min_range}, {max_range}")
    threshold = float(projection["validity_threshold"])
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"validity_threshold must lie in (0, 1), got {threshold}")
    return {
        "shape": (native_h, model_w),
        "native_height": native_h,
        "native_width": native_w,
        "semantic_width": semantic_w,
        "model_width": model_w,
        "min_range_m": min_range,
        "max_range_m": max_range,
        "validity_threshold": threshold,
    }


def _pair(value: Any, name: str) -> Tuple[int, int]:
    if isinstance(value, (int, float)):
        value = _as_int(name, value)
        return (value, value)
    if len(value) != 2:
        raise ValueError(f"{name} must have two entries, got {value!r}")
    return (_as_int(name, value[0]), _as_int(name, value[1]))


@dataclass(frozen=True)
class LidarVAEConfig:
    """Validated subset of ``lidar_vae/config.json`` that defines the inference computation."""

    resolution: Tuple[int, int]
    z_dim: int
    base_channels: int
    patch_size: Tuple[int, int]
    window_size: Tuple[int, int]
    depths: Tuple[int, ...]
    num_heads: Tuple[int, ...]
    mlp_ratio: float
    bottleneck_3d_max_t: int
    circular_padding: bool
    min_range_m: float
    max_range_m: float
    validity_threshold: float
    streaming_chunk_frames: int
    streaming_context_frames: int

    @property
    def num_downsamples(self) -> int:
        return len(self.depths) - 1

    @property
    def spatial_compression(self) -> Tuple[int, int]:
        factor = 2**self.num_downsamples
        return (self.patch_size[0] * factor, self.patch_size[1] * factor)

    @property
    def latent_spatial(self) -> Tuple[int, int]:
        sh, sw = self.spatial_compression
        return (self.resolution[0] // sh, self.resolution[1] // sw)

    @classmethod
    def from_dict(cls, config: Mapping[str, Any]) -> "LidarVAEConfig":
        """Parse and validate a ``lidar_vae/config.json`` mapping; raise on anything unsupported."""
        unknown = sorted(
            k for k in config if k not in _KNOWN_TOP_LEVEL_KEYS and not k.startswith("_")
        )
        if unknown:
            raise ValueError(f"Unsupported LiDAR VAE config keys: {unknown}")
        for key in ("network_config", "range_projection"):
            if not isinstance(config.get(key), Mapping):
                raise ValueError(f"LiDAR VAE config needs a '{key}' mapping")
        net = config["network_config"]
        known_net = set(_FIXED_NETWORK_VALUES) | set(_VARIABLE_NETWORK_KEYS)
        unknown_net = sorted(set(net) - known_net - set(_IGNORED_NETWORK_KEYS))
        if unknown_net:
            raise ValueError(f"Unsupported LiDAR VAE network_config keys: {unknown_net}")
        missing_net = sorted(known_net - set(net))
        if missing_net:
            raise ValueError(f"LiDAR VAE network_config is missing keys: {missing_net}")
        for key, expected in _FIXED_NETWORK_VALUES.items():
            if net[key] != expected:
                raise ValueError(
                    f"LiDAR VAE network_config[{key!r}]={net[key]!r} is not supported "
                    f"(only {expected!r} is implemented)"
                )

        depths = tuple(_as_int("network_config.depths", d) for d in net["depths"])
        num_heads = tuple(_as_int("network_config.num_heads", h) for h in net["num_heads"])
        n_down = len(depths) - 1
        if n_down < 1 or len(num_heads) != len(depths):
            raise ValueError(f"Bad depths/num_heads: {depths}, {num_heads}")
        if len(net["temporal_downsample"]) != n_down or any(net["temporal_downsample"]):
            raise ValueError("Only temporal_downsample=False at every level is supported")
        upsample = net["temporal_upsample"]
        if upsample is not None and (len(upsample) != n_down or any(upsample)):
            raise ValueError("Only temporal_upsample=False at every level is supported")
        if any(_as_int("network_config.dilation", d) != 1 for d in net["dilation"]):
            raise ValueError(f"Only dilation=1 is supported, got {net['dilation']}")
        in_ch = _as_int("network_config.in_channels", net["in_channels"])
        out_ch = _as_int("network_config.out_channels", net["out_channels"])
        if in_ch != LIDAR_CHANNELS or out_ch != LIDAR_CHANNELS:
            raise ValueError(f"Expected 3 input/output channels, got {in_ch}/{out_ch}")

        resolution = _pair(net["resolution"], "resolution")
        patch_size = _pair(net["patch_size"], "patch_size")
        factor = 2**n_down
        compression = (patch_size[0] * factor, patch_size[1] * factor)
        if any(r % c for r, c in zip(resolution, compression)):
            raise ValueError(f"resolution {resolution} not divisible by {compression}")
        z_dim = _as_int("network_config.z_dim", net["z_dim"])

        if str(config.get("dtype", "float32")) != "float32":
            raise ValueError(f"Only a float32 LiDAR VAE is supported, got {config.get('dtype')}")
        if config.get("sample_posterior", False):
            raise ValueError("sample_posterior=True is not supported (the posterior mean is used)")
        if not config.get("apply_validity_mask", True):
            raise ValueError("apply_validity_mask=False is not supported")
        if _as_int("latent_channels", config.get("latent_channels", z_dim)) != z_dim:
            raise ValueError("latent_channels must equal network_config.z_dim")
        temporal_factor = config.get("temporal_compression_factor", 1)
        if _as_int("temporal_compression_factor", temporal_factor) != 1:
            raise ValueError("Only temporal_compression_factor=1 is supported")
        if "spatial_compression" in config:
            spatial = config["spatial_compression"]
            if tuple(_as_int("spatial_compression", v) for v in spatial) != compression:
                raise ValueError(
                    f"spatial_compression {config['spatial_compression']} does not match the "
                    f"architecture {compression}"
                )

        projection = parse_range_projection(config["range_projection"])
        min_range = projection["min_range_m"]
        max_range = projection["max_range_m"]
        threshold = projection["validity_threshold"]
        # Reference: lidar_tokenizer_v1.py:269-274.
        proj_shape = projection["shape"]
        if proj_shape != resolution:
            raise ValueError(
                f"range_projection (native_height, model_width)={proj_shape} does not match "
                f"the network resolution {resolution}"
            )

        chunk = _as_int("streaming_chunk_frames", config["streaming_chunk_frames"])
        context = _as_int("streaming_context_frames", config["streaming_context_frames"])
        if chunk < 1 or context < chunk:
            raise ValueError(f"Need 1 <= streaming_chunk_frames <= context, got {chunk}, {context}")
        max_t = _as_int("network_config.bottleneck_3d_max_t", net["bottleneck_3d_max_t"])
        if chunk > max_t:
            raise ValueError(f"streaming_chunk_frames={chunk} exceeds bottleneck_3d_max_t={max_t}")

        return cls(
            resolution=resolution,
            z_dim=z_dim,
            base_channels=_as_int("network_config.base_channels", net["base_channels"]),
            patch_size=patch_size,
            window_size=_pair(net["window_size"], "window_size"),
            depths=depths,
            num_heads=num_heads,
            mlp_ratio=float(net["mlp_ratio"]),
            bottleneck_3d_max_t=max_t,
            circular_padding=bool(net["circular_padding"]),
            min_range_m=min_range,
            max_range_m=max_range,
            validity_threshold=threshold,
            streaming_chunk_frames=chunk,
            streaming_context_frames=context,
        )


# ---------------------------------------------------------------------------------------------
# Range normalization (reference: normalization.py, preprocessing.py, postprocessing.py)
# ---------------------------------------------------------------------------------------------


def metric_lidar_to_network(
    video: torch.Tensor, *, min_range: float, max_range: float
) -> torch.Tensor:
    """Map metric ``[B, 3, T, H, W]`` (range m, unit intensity, mask) to the network's input.

    A ray is valid when ``mask >= 0.5`` and ``min_range <= range <= max_range``. Range is clamped
    and mapped affinely to ``[-1, 1]``, intensity ``[0, 1] -> [-1, 1]``; invalid rays read -1 in
    both channels and the third channel becomes the float validity
    (reference normalization.py:34-57, preprocessing.py:68-82 and :136-138,
    postprocessing.py:286-292).
    """
    if video.ndim != 5 or video.shape[1] != LIDAR_CHANNELS:
        raise ValueError(f"Expected metric LiDAR [B,3,T,H,W], got {tuple(video.shape)}")
    range_m = video[:, :1]
    intensity = video[:, 1:2]
    min_value = torch.as_tensor(min_range, dtype=range_m.dtype, device=range_m.device)
    max_value = torch.as_tensor(max_range, dtype=range_m.dtype, device=range_m.device)
    valid = (video[:, 2:3] >= 0.5) & (range_m >= min_value) & (range_m <= max_value)
    unit = (range_m.clamp(min_value, max_value) - min_value) / (max_value - min_value)
    normalized_range = unit * 2.0 - 1.0
    normalized_intensity = intensity.clamp(0.0, 1.0) * 2.0 - 1.0
    invalid_fill = torch.full_like(normalized_range, INVALID_NORMALIZED_VALUE)
    normalized_range = torch.where(valid, normalized_range, invalid_fill)
    normalized_intensity = torch.where(valid, normalized_intensity, invalid_fill)
    return torch.cat((normalized_range, normalized_intensity, valid.to(video.dtype)), dim=1)


def network_lidar_to_metric(
    output: torch.Tensor, *, min_range: float, max_range: float, validity_threshold: float
) -> torch.Tensor:
    """Map raw decoder output (range, intensity, mask logits) to metric ``[B, 3, T, H, W]``.

    Validity is ``sigmoid(logits) >= threshold``. Range and intensity are clamped to ``[-1, 1]``,
    mapped back to metres / unit intensity and zeroed on invalid rays; the third channel is the
    resolved ``{0, 1}`` mask (reference lidar_tokenizer_v1.py:404-436 and :472-502 with
    apply_mask=True, normalization.py:60-122, preprocessing.py:111-143, postprocessing.py:281-292).
    """
    if output.ndim != 5 or output.shape[1] < LIDAR_CHANNELS:
        raise ValueError(f"Expected decoder output [B,>=3,T,H,W], got {tuple(output.shape)}")
    validity = torch.sigmoid(output[:, 2:3])
    range_m = (output[:, :1].clamp(-1.0, 1.0) + 1.0) * 0.5 * (max_range - min_range) + min_range
    intensity = (output[:, 1:2].clamp(-1.0, 1.0) + 1.0) * 0.5
    metric = torch.cat((range_m, intensity), dim=1)
    valid = validity >= validity_threshold
    metric = torch.where(valid, metric, torch.zeros_like(metric))
    return torch.cat((metric, valid.to(validity.dtype)), dim=1)


# ---------------------------------------------------------------------------------------------
# Neighborhood attention (NATTEN na2d semantics, plain PyTorch)
# ---------------------------------------------------------------------------------------------


def natten_window_start(length: int, kernel: int, device: torch.device) -> torch.Tensor:
    """First key index of each query's window along one axis, as NATTEN computes it.

    NATTEN (non-causal, stride 1, dilation 1) centres the window on the query and, near a
    border, shifts it inward so it always holds ``kernel`` keys: the centre is clamped to
    ``[kernel // 2, length - 1 - (kernel // 2 + kernel % 2 - 1)]``
    (natten/backends/flex.py ``get_na_flex_mask``), i.e. start = clamp(i - kernel // 2, 0,
    length - kernel).
    """
    idx = torch.arange(length, device=device)
    return (idx - kernel // 2).clamp(min=0, max=length - kernel)


def neighborhood_attention_2d(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kernel_size: Sequence[int],
    scale: float,
    *,
    query_tile: Optional[int] = None,
    max_gathered_elements: int = _NA_MAX_GATHERED_ELEMENTS,
) -> torch.Tensor:
    """2D neighborhood attention on ``[B, H, W, heads, D]`` tensors (NATTEN ``na2d`` semantics).

    Each query attends to the ``kh x kw`` keys of its NATTEN window (:func:`natten_window_start`
    per axis). Algorithm: the ``kh`` window rows of every query row are gathered exactly; along W
    the queries are cut into tiles of ``query_tile`` columns (default ``kw``) that share one
    contiguous span of ``query_tile + kw - 1`` key columns, and a boolean band mask selects each
    query's ``kw`` columns inside that span. One SDPA call then covers all tiles.

    Cost: per query ``kh * (query_tile + kw - 1)`` scored keys instead of ``kh * kw`` (about 2x
    for the default tile), and the gathered K and V each hold about
    ``kh * (query_tile + kw - 1) / query_tile`` (about 10x) copies of K and V. The batch is
    processed in slices so that the gathered K stays below ``max_gathered_elements``.
    """
    if query.ndim != 5 or query.shape != key.shape or key.shape != value.shape:
        raise ValueError(
            "neighborhood_attention_2d expects equal [B,H,W,heads,D] q/k/v, got "
            f"{tuple(query.shape)}, {tuple(key.shape)}, {tuple(value.shape)}"
        )
    batch, height, width, heads, head_dim = query.shape
    kh, kw = int(kernel_size[0]), int(kernel_size[1])
    if not (1 <= kh <= height and 1 <= kw <= width):
        raise ValueError(f"kernel_size {(kh, kw)} must fit the input {(height, width)}")
    device = query.device

    rows = natten_window_start(height, kh, device)[:, None] + torch.arange(kh, device=device)
    tile = min(query_tile or kw, width)
    n_tiles = math.ceil(width / tile)
    span = min(tile + kw - 1, width)
    col_start = natten_window_start(width, kw, device)
    # Queries past the last column (partial last tile) repeat column W-1 and are dropped below;
    # W-1 lies in that tile, so its window lies inside the tile's key span.
    q_cols = torch.arange(n_tiles * tile, device=device).clamp(max=width - 1)
    key_start = col_start[torch.arange(n_tiles, device=device) * tile].clamp(max=width - span)
    key_cols = key_start[:, None] + torch.arange(span, device=device)  # [n_tiles, span]
    q_start = col_start[q_cols].view(n_tiles, tile, 1)
    band = (key_cols[:, None, :] >= q_start) & (key_cols[:, None, :] < q_start + kw)
    num_keys = kh * span
    # Key order is (window row, span column); the band is the same for every window row.
    mask = band[:, :, None, :].expand(n_tiles, tile, kh, span).reshape(n_tiles, 1, tile, num_keys)

    per_item = height * n_tiles * num_keys * heads * head_dim
    slice_size = max(1, min(batch, max_gathered_elements // max(per_item, 1)))
    outputs = []
    for b0 in range(0, batch, slice_size):
        q = query[b0 : b0 + slice_size]
        k = key[b0 : b0 + slice_size]
        v = value[b0 : b0 + slice_size]
        bs = q.shape[0]

        def gather_kv(t: torch.Tensor) -> torch.Tensor:
            t = t.index_select(1, rows.reshape(-1)).view(bs, height, kh, width, heads, head_dim)
            t = t.index_select(3, key_cols.reshape(-1))
            t = t.view(bs, height, kh, n_tiles, span, heads, head_dim)
            t = t.permute(0, 1, 3, 5, 2, 4, 6)  # [bs, H, tiles, heads, kh, span, D]
            return t.reshape(bs * height * n_tiles, heads, num_keys, head_dim)

        q_t = q.index_select(2, q_cols).view(bs, height, n_tiles, tile, heads, head_dim)
        q_t = q_t.permute(0, 1, 2, 4, 3, 5).reshape(bs * height * n_tiles, heads, tile, head_dim)
        attn_mask = (
            mask.unsqueeze(0)
            .expand(bs * height, n_tiles, 1, tile, num_keys)
            .reshape(bs * height * n_tiles, 1, tile, num_keys)
        )
        out = F.scaled_dot_product_attention(
            q_t, gather_kv(k), gather_kv(v), attn_mask=attn_mask, scale=scale
        )
        out = out.view(bs, height, n_tiles, heads, tile, head_dim).permute(0, 1, 2, 4, 3, 5)
        out = out.reshape(bs, height, n_tiles * tile, heads, head_dim)[:, :, :width]
        outputs.append(out)
    return torch.cat(outputs, dim=0) if len(outputs) > 1 else outputs[0]


def circular_neighborhood_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kernel_size: Sequence[int],
    scale: float,
    *,
    circular: bool = True,
) -> torch.Tensor:
    """Neighborhood attention with a periodic W axis (reference transformer_vae.py:215-245).

    q/k/v ``[B, H, W, heads, D]`` are circularly padded by ``kw // 2`` columns on each side, run
    through NATTEN-semantics attention and cropped back, so every column's window is the
    ``kw`` columns centred on it modulo W. H keeps NATTEN's inward-shifted border windows.
    """
    if not circular:
        return neighborhood_attention_2d(query, key, value, kernel_size, scale)
    width = query.shape[2]
    pad = int(kernel_size[1]) // 2
    padding = (0, 0, 0, 0, pad, pad)
    query = F.pad(query, padding, mode="circular")
    key = F.pad(key, padding, mode="circular")
    value = F.pad(value, padding, mode="circular")
    out = neighborhood_attention_2d(query, key, value, kernel_size, scale)
    return out[:, :, pad : pad + width]


# ---------------------------------------------------------------------------------------------
# Building blocks (reference network/transformer_vae.py, network/rope3d.py, network/encoding.py)
# ---------------------------------------------------------------------------------------------


def generate_polar_coords(height: int, width: int) -> torch.Tensor:
    """Polar angles ``[1, 2, H, W]`` of a range map (reference network/encoding.py:16-26)."""
    phi = (0.5 - torch.arange(height) / height) * torch.pi
    theta = (1 - torch.arange(width) / width) * 2 * torch.pi - torch.pi
    phi, theta = torch.meshgrid(phi, theta, indexing="ij")
    return torch.stack([phi, theta])[None]


class RMSNorm(nn.Module):
    """RMS norm computed in fp32 (reference transformer_vae.py:75-88)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        x_normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x_normed * self.scale).to(x)


class AxialRoPE(nn.Module):
    """2D rotary embedding from polar coordinates (reference transformer_vae.py:96-121)."""

    def __init__(self, head_dim: int, num_heads: int, max_harmonics: Sequence[int]):
        super().__init__()
        freqs_h = self._setup_freqs(num_heads * head_dim // 4, int(max_harmonics[0]))
        freqs_w = self._setup_freqs(num_heads * head_dim // 4, int(max_harmonics[1]))
        # Persistent: the checkpoint stores these buffers and they are loaded strictly, so at
        # inference the stored values are used, as in the reference (checkpoint.py:317).
        self.register_buffer("freqs_h", freqs_h.view(head_dim // 4, num_heads).T.contiguous())
        self.register_buffer("freqs_w", freqs_w.view(head_dim // 4, num_heads).T.contiguous())

    @staticmethod
    def _setup_freqs(dim: int, max_harmonics: int) -> torch.Tensor:
        return torch.linspace(math.log(1), math.log(max_harmonics), dim).exp().round()

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        coords = coords.permute(0, 2, 3, 1)  # [b, h, w, 2]
        radian_h = coords[..., None, [0]] * self.freqs_h
        radian_w = coords[..., None, [1]] * self.freqs_w
        return torch.cat((radian_h, radian_w), dim=-1)  # [b, h, w, heads, head_dim // 2]

    @staticmethod
    def rotate(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        y1 = x1 * theta.cos() - x2 * theta.sin()
        y2 = x1 * theta.sin() + x2 * theta.cos()
        return torch.cat((y1, y2), dim=-1)


def _scale_qk(
    q: torch.Tensor, k: torch.Tensor, scale_param: torch.Tensor, eps: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cosine-attention QK scaling with a learned per-head temperature (reference :151-155)."""
    scale = scale_param.clamp(max=math.log(100)).exp().sqrt()
    q = (F.normalize(q, p=2, dim=-1, eps=eps) * scale).to(q.dtype)
    k = (F.normalize(k, p=2, dim=-1, eps=eps) * scale).to(k.dtype)
    return q, k


def _rotate_prefix(rope: AxialRoPE, x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Rotate the first ``2 * theta.shape[-1]`` channels of ``x`` (reference :157-163)."""
    d = theta.shape[-1] * 2
    if d > x.shape[-1]:
        raise ValueError(f"RoPE needs {d} channels, head_dim is {x.shape[-1]}")
    rotated = rope.rotate(x[..., :d], theta).to(x.dtype)
    return rotated if d == x.shape[-1] else torch.cat((rotated, x[..., d:]), dim=-1)


class CircularNeighborhoodSelfAttentionBlock(nn.Module):
    """Pre-norm residual neighborhood self-attention on ``[B, H, W, C]`` frames.

    Reference: ``CircularNeighborhoodSelfAttentionBlock`` (transformer_vae.py:129-259); attention
    goes through :func:`circular_neighborhood_attention` instead of NATTEN.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        kernel_size: Tuple[int, int],
        rope_max_harmonics: Sequence[int],
        circular: bool,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.eps = eps
        self.kernel_size = kernel_size
        self.circular = circular
        self.norm = RMSNorm(dim)
        self.scale = nn.Parameter(torch.full([num_heads, 1], math.log(10.0)))
        self.qkv_proj = nn.Linear(dim, dim * 3, bias=False)
        self.rope = AxialRoPE(self.head_dim, num_heads, rope_max_harmonics)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        batch, height, width, channels = x.shape
        qkv = self.qkv_proj(self.norm(x))
        q, k, v = einops.rearrange(
            qkv, "B H W (T N D) -> T B H W N D", T=3, D=self.head_dim
        ).unbind(0)
        q, k = _scale_qk(q, k, self.scale, self.eps)
        theta = self.rope(coords)
        q = _rotate_prefix(self.rope, q, theta)
        k = _rotate_prefix(self.rope, k, theta)
        h = circular_neighborhood_attention(
            q, k, v, self.kernel_size, scale=1.0, circular=self.circular
        )
        h = h.reshape(batch, height, width, channels)
        return x + self.out_proj(h)


class FeedForwardNetwork(nn.Module):
    """Pre-norm residual GEGLU MLP (reference transformer_vae.py:374-400)."""

    def __init__(self, dim: int, mid_dim: int):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.gegelu = nn.Linear(dim, mid_dim * 2, bias=False)
        self.linear = nn.Linear(mid_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, gate = self.gegelu(self.norm(x)).chunk(2, dim=-1)
        return x + self.linear(h * F.gelu(gate))


class SpatialBlock(nn.Module):
    """Neighborhood attention + FFN on ``[BT, H, W, C]`` (reference transformer_vae.py:408-454)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        kernel_size: Tuple[int, int],
        rope_max_harmonics: Sequence[int],
        mlp_ratio: float,
        circular: bool,
    ):
        super().__init__()
        self.residual_attn = CircularNeighborhoodSelfAttentionBlock(
            dim, num_heads, kernel_size, rope_max_harmonics, circular
        )
        self.residual_ffn = FeedForwardNetwork(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        return self.residual_ffn(self.residual_attn(x, coords))


class CausalTemporalAttention(nn.Module):
    """Causal attention along T of ``[N, T, C]`` with a K/V cache (reference :267-366)."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm = RMSNorm(dim)
        self.qkv_proj = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    @staticmethod
    def _sdpa(q, k, v, attn_mask):
        n = q.shape[0]
        if n <= _SDPA_MAX_BATCH:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        chunks = [
            F.scaled_dot_product_attention(
                q[i : i + _SDPA_MAX_BATCH],
                k[i : i + _SDPA_MAX_BATCH],
                v[i : i + _SDPA_MAX_BATCH],
                attn_mask=attn_mask,
            )
            for i in range(0, n, _SDPA_MAX_BATCH)
        ]
        return torch.cat(chunks, dim=0)

    def forward_stream(
        self, x: torch.Tensor, kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]]
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        q, k_new, v_new = einops.rearrange(
            self.qkv_proj(self.norm(x)),
            "N T (three heads D) -> three N heads T D",
            three=3,
            D=self.head_dim,
        ).unbind(0)
        past = 0
        if kv_cache is not None:
            k_past, v_past = kv_cache
            if (
                k_past.shape[:2] != k_new.shape[:2]
                or k_past.shape[3:] != k_new.shape[3:]
                or v_past.shape != k_past.shape
            ):
                raise ValueError(
                    f"temporal KV cache shape mismatch: cached {tuple(k_past.shape)}, "
                    f"new {tuple(k_new.shape)}"
                )
            past = k_past.shape[2]
            k = torch.cat([k_past, k_new], dim=2)
            v = torch.cat([v_past, v_new], dim=2)
        else:
            k, v = k_new, v_new
        t_new = q.shape[2]
        q_index = past + torch.arange(t_new, device=q.device)[:, None]
        k_index = torch.arange(past + t_new, device=q.device)[None, :]
        # Default 1/sqrt(head_dim) scale; no QK norm in this block (reference :295-363).
        h = self._sdpa(q, k, v, attn_mask=k_index <= q_index)
        h = einops.rearrange(h, "N heads T D -> N T (heads D)")
        return x + self.out_proj(h), (k, v)


class TemporalBlock(nn.Module):
    """Causal temporal attention + FFN on ``[BHW, T, C]`` (reference :457-483)."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float):
        super().__init__()
        self.temporal_attn = CausalTemporalAttention(dim, num_heads)
        self.ffn = FeedForwardNetwork(dim, int(dim * mlp_ratio))

    def forward_stream(
        self, x: torch.Tensor, kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]]
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        x, kv_cache = self.temporal_attn.forward_stream(x, kv_cache)
        return self.ffn(x), kv_cache


class VideoRopePosition3DEmb(nn.Module):
    """3D RoPE angles for a ``(T, H, W)`` grid (reference network/rope3d.py:28-112)."""

    def __init__(self, head_dim: int, len_t: int, len_h: int, len_w: int, theta: float = 1e4):
        super().__init__()
        dim_h = (head_dim // 6) * 2
        dim_w = dim_h
        dim_t = head_dim - dim_h - dim_w
        if dim_t < 2:
            raise ValueError(f"head_dim={head_dim} too small for 3D RoPE")
        self.max_t, self.max_h, self.max_w = len_t, len_h, len_w
        idx_h = torch.arange(0, dim_h, 2, dtype=torch.float32) / dim_h
        idx_w = torch.arange(0, dim_w, 2, dtype=torch.float32) / dim_w
        idx_t = torch.arange(0, dim_t, 2, dtype=torch.float32) / dim_t
        self.register_buffer("freqs_h", 1.0 / (theta**idx_h), persistent=False)
        self.register_buffer("freqs_w", 1.0 / (theta**idx_w), persistent=False)
        self.register_buffer("freqs_t", 1.0 / (theta**idx_t), persistent=False)
        self.register_buffer("seq_h", torch.arange(len_h, dtype=torch.float32), persistent=False)
        self.register_buffer("seq_w", torch.arange(len_w, dtype=torch.float32), persistent=False)
        self.register_buffer("seq_t", torch.arange(len_t, dtype=torch.float32), persistent=False)

    def forward(self, t: int, h: int, w: int) -> torch.Tensor:
        if t > self.max_t or h > self.max_h or w > self.max_w:
            raise ValueError(
                f"3D RoPE grid {(t, h, w)} exceeds {(self.max_t, self.max_h, self.max_w)}"
            )
        ang_t = torch.outer(self.seq_t[:t], self.freqs_t).view(t, 1, 1, -1).expand(t, h, w, -1)
        ang_h = torch.outer(self.seq_h[:h], self.freqs_h).view(1, h, 1, -1).expand(t, h, w, -1)
        ang_w = torch.outer(self.seq_w[:w], self.freqs_w).view(1, 1, w, -1).expand(t, h, w, -1)
        half = torch.cat([ang_t, ang_h, ang_w], dim=-1)
        return torch.cat([half, half], dim=-1).reshape(t * h * w, -1)


def apply_rotary_emb(x: torch.Tensor, rope_emb: torch.Tensor) -> torch.Tensor:
    """GPT-NeoX rotation of ``x [..., S, heads, D]`` by ``rope_emb [S, D]`` (rope3d.py:115-141)."""
    rope_emb = rope_emb.to(x.dtype).unsqueeze(-2)
    cos, sin = rope_emb.cos(), rope_emb.sin()
    half = x.shape[-1] // 2
    x_lo, x_hi = x[..., :half], x[..., half:]
    out_lo = x_lo * cos[..., :half] - x_hi * sin[..., :half]
    out_hi = x_hi * cos[..., half:] + x_lo * sin[..., half:]
    return torch.cat([out_lo, out_hi], dim=-1)


class Joint3DSelfAttention(nn.Module):
    """Causal joint (T*H*W) attention with 3D RoPE and a sliding K/V cache.

    Only the streaming path of the reference is ported (transformer_vae.py:714-811): cached K/V
    are un-rotated ``[B, heads, T, H*W, D]``, trimmed to ``max_t`` frames, and RoPE uses the
    window-local frame indices.
    """

    def __init__(self, dim: int, num_heads: int, max_t: int, len_h: int, len_w: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.eps = 1e-6
        self.max_t = max_t
        self.norm = RMSNorm(dim)
        self.scale = nn.Parameter(torch.full([num_heads, 1], math.log(10.0)))
        self.qkv_proj = nn.Linear(dim, dim * 3, bias=False)
        self.rope3d = VideoRopePosition3DEmb(self.head_dim, max_t, len_h, len_w)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward_stream(
        self, x: torch.Tensor, kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]]
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        batch, t_new, height, width, _ = x.shape
        if t_new > self.max_t:
            raise ValueError(f"streaming chunk T={t_new} exceeds bottleneck_3d_max_t={self.max_t}")
        s = height * width
        qkv = einops.rearrange(
            self.qkv_proj(self.norm(x)),
            "B T H W (three N D) -> three B (T H W) N D",
            three=3,
            D=self.head_dim,
        )
        q_flat, k_flat = _scale_qk(qkv[0], qkv[1], self.scale, self.eps)
        q_new = einops.rearrange(q_flat, "B (T S) N D -> B N T S D", T=t_new, S=s)
        k_new = einops.rearrange(k_flat, "B (T S) N D -> B N T S D", T=t_new, S=s)
        v_new = einops.rearrange(qkv[2], "B (T S) N D -> B N T S D", T=t_new, S=s)
        if kv_cache is not None:
            k_all = torch.cat([kv_cache[0], k_new], dim=2)
            v_all = torch.cat([kv_cache[1], v_new], dim=2)
        else:
            k_all, v_all = k_new, v_new
        t_total = k_all.shape[2]
        if t_total > self.max_t:
            k_all = k_all[:, :, -self.max_t :].contiguous()
            v_all = v_all[:, :, -self.max_t :].contiguous()
            t_total = self.max_t

        rope_full = self.rope3d(t_total, height, width).view(t_total, s, -1)
        rope_q = rope_full[-t_new:].reshape(t_new * s, -1)
        rope_k = rope_full.reshape(t_total * s, -1)
        q = apply_rotary_emb(einops.rearrange(q_new, "B N T S D -> B (T S) N D"), rope_q)
        k = apply_rotary_emb(einops.rearrange(k_all, "B N T S D -> B (T S) N D"), rope_k)
        v = einops.rearrange(v_all, "B N T S D -> B N (T S) D")
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)

        # A single new frame sees every cached frame, so no mask is needed (reference :797-806).
        mask = None
        if t_new > 1:
            t_q = torch.arange(t_total - t_new, t_total, device=q.device).repeat_interleave(s)
            t_k = torch.arange(t_total, device=q.device).repeat_interleave(s)
            mask = t_k.unsqueeze(0) <= t_q.unsqueeze(1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0)
        out = einops.rearrange(out, "B N (T H W) D -> B T H W (N D)", T=t_new, H=height, W=width)
        return x + self.out_proj(out), (k_all, v_all)


class Bottleneck3DBlock(nn.Module):
    """Joint 3D attention + FFN on ``[B, T, H, W, C]`` (reference :822-872)."""

    def __init__(
        self, dim: int, num_heads: int, max_t: int, len_h: int, len_w: int, mlp_ratio: float
    ):
        super().__init__()
        self.attn = Joint3DSelfAttention(dim, num_heads, max_t, len_h, len_w)
        self.ffn = FeedForwardNetwork(dim, int(dim * mlp_ratio))

    def forward_stream(
        self, x: torch.Tensor, kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]]
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        x, kv_cache = self.attn.forward_stream(x, kv_cache)
        return self.ffn(x), kv_cache


class PatchExpanding(nn.Module):
    """2x2 spatial upsample ``[B, H, W, C] -> [B, 2H, 2W, C/2]`` (reference :890-900)."""

    def __init__(self, dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, dim * 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einops.rearrange(self.linear(x), "B H W (P1 P2 C) -> B (H P1) (W P2) C", P1=2, P2=2)


class LearnablePositionalEmbedding(nn.Module):
    """Learned ``[1, H, W, C]`` absolute embedding (reference :1107-1117)."""

    def __init__(self, dim: int, size: Sequence[int]):
        super().__init__()
        self.embedding = nn.Parameter(torch.zeros(1, size[0], size[1], dim))


def _level_harmonics(token_size: Tuple[int, int], level: int) -> Tuple[int, int]:
    # Reference: ``(token_size / 2).int()`` then ``(max_harmonics >> level).clamp(min=1)``.
    return tuple(max((t // 2) >> level, 1) for t in token_size)


def limit_streaming_cache(
    cache: Optional[KVCache], context_frames: Optional[int], *, new_frames: int
) -> Optional[KVCache]:
    """Keep the last ``context_frames - new_frames`` cached frames (reference :2094-2110)."""
    if cache is None or context_frames is None:
        return cache
    keep_past = context_frames - new_frames
    if keep_past <= 0:
        return None
    return {key: (k[:, :, -keep_past:], v[:, :, -keep_past:]) for key, (k, v) in cache.items()}


class LidarVAEEncoder(nn.Module):
    """Streaming encoder (reference ``Encoder``, transformer_vae.py:1125-1286 and :1351-1424)."""

    def __init__(self, config: LidarVAEConfig):
        super().__init__()
        self.depths = config.depths
        self.patch_size = config.patch_size
        base = config.base_channels
        n_down = config.num_downsamples
        token_size = (
            config.resolution[0] // config.patch_size[0],
            config.resolution[1] // config.patch_size[1],
        )
        self.tokenizer = nn.Sequential(
            nn.Conv2d(
                LIDAR_CHANNELS,
                base,
                kernel_size=config.patch_size,
                stride=config.patch_size,
                bias=False,
            ),
            Rearrange("B C H W -> B H W C"),
        )
        self.spatial_pe = LearnablePositionalEmbedding(base, token_size)
        self.down_levels = nn.ModuleDict()
        for i in range(n_down):
            dim_i = base << i
            harmonics = _level_harmonics(token_size, i)
            self.down_levels[f"spatial_{i}"] = nn.ModuleList(
                SpatialBlock(
                    dim_i,
                    config.num_heads[i],
                    config.window_size,
                    harmonics,
                    config.mlp_ratio,
                    config.circular_padding,
                )
                for _ in range(config.depths[i])
            )
            if i > 0:
                self.down_levels[f"temporal_{i}"] = nn.ModuleList(
                    TemporalBlock(dim_i, config.num_heads[i], config.mlp_ratio)
                    for _ in range(config.depths[i])
                )
            self.down_levels[f"merge_{i}"] = nn.Sequential(
                Rearrange("B (H P1) (W P2) C -> B H W (P1 P2 C)", P1=2, P2=2),
                nn.Linear(4 * dim_i, 2 * dim_i, bias=False),
            )
        bottleneck_dim = base << n_down
        bottleneck_size = (token_size[0] >> n_down, token_size[1] >> n_down)
        self.mid_3d = nn.ModuleList(
            Bottleneck3DBlock(
                bottleneck_dim,
                config.num_heads[-1],
                config.bottleneck_3d_max_t,
                bottleneck_size[0],
                bottleneck_size[1],
                config.mlp_ratio,
            )
            for _ in range(config.depths[-1])
        )
        self.head = nn.Sequential(
            RMSNorm(bottleneck_dim),
            nn.Linear(bottleneck_dim, config.z_dim * 2, bias=False),
            Rearrange("B H W C -> B C H W"),
        )

    def forward_stream(
        self, x: torch.Tensor, coords: torch.Tensor, cache: Optional[KVCache]
    ) -> Tuple[torch.Tensor, KVCache]:
        """Encode ``[B, 3, T, H, W]`` frames; returns ``[B, 2 * z_dim, T, H_z, W_z]`` and cache."""
        batch, _, t, _, _ = x.shape
        old_cache = dict(cache or {})
        new_cache: KVCache = {}
        c = F.avg_pool2d(coords, kernel_size=self.patch_size, stride=self.patch_size)

        x = einops.rearrange(x, "B C T H W -> (B T) C H W")
        h = self.tokenizer(x) + self.spatial_pe.embedding
        h = einops.rearrange(h, "(B T) H W C -> B T H W C", B=batch, T=t)

        for i in range(len(self.depths) - 1):
            _, _, hc, wc, _ = h.shape
            spatial = self.down_levels[f"spatial_{i}"]
            temporal = (
                self.down_levels[f"temporal_{i}"]
                if f"temporal_{i}" in self.down_levels
                else [None] * len(spatial)
            )
            for block_idx, (s_block, t_block) in enumerate(zip(spatial, temporal)):
                h = s_block(einops.rearrange(h, "B T H W C -> (B T) H W C"), c)
                if t_block is None:
                    h = einops.rearrange(h, "(B T) H W C -> B T H W C", B=batch, T=t)
                    continue
                h = einops.rearrange(h, "(B T) H W C -> (B H W) T C", B=batch, T=t)
                key = f"down_levels.temporal_{i}.{block_idx}"
                h, new_cache[key] = t_block.forward_stream(h, old_cache.pop(key, None))
                h = einops.rearrange(h, "(B H W) T C -> B T H W C", B=batch, H=hc, W=wc)
            h = self.down_levels[f"merge_{i}"](einops.rearrange(h, "B T H W C -> (B T) H W C"))
            h = einops.rearrange(h, "(B T) H W C -> B T H W C", B=batch, T=t)
            c = F.avg_pool2d(c, kernel_size=2, stride=2)

        for block_idx, block in enumerate(self.mid_3d):
            key = f"mid_3d.{block_idx}"
            h, new_cache[key] = block.forward_stream(h, old_cache.pop(key, None))

        h = self.head(einops.rearrange(h, "B T H W C -> (B T) H W C"))
        h = einops.rearrange(h, "(B T) C H W -> B C T H W", B=batch, T=t)
        if old_cache:
            raise ValueError(f"unused temporal KV cache keys: {sorted(old_cache)}")
        return h, new_cache


class LidarVAEDecoder(nn.Module):
    """Streaming decoder (reference ``Decoder``, transformer_vae.py:1427-1778)."""

    def __init__(self, config: LidarVAEConfig):
        super().__init__()
        self.depths = config.depths
        self.patch_size = config.patch_size
        base = config.base_channels
        n_down = config.num_downsamples
        token_size = (
            config.resolution[0] // config.patch_size[0],
            config.resolution[1] // config.patch_size[1],
        )
        bottleneck_dim = base << n_down
        bottleneck_size = (token_size[0] >> n_down, token_size[1] >> n_down)
        self.stem = nn.Sequential(
            Rearrange("B C H W -> B H W C"),
            nn.Linear(config.z_dim, bottleneck_dim, bias=False),
        )
        self.spatial_pe = LearnablePositionalEmbedding(bottleneck_dim, bottleneck_size)
        self.mid_3d = nn.ModuleList(
            Bottleneck3DBlock(
                bottleneck_dim,
                config.num_heads[-1],
                config.bottleneck_3d_max_t,
                bottleneck_size[0],
                bottleneck_size[1],
                config.mlp_ratio,
            )
            for _ in range(config.depths[-1])
        )
        self.up_levels = nn.ModuleDict()
        for i in reversed(range(n_down)):
            dim_i = base << i
            harmonics = _level_harmonics(token_size, i)
            self.up_levels[f"expand_{i}"] = PatchExpanding(base << (i + 1))
            self.up_levels[f"spatial_{i}"] = nn.ModuleList(
                SpatialBlock(
                    dim_i,
                    config.num_heads[i],
                    config.window_size,
                    harmonics,
                    config.mlp_ratio,
                    config.circular_padding,
                )
                for _ in range(config.depths[i])
            )
            if i > 0:
                self.up_levels[f"temporal_{i}"] = nn.ModuleList(
                    TemporalBlock(dim_i, config.num_heads[i], config.mlp_ratio)
                    for _ in range(config.depths[i])
                )
        p0, p1 = config.patch_size
        self.detokenizer = nn.Sequential(
            RMSNorm(base),
            nn.Linear(base, LIDAR_CHANNELS * p0 * p1, bias=False),
            Rearrange("B H W (P1 P2 C) -> B C (H P1) (W P2)", P1=p0, P2=p1),
        )

    def forward_stream(
        self, z: torch.Tensor, coords: torch.Tensor, cache: Optional[KVCache]
    ) -> Tuple[torch.Tensor, KVCache]:
        """Decode ``[B, z_dim, T, H_z, W_z]`` latents; returns ``[B, 3, T, H, W]`` and cache."""
        batch, _, t, _, _ = z.shape
        n_down = len(self.depths) - 1
        old_cache = dict(cache or {})
        new_cache: KVCache = {}
        c_levels = [F.avg_pool2d(coords, kernel_size=self.patch_size, stride=self.patch_size)]
        for _ in range(n_down):
            c_levels.append(F.avg_pool2d(c_levels[-1], kernel_size=2, stride=2))

        z = einops.rearrange(z, "B C T H W -> (B T) C H W")
        h = self.stem(z) + self.spatial_pe.embedding
        h = einops.rearrange(h, "(B T) H W C -> B T H W C", B=batch, T=t)
        for block_idx, block in enumerate(self.mid_3d):
            key = f"mid_3d.{block_idx}"
            h, new_cache[key] = block.forward_stream(h, old_cache.pop(key, None))

        for i in reversed(range(n_down)):
            h = self.up_levels[f"expand_{i}"](einops.rearrange(h, "B T H W C -> (B T) H W C"))
            h = einops.rearrange(h, "(B T) H W C -> B T H W C", B=batch, T=t)
            _, _, hc, wc, _ = h.shape
            spatial = self.up_levels[f"spatial_{i}"]
            temporal = (
                self.up_levels[f"temporal_{i}"]
                if f"temporal_{i}" in self.up_levels
                else [None] * len(spatial)
            )
            for block_idx, (t_block, s_block) in enumerate(zip(temporal, spatial)):
                if t_block is not None:
                    h = einops.rearrange(h, "B T H W C -> (B H W) T C")
                    key = f"up_levels.temporal_{i}.{block_idx}"
                    h, new_cache[key] = t_block.forward_stream(h, old_cache.pop(key, None))
                    h = einops.rearrange(h, "(B H W) T C -> (B T) H W C", B=batch, H=hc, W=wc)
                else:
                    h = einops.rearrange(h, "B T H W C -> (B T) H W C")
                h = s_block(h, c_levels[i])
                h = einops.rearrange(h, "(B T) H W C -> B T H W C", B=batch, T=t)

        h = self.detokenizer(einops.rearrange(h, "B T H W C -> (B T) H W C"))
        h = einops.rearrange(h, "(B T) C H W -> B C T H W", B=batch, T=t)
        if old_cache:
            raise ValueError(f"unused temporal KV cache keys: {sorted(old_cache)}")
        return h, new_cache


# ---------------------------------------------------------------------------------------------
# Tokenizer interface
# ---------------------------------------------------------------------------------------------


@contextlib.contextmanager
def full_fp32_math():
    """Run CUDA matmuls and cuDNN convolutions in full fp32 (TF32 off); restore the flags on exit.

    The reference turns TF32 off for both before it builds the LiDAR VAE and never turns it back
    on (omni_mot_model.py:355-362 and :379-380), so its fp32 encode and decode never use TF32.
    Here only the LiDAR VAE calls are scoped, so other components keep the process settings.
    """
    matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
    saved = (matmul.allow_tf32, cudnn.allow_tf32)
    matmul.allow_tf32 = False
    cudnn.allow_tf32 = False
    try:
        yield
    finally:
        matmul.allow_tf32, cudnn.allow_tf32 = saved


def _per_frame_conv(conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    batch, t = x.shape[0], x.shape[2]
    y = conv(einops.rearrange(x, "B C T H W -> (B T) C H W"))
    return einops.rearrange(y, "(B T) C H W -> B C T H W", B=batch, T=t)


class Cosmos3LidarVAE(nn.Module):
    """LiDAR VAE of Cosmos3-Nano-Transfer-Auto: metric range video <-> normalized latent.

    Mirrors ``LidarTokenizerV1Interface`` (reference lidar_tokenizer_v1.py:108-555) with the
    checkpoint config: fp32, posterior mean, validity mask applied at decode, streaming encode and
    decode. ``state_dict()`` keys equal the checkpoint keys exactly (network weights, the
    ``coords`` / RoPE-frequency buffers and ``latent_mean`` / ``latent_std``).
    """

    def __init__(self, config: LidarVAEConfig):
        super().__init__()
        self.config = config
        z_dim = config.z_dim
        self.register_buffer("coords", generate_polar_coords(*config.resolution))
        self.encoder = LidarVAEEncoder(config)
        self.quant_conv = nn.Conv2d(z_dim * 2, z_dim * 2, 1)
        self.post_quant_conv = nn.Conv2d(z_dim, z_dim, 1)
        self.decoder = LidarVAEDecoder(config)
        # Latent statistics ride in the checkpoint (reference lidar_tokenizer_v1.py:223-230).
        self.register_buffer("latent_mean", torch.zeros(1, z_dim, 1, 1, 1))
        self.register_buffer("latent_std", torch.ones(1, z_dim, 1, 1, 1))
        # Independent of torch's global default dtype (reference lidar_tokenizer_v1.py:221).
        self.to(dtype=LIDAR_VAE_DTYPE)

    # ----- construction / loading -----

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: str,
        subfolder: Optional[str] = "lidar_vae",
        device: Optional[torch.device] = None,
    ) -> "Cosmos3LidarVAE":
        """Build from ``<checkpoint_dir>/<subfolder>/{config.json, weights}`` and load strictly."""
        folder = os.path.join(checkpoint_dir, subfolder) if subfolder else checkpoint_dir
        with open(os.path.join(folder, CONFIG_NAME), "r") as f:
            config = LidarVAEConfig.from_dict(json.load(f))
        weights = os.path.join(folder, WEIGHTS_NAME)
        if not os.path.isfile(weights):
            raise FileNotFoundError(f"LiDAR VAE weights not found: {weights}")
        model = cls(config)
        model.load_checkpoint_state(load_file(weights, device="cpu"))
        model.eval().requires_grad_(False)
        if device is not None:
            model.to(device=device, dtype=LIDAR_VAE_DTYPE)
        return model

    def load_checkpoint_state(self, state: Mapping[str, torch.Tensor]) -> None:
        """Load a flat checkpoint mapping; every key must match a tensor here and vice versa."""
        own = self.state_dict()
        missing = sorted(set(own) - set(state))
        unexpected = sorted(set(state) - set(own))
        mismatched = {
            k: (tuple(state[k].shape), tuple(own[k].shape))
            for k in own.keys() & state.keys()
            if tuple(state[k].shape) != tuple(own[k].shape)
        }
        non_float = sorted(k for k in state if not torch.is_floating_point(state[k]))
        if missing or unexpected or mismatched or non_float:
            raise ValueError(
                "Incompatible LiDAR VAE checkpoint: "
                f"missing={missing}, unexpected={unexpected}, shape mismatch={mismatched}, "
                f"non-float={non_float}"
            )
        self.load_state_dict(state, strict=True)
        if not torch.all(self.latent_std > 0):
            raise ValueError("LiDAR VAE latent_std must be positive")

    # ----- frame bookkeeping -----

    @staticmethod
    def get_latent_num_frames(num_pixel_frames: int) -> int:
        """No temporal compression (reference lidar_tokenizer_v1.py:508-513)."""
        return num_pixel_frames

    @staticmethod
    def get_pixel_num_frames(num_latent_frames: int) -> int:
        return num_latent_frames

    @property
    def latent_channels(self) -> int:
        return self.config.z_dim

    # ----- encode -----

    def _check_pixel_input(self, video: torch.Tensor) -> None:
        expected = (LIDAR_CHANNELS, *self.config.resolution)
        if video.ndim != 5 or (video.shape[1], *video.shape[-2:]) != expected:
            raise ValueError(
                f"Expected LiDAR video [B,{expected[0]},T,{expected[1]},{expected[2]}], "
                f"got {tuple(video.shape)}"
            )

    def encode_posterior_mean(
        self,
        network_input: torch.Tensor,
        *,
        chunk_frames: int,
        context_frames: Optional[int],
    ) -> torch.Tensor:
        """Chunked streaming encode of network-space input to the posterior mean ``mu``.

        Reference ``TransformerVAE.encode_streaming`` / ``encode_stream``
        (transformer_vae.py:2045-2092): per chunk, trim the cache to the context, run the
        encoder with the cache, apply ``quant_conv`` per frame and keep the first ``z_dim``
        channels (the Gaussian mean, distributions.py:37-44).
        """
        if chunk_frames < 1:
            raise ValueError(f"chunk_frames must be positive, got {chunk_frames}")
        if context_frames is not None and context_frames < chunk_frames:
            raise ValueError(f"context_frames {context_frames} < chunk_frames {chunk_frames}")
        coords = self.coords.to(network_input)
        latents: List[torch.Tensor] = []
        cache: Optional[KVCache] = None
        for start in range(0, network_input.shape[2], chunk_frames):
            chunk = network_input[:, :, start : start + chunk_frames]
            cache = limit_streaming_cache(cache, context_frames, new_frames=chunk.shape[2])
            params, cache = self.encoder.forward_stream(chunk, coords, cache)
            params = _per_frame_conv(self.quant_conv, params)
            latents.append(params[:, : self.config.z_dim].contiguous())
        return torch.cat(latents, dim=2)

    @torch.no_grad()
    def encode(self, metric_lidar: torch.Tensor) -> torch.Tensor:
        """Metric ``[B, 3, S, H, W]`` LiDAR to the normalized latent ``[B, z_dim, S, H/16, W/16]``.

        Reference ``LidarTokenizerV1Interface.encode`` -> ``encode_streaming``
        (lidar_tokenizer_v1.py:301-359), in full fp32 (:func:`full_fp32_math`).
        """
        self._check_pixel_input(metric_lidar)
        video = metric_lidar.to(device=self.coords.device, dtype=LIDAR_VAE_DTYPE)
        network_input = metric_lidar_to_network(
            video, min_range=self.config.min_range_m, max_range=self.config.max_range_m
        )
        with full_fp32_math():
            mu = self.encode_posterior_mean(
                network_input,
                chunk_frames=self.config.streaming_chunk_frames,
                context_frames=self.config.streaming_context_frames,
            )
        return (mu - self.latent_mean) / self.latent_std

    # ----- decode -----

    def decode_network(
        self,
        latent: torch.Tensor,
        *,
        chunk_frames: int,
        context_frames: Optional[int],
    ) -> torch.Tensor:
        """Chunked streaming decode of an un-normalized latent to the raw network output.

        Reference ``TransformerVAE.decode_streaming`` / ``decode_stream``
        (transformer_vae.py:2166-2234). Output channels: normalized range, normalized intensity,
        validity logits.
        """
        if chunk_frames < 1:
            raise ValueError(f"chunk_frames must be positive, got {chunk_frames}")
        if context_frames is not None and context_frames < chunk_frames:
            raise ValueError(f"context_frames {context_frames} < chunk_frames {chunk_frames}")
        coords = self.coords.to(latent)
        outputs: List[torch.Tensor] = []
        cache: Optional[KVCache] = None
        for start in range(0, latent.shape[2], chunk_frames):
            chunk = latent[:, :, start : start + chunk_frames]
            cache = limit_streaming_cache(cache, context_frames, new_frames=chunk.shape[2])
            out, cache = self.decoder.forward_stream(
                _per_frame_conv(self.post_quant_conv, chunk), coords, cache
            )
            outputs.append(out)
        return torch.cat(outputs, dim=2)

    @torch.no_grad()
    def decode_raw(self, latent: torch.Tensor) -> torch.Tensor:
        """Normalized latent to raw decoder output ``[B, 3, S, H, W]`` (before validity).

        Runs in full fp32 (:func:`full_fp32_math`), like the reference decode.
        """
        latent_h, latent_w = self.config.latent_spatial
        if latent.ndim != 5 or (latent.shape[1], *latent.shape[-2:]) != (
            self.config.z_dim,
            latent_h,
            latent_w,
        ):
            raise ValueError(
                f"Expected LiDAR latent [B,{self.config.z_dim},S,{latent_h},{latent_w}], "
                f"got {tuple(latent.shape)}"
            )
        latent = latent.to(device=self.coords.device, dtype=LIDAR_VAE_DTYPE)
        with full_fp32_math():
            return self.decode_network(
                latent * self.latent_std + self.latent_mean,
                chunk_frames=self.config.streaming_chunk_frames,
                context_frames=self.config.streaming_context_frames,
            )

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Normalized latent to metric ``[B, 3, S, H, W]`` (range m, unit intensity, {0,1} mask).

        Reference ``LidarTokenizerV1Interface.decode`` -> ``decode_streaming``
        (lidar_tokenizer_v1.py:404-502) with ``apply_validity_mask=True``.
        """
        return network_lidar_to_metric(
            self.decode_raw(latent),
            min_range=self.config.min_range_m,
            max_range=self.config.max_range_m,
            validity_threshold=self.config.validity_threshold,
        )
