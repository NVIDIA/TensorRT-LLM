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
"""Range-view output of joint camera + LiDAR Cosmos3-Nano-Transfer-Auto generation.

The LiDAR VAE decodes the generated target to a float32 ``[1, 3, S, H, W_model]`` clip (metric
range, unit intensity, ``{0, 1}`` validity) on the model-width canvas. The range view returned in
the ``lidar`` output field is the clip on the sensor's semantic azimuth grid:

* ``range_m``: float32 ``[S, H, W_sem]`` filtered metric range, 0 on dropped rays;
* ``intensity``: float16 ``[S, H, W_sem]`` unit intensity, 0 on dropped rays;
* ``frame_ids``: int64 ``[S]`` source camera-frame ID of each sweep, strictly increasing.

:func:`lidar_range_view_tensors` builds them:

1. undo the circular azimuth padding (center crop to ``semantic_width``);
2. a ray is kept when its validity reaches the range projection's ``validity_threshold`` and its
   range is finite and within ``[min_range_m, max_range_m]``;
3. the range is filtered by a validity-aware bilateral filter (:class:`LidarRangeSmoothing`), which
   also drops rays its neighbours do not corroborate;
4. the range is clamped to ``[min_range_m, max_range_m]`` and zeroed on dropped rays; the intensity
   is clamped to ``[0, 1]``, zeroed on dropped or non-finite rays and stored as float16.

All constants of steps 1, 2 and 4 come from the checkpoint's ``lidar_vae/config.json``
``range_projection`` (:class:`~.lidar_inputs.LidarRangeProjection`).
"""

import contextlib
from dataclasses import dataclass
from typing import Dict, Iterator, Optional, Tuple

import torch
import torch.nn.functional as F

from .lidar_inputs import LidarRangeProjection
from .lidar_vae import LIDAR_CHANNELS

RANGE_VIEW_KEYS = ("range_m", "intensity", "frame_ids")

# Sweeps are filtered independently, in blocks of about this many window elements, which bounds
# the filter's peak memory without changing its result.
_WINDOW_ELEMENT_BUDGET = 16_000_000


@dataclass(frozen=True)
class LidarRangeSmoothing:
    """Validity-aware bilateral filter of a metric range map, applied before saving.

    Each kept ray becomes the weighted mean of the kept rays in its window; a neighbour's weight
    is a spatial Gaussian (``spatial_sigma`` pixels) times a range Gaussian of bandwidth
    ``range_sigma_m + range_sigma_ratio * range``. The window wraps in azimuth and is
    edge-padded in elevation. A ray whose neighbours (itself excluded) contribute less than
    ``min_neighbor_support`` total weight is dropped and keeps its input range. ``strength``
    interpolates between the input (0) and the filtered range (1).
    """

    azimuth_kernel_size: int = 5
    elevation_kernel_size: int = 1
    spatial_sigma: float = 1.5
    range_sigma_m: float = 0.2
    range_sigma_ratio: float = 0.03
    min_neighbor_support: float = 0.45
    strength: float = 1.0

    @property
    def window_size(self) -> int:
        """Rays in one window, the ray itself included."""
        return self.azimuth_kernel_size * self.elevation_kernel_size

    def __post_init__(self) -> None:
        if self.azimuth_kernel_size < 3 or self.azimuth_kernel_size % 2 == 0:
            raise ValueError(
                "azimuth_kernel_size must be an odd size of at least 3, got "
                f"{self.azimuth_kernel_size}"
            )
        if self.elevation_kernel_size < 1 or self.elevation_kernel_size % 2 == 0:
            raise ValueError(
                "elevation_kernel_size must be odd and at least 1, got "
                f"{self.elevation_kernel_size}"
            )
        if self.spatial_sigma <= 0.0:
            raise ValueError(f"spatial_sigma must be positive, got {self.spatial_sigma}")
        if self.range_sigma_m <= 0.0:
            raise ValueError(f"range_sigma_m must be positive, got {self.range_sigma_m}")
        if self.range_sigma_ratio < 0.0:
            raise ValueError(
                f"range_sigma_ratio must be non-negative, got {self.range_sigma_ratio}"
            )
        if not 0.0 <= self.min_neighbor_support <= self.window_size - 1:
            raise ValueError(
                f"min_neighbor_support must lie in [0, {self.window_size - 1}], got "
                f"{self.min_neighbor_support}"
            )
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError(f"strength must lie in [0, 1], got {self.strength}")


# The filter the saved range view is run through.
DEFAULT_RANGE_SMOOTHING = LidarRangeSmoothing()


@contextlib.contextmanager
def _single_host_thread(device: torch.device) -> Iterator[None]:
    """Run CPU intra-op work on one thread, so a CPU result does not depend on the thread count."""
    if device.type != "cpu":
        yield
        return
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _pad_range_window(value: torch.Tensor, *, pad_elevation: int, pad_azimuth: int) -> torch.Tensor:
    """Pad ``[N, 1, H, W]`` for a window read: azimuth wraps, elevation repeats the edge rows."""
    padded = F.pad(value, (pad_azimuth, pad_azimuth, 0, 0), mode="circular")
    if pad_elevation == 0:
        return padded
    return F.pad(padded, (0, 0, pad_elevation, pad_elevation), mode="replicate")


def _spatial_weights(
    elevation: int, azimuth: int, sigma: float, *, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Gaussian falloff over an ``elevation x azimuth`` window, flattened row-major."""
    rows = torch.arange(elevation, dtype=dtype, device=device) - elevation // 2
    columns = torch.arange(azimuth, dtype=dtype, device=device) - azimuth // 2
    squared = rows.reshape(-1, 1) ** 2 + columns.reshape(1, -1) ** 2
    return torch.exp(-squared / (2.0 * sigma**2)).reshape(-1)


def _smooth_range_sweeps(
    ranges: torch.Tensor, keep: torch.Tensor, *, smoothing: LidarRangeSmoothing
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Filter float32 ``[N, 1, H, W]`` sweeps against the bool keep-mask of the same shape."""
    elevation = smoothing.elevation_kernel_size
    azimuth = smoothing.azimuth_kernel_size
    window = smoothing.window_size

    def neighbourhood(value: torch.Tensor) -> torch.Tensor:
        """``[N, 1, H, W, window]``: each ray's window as a trailing axis."""
        return (
            _pad_range_window(value, pad_elevation=elevation // 2, pad_azimuth=azimuth // 2)
            .unfold(2, elevation, 1)
            .unfold(3, azimuth, 1)
            .reshape(*ranges.shape, window)
        )

    # Dropped rays carry no distance: their range reads 0 and their weight is 0.
    windows = neighbourhood(torch.where(keep, ranges, torch.zeros_like(ranges)))
    window_keep = neighbourhood(keep.to(ranges.dtype))

    sigma = (smoothing.range_sigma_m + smoothing.range_sigma_ratio * ranges.abs()).unsqueeze(-1)
    exponent = -0.5 * ((windows - ranges.unsqueeze(-1)) / sigma) ** 2
    with _single_host_thread(ranges.device):
        similarity = torch.exp(exponent)
    del exponent
    spatial = _spatial_weights(
        elevation, azimuth, smoothing.spatial_sigma, dtype=ranges.dtype, device=ranges.device
    )
    weights = window_keep * spatial * similarity

    total = weights.sum(dim=-1)
    filtered = (weights * windows).sum(dim=-1) / total.clamp_min(torch.finfo(ranges.dtype).tiny)

    # Support excludes the ray's own weight: its neighbours must corroborate it.
    support = total - weights[..., window // 2]
    kept = keep & (support >= smoothing.min_neighbor_support)

    smoothed = torch.lerp(ranges, filtered, smoothing.strength)
    return torch.where(kept, smoothed, ranges), kept


def smooth_metric_range(
    metric_range: torch.Tensor,
    valid: torch.Tensor,
    *,
    smoothing: LidarRangeSmoothing = DEFAULT_RANGE_SMOOTHING,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bilateral-filter a metric range map ``[..., H, W]``; returns the ranges and the kept mask.

    Raises:
        ValueError: on mismatched shapes, fewer than two dimensions, or a width narrower than
            the azimuth window.
    """
    if metric_range.shape != valid.shape:
        raise ValueError(
            "Expected matching range and validity shapes, got "
            f"{metric_range.shape} and {valid.shape}"
        )
    if metric_range.ndim < 2:
        raise ValueError(
            f"Expected a range map with [...,H,W] axes, got {tuple(metric_range.shape)}"
        )
    height, width = metric_range.shape[-2:]
    if width < smoothing.azimuth_kernel_size:
        raise ValueError(
            f"Azimuth width {width} is narrower than the {smoothing.azimuth_kernel_size}-column "
            "window"
        )

    leading = metric_range.shape[:-2]
    ranges = metric_range.reshape(-1, 1, height, width).float()
    keep = valid.reshape(-1, 1, height, width)
    block = max(1, _WINDOW_ELEMENT_BUDGET // (height * width * smoothing.window_size))
    smoothed_blocks = []
    kept_blocks = []
    for start in range(0, ranges.shape[0], block):
        smoothed_block, kept_block = _smooth_range_sweeps(
            ranges[start : start + block], keep[start : start + block], smoothing=smoothing
        )
        smoothed_blocks.append(smoothed_block)
        kept_blocks.append(kept_block)
    smoothed = torch.cat(smoothed_blocks) if len(smoothed_blocks) > 1 else smoothed_blocks[0]
    kept = torch.cat(kept_blocks) if len(kept_blocks) > 1 else kept_blocks[0]
    return (
        smoothed.reshape(*leading, height, width).to(dtype=metric_range.dtype),
        kept.reshape(*leading, height, width),
    )


def crop_to_semantic_width(video: torch.Tensor, *, semantic_width: int) -> torch.Tensor:
    """Undo symmetric circular azimuth padding: center-crop ``[..., W]`` to ``semantic_width``.

    Raises:
        ValueError: when ``W`` is narrower than ``semantic_width`` or exceeds it by an odd count.
    """
    width = int(video.shape[-1])
    if width < semantic_width or (width - semantic_width) % 2:
        raise ValueError(
            f"Cannot crop a {width}-column range view to semantic width {semantic_width}: the "
            "model width must be the semantic width plus an even circular padding"
        )
    crop_each = (width - semantic_width) // 2
    if crop_each == 0:
        return video
    return video[..., crop_each : crop_each + semantic_width]


def _check_frame_ids(frame_ids: Optional[torch.Tensor], num_sweeps: int) -> torch.Tensor:
    if frame_ids is None:
        raise ValueError("frame_ids are required for generated LiDAR artifacts")
    frame_ids = frame_ids.detach().to(device="cpu", dtype=torch.int64).contiguous()
    if frame_ids.ndim != 1 or frame_ids.shape[0] != num_sweeps:
        raise ValueError(f"frame_ids must have shape [{num_sweeps}], got {tuple(frame_ids.shape)}")
    if frame_ids.numel() > 1 and not bool(torch.all(frame_ids[1:] > frame_ids[:-1])):
        raise ValueError("frame_ids must be strictly increasing")
    return frame_ids


def lidar_range_view_tensors(
    lidar: torch.Tensor,
    projection: LidarRangeProjection,
    frame_ids: Optional[torch.Tensor],
    *,
    smoothing: Optional[LidarRangeSmoothing] = DEFAULT_RANGE_SMOOTHING,
) -> Dict[str, torch.Tensor]:
    """The saved range view of a decoded clip, as CPU tensors keyed by :data:`RANGE_VIEW_KEYS`.

    Args:
        lidar: float ``[1, 3, S, H, W_model]`` LiDAR VAE decode (metric range, unit intensity,
            validity). The filter runs on its device.
        projection: range-view canvas, metric span and validity cut of the checkpoint.
        frame_ids: ``[S]`` source camera-frame IDs, strictly increasing.
        smoothing: range filter; ``None`` saves the unfiltered range.

    Returns:
        ``range_m`` float32 ``[S, H, W_sem]``, ``intensity`` float16 ``[S, H, W_sem]`` and
        ``frame_ids`` int64 ``[S]``, contiguous, on the CPU.

    Raises:
        ValueError: on a clip that is not ``[1, 3, S, H, W]``, missing ``frame_ids``, ``frame_ids``
            that are not ``[S]`` or not strictly increasing, or a width that cannot be cropped.
    """
    if lidar.ndim != 5 or lidar.shape[0] != 1 or lidar.shape[1] != LIDAR_CHANNELS:
        raise ValueError(f"Expected decoded LiDAR [1,3,T,H,W], got {tuple(lidar.shape)}")
    frame_ids = _check_frame_ids(frame_ids, int(lidar.shape[2]))
    semantic = crop_to_semantic_width(lidar[0], semantic_width=projection.semantic_width)
    range_m = semantic[0].detach().float()
    intensity = semantic[1].detach().float()
    validity = semantic[2].detach().float() >= projection.validity_threshold
    validity &= torch.isfinite(range_m)
    validity &= (range_m >= projection.min_range_m) & (range_m <= projection.max_range_m)
    if smoothing is not None:
        # On the semantic grid: the filter's azimuth wrap joins the sensor's first and last
        # columns only once the padding is removed.
        range_m, validity = smooth_metric_range(range_m, validity, smoothing=smoothing)
    # The filter can move a boundary range one float32 ULP outside the span.
    range_m = range_m.clamp(min=projection.min_range_m, max=projection.max_range_m)
    range_m = torch.where(validity, range_m, torch.zeros_like(range_m)).cpu().contiguous()
    intensity = torch.where(
        validity & torch.isfinite(intensity), intensity.clamp(0.0, 1.0), torch.zeros_like(intensity)
    ).cpu()
    intensity = intensity.to(dtype=torch.float16).contiguous()
    return {"range_m": range_m, "intensity": intensity, "frame_ids": frame_ids}


__all__ = [
    "DEFAULT_RANGE_SMOOTHING",
    "RANGE_VIEW_KEYS",
    "LidarRangeSmoothing",
    "crop_to_semantic_width",
    "lidar_range_view_tensors",
    "smooth_metric_range",
]
