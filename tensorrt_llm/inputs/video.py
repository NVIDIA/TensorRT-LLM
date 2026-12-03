# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source timing for model processors that consume sampled video frames."""

import math
import operator
from collections.abc import Callable, Mapping, Sequence
from itertools import pairwise
from typing import Any

import numpy as np
import torch

from .multimodal_data import VideoData

_SAMPLING_KEYS = (
    "do_sample_frames",
    "fps",
    "num_frames",
    "min_frames",
    "max_frames",
    "temporal_patch_size",
    "video_metadata",
)


def video_sampling_options(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Read sampling controls from either HF scope. Resize options keep their original scope."""
    nested = kwargs.get("videos_kwargs", {})
    if not isinstance(nested, Mapping):
        raise ValueError("videos_kwargs must be a mapping")
    options = {}
    for key in _SAMPLING_KEYS:
        if key in kwargs and key in nested:
            raise ValueError(f"{key} was specified both directly and in videos_kwargs")
        if key in nested:
            options[key] = nested[key]
        elif key in kwargs:
            options[key] = kwargs[key]
    if "do_sample_frames" in options:
        enabled = options["do_sample_frames"]
        if enabled is not None and not isinstance(enabled, bool):
            raise ValueError("Video do_sample_frames must be a boolean or null")
        options["do_sample_frames"] = bool(enabled)
    if options.get("do_sample_frames") is not False:
        fps = options.get("fps")
        count = options.get("num_frames")
        if fps is not None and (
            isinstance(fps, bool)
            or not isinstance(fps, (int, float))
            or not math.isfinite(fps)
            or fps <= 0
        ):
            raise ValueError("Video sampling fps must be finite and positive")
        if count is not None and (
            isinstance(count, bool) or not isinstance(count, int) or count <= 0
        ):
            raise ValueError("Video sampling num_frames must be a positive integer")
        if count is not None and fps is not None:
            raise ValueError("Specify only one of fps and num_frames for video sampling")
    for key in ("min_frames", "max_frames"):
        limit = options.get(key)
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0
        ):
            raise ValueError(f"Video sampling {key} must be a positive integer")
    min_frames, max_frames = options.get("min_frames"), options.get("max_frames")
    if min_frames is not None and max_frames is not None and min_frames > max_frames:
        raise ValueError("Video sampling min_frames must not exceed max_frames")
    return options


def video_sampling_enabled(video_processor: Any, options: Mapping[str, Any]) -> bool:
    """An explicit sampling flag takes precedence over targets and the checkpoint default."""
    return options.get(
        "do_sample_frames",
        options.get("fps") is not None
        or options.get("num_frames") is not None
        or getattr(video_processor, "do_sample_frames", False),
    )


def uniform_video_frame_indices(total: int, count: int) -> list[int]:
    return np.linspace(0, total - 1, count, dtype=int).tolist()


def validate_video_frame_indices(indices: list[int], frame_count: int, frame_budget: int) -> None:
    """Require a nonempty, bounded, nondecreasing schedule. Repeated frames are allowed."""
    if not 0 < len(indices) <= frame_budget:
        raise ValueError(f"Video frame selection must return between 1 and {frame_budget} indices.")
    if any(
        isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < frame_count for i in indices
    ) or any(a > b for a, b in pairwise(indices)):
        raise ValueError("Selected video frame indices must be ordered integers within the source.")


def _source_metadata(record: Mapping[str, Any], count: int) -> dict[str, Any]:
    total = record.get("total_num_frames")
    indices = record.get("frames_indices")
    if total is not None:
        total = operator.index(total)
    elif indices is not None:
        # Without a source count, the clip ends at its last delivered frame.
        total = max([count, *(operator.index(i) + 1 for i in indices)])
    else:
        total = count
    fps = record.get("fps")
    duration = record.get("duration")
    if total <= 0 or count <= 0:
        raise ValueError("Video source and delivered frame counts must be positive")
    if duration is not None and (not math.isfinite(duration) or duration <= 0):
        raise ValueError("Video duration must be finite and positive")
    if fps is None and duration is not None:
        fps = total / duration
    if fps is not None and (not math.isfinite(fps) or fps <= 0):
        raise ValueError("Video source FPS must be finite and positive")

    if indices is None:
        if total != count:
            # Legacy sparse arrays carry only their duration. Use a uniform local timeline.
            fps = (fps or 24.0) * count / total
            total = count
        indices = list(range(count))
    else:
        if len(indices) != count:
            raise ValueError(
                f"video_metadata has {len(indices)} frame indices for {count} delivered frames"
            )
        indices = [operator.index(i) for i in indices]
        if any(i < 0 or i >= total for i in indices):
            raise ValueError("video_metadata frame index outside the source frame count")

    return {
        **{key: record[key] for key in ("width", "height", "video_backend") if key in record},
        "total_num_frames": total,
        "fps": fps,
        "duration": duration,
        "frames_indices": indices,
    }


def video_metadata_records(records: Any, count: int) -> Sequence[Mapping[str, Any]]:
    """Align a single record, a sequence or a batch of sequences to the input clips."""
    if records is None:
        records = [{} for _ in range(count)]
    elif isinstance(records, Mapping):
        records = [records]
    elif not isinstance(records, Sequence) or isinstance(records, (bytes, str)):
        raise ValueError("video_metadata must be a mapping or a sequence of records")
    elif records and isinstance(records[0], (list, tuple)):
        records = [record for batch in records for record in batch]
    if len(records) != count:
        raise ValueError(f"video_metadata has {len(records)} records for {count} videos")
    if not all(isinstance(record, Mapping) for record in records):
        raise ValueError("Each video_metadata record must be a mapping")
    return records


def _apply_video_metadata(
    attached: Mapping[str, Any], record: Mapping[str, Any]
) -> Mapping[str, Any]:
    """Replace the decoder's record only when the request names its source frames."""
    given = {key: value for key, value in record.items() if value is not None}
    if "total_num_frames" in given or "frames_indices" in given:
        return record
    merged = dict(attached)
    if "fps" in given or "duration" in given:
        # The decoder derived its duration from its FPS. Replace the clock as a unit.
        merged.pop("fps", None)
        merged.pop("duration", None)
    return {**merged, **given}


def prepare_video_inputs(
    videos: Sequence[VideoData],
    kwargs: Mapping[str, Any],
    video_processor: Any = None,
    selector: Callable[[Any, dict[str, Any], int, float | None, int], list[int]] | None = None,
) -> tuple[list, dict[str, Any]]:
    """Select within the delivered frame count of a full clip and preserve sparse clips."""
    options = video_sampling_options(kwargs)
    records = options.get("video_metadata")
    if records is None:
        records = video_metadata_records(
            [getattr(video, "metadata", {}) for video in videos], len(videos)
        )
    else:
        records = [
            _apply_video_metadata(getattr(video, "metadata", None) or {}, record)
            for video, record in zip(videos, video_metadata_records(records, len(videos)))
        ]
    frames = []
    metadata = []
    for video, record in zip(videos, records):
        pixels = getattr(video, "frames", video)
        count = len(pixels)
        source = _source_metadata(record, count)
        if (
            selector is not None
            and video_sampling_enabled(video_processor, options)
            and record.get("total_num_frames") in (None, count)
            and all(index == i for i, index in enumerate(source["frames_indices"]))
        ):
            indices = selector(
                video_processor, {**options, "video_metadata": source}, count, source["fps"], count
            )
            validate_video_frame_indices(indices, count, count)
            if indices != source["frames_indices"]:
                if isinstance(pixels, (np.ndarray, torch.Tensor)):
                    pixels = pixels[indices]
                else:
                    pixels = [pixels[i] for i in indices]
            source["frames_indices"] = indices
        frames.append(pixels)
        metadata.append(source)

    result = dict(kwargs)
    scope = result
    if "videos_kwargs" in result:
        scope = dict(result["videos_kwargs"])
        result["videos_kwargs"] = scope
        for key in _SAMPLING_KEYS:
            if key in result and key != "temporal_patch_size":
                scope[key] = result.pop(key)
    scope.pop("num_frames", None)
    scope.pop("fps", None)
    scope.update(video_metadata=metadata, do_sample_frames=False)
    return frames, result
