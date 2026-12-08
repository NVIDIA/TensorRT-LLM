# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source timing for model processors that consume sampled video frames."""

import math
import operator
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from itertools import pairwise
from typing import Any, Optional

import numpy as np
import torch

from .multimodal_data import VideoData

_SAMPLING_KEYS = (
    "do_sample_frames",
    "fps",
    "num_frames",
    "min_frames",
    "max_frames",
    "video_metadata",
)


def _positive_int(value: Any, name: str) -> Optional[int]:
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
        raise ValueError(f"Video sampling {name} must be a positive integer")
    return value


@dataclass(frozen=True)
class VideoSamplingSpec:
    """The video sampling options of ``mm_processor_kwargs``, read once with HF meanings.

    Each option is given directly or in ``videos_kwargs``, not both. A null ``videos_kwargs``
    is omitted, and a null ``do_sample_frames`` turns sampling off.
    """

    do_sample_frames: Optional[bool] = None
    num_frames: Optional[int] = None
    fps: Optional[float] = None
    min_frames: Optional[int] = None
    max_frames: Optional[int] = None
    video_metadata: Any = None

    @classmethod
    def from_kwargs(cls, kwargs: Optional[Mapping[str, Any]]) -> "VideoSamplingSpec":
        kwargs = kwargs or {}
        nested = kwargs.get("videos_kwargs")
        if nested is None:
            nested = {}
        elif not isinstance(nested, Mapping):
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
            # An integer too large for a float is not finite either.
            if fps is not None and (
                isinstance(fps, bool)
                or not isinstance(fps, (int, float))
                or not 0 < fps <= sys.float_info.max
            ):
                raise ValueError("Video sampling fps must be finite and positive")
            _positive_int(options.get("num_frames"), "num_frames")
            if options.get("num_frames") is not None and fps is not None:
                raise ValueError("Specify only one of fps and num_frames for video sampling")
        min_frames = _positive_int(options.get("min_frames"), "min_frames")
        max_frames = _positive_int(options.get("max_frames"), "max_frames")
        if min_frames is not None and max_frames is not None and min_frames > max_frames:
            raise ValueError("Video sampling min_frames must not exceed max_frames")
        return cls(**options)

    def enabled(self, video_processor: Any, default: Optional[bool] = None) -> bool:
        """The one on/off decision for model sampling.

        An explicit flag decides, then a request target turns sampling on, then ``default``
        (the model's declaration), then the checkpoint's ``do_sample_frames``.
        """
        if self.do_sample_frames is not None:
            return self.do_sample_frames
        if self.fps is not None or self.num_frames is not None:
            return True
        if default is not None:
            return default
        return bool(getattr(video_processor, "do_sample_frames", False))

    def cache_key(self) -> dict[str, Any]:
        """The set sampling options by name, wherever the request put them.

        ``video_metadata`` is left out: it describes single clips.
        """
        return {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name != "video_metadata" and getattr(self, f.name) is not None
        }


def video_processor_options(kwargs: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """``mm_processor_kwargs`` without the sampling options.

    A ``videos_kwargs`` mapping stays, even when empty, while other options remain: HF then
    applies none of the direct options to videos.
    """
    result = {key: value for key, value in (kwargs or {}).items() if key not in _SAMPLING_KEYS}
    nested = result.pop("videos_kwargs", None)
    if nested is not None:
        nested = {key: value for key, value in nested.items() if key not in _SAMPLING_KEYS}
        if nested or result:
            result["videos_kwargs"] = nested
    return result


def video_frame_budget(
    total_num_frames: int, source_fps: float, num_frames: int, fps: float
) -> int:
    """The most frames the loader decodes under ``media_io_kwargs.video``.

    ``num_frames`` caps the count and ``fps`` caps the frames per source second. A value of
    zero or less sets no cap. The budget is at least one frame.
    """
    budget = min(num_frames, total_num_frames) if num_frames > 0 else total_num_frames
    if fps > 0:
        budget = min(budget, math.floor(total_num_frames / source_fps * fps))
    return max(1, budget)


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
    selector: Callable[[Any, VideoSamplingSpec, int, float | None, int], list[int]] | None = None,
) -> tuple[list, dict[str, Any]]:
    """Select within the delivered frame count of a full clip and preserve sparse clips."""
    spec = VideoSamplingSpec.from_kwargs(kwargs)
    records = spec.video_metadata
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
            and spec.enabled(video_processor)
            and record.get("total_num_frames") in (None, count)
            and all(index == i for i, index in enumerate(source["frames_indices"]))
        ):
            indices = selector(
                video_processor, replace(spec, video_metadata=source), count, source["fps"], count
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

    result = video_processor_options(kwargs)
    scope = result
    if isinstance(kwargs.get("videos_kwargs"), Mapping):
        scope = result.setdefault("videos_kwargs", {})
    scope.update(video_metadata=metadata, do_sample_frames=False)
    return frames, result
