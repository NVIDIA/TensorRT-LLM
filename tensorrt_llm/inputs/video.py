# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The video frame plan that the media loader and the model processors share."""

import copy
import inspect
import math
import operator
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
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
    # Higher rates cannot reduce the count and can overflow the multiplication.
    # Keep the original rounding when the rates are equal.
    if 0 < fps <= source_fps:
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


@dataclass(frozen=True)
class VideoSource:
    """The source timeline that frame indices refer to."""

    total_num_frames: int
    fps: Optional[float]
    duration: Optional[float] = None
    # None for an encoded file. Otherwise the source indices of the delivered frames.
    available: Optional[tuple[int, ...]] = None


def _sampling_patch_size(component: Any) -> int | None:
    sample = getattr(component, "sample_frames", None)
    if sample is not None and "temporal_patch_size" in inspect.signature(sample).parameters:
        return component.temporal_patch_size
    return None


class VideoFrameSampler:
    """A model's frame rule. The default runs the checkpoint's HF ``sample_frames``.

    The rule runs on a copy of the HF video processor, with the request's options in HF
    meanings. The frame cap lowers the rule's own ``max_frames`` and ``num_frames``, so the
    rule still places the frames. A rate needs the source clock: a clip whose record has
    neither FPS nor duration keeps its frames, unless the HF rule has a default clock. Declare
    only a rule whose cost scales with the frames it selects: the source frame count comes
    from the container header.
    """

    def __init__(self, *, default_enabled: Optional[bool] = None) -> None:
        # None follows the checkpoint's do_sample_frames.
        self.default_enabled = default_enabled

    def select(
        self, video_processor: Any, spec: VideoSamplingSpec, source: VideoSource, cap: int
    ) -> list[int]:
        from transformers.video_processing_utils import BaseVideoProcessor
        from transformers.video_utils import VideoMetadata

        component = copy.copy(video_processor)
        num_frames, fps = spec.num_frames, spec.fps
        if num_frames is None and fps is None:
            num_frames = getattr(component, "num_frames", None)
            fps = None if num_frames is not None else getattr(component, "fps", None)
        # A target of one kind replaces the checkpoint's target of the other kind.
        component.num_frames, component.fps = num_frames, fps
        if hasattr(component, "max_frames"):
            max_frames = spec.max_frames or component.max_frames
            component.max_frames = cap if max_frames is None else min(max_frames, cap)
            min_frames = spec.min_frames or getattr(component, "min_frames", None)
            if min_frames is not None:
                component.min_frames = min(min_frames, component.max_frames)
        if num_frames is None and fps is None:
            num_frames = cap
        elif num_frames is not None:
            num_frames = min(num_frames, cap)
        sample = component.sample_frames
        if type(component).sample_frames is BaseVideoProcessor.sample_frames:
            # HF's uniform sampler: count the frames here, within the cap.
            if num_frames is None and source.fps:
                num_frames = int(min(source.total_num_frames / source.fps * fps, cap))
        elif num_frames is not None and (patch := _sampling_patch_size(component)):
            # This rule rounds a frame count to whole temporal patches. Round within the cap.
            num_frames = min(round(num_frames / patch), cap // patch) * patch
        metadata = VideoMetadata(total_num_frames=source.total_num_frames, fps=source.fps)
        try:
            if num_frames is None:
                indices = sample(metadata=metadata, fps=fps)
            else:
                indices = sample(metadata=metadata, num_frames=num_frames)
        except ZeroDivisionError:
            # The rule rounded its frame count to zero. Deliver the first frame.
            return [0]
        except ValueError:
            if num_frames is not None or source.fps or source.available is None:
                raise
            # The rule has no default clock for a rate. Keep the clip's frames.
            return list(source.available)
        # A float step can emit the source end as one frame more than the rule counted.
        selected = [i for i in map(int, indices) if i < source.total_num_frames]
        return selected[: num_frames or cap]


def plan_video_frames(
    video_processor: Any,
    sampler: Optional[VideoFrameSampler],
    spec: VideoSamplingSpec,
    source: VideoSource,
    cap: int,
) -> list[int]:
    """The one decision of which source frames a clip delivers, at most ``cap``.

    The loader calls it before decoding a file. ``prepare_video_inputs`` calls it on a
    complete clip that arrives decoded. Without a model rule, or with sampling off, a file gets
    the loader's uniform schedule and a clip keeps its delivered frames.
    """
    if not _sampling_on(video_processor, sampler, spec):
        if source.available is None:
            return uniform_video_frame_indices(source.total_num_frames, cap)
        return list(source.available)
    assert sampler is not None
    indices = sampler.select(video_processor, spec, source, cap)
    validate_video_frame_indices(indices, source.total_num_frames, cap)
    return indices


def _sampling_on(
    video_processor: Any, sampler: Optional[VideoFrameSampler], spec: VideoSamplingSpec
) -> bool:
    return (
        sampler is not None
        and video_processor is not None
        and spec.enabled(video_processor, sampler.default_enabled)
    )


@dataclass(frozen=True)
class _EncodedVideoFramePlan:
    video_processor: Any
    sampler: VideoFrameSampler
    spec: VideoSamplingSpec
    record: Mapping[str, Any]

    def _first_excess_count(self, limit: int) -> int:
        # A rule that rounds down to whole temporal patches can hide a one-frame excess.
        patch = _sampling_patch_size(self.video_processor) or 1
        return (limit // patch + 1) * patch

    def __call__(self, total_num_frames: int, source_fps: Optional[float], cap: int) -> list[int]:
        # Apply the request clock only if the record describes the source frames.
        header = {"total_num_frames": total_num_frames, "fps": source_fps}
        if not _names_source_frames(self.record, header, total_num_frames):
            header = _apply_video_metadata(header, self.record, total_num_frames)
        fps, duration = _source_clock(header, total_num_frames)
        duration = duration or (total_num_frames / fps if fps else None)
        source = VideoSource(total_num_frames, fps, duration)
        return plan_video_frames(self.video_processor, self.sampler, self.spec, source, cap)


def bind_video_frame_plan(
    video_processor: Any,
    sampler: Optional[VideoFrameSampler],
    spec: VideoSamplingSpec,
    clip: int = 0,
) -> Optional[Callable[[int, Optional[float], int], list[int]]]:
    """The loader's selector for the request's video at position ``clip``.

    None keeps the loader's uniform schedule.
    """
    if not _sampling_on(video_processor, sampler, spec):
        return None
    records = video_metadata_records(spec.video_metadata or [], None)
    record = records[clip] if clip < len(records) else {}
    return _EncodedVideoFramePlan(video_processor, sampler, spec, record)


def _source_clock(record: Mapping[str, Any], total: int) -> tuple[Any, Any]:
    """The FPS and the duration that a record gives a source of ``total`` frames."""
    fps = record.get("fps")
    duration = record.get("duration")
    if duration is not None and (not math.isfinite(duration) or duration <= 0):
        raise ValueError("Video duration must be finite and positive")
    if fps is None and duration is not None:
        fps = total / duration
    if fps is not None and (not math.isfinite(fps) or fps <= 0):
        raise ValueError("Video source FPS must be finite and positive")
    return fps, duration


def _source_count(record: Mapping[str, Any], count: int) -> Any:
    """The source frame count that a record gives a clip of ``count`` delivered frames."""
    total = record.get("total_num_frames")
    indices = record.get("frames_indices")
    if total is None and indices is not None:
        # Without a source count, the clip ends at its last delivered frame.
        total = max([count, *(operator.index(i) + 1 for i in indices)])
    return count if total is None else total


def _source_metadata(record: Mapping[str, Any], count: int) -> dict[str, Any]:
    total = operator.index(_source_count(record, count))
    indices = record.get("frames_indices")
    if total <= 0 or count <= 0:
        raise ValueError("Video source and delivered frame counts must be positive")
    fps, duration = _source_clock(record, total)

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


def video_metadata_records(records: Any, count: Optional[int]) -> Sequence[Mapping[str, Any]]:
    """Align a single record, a sequence or a batch of sequences to the input clips.

    ``count`` is None while the clips are not loaded.
    """
    if records is None:
        records = [{} for _ in range(count)]
    elif isinstance(records, Mapping):
        records = [records]
    elif not isinstance(records, Sequence) or isinstance(records, (bytes, str)):
        raise ValueError("video_metadata must be a mapping or a sequence of records")
    elif records and isinstance(records[0], (list, tuple)):
        records = [record for batch in records for record in batch]
    if count is not None and len(records) != count:
        raise ValueError(f"video_metadata has {len(records)} records for {count} videos")
    if not all(isinstance(record, Mapping) for record in records):
        raise ValueError("Each video_metadata record must be a mapping")
    return records


def _names_source_frames(
    record: Mapping[str, Any], attached: Mapping[str, Any], count: int
) -> bool:
    """Whether a request record names other source frames than the decoder's record."""
    total = record.get("total_num_frames")
    return record.get("frames_indices") is not None or (
        total is not None and total != _source_count(attached, count)
    )


def _apply_video_metadata(
    attached: Mapping[str, Any], record: Mapping[str, Any], count: int
) -> Mapping[str, Any]:
    """Replace the decoder's record only when the request names its source frames.

    A record that repeats the source frame count of the clip's ``count`` frames keeps the
    decoder's source indices and, unless it gives a clock, the decoder's clock.
    """
    if _names_source_frames(record, attached, count):
        return record
    given = {key: value for key, value in record.items() if value is not None}
    merged = dict(attached)
    if "fps" in given or "duration" in given:
        # The decoder derived its duration from its FPS. Replace the clock as a unit.
        merged.pop("fps", None)
        merged.pop("duration", None)
    return {**merged, **given}


def _plan_decoded_frames(
    video_processor: Any,
    sampler: Optional[VideoFrameSampler],
    spec: VideoSamplingSpec,
    source: Mapping[str, Any],
    delivered: tuple[int, ...],
    original_count: Optional[int],
) -> list[int]:
    """Select positions in the delivered pixels, keeping the source clock for timestamps."""
    count = len(delivered)
    fps = source["fps"]
    duration = source["duration"]
    # Legacy sparse arrays without indices have a normalized local frame count.
    legacy_sparse = original_count is not None and original_count != source["total_num_frames"]
    if legacy_sparse or tuple(source["frames_indices"]) != delivered:
        # Sparse frames represent the source duration. Keep them unless a request
        # sets a target or the clip exceeds the model's frame limit.
        limit = spec.max_frames or getattr(video_processor, "max_frames", None)
        if spec.num_frames is None and spec.fps is None and (not limit or count <= limit):
            return list(delivered)
        # A loader may already have applied this rule, including temporal padding.
        # Replaying it on the shorter timeline can replace or drop those frames.
        total = source["total_num_frames"]
        if fps and total > count and _sampling_on(video_processor, sampler, spec):
            original = VideoSource(total, fps, duration or total / fps)
            if (
                plan_video_frames(video_processor, sampler, spec, original, count)
                == source["frames_indices"]
            ):
                return list(delivered)
        if duration is None and fps:
            duration = source["total_num_frames"] / fps
        if duration:
            fps = count / duration
    elif source["total_num_frames"] > count:
        # Consecutive frames starting at zero cover only a prefix of the source.
        duration = count / fps if fps else None
    elif duration is None and fps:
        duration = count / fps

    clip = VideoSource(count, fps, duration, available=delivered)
    return plan_video_frames(video_processor, sampler, spec, clip, count)


def prepare_video_inputs(
    videos: Sequence[VideoData],
    kwargs: Mapping[str, Any],
    video_processor: Any = None,
    sampler: Optional[VideoFrameSampler] = None,
) -> tuple[list, dict[str, Any]]:
    """Select decoded frames and map their positions back to the source timeline.

    Return the frames and the HF processor kwargs: source records as ``video_metadata`` and
    ``do_sample_frames=False``, so the HF processor does not sample again.
    """
    spec = VideoSamplingSpec.from_kwargs(kwargs)
    records = spec.video_metadata
    if records is None:
        records = video_metadata_records(
            [getattr(video, "metadata", {}) for video in videos], len(videos)
        )
    else:
        records = [
            _apply_video_metadata(
                getattr(video, "metadata", None) or {}, record, len(getattr(video, "frames", video))
            )
            for video, record in zip(videos, video_metadata_records(records, len(videos)))
        ]
    frames = []
    metadata = []
    for video, record in zip(videos, records):
        pixels = getattr(video, "frames", video)
        count = len(pixels)
        source = _source_metadata(record, count)
        delivered = tuple(range(count))
        positions = _plan_decoded_frames(
            video_processor, sampler, spec, source, delivered, record.get("total_num_frames")
        )
        if tuple(positions) != delivered:
            if isinstance(pixels, (np.ndarray, torch.Tensor)):
                pixels = pixels[positions]
            else:
                pixels = [pixels[i] for i in positions]
            source["frames_indices"] = [source["frames_indices"][i] for i in positions]
        frames.append(pixels)
        metadata.append(source)

    result = video_processor_options(kwargs)
    scope = result
    if isinstance(kwargs.get("videos_kwargs"), Mapping):
        scope = result.setdefault("videos_kwargs", {})
    scope.update(video_metadata=metadata, do_sample_frames=False)
    return frames, result
