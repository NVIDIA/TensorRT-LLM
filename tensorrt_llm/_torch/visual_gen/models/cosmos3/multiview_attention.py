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
"""Decomposed multiview generation attention of the Cosmos3 camera-rig checkpoints.

The generation stream of a multiview sample is ``[control item(s) | target item]`` for
transfer and ``[target item]`` for a sample without controls (no control item); each item is
camera-major (camera, then latent frame, then the patches of a frame). The captions are one
per camera, in camera order. Under the ``decomposed`` scope with ``control_attends_sensor`` a
generation query reaches, within its sample:

* the caption of its own camera;
* every token of its own camera, control (when present) and target, at every frame;
* for a target (sensor) query only: the target tokens of every OTHER camera whose frame
  capture time lies in the cross-view window relative to the query's frame.

No other key. The attention runs as two passes over disjoint key sets, merged by
log-sum-exp, which equals attention over their union:

* **same view**: per camera, all of that camera's generation queries against its caption and
  its own control and target tokens (one gather per camera). With ``control_attends_sensor``
  off and a control item, the camera's control queries take its caption and control tokens
  only.
* **cross view**: per camera and target frame, the frame's queries against the other
  cameras' target frames inside the window. Blocks with equally many keys are stacked on the
  batch axis and split into calls of bounded size.

No ``[N, N]`` mask is built and no key is gathered more than once per query.

A joint camera + LiDAR sample appends ``[LiDAR control | LiDAR target]`` (sweep-major, then
the latent rows and columns of a sweep) after the camera items. The range clip is one more
view slot, past every camera, on its own clock (:class:`Cosmos3LidarAttentionSlot`):

* **same view**: LiDAR control and target are one group, which reads every camera's caption;
* **cross view**: LiDAR target sweeps and camera target frames key each other under the same
  window, compared on the float32 capture times of the two streams. Controls stay out.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Tuple

import torch

if TYPE_CHECKING:
    from tensorrt_llm._torch.visual_gen.attention.backends.interface import AttentionBackend

# Tolerance added to both window bounds before the capture-time comparison; capture times are
# float32 and a key exactly on a bound must not be lost to rounding.
CROSS_VIEW_WINDOW_EPS = 1e-4

# ``(q [B, Nq, H, D], k [B, Nk, H_kv, D], v [B, Nk, H_kv, D]) -> (out [B, Nq, H, D],
# lse [B, Nq, H])``: unmasked attention that also returns the natural-log softmax normalizer.
AttentionWithLse = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]
]


@dataclass(frozen=True)
class Cosmos3MultiviewAttentionGroup:
    """Query blocks of one shape, stacked along the batch axis."""

    # [B, Nq] positions in the generation stream.
    query_index: torch.Tensor
    # [B, Nk] positions in the ``[captions | generation]`` key stream.
    key_index: torch.Tensor


@dataclass(frozen=True)
class Cosmos3LidarAttentionSlot:
    """The LiDAR view slot of a joint camera + LiDAR sample.

    Its items follow the camera items in the generation stream: ``num_control_items`` controls,
    then the target, each ``frames * tokens_per_frame`` tokens.
    """

    frames: int
    tokens_per_frame: int
    # Capture time between two latent sweeps (LiDAR VAE temporal compression / sweep rate).
    seconds_per_frame: float
    num_control_items: int = 1
    # Whether LiDAR tokens read the captions of every camera (else none).
    attends_captions: bool = True

    @property
    def num_items(self) -> int:
        return self.num_control_items + 1

    @property
    def item_len(self) -> int:
        return self.frames * self.tokens_per_frame


@dataclass(frozen=True)
class Cosmos3MultiviewAttentionPlan:
    """Which keys every generation query reads, as gathers for the two attention passes."""

    num_views: int
    frames_per_view: int
    tokens_per_frame: int
    # Control items (none without controls), then the target item.
    num_items: int
    # Tokens of each camera's caption, in camera order.
    caption_lens: Tuple[int, ...]
    # Every generation query is in exactly one same-view block.
    same_view_groups: Tuple[Cosmos3MultiviewAttentionGroup, ...]
    # Every target query of a frame with other-view keys in its window is in exactly one
    # cross-view block; control queries are in none.
    cross_view_groups: Tuple[Cosmos3MultiviewAttentionGroup, ...]
    # LiDAR slot of a joint camera + LiDAR sample; None for a camera-only sample.
    lidar: Optional[Cosmos3LidarAttentionSlot] = None
    # Keys of earlier chunks (causal rollout) that follow the captions in the key stream.
    num_memory_tokens: int = 0

    @property
    def num_caption_tokens(self) -> int:
        return sum(self.caption_lens)

    @property
    def num_prefix_tokens(self) -> int:
        """Keys before the generation tokens: the captions, then the memory."""
        return self.num_caption_tokens + self.num_memory_tokens

    @property
    def num_camera_tokens(self) -> int:
        return self.num_items * self.num_views * self.frames_per_view * self.tokens_per_frame

    @property
    def num_gen_tokens(self) -> int:
        lidar_tokens = 0 if self.lidar is None else self.lidar.num_items * self.lidar.item_len
        return self.num_camera_tokens + lidar_tokens

    @property
    def groups(self) -> Tuple[Cosmos3MultiviewAttentionGroup, ...]:
        return self.same_view_groups + self.cross_view_groups


def cross_view_frame_window(
    frames_per_view: int,
    seconds_per_frame: float,
    bounds: Tuple[float, float],
) -> List[Tuple[int, int]]:
    """Per query frame, the half-open range ``[first, end)`` of key frames in its cross-view window.

    Frame ``f`` is captured at ``f * seconds_per_frame`` (float32). A key frame is in the
    window when ``start - eps <= t_key - t_query <= end + eps`` (float32 difference and
    bounds). The capture times are non-decreasing in the frame index and float32 rounding is
    monotone, so for a fixed query the offset ``t_key - t_query`` is non-decreasing in the key
    frame and the in-window key frames are contiguous: ``first`` counts the keys below the
    lower bound and ``end`` the keys at or below the upper bound. An empty window has
    ``first == end``. Storage is linear in the frame count.
    """
    return cross_stream_frame_window(
        frames_per_view,
        seconds_per_frame,
        frames_per_view,
        seconds_per_frame,
        bounds,
        stream_names=("frames_per_view", "frames_per_view"),
    )


def _capture_times(frames: int, seconds_per_frame: float, name: str) -> torch.Tensor:
    """float32 ``[F]`` capture times ``f * seconds_per_frame`` of a stream's latent frames.

    ``name`` is the frame count's name in the error messages.
    """
    if frames < 1:
        raise ValueError(f"Cosmos3 multiview: {name} must be >= 1, got {frames}.")
    if not seconds_per_frame > 0:
        raise ValueError(
            f"Cosmos3 multiview: seconds_per_frame must be positive, got {seconds_per_frame}."
        )
    return torch.arange(frames, dtype=torch.float32) * seconds_per_frame


def cross_stream_frame_window(
    query_frames: int,
    query_seconds_per_frame: float,
    key_frames: int,
    key_seconds_per_frame: float,
    bounds: Tuple[float, float],
    *,
    stream_names: Tuple[str, str] = ("query_frames", "key_frames"),
) -> List[Tuple[int, int]]:
    """:func:`cross_view_frame_window` between two streams with their own clocks.

    Per query frame, the half-open range ``[first, end)`` of key frames whose float32 offset
    ``t_key - t_query`` satisfies ``start - eps <= offset <= end + eps`` (bounds rounded to
    float32). Both streams' capture times are non-decreasing in the frame index, so the
    in-window key frames are contiguous. ``stream_names`` name the query and the key frame
    counts in the error messages.
    """
    query_name, key_name = stream_names
    query_times = _capture_times(query_frames, query_seconds_per_frame, query_name)  # [F_query]
    key_times = _capture_times(key_frames, key_seconds_per_frame, key_name)  # [F_key]
    start, end = bounds
    if start > end:
        raise ValueError(f"Cosmos3 multiview: cross-view window needs start <= end, got {bounds}.")
    lower, upper = torch.tensor(
        (start - CROSS_VIEW_WINDOW_EPS, end + CROSS_VIEW_WINDOW_EPS), dtype=torch.float32
    ).unbind()
    ranges = []
    for query_time in query_times:
        offsets = key_times - query_time  # [F_key], key time minus query time
        ranges.append((int((offsets < lower).sum()), int((offsets <= upper).sum())))
    return ranges


def build_multiview_attention_plan(
    *,
    num_views: int,
    frames_per_view: int,
    tokens_per_frame: int,
    num_control_items: int,
    caption_lens: Sequence[int],
    seconds_per_frame: float,
    cross_view_window_bounds: Tuple[float, float],
    control_attends_sensor: bool,
    device: torch.device,
    max_keys_per_call: Optional[int] = None,
    lidar: Optional[Cosmos3LidarAttentionSlot] = None,
) -> Cosmos3MultiviewAttentionPlan:
    """Build the same-view and cross-view gathers of one multiview sample.

    The generation stream holds ``num_control_items`` control items, then the target item;
    ``num_control_items=0`` is a sample without controls.

    Args:
        max_keys_per_call: cap on the key rows one stacked cross-view call gathers (a single
            block is never split). ``None``: the number of generation tokens.
        lidar: the LiDAR slot of a joint camera + LiDAR sample, whose items follow the camera
            items; ``None`` for a camera-only sample.

    Raises:
        ValueError: on an empty or inconsistent layout, or a camera without a caption.
    """
    if num_views < 1 or frames_per_view < 1 or tokens_per_frame < 1:
        raise ValueError(
            "Cosmos3 multiview: views, frames per view and tokens per frame must be positive, "
            f"got {num_views}, {frames_per_view}, {tokens_per_frame}."
        )
    if num_control_items < 0:
        raise ValueError(
            f"Cosmos3 multiview: num_control_items must be >= 0, got {num_control_items}."
        )
    caption_lens = tuple(int(length) for length in caption_lens)
    if len(caption_lens) != num_views:
        raise ValueError(
            f"Cosmos3 multiview: one caption per camera is required; got {len(caption_lens)} "
            f"captions for {num_views} cameras."
        )
    if any(length < 1 for length in caption_lens):
        raise ValueError(
            f"Cosmos3 multiview: every camera must read a non-empty caption, got lengths "
            f"{list(caption_lens)}."
        )
    if lidar is not None and (
        lidar.frames < 1 or lidar.tokens_per_frame < 1 or lidar.num_control_items < 0
    ):
        raise ValueError(
            "Cosmos3 multiview: the LiDAR slot needs positive sweeps and tokens per sweep and "
            f"a non-negative control count, got {lidar}."
        )

    views, frames, patches = num_views, frames_per_view, tokens_per_frame
    num_items = num_control_items + 1
    target = num_control_items
    item_len = views * frames * patches
    num_camera = num_items * item_len
    num_gen = num_camera + (0 if lidar is None else lidar.num_items * lidar.item_len)
    num_captions = sum(caption_lens)
    caption_starts = [sum(caption_lens[:view]) for view in range(views)]
    bounds = cross_view_window_bounds
    window = cross_view_frame_window(frames, seconds_per_frame, bounds)
    if max_keys_per_call is None:
        max_keys_per_call = num_gen
    if max_keys_per_call < 1:
        raise ValueError(
            f"Cosmos3 multiview: max_keys_per_call must be positive, got {max_keys_per_call}."
        )

    def span(item: int, view: int, first: int = 0, last: int = frames) -> torch.Tensor:
        start = item * item_len + (view * frames + first) * patches
        return torch.arange(start, start + (last - first) * patches, dtype=torch.long)

    def lidar_span(item: int, first: int = 0, last: Optional[int] = None) -> torch.Tensor:
        last = lidar.frames if last is None else last
        start = num_camera + item * lidar.item_len + first * lidar.tokens_per_frame
        return torch.arange(start, start + (last - first) * lidar.tokens_per_frame)

    # The (query, key) gathers are built and checked on the host, then copied to ``device``.
    def upload(
        groups: List[Tuple[torch.Tensor, torch.Tensor]],
    ) -> Tuple[Cosmos3MultiviewAttentionGroup, ...]:
        return tuple(
            Cosmos3MultiviewAttentionGroup(
                query_index=queries.to(device), key_index=keys.to(device)
            )
            for queries, keys in groups
        )

    def add_same_view(
        captions: torch.Tensor, items: List[torch.Tensor], controls: List[torch.Tensor]
    ) -> None:
        # One block over the slot's caption keys and all its items, or with control items and
        # control_attends_sensor off: target queries over everything, then control queries
        # over the captions and the controls alone.
        own_view = torch.cat(items)
        own_keys = torch.cat([captions, own_view + num_captions])
        if control_attends_sensor or not controls:
            same_view.append((own_view[None], own_keys[None]))
            return
        own_controls = torch.cat(controls)
        same_view.append((items[-1][None], own_keys[None]))
        same_view.append(
            (own_controls[None], torch.cat([captions, own_controls + num_captions])[None])
        )

    # Same view: one slot per camera (its own caption) and the LiDAR slot (every caption).
    same_view: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for view in range(views):
        caption = torch.arange(
            caption_starts[view], caption_starts[view] + caption_lens[view], dtype=torch.long
        )
        items = [span(item, view) for item in range(num_items)]
        add_same_view(caption, items, items[:target])
    if lidar is not None:
        captions = torch.arange(num_captions if lidar.attends_captions else 0)
        items = [lidar_span(item) for item in range(lidar.num_items)]
        add_same_view(captions, items, items[: lidar.num_control_items])

    # Cross view: a target frame's queries against the other slots' target frames in its
    # window. Own-slot keys never enter, so no key meets a query in both passes.
    if lidar is not None:
        lidar_target = lidar.num_control_items
        camera_to_lidar = cross_stream_frame_window(
            frames,
            seconds_per_frame,
            lidar.frames,
            lidar.seconds_per_frame,
            bounds,
            stream_names=("frames_per_view", "LiDAR sweeps"),
        )
        lidar_to_camera = cross_stream_frame_window(
            lidar.frames,
            lidar.seconds_per_frame,
            frames,
            seconds_per_frame,
            bounds,
            stream_names=("LiDAR sweeps", "frames_per_view"),
        )
    blocks: Dict[Tuple[int, int], Tuple[List[torch.Tensor], List[torch.Tensor]]] = {}

    def add_cross_view(queries: torch.Tensor, spans: List[torch.Tensor]) -> None:
        if not spans:
            return
        keys = torch.cat(spans) + num_captions
        query_list, key_list = blocks.setdefault((queries.numel(), keys.numel()), ([], []))
        query_list.append(queries)
        key_list.append(keys)

    for view in range(views):
        for frame in range(frames):
            first_key, end_key = window[frame]
            spans = [
                span(target, other, key_frame, key_frame + 1)
                for other in range(views)
                if other != view
                for key_frame in range(first_key, end_key)
            ]
            if lidar is not None:
                spans += [
                    lidar_span(lidar_target, sweep, sweep + 1)
                    for sweep in range(*camera_to_lidar[frame])
                ]
            add_cross_view(span(target, view, frame, frame + 1), spans)
    if lidar is not None:
        for sweep in range(lidar.frames):
            first_key, end_key = lidar_to_camera[sweep]
            spans = [
                span(target, other, key_frame, key_frame + 1)
                for other in range(views)
                for key_frame in range(first_key, end_key)
            ]
            add_cross_view(lidar_span(lidar_target, sweep, sweep + 1), spans)
    cross_view: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for (_, num_keys), (query_list, key_list) in blocks.items():
        per_call = max(1, max_keys_per_call // num_keys)
        for first in range(0, len(query_list), per_call):
            cross_view.append(
                (
                    torch.stack(query_list[first : first + per_call]),
                    torch.stack(key_list[first : first + per_call]),
                )
            )

    # Every generation token queries the same-view pass exactly once, the cross-view pass at
    # most once and only as a target token.
    same_queries = torch.cat([queries.flatten() for queries, _ in same_view]).sort().values
    if not torch.equal(same_queries, torch.arange(num_gen, dtype=torch.long)):
        raise RuntimeError("Cosmos3 multiview same-view pass does not cover every query once.")
    if cross_view:
        is_target = torch.zeros(num_gen, dtype=torch.bool)
        is_target[target * item_len : num_camera] = True
        if lidar is not None:
            is_target[num_camera + lidar.num_control_items * lidar.item_len :] = True
        cross_queries = torch.cat([queries.flatten() for queries, _ in cross_view])
        if cross_queries.unique().numel() != cross_queries.numel() or not bool(
            is_target[cross_queries].all()
        ):
            raise RuntimeError("Cosmos3 multiview cross-view pass reads a query twice.")

    return Cosmos3MultiviewAttentionPlan(
        num_views=views,
        frames_per_view=frames,
        tokens_per_frame=patches,
        num_items=num_items,
        caption_lens=caption_lens,
        same_view_groups=upload(same_view),
        cross_view_groups=upload(cross_view),
        lidar=lidar,
    )


@dataclass(frozen=True)
class Cosmos3RollingSegment:
    """Latent frames ``[start, start + num_frames)`` of every camera in a causal rollout and, in a
    joint camera + LiDAR rollout, LiDAR latent sweeps ``[lidar_start, lidar_start +
    lidar_sweeps)``.

    A segment's tokens are ``[camera control | camera target | LiDAR control | LiDAR target]``;
    the camera items are camera-major (camera, then frame, then the patches of a frame), the
    LiDAR items sweep-major.
    """

    start: int
    num_frames: int
    lidar_start: int = 0
    lidar_sweeps: int = 0


def build_rolling_attention_plan(
    *,
    num_views: int,
    tokens_per_frame: int,
    caption_lens: Sequence[int],
    chunk: Cosmos3RollingSegment,
    memory: Sequence[Cosmos3RollingSegment],
    seconds_per_frame: float,
    cross_view_window_bounds: Tuple[float, float],
    cross_view: bool,
    device: torch.device,
    max_keys_per_call: Optional[int] = None,
    lidar: Optional[Cosmos3LidarAttentionSlot] = None,
    lidar_cross_view: bool = True,
) -> Cosmos3MultiviewAttentionPlan:
    """Build the gathers of one chunk of a causal rollout with a control item.

    The key stream is ``[captions | memory segments | current chunk]`` and the generation
    stream is the current chunk. Every query reads within its own view (a camera, or the LiDAR):

    * a control query: the view's captions, its control and target tokens of the memory and
      its control tokens of the current chunk (never the current target);
    * a target query: the same plus the view's current target tokens (all frames of the chunk);

    where a camera reads its own caption and the LiDAR every camera's caption (none without
    ``lidar.attends_captions``). Across views, with ``cross_view``, a camera target query of
    frame ``f`` also reads the target tokens of every OTHER camera and of the LiDAR, memory and
    current chunk, whose capture time lies in the cross-view window relative to ``f`` (later
    keys never: the window ends at 0); with ``lidar_cross_view``, a LiDAR target query reads
    the camera target tokens in its window the same way.

    ``cross_view`` is off for the first chunk, whose conditioning frames read only their own
    camera; ``lidar_cross_view`` is off when the first chunk's LiDAR sweep is a measured
    condition sweep.

    Args:
        caption_lens: key tokens of each camera's caption, in camera order.
        chunk: the current chunk.
        memory: the memory segments in key-stream order.
        max_keys_per_call: cap on the key rows one stacked cross-view call gathers (a single
            block is never split). ``None``: the number of key tokens.
        lidar: the LiDAR slot of a joint rollout, ``frames`` being the chunk's sweeps and one
            control item; ``None`` for a camera-only rollout (no segment holds sweeps).

    Raises:
        ValueError: on an empty or inconsistent layout, or a camera without a caption.
    """
    if num_views < 1 or tokens_per_frame < 1 or chunk.num_frames < 1:
        raise ValueError(
            "Cosmos3 rolling attention: views, tokens per frame and chunk frames must be "
            f"positive, got {num_views}, {tokens_per_frame}, {chunk.num_frames}."
        )
    caption_lens = tuple(int(length) for length in caption_lens)
    if len(caption_lens) != num_views or any(length < 1 for length in caption_lens):
        raise ValueError(
            f"Cosmos3 rolling attention: one non-empty caption per camera is required; got "
            f"lengths {list(caption_lens)} for {num_views} cameras."
        )
    views, patches = num_views, tokens_per_frame
    segments = list(memory) + [chunk]

    def distinct_and_ordered(spans: List[Tuple[int, int]], what: str) -> None:
        seen = [index for start, count in spans for index in range(start, start + count)]
        if any(count < 1 for _, count in spans) or len(set(seen)) != len(seen):
            raise ValueError(
                f"Cosmos3 rolling attention: memory and chunk segments must hold non-empty, "
                f"distinct {what}, got {segments}."
            )
        if any(index >= spans[-1][0] for index in seen[: -spans[-1][1]]):
            raise ValueError(f"Cosmos3 rolling attention: memory {what} must precede the chunk.")

    distinct_and_ordered([(segment.start, segment.num_frames) for segment in segments], "frames")
    if lidar is None:
        if any(segment.lidar_sweeps for segment in segments):
            raise ValueError(
                "Cosmos3 rolling attention: segments hold LiDAR sweeps but no LiDAR slot is given."
            )
        lidar_patches = 0
    else:
        if (
            lidar.num_control_items != 1
            or lidar.frames != chunk.lidar_sweeps
            or lidar.tokens_per_frame < 1
        ):
            raise ValueError(
                f"Cosmos3 rolling attention: the LiDAR slot {lidar} must hold the chunk's "
                f"{chunk.lidar_sweeps} sweeps with one control item."
            )
        distinct_and_ordered(
            [(segment.lidar_start, segment.lidar_sweeps) for segment in segments], "sweeps"
        )
        lidar_patches = lidar.tokens_per_frame

    def item_sizes(segment: Cosmos3RollingSegment) -> Tuple[int, int]:
        """Tokens of one camera item and of one LiDAR item of ``segment``."""
        return views * segment.num_frames * patches, segment.lidar_sweeps * lidar_patches

    num_captions = sum(caption_lens)
    caption_starts = [sum(caption_lens[:view]) for view in range(views)]
    # Key-stream offset of every segment: the captions, then the segments in order.
    offsets = []
    offset = num_captions
    for segment in segments:
        offsets.append(offset)
        offset += 2 * sum(item_sizes(segment))
    num_keys = offset
    num_memory = offsets[-1] - num_captions
    current_offset = offsets[-1]
    if max_keys_per_call is None:
        max_keys_per_call = num_keys
    if max_keys_per_call < 1:
        raise ValueError(
            f"Cosmos3 rolling attention: max_keys_per_call must be positive, got {max_keys_per_call}."
        )

    def span(
        segment: Cosmos3RollingSegment,
        item: int,
        view: int,
        first: int = 0,
        last: Optional[int] = None,
    ) -> torch.Tensor:
        """Positions of camera ``item`` (0 control, 1 target) frames ``[first, last)`` of
        ``view``, relative to the segment."""
        frames = segment.num_frames
        last = frames if last is None else last
        start = item * views * frames * patches + (view * frames + first) * patches
        return torch.arange(start, start + (last - first) * patches, dtype=torch.long)

    def lidar_span(
        segment: Cosmos3RollingSegment, item: int, first: int = 0, last: Optional[int] = None
    ) -> torch.Tensor:
        """Positions of LiDAR ``item`` sweeps ``[first, last)``, relative to the segment."""
        camera_item, lidar_item = item_sizes(segment)
        last = segment.lidar_sweeps if last is None else last
        start = 2 * camera_item + item * lidar_item + first * lidar_patches
        return torch.arange(start, start + (last - first) * lidar_patches, dtype=torch.long)

    def upload(
        groups: List[Tuple[torch.Tensor, torch.Tensor]],
    ) -> Tuple[Cosmos3MultiviewAttentionGroup, ...]:
        return tuple(
            Cosmos3MultiviewAttentionGroup(
                query_index=queries.to(device), key_index=keys.to(device)
            )
            for queries, keys in groups
        )

    control, target = 0, 1
    same_view: List[Tuple[torch.Tensor, torch.Tensor]] = []

    def add_same_view(captions: torch.Tensor, items) -> None:
        # ``items(segment, item)``: the view's tokens of an item of a segment.
        history = [
            items(segment, item) + segment_offset
            for segment, segment_offset in zip(memory, offsets)
            for item in (control, target)
        ]
        current_control = items(chunk, control)
        current_target = items(chunk, target)
        control_keys = torch.cat([captions, *history, current_control + current_offset])
        same_view.append((current_control[None], control_keys[None]))
        target_keys = torch.cat([control_keys, current_target + current_offset])
        same_view.append((current_target[None], target_keys[None]))

    for view in range(views):
        caption = torch.arange(
            caption_starts[view], caption_starts[view] + caption_lens[view], dtype=torch.long
        )
        add_same_view(caption, lambda segment, item, view=view: span(segment, item, view))
    if lidar is not None:
        captions = torch.arange(num_captions if lidar.attends_captions else 0, dtype=torch.long)
        add_same_view(captions, lidar_span)

    start, end = cross_view_window_bounds
    if start > end:
        raise ValueError(
            f"Cosmos3 rolling attention: window needs start <= end, got {cross_view_window_bounds}."
        )
    lower, upper = torch.tensor(
        (start - CROSS_VIEW_WINDOW_EPS, end + CROSS_VIEW_WINDOW_EPS), dtype=torch.float32
    ).unbind()

    def capture_times(first: int, count: int, period: float) -> List[float]:
        # float32 capture times of latent frames (sweeps) ``[first, first + count)``.
        return (torch.arange(first, first + count, dtype=torch.float32) * period).tolist()

    camera_times = [capture_times(s.start, s.num_frames, seconds_per_frame) for s in segments]
    lidar_times = [
        capture_times(s.lidar_start, s.lidar_sweeps, lidar.seconds_per_frame) if lidar else []
        for s in segments
    ]

    def in_window(query_time: float, key_time: float) -> bool:
        # float32 key time minus query time.
        offset = torch.tensor(key_time, dtype=torch.float32) - torch.tensor(
            query_time, dtype=torch.float32
        )
        return bool(lower <= offset) and bool(offset <= upper)

    blocks: Dict[Tuple[int, int], Tuple[List[torch.Tensor], List[torch.Tensor]]] = {}

    def add_cross_view(
        queries: torch.Tensor, query_time: float, cameras: List[int], with_lidar: bool
    ) -> None:
        # Target keys of ``cameras`` (and of the LiDAR) in the window, in key-stream order.
        spans = []
        for segment, segment_offset, frame_times, sweep_times in zip(
            segments, offsets, camera_times, lidar_times
        ):
            for frame, key_time in enumerate(frame_times):
                if in_window(query_time, key_time):
                    spans.extend(
                        span(segment, target, other, frame, frame + 1) + segment_offset
                        for other in cameras
                    )
            if with_lidar:
                spans.extend(
                    lidar_span(segment, target, sweep, sweep + 1) + segment_offset
                    for sweep, key_time in enumerate(sweep_times)
                    if in_window(query_time, key_time)
                )
        if not spans:
            return
        keys = torch.cat(spans)
        query_list, key_list = blocks.setdefault((queries.numel(), keys.numel()), ([], []))
        query_list.append(queries)
        key_list.append(keys)

    if cross_view and (views > 1 or lidar is not None):
        for view in range(views):
            others = [other for other in range(views) if other != view]
            for local, query_time in enumerate(camera_times[-1]):
                add_cross_view(
                    span(chunk, target, view, local, local + 1),
                    query_time,
                    others,
                    lidar is not None,
                )
    if lidar is not None and lidar_cross_view:
        for local, query_time in enumerate(lidar_times[-1]):
            add_cross_view(
                lidar_span(chunk, target, local, local + 1), query_time, list(range(views)), False
            )
    cross: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for (_, count), (query_list, key_list) in blocks.items():
        per_call = max(1, max_keys_per_call // count)
        for first in range(0, len(query_list), per_call):
            cross.append(
                (
                    torch.stack(query_list[first : first + per_call]),
                    torch.stack(key_list[first : first + per_call]),
                )
            )

    camera_item, lidar_item = item_sizes(chunk)
    num_gen = 2 * camera_item + 2 * lidar_item
    same_queries = torch.cat([queries.flatten() for queries, _ in same_view]).sort().values
    if not torch.equal(same_queries, torch.arange(num_gen, dtype=torch.long)):
        raise RuntimeError(
            "Cosmos3 rolling attention: the same-view pass does not cover every query once."
        )
    if cross:
        is_target = torch.zeros(num_gen, dtype=torch.bool)
        is_target[camera_item : 2 * camera_item] = True
        is_target[2 * camera_item + lidar_item :] = True
        cross_queries = torch.cat([queries.flatten() for queries, _ in cross])
        if cross_queries.unique().numel() != cross_queries.numel() or not bool(
            is_target[cross_queries].all()
        ):
            raise RuntimeError(
                "Cosmos3 rolling attention: the cross-view pass reads a query twice."
            )

    return Cosmos3MultiviewAttentionPlan(
        num_views=views,
        frames_per_view=chunk.num_frames,
        tokens_per_frame=patches,
        num_items=2,
        caption_lens=caption_lens,
        same_view_groups=upload(same_view),
        cross_view_groups=upload(cross),
        num_memory_tokens=num_memory,
        lidar=lidar,
    )


def flatten_per_view_captions(per_view: torch.Tensor, caption_lens: Sequence[int]) -> torch.Tensor:
    """``[V, S, ...]`` padded per-camera rows -> ``[1, sum(lens), ...]`` real tokens, camera order."""
    if per_view.shape[0] != len(caption_lens):
        raise ValueError(
            f"Cosmos3 multiview: {per_view.shape[0]} caption rows for {len(caption_lens)} cameras."
        )
    return torch.cat(
        [per_view[view, : int(length)] for view, length in enumerate(caption_lens)], dim=0
    ).unsqueeze(0)


def attention_with_lse(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unmasked attention with the softmax log-normalizer, scale ``1/sqrt(D)``.

    ``q [B, Nq, H, D]``, ``k``/``v [B, Nk, H_kv, D]`` -> ``(out [B, Nq, H, D] in q.dtype,
    lse [B, Nq, H])``. Key/value heads are repeated to the query heads (the LSE-returning
    ATen kernels take no grouped heads). CUDA half/bfloat16 runs the ATen flash kernel, other
    CUDA dtypes the ATen memory-efficient kernel; both return a float32 LSE. Off CUDA the
    attention is computed explicitly in at least float32.
    """
    heads, kv_heads = q.shape[2], k.shape[2]
    if heads % kv_heads != 0:
        raise ValueError(
            f"Cosmos3 multiview attention: {heads} query heads are not a multiple of "
            f"{kv_heads} key/value heads."
        )
    if kv_heads != heads:
        k = k.repeat_interleave(heads // kv_heads, dim=2)
        v = v.repeat_interleave(heads // kv_heads, dim=2)
    q_t, k_t, v_t = (x.transpose(1, 2) for x in (q, k, v))  # [B, H, N, D]
    if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        out, lse = torch.ops.aten._scaled_dot_product_flash_attention(q_t, k_t, v_t)[:2]
    elif q.is_cuda:
        out, lse = torch.ops.aten._scaled_dot_product_efficient_attention(
            q_t, k_t, v_t, None, True
        )[:2]
        # The memory-efficient kernel may pad the LSE's query axis.
        lse = lse[..., : q_t.shape[2]]
    else:
        compute = torch.promote_types(q.dtype, torch.float32)
        scores = torch.matmul(q_t.to(compute), k_t.to(compute).transpose(-1, -2))
        scores = scores * q.shape[-1] ** -0.5  # [B, H, Nq, Nk]
        lse = scores.logsumexp(dim=-1)  # [B, H, Nq]
        out = torch.matmul((scores - lse[..., None]).exp(), v_t.to(compute)).to(q.dtype)
    return out.transpose(1, 2), lse.transpose(1, 2)


# VisualGen attention backends whose ``forward_with_lse`` can run the passes. All take NHD
# ``[B, N, H, D]`` Q/K/V and return a float32 natural-log ``[B, H, Nq]`` LSE; FLASHINFER
# accepts only float16/bfloat16 Q/K/V. CUTEDSL also returns a natural-log ``[B, H, Nq]`` LSE;
# it is not listed because the passes are not validated on it, so it runs them on ATen SDPA.
LSE_BACKENDS = ("FA4", "FLASHINFER", "CUDNN")


def backend_attention_with_lse(backend: "AttentionBackend") -> AttentionWithLse:
    """:data:`AttentionWithLse` running an NHD attention backend's ``forward_with_lse``.

    The backend's LSE ``[B, H, Nq]`` (the ``AttentionBackend.forward_with_lse`` contract) is
    returned transposed to ``[B, Nq, H]``.

    Args:
        backend: a VisualGen attention backend built for the head counts of the Q/K/V it is
            given; its ``support_lse()`` must be true.

    Raises:
        ValueError: on a backend without LSE output.

    The returned function raises ``RuntimeError`` when the backend returns an LSE of any
    other shape.
    """
    if not backend.support_lse():
        raise ValueError(
            f"Cosmos3 multiview attention: {type(backend).__name__} does not return the LSE."
        )

    def attend(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out, lse = backend.forward_with_lse(q, k, v)
        batch, num_queries, heads = q.shape[0], q.shape[1], q.shape[2]
        if tuple(lse.shape) != (batch, heads, num_queries):
            raise RuntimeError(
                f"Cosmos3 multiview attention: {type(backend).__name__}.forward_with_lse "
                f"returned an LSE of shape {list(lse.shape)} for a query of shape "
                f"{list(q.shape)}; expected [B, H, Nq] = {[batch, heads, num_queries]}."
            )
        return out, lse.transpose(1, 2)

    return attend


def merge_attention_outputs(
    out_a: torch.Tensor, lse_a: torch.Tensor, out_b: torch.Tensor, lse_b: torch.Tensor
) -> torch.Tensor:
    """Attention over the union of two disjoint key sets from the two passes' results.

    ``out_* [..., H, D]``, ``lse_* [..., H]``; the merge runs in at least float32 and returns
    ``out_a.dtype``.
    """
    compute = torch.promote_types(torch.promote_types(out_a.dtype, lse_a.dtype), torch.float32)
    lse_a, lse_b = lse_a.to(compute), lse_b.to(compute)
    lse = torch.logaddexp(lse_a, lse_b)
    weight_a = (lse_a - lse).exp().unsqueeze(-1)
    weight_b = (lse_b - lse).exp().unsqueeze(-1)
    return (out_a.to(compute) * weight_a + out_b.to(compute) * weight_b).to(out_a.dtype)


def multiview_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_captions: torch.Tensor,
    v_captions: torch.Tensor,
    plan: Cosmos3MultiviewAttentionPlan,
    attend: AttentionWithLse = attention_with_lse,
) -> torch.Tensor:
    """Run the plan's same-view and cross-view passes and merge them by log-sum-exp.

    Args:
        q: ``[1, N_gen, H, D]`` generation queries (normed, rotated).
        k, v: ``[1, N_gen, H_kv, D]`` generation keys (normed, rotated) and values.
        k_captions, v_captions: ``[1, N_prefix, H_kv, D]`` caption keys and values, camera
            order (:func:`flatten_per_view_captions`), then the plan's memory keys, if any.
        plan: :func:`build_multiview_attention_plan` or :func:`build_rolling_attention_plan`
            of this sample.
        attend: unmasked attention returning its log-sum-exp (:data:`AttentionWithLse`).

    Returns:
        ``[1, N_gen, H*D]`` attention output in generation-stream order.
    """
    num_gen = q.shape[1]
    if q.shape[0] != 1 or num_gen != plan.num_gen_tokens:
        raise ValueError(
            f"Cosmos3 multiview attention expects [1, {plan.num_gen_tokens}, H, D] queries, got "
            f"{tuple(q.shape)}."
        )
    if k_captions.shape[1] != plan.num_prefix_tokens:
        raise ValueError(
            f"Cosmos3 multiview attention expects {plan.num_prefix_tokens} caption and memory "
            f"keys, got {k_captions.shape[1]}."
        )
    keys = torch.cat([k_captions, k], dim=1)[0]  # [N_captions + N_gen, H_kv, D]
    values = torch.cat([v_captions, v], dim=1)[0]
    queries = q[0]  # [N_gen, H, D]
    out = torch.empty_like(queries)
    lse = None
    for group in plan.same_view_groups:
        block, block_lse = attend(
            queries[group.query_index], keys[group.key_index], values[group.key_index]
        )  # [1, Nq, H, D], [1, Nq, H]
        if lse is None:
            lse = block_lse.new_empty(queries.shape[:2])  # [N_gen, H]
        out[group.query_index] = block.to(out.dtype)
        lse[group.query_index] = block_lse
    for group in plan.cross_view_groups:
        block, block_lse = attend(
            queries[group.query_index], keys[group.key_index], values[group.key_index]
        )  # [B, Nq, H, D], [B, Nq, H]
        rows = group.query_index
        out[rows] = merge_attention_outputs(out[rows], lse[rows], block, block_lse)
    return out.flatten(-2).unsqueeze(0)


def multiview_attention_local_heads(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_captions: torch.Tensor,
    v_captions: torch.Tensor,
    plan: Cosmos3MultiviewAttentionPlan,
    *,
    rank: int,
    world_size: int,
    attend: AttentionWithLse = attention_with_lse,
) -> torch.Tensor:
    """One Ulysses rank's share of :func:`multiview_attention`: every token, a block of heads.

    Args:
        q: ``[1, S, H / P, D]`` generation queries of the rank's heads after the sequence
            all-to-all; ``S >= plan.num_gen_tokens``, rows past ``plan.num_gen_tokens`` are
            sequence-parallel padding.
        k, v: ``[1, S, H_kv / P, D]`` generation keys and values, same layout.
        k_captions, v_captions: ``[1, N_captions, H_kv, D]`` caption keys and values with
            every head, replicated on all ranks, or ``[1, N_captions, H_kv / P, D]`` with only
            the rank's block of heads (a causal rollout's memory).
        plan: :func:`build_multiview_attention_plan` of this sample, in global coordinates.
        rank, world_size: the Ulysses rank ``r`` and degree ``P``; the rank holds query heads
            ``[r * H / P, (r + 1) * H / P)`` and key/value heads
            ``[r * H_kv / P, (r + 1) * H_kv / P)``.
        attend: unmasked attention returning its log-sum-exp (:data:`AttentionWithLse`).

    Returns:
        ``[1, S, H / P, D]``: the attention of the real tokens, then zero rows for the padding.
        Padding rows are never keys.
    """
    num_gen = plan.num_gen_tokens
    padded_len, local_heads, head_dim = q.shape[1], q.shape[2], q.shape[3]
    if padded_len < num_gen:
        raise ValueError(
            f"Cosmos3 multiview Ulysses attention expects at least {num_gen} gathered "
            f"generation tokens, got {padded_len}."
        )
    kv_heads = k.shape[2]
    if k_captions.shape[2] == kv_heads * world_size:
        start = rank * kv_heads
        k_captions = k_captions[:, :, start : start + kv_heads]
        v_captions = v_captions[:, :, start : start + kv_heads]
    elif k_captions.shape[2] != kv_heads:
        raise ValueError(
            f"Cosmos3 multiview Ulysses attention: caption K/V must carry all "
            f"{kv_heads * world_size} key/value heads or the rank's {kv_heads}, got "
            f"{k_captions.shape[2]}."
        )
    out = multiview_attention(
        q[:, :num_gen],
        k[:, :num_gen],
        v[:, :num_gen],
        k_captions,
        v_captions,
        plan,
        attend,
    ).view(1, num_gen, local_heads, head_dim)
    if padded_len > num_gen:
        out = torch.cat([out, out.new_zeros(1, padded_len - num_gen, local_heads, head_dim)], dim=1)
    return out
