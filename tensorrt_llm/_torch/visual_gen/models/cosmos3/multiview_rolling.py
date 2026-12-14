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
"""Rolling key/value memory of a causal Cosmos3 camera-rig rollout.

A causal rollout generates the rig video chunk by chunk. Every chunk's generation queries read
the captions, a memory of earlier chunks and the chunk itself. The memory holds the keys and
values (after the key norm and rotary embedding, at their absolute positions) of the clean
tokens of two chunks:

* the sink: the first chunk (the conditioning frame), kept for the whole rollout;
* the rolling slot: the chunk before the current one, overwritten by every new chunk.

In a joint camera + LiDAR rollout a chunk also holds LiDAR sweeps; its memory rows are
``[camera control | camera target | LiDAR control | LiDAR target]``, as its generation stream.

Per generation layer the captions and both slots share one key and one value buffer
``[1, N_captions + N_sink + N_rolling, H_kv, D]``, so the keys a layer reads before the current
chunk are a prefix view of it. A chunk enters the memory through a clean forward that writes
its keys and values into its slot (:meth:`Cosmos3RollingKVCache.destinations`), each layer
after its own attention has read the buffer; :meth:`Cosmos3RollingKVCache.commit` then makes
the slot visible.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch

from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_attention import (
    Cosmos3MultiviewAttentionPlan,
    Cosmos3RollingSegment,
)

KeyValue = Tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class Cosmos3RollingForward:
    """Everything one transformer forward of a causal rollout chunk reads.

    Built by ``Cosmos3VFMTransformer.rolling_forward_inputs``.
    """

    chunk: Cosmos3RollingSegment
    # Per layer: the caption and memory keys and values the chunk reads, ``[1, N_prefix, H_kv, D]``.
    prefix_kv: Tuple[KeyValue, ...]
    plan: Cosmos3MultiviewAttentionPlan
    # mRoPE of the chunk's ``[control | target]`` tokens, ``([1, S, 1, D], [1, S, 1, D])``.
    freqs_gen: Tuple[torch.Tensor, torch.Tensor]
    # Per layer: where the chunk's keys and values are written, ``[1, S, H_kv, D]``; ``None``
    # when the forward writes no memory.
    kv_destinations: Optional[Tuple[KeyValue, ...]] = None


class Cosmos3RollingKVCache:
    """Caption and memory keys and values of one rollout, per generation layer.

    Args:
        caption_kv: per layer, the caption keys and values ``[1, N_captions, H_kv, D]`` in
            camera order, as the media queries read them.
        caption_lens: key tokens of each camera's caption.
        num_views: cameras of the rollout.
        tokens_per_frame: generation tokens of one latent frame of one camera.
        frames_per_chunk: latent frames of every chunk after the first.
        media_temporal_offset: mRoPE temporal position of latent frame 0.
        lidar_tokens_per_frame: generation tokens of one LiDAR latent sweep; 0 for a
            camera-only rollout.
        lidar_sweeps_per_chunk: the most LiDAR sweeps a committed chunk after the first holds.
    """

    def __init__(
        self,
        caption_kv: Sequence[KeyValue],
        caption_lens: Sequence[int],
        *,
        num_views: int,
        tokens_per_frame: int,
        frames_per_chunk: int,
        media_temporal_offset: int,
        lidar_tokens_per_frame: int = 0,
        lidar_sweeps_per_chunk: int = 0,
    ) -> None:
        if not caption_kv:
            raise ValueError("Cosmos3 rolling KV cache needs at least one layer.")
        self.caption_lens = tuple(int(length) for length in caption_lens)
        self.num_caption_tokens = sum(self.caption_lens)
        self.num_views = num_views
        self.tokens_per_frame = tokens_per_frame
        self.frames_per_chunk = frames_per_chunk
        self.media_temporal_offset = media_temporal_offset
        if (lidar_tokens_per_frame > 0) != (lidar_sweeps_per_chunk > 0):
            raise ValueError(
                "Cosmos3 rolling KV cache: a LiDAR stream needs both tokens per sweep and sweeps "
                f"per chunk, got {lidar_tokens_per_frame} and {lidar_sweeps_per_chunk}."
            )
        self.lidar_tokens_per_frame = lidar_tokens_per_frame
        self.lidar_sweeps_per_chunk = lidar_sweeps_per_chunk
        # [control | target] of every camera (and of the LiDAR): the sink holds one frame (and
        # one sweep), the rolling slot a chunk.
        self.sink_tokens = 2 * num_views * tokens_per_frame + 2 * lidar_tokens_per_frame
        self.rolling_tokens = 2 * num_views * frames_per_chunk * tokens_per_frame + (
            2 * lidar_sweeps_per_chunk * lidar_tokens_per_frame
        )
        capacity = self.num_caption_tokens + self.sink_tokens + self.rolling_tokens
        self.layers: List[KeyValue] = []
        for k_captions, v_captions in caption_kv:
            if (
                k_captions.shape[1] != self.num_caption_tokens
                or v_captions.shape != k_captions.shape
            ):
                raise ValueError(
                    "Cosmos3 rolling KV cache: caption keys/values must be "
                    f"[1, {self.num_caption_tokens}, H_kv, D], got {tuple(k_captions.shape)} and "
                    f"{tuple(v_captions.shape)}."
                )
            shape = (1, capacity, *k_captions.shape[2:])
            k_buffer = k_captions.new_zeros(shape)
            v_buffer = v_captions.new_zeros(shape)
            k_buffer[:, : self.num_caption_tokens].copy_(k_captions)
            v_buffer[:, : self.num_caption_tokens].copy_(v_captions)
            self.layers.append((k_buffer, v_buffer))
        self.sink: Optional[Cosmos3RollingSegment] = None
        self.rolling: Optional[Cosmos3RollingSegment] = None

    @property
    def memory(self) -> List[Cosmos3RollingSegment]:
        """Committed segments in key-stream order."""
        return [segment for segment in (self.sink, self.rolling) if segment is not None]

    @property
    def has_lidar(self) -> bool:
        return self.lidar_tokens_per_frame > 0

    def segment_tokens(self, segment: Cosmos3RollingSegment) -> int:
        """Memory rows of ``segment``: control and target of every camera and of the LiDAR."""
        return 2 * (
            self.num_views * segment.num_frames * self.tokens_per_frame
            + segment.lidar_sweeps * self.lidar_tokens_per_frame
        )

    @property
    def num_memory_tokens(self) -> int:
        return sum(self.segment_tokens(segment) for segment in self.memory)

    def prefix(self) -> Tuple[KeyValue, ...]:
        """Per layer, the caption and committed memory keys and values."""
        end = self.num_caption_tokens + self.num_memory_tokens
        return tuple((k[:, :end], v[:, :end]) for k, v in self.layers)

    def _slot(self, segment: Cosmos3RollingSegment) -> Tuple[int, int]:
        """``(start, end)`` of the buffer rows ``segment`` is written to."""
        if self.sink is None:
            if (
                segment.start != 0
                or segment.num_frames != 1
                or segment.lidar_start != 0
                or segment.lidar_sweeps != int(self.has_lidar)
            ):
                raise ValueError(
                    "Cosmos3 rolling KV cache: the first committed chunk must be the single "
                    f"conditioning frame 0{' and sweep 0' if self.has_lidar else ''}, got {segment}."
                )
            start = self.num_caption_tokens
            return start, start + self.sink_tokens
        if segment.num_frames != self.frames_per_chunk:
            raise ValueError(
                f"Cosmos3 rolling KV cache: a committed chunk after the first holds "
                f"{self.frames_per_chunk} frames, got {segment}."
            )
        if self.has_lidar and not 1 <= segment.lidar_sweeps <= self.lidar_sweeps_per_chunk:
            raise ValueError(
                f"Cosmos3 rolling KV cache: a committed chunk after the first holds 1 to "
                f"{self.lidar_sweeps_per_chunk} LiDAR sweeps, got {segment}."
            )
        if not self.has_lidar and segment.lidar_sweeps:
            raise ValueError(f"Cosmos3 rolling KV cache: no LiDAR stream for {segment}.")
        last = self.rolling if self.rolling is not None else self.sink
        if segment.start != last.start + last.num_frames or segment.lidar_start != (
            last.lidar_start + last.lidar_sweeps
        ):
            raise ValueError(
                f"Cosmos3 rolling KV cache: chunk {segment} does not follow the memory {self.memory}."
            )
        # The slot's leading rows; a chunk with fewer sweeps than the slot holds leaves the rest
        # unused (the prefix ends at the memory's real rows).
        start = self.num_caption_tokens + self.sink_tokens
        return start, start + self.segment_tokens(segment)

    def destinations(self, segment: Cosmos3RollingSegment) -> Tuple[KeyValue, ...]:
        """Per layer, the buffer rows the clean forward of ``segment`` writes."""
        start, end = self._slot(segment)
        return tuple((k[:, start:end], v[:, start:end]) for k, v in self.layers)

    def commit(self, segment: Cosmos3RollingSegment) -> None:
        """Make the written ``segment`` the newest memory segment."""
        self._slot(segment)
        if self.sink is None:
            self.sink = segment
        else:
            self.rolling = segment
