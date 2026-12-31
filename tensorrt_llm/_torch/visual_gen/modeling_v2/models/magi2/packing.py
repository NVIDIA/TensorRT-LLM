# Copyright (c) 2026 SandAI. All Rights Reserved.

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

"""Token order, modality groups and positions of one MAGI-2 sample."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TokenLayout:
    """One sample as [video | image | audio | text | image mark].

    An image is a conditioning frame. Its mark is one text-derived token that names it. Attention
    has no order besides the rotary positions, so rows are sorted by modality up front: video and
    image rows use the video weights, text and mark rows the text weights.
    """

    video: tuple[int, int, int]
    audio: int
    text: int
    image: tuple[int, int] | None = None

    @property
    def segments(self) -> tuple[int, int, int, int, int]:
        frames, height, width = self.video
        image = self.image[0] * self.image[1] if self.image else 0
        return frames * height * width, image, self.audio, self.text, int(self.image is not None)

    @property
    def num_tokens(self) -> int:
        return sum(self.segments)

    def modality_rows(self, start: int, stop: int) -> tuple[slice, slice, slice]:
        """Rows of each modality's own token table that fall into sample rows [start, stop).

        Rows past the end of the sample are padding and extend the text table.
        """
        video, image, audio, *_ = self.segments
        begins = (0, video + image, video + image + audio)
        ends = (begins[1], begins[2], max(stop, begins[2]))
        rows = []
        for begin, end in zip(begins, ends):
            first = min(max(start, begin), end)
            rows.append(slice(first - begin, max(first, min(stop, end)) - begin))
        return tuple(rows)

    def is_noisy(self, device: torch.device) -> torch.Tensor:
        """True for the rows that are denoised. Conditioning rows stay at time zero."""
        video, image, audio, text, mark = self.segments
        flags = torch.tensor([True, False, True, False], device=device)
        counts = torch.tensor([video, image, audio, text + mark], device=device)
        # Without output_size, the host waits for the GPU to sum the counts.
        return flags.repeat_interleave(counts, output_size=self.num_tokens)

    def positions(self, device: torch.device) -> torch.Tensor:
        """FP32 (time, row, column) of every token, with rows and columns centered."""

        def grid(times: torch.Tensor, height: int, width: int) -> torch.Tensor:
            rows = torch.arange(height, device=device) - (height - 1) / 2
            columns = torch.arange(width, device=device) - (width - 1) / 2
            return torch.cartesian_prod(times.float(), rows, columns)

        frames, height, width = self.video
        # Eight audio latents span one video latent.
        audio_times = torch.arange(self.audio, device=device, dtype=torch.float32)
        audio_times = audio_times * (((self.audio - 1) // 8) / max(self.audio - 1, 1))
        tables = [
            grid(torch.arange(frames, device=device), height, width),
            torch.nn.functional.pad(audio_times[:, None], (0, 2)),
            torch.zeros(self.text, 3, device=device),
        ]
        if self.text == 1:
            tables[2][0, 0] = -1.0
        if self.image:
            image_height, image_width = self.image
            time = torch.tensor([frames + 2], device=device)
            tables.insert(1, grid(time, image_height, image_width))
            corner = [frames + 2, -(image_height + 1) / 2, -(image_width + 1) / 2]
            tables.append(torch.tensor([corner], device=device))
        return torch.cat(tables)


def patchify_video(latents: torch.Tensor) -> torch.Tensor:
    """[C,T,H,W] latents to [T*H*W,C] tokens."""
    return latents.flatten(1).T


def unpatchify_video(tokens: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
    """[T*H*W,C] tokens to [C,T,H,W] latents."""
    return tokens.T.reshape(-1, *shape)
