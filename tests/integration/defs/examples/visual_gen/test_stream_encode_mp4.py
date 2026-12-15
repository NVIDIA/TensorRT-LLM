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

"""Compare real worker-streamed and whole-clip MP4 output."""

import hashlib
from pathlib import Path

import pytest
import torch

from tensorrt_llm._torch.visual_gen.stream_encode import StreamingMp4Encoder
from tensorrt_llm.media.encoding import save_videos


@pytest.mark.parametrize("chunk_sizes", [(29,), (17, 1, 11)], ids=["single_chunk", "split_chunks"])
def test_streamed_mp4_matches_whole_clip_encode(
    tmp_path: Path, _visual_gen_deps, chunk_sizes: tuple[int, ...]
) -> None:
    generator = torch.Generator().manual_seed(0)
    video = torch.randint(0, 256, (29, 48, 64, 3), dtype=torch.uint8, generator=generator)
    # Shorter than the video, so the padding to the frame count is exercised.
    audio = torch.rand(1, 2, 20000, generator=generator) * 2 - 1
    frame_rate, sample_rate = 24.0, 24000

    (whole,) = save_videos(
        video[None],
        [str(tmp_path / "whole")],
        audios=audio,
        frame_rate=frame_rate,
        format="mp4",
        audio_sample_rate=sample_rate,
    )

    encoder = StreamingMp4Encoder(video.shape[0], frame_rate, sample_rate)
    try:
        start = 0
        for size in chunk_sizes:
            encoder.push(video[start : start + size])
            start += size
        encoder.set_audio(audio)
        streamed = encoder.finish()
        digest = hashlib.sha256(Path(streamed).read_bytes()).hexdigest()
    finally:
        encoder.discard()

    assert digest == hashlib.sha256(Path(whole).read_bytes()).hexdigest()
