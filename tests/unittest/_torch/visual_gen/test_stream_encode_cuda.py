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

"""CUDA handoff from the producer stream to the MP4 writer."""

import shutil
import threading
from pathlib import Path

import pytest
import torch

from tensorrt_llm._torch.visual_gen.stream_encode import StreamingMp4Encoder
from tensorrt_llm.media.encoding import save_videos


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="requires the ffmpeg CLI")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_streamed_cuda_chunks_and_audio_match_cpu_encode(tmp_path: Path, monkeypatch) -> None:
    rng = torch.Generator().manual_seed(17)
    frames = torch.randint(256, (8, 32, 32, 3), dtype=torch.uint8, generator=rng)
    audio = torch.rand(1, 2, 4096, generator=rng) * 2 - 1
    frame_rate, sample_rate = 24.0, 24000
    (reference,) = save_videos(
        frames[None],
        [str(tmp_path / "reference")],
        audios=audio,
        frame_rate=frame_rate,
        audio_sample_rate=sample_rate,
        format="mp4",
    )

    encoder = StreamingMp4Encoder(len(frames), frame_rate, sample_rate)
    producer = torch.cuda.Stream()
    # Small copies can finish before the writer runs even with the wrong event.
    # Observe the real handoffs as well as their encoded output.
    recorded = []
    waited = []
    record = torch.cuda.Event.record
    synchronize = torch.cuda.Event.synchronize
    submitting_thread = threading.current_thread()

    def record_on_stream(event, stream=None):
        if threading.current_thread() is submitting_thread:
            recorded.append((event, torch.cuda.current_stream() if stream is None else stream))
        return record(event, stream)

    def wait_for_copy(event):
        if threading.current_thread() is not submitting_thread:
            waited.append(event)
        return synchronize(event)

    try:
        with torch.cuda.stream(producer):
            gpu_audio = audio.cuda()
            first, second = frames.cuda().chunk(2)
        monkeypatch.setattr(torch.cuda.Event, "record", record_on_stream)
        monkeypatch.setattr(torch.cuda.Event, "synchronize", wait_for_copy)
        with torch.cuda.stream(producer):
            encoder.set_audio(gpu_audio)
            encoder.push(first)
            encoder.push(second)
        streamed = encoder.finish()
        assert len(recorded) == 3  # Audio and both frame chunks.
        assert all(stream == producer for _, stream in recorded)
        assert [id(event) for event, _ in recorded] == [id(event) for event in waited]
        assert Path(streamed).read_bytes() == Path(reference).read_bytes()
    finally:
        encoder.discard()
