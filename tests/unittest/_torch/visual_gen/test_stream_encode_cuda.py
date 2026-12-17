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

import sys
import threading
import wave
from pathlib import Path

import pytest
import torch

from tensorrt_llm._torch.visual_gen.stream_encode import StreamingMp4Encoder


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_streamed_cuda_chunks_and_audio_reach_writer(monkeypatch) -> None:
    rng = torch.Generator().manual_seed(17)
    frames = torch.randint(256, (8, 32, 32, 3), dtype=torch.uint8, generator=rng)
    audio = torch.randint(-32768, 32768, (1, 2, 8000), dtype=torch.int16, generator=rng)
    encoder = StreamingMp4Encoder(len(frames), 24.0, 24000)

    # Keep the real writer, pipe and WAV handoff. Capture its RGB input before compression.
    def capture_command(width, height, frame_rate, audio_path, output_path):
        assert (width, height, frame_rate) == (32, 32, 24.0)
        assert Path(audio_path).is_file()
        return [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; Path(sys.argv[1]).write_bytes(sys.stdin.buffer.read())",
            output_path,
        ]

    monkeypatch.setattr(encoder._encoder, "command", capture_command)
    producer = torch.cuda.Stream()
    # Small copies can finish before the writer runs even with the wrong event.
    # Observe the real handoffs as well as the bytes delivered to the writer.
    handoffs = []
    recorded = []
    waited = []
    copy_ = torch.Tensor.copy_
    record = torch.cuda.Event.record
    synchronize = torch.cuda.Event.synchronize
    submitting_thread = threading.current_thread()

    def copy_to_host(dst, src, non_blocking=False):
        result = copy_(dst, src, non_blocking=non_blocking)
        if threading.current_thread() is submitting_thread and src.is_cuda and dst.is_pinned():
            handoffs.append(("copy", torch.cuda.current_stream(src.device)))
        return result

    def record_on_stream(event, stream=None):
        if threading.current_thread() is submitting_thread:
            stream = torch.cuda.current_stream() if stream is None else stream
            recorded.append((event, stream))
            handoffs.append(("record", stream))
        return record(event, stream)

    def wait_for_copy(event):
        if threading.current_thread() is not submitting_thread:
            waited.append(event)
        return synchronize(event)

    try:
        with torch.cuda.stream(producer):
            gpu_audio = audio.cuda()
            first, second = frames.cuda().chunk(2)
        monkeypatch.setattr(torch.Tensor, "copy_", copy_to_host)
        monkeypatch.setattr(torch.cuda.Event, "record", record_on_stream)
        monkeypatch.setattr(torch.cuda.Event, "synchronize", wait_for_copy)
        with torch.cuda.stream(producer):
            encoder.set_audio(gpu_audio)
            encoder.push(first)
            encoder.push(second)
        streamed = encoder.finish()
        assert len(recorded) == 3  # Audio and both frame chunks.
        # Audio has no staged copy here. Both frame events must follow their copies.
        assert handoffs == [
            ("record", producer),
            ("copy", producer),
            ("record", producer),
            ("copy", producer),
            ("record", producer),
        ]
        assert [id(event) for event, _ in recorded] == [id(event) for event in waited]
        assert Path(streamed).read_bytes() == frames.numpy().tobytes()
        with wave.open(str(Path(encoder.directory) / "audio.wav"), "rb") as wav:
            assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (2, 2, 24000)
            assert wav.readframes(wav.getnframes()) == audio[0].T.contiguous().numpy().tobytes()
    finally:
        encoder.discard()
