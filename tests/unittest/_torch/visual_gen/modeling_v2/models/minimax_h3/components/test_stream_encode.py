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

"""Streamed MiniMax-H3 decode and MP4 encode give the bytes of the whole-clip path."""

import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
from diffusers import AutoencoderKLMiniMaxH3
from diffusers.configuration_utils import FrozenDict

from tensorrt_llm._torch.visual_gen import stream_encode
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3 import pipeline as h3_pipeline
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import vae as h3_vae
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.tiled_vae import (
    TiledAutoencoderKLMiniMaxH3,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.pipeline import H3PipelineBase
from tensorrt_llm._torch.visual_gen.stream_encode import StreamingMp4Encoder
from tensorrt_llm.media.encoding import _PIPE_CAPACITY_BYTES
from tensorrt_llm.visual_gen.params import VisualGenParams

pytestmark = pytest.mark.cpu_only


def _vae(clip_length: int, token_drop: int, temporal_ratio: int) -> TiledAutoencoderKLMiniMaxH3:
    """The temporal geometry of ``AutoencoderKLMiniMaxH3.__init__`` with a stub clip decoder."""
    vae = TiledAutoencoderKLMiniMaxH3.__new__(TiledAutoencoderKLMiniMaxH3)
    torch.nn.Module.__init__(vae)
    vae._internal_dict = FrozenDict(clip_length=clip_length, token_drop=token_drop)
    vae.temporal_compression_ratio = temporal_ratio
    vae.frame_pre_padding = (-clip_length) % temporal_ratio
    vae.tokens_chunk_size = -(-clip_length // temporal_ratio)
    vae.token_overlap = (-token_drop) % vae.tokens_chunk_size
    vae.frame_overlap = max(vae.token_overlap * temporal_ratio - vae.frame_pre_padding, 0)

    def decode_clip(z: torch.Tensor) -> torch.Tensor:
        # Frame-dependent values expose a wrong order, blend or cut.
        return torch.sin(7.3 * z.repeat_interleave(temporal_ratio, dim=2)) + z.mean()

    vae._decode_clip = decode_clip
    return vae


@pytest.mark.parametrize(
    ("geometry", "num_latent_frames"),
    [
        *((geometry, n) for geometry in ((17, 3, 4), (9, 2, 2)) for n in (5, 8, 13, 24, 31)),
        *(((16, 0, 4), n) for n in (5, 8, 31)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_streamed_decode_matches_whole_clip(
    geometry: tuple[int, int, int], num_latent_frames: int, dtype: torch.dtype
) -> None:
    vae = _vae(*geometry)
    generator = torch.Generator().manual_seed(num_latent_frames)
    z = torch.randn(1, 2, num_latent_frames, 3, 4, generator=generator).to(dtype)
    decode_clip = vae._decode_clip
    clip_inputs: list[torch.Tensor] = []

    def record_decode_clip(latents: torch.Tensor) -> torch.Tensor:
        clip_inputs.append(latents.clone())
        return decode_clip(latents)

    vae._decode_clip = record_decode_clip
    expected = AutoencoderKLMiniMaxH3._decode(vae, z)
    whole_clip_inputs = clip_inputs
    clip_inputs = []

    chunks: list[torch.Tensor] = []
    vae.decoded_chunk_sink = chunks.append
    assert vae._decode(z).numel() == 0
    streamed = torch.cat(chunks, dim=2)

    assert len(clip_inputs) == len(whole_clip_inputs)
    for streamed_input, whole_clip_input in zip(clip_inputs, whole_clip_inputs, strict=True):
        assert torch.equal(streamed_input, whole_clip_input)
    assert streamed.dtype == expected.dtype
    assert streamed.shape == expected.shape
    assert torch.equal(streamed, expected)


def test_releases_a_final_chunk_before_decoding_the_next() -> None:
    vae = _vae(16, 0, 4)
    decode_clip = vae._decode_clip
    events: list[str] = []

    def decode(z: torch.Tensor) -> torch.Tensor:
        events.append("decode")
        return decode_clip(z)

    vae._decode_clip = decode
    vae.decoded_chunk_sink = lambda chunk: events.append("sink")

    vae._decode(torch.zeros(1, 2, 8, 1, 1))

    assert events == ["decode", "sink", "decode", "sink"]


def test_streamed_encoder_rejects_a_short_clip() -> None:
    encoder = StreamingMp4Encoder(4, 24.0, 24000)
    encoder._encoder.command = lambda *args: [
        sys.executable,
        "-c",
        "import sys; sys.stdin.buffer.read()",
    ]
    try:
        encoder.push(torch.zeros(3, 8, 8, 3, dtype=torch.uint8))
        encoder.set_audio(None)
        with pytest.raises(RuntimeError, match="wrote 3 frames, expected 4"):
            encoder.finish()
    finally:
        encoder.discard()


# An encoder process that fails before reading its input, or after reading all of it. Each
# leaves a diagnostic on stderr that the reported error has to carry.
_ENCODER_DIAGNOSTIC = "encoder diagnostic 4f2a"
_FAILING_ENCODERS = {
    "before_eof": f"import sys; sys.stderr.write({_ENCODER_DIAGNOSTIC!r}); sys.exit(1)",
    "after_eof": (
        f"import sys; sys.stdin.buffer.read(); sys.stderr.write({_ENCODER_DIAGNOSTIC!r}); "
        "sys.exit(1)"
    ),
}


@pytest.mark.parametrize("when", sorted(_FAILING_ENCODERS))
def test_streamed_encoder_reports_a_failed_encode(when: str) -> None:
    encoder = StreamingMp4Encoder(2, 24.0, 24000)
    encoder._encoder.command = lambda *args: [sys.executable, "-c", _FAILING_ENCODERS[when]]
    errors: list[BaseException] = []

    def finish() -> None:
        try:
            encoder.finish()
        except RuntimeError as error:
            errors.append(error)

    try:
        encoder.set_audio(None)
        # Frames larger than a pipe buffer, so an encoder that exits early breaks the pipe.
        encoder.push(torch.zeros(1, 256, 256, 3, dtype=torch.uint8))
        encoder.push(torch.zeros(1, 256, 256, 3, dtype=torch.uint8))
        finisher = threading.Thread(target=finish, daemon=True)
        finisher.start()
        finisher.join(timeout=30)
        assert not finisher.is_alive(), "finish() did not return after the encoder failed"
        assert len(errors) == 1 and "Streaming MP4 encode failed" in str(errors[0])
        assert _ENCODER_DIAGNOSTIC in str(errors[0])
        assert encoder._process.poll() is not None
    finally:
        encoder.discard()


@pytest.mark.parametrize(
    ("encoding_rank", "consumer_takes_mp4", "expected"),
    [(True, False, False), (True, True, True), (False, True, False)],
)
def test_streams_only_for_a_consumer_that_takes_the_mp4(
    encoding_rank: bool, consumer_takes_mp4: bool, expected: bool
) -> None:
    params = VisualGenParams(seed=1, height=64, width=64, num_frames=9, num_inference_steps=2)
    params._accepts_encoded_mp4 = consumer_takes_mp4
    # The request crosses processes as a copy: the consumer's answer must survive it.
    params = params.model_copy(deep=True)
    calls: list[dict] = []
    pipeline = SimpleNamespace(
        forward=lambda **kwargs: calls.append(kwargs),
        _request_conditions=lambda req: {},
        _stream_encode=encoding_rank,
    )
    request = SimpleNamespace(prompt=["a"], params=params)

    H3PipelineBase.infer(pipeline, request)

    assert calls[0]["stream_encode"] is expected


@pytest.mark.parametrize(("rank", "ffmpeg_available"), [(0, False), (1, True)])
def test_only_the_output_worker_with_ffmpeg_creates_an_encoder(
    monkeypatch, rank: int, ffmpeg_available: bool
) -> None:
    monkeypatch.setattr(StreamingMp4Encoder, "is_available", lambda: ffmpeg_available)
    pipeline = SimpleNamespace(
        rank=rank,
        audio_vae=SimpleNamespace(config=SimpleNamespace(sampling_rate=24000)),
    )

    with H3PipelineBase._stream_encoder(pipeline, num_frames=9, enabled=True) as encoder:
        assert encoder is None


def test_worker_encode_failure_discards_partial_mp4(monkeypatch) -> None:
    monkeypatch.setattr(StreamingMp4Encoder, "is_available", lambda: True)
    pipeline = SimpleNamespace(
        rank=0,
        audio_vae=SimpleNamespace(config=SimpleNamespace(sampling_rate=24000)),
        stream_encode_root=None,
    )

    def fail(encoder: StreamingMp4Encoder) -> str:
        with open(encoder.output_path, "wb") as output:
            output.write(b"partial MP4")
        raise RuntimeError("worker encode failed")

    monkeypatch.setattr(StreamingMp4Encoder, "finish", fail)

    with pytest.raises(RuntimeError, match="worker encode failed"):
        with H3PipelineBase._stream_encoder(pipeline, num_frames=9, enabled=True) as encoder:
            assert isinstance(encoder, StreamingMp4Encoder)
            encoder.finish()

    assert not os.path.exists(encoder.directory)


def test_each_pipeline_encodes_under_its_own_root_while_another_creates_encoders(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(StreamingMp4Encoder, "is_available", lambda: True)
    roots = [tmp_path / "first", tmp_path / "second"]
    for root in roots:
        root.mkdir()
    pipelines = [
        SimpleNamespace(
            rank=0,
            audio_vae=SimpleNamespace(config=SimpleNamespace(sampling_rate=24000)),
            stream_encode_root=str(root),
        )
        for root in roots
    ]
    both_open = threading.Barrier(2, timeout=15)

    def encode(pipeline: SimpleNamespace) -> list[str]:
        directories = []
        for _ in range(3):
            with H3PipelineBase._stream_encoder(pipeline, num_frames=9, enabled=True) as encoder:
                both_open.wait()
                directories.append(encoder.directory)
                encoder.discard()
        return directories

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(encode, pipelines))

    for root, directories in zip(roots, results):
        assert [os.path.dirname(directory) for directory in directories] == [str(root)] * 3


def test_encode_wait_counts_only_the_finish_after_the_decode(tmp_path, monkeypatch) -> None:
    now = [100.0]
    events = []
    monkeypatch.setattr(h3_pipeline, "time", SimpleNamespace(perf_counter=lambda: now[0]))

    def delayed_probe() -> bool:
        now[0] += 30.0
        events.append("probe")
        return True

    class DecodeStream:
        def synchronize(self) -> None:
            now[0] += 5.0
            events.append("decode synchronized")

    def finish(encoder: StreamingMp4Encoder) -> str:
        now[0] += 2.0
        events.append("finish")
        return encoder.output_path

    monkeypatch.setattr(StreamingMp4Encoder, "is_available", delayed_probe)
    monkeypatch.setattr(StreamingMp4Encoder, "finish", finish)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: DecodeStream())
    pipeline = SimpleNamespace(
        rank=0,
        audio_vae=SimpleNamespace(config=SimpleNamespace(sampling_rate=24000)),
        stream_encode_root=str(tmp_path),
    )

    with H3PipelineBase._stream_encoder(pipeline, num_frames=9, enabled=True) as encoder:
        path, encode_wait = H3PipelineBase._finish_stream_encoder(encoder)
        encoder.discard()

    assert events == ["probe", "decode synchronized", "finish"]
    assert path == encoder.output_path
    # The probe and the decode tail stay in generation; only the finish is encoding.
    assert encode_wait == pytest.approx(2.0)
    assert H3PipelineBase._finish_stream_encoder(None) == (None, 0.0)


def test_encode_wait_counts_the_staging_waits_during_the_decode(monkeypatch) -> None:
    chunk = torch.zeros(1, 64, 64, 3, dtype=torch.uint8)
    monkeypatch.setattr(stream_encode, "_STAGING_BUDGET_BYTES", chunk.numel())
    unstage = StreamingMp4Encoder._unstage

    def slow_unstage(self, host: torch.Tensor) -> None:
        # An encoder slower than the decode.
        threading.Event().wait(0.1)
        unstage(self, host)

    monkeypatch.setattr(StreamingMp4Encoder, "_unstage", slow_unstage)
    encoder = StreamingMp4Encoder(4, 24.0, 24000)
    encoder._encoder.command = lambda *args: [
        sys.executable,
        "-c",
        "import sys; sys.stdin.buffer.read()",
    ]
    try:
        encoder.set_audio(None)
        push_start = time.perf_counter()
        for _ in range(4):
            encoder.push(chunk)
        pushing = time.perf_counter() - push_start
        # Every push after the first waits for the chunk before it to leave the staging.
        assert 0.2 <= encoder.backpressure_seconds <= pushing
        path, encode_wait = H3PipelineBase._finish_stream_encoder(encoder)
        assert path == encoder.output_path
        assert encode_wait >= encoder.backpressure_seconds
    finally:
        encoder.discard()


def test_writer_failure_of_any_kind_stops_the_encoder_and_is_reported(monkeypatch) -> None:
    popen = stream_encode.subprocess.Popen
    children = []

    class RejectingStdin:
        def __init__(self, stdin) -> None:
            self.stdin = stdin
            self.closed = False

        def fileno(self) -> int:
            return self.stdin.fileno()

        def write(self, data) -> None:
            raise TypeError("unexpected frame buffer 7c1e")

        def close(self) -> None:
            self.closed = True
            self.stdin.close()

    def spawn(*args, **kwargs):
        child = popen(*args, **kwargs)
        child.stdin = RejectingStdin(child.stdin)
        children.append(child)
        return child

    monkeypatch.setattr(stream_encode.subprocess, "Popen", spawn)
    encoder = StreamingMp4Encoder(1, 24.0, 24000)
    # Reads until its input closes, so only a kill or a closed stdin ends it.
    encoder._encoder.command = lambda *args: [
        sys.executable,
        "-c",
        "import sys; sys.stdin.buffer.read()",
    ]
    try:
        encoder.set_audio(None)
        encoder.push(torch.zeros(1, 8, 8, 3, dtype=torch.uint8))
        with pytest.raises(RuntimeError, match="unexpected frame buffer 7c1e"):
            encoder.finish()
        assert len(children) == 1 and children[0].poll() is not None
        assert children[0].stdin.closed
    finally:
        encoder.discard()


def test_discard_kills_and_reaps_a_child_its_writer_left(tmp_path) -> None:
    encoder = StreamingMp4Encoder(1, 24.0, 24000, scratch_root=str(tmp_path))
    encoder._process = stream_encode.subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], stdin=stream_encode.subprocess.PIPE
    )
    encoder.discard()
    assert encoder._process.returncode is not None
    assert encoder._process.stdin.closed
    assert not os.path.exists(encoder.directory)


@pytest.mark.parametrize("state", ["writer_failed", "discarded"])
def test_push_reports_a_failed_or_discarded_encode_when_the_chunk_fits(state: str) -> None:
    encoder = StreamingMp4Encoder(1, 24.0, 24000)
    try:
        encoder.set_audio(None)
        if state == "writer_failed":
            encoder._error = TypeError("writer failure 51d0")
            expected = "writer failure 51d0"
        else:
            encoder._aborted.set()
            expected = "discarded"
        with pytest.raises(RuntimeError, match=expected):
            encoder.push(torch.zeros(1, 8, 8, 3, dtype=torch.uint8))
        assert encoder._chunks.empty() and encoder._staged_bytes == 0
    finally:
        encoder.discard()


@pytest.mark.parametrize("spawn_ends", ["failed", "child"])
def test_discard_does_not_wait_on_a_spawn_that_never_returns(monkeypatch, spawn_ends: str) -> None:
    spawning, release = threading.Event(), threading.Event()
    popen = stream_encode.subprocess.Popen
    children = []

    def stuck_spawn(*args, **kwargs):
        spawning.set()
        release.wait(30)
        if spawn_ends == "failed":
            raise OSError("spawn released by the test")
        # A child that would never exit on its own.
        child = popen(
            [sys.executable, "-c", "import time; time.sleep(30)"], **{**kwargs, "stderr": None}
        )
        children.append(child)
        return child

    monkeypatch.setattr(stream_encode.subprocess, "Popen", stuck_spawn)
    monkeypatch.setattr(stream_encode, "_STALL_TIMEOUT_SECONDS", 0.2)
    encoder = StreamingMp4Encoder(1, 24.0, 24000)
    try:
        encoder.set_audio(None)
        encoder.push(torch.zeros(1, 8, 8, 3, dtype=torch.uint8))
        assert spawning.wait(10)
        discard_start = time.perf_counter()
        encoder.discard()
        assert time.perf_counter() - discard_start < 5
        assert not os.path.exists(encoder.directory)
        # The spawn returns after the discard gave up on it: the writer still stops its child.
        release.set()
        encoder._thread.join(10)
        assert not encoder._thread.is_alive()
        for child in children:
            assert child.poll() is not None and child.stdin.closed
    finally:
        release.set()
        encoder.discard()


def test_encoder_timeout_kills_a_child_that_never_reads(monkeypatch) -> None:
    encoder = StreamingMp4Encoder(1, 24.0, 24000)
    handoff = threading.Event()
    popen = stream_encode.subprocess.Popen

    def observe_spawn(*args, **kwargs):
        child = popen(*args, **kwargs)
        handoff.set()
        return child

    monkeypatch.setattr(stream_encode.subprocess, "Popen", observe_spawn)
    monkeypatch.setattr(stream_encode, "_STALL_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr(stream_encode, "_PROGRESS_POLL_SECONDS", 0.02)
    encoder._encoder.command = lambda *args: [sys.executable, "-c", "import time; time.sleep(30)"]
    try:
        encoder.set_audio(None)
        encoder.push(torch.zeros(1, 256, 256, 3, dtype=torch.uint8))
        assert handoff.wait(10)
        with pytest.raises(RuntimeError, match="timed out"):
            encoder.finish()
        assert encoder._process is not None and encoder._process.poll() is not None
        assert not os.path.exists(encoder.directory)
    finally:
        encoder.discard()


def test_encoder_timeout_spares_a_flush_that_keeps_writing(monkeypatch) -> None:
    encoder = StreamingMp4Encoder(1, 24.0, 24000)
    monkeypatch.setattr(stream_encode, "_STALL_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(stream_encode, "_PROGRESS_POLL_SECONDS", 0.02)
    # Reads every frame, then writes the output for longer than the stall timeout.
    flush = (
        "import sys, time\n"
        "sys.stdin.buffer.read()\n"
        "with open(sys.argv[1], 'ab') as out:\n"
        "    for _ in range(10):\n"
        "        out.write(b'x'); out.flush(); time.sleep(0.1)\n"
    )
    encoder._encoder.command = lambda *args: [sys.executable, "-c", flush, args[-1]]
    try:
        encoder.set_audio(None)
        encoder.push(torch.zeros(1, 8, 8, 3, dtype=torch.uint8))
        assert encoder.finish() == encoder.output_path
        assert os.path.getsize(encoder.output_path) == 10
    finally:
        encoder.discard()


def test_encoder_timeout_spares_a_flush_that_only_computes(monkeypatch) -> None:
    encoder = StreamingMp4Encoder(1, 24.0, 24000)
    monkeypatch.setattr(stream_encode, "_STALL_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(stream_encode, "_PROGRESS_POLL_SECONDS", 0.02)
    # Reads every frame, computes for longer than the stall timeout, then writes the output once.
    flush = (
        "import sys, time\n"
        "sys.stdin.buffer.read()\n"
        "end = time.monotonic() + 1.5\n"
        "while time.monotonic() < end:\n"
        "    pass\n"
        "open(sys.argv[1], 'wb').write(b'x')\n"
    )
    encoder._encoder.command = lambda *args: [sys.executable, "-c", flush, args[-1]]
    try:
        encoder.set_audio(None)
        encoder.push(torch.zeros(1, 8, 8, 3, dtype=torch.uint8))
        assert encoder.finish() == encoder.output_path
        assert os.path.getsize(encoder.output_path) == 1
    finally:
        encoder.discard()


def test_encoder_flush_limit_kills_a_child_that_computes_forever(monkeypatch) -> None:
    encoder = StreamingMp4Encoder(1, 24.0, 24000)
    monkeypatch.setattr(stream_encode, "_STALL_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(stream_encode, "_FLUSH_LIMIT_SECONDS", 1.0)
    monkeypatch.setattr(stream_encode, "_PROGRESS_POLL_SECONDS", 0.02)
    spin = "import sys\nsys.stdin.buffer.read()\nwhile True:\n    pass\n"
    encoder._encoder.command = lambda *args: [sys.executable, "-c", spin]
    try:
        encoder.set_audio(None)
        encoder.push(torch.zeros(1, 8, 8, 3, dtype=torch.uint8))
        with pytest.raises(RuntimeError, match="did not finish within 1 s after its input closed"):
            encoder.finish()
        assert encoder._process.poll() is not None
        assert not os.path.exists(encoder.directory)
    finally:
        encoder.discard()


def test_encoder_timeout_kills_an_idle_child_after_its_input_closes(monkeypatch) -> None:
    encoder = StreamingMp4Encoder(1, 24.0, 24000)
    monkeypatch.setattr(stream_encode, "_STALL_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(stream_encode, "_PROGRESS_POLL_SECONDS", 0.02)
    idle = "import sys, time\nsys.stdin.buffer.read()\ntime.sleep(30)\n"
    encoder._encoder.command = lambda *args: [sys.executable, "-c", idle]
    try:
        encoder.set_audio(None)
        encoder.push(torch.zeros(1, 8, 8, 3, dtype=torch.uint8))
        with pytest.raises(RuntimeError, match="no progress"):
            encoder.finish()
        assert encoder._process.poll() is not None
        assert not os.path.exists(encoder.directory)
    finally:
        encoder.discard()


def test_encoder_timeout_ignores_a_stalled_child_that_keeps_logging(monkeypatch) -> None:
    encoder = StreamingMp4Encoder(1, 24.0, 24000)
    monkeypatch.setattr(stream_encode, "_STALL_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(stream_encode, "_PROGRESS_POLL_SECONDS", 0.02)
    chatty = (
        "import sys, time\n"
        "while True:\n"
        "    sys.stderr.write('frame= 0\\n'); sys.stderr.flush(); time.sleep(0.01)\n"
    )
    encoder._encoder.command = lambda *args: [sys.executable, "-c", chatty]
    try:
        encoder.set_audio(None)
        encoder.push(torch.zeros(1, 256, 256, 3, dtype=torch.uint8))
        with pytest.raises(RuntimeError, match="no progress"):
            encoder.finish()
        assert encoder._process.poll() is not None
        assert not os.path.exists(encoder.directory)
    finally:
        encoder.discard()


class _PausedEvent:
    def __init__(self) -> None:
        self.release = threading.Event()

    def synchronize(self) -> None:
        assert self.release.wait(30)


def test_encoder_timeout_and_discard_are_bounded_on_a_paused_readiness_event(monkeypatch) -> None:
    encoder = StreamingMp4Encoder(2, 24.0, 24000)
    monkeypatch.setattr(stream_encode, "_STALL_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(stream_encode, "_PROGRESS_POLL_SECONDS", 0.02)
    reader = "import sys; sys.stdin.buffer.read()"
    encoder._encoder.command = lambda *args: [sys.executable, "-c", reader]
    paused = _PausedEvent()
    try:
        encoder.set_audio(None)
        encoder.push(torch.zeros(1, 8, 8, 3, dtype=torch.uint8))
        encoder._stage(torch.zeros(1, 8, 8, 3, dtype=torch.uint8), paused)
        with pytest.raises(RuntimeError, match="no progress"):
            encoder.finish()
        assert encoder._thread.is_alive()
        assert not os.path.exists(encoder.directory)
    finally:
        paused.release.set()
        encoder._thread.join(10)
        encoder.discard()
    assert not encoder._thread.is_alive()


def test_push_waits_while_the_staged_frames_exceed_the_budget(monkeypatch) -> None:
    frame_bytes = 256 * 256 * 3
    monkeypatch.setattr(stream_encode, "_STAGING_BUDGET_BYTES", 2 * frame_bytes)
    monkeypatch.setattr(stream_encode, "_PROGRESS_POLL_SECONDS", 0.02)
    encoder = StreamingMp4Encoder(6, 24.0, 24000)
    # Takes one frame every 50 ms, more slowly than the pushes below arrive.
    slow = (
        "import sys, time\n"
        f"while sys.stdin.buffer.read({frame_bytes}):\n"
        "    time.sleep(0.05)\n"
        "open(sys.argv[1], 'wb').write(b'mp4')\n"
    )
    encoder._encoder.command = lambda *args: [sys.executable, "-c", slow, args[-1]]
    staged = []
    try:
        encoder.set_audio(None)
        for _ in range(6):
            encoder.push(torch.zeros(1, 256, 256, 3, dtype=torch.uint8))
            staged.append(encoder._staged_bytes)
        assert encoder.finish() == encoder.output_path
        assert max(staged) <= 2 * frame_bytes
        assert encoder._staged_bytes == 0
    finally:
        encoder.discard()


def test_a_failed_write_reaches_a_producer_waiting_on_the_budget(monkeypatch) -> None:
    width = 512
    # Leave room for Python's buffered stdin write as well as the kernel pipe.
    height = 2 * _PIPE_CAPACITY_BYTES // (width * 3) + 1
    frame = torch.zeros(1, height, width, 3, dtype=torch.uint8)
    frame_bytes = frame.numel()
    monkeypatch.setattr(stream_encode, "_STAGING_BUDGET_BYTES", frame_bytes)
    monkeypatch.setattr(stream_encode, "_STALL_TIMEOUT_SECONDS", 30.0)
    monkeypatch.setattr(stream_encode, "_PROGRESS_POLL_SECONDS", 0.02)
    encoder = StreamingMp4Encoder(2, 24.0, 24000)
    # The child never reads, so a frame larger than the requested pipe holds the write open.
    encoder._encoder.command = lambda *args: [sys.executable, "-c", "import time; time.sleep(30)"]
    waiting, spawned = threading.Event(), threading.Event()
    wait = encoder._wait
    popen = stream_encode.subprocess.Popen

    def observed_wait(ready):
        if encoder._thread is not None:
            waiting.set()
        return wait(ready)

    def observe_spawn(*args, **kwargs):
        child = popen(*args, **kwargs)
        spawned.set()
        return child

    encoder._wait = observed_wait
    monkeypatch.setattr(stream_encode.subprocess, "Popen", observe_spawn)
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        encoder.set_audio(None)
        encoder.push(frame)
        assert spawned.wait(10)
        second = pool.submit(encoder.push, frame)
        assert waiting.wait(10)
        assert not second.done()
        encoder._process.kill()
        with pytest.raises(RuntimeError, match="ffmpeg exited"):
            second.result(timeout=10)
        encoder.discard()
        assert not encoder._thread.is_alive()
        assert encoder._staged_bytes == 0
    finally:
        # Ends a producer still waiting, before the pool joins it.
        encoder.discard()
        pool.shutdown(wait=True)


def test_discard_while_preparing_command_does_not_spawn_ffmpeg(monkeypatch) -> None:
    encoder = StreamingMp4Encoder(1, 24.0, 24000)
    preparing, release, attempted = (threading.Event() for _ in range(3))

    def command(*args):
        preparing.set()
        assert release.wait(10)
        return [sys.executable, "-c", "import time; time.sleep(30)"]

    popen = stream_encode.subprocess.Popen

    def observe_spawn(*args, **kwargs):
        attempted.set()
        return popen(*args, **kwargs)

    encoder._encoder.command = command
    monkeypatch.setattr(stream_encode.subprocess, "Popen", observe_spawn)
    abort = threading.Thread(target=encoder.discard, daemon=True)
    try:
        encoder.set_audio(None)
        encoder.push(torch.zeros(1, 8, 8, 3, dtype=torch.uint8))
        assert preparing.wait(10)
        abort.start()
        assert encoder._aborted.wait(10)
    finally:
        release.set()
        if abort.ident is not None:
            abort.join(timeout=10)
        else:
            encoder.discard()
    assert not abort.is_alive()
    assert not attempted.is_set()
    assert not os.path.exists(encoder.directory)


def test_stalled_wav_write_does_not_block_finish(monkeypatch) -> None:
    # Before ffmpeg starts there is no child to kill: the bounded writer join must end the wait.
    monkeypatch.setattr(stream_encode, "_STALL_TIMEOUT_SECONDS", 0.5)
    monkeypatch.setattr(stream_encode, "_PROGRESS_POLL_SECONDS", 0.05)
    encoder = StreamingMp4Encoder(1, 24.0, 24000)
    writing, release = threading.Event(), threading.Event()

    def stalled_write(*args):
        writing.set()
        assert release.wait(30)
        return os.path.join(encoder.directory, "audio.wav")

    encoder._encoder.write_padded_wav = stalled_write
    try:
        encoder.set_audio(torch.zeros(2400))
        encoder.push(torch.zeros(1, 8, 8, 3, dtype=torch.uint8))
        assert writing.wait(10)
        with pytest.raises(RuntimeError, match="timed out"):
            encoder.finish()
        assert encoder._aborted.is_set()
        assert encoder._thread.is_alive()
        assert not os.path.exists(encoder.directory)
    finally:
        release.set()
        encoder._thread.join(timeout=10)
    assert not encoder._thread.is_alive()


def test_sink_failure_keeps_both_decode_participants_on_the_collective_path(monkeypatch) -> None:
    # A barrier stands in for each tile collective. A premature exception leaves its peer waiting.
    tiles = threading.Barrier(2, timeout=10)
    y = torch.zeros(1, 3, 2, 2, 2)
    monkeypatch.setattr(h3_vae, "unpatchify_video_tokens", lambda *args: y)
    offloader = SimpleNamespace(context_if_requested=lambda name: nullcontext())

    def fail_sink(frames):
        raise RuntimeError("injected frame staging failure")

    def run(rank):
        vae = _vae(16, 0, 4)
        vae._internal_dict = FrozenDict(
            latent_channels=3, latents_mean=[0.0] * 3, latents_std=[1.0] * 3
        )

        def decode(latents, return_dict):
            for chunk in latents.split(1, dim=2):
                tiles.wait()
                if vae.decoded_chunk_sink is not None:
                    vae.decoded_chunk_sink(chunk)
            return (latents,)

        vae.decode = decode
        args = (vae, offloader, torch.device("cpu"), 1, y, 0, 2, 2, 2)
        if rank == 0:
            with pytest.raises(RuntimeError, match="injected frame staging failure"):
                h3_vae.decode_video(*args, frame_sink=fail_sink)
        else:
            assert h3_vae.decode_video(*args) is not None
        assert vae.decoded_chunk_sink is None
        return h3_vae.decode_video(*args)

    with ThreadPoolExecutor(max_workers=2) as pool:
        rank0 = pool.submit(run, 0)
        rank1 = pool.submit(run, 1)
        assert torch.equal(rank0.result(timeout=15), rank1.result(timeout=15))


def _run_audio_failure_rank(rank: int, rendezvous: str) -> None:
    dist = torch.distributed
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=15)
    )
    try:
        group = dist.new_group([0, 1], backend="gloo", timeout=timedelta(seconds=15))
        pipeline = SimpleNamespace(
            rank=rank,
            _parallel_vae_enabled=True,
            pipeline_config=SimpleNamespace(
                visual_gen_mapping=SimpleNamespace(vae_ranks=[0, 1], vae_group=group)
            ),
            offloader=SimpleNamespace(requested_components=set),
            _device=torch.device("cpu"),
        )
        latents = torch.ones(1)
        video_calls = []

        def video(rows):
            video_calls.append(rank)
            result = rows.clone()
            dist.all_reduce(result, group=group)
            return result

        def request(failing_rank):
            def audio(rows):
                if rank == failing_rank:
                    raise MemoryError("audio allocation failed")
                return rows + 1

            return H3PipelineBase.decode_latents(
                pipeline,
                latents,
                video,
                extra_latents={"audio": (latents, audio)},
                audio_first=True,
            )

        for failing_rank in (1, 0):
            with pytest.raises(MemoryError, match="audio allocation failed"):
                request(failing_rank)
            assert not video_calls

        video_result, audio_result = request(None)
        assert video_calls == [rank]
        assert video_result.item() == audio_result.item() == 2
    finally:
        dist.destroy_process_group()


def test_parallel_audio_failure_reaches_both_ranks_before_video(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    torch.multiprocessing.spawn(
        _run_audio_failure_rank, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2
    )
