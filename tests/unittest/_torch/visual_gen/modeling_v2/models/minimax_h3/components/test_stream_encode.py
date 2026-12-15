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

import hashlib
import os
import shutil
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from diffusers import AutoencoderKLMiniMaxH3
from diffusers.configuration_utils import FrozenDict

from tensorrt_llm._torch.visual_gen import stream_encode
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import vae as h3_vae
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.tiled_vae import (
    TiledAutoencoderKLMiniMaxH3,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.pipeline import (
    _H3_STREAM_ENCODE_ENV,
    H3PipelineBase,
)
from tensorrt_llm._torch.visual_gen.stream_encode import StreamingMp4Encoder
from tensorrt_llm.media.encoding import save_videos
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


@pytest.mark.parametrize("geometry", [(17, 3, 4), (16, 0, 4), (9, 2, 2)])
@pytest.mark.parametrize("num_latent_frames", [5, 8, 13, 24, 31])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_streamed_decode_matches_whole_clip(
    geometry: tuple[int, int, int], num_latent_frames: int, dtype: torch.dtype
) -> None:
    vae = _vae(*geometry)
    generator = torch.Generator().manual_seed(num_latent_frames)
    z = torch.randn(1, 2, num_latent_frames, 3, 4, generator=generator).to(dtype)
    expected = AutoencoderKLMiniMaxH3._decode(vae, z)

    chunks: list[torch.Tensor] = []
    vae.frame_sink = chunks.append
    assert vae._decode(z).numel() == 0
    streamed = torch.cat(chunks, dim=2)

    assert streamed.dtype == expected.dtype
    assert streamed.shape == expected.shape
    assert torch.equal(streamed, expected)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs the ffmpeg CLI")
@pytest.mark.parametrize("chunk_sizes", [(29,), (17, 3, 9), (1,) * 29])
def test_streamed_mp4_matches_whole_clip_encode(tmp_path, chunk_sizes: tuple[int, ...]) -> None:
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
        digest = hashlib.sha256(open(streamed, "rb").read()).hexdigest()
    finally:
        encoder.discard()

    assert digest == hashlib.sha256(open(whole, "rb").read()).hexdigest()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs the ffmpeg CLI")
def test_streamed_encoder_rejects_a_short_clip() -> None:
    encoder = StreamingMp4Encoder(4, 24.0, 24000)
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
    ("switch", "consumer_takes_mp4", "expected"),
    [(None, False, False), (None, True, True), ("1", True, True), ("0", True, False)],
)
def test_streams_only_for_a_consumer_that_takes_the_mp4(
    monkeypatch, switch: str | None, consumer_takes_mp4: bool, expected: bool
) -> None:
    if switch is None:
        monkeypatch.delenv(_H3_STREAM_ENCODE_ENV, raising=False)
    else:
        monkeypatch.setenv(_H3_STREAM_ENCODE_ENV, switch)
    params = VisualGenParams(seed=1, height=64, width=64, num_frames=9, num_inference_steps=2)
    params._accepts_encoded_mp4 = consumer_takes_mp4
    # The request crosses processes as a copy: the consumer's answer must survive it.
    params = params.model_copy(deep=True)
    calls: list[dict] = []
    pipeline = SimpleNamespace(
        forward=lambda **kwargs: calls.append(kwargs),
        _request_conditions=lambda req: {},
    )
    request = SimpleNamespace(prompt=["a"], params=params)

    H3PipelineBase.infer(pipeline, request)

    assert calls[0]["stream_encode"] is expected


def test_startup_warmup_keeps_frames(monkeypatch) -> None:
    monkeypatch.delenv(_H3_STREAM_ENCODE_ENV, raising=False)
    calls: list[dict] = []
    pipeline = SimpleNamespace(forward=lambda **kwargs: calls.append(kwargs))

    H3PipelineBase._run_warmup(pipeline, height=64, width=64, num_frames=9, steps=2)

    assert len(calls) == 1
    assert calls[0].get("stream_encode", False) is False


@pytest.mark.parametrize(
    ("rank", "ffmpeg_available", "expected"), [(0, False, False), (0, True, True), (1, True, False)]
)
def test_only_the_output_worker_with_ffmpeg_creates_an_encoder(
    monkeypatch, rank: int, ffmpeg_available: bool, expected: bool
) -> None:
    monkeypatch.setattr(StreamingMp4Encoder, "is_available", lambda: ffmpeg_available)
    pipeline = SimpleNamespace(
        rank=rank,
        audio_vae=SimpleNamespace(config=SimpleNamespace(sampling_rate=24000)),
    )

    with H3PipelineBase._stream_encoder(pipeline, num_frames=9, enabled=True) as encoder:
        if expected:
            assert isinstance(encoder, StreamingMp4Encoder)
            encoder.discard()
        else:
            assert encoder is None


def test_worker_encode_failure_discards_partial_mp4(monkeypatch) -> None:
    monkeypatch.setattr(StreamingMp4Encoder, "is_available", lambda: True)
    pipeline = SimpleNamespace(
        rank=0,
        audio_vae=SimpleNamespace(config=SimpleNamespace(sampling_rate=24000)),
    )

    def fail(encoder: StreamingMp4Encoder) -> str:
        with open(encoder.output_path, "wb") as output:
            output.write(b"partial MP4")
        raise RuntimeError("worker encode failed")

    monkeypatch.setattr(StreamingMp4Encoder, "finish", fail)

    with pytest.raises(RuntimeError, match="worker encode failed"):
        with H3PipelineBase._stream_encoder(pipeline, num_frames=9, enabled=True) as encoder:
            assert encoder is not None
            encoder.finish()

    assert not os.path.exists(encoder.directory)


def test_encoder_timeout_kills_a_child_that_never_reads(monkeypatch) -> None:
    encoder = StreamingMp4Encoder(1, 24.0, 24000)
    handoff = threading.Event()
    popen = stream_encode.subprocess.Popen

    def observe_spawn(*args, **kwargs):
        child = popen(*args, **kwargs)
        handoff.set()
        return child

    monkeypatch.setattr(stream_encode.subprocess, "Popen", observe_spawn)
    monkeypatch.setattr(stream_encode, "_FINISH_TIMEOUT_SECONDS", 0.1)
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
                if vae.frame_sink is not None:
                    vae.frame_sink(chunk)
            return (latents,)

        vae.decode = decode
        args = (vae, offloader, torch.device("cpu"), 1, y, 0, 2, 2, 2)
        if rank == 0:
            with pytest.raises(RuntimeError, match="injected frame staging failure"):
                h3_vae.decode_video(*args, frame_sink=fail_sink)
        else:
            assert h3_vae.decode_video(*args) is not None
        assert vae.frame_sink is None
        return h3_vae.decode_video(*args)

    with ThreadPoolExecutor(max_workers=2) as pool:
        rank0 = pool.submit(run, 0)
        rank1 = pool.submit(run, 1)
        assert torch.equal(rank0.result(timeout=15), rank1.result(timeout=15))


def test_audio_failure_keeps_both_decode_participants_on_the_collective_path() -> None:
    # A barrier stands in for each tile collective. Streaming decodes the audio first, so an
    # audio failure raised at once would leave the peer waiting in the video decode.
    tiles = threading.Barrier(2, timeout=10)
    latents = torch.zeros(1, 3, 2, 2, 2)

    def run(rank):
        pipeline = SimpleNamespace(
            rank=rank,
            _parallel_vae_enabled=True,
            pipeline_config=SimpleNamespace(visual_gen_mapping=SimpleNamespace(vae_ranks=[0, 1])),
            offloader=SimpleNamespace(requested_components=set),
            _device=torch.device("cpu"),
        )
        calls = []

        def decode_video(z):
            calls.append("video")
            for _ in range(2):
                tiles.wait()
            return z + 1

        def request(fail):
            def decode_audio(z):
                calls.append("audio")
                if fail:
                    raise RuntimeError("injected audio decode failure")
                return z + 2

            return H3PipelineBase.decode_latents(
                pipeline,
                latents,
                decode_video,
                extra_latents={"audio": (latents, decode_audio)},
                audio_first=True,
            )

        if rank == 0:
            with pytest.raises(RuntimeError, match="injected audio decode failure"):
                request(fail=True)
        else:
            request(fail=False)
        assert calls == ["audio", "video"]
        # The next request runs on both ranks.
        return request(fail=False)

    with ThreadPoolExecutor(max_workers=2) as pool:
        rank0 = pool.submit(run, 0)
        rank1 = pool.submit(run, 1)
        for result in (rank0.result(timeout=30), rank1.result(timeout=30)):
            video, audio = result
            assert torch.equal(video, latents + 1) and torch.equal(audio, latents + 2)
