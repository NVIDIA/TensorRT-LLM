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
from types import SimpleNamespace

import pytest
import torch
from diffusers import AutoencoderKLMiniMaxH3
from diffusers.configuration_utils import FrozenDict

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.tiled_vae import (
    TiledAutoencoderKLMiniMaxH3,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.pipeline import H3PipelineBase
from tensorrt_llm._torch.visual_gen.stream_encode import STREAM_ENCODE_ENV, StreamingMp4Encoder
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


# An encoder process that fails before reading its input, or after reading all of it.
_FAILING_ENCODERS = {
    "before_eof": "import sys; sys.exit(1)",
    "after_eof": "import sys; sys.stdin.buffer.read(); sys.exit(1)",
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
        encoder.push(torch.zeros(1, 8, 8, 3, dtype=torch.uint8))
        encoder.push(torch.zeros(1, 8, 8, 3, dtype=torch.uint8))
        finisher = threading.Thread(target=finish, daemon=True)
        finisher.start()
        finisher.join(timeout=30)
        assert not finisher.is_alive(), "finish() did not return after the encoder failed"
        assert len(errors) == 1 and "Streaming MP4 encode failed" in str(errors[0])
        assert encoder._process.poll() is not None
    finally:
        encoder.discard()


@pytest.mark.parametrize(
    ("switch", "consumer_takes_mp4", "expected"),
    [("1", False, False), ("1", True, True), ("0", True, False)],
)
def test_streams_only_for_a_consumer_that_takes_the_mp4(
    monkeypatch, switch: str, consumer_takes_mp4: bool, expected: bool
) -> None:
    monkeypatch.setenv(STREAM_ENCODE_ENV, switch)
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


@pytest.mark.parametrize("warmup", [True, False])
def test_warmup_removes_its_streamed_mp4(tmp_path, warmup: bool) -> None:
    directory = tmp_path / "encoder"
    directory.mkdir()
    (directory / "video.mp4").write_bytes(b"mp4")
    encoder = SimpleNamespace(
        finish=lambda: str(directory / "video.mp4"),
        discard=lambda: shutil.rmtree(directory),
    )

    path = H3PipelineBase._finish_stream_encode(SimpleNamespace(_is_warmup=warmup), encoder)

    if warmup:
        assert path is None and not directory.exists()
    else:
        assert path == str(directory / "video.mp4") and os.path.exists(path)
