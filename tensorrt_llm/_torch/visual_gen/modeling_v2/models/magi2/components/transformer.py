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
"""MAGI-2 joint audio-video diffusion transformer."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.models.modeling import BaseDiffusionModel
from tensorrt_llm._torch.visual_gen.utils import SequenceSharder

from ..config import NUM_MODALITIES
from ..packing import TokenLayout, patchify_video, unpatchify_video
from .attention import Attention
from .attention_backends import AttentionResources, build_sink_attention
from .feed_forward import Experts, FeedForward
from .functional import rms_norm
from .hyper_connection import NUM_STREAMS, HyperConnection


def time_embedding(timesteps: torch.Tensor, channels: int) -> torch.Tensor:
    """FP32 [N,channels] table of [cos | sin] embeddings for N timesteps in [0, 1]."""
    half = channels // 2
    steps = torch.arange(half, device=timesteps.device, dtype=torch.float32)
    frequencies = torch.exp(-math.log(10000) * steps / half)
    angles = timesteps.float()[:, None] * 1000.0 * frequencies
    return torch.cat([angles.cos(), angles.sin()], dim=1)


def rope_tables(positions: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 [S,48] cosine and sine tables: 16 bands for each of time, row and column."""
    bands = head_dim // 8
    steps = torch.arange(bands, device=positions.device, dtype=torch.float32)
    angles = (positions.unsqueeze(-1) * 10000.0 ** (-steps / bands)).flatten(1)
    return angles.cos(), angles.sin()


class TransformerBlock(nn.Module):
    def __init__(self, attention: Attention, feed_forward: FeedForward, hidden_size: int):
        super().__init__()
        groups = attention.norm.shape[0]
        self.attention_connection = HyperConnection(hidden_size, groups)
        self.attention = attention
        self.feed_forward_connection = HyperConnection(hidden_size, groups)
        self.feed_forward = feed_forward

    def forward(
        self,
        streams: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        group_rows: list[int],
        num_tokens: int,
    ) -> torch.Tensor:
        post, mix, x = self.attention_connection.enter(streams, group_rows)
        x = self.attention(x, rope, group_rows, num_tokens)
        streams = self.attention_connection.leave(streams, x, post, mix)
        post, mix, x = self.feed_forward_connection.enter(streams, group_rows)
        x = self.feed_forward(x, group_rows)
        return self.feed_forward_connection.leave(streams, x, post, mix)


class Magi2Transformer(BaseDiffusionModel):
    """Predicts the flow of one sample's video and audio latents.

    Classifier-free guidance runs the branches as separate samples because their text lengths
    differ. With Ulysses, every rank holds an equal share of the rows and of the experts.
    """

    def __init__(self, model_config: DiffusionModelConfig, resources: AttentionResources):
        super().__init__(model_config)
        config = model_config.pretrained_config
        vgm = model_config.visual_gen_mapping
        ulysses_size = vgm.ulysses_size if vgm is not None else 1
        ulysses_group = vgm.ulysses_group if ulysses_size > 1 else None
        self.ulysses_rank = vgm.ulysses_rank if ulysses_size > 1 else 0
        self.sharder = SequenceSharder.from_vgm(vgm, num_attention_heads=config.num_attention_heads)
        if config.num_expert_heads % ulysses_size:
            raise ValueError(
                f"MAGI-2 splits its {config.num_expert_heads} expert heads evenly over the Ulysses "
                f"ranks; ulysses_size={ulysses_size} does not divide them."
            )
        hidden_size = config.hidden_size
        self.head_dim = config.attention_head_dim
        self.time_channels = config.time_channels
        backend = build_sink_attention(
            model_config.attention,
            config.num_attention_heads // ulysses_size,
            self.head_dim,
            resources,
        )

        width = NUM_STREAMS * hidden_size
        self.video_in = nn.Linear(config.video_channels, width)
        self.audio_in = nn.Linear(config.audio_channels, width)
        self.text_in = nn.Linear(config.text_channels, width)
        self.blocks = nn.ModuleList()
        for index in range(config.num_layers):
            dense = index in config.dense_layers
            attention = Attention(
                hidden_size,
                config.num_attention_heads,
                self.head_dim,
                groups=NUM_MODALITIES if dense else 1,
                backend=backend,
                ulysses_size=ulysses_size,
                ulysses_group=ulysses_group,
            )
            experts = None
            if not dense:
                experts = Experts(
                    config.num_expert_heads,
                    hidden_size // config.num_expert_heads,
                    config.num_experts,
                    config.num_experts_per_token,
                    config.expert_intermediate_size,
                    config.expert_scale,
                    ulysses_size,
                    ulysses_group,
                )
            feed_forward = FeedForward(
                hidden_size,
                config.dense_intermediate_size if dense else config.shared_intermediate_size,
                NUM_MODALITIES,
                experts,
            )
            self.blocks.append(TransformerBlock(attention, feed_forward, hidden_size))
        self.video_norm = nn.Parameter(torch.empty(width))
        self.video_out = nn.Linear(width, config.video_channels, bias=False)
        self.audio_norm = nn.Parameter(torch.empty(width))
        self.audio_out = nn.Linear(width, config.audio_channels, bias=False)

    def forward(
        self,
        video: torch.Tensor,
        audio: torch.Tensor,
        text: torch.Tensor,
        timestep: torch.Tensor,
        image: torch.Tensor | None = None,
        image_mark: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the FP32 flow of ``video`` [48,T,H,W] and ``audio`` [L,64].

        ``text`` is [S,5120]. ``timestep`` is a scalar in [0, 1]. ``image`` is the [48,1,h,w] latent
        of a conditioning frame and ``image_mark`` its [1,5120] text feature.
        """
        layout = TokenLayout(
            video=tuple(video.shape[1:]),
            audio=audio.shape[0],
            text=text.shape[0],
            image=tuple(image.shape[2:]) if image is not None else None,
        )
        num_rows = -(-layout.num_tokens // self.sharder.size)
        start = self.sharder.rank * num_rows
        rows = slice(start, start + num_rows)
        video_rows, audio_rows, text_rows = layout.modality_rows(rows.start, rows.stop)

        video_tokens = patchify_video(video)
        if image is not None:
            video_tokens = torch.cat([video_tokens, patchify_video(image)])
            text = torch.cat([text, image_mark])
        padding = max(text_rows.stop - text.shape[0], 0)
        text = F.pad(text, (0, 0, 0, padding))
        hidden = torch.cat(
            [
                self.video_in(video_tokens[video_rows].float()),
                self.audio_in(audio[audio_rows].float()),
                self.text_in(text[text_rows].float()),
            ]
        )
        group_rows = [table.stop - table.start for table in (video_rows, audio_rows, text_rows)]

        # The time embedding takes the place of the first channels of every token.
        times = time_embedding(
            torch.stack([torch.zeros_like(timestep), timestep]), self.time_channels
        )
        noisy = F.pad(layout.is_noisy(video.device), (0, padding))[rows]
        hidden[:, : self.time_channels] = times[noisy.long()]
        positions = F.pad(layout.positions(video.device), (0, 0, 0, padding))[rows]
        rope = rope_tables(positions, self.head_dim)

        streams = hidden.to(torch.bfloat16).unflatten(1, (NUM_STREAMS, -1))
        del hidden  # The FP32 copy would otherwise stay allocated through all blocks.
        for block in self.blocks:
            streams = block(streams, rope, group_rows, layout.num_tokens)
        hidden = streams.flatten(1)

        num_video, *_ = layout.segments
        video_hidden, audio_hidden, _ = hidden.split(group_rows)
        flow = hidden.new_zeros(
            hidden.shape[0], max(video.shape[0], audio.shape[1]), dtype=torch.float32
        )
        flow[: group_rows[0], : video.shape[0]] = self.video_out(
            rms_norm(video_hidden, self.video_norm)
        )
        audio_slice = slice(group_rows[0], group_rows[0] + group_rows[1])
        flow[audio_slice, : audio.shape[1]] = self.audio_out(
            rms_norm(audio_hidden, self.audio_norm)
        )
        flow = self.sharder.gather(flow, dim=0, unpad_to=layout.num_tokens)
        audio_start = video_tokens.shape[0]
        return (
            unpatchify_video(flow[:num_video, : video.shape[0]], layout.video),
            flow[audio_start : audio_start + layout.audio, : audio.shape[1]],
        )
