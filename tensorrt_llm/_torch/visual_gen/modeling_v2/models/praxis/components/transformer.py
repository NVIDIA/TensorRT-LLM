# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""The Praxis-1 DiT: video backbone plus action expert over one chunk-causal window."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ..config import PraxisArchConfig
from .action_expert import ActionExpert
from .backbone import PraxisBackbone
from .layers import MoEFeedForward


class PraxisTransformer(nn.Module):
    """Video backbone plus action expert; parameter and buffer names equal the checkpoint keys.

    Build it, load a checkpoint state dict (``strict=True``), move it to its device, then call
    :meth:`post_load_weights` once before the first forward. The bf16 checkpoints keep
    ``*.ffn.expert_bias`` in float32; a module dtype cast leaves that buffer in float32.
    """

    def __init__(self, config: PraxisArchConfig) -> None:
        super().__init__()
        self.config = config
        self.backbone = PraxisBackbone(config)
        self.action_expert = ActionExpert(config)

    def post_load_weights(self) -> None:
        """Lay the routed expert banks out for the MoE implementation (see ``prepare_experts``)."""
        for module in self.modules():
            if isinstance(module, MoEFeedForward):
                module.prepare_experts()

    @torch.no_grad()
    def forward(
        self,
        hidden_states: Tensor,
        encoder_hidden_states: Tensor,
        timestep: Tensor,
        *,
        anchor: Tensor,
        clean: Tensor | None,
        noised_actions: Tensor,
        action_timestep: Tensor,
        proprio: Tensor,
        decode: bool = True,
        act: bool = True,
    ) -> tuple[Tensor | None, Tensor | None]:
        """Velocity of the window: ``(video, action)``, None for a part that is not computed.

        Args:
            hidden_states: ``[1, C, K * F, h, w]`` noised video latent of the K chunks
                (``C = latent_channels``, the 2x2-patched policy latent).
            encoder_hidden_states: ``[1, L, text_dim]`` text encoder states.
            timestep: ``[1, K]`` flow time of each chunk, in the model dtype.
            anchor: ``[1, C, 1, h, w]`` latent of the anchor frame.
            clean: ``[1, C, (K - 1) * F, h, w]`` clean latents of chunks 0 to K-2, or None when
                ``K == 1``.
            noised_actions: ``[1, K * F, action_dim]`` noised actions, one token per latent frame.
            action_timestep: ``[1, K]`` float32 flow time of the actions of each chunk.
            proprio: ``[1, K, proprio_dim]`` boundary pose of each chunk.
            decode: Run the decoder tower and return the video velocity.
            act: Run the action expert and return the action velocity.

        Returns:
            The video velocity ``[1, C, K * F, h, w]`` and the action velocity
            ``[1, K * F, action_dim]``, in the model dtype.
        """
        cond, taps = self.backbone.encoder(
            text=encoder_hidden_states,
            anchor=anchor,
            clean=clean,
            noised=hidden_states,
            timesteps=timestep,
        )
        video = None
        if decode:
            video = self.backbone.decoder(noised=hidden_states, cond=cond, timesteps=timestep)
        if not act:
            return video, None
        chunk = taps.frames_per_chunk
        action = self.action_expert(
            taps=taps.taps,
            embeddings=taps.embeddings,
            rope_ids=taps.rope_ids,
            num_global=taps.num_global,
            num_clean_frames=taps.num_clean_frames,
            num_noised_frames=taps.num_noised_frames,
            tokens_per_frame=taps.tokens_per_frame,
            chunk_size=chunk,
            noised_actions=noised_actions.to(taps.embeddings.dtype),
            action_timesteps=action_timestep.repeat_interleave(chunk, dim=1),
            proprio=proprio.to(taps.embeddings.dtype).repeat_interleave(chunk, dim=1),
        )
        return video, action
