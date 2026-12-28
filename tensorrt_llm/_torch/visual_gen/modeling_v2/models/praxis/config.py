# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Architecture of the Praxis-1 DiT: the two-tower video backbone and the action expert.

The defaults are the published checkpoints' backbone with the single-arm (DROID) action expert.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from .ops.window_layout import FRAME_STRIDE, ROW_STRIDE

GLOBAL_ORDER = ("register", "anchor", "text")
# The routing bias is the only float32 tensor of the bf16 checkpoints.
FP32_TENSORS = ("*.ffn.expert_bias",)
_MISSING = object()


@dataclass(frozen=True)
class PraxisArchConfig:
    """Shapes and numerics switches of the Praxis-1 DiT.

    Attributes:
        dim: Width of both backbone towers.
        timestep_dim: Width of the random Fourier features of the flow time.
        num_registers: Register tokens at the start of each tower.
        head_dim: Backbone attention head width.
        num_kv_heads: Backbone key/value heads (``dim // head_dim`` query heads).
        attention_backend: FlexAttention kernel on CUDA, ``"flash"`` or ``"triton"``.
        dense_ffn_hidden: Hidden width of the dense SwiGLU feed-forwards.
        num_routed_experts: Routed experts of an MoE feed-forward.
        top_k: Routed experts per token.
        expert_hidden: Hidden width of each routed expert and of the shared expert.
        routed_scaling_factor: Scale of the normalized routing weights.
        rope_base: Backbone rotary base.
        rope_effective_dim: Rotating channels of a backbone head.
        rope_table_size: Split point of the two-part rotary angle.
        text_dim: Width of the text encoder states.
        latent_channels: Channels of the 2x2-patched policy latent the encoder reads.
        encoder_depth: Encoder blocks.
        encoder_dense_blocks: Encoder blocks with a dense feed-forward, a prefix ``0..n-1``.
        tap_blocks: Encoder blocks whose outputs the cross blocks of the action expert read.
        decoder_depth: Decoder blocks.
        decoder_dense_blocks: Decoder blocks with a dense feed-forward, a prefix ``0..n-1``.
        decoder_patch: Spatial patch ``(ph, pw)`` between the encoder and decoder grids.
        decoder_channels: Channels of the full-resolution latent the decoder reads and predicts.
        encoder_zero_add: Add ``+ 0.0`` to the encoder output, turning ``-0.0`` into ``+0.0``.
        decoder_zero_add: The same for the decoder output.
        expert_dim: Width of the action expert.
        expert_layers: Action expert blocks; even blocks cross-attend, odd blocks self-attend.
        expert_heads: Action expert heads.
        expert_head_dim: Action expert head width.
        expert_trunk_dim: Width of the encoder states the expert reads.
        action_dim: Action patch width (actions of ``action_frames_per_token`` frames).
        proprio_dim: Proprio patch width.
        num_future_per_chunk: Learned future tokens per chunk.
        max_chunks: Chunks of the future-token chunk embedding.
        expert_rope_dim: Width the expert rotary table covers (the expert head width).
        expert_rope_effective_dim: Rotating channels of an expert head.
        expert_rope_base: Expert rotary base.
        expert_rope_table_size: Split point of the expert's two-part rotary angle.
        clean_only_conditioning: The expert's cross-attention skips the noised frames.
        head_plus_zero: Add ``+ 0.0`` to the action head output.
    """

    dim: int = 3072
    timestep_dim: int = 128
    num_registers: int = 4
    head_dim: int = 128
    num_kv_heads: int = 8
    attention_backend: Literal["flash", "triton"] = "flash"
    dense_ffn_hidden: int = 11520
    num_routed_experts: int = 128
    top_k: int = 8
    expert_hidden: int = 1280
    routed_scaling_factor: float = 2.5
    rope_base: int = 26_000_000
    rope_effective_dim: int = 64
    rope_table_size: int = 1_000_000
    text_dim: int = 2048
    latent_channels: int = 192
    encoder_depth: int = 14
    encoder_dense_blocks: tuple[int, ...] = (0, 1)
    tap_blocks: tuple[int, ...] = (0, 2, 4, 6, 7, 9, 11, 13)
    decoder_depth: int = 6
    decoder_dense_blocks: tuple[int, ...] = (0,)
    decoder_patch: tuple[int, int] = (2, 2)
    decoder_channels: int = 48
    encoder_zero_add: bool = True
    decoder_zero_add: bool = True
    expert_dim: int = 1024
    expert_layers: int = 16
    expert_heads: int = 16
    expert_head_dim: int = 64
    expert_trunk_dim: int = 3072
    action_dim: int = 40
    proprio_dim: int = 10
    num_future_per_chunk: int = 8
    max_chunks: int = 16
    expert_rope_dim: int = 64
    expert_rope_effective_dim: int = 64
    expert_rope_base: int = 26_000_000
    expert_rope_table_size: int = 1_000_000
    clean_only_conditioning: bool = False
    head_plus_zero: bool = True

    def __post_init__(self) -> None:
        for name in ("encoder_dense_blocks", "tap_blocks", "decoder_dense_blocks", "decoder_patch"):
            object.__setattr__(self, name, tuple(int(i) for i in getattr(self, name)))
        problems = [
            message
            for ok, message in (
                (self.dim % self.head_dim == 0, "dim is not a multiple of head_dim"),
                (self.num_heads % self.num_kv_heads == 0, "heads are not a multiple of KV heads"),
                (self.attention_backend in ("flash", "triton"), "attention_backend"),
                (0 < self.top_k <= self.num_routed_experts, "top_k"),
                (
                    self.encoder_dense_blocks == tuple(range(len(self.encoder_dense_blocks)))
                    and len(self.encoder_dense_blocks) <= self.encoder_depth,
                    "encoder dense blocks must be a prefix of the encoder blocks",
                ),
                (
                    self.decoder_dense_blocks == tuple(range(len(self.decoder_dense_blocks)))
                    and len(self.decoder_dense_blocks) <= self.decoder_depth,
                    "decoder dense blocks must be a prefix of the decoder blocks",
                ),
                (
                    all(0 <= i < self.encoder_depth for i in self.tap_blocks),
                    "tap blocks must be encoder blocks",
                ),
                (
                    len(self.tap_blocks) == (self.expert_layers + 1) // 2,
                    "one tap per cross block of the action expert",
                ),
                (
                    len(self.decoder_patch) == 2
                    and self.latent_channels == self.decoder_channels * self.patch_area,
                    "latent_channels must be decoder_channels times the (ph, pw) patch area",
                ),
                (self.expert_trunk_dim == self.dim, "the expert reads encoder states"),
                (self.expert_rope_dim == self.expert_head_dim, "expert rope covers its heads"),
            )
            if not ok
        ]
        if problems:
            raise ValueError(f"invalid Praxis-1 architecture: {problems}")

    @property
    def num_heads(self) -> int:
        """Backbone query heads."""
        return self.dim // self.head_dim

    @property
    def patch_area(self) -> int:
        """Decoder tokens per encoder token."""
        return self.decoder_patch[0] * self.decoder_patch[1]

    @classmethod
    def from_model_config(cls, model_config: Mapping[str, Any]) -> PraxisArchConfig:
        """Read the architecture from a checkpoint's model config; refuse variants it cannot run.

        Args:
            model_config: The ``model_config`` of a LeRobot ``config.json``, which is the whole
                ``config.json`` of the native layout (``"model_type": "praxis"``).
        """
        _require_supported(model_config)
        backbone, expert = model_config["backbone"], model_config["action_expert"]
        moe, rope, enc, dec = (
            backbone["moe"],
            backbone["rope"],
            backbone["encoder"],
            backbone["decoder"],
        )
        return cls(
            dim=backbone["dim"],
            timestep_dim=backbone["timestep_dim"],
            num_registers=backbone["num_registers"],
            head_dim=backbone["attention"]["head_dim"],
            num_kv_heads=backbone["attention"]["num_kv_heads"],
            attention_backend=backbone["attention"]["backend"],
            dense_ffn_hidden=backbone["dense_ffn_hidden"],
            num_routed_experts=moe["num_routed_experts"],
            top_k=moe["top_k_routed"],
            expert_hidden=moe["expert_hidden"],
            routed_scaling_factor=moe["routed_scaling_factor"],
            rope_base=rope["base"],
            rope_effective_dim=rope["effective_dim"],
            rope_table_size=rope["efficient_cache_max"],
            text_dim=enc["input_projections"]["TextEncodingTensor"]["c_in"],
            latent_channels=enc["input_projections"]["VideoTensor"]["c_in"],
            encoder_depth=enc["depth"],
            encoder_dense_blocks=tuple(enc["dense_blocks"]),
            tap_blocks=tuple(enc["tap_blocks"]),
            decoder_depth=dec["depth"],
            decoder_dense_blocks=tuple(dec["dense_blocks"]),
            decoder_patch=tuple(dec["unpatch_factor"][1:]),
            decoder_channels=dec["input_projections"]["VideoTensor"]["c_in"],
            encoder_zero_add=enc["positive_zero_residual_add"],
            decoder_zero_add=dec["positive_zero_residual_add"],
            expert_dim=expert["dim"],
            expert_layers=expert["num_layers"],
            expert_heads=expert["num_heads"],
            expert_head_dim=expert["head_dim"],
            expert_trunk_dim=expert["trunk_dim"],
            action_dim=expert["action_patch_dim"],
            proprio_dim=expert["proprio_patch_dim"],
            num_future_per_chunk=expert["num_future_per_chunk"],
            max_chunks=expert["max_chunks"],
            expert_rope_dim=expert["rope"]["dim"],
            expert_rope_effective_dim=expert["rope"]["effective_dim"],
            expert_rope_base=expert["rope"]["base"],
            expert_rope_table_size=expert["rope"]["table_size"],
            clean_only_conditioning=expert["clean_only_conditioning"],
            head_plus_zero=expert["head_plus_zero"],
        )


def _lookup(config: Mapping[str, Any], path: str) -> Any:
    value: Any = config
    for key in path.split("."):
        if not isinstance(value, Mapping) or key not in value:
            return _MISSING
        value = value[key]
    return value


def _require_supported(config: Mapping[str, Any]) -> None:
    """Raise on a variant whose numerics this implementation does not reproduce.

    The first group of keys must be present. A key of the second group may be missing, but when
    present it must hold the value the implementation hard-codes.
    """
    backbone = config["backbone"]
    dim, head_dim = backbone["dim"], backbone["attention"]["head_dim"]
    decoder_channels = backbone["decoder"]["input_projections"]["VideoTensor"]["c_in"]
    required: Sequence[tuple[str, Any]] = (
        ("backbone.layout", "chunk_causal"),
        ("backbone.modulation_dtype", "mixed"),
        ("backbone.attention.rope_after_norm", False),
        ("backbone.attention.backend", frozenset({"flash", "triton"})),
        ("backbone.moe.router_activation", "sigmoid"),
        ("action_expert.rope.kind", "trunk"),
        ("action_expert.rope.order", "before_norm"),
        ("action_expert.global_order", list(GLOBAL_ORDER)),
        # Runway's loader refuses a config without it (the serving offset is another variant).
        ("action_expert.future_chunk_offset", "zero"),
    )
    if_present: Sequence[tuple[str, Any]] = (
        ("fp32_tensors", list(FP32_TENSORS)),
        ("backbone.norm_eps", 1e-6),
        ("backbone.norm_compute_dtype", "float32"),
        ("backbone.attention.num_heads", dim // head_dim),
        ("backbone.attention.gated", True),
        ("backbone.attention.qk_norm_eps", 1e-6),
        ("backbone.attention.qk_norm_compute_dtype", "float32"),
        ("backbone.attention.flex_block_size", 128),
        ("backbone.rope.dim", head_dim),
        ("backbone.rope.max_intra", ROW_STRIDE),
        ("backbone.rope.max_inter", FRAME_STRIDE),
        ("backbone.rope.chunked_video_layout", True),
        ("backbone.rope.time_scale", 1.0),
        ("backbone.moe.shared_expert", True),
        ("backbone.moe.num_experts", backbone["moe"]["num_routed_experts"] + 1),
        ("backbone.moe.top_k", backbone["moe"]["top_k_routed"] + 1),
        ("backbone.moe.router_dtype", "float32"),
        ("backbone.moe.routed_weight_layout", "expert_first"),
        ("backbone.encoder.input_projections.TextEncodingTensor.timestep_modulated", False),
        ("backbone.encoder.input_projections.VideoTensor.timestep_modulated", True),
        ("backbone.encoder.output_projections.VideoTensor.c_out", dim),
        ("backbone.decoder.modulation_dim", dim),
        ("backbone.decoder.input_projections.VideoTensor.timestep_modulated", True),
        ("backbone.decoder.output_projections.VideoTensor.c_out", decoder_channels),
        ("action_expert.tap_norm", True),
    )
    unsupported = [
        f"{path}={value!r}" if value is not _MISSING else f"{path} is missing"
        for path, expected in required
        if not _matches(value := _lookup(config, path), expected)
    ]
    unsupported += [
        f"{path}={value!r}"
        for path, expected in if_present
        if (value := _lookup(config, path)) is not _MISSING and not _matches(value, expected)
    ]
    if backbone["decoder"]["unpatch_factor"][0] != 1:
        unsupported.append("backbone.decoder.unpatch_factor: the temporal factor must be 1")
    if unsupported:
        raise ValueError(f"unsupported Praxis-1 variant: {unsupported}")


def _matches(value: Any, expected: Any) -> bool:
    """``expected`` is a value, a list, or a frozenset of allowed values."""
    if isinstance(expected, frozenset):
        return value in expected
    if isinstance(expected, list):
        return (
            isinstance(value, Sequence) and not isinstance(value, str) and list(value) == expected
        )
    return value == expected
