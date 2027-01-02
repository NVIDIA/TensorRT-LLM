# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replicated Pixtral image tower and learned spatial projector."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from transformers.activations import ACT2FN

from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention
from tensorrt_llm._torch.models.modeling_multimodal_encoder import MultimodalEncoderMixin
from tensorrt_llm._torch.models.modeling_multimodal_utils import (
    VisionNormalization,
    normalize_vision_pixels,
)
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.inputs.evs import compute_retention_mask
from tensorrt_llm.inputs.multimodal import MultimodalParams

from .decoder import rms_norm
from .deployment import VISION_CALL_MAX_PATCHES, check_vision_config, video_temporal_patch_size
from .manifest import load_unquantized, row_window

_VISION_PREFIX = "model.vision_tower."
_PROJECTOR_PREFIX = "model.multi_modal_projector."
_VIDEO_PATCH_PREFIX = "model.video_patch_conv."
_PIXTRAL_EPS = 1e-5
_VISION_MASK_PADDING = 0

# Encoder-only thop_attention constants: omit KV pool arguments and use padding mask.
_VISION_CALL_CONSTANTS = dict(
    k=None,
    v=None,
    output_sf=None,
    kv_cache_block_offsets=None,
    host_kv_cache_pool_pointers=None,
    host_kv_cache_pool_mapping=None,
    tokens_per_block=None,
    use_paged_context_fmha=False,
    is_fused_qkv=True,
    update_kv_cache=True,
    predicted_tokens_per_seq=1,
    local_layer_idx=0,
    max_context_q_len_override=None,
    cache_indirection=None,
    kv_scale_orig_quant=None,
    kv_scale_quant_orig=None,
    out_scale=None,
    quant_mode=0,
    beam_width=1,
    mask_type=_VISION_MASK_PADDING,
    q_scaling=1.0,
    position_embedding_type=0,
    rotary_inv_freq=None,
    rotary_cos_sin=None,
    rope_dim=0,
    rope_base=10000.0,
    rope_scale_type=0,
    rope_scale=1.0,
    rope_short_m_scale=1.0,
    rope_long_m_scale=1.0,
    rope_max_positions=1024,
    rope_original_max_positions=1024,
    attention_input_type=0,
    is_mla_enable=False,
    chunked_prefill_buffer_batch_size=1,
    attention_sinks=None,
    block_ids_per_seq=None,
    latent_cache=None,
    q_pe=None,
    q_lora_rank=None,
    kv_lora_rank=None,
    qk_nope_head_dim=None,
    qk_rope_head_dim=None,
    v_head_dim=None,
    rope_append=None,
    attention_chunk_size=None,
    softmax_stats_tensor=None,
    is_spec_decoding_enabled=False,
    use_spec_decoding=False,
    is_spec_dec_tree=False,
    spec_decoding_generation_lengths=None,
    spec_decoding_position_offsets=None,
    spec_decoding_packed_mask=None,
    spec_decoding_bl_tree_mask_offset=None,
    spec_decoding_bl_tree_mask=None,
    spec_bl_tree_first_sparse_mask_offset_kv=None,
    sparse_kv_indices=None,
    sparse_kv_offsets=None,
    sparse_attn_indices=None,
    sparse_attn_offsets=None,
    sparse_attn_indices_block_size=0,
    mrope_rotary_cos_sin=None,
    mrope_position_deltas=None,
    helix_position_offsets=None,
    helix_is_inactive_rank=None,
    is_cross=False,
    cross_kv=None,
    relative_attention_bias=None,
    relative_attention_max_distance=0,
    kv_norm_weight=None,
    kv_norm_eps=1e-6,
    skip_correction_threshold=0.0,
)


def _cat_or_none(chunks: Sequence[torch.Tensor]) -> torch.Tensor | None:
    if not chunks:
        return None
    return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)


def _frame_calls(
    grid: Sequence[tuple[int, int, int]], max_rows: int
) -> list[list[tuple[int, int, int]]]:
    """Pack whole items and split long videos at tubelet boundaries under max_rows."""
    calls: list[list[tuple[int, int, int]]] = [[]]
    room = max_rows
    for frames, height, width in grid:
        area = height * width
        if area > max_rows:
            raise ValueError(
                f"Frame grid {height}x{width} ({area} patches) exceeds "
                f"max_call_tokens ({max_rows})."
            )
        frames_per_call = max_rows // area
        while frames:
            take = min(frames, frames_per_call)
            cost = take * area
            if cost > room:
                calls.append([])
                room = max_rows
            calls[-1].append((take, height, width))
            room -= cost
            frames -= take
    return calls


def _frame_attention_args(
    seq_lens: Sequence[int], device: torch.device
) -> dict[str, torch.Tensor | int]:
    """Build encoder-only attention arguments with one bidirectional sequence per frame."""
    host_lengths = torch.tensor(
        seq_lens, dtype=torch.int32, device="cpu", pin_memory=prefer_pinned()
    )
    device_lengths = host_lengths.to(device, non_blocking=True)
    max_length = max(seq_lens)
    num_patches = sum(seq_lens)
    return dict(
        sequence_length=device_lengths,
        context_lengths=device_lengths,
        host_past_key_value_lengths=host_lengths,
        host_context_lengths=host_lengths,
        host_request_types=torch.zeros_like(host_lengths),
        host_total_kv_lens=torch.tensor([num_patches, 0], dtype=torch.int32, device="cpu"),
        max_num_requests=len(seq_lens),
        max_context_length=max_length,
        max_seq_len=max_length,
        attention_window_size=max_length,
        num_contexts=len(seq_lens),
        num_ctx_tokens=num_patches,
    )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


def fuse_video_template(
    projected: torch.Tensor,
    grid: tuple[int, int, int],
    merge_size: int,
    rate: float,
    template: Sequence[int],
    text_embedding: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Keep row ends and timestamp text in their true positions after spatial pruning."""
    mask = compute_retention_mask(projected, grid, merge_size, rate)
    ids = torch.tensor(template, device=projected.device)
    # The template begins at the first patch and ends at the last frame terminator.
    patches_in_text = ids == ids[0]
    keep = torch.ones_like(patches_in_text)
    keep[patches_in_text] = mask
    retained_ids = ids[keep]
    fused = text_embedding(retained_ids)
    fused[retained_ids == ids[0]] = projected[mask]
    return fused


def axial_cos_sin_table(side: int, head_dim: int, theta: float) -> torch.Tensor:
    """`[side * side, head_dim]` fp32: per position id, `cos(f) | sin(f)` of the
    `head_dim / 2` rotated pairs -- the first half turned by the row, the second
    by the column."""
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(side, dtype=torch.float32)
    rows = torch.outer(pos, inv[0::2])  # [side, head_dim / 4]
    cols = torch.outer(pos, inv[1::2])
    angles = torch.cat(
        [
            rows[:, None, :].expand(side, side, -1),
            cols[None, :, :].expand(side, side, -1),
        ],
        dim=-1,
    ).reshape(side * side, head_dim // 2)
    return torch.cat([angles.cos(), angles.sin()], dim=-1)


def _flatten_patch_conv(t: torch.Tensor) -> torch.Tensor:
    """Conv2d weight `[H, C, p, p]` -> GEMM weight `[H, C * p * p]`."""
    return t.reshape(t.shape[0], -1)


def _merge_patch_major(merge: int) -> Callable[[torch.Tensor], torch.Tensor]:
    """Merge weight `[H, H * s * s]` with inputs `(channel, patch)` -> `(patch, channel)`."""

    def transform(t: torch.Tensor) -> torch.Tensor:
        out, cols = t.shape
        return (
            t.reshape(out, cols // (merge * merge), merge * merge)
            .transpose(1, 2)
            .reshape(out, cols)
        )

    return transform


def _manifest(vision: "ShortcutVisionFrontend") -> dict:
    """param key -> list of (checkpoint key, source window | None, destination
    rows | None, transform | None), the form of the targets' weight tables."""
    hd, il = vision.num_heads * vision.head_dim, vision.intermediate_size
    out = {
        "patch": [(_VISION_PREFIX + "patch_conv.weight", None, None, _flatten_patch_conv)],
        "ln_pre": [(_VISION_PREFIX + "ln_pre.weight", None, None, None)],
        "proj_norm": [(_PROJECTOR_PREFIX + "norm.weight", None, None, None)],
        "merge": [
            (
                _PROJECTOR_PREFIX + "patch_merger.merging_layer.weight",
                None,
                None,
                _merge_patch_major(vision.merge_size),
            )
        ],
        "proj_1": [(_PROJECTOR_PREFIX + "linear_1.weight", None, None, None)],
        "proj_2": [(_PROJECTOR_PREFIX + "linear_2.weight", None, None, None)],
    }
    if vision.has_video_patch_conv:
        out["video_patch"] = [(_VIDEO_PATCH_PREFIX + "weight", None, None, None)]
    for i in range(vision.num_layers):
        p = f"{_VISION_PREFIX}transformer.layers.{i}."
        a, f = p + "attention.", p + "feed_forward."
        out[f"l{i}_attn_norm"] = [(p + "attention_norm.weight", None, None, None)]
        out[f"l{i}_ffn_norm"] = [(p + "ffn_norm.weight", None, None, None)]
        out[f"l{i}_qkv"] = [
            (a + f"{name}_proj.weight", None, row_window(k * hd, hd), None)
            for k, name in enumerate(("q", "k", "v"))
        ]
        out[f"l{i}_o"] = [(a + "o_proj.weight", None, None, None)]
        out[f"l{i}_gate_up"] = [
            (f + "gate_proj.weight", None, row_window(0, il), None),
            (f + "up_proj.weight", None, row_window(il, il), None),
        ]
        out[f"l{i}_down"] = [(f + "down_proj.weight", None, None, None)]
    return out


class ShortcutVisionFrontend(nn.Module, MultimodalEncoderMixin):
    """Produce identical image embeddings on each participating decoder rank."""

    multimodal_data_device_paths = ("image.patches", "video.patches")
    supported_encoder_attention_backends = frozenset()
    max_call_tokens = VISION_CALL_MAX_PATCHES
    # ModelEngine initializes and reserves this cache on PP rank 0 only.
    supports_encoder_cache = True
    supports_mm_encoder_item_scheduling = False
    supports_vision_gpu_normalize = True

    def __init__(self, config: Any, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        if dtype != torch.bfloat16:
            raise ValueError("The Shortcut vision tower requires BF16 activations.")
        cfg = config
        check_vision_config(cfg)
        vision = cfg.vision_config
        heads, hidden, inter = (
            vision.num_attention_heads,
            vision.hidden_size,
            vision.intermediate_size,
        )
        self.head_dim = vision.head_dim
        # Reducing sharded BF16 image projections changes the checkpoint's feature rows.
        # Keep the vision tower whole; the text decoder owns its parallel mapping.
        self.num_heads = heads
        self.intermediate_size = inter
        self.num_layers = vision.num_hidden_layers
        self.patch = vision.patch_size
        self.merge_size = cfg.spatial_merge_size
        self.video_temporal_patch_size = video_temporal_patch_size(cfg)
        self.has_video_patch_conv = self.video_temporal_patch_size > 1
        self.video_patch_width = 3 * self.video_temporal_patch_size * self.patch**2
        self.side = vision.image_size // self.patch
        self.theta = vision.rope_parameters["rope_theta"]
        self.proj_eps = cfg.projector_norm_eps
        self.act = ACT2FN[cfg.projector_hidden_act]
        text_width = cfg.text_config.hidden_size

        def parameter(*shape: int) -> nn.Parameter:
            return nn.Parameter(torch.empty(*shape, dtype=torch.bfloat16), requires_grad=False)

        self.w = nn.ParameterDict(
            {
                "patch": parameter(hidden, 3 * self.patch**2),
                "ln_pre": parameter(hidden),
                "proj_norm": parameter(hidden),
                "merge": parameter(hidden, hidden * self.merge_size**2),
                "proj_1": parameter(text_width, hidden),
                "proj_2": parameter(text_width, text_width),
            }
        )
        if self.has_video_patch_conv:
            self.w["video_patch"] = parameter(
                hidden, 3 * self.video_temporal_patch_size, self.patch, self.patch
            )
        for i in range(self.num_layers):
            prefix = f"l{i}_"
            self.w.update(
                {
                    prefix + "attn_norm": parameter(hidden),
                    prefix + "qkv": parameter(3 * hidden, hidden),
                    prefix + "o": parameter(hidden, hidden),
                    prefix + "ffn_norm": parameter(hidden),
                    prefix + "gate_up": parameter(2 * self.intermediate_size, hidden),
                    prefix + "down": parameter(hidden, self.intermediate_size),
                }
            )
        self.register_buffer("rotary_table", None, persistent=False)
        self._text_embedding: Callable[[torch.Tensor], torch.Tensor] | None = None
        self._workspaces: dict[torch.cuda.Stream, torch.Tensor] = {}
        self._pos_cache: dict[
            tuple[int, int, torch.device, torch.cuda.Stream | None], torch.Tensor
        ] = {}
        self._vision_gpu_normalize = False
        self._vision_normalization: VisionNormalization | None = None
        self._vision_lut_warmed = False

    def set_text_embedding(self, text_embedding: Callable[[torch.Tensor], torch.Tensor]) -> None:
        # A module here must stay unregistered: the decoder already owns its table.
        self._text_embedding = (
            text_embedding.forward if isinstance(text_embedding, nn.Module) else text_embedding
        )

    def cache_derived_state(self) -> None:
        self._pos_cache.clear()
        with torch.device(self.w["patch"].device):
            self.rotary_table = axial_cos_sin_table(self.side, self.head_dim, self.theta)

    def post_load_weights(self) -> None:
        self.cache_derived_state()

    def setup_attn_metadata(
        self, max_num_tokens: int, attention_metadata_capacity: dict[str, int] | None = None
    ) -> None:
        """Each tower call builds encoder-only attention arguments from its frames."""
        if self._vision_gpu_normalize and self.w["patch"].is_cuda and not self._vision_lut_warmed:
            normalize_vision_pixels(
                torch.zeros(
                    (1, 3, self.patch * self.patch),
                    dtype=torch.uint8,
                    device=self.w["patch"].device,
                ),
                self._vision_normalization
                or VisionNormalization(
                    1.0 / 255.0,
                    (0.0, 0.0, 0.0),
                    (1.0, 1.0, 1.0),
                    torch.bfloat16,
                    torch.float32,
                ),
            )
            self._vision_lut_warmed = True

    def _merge_positions(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        key = (h, w, device, stream)
        pos = self._pos_cache.get(key)
        if pos is None:
            m = self.merge_size
            rows = torch.arange(h, device=device).reshape(h // m, m)
            cols = torch.arange(w, device=device).reshape(w // m, m)
            pos = (rows[:, None, :, None] * self.side + cols[None, :, None, :]).reshape(-1)
            self._pos_cache[key] = pos
        return pos

    def _rope_for_grid(
        self, grid: Sequence[tuple[int, int, int]], device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = []
        for frames, h, w in grid:
            pos = self._merge_positions(h, w, device)
            if frames > 1:
                pos = pos.expand(frames, -1).reshape(-1)
            positions.append(pos)
        all_pos = positions[0] if len(positions) == 1 else torch.cat(positions)
        cosine, sine = self.rotary_table[all_pos].to(dtype).chunk(2, dim=-1)
        return torch.cat([cosine, cosine], -1), torch.cat([sine, sine], -1)

    @torch.no_grad()
    def load_weights(self, weights: Mapping) -> None:
        entries = _manifest(self)
        actual = {
            key
            for key in weights
            if key.startswith((_VISION_PREFIX, _PROJECTOR_PREFIX, _VIDEO_PATCH_PREFIX))
        }
        expected = {key for tensors in entries.values() for key, *_ in tensors}
        if actual != expected:
            raise ValueError(
                f"Vision weight mismatch: missing {sorted(expected - actual)[:4]}, "
                f"unexpected {sorted(actual - expected)[:4]}"
            )
        for name, tensors in entries.items():
            load_unquantized(self.w[name], tensors, weights)

    def _attention(
        self,
        x: torch.Tensor,
        prefix: str,
        cosine: torch.Tensor,
        sine: torch.Tensor,
        attention_args: dict[str, torch.Tensor | int] | None,
        workspace: torch.Tensor | None,
        attn_out: torch.Tensor | None,
        seq_lens: list[int],
    ) -> torch.Tensor:
        packed = F.linear(x, self.w[prefix + "qkv"])
        q_packed, k_packed, v = packed.chunk(3, dim=-1)
        q, k = _apply_rotary_pos_emb(
            q_packed.view(-1, self.num_heads, self.head_dim),
            k_packed.view(-1, self.num_heads, self.head_dim),
            cosine,
            sine,
        )
        if x.is_cuda:
            q_packed.view(-1, self.num_heads, self.head_dim).copy_(q)
            k_packed.view(-1, self.num_heads, self.head_dim).copy_(k)
            attention = thop_attention(
                q=packed,
                output=attn_out,
                workspace=workspace,
                num_heads=self.num_heads,
                num_kv_heads=self.num_heads,
                head_size=self.head_dim,
                **attention_args,
                **_VISION_CALL_CONSTANTS,
            )
        else:
            outputs = []
            values = v.view(-1, self.num_heads, self.head_dim)
            for qi, ki, vi in zip(
                q.split(seq_lens), k.split(seq_lens), values.split(seq_lens), strict=True
            ):
                output = F.scaled_dot_product_attention(
                    qi.transpose(0, 1).unsqueeze(0),
                    ki.transpose(0, 1).unsqueeze(0),
                    vi.transpose(0, 1).unsqueeze(0),
                    is_causal=False,
                )
                outputs.append(output.squeeze(0).transpose(0, 1).reshape(len(qi), -1))
            attention = torch.cat(outputs, dim=0)
        return F.linear(attention, self.w[prefix + "o"])

    def patch_embeddings(self, patches: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """Apply the checkpoint's patch projection to flat RGB patch rows."""
        return F.linear(patches, self.w["patch"])

    def _block(
        self,
        x: torch.Tensor,
        i: int,
        cosine: torch.Tensor,
        sine: torch.Tensor,
        attention_args: dict[str, torch.Tensor | int] | None,
        workspace: torch.Tensor | None,
        attn_out: torch.Tensor | None,
        seq_lens: list[int],
    ) -> torch.Tensor:
        prefix = f"l{i}_"
        normalized = rms_norm(x, self.w[prefix + "attn_norm"], _PIXTRAL_EPS)
        x = x + self._attention(
            normalized, prefix, cosine, sine, attention_args, workspace, attn_out, seq_lens
        )
        normalized = rms_norm(x, self.w[prefix + "ffn_norm"], _PIXTRAL_EPS)
        gate, up = F.linear(normalized, self.w[prefix + "gate_up"]).chunk(2, dim=-1)
        return x + F.linear(F.silu(gate) * up, self.w[prefix + "down"])

    def _validate_grid(
        self, grid: Sequence[tuple[int, int, int]], seq_lens: list[int], patch_count: int
    ) -> None:
        expected_lens = []
        valid = bool(grid)
        for frames, h, w in grid:
            valid = (
                valid
                and frames > 0
                and h > 0
                and w > 0
                and not h % self.merge_size
                and not w % self.merge_size
                and max(h, w) <= self.side
            )
            expected_lens.extend([h * w] * frames)
        if not valid or seq_lens != expected_lens or patch_count != sum(seq_lens):
            raise ValueError(
                "Image patches and grid dimensions are inconsistent with the vision tower."
            )

    def _encode_embedded_chunk(
        self,
        embedded: torch.Tensor,
        grid: Sequence[tuple[int, int, int]],
        seq_lens: list[int],
    ) -> torch.Tensor:
        cosine, sine = self._rope_for_grid(grid, embedded.device, embedded.dtype)
        attention_args = None
        workspace = None
        attn_out = None
        if embedded.is_cuda:
            attention_args = _frame_attention_args(seq_lens, embedded.device)
            stream = torch.cuda.current_stream(embedded.device)
            workspace = self._workspaces.get(stream)
            if workspace is None:
                workspace = torch.empty(0, dtype=torch.int8, device=embedded.device)
                self._workspaces[stream] = workspace
            attn_out = torch.empty(
                (embedded.shape[0], self.num_heads * self.head_dim),
                dtype=embedded.dtype,
                device=embedded.device,
            )
        x = rms_norm(embedded, self.w["ln_pre"], _PIXTRAL_EPS)
        for i in range(self.num_layers):
            x = self._block(x, i, cosine, sine, attention_args, workspace, attn_out, seq_lens)
        return x

    def _embed_slice(
        self,
        image_patches: torch.Tensor | None,
        video_patches: torch.Tensor | None,
        start: int,
        end: int,
    ) -> torch.Tensor:
        image_rows = 0 if image_patches is None else len(image_patches)
        parts = []
        if start < image_rows:
            parts.append(F.linear(image_patches[start : min(end, image_rows)], self.w["patch"]))
        if end > image_rows:
            weight = (
                self.w["video_patch"].flatten(1) if self.has_video_patch_conv else self.w["patch"]
            )
            parts.append(
                F.linear(
                    video_patches[max(start, image_rows) - image_rows : end - image_rows], weight
                )
            )
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def _encode_batched(
        self,
        image_patches: torch.Tensor | None,
        video_patches: torch.Tensor | None,
        grid: Sequence[tuple[int, int, int]],
        seq_lens: list[int],
    ) -> torch.Tensor:
        for patches in (image_patches, video_patches):
            if patches is not None and patches.dtype != torch.bfloat16:
                raise ValueError(
                    f"Vision patches must be normalized to bfloat16, got {patches.dtype}."
                )
        total_rows = (0 if image_patches is None else len(image_patches)) + (
            0 if video_patches is None else len(video_patches)
        )
        self._validate_grid(grid, seq_lens, total_rows)
        calls = _frame_calls(grid, self.max_call_tokens)
        if len(calls) == 1:
            embedded = self._embed_slice(image_patches, video_patches, 0, total_rows)
            return self._encode_embedded_chunk(embedded, calls[0], seq_lens)
        outputs = []
        row_offset = 0
        seg_offset = 0
        for call in calls:
            num_segs = sum(frames for frames, _, _ in call)
            call_seq_lens = seq_lens[seg_offset : seg_offset + num_segs]
            rows = sum(call_seq_lens)
            embedded = self._embed_slice(
                image_patches, video_patches, row_offset, row_offset + rows
            )
            outputs.append(self._encode_embedded_chunk(embedded, call, call_seq_lens))
            row_offset += rows
            seg_offset += num_segs
        return torch.cat(outputs, dim=0)

    def encode_tower_batched(
        self,
        patches: torch.Tensor,
        grid: Sequence[tuple[int, int, int]],
        seq_lens: list[int],
    ) -> torch.Tensor:
        """Return pre-projector features in merge order for a ragged batch."""
        return self._encode_batched(patches, None, grid, seq_lens)

    def encode_tower(self, patches: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """Return pre-projector features in merge order for one image."""
        h, w = (edge // self.patch for edge in size)
        return self.encode_tower_batched(patches, [(1, h, w)], [h * w])

    def project(self, features: torch.Tensor) -> torch.Tensor:
        normalized = rms_norm(features, self.w["proj_norm"], self.proj_eps)
        merged = normalized.reshape(len(features) // self.merge_size**2, -1)
        hidden = F.linear(merged, self.w["merge"])
        return F.linear(self.act(F.linear(hidden, self.w["proj_1"])), self.w["proj_2"])

    def build_batched_input(self, params: Sequence[MultimodalParams]) -> dict[str, Any]:
        images = []
        videos = []
        for request in params:
            metadata = request.item_metadata
            if metadata is None:
                raise ValueError("Visual inputs require prompt-ordered item metadata.")
            for modality, index in sorted(metadata.item_refs, key=lambda ref: ref[1]):
                if modality not in ("image", "video"):
                    raise ValueError(f"Unsupported Shortcut input {modality}.")
                data = request.multimodal_data[modality]
                patches = metadata.input_partitions[modality]["patches"].select(
                    data["patches"], [index]
                )
                if patches.dtype == torch.uint8:
                    norm = data.get("vision_normalization")
                    if not isinstance(norm, VisionNormalization):
                        raise ValueError(
                            "Raw uint8 vision patches require VisionNormalization metadata."
                        )
                    patches = normalize_vision_pixels(
                        patches.reshape(-1, 3, self.patch * self.patch), norm
                    ).reshape(patches.shape)
                if modality == "image":
                    images.append((patches, data["image_sizes"][index]))
                else:
                    videos.append(
                        (
                            patches,
                            data["frame_sizes"][index],
                            data["templates"][index],
                            data["pruning_rate"],
                        )
                    )

        image_chunks = []
        video_chunks = []
        image_sizes = []
        video_specs = []
        for patches, size in images:
            image_chunks.append(patches)
            image_sizes.append(size)
        for patches, size, template, rate in videos:
            rows_per_tubelet = (size[0] // self.patch) * (size[1] // self.patch)
            if (
                size[0] % self.patch
                or size[1] % self.patch
                or rows_per_tubelet <= 0
                or len(patches) % rows_per_tubelet
                or patches.ndim != 2
                or patches.shape[1] != self.video_patch_width
            ):
                raise ValueError(
                    "Video patches and frame dimensions are inconsistent with the vision tower."
                )
            video_chunks.append(patches)
            video_specs.append((size, len(patches) // rows_per_tubelet, template, rate))
        if self.has_video_patch_conv:
            return {
                "patches": _cat_or_none(image_chunks),
                "video_patches": _cat_or_none(video_chunks),
                "image_sizes": image_sizes,
                "video_specs": video_specs,
            }
        return {
            "patches": _cat_or_none(image_chunks + video_chunks),
            "image_sizes": image_sizes,
            "video_specs": video_specs,
        }

    def forward(
        self,
        patches: torch.Tensor | None = None,
        image_sizes: Sequence[tuple[int, int]] = (),
        video_specs: Sequence[tuple[tuple[int, int], int, Sequence[int], float]] = (),
        text_embedding: Callable[[torch.Tensor], torch.Tensor] | None = None,
        video_patches: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode image and video patches into projected embeddings in modality-major order.

        Args:
            patches: Normalized ``bfloat16`` image patch rows of shape
                ``[image_rows, 3 * patch**2]`` (followed by video rows on ``T == 1``
                towers when ``video_patches`` is omitted).
            image_sizes: ``(height, width)`` in pixels for each image item.
            video_specs: ``(frame_size, num_tubelets, template_ids, pruning_rate)`` per video.
            text_embedding: Optional embedding lookup for fusing EVS video templates.
            video_patches: Normalized ``bfloat16`` video tubelet patch rows of shape
                ``[tubelet_rows, 3 * video_temporal_patch_size * patch**2]``.
        """
        if (patches is None and video_patches is None) or not (image_sizes or video_specs):
            raise ValueError("The vision frontend requires at least one image or video.")

        grid = []
        seq_lens = []
        item_rows = []
        image_rows = 0
        for size in image_sizes:
            h, w = (edge // self.patch for edge in size)
            grid.append((1, h, w))
            seq_lens.append(h * w)
            image_rows += h * w
            item_rows.append((h // self.merge_size) * (w // self.merge_size))
        video_rows = 0
        for size, tubelets, _template, _rate in video_specs:
            h, w = (edge // self.patch for edge in size)
            grid.append((tubelets, h, w))
            seq_lens.extend([h * w] * tubelets)
            video_rows += tubelets * h * w
            item_rows.append(tubelets * (h // self.merge_size) * (w // self.merge_size))

        image_width = 3 * self.patch**2
        if video_patches is None and not self.has_video_patch_conv:
            if (
                patches is None
                or patches.ndim != 2
                or patches.shape != (image_rows + video_rows, image_width)
            ):
                raise ValueError(
                    "Image patches and grid dimensions are inconsistent with the vision tower."
                )
            image_patches = patches[:image_rows] if image_rows else None
            vid_patches = patches[image_rows:] if video_rows else None
        else:
            image_patches = patches if image_rows else None
            vid_patches = video_patches if video_rows else None
            bad_image = image_rows and (
                image_patches is None or image_patches.shape != (image_rows, image_width)
            )
            bad_video = video_rows and (
                vid_patches is None or vid_patches.shape != (video_rows, self.video_patch_width)
            )
            extra = (not image_rows and patches is not None and len(patches)) or (
                not video_rows and video_patches is not None and len(video_patches)
            )
            if bad_image or bad_video or extra:
                raise ValueError(
                    "Visual patches and grid dimensions are inconsistent with the vision tower."
                )

        projected = self.project(self._encode_batched(image_patches, vid_patches, grid, seq_lens))
        if not any(template for _, _, template, _ in video_specs):
            return projected

        rows = []
        offset = 0
        image_count = len(image_sizes)
        for row_count in item_rows[:image_count]:
            rows.append(projected[offset : offset + row_count])
            offset += row_count
        embedding = text_embedding or self._text_embedding
        for row_count, (_size, tubelets, template, rate) in zip(
            item_rows[image_count:], video_specs, strict=True
        ):
            item = projected[offset : offset + row_count]
            offset += row_count
            if template:
                h, w = (edge // self.patch for edge in _size)
                item = fuse_video_template(
                    item, (tubelets, h, w), self.merge_size, rate, template, embedding
                )
            rows.append(item)
        return torch.cat(rows, dim=0)
