# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-Exp vision input layout and admission for both checkpoint precisions."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from torch import nn

from tensorrt_llm._torch.modeling_v2.multimodal import MultimodalModelForCausalLM
from tensorrt_llm._torch.models.modeling_multimodal_encoder import MultimodalEncoderMixin
from tensorrt_llm._torch.models.modeling_multimodal_utils import (
    VisionNormalization,
    _qwen3vl_build_batched_input,
)
from tensorrt_llm._torch.models.multimodal_encoder_graph import (
    PADDING_TOKEN_RESERVE,
    EncoderGraphKey,
    EncoderGraphTensorSpec,
    MultimodalEncoderGraphRunner,
)
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.utils import torch_compiling
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.inputs.multimodal import get_multimodal_item_metadata
from tensorrt_llm.inputs.multimodal_data import MEDIA_MODALITIES

if TYPE_CHECKING:
    from tensorrt_llm._torch.models.modeling_multimodal_mixin import PreparedLlmInputs
    from tensorrt_llm._torch.models.modeling_qwen2vl import Qwen2VLInputProcessorBase
    from tensorrt_llm.llmapi.llm_args import MultimodalEncoderCudaGraphConfig

MEDIA_KEYS = {
    "image": ("pixel_values", "image_grid_thw"),
    "video": ("pixel_values_videos", "video_grid_thw"),
}
POSITION_AXES = 3

# The vision kernels serve whole frames of up to 8192 merged tokens.
VISION_CALL_MAX_PATCHES = 32768


def frame_calls(
    grid: list[tuple[int, int, int]], max_rows: int
) -> list[list[tuple[int, int, int]]]:
    """Pack whole items, splitting long videos at the same frame boundaries as when encoded alone."""
    calls = [[]]
    room = max_rows
    for frames, height, width in grid:
        area = height * width
        assert area <= max_rows, (
            f"one frame is {height}x{width} = {area} patch rows; the vision ops are "
            f"certified up to {max_rows} rows in one call"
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


class QwenTokenEmbedding(nn.Module):
    """Use the decoder's replicated vocabulary table, including after meta materialization."""

    def __init__(self, weights: nn.ParameterDict) -> None:
        super().__init__()
        # Storing the ParameterDict here would register it as a second child module.
        # Look up its current parameter because meta materialization replaces the original.
        self._get_weight = partial(weights.__getitem__, "embed")
        self.num_embeddings, self.embedding_dim = weights["embed"].shape

    @property
    def weight(self) -> torch.Tensor:
        return self._get_weight()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return nn.functional.embedding(input_ids, self.weight)


class QwenMultimodalModel(MultimodalModelForCausalLM):
    def get_language_model_extra_forward_kwargs(
        self, *, raw_input_ids: torch.Tensor | None, mm_inputs: PreparedLlmInputs, **kwargs: Any
    ) -> dict[str, Any]:
        # PLE and the one-model draft worker use the original IDs, including image placeholders.
        return {"raw_input_ids": raw_input_ids} if mm_inputs.inputs_embeds is not None else {}


def frame_lengths(grid: list[tuple[int, int, int]]) -> list[int]:
    """Return one patch count per frame in packed input order."""
    return [height * width for frames, height, width in grid for _ in range(frames)]


def frame_attention_args(
    grid: list[tuple[int, int, int]], device: torch.device
) -> dict[str, torch.Tensor | int]:
    """Each frame is one bidirectional context sequence in the packed attention call."""
    return frame_args(frame_lengths(grid), device)


def frame_args(lengths: list[int], device: torch.device) -> dict[str, torch.Tensor | int]:
    """Build eager attention arguments for the patch count of each frame on the given device."""
    host_lengths = torch.tensor(
        lengths, dtype=torch.int32, device="cpu", pin_memory=prefer_pinned()
    )
    device_lengths = host_lengths.to(device, non_blocking=True)
    return _attention_args(host_lengths, device_lengths, max(lengths), sum(lengths))


def _attention_args(
    host_lengths: torch.Tensor, device_lengths: torch.Tensor, max_length: int, num_patches: int
) -> dict[str, torch.Tensor | int]:
    return dict(
        sequence_length=device_lengths,
        context_lengths=device_lengths,
        host_past_key_value_lengths=host_lengths,
        host_context_lengths=host_lengths,
        host_request_types=torch.zeros_like(host_lengths),
        host_total_kv_lens=torch.tensor([num_patches, 0], dtype=torch.int32, device="cpu"),
        max_num_requests=len(host_lengths),
        max_context_length=max_length,
        max_seq_len=max_length,
        attention_window_size=max_length,
        num_contexts=len(host_lengths),
        num_ctx_tokens=num_patches,
    )


class _CopySite(device_copy.CopySiteEnum):
    FRAME_LENGTHS = ("qwen4_exp.vision.frame_lengths", device_copy.Direction.H2D)


class FrameMetadata(NamedTuple):
    """Keep attention arguments, frame lengths and scratch space alive for one graph."""

    args: dict[str, torch.Tensor | int]
    host_lengths: torch.Tensor
    lengths: torch.Tensor
    workspace: torch.Tensor


class FrameMetadataProvider:
    """Prepare packed frame attention on the tower device for capture and replay."""

    graph_critical_attrs = ("lengths", "workspace")

    def __init__(self, device: torch.device) -> None:
        self.device = device

    def build(self, key: EncoderGraphKey) -> FrameMetadata:
        """Allocate stable buffers for the contexts and patches in the capture key."""
        host = torch.empty(key.num_contexts, dtype=torch.int32, device="cpu")
        lengths = torch.empty_like(host, device=self.device)
        # Every other context needs at least one patch.
        args = _attention_args(
            host, lengths, key.total_tokens - key.num_contexts + 1, key.total_tokens
        )
        workspace = torch.empty(0, dtype=torch.int8, device=self.device)
        return FrameMetadata(args, host, lengths, workspace)

    def refresh_in_place(self, metadata: FrameMetadata, padded_seq_lengths: Sequence[int]) -> None:
        """Update both length buffers before replay, including the padding context."""
        metadata.host_lengths.copy_(
            torch.tensor(padded_seq_lengths, dtype=torch.int32, device="cpu")
        )
        device_copy.copy(
            _CopySite.FRAME_LENGTHS,
            metadata.lengths,
            metadata.host_lengths,
            snapshot=device_copy.snapshot_host,
        )


class VisionInputs(MultimodalEncoderMixin):
    head_dim: int
    hidden: int
    w: nn.ParameterDict
    _workspaces: dict[torch.cuda.Stream, torch.Tensor]
    merge: int
    patch: int
    pixel_width: int
    dtype: torch.dtype
    supports_encoder_cache = True
    supports_vision_gpu_normalize = True
    supported_encoder_attention_backends = frozenset()
    # The largest tower call, whatever the encoder token budget; the KV profiler sizes to it.
    max_call_tokens = VISION_CALL_MAX_PATCHES

    # Pixels and M-RoPE positions move to the device. The frame grids are host metadata.
    multimodal_data_device_paths = (
        "image.pixel_values",
        "video.pixel_values_videos",
        "mrope_config.mrope_position_ids",
        "mrope_config.mrope_position_deltas",
        "multimodal_embedding",
    )

    build_batched_input = staticmethod(_qwen3vl_build_batched_input)

    if TYPE_CHECKING:

        def _run_blocks_eager(
            self,
            h: torch.Tensor,
            attention_args: dict[str, torch.Tensor | int],
            workspace: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
        ) -> torch.Tensor: ...

    @staticmethod
    def graph_patch_limit(config: MultimodalEncoderCudaGraphConfig) -> int:
        """Return the real patch budget after the graph runner reserves space for padding."""
        return VISION_CALL_MAX_PATCHES - (PADDING_TOKEN_RESERVE if config.enable_padding else 0)

    def _build_blocks_graph_runner(
        self, config: MultimodalEncoderCudaGraphConfig
    ) -> MultimodalEncoderGraphRunner:
        if self.encoder_cuda_graph_modality is None:
            return super()._build_blocks_graph_runner(config)
        limit = self.graph_patch_limit(config)
        if config.buckets is not None:
            if any(tokens > limit for tokens, _ in config.buckets):
                raise ValueError(f"Vision graph buckets support at most {limit} real patches")
        elif config.max_num_tokens is not None and config.max_num_tokens > limit:
            config = config.model_copy(update={"max_num_tokens": limit})

        def run(
            inputs: Mapping[str, torch.Tensor], metadata: FrameMetadata
        ) -> dict[str, torch.Tensor]:
            return {
                "x": self._run_blocks_eager(
                    inputs["x"], metadata.args, metadata.workspace, inputs["cos"], inputs["sin"]
                )
            }

        rope = EncoderGraphTensorSpec((self.head_dim // 2,), torch.float32)
        return MultimodalEncoderGraphRunner(
            config=config,
            encoder_fn=run,
            metadata_provider=FrameMetadataProvider(self.w["vis_pos"].device),
            input_specs={
                "x": EncoderGraphTensorSpec((self.hidden,), self.dtype),
                "cos": rope,
                "sin": rope,
            },
            output_specs={"x": 0},
        )

    def _run_blocks(
        self, x: torch.Tensor, lengths: list[int], cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        """Replay the blocks on a hit. Otherwise, run them with the current stream's workspace."""
        with torch_compiling(False):
            if self._blocks_graph_runner is not None:
                output = self._blocks_graph_runner.maybe_run(
                    seq_lengths=lengths, inputs={"x": x, "cos": cos, "sin": sin}
                )
                if output is not None:
                    return output["x"]
            stream = torch.cuda.current_stream(x.device)
            if stream not in self._workspaces:
                self._workspaces[stream] = torch.empty(0, dtype=torch.int8, device=x.device)
            return self._run_blocks_eager(
                x, frame_args(lengths, x.device), self._workspaces[stream], cos, sin
            )

    def _dummy_grid(
        self,
        input_processor: Qwen2VLInputProcessorBase,
        modality: str,
        max_num_encoder_tokens: int | None,
    ) -> tuple[int, int, int] | None:
        if modality == "image":
            budget = VISION_CALL_MAX_PATCHES
            if max_num_encoder_tokens is not None:
                budget = min(budget, max_num_encoder_tokens)
            return input_processor._get_dummy_grid_for_modality(modality, budget)

        video = getattr(input_processor.processor, "video_processor", None)
        if modality != "video" or video is None:
            return None
        config = input_processor.config.vision_config
        temporal = config.temporal_patch_size
        try:
            min_pixels, max_pixels = input_processor._vision_pixel_bounds("video")
        except ValueError:
            return None
        max_tokens = max_pixels // (config.patch_size**2 * temporal)
        if max_num_encoder_tokens is not None:
            max_tokens = min(max_tokens, max_num_encoder_tokens)
        max_tokens -= max_tokens % config.spatial_merge_size**2
        # The video processor bounds the complete volume. Spread it over temporal
        # groups to exercise the full item while each frame fits the attention kernel.
        max_t = max_tokens // config.spatial_merge_size**2
        max_frames = getattr(video, "max_frames", None)
        if max_frames is not None:
            max_t = min(max_t, max_frames // temporal)
        min_t = max(1, math.ceil((getattr(video, "min_frames", None) or 1) / temporal))
        best = None
        best_score = (0, 0, 0)
        max_call = min(max_tokens, VISION_CALL_MAX_PATCHES)
        for t in range(min_t, max_t + 1):
            size = input_processor._size_for_max_tokens(
                max_tokens=min(max_tokens // t, VISION_CALL_MAX_PATCHES),
                min_pixels=math.ceil(min_pixels / (t * temporal)),
                max_pixels=max_pixels // (t * temporal),
            )
            if size is None:
                continue
            h, w = size["height"] // config.patch_size, size["width"] // config.patch_size
            frame = h * w
            # Among equally large items, exercise the largest packed kernel call,
            # then the longest attention sequence within that call.
            call = min(t, VISION_CALL_MAX_PATCHES // frame) * frame
            score = (t * frame, call, frame)
            if score > best_score:
                best, best_score = (t, h, w), score
            # Increasing t only shortens the frame for the same total.
            if score[:2] == (max_tokens, max_call):
                break
        return best

    def get_mm_max_tokens_per_item(
        self, input_processor: Qwen2VLInputProcessorBase, max_num_encoder_tokens: int | None = None
    ) -> dict[str, int]:
        """Return the largest legal patch count per modality.

        Args:
            input_processor: Qwen processor supplying the minimum and maximum item sizes.
            max_num_encoder_tokens: Optional patch budget for one item.
        """
        sizes = {}
        for modality in MEDIA_KEYS:
            grid = self._dummy_grid(input_processor, modality, max_num_encoder_tokens)
            if grid is not None:
                sizes[modality] = math.prod(grid)
        return sizes

    def get_dummy_mm_data(
        self,
        input_processor: Qwen2VLInputProcessorBase,
        *,
        max_num_encoder_tokens: int,
        mm_counts: Mapping[str, int],
        dtype: torch.dtype | None = None,
    ) -> dict[str, Any]:
        """Build the profiler payload using tower-legal grids.

        Args:
            input_processor: Qwen processor that builds the pixel tensors and item metadata.
            max_num_encoder_tokens: Total patch budget for the payload.
            mm_counts: Number of items per modality.
            dtype: Floating-point pixel type.
        """
        return input_processor._dummy_mm_data_for_grids(
            max_num_encoder_tokens, mm_counts, dtype, partial(self._dummy_grid, input_processor)
        )

    def setup_attn_metadata(self, max_num_tokens: int, attention_metadata_capacity=None) -> None:
        """Each tower call builds its own encoder-only attention arguments from its frames."""


def validate_request(tower, request, max_patches: int) -> None:
    """Validate each media item's geometry, embedding length and M-RoPE prompt positions."""
    data = request.py_multimodal_data
    if not data:
        return
    grids = {}
    for modality, (pixel_key, grid_key) in MEDIA_KEYS.items():
        media = data.get(modality)
        if media is not None:
            grids[modality] = media_grid(tower, modality, media, pixel_key, grid_key, max_patches)
    if not grids:
        return

    mrope_ids = (data.get("mrope_config") or {}).get("mrope_position_ids")
    if (
        mrope_ids is None
        or mrope_ids.dim() != 3
        or tuple(mrope_ids.shape[:2]) != (POSITION_AXES, 1)
        or mrope_ids.shape[2] != request.prompt_len
    ):
        raise ValueError(
            f"a media request needs the [{POSITION_AXES}, 1, {request.prompt_len}] "
            "mrope_config.mrope_position_ids from the input processor, one position per prompt "
            f"token; got {None if mrope_ids is None else tuple(mrope_ids.shape)}"
        )

    metadata = get_multimodal_item_metadata(data)
    merge_unit = tower.merge**2
    other_tokens = check_item_order(grids, metadata, data, merge_unit)

    cumsum = data.get("multimodal_embed_mask_cumsum")
    if cumsum is not None:
        num_mm_tokens = sum(t * h * w for grid in grids.values() for t, h, w in grid) // merge_unit
        placeholders = int(cumsum[-1]) - other_tokens
        if placeholders != num_mm_tokens:
            raise ValueError(
                f"the prompt holds {placeholders} image/video placeholder tokens and its "
                f"{sorted(grids)} payload produces {num_mm_tokens} multimodal embeddings"
            )


def media_grid(
    tower: VisionInputs,
    modality: str,
    media: dict[str, Any],
    pixel_key: str,
    grid_key: str,
    max_patches: int,
) -> list[tuple[int, int, int]]:
    """One modality's `(frames, height, width)` rows, checked on the host."""
    pixel_values, grid_thw = media.get(pixel_key), media.get(grid_key)
    if pixel_values is None or grid_thw is None:
        raise ValueError(
            f"the {modality} payload carries {sorted(media)}; this target reads {pixel_key!r} "
            f"and {grid_key!r} from it"
        )
    if grid_thw.dim() != 2 or grid_thw.shape[0] == 0 or grid_thw.shape[1] != 3:
        raise ValueError(
            f"{grid_key} must hold one (t, h, w) row per {modality}; got shape "
            f"{tuple(grid_thw.shape)}"
        )
    merge = tower.merge
    grid = [tuple(int(v) for v in row) for row in grid_thw.tolist()]
    for item, (frames, height, width) in enumerate(grid):
        if min(frames, height, width) < 1 or height % merge or width % merge:
            raise ValueError(
                f"{modality} {item} has grid {(frames, height, width)}; every entry must be "
                f"positive and the sides divisible by spatial_merge_size {merge}"
            )
        if height * width > max_patches:
            raise ValueError(
                f"{modality} {item} has frames of {height}x{width} = {height * width} patches "
                f"({height * tower.patch}x{width * tower.patch} pixels); the vision tower "
                f"serves frames of at most {max_patches} patches, so send it at a "
                "lower resolution"
            )
    patches = sum(t * h * w for t, h, w in grid)
    if tuple(pixel_values.shape) != (patches, tower.pixel_width):
        raise ValueError(
            f"{pixel_key} is {tuple(pixel_values.shape)}; its grids describe {patches} patch "
            f"rows of {tower.pixel_width}"
        )
    norm = media.get("vision_normalization")
    if (
        pixel_values.dtype == torch.uint8
        and isinstance(norm, VisionNormalization)
        and norm.out_dtype == tower.dtype
    ):
        return grid
    if pixel_values.dtype != tower.dtype:
        raise ValueError(
            f"{pixel_key} is {pixel_values.dtype}; the vision tower runs at {tower.dtype} "
            "and raw pixels require matching processor normalization"
        )
    return grid


def check_item_order(grids, metadata, data, merge_unit: int) -> int:
    """Check the vision items and count placeholder tokens belonging to other towers."""
    if metadata is None or not metadata.item_refs:
        raise ValueError(f"a request carrying {sorted(grids)} needs item metadata in prompt order")
    listed = {modality: [] for modality in grids}
    if metadata.output_embedding_lengths is None:
        raise ValueError("Grouped vision encoding needs item output embedding lengths")
    if len(metadata.item_refs) != len(metadata.output_embedding_lengths):
        raise ValueError("item_refs and output_embedding_lengths must have the same length")
    other_tokens = 0
    for entry, length in zip(metadata.item_refs, metadata.output_embedding_lengths, strict=True):
        try:
            modality, index = entry
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"item_refs entry {entry!r} must be a (modality, index) pair"
            ) from error
        if modality not in grids:
            if modality not in MEDIA_MODALITIES:
                raise ValueError(f"item_refs names an unknown media modality {modality!r}")
            if modality in MEDIA_KEYS or data.get(modality) is None:
                raise ValueError(
                    f"item_refs names {modality!r} but the request has no {modality} payload"
                )
            other_tokens += length
            continue
        if not isinstance(index, int) or not 0 <= index < len(grids[modality]):
            raise ValueError(
                f"item_refs index {index!r} must be an integer in [0, {len(grids[modality])}) "
                f"for {modality}"
            )
        listed[modality].append(index)
        t, h, w = grids[modality][index]
        expected = t * h * w // merge_unit
        if length != expected:
            raise ValueError(
                f"{modality} {index} has output embedding length {length}, expected {expected}"
            )
    for modality, grid in grids.items():
        if sorted(listed[modality]) != list(range(len(grid))):
            raise ValueError(
                f"item_refs lists {modality} items {listed[modality]}; the payload carries "
                f"{len(grid)}"
            )
    return other_tokens
