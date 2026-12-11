# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for standalone Hy4-Flash multimodal components.

Verifies:
1. ``MULTIMODAL_PLACEHOLDER_REGISTRY`` registration, ``smart_resize_image``,
   ``smart_resize_video``, ``HYV4VLImageProcessor``, ``HYV4VLVideoProcessor``,
   ``HYV4FlashProcessor``, ``HYV4FlashDummyInputsBuilder``, and ``HYV4FlashInputProcessor``.
2. 3D MRoPE index generation (``get_vision_position_ids`` and ``get_rope_index``)
   bit-for-bit against HF PR #50903 (``W // 2 + 1`` row stride, ``max(H // 2, W // 2 + 1)``
   frame stride, mixed image+video, padded batches, and decode-state export/restore).
3. ``Hy4FlashVisionTower`` (``VitPatchEmbed`` + 27-layer SigLIP2-like ViT via
   ``flashinfer_layernorm`` + ``cublas_mm`` + ``thop_attention`` + ``VitPatchMerger``):
   - ``M == 0`` empty-batch guard for ``flashinfer_layernorm``;
   - ``multimodal_embeds`` chunked-prefill slicing and frame-aligned caching;
   - Full 27-layer numerical parity against verbatim HF PR #50903 ``HYV4VLVisionModel``
     using all 441 real checkpoint ``vit.*`` weights on a synthetic image and mixed
     image+video batch on SM_103.
"""

from __future__ import annotations

import itertools
import os
from types import SimpleNamespace
from typing import Dict, Optional, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from tensorrt_llm._torch.configs.hy_v4_flash import HYV4FlashConfig, HYV4VLVisionConfig
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import modeling_v2_input_processor
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.modeling import (
    Hy4FlashFp8Sm103UnifiedCore,
    MRoPEBatchState,
    ModelingV2Hy4FlashFp8Sm103Unified,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.vision import (
    DEVICE_PATHS,
    Hy4FlashVisionTower,
    load_vit_state_dict_from_checkpoint,
    multimodal_embeds,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.input_processor import (
    DEFAULT_IMAGE_END_TOKEN_ID,
    DEFAULT_IMAGE_START_TOKEN_ID,
    DEFAULT_IMAGE_TOKEN_ID,
    DEFAULT_VIDEO_END_TOKEN_ID,
    DEFAULT_VIDEO_START_TOKEN_ID,
    DEFAULT_VIDEO_TOKEN_ID,
    HYV4_FLASH_PLACEHOLDER_METADATA,
    HYV4FlashInputProcessor,
    HYV4VLImageProcessor,
    HYV4VLVideoProcessor,
    IMAGE_END_TOKEN,
    IMAGE_START_TOKEN,
    IMAGE_TOKEN,
    MODEL_TYPE,
    VIDEO_END_TOKEN,
    VIDEO_START_TOKEN,
    VIDEO_TOKEN,
    get_rope_index,
    get_vision_position_ids,
    num_frame_tokens,
    smart_resize_image,
    smart_resize_video,
)
from tensorrt_llm._torch.models.modeling_multimodal_mixin import MultimodalModelMixin
from tensorrt_llm._torch.models.modeling_utils import DecoderModelForCausalLM
from tensorrt_llm.inputs import ContentFormat, default_multimodal_input_loader
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalRuntimeData,
)
from tensorrt_llm.inputs.multimodal_data import VideoData
from tensorrt_llm.inputs.registry import MULTIMODAL_PLACEHOLDER_REGISTRY
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.sampling_params import SamplingParams

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../../../../..")
)
_MERLION_IMG = os.path.join(_REPO_ROOT, "tests/integration/test_input_files/merlion.png")

_DEFAULT_CKPT = os.environ.get(
    "HY4_FLASH_CHECKPOINT",
    os.path.join(
        os.environ.get(
            "LLM_MODELS_ROOT",
            "/scratch/fsw/portfolios/coreai/projects/coreai_dlalgo_ci/artifacts/model",
        ),
        "tencent_hy4-flash-fp8/hf/hf-003107f_orig",
    ),
)

_HAS_CKPT = os.path.isdir(_DEFAULT_CKPT) and os.path.isfile(
    os.path.join(_DEFAULT_CKPT, "model.safetensors.index.json")
)


def _is_sm103() -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability() == (10, 3)


def _make_synthetic_image(height: int, width: int, seed: int = 0) -> Image.Image:
    """Deterministic structured RGB image (gradients + high-frequency patterns)."""
    rng = np.random.default_rng(seed)
    yy = np.linspace(0, 255, height, dtype=np.float32)[:, None]
    xx = np.linspace(0, 255, width, dtype=np.float32)[None, :]
    r = np.clip(0.6 * yy + 0.4 * xx + rng.normal(0.0, 12.0, (height, width)), 0, 255)
    g = np.clip(128.0 + 80.0 * np.sin(xx / 19.0) * np.cos(yy / 23.0), 0, 255)
    b = np.clip(255.0 - 0.5 * yy + rng.normal(0.0, 10.0, (height, width)), 0, 255)
    arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


# ---------------------------------------------------------------------------
# Verbatim HF PR #50903 reference implementations (for self-contained parity)
# ---------------------------------------------------------------------------


def _hf_get_vision_position_ids(
    start_position: int,
    grid_thw: torch.Tensor,
    temp_merge_size: int = 1,
    spatial_merge_size: int = 2,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Verbatim HF ``HYV4FlashModel.get_vision_position_ids``."""
    llm_grid_t = grid_thw[0].item() // temp_merge_size
    llm_grid_h = grid_thw[1].item() // spatial_merge_size
    llm_grid_w = grid_thw[2].item() // spatial_merge_size

    position_temporal = torch.arange(llm_grid_t, device=device) * max(llm_grid_h, llm_grid_w + 1)
    position_height = torch.arange(llm_grid_h, device=device)
    position_width = torch.arange(llm_grid_w + 1, device=device)

    t_grid, h_grid, w_grid = torch.meshgrid(
        position_temporal, position_height, position_width, indexing="ij"
    )
    vision_position_ids = torch.stack([t_grid, h_grid + t_grid, w_grid + t_grid], dim=0).reshape(
        3, -1
    )
    return vision_position_ids + start_position


def _hf_get_rope_index(
    input_ids: torch.LongTensor,
    mm_token_type_ids: torch.IntTensor,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    spatial_merge_size: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Verbatim HF ``HYV4FlashModel.get_rope_index``."""
    mrope_position_deltas = []
    position_ids = torch.zeros(
        3,
        input_ids.shape[0],
        input_ids.shape[1],
        dtype=input_ids.dtype,
        device=input_ids.device,
    )
    grid_iters = {
        1: iter(image_grid_thw) if image_grid_thw is not None else None,
        2: iter(video_grid_thw) if video_grid_thw is not None else None,
    }

    for batch_idx, current_input_ids in enumerate(input_ids):
        input_token_type = mm_token_type_ids[batch_idx]
        if attention_mask is not None:
            current_input_ids = current_input_ids[attention_mask[batch_idx].bool()]
            input_token_type = input_token_type[attention_mask[batch_idx].bool()]

        input_type_group = []
        for key, group in itertools.groupby(enumerate(input_token_type.tolist()), lambda x: x[1]):
            group = list(group)
            input_type_group.append((key, group[0][0], group[-1][0] + 1))

        current_pos = 0
        llm_pos_ids_list = []
        for modality_type, start_idx, end_idx in input_type_group:
            if modality_type == 0:
                text_len = end_idx - start_idx
                llm_pos_ids_list.append(
                    torch.arange(text_len, device=input_ids.device).view(1, -1).expand(3, -1)
                    + current_pos
                )
                current_pos += text_len
            else:
                grid_thw = next(grid_iters[modality_type])
                vision_position_ids = _hf_get_vision_position_ids(
                    current_pos,
                    grid_thw,
                    1,
                    spatial_merge_size,
                    device=input_ids.device,
                )
                llm_pos_ids_list.append(vision_position_ids)
                current_pos = vision_position_ids.max().item() + 1

        llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
        if attention_mask is not None:
            position_ids[:, batch_idx, attention_mask[batch_idx].bool()] = llm_positions.to(
                position_ids.device
            )
        else:
            position_ids[:, batch_idx] = llm_positions.to(position_ids.device)
        mrope_position_deltas.append(llm_positions.max() + 1 - len(current_input_ids))

    deltas = torch.tensor(mrope_position_deltas, device=input_ids.device).unsqueeze(1)
    return position_ids, deltas


class _HFVisionReference(nn.Module):
    """Verbatim HF PR #50903 ``HYV4VLVisionModel`` (eager/SDPA) driven directly by checkpoint
    ``vit.*`` tensors for exact numerical parity verification."""

    def __init__(self, vit_weights: Dict[str, torch.Tensor], config: HYV4VLVisionConfig) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.scaling = self.head_dim**-0.5
        self.num_layers = config.num_hidden_layers
        self.eps = config.rms_norm_eps
        self.patch_size = config.patch_size
        self.spatial_merge_size = config.spatial_merge_size
        self.position_edge = config.max_image_size // config.patch_size
        self.w = vit_weights

    def _rms_norm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.to(torch.float32)
        var = xf.pow(2).mean(-1, keepdim=True)
        return weight * (xf * torch.rsqrt(var + self.eps)).to(dtype)

    @torch.inference_mode()
    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.LongTensor,
        *,
        skip_cls: bool = True,
    ) -> torch.Tensor:
        dev = self.w["vit.embeddings.patch_embedding.weight"].device
        dt = self.w["vit.embeddings.patch_embedding.weight"].dtype

        # 1. HYV4VLVisionPatchEmbed
        num_patches = pixel_values.shape[0]
        pv = pixel_values.reshape(num_patches, self.config.num_channels, self.patch_size, self.patch_size).to(
            device=dev, dtype=dt
        )
        embeddings = F.conv2d(
            pv,
            self.w["vit.embeddings.patch_embedding.weight"],
            self.w["vit.embeddings.patch_embedding.bias"],
            stride=self.patch_size,
        ).flatten(-2).squeeze(-1)

        pos_table = self.w["vit.embeddings.position_embedding.weight"]
        pos_slice = pos_table[1 : self.position_edge**2 + 1] if skip_cls else pos_table[: self.position_edge**2]
        pos_grid = (
            pos_slice.reshape(1, self.position_edge, self.position_edge, self.hidden_size)
            .permute(0, 3, 1, 2)
            .float()
        )
        pos_list = []
        for t, h, w in grid_thw.tolist():
            scale_h = (int(h) + 0.1) / self.position_edge
            scale_w = (int(w) + 0.1) / self.position_edge
            interp = F.interpolate(
                pos_grid,
                scale_factor=(scale_h, scale_w),
                mode=self.config.interpolate_mode,
                align_corners=False,
            )
            pos_item = interp.permute(0, 2, 3, 1).reshape(-1, self.hidden_size).to(dt)
            pos_list.append(pos_item.repeat(int(t), 1))
        hidden = (embeddings + torch.cat(pos_list, dim=0)).unsqueeze(0)  # [1, N, 1152]

        # Per-frame segment lengths (matching get_vision_attention_seqlens)
        seg_lens = [int(h) * int(w) for t, h, w in grid_thw.tolist() for _ in range(int(t))]

        # 2. 27 HYV4VLVisionBlock layers (no 2D RoPE)
        for i in range(self.num_layers):
            lp = f"vit.layers.{i}."
            residual = hidden
            x = F.layer_norm(
                hidden,
                (self.hidden_size,),
                self.w[f"{lp}input_layernorm.weight"],
                self.w[f"{lp}input_layernorm.bias"],
                self.eps,
            )
            q = F.linear(x, self.w[f"{lp}self_attn.q_proj.weight"], self.w[f"{lp}self_attn.q_proj.bias"])
            k = F.linear(x, self.w[f"{lp}self_attn.k_proj.weight"], self.w[f"{lp}self_attn.k_proj.bias"])
            v = F.linear(x, self.w[f"{lp}self_attn.v_proj.weight"], self.w[f"{lp}self_attn.v_proj.bias"])

            q = q.view(1, num_patches, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(1, num_patches, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(1, num_patches, self.num_heads, self.head_dim).transpose(1, 2)

            q_splits = torch.split(q, seg_lens, dim=2)
            k_splits = torch.split(k, seg_lens, dim=2)
            v_splits = torch.split(v, seg_lens, dim=2)
            attn_outs = [
                F.scaled_dot_product_attention(qs, ks, vs, is_causal=False, scale=self.scaling)
                .transpose(1, 2)
                for qs, ks, vs in zip(q_splits, k_splits, v_splits)
            ]
            attn_out = torch.cat(attn_outs, dim=1).reshape(1, num_patches, self.hidden_size)
            attn_out = F.linear(
                attn_out,
                self.w[f"{lp}self_attn.o_proj.weight"],
                self.w[f"{lp}self_attn.o_proj.bias"],
            )
            hidden = residual + attn_out

            residual = hidden
            x = F.layer_norm(
                hidden,
                (self.hidden_size,),
                self.w[f"{lp}post_attention_layernorm.weight"],
                self.w[f"{lp}post_attention_layernorm.bias"],
                self.eps,
            )
            x = F.linear(x, self.w[f"{lp}mlp.dense_h_to_4h.weight"], self.w[f"{lp}mlp.dense_h_to_4h.bias"])
            x = F.gelu(x, approximate="none")
            x = F.linear(x, self.w[f"{lp}mlp.dense_4h_to_h.weight"], self.w[f"{lp}mlp.dense_4h_to_h.bias"])
            hidden = residual + x

        # 3. HYV4VLVisionPatchMerger
        split_sizes = [int(t) * int(h) * int(w) for t, h, w in grid_thw.tolist()]
        split_items = torch.split(hidden, split_sizes, dim=1)
        merged_items = []
        nl = self.w["vit.perceive.image_newline"]
        for (t, h, w), item in zip(grid_thw.tolist(), split_items):
            x = self._rms_norm(item, self.w["vit.perceive.norm.weight"])
            x = x.reshape(-1, int(h), int(w), self.hidden_size).permute(0, 3, 1, 2)
            x = F.conv2d(
                x,
                self.w["vit.perceive.proj.0.weight"],
                self.w["vit.perceive.proj.0.bias"],
                stride=self.spatial_merge_size,
            )
            x = F.gelu(x, approximate="none")
            x = F.conv2d(
                x,
                self.w["vit.perceive.proj.2.weight"],
                self.w["vit.perceive.proj.2.bias"],
            )
            bsz, ch, mh, _ = x.shape
            x = torch.cat(
                [x, nl.reshape(1, ch, 1, 1).expand(bsz, ch, mh, 1).to(dt)],
                dim=-1,
            )
            x = x.reshape(bsz, ch, -1).permute(0, 2, 1).reshape(1, -1, ch)
            merged_items.append(x)
        return torch.cat(merged_items, dim=1).squeeze(0)


# ---------------------------------------------------------------------------
# 1. CPU tests: Placeholder registry, smart_resize, image/video preprocessors
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_placeholder_registry_metadata() -> None:
    meta = MULTIMODAL_PLACEHOLDER_REGISTRY.get_placeholder_metadata(MODEL_TYPE)
    assert meta == HYV4_FLASH_PLACEHOLDER_METADATA
    assert meta.placeholder_map["image"] == f"{IMAGE_START_TOKEN}{IMAGE_TOKEN}{IMAGE_END_TOKEN}"
    assert meta.placeholder_map["video"] == f"{VIDEO_START_TOKEN}{VIDEO_TOKEN}{VIDEO_END_TOKEN}"
    assert meta.content_format == ContentFormat.OPENAI
    assert meta.interleave_placeholders is True
    assert MULTIMODAL_PLACEHOLDER_REGISTRY.get_registered_modalities(MODEL_TYPE) == frozenset(
        {"image", "video"}
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("height", "width", "min_px", "max_px", "expected"),
    [
        (512, 512, 4096, 4194304, (512, 512)),
        (480, 640, 4096, 4194304, (480, 640)),
        (500, 700, 4096, 4194304, (512, 704)),
        (3000, 4000, 4096, 4194304, (1760, 2336)),
        (32, 32, 4096, 4194304, (64, 64)),
    ],
)
def test_smart_resize_image_matches_hf(
    height: int,
    width: int,
    min_px: int,
    max_px: int,
    expected: Tuple[int, int],
) -> None:
    rh, rw = smart_resize_image(height, width, factor=32, min_pixels=min_px, max_pixels=max_px)
    assert (rh, rw) == expected
    assert rh % 32 == 0 and rw % 32 == 0
    assert min_px <= rh * rw <= max_px


@pytest.mark.cpu_only
def test_smart_resize_video_budgets_and_idempotence() -> None:
    rh, rw = smart_resize_video(
        frame_height=720,
        frame_width=1280,
        num_frames=8,
        factor=32,
        max_pixels=61440000,
        max_image_size=1024 * 1024,
    )
    assert rh % 32 == 0 and rw % 32 == 0
    assert rh <= 720 and rw <= 1280
    assert rh * rw <= 1024 * 1024
    # Calling smart_resize_video on its own output is idempotent (HF contract).
    assert smart_resize_video(
        frame_height=rh,
        frame_width=rw,
        num_frames=8,
        factor=32,
        max_pixels=61440000,
        max_image_size=1024 * 1024,
    ) == (rh, rw)


@pytest.mark.cpu_only
def test_image_and_video_processors_patchify_layout() -> None:
    img_proc = HYV4VLImageProcessor()
    img = _make_synthetic_image(256, 384, seed=42)
    out = img_proc.preprocess(img)
    grid = out["image_grid_thw"]
    pv = out["pixel_values"]
    assert grid.tolist() == [[1, 16, 24]]
    assert pv.shape == (16 * 24, 3 * 16 * 16)
    assert pv.dtype == torch.float32
    # Mean=0.5, std=0.5 over [0, 1] -> exact range [-1, 1].
    assert float(pv.min()) >= -1.0001 and float(pv.max()) <= 1.0001

    # Verify row-major patchify matches direct Conv2d patch extraction over the normalized image.
    arr = np.asarray(img, dtype=np.float32)
    norm_chw = ((torch.from_numpy(arr).permute(2, 0, 1) / 255.0) - 0.5) / 0.5
    # Patch (row=r, col=c) sits at index r * 24 + c.
    patch_r3_c5 = norm_chw[:, 3 * 16 : 4 * 16, 5 * 16 : 6 * 16].reshape(-1)
    torch.testing.assert_close(pv[3 * 24 + 5], patch_r3_c5, atol=1e-6, rtol=1e-6)

    # Also verify pre-scaled [0, 1] float32 torch tensor avoids double-rescaling.
    float_chw = torch.from_numpy(arr).permute(2, 0, 1) / 255.0
    out_pt = img_proc.preprocess(float_chw)
    torch.testing.assert_close(out_pt["pixel_values"], pv, atol=1e-5, rtol=1e-5)

    # Video processor on a 3-frame synthetic clip.
    vid_proc = HYV4VLVideoProcessor()
    frames = [_make_synthetic_image(128, 192, seed=i) for i in range(3)]
    vout = vid_proc.preprocess([VideoData(frames=frames, metadata={})])
    assert vout["video_grid_thw"].tolist() == [[3, 8, 12]]
    assert vout["pixel_values_videos"].shape == (3 * 8 * 12, 3 * 16 * 16)


# ---------------------------------------------------------------------------
# 2. CPU tests: 3D MRoPE index generation parity against HF PR #50903
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_get_vision_position_ids_matches_hf_example_and_rectangular_grids() -> None:
    # Exact HF docstring example: merged 2x2 per frame, 2 frames -> grid_thw=(2, 4, 4).
    pos = get_vision_position_ids(start_position=0, grid_thw=(2, 4, 4), spatial_merge_size=2)
    assert pos.shape == (3, 12)
    assert pos[0].tolist() == [0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 3, 3]
    assert pos[1].tolist() == [0, 0, 0, 1, 1, 1, 3, 3, 3, 4, 4, 4]
    assert pos[2].tolist() == [0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5]

    # Landscape (W/2 + 1 > H/2), portrait (H/2 > W/2 + 1), and non-zero start_position.
    for start_pos, grid in [
        (7, (1, 16, 24)),  # H/2=8, W/2+1=13 -> frame_stride=13
        (13, (3, 24, 12)),  # H/2=12, W/2+1=7 -> frame_stride=12
        (0, (4, 8, 8)),  # H/2=4, W/2+1=5 -> frame_stride=5
    ]:
        got = get_vision_position_ids(start_position=start_pos, grid_thw=grid, spatial_merge_size=2)
        ref = _hf_get_vision_position_ids(
            start_position=start_pos,
            grid_thw=torch.tensor(grid, dtype=torch.long),
            spatial_merge_size=2,
        )
        assert torch.equal(got, ref), f"Mismatch for start={start_pos}, grid={grid}"


@pytest.mark.cpu_only
def test_get_rope_index_matches_hf_mixed_and_padded() -> None:
    cfg = HYV4FlashConfig()
    img_tok = cfg.image_token_id
    vid_tok = cfg.video_token_id

    # Sample 0: text(4) + image(1,6,8 -> 3*5=15) + text(3) + video(2,4,6 -> 2*2*4=16) + text(2) = 40
    # Sample 1: text(2) + image(1,8,4 -> 4*3=12) + text(6) + pad(20) = 40 (20 valid)
    seq0 = (
        [10, 11, 12, DEFAULT_IMAGE_START_TOKEN_ID]
        + [img_tok] * num_frame_tokens(6, 8, 2)
        + [DEFAULT_IMAGE_END_TOKEN_ID, 20, DEFAULT_VIDEO_START_TOKEN_ID]
        + [vid_tok] * (2 * num_frame_tokens(4, 6, 2))
        + [DEFAULT_VIDEO_END_TOKEN_ID, 30]
    )
    seq1_valid = (
        [40, DEFAULT_IMAGE_START_TOKEN_ID]
        + [img_tok] * num_frame_tokens(8, 4, 2)
        + [DEFAULT_IMAGE_END_TOKEN_ID, 41, 42, 43, 44, 45]
    )
    assert len(seq0) == 40
    assert len(seq1_valid) == 20
    seq1 = seq1_valid + [0] * (len(seq0) - len(seq1_valid))

    input_ids = torch.tensor([seq0, seq1], dtype=torch.long)
    attn_mask = torch.tensor(
        [[1] * len(seq0), [1] * len(seq1_valid) + [0] * (len(seq0) - len(seq1_valid))],
        dtype=torch.long,
    )
    mm_types = torch.zeros_like(input_ids, dtype=torch.int32)
    mm_types[input_ids == img_tok] = 1
    mm_types[input_ids == vid_tok] = 2

    image_grid_thw = torch.tensor([[1, 6, 8], [1, 8, 4]], dtype=torch.long)
    video_grid_thw = torch.tensor([[2, 4, 6]], dtype=torch.long)

    got_pos, got_deltas = get_rope_index(
        cfg,
        input_ids,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        attention_mask=attn_mask,
    )
    ref_pos, ref_deltas = _hf_get_rope_index(
        input_ids,
        mm_types,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        attention_mask=attn_mask,
        spatial_merge_size=2,
    )

    assert torch.equal(got_pos, ref_pos)
    assert torch.equal(got_deltas, ref_deltas)


# ---------------------------------------------------------------------------
# 3. CPU tests: HYV4FlashInputProcessor + DummyInputsBuilder + decode state
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.skipif(not _HAS_CKPT, reason="Hy4-Flash checkpoint not present")
def test_input_processor_with_real_checkpoint_tokenizer_and_dummy_builder() -> None:
    cfg = HYV4FlashConfig.from_pretrained(_DEFAULT_CKPT)
    proc = HYV4FlashInputProcessor(
        model_path=_DEFAULT_CKPT,
        config=cfg,
        tokenizer=None,
        trust_remote_code=False,
    )

    # Verify placeholder tokens resolve to exact checkpoint token IDs.
    assert proc.tokenizer.convert_tokens_to_ids(IMAGE_START_TOKEN) == DEFAULT_IMAGE_START_TOKEN_ID
    assert proc.tokenizer.convert_tokens_to_ids(IMAGE_END_TOKEN) == DEFAULT_IMAGE_END_TOKEN_ID
    assert proc.tokenizer.convert_tokens_to_ids(IMAGE_TOKEN) == DEFAULT_IMAGE_TOKEN_ID
    assert proc.tokenizer.convert_tokens_to_ids(VIDEO_START_TOKEN) == DEFAULT_VIDEO_START_TOKEN_ID
    assert proc.tokenizer.convert_tokens_to_ids(VIDEO_END_TOKEN) == DEFAULT_VIDEO_END_TOKEN_ID
    assert proc.tokenizer.convert_tokens_to_ids(VIDEO_TOKEN) == DEFAULT_VIDEO_TOKEN_ID
    assert proc.get_mm_token_ids().tolist() == [DEFAULT_IMAGE_TOKEN_ID, DEFAULT_VIDEO_TOKEN_ID]
    assert proc.get_vocab_size() == 120832

    # Text-only fast path emits no multimodal_data.
    sp = SamplingParams(add_special_tokens=False)
    text_ids, text_extra = proc({"prompt": "Hello Hy4-Flash!"}, sp)
    assert len(text_ids) > 0
    assert text_extra is None

    # Image prompt: placeholder expansion + 3D MRoPE + decode state export/restore.
    img = _make_synthetic_image(256, 384, seed=7)
    expected_tokens = proc.get_num_tokens_per_image(image=img)
    assert expected_tokens == num_frame_tokens(16, 24, 2)  # 8 * (12 + 1) = 104

    prompt = f"Describe {IMAGE_START_TOKEN}{IMAGE_TOKEN}{IMAGE_END_TOKEN} briefly."
    ids, extra = proc({"prompt": prompt, "multi_modal_data": {"image": [img]}}, sp)
    assert extra is not None
    mm_data = extra["multimodal_data"]
    assert ids.count(DEFAULT_IMAGE_TOKEN_ID) == expected_tokens
    assert mm_data["image"]["pixel_values"].shape == (16 * 24, 3 * 16 * 16)
    assert mm_data["image"]["pixel_values"].dtype == torch.bfloat16
    assert mm_data["image"]["image_grid_thw"].tolist() == [[1, 16, 24]]

    mrope = mm_data["mrope_config"]
    assert mrope["mrope_position_ids"].shape == (3, 1, len(ids))
    assert mrope["mrope_position_deltas"].shape == (1, 1)

    # Verify get_mm_item_metadata reports exact pre-merger and post-merger lengths.
    item_meta = proc.get_mm_item_metadata(ids, mm_data)
    assert item_meta is not None
    assert list(item_meta.item_refs) == [("image", 0)]
    assert list(item_meta.encoder_token_lengths) == [16 * 24]
    assert list(item_meta.output_embedding_lengths) == [expected_tokens]

    # Disagg decode-state export / restore round-trip.
    exported = proc.export_decode_state(mm_data)
    assert exported is not None
    restored = proc.restore_decode_state(exported, prompt_length=len(ids), max_length=len(ids) + 64)
    assert torch.equal(
        restored["mrope_config"]["mrope_position_ids"], mrope["mrope_position_ids"]
    )
    assert torch.equal(
        restored["mrope_config"]["mrope_position_deltas"], mrope["mrope_position_deltas"]
    )

    # Mixed image + video prompt.
    vid_frames = [_make_synthetic_image(128, 128, seed=i) for i in range(2)]
    expected_vid_tokens = proc.get_num_tokens_per_video(
        video=VideoData(frames=vid_frames, metadata={})
    )
    assert expected_vid_tokens == 2 * num_frame_tokens(8, 8, 2)  # 2 * 4 * 5 = 40
    mixed_prompt = (
        f"Image: {IMAGE_START_TOKEN}{IMAGE_TOKEN}{IMAGE_END_TOKEN} "
        f"Video: {VIDEO_START_TOKEN}{VIDEO_TOKEN}{VIDEO_END_TOKEN}"
    )
    m_ids, m_extra = proc(
        {
            "prompt": mixed_prompt,
            "multi_modal_data": {
                "image": [img],
                "video": [VideoData(frames=vid_frames, metadata={})],
            },
        },
        sp,
    )
    assert m_extra is not None
    assert m_ids.count(DEFAULT_IMAGE_TOKEN_ID) == expected_tokens
    assert m_ids.count(DEFAULT_VIDEO_TOKEN_ID) == expected_vid_tokens
    mixed_meta = proc.get_mm_item_metadata(m_ids, m_extra["multimodal_data"])
    assert mixed_meta is not None
    assert list(mixed_meta.item_refs) == [("image", 0), ("video", 0)]
    assert list(mixed_meta.output_embedding_lengths) == [expected_tokens, expected_vid_tokens]

    # DummyInputsBuilder profiling contracts.
    max_per_item = proc.get_mm_max_tokens_per_item(max_num_encoder_tokens=4096)
    assert max_per_item["image"] <= 4096 and max_per_item["video"] <= 4096
    assert proc.get_max_mm_encoder_output_embeddings(4096) == 2048
    dummy = proc.get_dummy_mm_data(max_num_encoder_tokens=4096, mm_counts={"image": 1})
    assert "image" in dummy and MULTIMODAL_ENCODER_ITEM_METADATA_KEY in dummy
    assert dummy["image"]["pixel_values"].shape[0] <= 4096


# ---------------------------------------------------------------------------
# 4. GPU tests: VisionTower empty guard, chunked splice, and real-weight parity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _is_sm103(), reason="Requires NVIDIA SM_103 (GB300) GPU")
def test_vision_tower_empty_guard_and_chunked_multimodal_embeds() -> None:
    """Verify M == 0 guard on flashinfer_layernorm and chunked-prefill frame slicing."""
    vcfg = HYV4VLVisionConfig(num_hidden_layers=2)
    tower = Hy4FlashVisionTower(vcfg, dtype=torch.bfloat16, device="cuda")

    # Fill deterministic finite weights on GPU.
    gen = torch.Generator(device="cuda").manual_seed(123)
    with torch.no_grad():
        for p in tower.parameters():
            p.copy_(torch.randn(p.shape, generator=gen, device="cuda", dtype=torch.bfloat16) * 0.02)
    tower.post_load_weights()

    # M == 0 guard: must return empty [0, 3072] BF16 tensor without launching flashinfer_layernorm.
    empty_out = tower(torch.empty((0, 768), dtype=torch.bfloat16, device="cuda"), [])
    assert empty_out.shape == (0, 3072)
    assert empty_out.dtype == torch.bfloat16

    # Warm-up runs cleanly on tiny zero grids.
    tower.warm_up()

    # Chunked-prefill splicing across a 2-frame video (2 * (4 * 5) = 40 output tokens).
    grid = torch.tensor([[2, 8, 8]], dtype=torch.long)
    pv = torch.randn((2 * 8 * 8, 768), generator=gen, device="cuda", dtype=torch.bfloat16)
    full_out = tower(pv, grid)
    assert full_out.shape == (40, 3072)

    mrope_ids = torch.zeros((3, 1, 40), dtype=torch.long, device="cuda")
    mm_data = {
        "video": {"pixel_values_videos": pv, "video_grid_thw": grid},
        "mrope_config": {"mrope_position_ids": mrope_ids},
    }
    # Chunk 1: first 15 rows (inside frame 0 -> encodes frame 0 [0:20], caches [15:20]).
    rt1 = SimpleNamespace(
        total_mm_tokens_in_past=0,
        num_mm_tokens_in_chunk=15,
        mm_token_indices=torch.arange(0, 15, dtype=torch.long, device="cuda"),
    )
    rows1, idx1 = multimodal_embeds(
        tower, {"multimodal_params": [SimpleNamespace(multimodal_data=mm_data, multimodal_runtime=rt1)]}
    )
    assert rows1.shape == (15, 3072)
    assert idx1.tolist() == list(range(15))
    torch.testing.assert_close(rows1, full_out[:15], atol=0.0, rtol=0.0)

    # Chunk 2: rows [15:20] (served purely from cache, preserves mm_token_indices).
    rt2 = SimpleNamespace(
        total_mm_tokens_in_past=15,
        num_mm_tokens_in_chunk=5,
        mm_token_indices=torch.arange(15, 20, dtype=torch.long, device="cuda"),
    )
    rows2, idx2 = multimodal_embeds(
        tower, {"multimodal_params": [SimpleNamespace(multimodal_data=mm_data, multimodal_runtime=rt2)]}
    )
    assert rows2.shape == (5, 3072)
    assert idx2.tolist() == list(range(15, 20))
    torch.testing.assert_close(rows2, full_out[15:20], atol=0.0, rtol=0.0)

    # Chunk 3: rows [20:40] (frame 1).
    rt3 = SimpleNamespace(
        total_mm_tokens_in_past=20,
        num_mm_tokens_in_chunk=20,
        mm_token_indices=torch.arange(20, 40, dtype=torch.long, device="cuda"),
    )
    rows3, idx3 = multimodal_embeds(
        tower, {"multimodal_params": [SimpleNamespace(multimodal_data=mm_data, multimodal_runtime=rt3)]}
    )
    assert rows3.shape == (20, 3072)
    assert idx3.tolist() == list(range(20, 40))
    torch.testing.assert_close(rows3, full_out[20:40], atol=0.0, rtol=0.0)


@pytest.mark.skipif(not _is_sm103(), reason="Requires NVIDIA SM_103 (GB300) GPU")
@pytest.mark.skipif(not _HAS_CKPT, reason="Hy4-Flash checkpoint not present")
def test_vision_tower_real_checkpoint_parity_against_hf_pr50903() -> None:
    """Verify full 27-layer Hy4FlashVisionTower + patch merger + input processor against
    HF PR #50903 using all 441 real checkpoint ``vit.*`` weights on SM_103."""
    cfg = HYV4FlashConfig.from_pretrained(_DEFAULT_CKPT)
    vcfg = cfg.vision_config
    assert vcfg.num_hidden_layers == 27
    assert vcfg.hidden_size == 1152
    assert vcfg.intermediate_size == 4304
    assert vcfg.num_attention_heads == 16
    assert vcfg.out_hidden_size == 3072

    raw_vit_cpu = load_vit_state_dict_from_checkpoint(_DEFAULT_CKPT)
    assert len(raw_vit_cpu) == 441

    tower = Hy4FlashVisionTower(vcfg, dtype=torch.bfloat16, device="cuda")
    loaded = tower.load_vit_weights(raw_vit_cpu, strict=True)
    assert loaded == 441

    vit_cuda = {k: v.to(device="cuda", dtype=torch.bfloat16) for k, v in raw_vit_cpu.items()}
    hf_ref = _HFVisionReference(vit_cuda, vcfg)

    # End-to-end through HYV4FlashInputProcessor on a non-square synthetic image (480x640 -> 30x40 patches).
    input_proc = HYV4FlashInputProcessor(
        model_path=_DEFAULT_CKPT,
        config=cfg,
        tokenizer=None,
        trust_remote_code=False,
    )
    img = _make_synthetic_image(480, 640, seed=2026)
    prompt = f"What is in {IMAGE_START_TOKEN}{IMAGE_TOKEN}{IMAGE_END_TOKEN}?"
    prompt_ids, extra = input_proc(
        {"prompt": prompt, "multi_modal_data": {"image": [img]}},
        SamplingParams(add_special_tokens=False),
    )
    assert extra is not None
    mm_img = extra["multimodal_data"]["image"]
    pv_cuda = mm_img["pixel_values"].to(device="cuda", dtype=torch.bfloat16)
    grid_thw = mm_img["image_grid_thw"]
    assert grid_thw.tolist() == [[1, 30, 40]]
    expected_rows = num_frame_tokens(30, 40, 2)  # 15 * (20 + 1) = 315
    assert prompt_ids.count(DEFAULT_IMAGE_TOKEN_ID) == expected_rows

    with torch.inference_mode():
        got = tower(pv_cuda, grid_thw)
        ref = hf_ref(pv_cuda, grid_thw, skip_cls=True)
        # Negative control: forgetting row-0 CLS skip must diverge substantially.
        bad_no_cls = hf_ref(pv_cuda, grid_thw, skip_cls=False)

    assert got.shape == (expected_rows, 3072)
    assert got.shape == ref.shape
    assert got.dtype == torch.bfloat16
    assert torch.isfinite(got).all()

    got_f = got.float()
    ref_f = ref.float()
    diff = (got_f - ref_f).abs()
    cos = F.cosine_similarity(got_f.flatten(), ref_f.flatten(), dim=0).item()
    rel_l2 = (diff.norm() / ref_f.norm().clamp_min(1e-12)).item()
    max_abs = diff.max().item()
    p999 = torch.quantile(diff.flatten(), 0.999).item()

    bad_rel_l2 = ((bad_no_cls.float() - ref_f).norm() / ref_f.norm().clamp_min(1e-12)).item()
    print(
        f"[Hy4FlashVisionTower 27L real ckpt 480x640] cos={cos:.8f} rel_l2={rel_l2:.6e} "
        f"p999={p999:.6e} max_abs={max_abs:.6e} (neg_ctrl_no_cls_rel_l2={bad_rel_l2:.4e})"
    )

    assert cos >= 0.9999, f"Cosine similarity too low: {cos}"
    assert rel_l2 <= 2.0e-2, f"Relative L2 too high: {rel_l2}"
    assert bad_rel_l2 > 10.0 * rel_l2, "Negative control (missing CLS skip) did not separate"

    # Also verify a packed multi-item batch (image + 2-frame video) + forward_split.
    img2 = _make_synthetic_image(256, 512, seed=99)
    vid_frames = [_make_synthetic_image(256, 256, seed=100 + i) for i in range(2)]
    img_out = input_proc.processor.image_processor.preprocess(img2)
    vid_out = input_proc.processor.video_processor.preprocess(
        [VideoData(frames=vid_frames, metadata={})]
    )
    packed_pv = torch.cat(
        [img_out["pixel_values"], vid_out["pixel_values_videos"]], dim=0
    ).to(device="cuda", dtype=torch.bfloat16)
    packed_grid = torch.cat([img_out["image_grid_thw"], vid_out["video_grid_thw"]], dim=0)

    with torch.inference_mode():
        got_packed = tower(packed_pv, packed_grid)
        got_splits = tower.forward_split(packed_pv, packed_grid)
        ref_packed = hf_ref(packed_pv, packed_grid, skip_cls=True)

    assert len(got_splits) == 2
    assert torch.equal(torch.cat(got_splits, dim=0), got_packed)
    cos_m = F.cosine_similarity(
        got_packed.float().flatten(), ref_packed.float().flatten(), dim=0
    ).item()
    rel_l2_m = (
        (got_packed.float() - ref_packed.float()).norm()
        / ref_packed.float().norm().clamp_min(1e-12)
    ).item()
    print(
        f"[Hy4FlashVisionTower 27L real ckpt mixed img+2f-vid] cos={cos_m:.8f} rel_l2={rel_l2_m:.6e}"
    )
    assert cos_m >= 0.9999, f"Mixed batch cosine too low: {cos_m}"
    assert rel_l2_m <= 2.0e-2, f"Mixed batch rel_l2 too high: {rel_l2_m}"


# ---------------------------------------------------------------------------
# 5. Routing, MultimodalModelMixin, MRoPEBatchState, and Engram masking tests
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_routing_registers_input_processor_and_placeholder_metadata() -> None:
    cfg = HYV4FlashConfig(architectures=["HYV4FlashForConditionalGeneration"])
    cls = modeling_v2_input_processor(cfg)
    assert cls is HYV4FlashInputProcessor
    assert MULTIMODAL_PLACEHOLDER_REGISTRY.is_valid(MODEL_TYPE, "image")
    assert MULTIMODAL_PLACEHOLDER_REGISTRY.is_valid(MODEL_TYPE, "video")

    if _HAS_CKPT and os.path.isfile(_MERLION_IMG):
        loaded = default_multimodal_input_loader(
            tokenizer=None,
            model_dir=_DEFAULT_CKPT,
            model_type=MODEL_TYPE,
            modality="image",
            prompts=["Describe this image in one sentence."],
            media=[_MERLION_IMG],
            image_data_format="pt",
            device="cpu",
        )
        assert len(loaded) == 1
        entry = loaded[0]
        assert IMAGE_TOKEN in entry["prompt"]
        assert IMAGE_START_TOKEN in entry["prompt"]
        assert IMAGE_END_TOKEN in entry["prompt"]
        assert "image" in entry["multi_modal_data"]
        assert len(entry["multi_modal_data"]["image"]) == 1


@pytest.mark.cpu_only
def test_mrope_batch_state_and_context_resolution_cpu() -> None:
    """Verify MRoPEBatchState delta tracking, chunked ctx refresh, and 3D context slicing."""
    state = MRoPEBatchState(device=torch.device("cpu"))
    cfg = HYV4FlashConfig()

    # Prompt: 3 text + 15 image (grid [1,6,8] -> 3*(4+1)=15) + 2 text = 20 tokens.
    seq = (
        [10, 11, DEFAULT_IMAGE_START_TOKEN_ID]
        + [DEFAULT_IMAGE_TOKEN_ID] * num_frame_tokens(6, 8, 2)
        + [DEFAULT_IMAGE_END_TOKEN_ID, 20]
    )
    assert len(seq) == 20
    pos_3d, deltas = get_rope_index(
        cfg,
        torch.tensor([seq], dtype=torch.long),
        image_grid_thw=torch.tensor([[1, 6, 8]], dtype=torch.long),
    )
    delta_val = int(deltas[0, 0].item())
    assert delta_val == int(pos_3d.max().item()) + 1 - 20
    assert delta_val < 0

    req_img = SimpleNamespace(
        py_request_id=7,
        is_dummy=False,
        py_multimodal_data={
            "mrope_config": {
                "mrope_position_ids": pos_3d,
                "mrope_position_deltas": deltas.to(torch.int32),
            }
        },
    )
    req_txt = SimpleNamespace(py_request_id=8, is_dummy=False, py_multimodal_data=None)
    req_dummy = SimpleNamespace(py_request_id=9, is_dummy=True, py_multimodal_data=None)

    # Chunk 1 of image context + text context.
    sched_ctx1 = SimpleNamespace(context_requests=[req_img, req_txt], generation_requests=[])
    state.on_step(sched_ctx1, kvm=None)
    assert state.req_delta[:2].tolist() == [delta_val, 0]
    ctx1 = state.consume_ctx_mrope()
    assert ctx1 is not None and len(ctx1) == 2
    assert ctx1[0] is pos_3d and ctx1[1] is None
    assert state.consume_ctx_mrope() is None

    # Chunk 2 on the SAME request_id must still refresh ctx_mrope_ids!
    state.on_step(sched_ctx1, kvm=None)
    ctx2 = state.consume_ctx_mrope()
    assert ctx2 is not None and ctx2[0] is pos_3d

    # Decode step (after strip_mm_data_for_generation cleared pixel payloads) with dummy padding.
    req_img_gen = SimpleNamespace(py_request_id=7, is_dummy=False, py_multimodal_data=None)
    sched_gen = SimpleNamespace(
        context_requests=[], generation_requests=[req_img_gen, req_txt, req_dummy]
    )
    state.on_step(sched_gen, kvm=None)
    assert state.consume_ctx_mrope() is None
    assert state.req_delta[:3].tolist() == [delta_val, 0, 0]

    # Standard decode (gen_width=1) and DFlash spec-verify (gen_width=6) position shift.
    for gen_width in (1, 6):
        req_idx = torch.arange(3, dtype=torch.int32).unsqueeze(1).expand(3, gen_width).reshape(-1)
        kv_pos = (
            torch.tensor([20, 10, 0], dtype=torch.int32).unsqueeze(1)
            + torch.arange(gen_width, dtype=torch.int32).unsqueeze(0)
        ).reshape(-1)
        rope_pos = (kv_pos + state.req_delta.index_select(0, req_idx)).clamp(min=0)
        expected_img = [20 + k + delta_val for k in range(gen_width)]
        expected_txt = [10 + k for k in range(gen_width)]
        assert rope_pos[:gen_width].tolist() == expected_img
        assert rope_pos[gen_width : 2 * gen_width].tolist() == expected_txt

    # Releasing request clears cached delta and zeroes device buffer on subsequent text-only step.
    state.release(7)
    state.on_step(SimpleNamespace(context_requests=[], generation_requests=[req_txt]), kvm=None)
    assert state.req_delta[:3].tolist() == [0, 0, 0]


@pytest.mark.skipif(not _is_sm103(), reason="Requires NVIDIA SM_103 (GB300) GPU")
def test_multimodal_mixin_disable_encoder_and_kwargs_indices() -> None:
    """Verify MultimodalModelMixin contract, disable_mm_encoder, and kwargs mm_token_indices."""
    assert issubclass(ModelingV2Hy4FlashFp8Sm103Unified, DecoderModelForCausalLM)
    assert issubclass(ModelingV2Hy4FlashFp8Sm103Unified, MultimodalModelMixin)

    # Reduced-layer synthetic config with disable_mm_encoder=True must build no vision_tower.
    cfg = HYV4FlashConfig(
        text_config={
            "num_hidden_layers": 2,
            "engram_layer_ids": [2, 12, 22, 32],
            "engram_layer_head_vocab_sizes": {
                "2": [[101] * 8, [103] * 8],
                "12": [[101] * 8, [103] * 8],
                "22": [[101] * 8, [103] * 8],
                "32": [[101] * 8, [103] * 8],
            },
        },
        vision_config={"num_hidden_layers": 1},
    )
    mapping = Mapping(
        world_size=4,
        rank=0,
        tp_size=4,
        moe_ep_size=4,
        moe_tp_size=1,
        enable_attention_dp=True,
    )
    mc_disabled = ModelConfig(
        pretrained_config=cfg,
        mapping=mapping,
        disable_mm_encoder=True,
    )
    mc_disabled.quant_config.quant_algo = QuantAlgo.FP8_BLOCK_SCALES

    model_disabled = ModelingV2Hy4FlashFp8Sm103Unified(mc_disabled)
    assert model_disabled.vision_tower is None
    assert model_disabled.mm_encoder is None
    assert model_disabled.language_model is model_disabled
    assert model_disabled.multimodal_token_ids.tolist() == [
        DEFAULT_IMAGE_TOKEN_ID,
        DEFAULT_VIDEO_TOKEN_ID,
    ]
    assert model_disabled.multimodal_data_device_paths == list(DEVICE_PATHS)
    with pytest.raises(ValueError, match="disable_mm_encoder"):
        model_disabled.validate_multimodal_request_data({"image": {"image_grid_thw": [[1, 4, 4]]}})

    # With disable_mm_encoder=False, vision_tower is constructed and exposed as mm_encoder.
    mc_enabled = ModelConfig(
        pretrained_config=cfg,
        mapping=mapping,
        disable_mm_encoder=False,
    )
    mc_enabled.quant_config.quant_algo = QuantAlgo.FP8_BLOCK_SCALES
    model_enabled = ModelingV2Hy4FlashFp8Sm103Unified(mc_enabled)
    assert isinstance(model_enabled.vision_tower, Hy4FlashVisionTower)
    assert model_enabled.mm_encoder is model_enabled.vision_tower
    del model_disabled, model_enabled

    # Verify multimodal_embeds reads kwargs["mm_token_indices"] and MultimodalRuntimeData.num_cached_mm_tokens.
    vcfg = HYV4VLVisionConfig(num_hidden_layers=1)
    tower = Hy4FlashVisionTower(vcfg, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        for p in tower.parameters():
            p.fill_(0.01)
    tower.post_load_weights()

    # Grid [1, 4, 4] -> 2 * (2 + 1) = 6 visual rows inside a 10-token prompt at positions [2..7].
    grid = torch.tensor([[1, 4, 4]], dtype=torch.long)
    pv = torch.zeros((16, 768), dtype=torch.bfloat16, device="cuda")
    mrope_ids = torch.zeros((3, 1, 10), dtype=torch.long, device="cuda")
    mm_data = {
        "image": {"pixel_values": pv, "image_grid_thw": grid},
        "mrope_config": {"mrope_position_ids": mrope_ids},
    }
    mask = torch.tensor([0, 0, 1, 1, 1, 1, 1, 1, 0, 0], dtype=torch.int64)
    cumsum = torch.cumsum(mask, dim=0)
    # Chunk [0, 5) contains 3 visual tokens at indices [2, 3, 4].
    rt = MultimodalRuntimeData(past_seen_token_num=0, chunk_end_pos=5, embed_mask_cumsum=cumsum)
    assert rt.num_cached_mm_tokens == 0
    assert rt.num_mm_tokens_in_chunk == 3
    kw_idx = torch.tensor([2, 3, 4], dtype=torch.int64, device="cuda")
    rows, idx = multimodal_embeds(
        tower,
        {
            "multimodal_params": [SimpleNamespace(multimodal_data=mm_data, multimodal_runtime=rt)],
            "mm_token_indices": kw_idx,
        },
    )
    assert rows.shape == (3, 3072)
    assert idx.tolist() == [2, 3, 4]


# ---------------------------------------------------------------------------
# 6. End-to-end 4-GPU tep4 real-checkpoint smoke tests (standard + DFlash)
# ---------------------------------------------------------------------------


def _has_4_sm103_gpus() -> bool:
    return (
        _is_sm103()
        and torch.cuda.device_count() >= 4
        and _HAS_CKPT
        and os.path.isfile(_MERLION_IMG)
    )


def _run_tep4_merlion_smoke(*, use_dflash: bool) -> None:
    from tensorrt_llm import LLM
    from tensorrt_llm.llmapi import (
        CudaGraphConfig,
        DFlashDecodingConfig,
        KvCacheConfig,
    )

    spec_cfg = (
        DFlashDecodingConfig(
            max_draft_len=5,
            mask_token_id=120009,
            target_layer_ids=[25, 29, 33, 37, 41],
        )
        if use_dflash
        else None
    )

    llm_kwargs = dict(
        model=_DEFAULT_CKPT,
        tensor_parallel_size=4,
        pipeline_parallel_size=1,
        moe_expert_parallel_size=4,
        enable_attention_dp=False,
        max_seq_len=5120,
        max_batch_size=64,
        max_num_tokens=8192,
        disable_overlap_scheduler=False,
        enable_chunked_prefill=False,
        kv_cache_config=KvCacheConfig(
            enable_block_reuse=False,
            free_gpu_memory_fraction=0.7,
        ),
        cuda_graph_config=CudaGraphConfig(
            enable_padding=True,
            max_batch_size=64,
        ),
        speculative_config=spec_cfg,
        modeling_v2="require",
        enable_iter_perf_stats=use_dflash,
    )

    sampling = SamplingParams(temperature=0.0, top_k=1, max_tokens=48)
    with LLM(**llm_kwargs) as llm:
        # 1. Text prompt sanity check in the same session.
        text_out = llm.generate(["The capital of France is"], sampling_params=sampling)
        text_ans = text_out[0].outputs[0].text
        print(f"[tep4 dflash={use_dflash} text] {text_ans!r}")
        assert len(text_ans.strip()) > 0
        assert "Paris" in text_ans

        # 2. Image prompt on merlion.png rendered via default_multimodal_input_loader (exact e2e path).
        mm_inputs = default_multimodal_input_loader(
            tokenizer=llm.tokenizer,
            model_dir=_DEFAULT_CKPT,
            model_type=MODEL_TYPE,
            modality="image",
            prompts=["Describe this image in one sentence."],
            media=[_MERLION_IMG],
            image_data_format="pt",
            device="cpu",
        )
        mm_out = llm.generate(mm_inputs, sampling_params=sampling)
        mm_ans = mm_out[0].outputs[0].text
        mm_toks = mm_out[0].outputs[0].token_ids
        print(
            f"[tep4 dflash={use_dflash} merlion] len={len(mm_toks)} text={mm_ans!r}"
        )
        assert len(mm_toks) > 0 and len(mm_ans.strip()) > 0
        # Verify the model actually saw merlion.png (lion / Merlion / statue / water / Singapore).
        lower = mm_ans.lower()
        assert any(
            kw in lower
            for kw in ("merlion", "lion", "statue", "fountain", "water", "singapore", "mouth", "spray")
        ), f"Response does not appear grounded in merlion.png: {mm_ans!r}"

        if use_dflash:
            # Verify DFlash actually drafted and accepted tokens during image generation.
            stats = llm.get_stats()
            accepted_sum = 0
            draft_iters = 0
            for entry in stats:
                spec_stats = entry.get("specDecodingStats") if isinstance(entry, dict) else None
                if spec_stats:
                    n_draft = int(spec_stats.get("numDraftTokens", 0))
                    n_acc = int(spec_stats.get("numAcceptedTokens", 0))
                    if n_draft > 0:
                        draft_iters += 1
                        accepted_sum += n_acc
            print(
                f"[tep4 dflash=True merlion] draft_iters={draft_iters} accepted_sum={accepted_sum}"
            )
            assert draft_iters > 0, f"Expected DFlash draft iterations, got stats={stats[-3:]}"


@pytest.mark.no_xdist
@pytest.mark.skipif(
    not _has_4_sm103_gpus(),
    reason="Requires 4 NVIDIA SM_103 GPUs, real Hy4-Flash checkpoint, and merlion.png",
)
def test_tep4_multimodal_merlion_smoke_non_speculative() -> None:
    """End-to-end 4-GPU tep4 multimodal image smoke test on merlion.png (non-speculative)."""
    _run_tep4_merlion_smoke(use_dflash=False)


@pytest.mark.no_xdist
@pytest.mark.skipif(
    not _has_4_sm103_gpus(),
    reason="Requires 4 NVIDIA SM_103 GPUs, real Hy4-Flash checkpoint, and merlion.png",
)
def test_tep4_multimodal_merlion_smoke_dflash() -> None:
    """End-to-end 4-GPU tep4 multimodal image smoke test on merlion.png with DFlash."""
    _run_tep4_merlion_smoke(use_dflash=True)
