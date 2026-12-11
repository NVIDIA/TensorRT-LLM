# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification tests for Hy4-Flash target-local vision ops:
- ``ops/vision/vit_patch_embed``
- ``ops/vision/vit_patch_merger``
"""

from __future__ import annotations

from typing import Optional

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.vision.vit_patch_embed import (  # noqa: E501
    HIDDEN_SIZE,
    NUM_CHANNELS,
    NUM_POSITIONS,
    PATCH_SIZE,
    POSITION_EDGE,
    vit_patch_embed,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.vision.vit_patch_merger import (  # noqa: E501
    CKPT_IN_HIDDEN_SIZE,
    CKPT_MERGE_HIDDEN_SIZE,
    CKPT_OUT_HIDDEN_SIZE,
    CKPT_RMS_NORM_EPS,
    CKPT_SPATIAL_MERGE_SIZE,
    vit_patch_merger,
)

__extra_import_path__ = ["../../../../.."]
from _validating import (  # noqa: E402,F401 — path above; fixture resolved by name
    assert_within_ulp,
    certifying,
    validating,
)

assert torch.cuda.is_available(), "vision op tests require a CUDA device"


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------


def _distribution_metrics(
    out: torch.Tensor, ref: torch.Tensor
) -> tuple[float, float, float, float]:
    out_f = out.float().reshape(-1)
    ref_f = ref.float().reshape(-1)
    diff = (out_f - ref_f).abs()
    cos = F.cosine_similarity(out_f.unsqueeze(0), ref_f.unsqueeze(0)).item()
    rel_l2 = (diff.norm() / ref_f.norm().clamp_min(1e-12)).item()
    p999 = (
        torch.quantile(diff, 0.999).item()
        if diff.numel() <= 16_000_000
        else diff.kthvalue(max(1, int(0.999 * diff.numel()))).values.item()
    )
    max_abs = diff.max().item()
    return cos, rel_l2, p999, max_abs


# ---------------------------------------------------------------------------
# 1. vit_patch_embed helpers & tests
# ---------------------------------------------------------------------------


class _HFHYV4VLVisionPatchEmbedMirror(nn.Module):
    """Verbatim mirror of HF PR #50903 ``HYV4VLVisionPatchEmbed`` (no 2D RoPE)."""

    def __init__(self, device: torch.device, dtype: torch.dtype) -> None:
        super().__init__()
        self.num_channels = NUM_CHANNELS
        self.embed_dim = HIDDEN_SIZE
        self.patch_size = PATCH_SIZE
        self.position_edge = POSITION_EDGE
        self.interpolate_mode = "bilinear"
        self.patch_embedding = nn.Conv2d(
            in_channels=NUM_CHANNELS,
            out_channels=HIDDEN_SIZE,
            kernel_size=PATCH_SIZE,
            stride=PATCH_SIZE,
            bias=True,
            device=device,
            dtype=dtype,
        )
        self.position_embedding = nn.Embedding(
            NUM_POSITIONS, HIDDEN_SIZE, device=device, dtype=dtype
        )

    def interpolate_pos_encoding(
        self, embeddings: torch.Tensor, height: int, width: int
    ) -> torch.Tensor:
        positions = torch.arange(1, self.position_edge**2 + 1, device=embeddings.device)
        patch_pos_embed = self.position_embedding(positions).reshape(
            1, self.position_edge, self.position_edge, self.embed_dim
        )
        patch_pos_embed = patch_pos_embed.permute(0, 3, 1, 2).float()
        scale_h = (int(height) + 0.1) / self.position_edge
        scale_w = (int(width) + 0.1) / self.position_edge
        patch_pos_embed = F.interpolate(
            patch_pos_embed,
            scale_factor=(scale_h, scale_w),
            mode=self.interpolate_mode,
            align_corners=False,
        )
        return (
            patch_pos_embed.permute(0, 2, 3, 1)
            .reshape(1, -1, self.embed_dim)
            .to(embeddings.dtype)
        )

    def forward(
        self, pixel_values: torch.Tensor, grid_thw: list[list[int]] | torch.Tensor
    ) -> torch.Tensor:
        num_patches = pixel_values.shape[0]
        pixel_values = pixel_values.reshape(
            1, num_patches, self.num_channels, self.patch_size, self.patch_size
        )
        batch_size, sequence_len, channel, height, width = pixel_values.shape
        target_dtype = self.patch_embedding.weight.dtype
        pixel_values = pixel_values.reshape(batch_size * sequence_len, channel, height, width)
        patch_embeds = self.patch_embedding(pixel_values.to(dtype=target_dtype))
        embeddings = patch_embeds.flatten(-2).squeeze(-1)
        embeddings = embeddings.reshape(batch_size, sequence_len, -1).squeeze(0)

        position_embeddings_list = []
        for t, h, w in grid_thw:
            position_embeddings_list.append(
                self.interpolate_pos_encoding(embeddings, h, w).squeeze(0).repeat(int(t), 1)
            )
        position_embeddings = torch.concat(position_embeddings_list, dim=0)
        return (embeddings + position_embeddings).unsqueeze(0)


def _build_embed_inputs(
    spec: dict, seed: int
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    tuple[tuple[int, int, int], ...] | torch.Tensor,
]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    grids = spec["grids"]
    num_patches = sum(t * h * w for t, h, w in grids)
    patch_numel = NUM_CHANNELS * PATCH_SIZE * PATCH_SIZE
    pixel_dtype = spec["pixel_dtype"]
    if spec["pixel_layout"] == "4d":
        pixel_values = torch.randn(
            num_patches, NUM_CHANNELS, PATCH_SIZE, PATCH_SIZE, generator=g, device="cuda"
        ).to(pixel_dtype)
    else:
        pixel_values = torch.randn(num_patches, patch_numel, generator=g, device="cuda").to(
            pixel_dtype
        )

    weight_std = (1.0 / patch_numel) ** 0.5
    patch_weight = (
        torch.randn(
            HIDDEN_SIZE, NUM_CHANNELS, PATCH_SIZE, PATCH_SIZE, generator=g, device="cuda"
        )
        * weight_std
    ).to(torch.bfloat16)
    patch_bias = (torch.randn(HIDDEN_SIZE, generator=g, device="cuda") * 0.05).to(torch.bfloat16)
    position_weight = (
        torch.randn(NUM_POSITIONS, HIDDEN_SIZE, generator=g, device="cuda") * 0.25
    ).to(torch.bfloat16)
    position_weight[0].fill_(1234.0)

    grid_arg: tuple[tuple[int, int, int], ...] | torch.Tensor = (
        torch.tensor(grids, dtype=torch.long) if spec["grid_as_tensor"] else grids
    )
    return pixel_values, patch_weight, patch_bias, position_weight, grid_arg


@pytest.mark.parametrize(
    "cell", vit_patch_embed.CELLS, ids=[c.why[:64] for c in vit_patch_embed.CELLS]
)
def test_vit_patch_embed_certified_cells(cell, certifying) -> None:  # noqa: F811
    """Every certified cell matches HF HYV4VLVisionPatchEmbed bitwise and agrees closely
    with the true-FP32 first-principles reference."""
    certifying(vit_patch_embed)
    pixel_values, patch_weight, patch_bias, position_weight, grid_arg = _build_embed_inputs(
        cell.spec, seed=cell.seed_base() % 2**31
    )

    out = vit_patch_embed(pixel_values, patch_weight, patch_bias, position_weight, grid_arg)
    ref = vit_patch_embed.reference(
        pixel_values, patch_weight, patch_bias, position_weight, grid_arg
    )

    expected_patches = sum(t * h * w for t, h, w in cell.spec["grids"])
    assert out.shape == (expected_patches, HIDDEN_SIZE)
    assert out.dtype == torch.bfloat16
    assert out.is_contiguous()
    assert torch.isfinite(out).all()

    cos, rel_l2, p999, _ = _distribution_metrics(out, ref)
    assert cos >= 0.99999, f"cosine similarity {cos} below 0.99999"
    assert rel_l2 <= 5e-3, f"relative L2 {rel_l2:.3e} above 5e-3"
    assert p999 <= 2.5e-2, f"p99.9 abs error {p999:.3e} above 2.5e-2"

    hf_module = _HFHYV4VLVisionPatchEmbedMirror(
        device=patch_weight.device, dtype=patch_weight.dtype
    )
    with torch.no_grad():
        hf_module.patch_embedding.weight.copy_(patch_weight)
        hf_module.patch_embedding.bias.copy_(patch_bias)
        hf_module.position_embedding.weight.copy_(position_weight)
        hf_pixels = pixel_values.reshape(expected_patches, -1)
        hf_out = hf_module(hf_pixels, grid_arg).squeeze(0)

    assert torch.equal(out.view(torch.int16), hf_out.view(torch.int16)), (
        "vit_patch_embed must be bit-identical to HF HYV4VLVisionPatchEmbed"
    )


def test_vit_patch_embed_cls_row_zero_is_ignored(certifying) -> None:  # noqa: F811
    """Changing row 0 (unused CLS token) of position_weight must not affect the output."""
    certifying(vit_patch_embed)
    spec = dict(
        grids=((1, 16, 24),),
        pixel_layout="2d",
        pixel_dtype=torch.bfloat16,
        grid_as_tensor=False,
    )
    pixels, pw, pb, pos_w, grids = _build_embed_inputs(spec, seed=777)
    pos_w_nan_cls = pos_w.clone()
    pos_w_nan_cls[0].fill_(float("nan"))

    out_a = vit_patch_embed(pixels, pw, pb, pos_w, grids)
    out_b = vit_patch_embed(pixels, pw, pb, pos_w_nan_cls, grids)
    ref = vit_patch_embed.reference(pixels, pw, pb, pos_w, grids)

    assert torch.equal(out_a.view(torch.int16), out_b.view(torch.int16))
    cos, rel_l2, _, _ = _distribution_metrics(out_a, ref)
    assert cos >= 0.99998 and rel_l2 <= 6e-3


def test_vit_patch_embed_negative_controls_detect_wrong_interpolation_variants() -> None:
    """Wrong positional interpolation variants produce large separation from our certified band."""
    for grids in (((1, 128, 64),), ((1, 32, 48),)):
        spec = dict(
            grids=grids,
            pixel_layout="2d",
            pixel_dtype=torch.bfloat16,
            grid_as_tensor=False,
        )
        pixels, pw, pb, pos_w, _ = _build_embed_inputs(spec, seed=2026 + grids[0][1])
        ref = vit_patch_embed.reference(pixels, pw, pb, pos_w, grids)
        out = vit_patch_embed(pixels, pw, pb, pos_w, grids)
        _, good_rel_l2, _, _ = _distribution_metrics(out, ref)

        _, h, w = grids[0]
        patches = pixels.reshape(-1, NUM_CHANNELS, PATCH_SIZE, PATCH_SIZE)
        conv_out = F.conv2d(patches, pw, pb, stride=(PATCH_SIZE, PATCH_SIZE)).flatten(1)
        pos_grid = (
            pos_w[1:]
            .reshape(1, POSITION_EDGE, POSITION_EDGE, HIDDEN_SIZE)
            .permute(0, 3, 1, 2)
            .float()
        )

        wrong_size_pos = (
            F.interpolate(pos_grid, size=(h, w), mode="bilinear", align_corners=False)
            .permute(0, 2, 3, 1)
            .reshape(h * w, HIDDEN_SIZE)
            .to(torch.bfloat16)
        )
        _, ctrl_size_rel_l2, _, _ = _distribution_metrics(conv_out + wrong_size_pos, ref)

        wrong_ac_pos = (
            F.interpolate(
                pos_grid,
                scale_factor=((h + 0.1) / POSITION_EDGE, (w + 0.1) / POSITION_EDGE),
                mode="bilinear",
                align_corners=True,
            )
            .permute(0, 2, 3, 1)
            .reshape(h * w, HIDDEN_SIZE)
            .to(torch.bfloat16)
        )
        _, ctrl_ac_rel_l2, _, _ = _distribution_metrics(conv_out + wrong_ac_pos, ref)

        wrong_cls_grid = (
            pos_w[:-1]
            .reshape(1, POSITION_EDGE, POSITION_EDGE, HIDDEN_SIZE)
            .permute(0, 3, 1, 2)
            .float()
        )
        wrong_cls_pos = (
            F.interpolate(
                wrong_cls_grid,
                scale_factor=((h + 0.1) / POSITION_EDGE, (w + 0.1) / POSITION_EDGE),
                mode="bilinear",
                align_corners=False,
            )
            .permute(0, 2, 3, 1)
            .reshape(h * w, HIDDEN_SIZE)
            .to(torch.bfloat16)
        )
        _, ctrl_cls_rel_l2, _, _ = _distribution_metrics(conv_out + wrong_cls_pos, ref)

        assert ctrl_size_rel_l2 > good_rel_l2 * 10.0
        assert ctrl_ac_rel_l2 > good_rel_l2 * 10.0
        assert ctrl_cls_rel_l2 > 1e-1


def test_vit_patch_embed_reference_conv_flatten_matches_fp32_conv2d() -> None:
    """Verify reference's flattened matmul matches true-FP32 F.conv2d on 4D patches."""
    spec = dict(
        grids=((1, 8, 8),),
        pixel_layout="4d",
        pixel_dtype=torch.bfloat16,
        grid_as_tensor=False,
    )
    pixels_4d, pw, pb, pos_w, grids = _build_embed_inputs(spec, seed=42)
    pos_zero = torch.zeros_like(pos_w)

    ref_mat = vit_patch_embed.reference(pixels_4d, pw, pb, pos_zero, grids)
    with true_fp32_matmul():
        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        try:
            ref_conv = (
                F.conv2d(pixels_4d.float(), pw.float(), pb.float(), stride=(PATCH_SIZE, PATCH_SIZE))
                .flatten(1)
                .to(torch.bfloat16)
            )
        finally:
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
    torch.testing.assert_close(ref_mat, ref_conv, rtol=1e-2, atol=1e-2)
    cos, rel_l2, _, _ = _distribution_metrics(ref_mat, ref_conv)
    assert cos >= 0.999999 and rel_l2 <= 5e-4


def test_vit_patch_embed_is_valid_guards_measured_silent_failures() -> None:
    """Demonstrate each silent failure unguarded, then verify validating(vit_patch_embed) refuses."""
    spec = dict(
        grids=((1, 2, 2),),
        pixel_layout="2d",
        pixel_dtype=torch.bfloat16,
        grid_as_tensor=False,
    )
    pixels, pw, pb, pos_w, grids = _build_embed_inputs(spec, seed=99)

    whole_img = torch.randn(1, NUM_CHANNELS, 32, 32, device="cuda", dtype=torch.bfloat16)
    scrambled = vit_patch_embed(whole_img, pw, pb, pos_w, ((1, 2, 2),))
    assert scrambled.shape == (4, HIDDEN_SIZE)
    with validating(vit_patch_embed), pytest.raises(ValueError, match="each row must be one patch"):
        vit_patch_embed(whole_img, pw, pb, pos_w, ((1, 2, 2),))

    broadcast_a = vit_patch_embed(pixels[:1], pw, pb, pos_w, ((1, 2, 2),))
    assert broadcast_a.shape == (4, HIDDEN_SIZE)
    with validating(vit_patch_embed), pytest.raises(ValueError, match="patch count"):
        vit_patch_embed(pixels[:1], pw, pb, pos_w, ((1, 2, 2),))

    broadcast_b = vit_patch_embed(pixels, pw, pb, pos_w, ((1, 1, 1),))
    assert broadcast_b.shape == (4, HIDDEN_SIZE)
    with validating(vit_patch_embed), pytest.raises(ValueError, match="patch count"):
        vit_patch_embed(pixels, pw, pb, pos_w, ((1, 1, 1),))

    pos_no_cls = pos_w[1:].contiguous()
    truncated = vit_patch_embed(pixels, pw, pb, pos_no_cls, grids)
    assert truncated.shape == (4, HIDDEN_SIZE)
    with validating(vit_patch_embed), pytest.raises(ValueError, match="perfect square"):
        vit_patch_embed(pixels, pw, pb, pos_no_cls, grids)

    pos_narrow = pos_w[:, :1].contiguous()
    narrow_out = vit_patch_embed(pixels, pw, pb, pos_narrow, grids)
    assert narrow_out.shape == (4, HIDDEN_SIZE)
    with validating(vit_patch_embed), pytest.raises(ValueError, match="position_weight"):
        vit_patch_embed(pixels, pw, pb, pos_narrow, grids)

    dropped = vit_patch_embed(pixels, pw, pb, pos_w, ((1, 2, 2), (0, 4, 4)))
    assert dropped.shape == (4, HIDDEN_SIZE)
    with validating(vit_patch_embed), pytest.raises(ValueError, match="must be positive"):
        vit_patch_embed(pixels, pw, pb, pos_w, ((1, 2, 2), (0, 4, 4)))


# ---------------------------------------------------------------------------
# 2. vit_patch_merger helpers & tests
# ---------------------------------------------------------------------------


class _HFHYV4VLRMSNorm(nn.Module):
    """Exact mirror of ``HYV4VLRMSNorm`` from ``transformers.models.hy_v4_vl.modeling_hy_v4_vl``."""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class _HFHYV4VLVisionPatchMerger(nn.Module):
    """Exact mirror of ``HYV4VLVisionPatchMerger`` from ``modeling_hy_v4_vl.py``."""

    def __init__(
        self,
        hidden_size: int = CKPT_IN_HIDDEN_SIZE,
        out_hidden_size: int = CKPT_OUT_HIDDEN_SIZE,
        spatial_merge_size: int = CKPT_SPATIAL_MERGE_SIZE,
        rms_norm_eps: float = CKPT_RMS_NORM_EPS,
    ) -> None:
        super().__init__()
        self.spatial_merge_size = spatial_merge_size
        self.proj_conv = nn.Conv2d(
            hidden_size,
            hidden_size * spatial_merge_size**2,
            kernel_size=spatial_merge_size,
            stride=spatial_merge_size,
        )
        self.proj_act = nn.GELU()
        self.proj_out = nn.Conv2d(
            hidden_size * spatial_merge_size**2,
            out_hidden_size,
            kernel_size=1,
        )
        self.image_newline = nn.Parameter(torch.empty(out_hidden_size))
        self.before_rms = _HFHYV4VLRMSNorm(hidden_size, eps=rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        hidden_states = self.before_rms(hidden_states)
        dtype = hidden_states.dtype
        hidden_states = hidden_states.reshape(-1, *size, hidden_states.shape[-1]).permute(
            0, 3, 1, 2
        )
        hidden_states = self.proj_conv(hidden_states)
        hidden_states = self.proj_act(hidden_states)
        hidden_states = self.proj_out(hidden_states)
        batch_size, channels, height, width = hidden_states.shape
        hidden_states = torch.cat(
            [
                hidden_states,
                self.image_newline.reshape(1, channels, 1, 1)
                .expand(batch_size, channels, height, 1)
                .to(dtype, non_blocking=True),
            ],
            dim=-1,
        )
        hidden_states = hidden_states.reshape(batch_size, channels, -1).permute(0, 2, 1)
        return hidden_states.reshape(1, -1, channels)


def _build_merger_inputs(
    spec: dict,
    seed: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    torch.Tensor,
    Optional[torch.Tensor],
    torch.Tensor,
    tuple[tuple[int, int, int], ...],
    Optional[torch.Tensor],
    float,
]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    dtype = getattr(torch, spec["dtype"])
    grids = spec["grids"]
    in_ch = spec["in_channels"]
    mid_ch = spec["merge_channels"]
    out_ch = spec["out_channels"]
    s = spec["spatial_merge_size"]
    eps = spec["eps"]
    total_patches = sum(t * h * w for t, h, w in grids)

    hidden_states = torch.randn(total_patches, in_ch, generator=g, device="cuda").to(dtype)
    proj_conv_weight = (
        torch.randn(mid_ch, in_ch, s, s, generator=g, device="cuda") * 0.02
    ).to(dtype)
    proj_conv_bias = (
        (torch.randn(mid_ch, generator=g, device="cuda") * 0.02).to(dtype)
        if spec.get("with_bias", True)
        else None
    )
    proj_out_weight = (
        torch.randn(out_ch, mid_ch, 1, 1, generator=g, device="cuda") * 0.02
    ).to(dtype)
    proj_out_bias = (
        (torch.randn(out_ch, generator=g, device="cuda") * 0.02).to(dtype)
        if spec.get("with_bias", True)
        else None
    )
    image_newline = (
        torch.randn(out_ch, generator=g, device="cuda") * (out_ch**-0.5)
    ).to(dtype)
    norm_weight = (
        (torch.ones(in_ch, device="cuda") + 0.05 * torch.randn(in_ch, generator=g, device="cuda"))
        .to(dtype)
        if spec.get("use_norm", True)
        else None
    )
    return (
        hidden_states,
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        grids,
        norm_weight,
        eps,
    )


@pytest.mark.parametrize(
    "cell", vit_patch_merger.CELLS, ids=[c.why[:64] for c in vit_patch_merger.CELLS]
)
def test_vit_patch_merger_certified_cells(cell, certifying) -> None:  # noqa: F811
    """Every certified cell matches IEEE FP32 ``vit_patch_merger.reference`` within derived BF16 bounds."""
    certifying(vit_patch_merger)
    (
        hidden_states,
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        grids,
        norm_weight,
        eps,
    ) = _build_merger_inputs(cell.spec, seed=cell.seed_base() % 2**31)

    out = vit_patch_merger(
        hidden_states,
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        grids,
        norm_weight=norm_weight,
        rms_norm_eps=eps,
    )
    ref = vit_patch_merger.reference(
        hidden_states,
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        grids,
        norm_weight=norm_weight,
        rms_norm_eps=eps,
    )

    s = cell.spec["spatial_merge_size"]
    expected_tokens = sum(t * (h // s) * (w // s + 1) for t, h, w in grids)
    assert out.shape == (expected_tokens, cell.spec["out_channels"])
    assert out.dtype == hidden_states.dtype
    assert out.is_contiguous()
    assert torch.isfinite(out).all()

    cos, rel_l2, p999, _ = _distribution_metrics(out, ref)
    assert cos >= 0.99995, f"cosine similarity {cos:.6f} below 0.99995"
    assert rel_l2 <= 8e-3, f"relative L2 {rel_l2:.3e} above 8e-3"
    assert p999 <= 3e-2, f"p99.9 abs error {p999:.3e} above 3e-2"
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0)


@pytest.mark.parametrize(
    "grids",
    [
        ((1, 32, 32),),
        ((1, 48, 80),),
        ((1, 128, 128),),
        ((4, 16, 24),),
        ((1, 32, 32), (1, 48, 64), (2, 16, 16)),
    ],
    ids=[
        "min-image-32x32",
        "rect-48x80",
        "max-image-128x128",
        "video-4x16x24",
        "mixed-images-and-video",
    ],
)
def test_vit_patch_merger_bitwise_parity_with_hf_patch_merger(grids, certifying) -> None:  # noqa: F811
    """Output is bit-identical to HuggingFace ``HYV4VLVisionPatchMerger`` across single-image,
    rectangular, multi-frame video, and multi-item batches."""
    certifying(vit_patch_merger)
    spec = dict(
        grids=grids,
        in_channels=CKPT_IN_HIDDEN_SIZE,
        merge_channels=CKPT_MERGE_HIDDEN_SIZE,
        out_channels=CKPT_OUT_HIDDEN_SIZE,
        spatial_merge_size=CKPT_SPATIAL_MERGE_SIZE,
        eps=CKPT_RMS_NORM_EPS,
        use_norm=True,
        with_bias=True,
        dtype="bfloat16",
    )
    (
        hidden_states,
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        grids,
        norm_weight,
        eps,
    ) = _build_merger_inputs(spec, seed=1001 + len(grids))

    hf_merger = _HFHYV4VLVisionPatchMerger().to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        hf_merger.before_rms.weight.copy_(norm_weight)
        hf_merger.proj_conv.weight.copy_(proj_conv_weight)
        hf_merger.proj_conv.bias.copy_(proj_conv_bias)
        hf_merger.proj_out.weight.copy_(proj_out_weight)
        hf_merger.proj_out.bias.copy_(proj_out_bias)
        hf_merger.image_newline.copy_(image_newline)

    split_sizes = [t * h * w for t, h, w in grids]
    split_items = torch.split(hidden_states.unsqueeze(0), split_sizes, dim=1)
    hf_out = torch.cat(
        [hf_merger(item, size=(h, w)) for (_, h, w), item in zip(grids, split_items)],
        dim=1,
    ).squeeze(0)

    out = vit_patch_merger(
        hidden_states,
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        grids,
        norm_weight=norm_weight,
        rms_norm_eps=eps,
    )
    ref = vit_patch_merger.reference(
        hidden_states,
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        grids,
        norm_weight=norm_weight,
        rms_norm_eps=eps,
    )

    assert torch.equal(out.view(torch.int16), hf_out.contiguous().view(torch.int16))
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0)


def test_vit_patch_merger_wrong_variant_negative_controls(certifying) -> None:  # noqa: F811
    """Negative controls prove our comparison band cleanly separates wrong implementations."""
    certifying(vit_patch_merger)
    spec = dict(
        grids=((1, 24, 40),),
        in_channels=CKPT_IN_HIDDEN_SIZE,
        merge_channels=CKPT_MERGE_HIDDEN_SIZE,
        out_channels=CKPT_OUT_HIDDEN_SIZE,
        spatial_merge_size=CKPT_SPATIAL_MERGE_SIZE,
        eps=CKPT_RMS_NORM_EPS,
        use_norm=True,
        with_bias=True,
        dtype="bfloat16",
    )
    (
        hidden_states,
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        grids,
        norm_weight,
        eps,
    ) = _build_merger_inputs(spec, seed=2026)

    hidden_scaled = (hidden_states.float() * 5.0).to(torch.bfloat16)
    out = vit_patch_merger(
        hidden_scaled,
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        grids,
        norm_weight=norm_weight,
        rms_norm_eps=eps,
    )
    ref = vit_patch_merger.reference(
        hidden_scaled,
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        grids,
        norm_weight=norm_weight,
        rms_norm_eps=eps,
    )
    _, good_rel_l2, _, _ = _distribution_metrics(out, ref)
    assert good_rel_l2 <= 8e-3

    no_norm_out = vit_patch_merger(
        hidden_scaled,
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        grids,
        norm_weight=None,
        rms_norm_eps=eps,
    )
    _, no_norm_rel_l2, _, _ = _distribution_metrics(no_norm_out, ref)
    assert no_norm_rel_l2 > 1.0, f"expected omitted norm rel_l2 > 1.0, got {no_norm_rel_l2:.3e}"

    swapped_out = vit_patch_merger(
        hidden_scaled,
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        ((1, 40, 24),),
        norm_weight=norm_weight,
        rms_norm_eps=eps,
    )
    assert swapped_out.shape[0] != out.shape[0]

    bad_w = proj_conv_weight.transpose(2, 3).contiguous()
    bad_kernel_out = vit_patch_merger(
        hidden_scaled,
        bad_w,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        grids,
        norm_weight=norm_weight,
        rms_norm_eps=eps,
    )
    _, bad_kernel_rel_l2, _, _ = _distribution_metrics(bad_kernel_out, ref)
    assert bad_kernel_rel_l2 > 0.5, (
        f"expected transposed 2x2 kernel rel_l2 > 0.5, got {bad_kernel_rel_l2:.3e}"
    )

    x_probe = torch.linspace(-3.0, 3.0, 4608, device="cuda", dtype=torch.float32)
    gelu_exact = F.gelu(x_probe, approximate="none")
    gelu_tanh = F.gelu(x_probe, approximate="tanh")
    gelu_diff = (gelu_exact - gelu_tanh).abs().max().item()
    assert gelu_diff > 4e-4, f"expected exact vs tanh GELU gap > 4e-4, got {gelu_diff:.3e}"


def test_vit_patch_merger_image_newline_positions_and_spatial_isolation(
    certifying,  # noqa: F811
) -> None:
    """Verify exact ``image_newline`` placement at the end of every merged row in every frame
    and confirm zero cross-image / cross-frame leakage."""
    certifying(vit_patch_merger)
    grids = ((1, 6, 8), (2, 4, 6))
    spec = dict(
        grids=grids,
        in_channels=CKPT_IN_HIDDEN_SIZE,
        merge_channels=CKPT_MERGE_HIDDEN_SIZE,
        out_channels=CKPT_OUT_HIDDEN_SIZE,
        spatial_merge_size=CKPT_SPATIAL_MERGE_SIZE,
        eps=CKPT_RMS_NORM_EPS,
        use_norm=True,
        with_bias=True,
        dtype="bfloat16",
    )
    (
        hidden_states,
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        grids,
        norm_weight,
        eps,
    ) = _build_merger_inputs(spec, seed=3030)

    out = vit_patch_merger(
        hidden_states,
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        grids,
        norm_weight=norm_weight,
        rms_norm_eps=eps,
    )
    ref = vit_patch_merger.reference(
        hidden_states,
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        grids,
        norm_weight=norm_weight,
        rms_norm_eps=eps,
    )
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0)

    offset = 0
    for t, h, w in grids:
        mh, mw = h // 2, w // 2
        item_len = t * mh * (mw + 1)
        block = out[offset : offset + item_len].reshape(t, mh, mw + 1, CKPT_OUT_HIDDEN_SIZE)
        for frame in range(t):
            for row in range(mh):
                assert torch.equal(
                    block[frame, row, mw].view(torch.int16),
                    image_newline.view(torch.int16),
                )
        offset += item_len
    assert offset == out.shape[0]

    p0 = 1 * 6 * 8
    out_0 = vit_patch_merger(
        hidden_states[:p0],
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        ((1, 6, 8),),
        norm_weight=norm_weight,
        rms_norm_eps=eps,
    )
    out_1 = vit_patch_merger(
        hidden_states[p0:],
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        ((2, 4, 6),),
        norm_weight=norm_weight,
        rms_norm_eps=eps,
    )
    assert torch.equal(out[: out_0.shape[0]].view(torch.int16), out_0.view(torch.int16))
    assert torch.equal(out[out_0.shape[0] :].view(torch.int16), out_1.view(torch.int16))


def test_vit_patch_merger_is_valid_guards_measured_silent_failures() -> None:
    """Demonstrate each silent wrong answer unguarded, then verify ``validating(vit_patch_merger)`` rejects it."""
    spec = dict(
        grids=((1, 4, 4),),
        in_channels=CKPT_IN_HIDDEN_SIZE,
        merge_channels=CKPT_MERGE_HIDDEN_SIZE,
        out_channels=CKPT_OUT_HIDDEN_SIZE,
        spatial_merge_size=CKPT_SPATIAL_MERGE_SIZE,
        eps=CKPT_RMS_NORM_EPS,
        use_norm=True,
        with_bias=True,
        dtype="bfloat16",
    )
    (
        hidden_states,
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        grids,
        norm_weight,
        eps,
    ) = _build_merger_inputs(spec, seed=4040)

    odd_hidden = torch.randn(1 * 5 * 4, CKPT_IN_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)
    silent_odd = vit_patch_merger(
        odd_hidden,
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        ((1, 5, 4),),
        norm_weight=norm_weight,
        rms_norm_eps=eps,
    )
    assert silent_odd.shape == (2 * 3, CKPT_OUT_HIDDEN_SIZE), "expected silent drop of row 5"
    with (
        validating(vit_patch_merger),
        pytest.raises(ValueError, match="divisible by spatial_merge_size"),
    ):
        vit_patch_merger(
            odd_hidden,
            proj_conv_weight,
            proj_conv_bias,
            proj_out_weight,
            proj_out_bias,
            image_newline,
            ((1, 5, 4),),
            norm_weight=norm_weight,
            rms_norm_eps=eps,
        )

    silent_3d = vit_patch_merger(
        hidden_states.unsqueeze(0),
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        grids,
        norm_weight=norm_weight,
        rms_norm_eps=eps,
    )
    assert silent_3d.ndim == 2
    with validating(vit_patch_merger), pytest.raises(ValueError, match="hidden_states must be 2D"):
        vit_patch_merger(
            hidden_states.unsqueeze(0),
            proj_conv_weight,
            proj_conv_bias,
            proj_out_weight,
            proj_out_bias,
            image_newline,
            grids,
            norm_weight=norm_weight,
            rms_norm_eps=eps,
        )

    bad_proj_out = (
        torch.randn(
            CKPT_OUT_HIDDEN_SIZE,
            CKPT_MERGE_HIDDEN_SIZE,
            2,
            2,
            device="cuda",
            dtype=torch.bfloat16,
        )
        * 0.02
    )
    silent_shrink = vit_patch_merger(
        hidden_states,
        proj_conv_weight,
        proj_conv_bias,
        bad_proj_out,
        proj_out_bias,
        image_newline,
        grids,
        norm_weight=norm_weight,
        rms_norm_eps=eps,
    )
    assert silent_shrink.shape == (1 * 2, CKPT_OUT_HIDDEN_SIZE), "expected silent spatial shrink"
    with validating(vit_patch_merger), pytest.raises(ValueError, match="1x1 conv"):
        vit_patch_merger(
            hidden_states,
            proj_conv_weight,
            proj_conv_bias,
            bad_proj_out,
            proj_out_bias,
            image_newline,
            grids,
            norm_weight=norm_weight,
            rms_norm_eps=eps,
        )

    bad_proj_conv = proj_conv_weight[:, :, :, :1].contiguous()
    silent_nonsq = vit_patch_merger(
        hidden_states,
        bad_proj_conv,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        grids,
        norm_weight=norm_weight,
        rms_norm_eps=eps,
    )
    assert silent_nonsq.shape == (3 * 5, CKPT_OUT_HIDDEN_SIZE)
    with validating(vit_patch_merger), pytest.raises(ValueError, match="square kernel"):
        vit_patch_merger(
            hidden_states,
            bad_proj_conv,
            proj_conv_bias,
            proj_out_weight,
            proj_out_bias,
            image_newline,
            grids,
            norm_weight=norm_weight,
            rms_norm_eps=eps,
        )

    bad_nl = image_newline.reshape(2, CKPT_OUT_HIDDEN_SIZE // 2)
    silent_nl = vit_patch_merger(
        hidden_states,
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        bad_nl,
        grids,
        norm_weight=norm_weight,
        rms_norm_eps=eps,
    )
    assert silent_nl.shape == (2 * 3, CKPT_OUT_HIDDEN_SIZE)
    with validating(vit_patch_merger), pytest.raises(ValueError, match="image_newline must be 1D"):
        vit_patch_merger(
            hidden_states,
            proj_conv_weight,
            proj_conv_bias,
            proj_out_weight,
            proj_out_bias,
            bad_nl,
            grids,
            norm_weight=norm_weight,
            rms_norm_eps=eps,
        )

    bad_norm_w = torch.ones(1, device="cuda", dtype=torch.bfloat16)
    silent_nw = vit_patch_merger(
        hidden_states,
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        grids,
        norm_weight=bad_norm_w,
        rms_norm_eps=eps,
    )
    assert silent_nw.shape == (2 * 3, CKPT_OUT_HIDDEN_SIZE)
    with validating(vit_patch_merger), pytest.raises(ValueError, match="norm_weight must be 1D"):
        vit_patch_merger(
            hidden_states,
            proj_conv_weight,
            proj_conv_bias,
            proj_out_weight,
            proj_out_bias,
            image_newline,
            grids,
            norm_weight=bad_norm_w,
            rms_norm_eps=eps,
        )

    zero_hidden = torch.zeros_like(hidden_states)
    silent_nan = vit_patch_merger(
        zero_hidden,
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        grids,
        norm_weight=norm_weight,
        rms_norm_eps=-1e-5,
    )
    assert torch.isnan(silent_nan).any()
    with validating(vit_patch_merger), pytest.raises(ValueError, match="rms_norm_eps must be > 0"):
        vit_patch_merger(
            zero_hidden,
            proj_conv_weight,
            proj_conv_bias,
            proj_out_weight,
            proj_out_bias,
            image_newline,
            grids,
            norm_weight=norm_weight,
            rms_norm_eps=-1e-5,
        )


def test_vit_patch_merger_loud_torch_validation_errors() -> None:
    """Conditions PyTorch rejects loudly without needing ``is_valid``."""
    spec = dict(
        grids=((1, 4, 4),),
        in_channels=CKPT_IN_HIDDEN_SIZE,
        merge_channels=CKPT_MERGE_HIDDEN_SIZE,
        out_channels=CKPT_OUT_HIDDEN_SIZE,
        spatial_merge_size=CKPT_SPATIAL_MERGE_SIZE,
        eps=CKPT_RMS_NORM_EPS,
        use_norm=True,
        with_bias=True,
        dtype="bfloat16",
    )
    (
        hidden_states,
        proj_conv_weight,
        proj_conv_bias,
        proj_out_weight,
        proj_out_bias,
        image_newline,
        grids,
        norm_weight,
        eps,
    ) = _build_merger_inputs(spec, seed=5050)

    with pytest.raises(RuntimeError):
        vit_patch_merger(
            hidden_states[:12],
            proj_conv_weight,
            proj_conv_bias,
            proj_out_weight,
            proj_out_bias,
            image_newline,
            grids,
            norm_weight=norm_weight,
            rms_norm_eps=eps,
        )
    with pytest.raises(RuntimeError):
        vit_patch_merger(
            hidden_states,
            proj_conv_weight,
            proj_conv_bias,
            proj_out_weight,
            proj_out_bias,
            image_newline,
            ((1, 4, 4), (1, 2, 2)),
            norm_weight=norm_weight,
            rms_norm_eps=eps,
        )
    with pytest.raises(RuntimeError):
        vit_patch_merger(
            hidden_states[:, :512].contiguous(),
            proj_conv_weight,
            proj_conv_bias,
            proj_out_weight,
            proj_out_bias,
            image_newline,
            grids,
            norm_weight=None,
            rms_norm_eps=eps,
        )
    with pytest.raises(RuntimeError):
        vit_patch_merger(
            hidden_states.half(),
            proj_conv_weight,
            proj_conv_bias,
            proj_out_weight,
            proj_out_bias,
            image_newline,
            grids,
            norm_weight=None,
            rms_norm_eps=eps,
        )
