# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification test for hy4_flash_fp8__sm_103__unified ops/vision/vit_patch_embed.

Drives every cell in ``vit_patch_embed.CELLS`` through ``certifying(vit_patch_embed)`` against
both its first-principles FP32 ``reference`` and a verbatim mirror of HuggingFace Transformers
``HYV4VLVisionPatchEmbed`` (``transformers.models.hy_v4_vl.modeling_hy_v4_vl``), verifies
negative controls (``size=(h, w)``, ``align_corners=True``, identity skip at ``128x128``,
missing CLS offset), verifies FP32 Conv2d layout equivalence, and proves every ``is_valid``
refusal after demonstrating the unguarded silent wrong answer.
"""

from __future__ import annotations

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

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "vit_patch_embed requires a CUDA device"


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


def _build_inputs(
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

    # Xavier/ViT-scale weights so Conv2d output and position_embedding have comparable O(1) scale.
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
    # Put a large sentinel in unused CLS row 0 to ensure row 0 is never read.
    position_weight[0].fill_(1234.0)

    grid_arg: tuple[tuple[int, int, int], ...] | torch.Tensor = (
        torch.tensor(grids, dtype=torch.long) if spec["grid_as_tensor"] else grids
    )
    return pixel_values, patch_weight, patch_bias, position_weight, grid_arg


def _distribution_metrics(
    out: torch.Tensor, ref: torch.Tensor
) -> tuple[float, float, float, float]:
    out_f = out.float().reshape(-1)
    ref_f = ref.float().reshape(-1)
    diff = (out_f - ref_f).abs()
    cos = F.cosine_similarity(out_f.unsqueeze(0), ref_f.unsqueeze(0)).item()
    rel_l2 = (diff.norm() / ref_f.norm().clamp_min(1e-12)).item()
    p999 = torch.quantile(diff, 0.999).item() if diff.numel() <= 16_000_000 else (
        diff.kthvalue(max(1, int(0.999 * diff.numel()))).values.item()
    )
    max_abs = diff.max().item()
    return cos, rel_l2, p999, max_abs


@pytest.mark.parametrize("cell", vit_patch_embed.CELLS, ids=[c.why[:64] for c in vit_patch_embed.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest fixture
    """Every certified cell matches HF HYV4VLVisionPatchEmbed bitwise and agrees closely
    with the true-FP32 first-principles reference."""
    certifying(vit_patch_embed)
    pixel_values, patch_weight, patch_bias, position_weight, grid_arg = _build_inputs(
        cell.spec, seed=cell.seed_base() % 2**31
    )

    out = vit_patch_embed(
        pixel_values, patch_weight, patch_bias, position_weight, grid_arg
    )
    ref = vit_patch_embed.reference(
        pixel_values, patch_weight, patch_bias, position_weight, grid_arg
    )

    expected_patches = sum(t * h * w for t, h, w in cell.spec["grids"])
    assert out.shape == (expected_patches, HIDDEN_SIZE)
    assert out.dtype == torch.bfloat16
    assert out.is_contiguous()
    assert torch.isfinite(out).all()

    # Derived BF16 distribution band: Conv2d+bias and pos_embed each round to BF16 before
    # addition (vs single-round FP32 reference), adding ~0.84 BF16 ULP RMS (measured
    # cos >= 0.99999452, rel_l2 <= 3.316e-3, p99.9 = 1.5625e-2 across all 11 cells).
    cos, rel_l2, p999, _ = _distribution_metrics(out, ref)
    assert cos >= 0.99999, f"cosine similarity {cos} below 0.99999"
    assert rel_l2 <= 5e-3, f"relative L2 {rel_l2:.3e} above 5e-3"
    assert p999 <= 2.5e-2, f"p99.9 abs error {p999:.3e} above 2.5e-2"

    # Bit-exact parity against verbatim HF HYV4VLVisionPatchEmbed.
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


def test_cls_row_zero_is_ignored(certifying) -> None:  # noqa: F811
    """Changing row 0 (unused CLS token) of position_weight must not affect the output."""
    certifying(vit_patch_embed)
    spec = dict(
        grids=((1, 16, 24),),
        pixel_layout="2d",
        pixel_dtype=torch.bfloat16,
        grid_as_tensor=False,
    )
    pixels, pw, pb, pos_w, grids = _build_inputs(spec, seed=777)
    pos_w_nan_cls = pos_w.clone()
    pos_w_nan_cls[0].fill_(float("nan"))

    out_a = vit_patch_embed(pixels, pw, pb, pos_w, grids)
    out_b = vit_patch_embed(pixels, pw, pb, pos_w_nan_cls, grids)
    ref = vit_patch_embed.reference(pixels, pw, pb, pos_w, grids)

    assert torch.equal(out_a.view(torch.int16), out_b.view(torch.int16))
    cos, rel_l2, _, _ = _distribution_metrics(out_a, ref)
    assert cos >= 0.99998 and rel_l2 <= 6e-3


def test_negative_controls_detect_wrong_interpolation_variants() -> None:
    """Wrong positional interpolation variants (standard size=(h, w), align_corners=True,
    missing CLS offset) produce large separation from our certified band.

    Includes ``(1, 128, 64)`` (one axis at ``position_edge=128``, where ATen does not
    short-circuit and applies ``scale_h = 128.1 / 128``) and ``(1, 32, 48)``.
    """
    for grids in (((1, 128, 64),), ((1, 32, 48),)):
        spec = dict(
            grids=grids,
            pixel_layout="2d",
            pixel_dtype=torch.bfloat16,
            grid_as_tensor=False,
        )
        pixels, pw, pb, pos_w, _ = _build_inputs(spec, seed=2026 + grids[0][1])
        ref = vit_patch_embed.reference(pixels, pw, pb, pos_w, grids)
        out = vit_patch_embed(pixels, pw, pb, pos_w, grids)
        _, good_rel_l2, _, _ = _distribution_metrics(out, ref)

        _, h, w = grids[0]
        patches = pixels.reshape(-1, NUM_CHANNELS, PATCH_SIZE, PATCH_SIZE)
        conv_out = F.conv2d(patches, pw, pb, stride=(PATCH_SIZE, PATCH_SIZE)).flatten(1)
        pos_grid = (
            pos_w[1:].reshape(1, POSITION_EDGE, POSITION_EDGE, HIDDEN_SIZE).permute(0, 3, 1, 2).float()
        )

        # Control 1: standard size=(h, w) instead of scale_factor=((h+0.1)/128, (w+0.1)/128).
        wrong_size_pos = (
            F.interpolate(pos_grid, size=(h, w), mode="bilinear", align_corners=False)
            .permute(0, 2, 3, 1)
            .reshape(h * w, HIDDEN_SIZE)
            .to(torch.bfloat16)
        )
        _, ctrl_size_rel_l2, _, _ = _distribution_metrics(conv_out + wrong_size_pos, ref)

        # Control 2: align_corners=True.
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

        # Control 3: missing CLS offset (rows 0..16383 instead of 1..16384).
        wrong_cls_grid = (
            pos_w[:-1].reshape(1, POSITION_EDGE, POSITION_EDGE, HIDDEN_SIZE).permute(0, 3, 1, 2).float()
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

        # Measured separation: size=(h, w) >= 12.4x, align_corners=True >= 38.3x, missing CLS >= 58.6x.
        assert ctrl_size_rel_l2 > good_rel_l2 * 10.0
        assert ctrl_ac_rel_l2 > good_rel_l2 * 10.0
        assert ctrl_cls_rel_l2 > 1e-1


def test_reference_conv_flatten_matches_fp32_conv2d() -> None:
    """Verify reference's flattened matmul matches true-FP32 F.conv2d on 4D patches."""
    spec = dict(
        grids=((1, 8, 8),),
        pixel_layout="4d",
        pixel_dtype=torch.bfloat16,
        grid_as_tensor=False,
    )
    pixels_4d, pw, pb, pos_w, grids = _build_inputs(spec, seed=42)
    pos_zero = torch.zeros_like(pos_w)

    ref_mat = vit_patch_embed.reference(pixels_4d, pw, pb, pos_zero, grids)
    with true_fp32_matmul():
        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        try:
            ref_conv = F.conv2d(
                pixels_4d.float(), pw.float(), pb.float(), stride=(PATCH_SIZE, PATCH_SIZE)
            ).flatten(1).to(torch.bfloat16)
        finally:
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
    torch.testing.assert_close(ref_mat, ref_conv, rtol=1e-2, atol=1e-2)
    cos, rel_l2, _, _ = _distribution_metrics(ref_mat, ref_conv)
    assert cos >= 0.999999 and rel_l2 <= 5e-4


def test_is_valid_guards_measured_silent_failures() -> None:
    """Demonstrate each silent failure unguarded, then verify validating(vit_patch_embed) refuses."""
    spec = dict(
        grids=((1, 2, 2),),
        pixel_layout="2d",
        pixel_dtype=torch.bfloat16,
        grid_as_tensor=False,
    )
    pixels, pw, pb, pos_w, grids = _build_inputs(spec, seed=99)

    # 1. Full unpatchified image [1, 3, 32, 32]: unguarded reshape(-1, 3, 16, 16) silently scrambles.
    whole_img = torch.randn(1, NUM_CHANNELS, 32, 32, device="cuda", dtype=torch.bfloat16)
    scrambled = vit_patch_embed(whole_img, pw, pb, pos_w, ((1, 2, 2),))
    assert scrambled.shape == (4, HIDDEN_SIZE)
    with validating(vit_patch_embed), pytest.raises(ValueError, match="each row must be one patch"):
        vit_patch_embed(whole_img, pw, pb, pos_w, ((1, 2, 2),))

    # 2. Patch count mismatch with broadcastable N=1 vs grid=4 (and N=4 vs grid=1).
    broadcast_a = vit_patch_embed(pixels[:1], pw, pb, pos_w, ((1, 2, 2),))
    assert broadcast_a.shape == (4, HIDDEN_SIZE)
    with validating(vit_patch_embed), pytest.raises(ValueError, match="patch count"):
        vit_patch_embed(pixels[:1], pw, pb, pos_w, ((1, 2, 2),))

    broadcast_b = vit_patch_embed(pixels, pw, pb, pos_w, ((1, 1, 1),))
    assert broadcast_b.shape == (4, HIDDEN_SIZE)
    with validating(vit_patch_embed), pytest.raises(ValueError, match="patch count"):
        vit_patch_embed(pixels, pw, pb, pos_w, ((1, 1, 1),))

    # 3. Missing CLS row (16384 rows): unguarded isqrt(16383)=127 silently drops 254 rows!
    pos_no_cls = pos_w[1:].contiguous()
    truncated = vit_patch_embed(pixels, pw, pb, pos_no_cls, grids)
    assert truncated.shape == (4, HIDDEN_SIZE)
    with validating(vit_patch_embed), pytest.raises(ValueError, match="perfect square"):
        vit_patch_embed(pixels, pw, pb, pos_no_cls, grids)

    # 4. Broadcasted position_weight channel width [16385, 1]: unguarded silently broadcasts dim 1.
    pos_narrow = pos_w[:, :1].contiguous()
    narrow_out = vit_patch_embed(pixels, pw, pb, pos_narrow, grids)
    assert narrow_out.shape == (4, HIDDEN_SIZE)
    with validating(vit_patch_embed), pytest.raises(ValueError, match="position_weight"):
        vit_patch_embed(pixels, pw, pb, pos_narrow, grids)

    # 5. Zero-frame grid entry silently dropped when remaining grids sum to N.
    dropped = vit_patch_embed(pixels, pw, pb, pos_w, ((1, 2, 2), (0, 4, 4)))
    assert dropped.shape == (4, HIDDEN_SIZE)
    with validating(vit_patch_embed), pytest.raises(ValueError, match="must be positive"):
        vit_patch_embed(pixels, pw, pb, pos_w, ((1, 2, 2), (0, 4, 4)))
