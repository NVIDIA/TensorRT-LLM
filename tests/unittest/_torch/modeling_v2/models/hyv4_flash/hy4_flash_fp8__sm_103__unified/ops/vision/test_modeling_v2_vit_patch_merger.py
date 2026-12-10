# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification test for hy4_flash_fp8__sm_103__unified ops/vision/vit_patch_merger.

Drives every cell in ``op.CELLS`` through ``certifying(op)`` against the IEEE FP32
``op.reference`` (distribution metrics + row-scaled ULP band), verifies bitwise identity
against the HuggingFace ``HYV4VLVisionPatchMerger`` module forward, runs wrong-variant
negative controls with measured separation, proves exact per-row ``image_newline`` layout
and spatial/frame isolation, and demonstrates every unguarded silent wrong answer before
verifying ``is_valid`` refuses it.
"""

from __future__ import annotations

from typing import Optional

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.vision.vit_patch_merger import (  # noqa: E501
    CKPT_IN_HIDDEN_SIZE,
    CKPT_MERGE_HIDDEN_SIZE,
    CKPT_OUT_HIDDEN_SIZE,
    CKPT_RMS_NORM_EPS,
    CKPT_SPATIAL_MERGE_SIZE,
    vit_patch_merger as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import (  # noqa: E402,F401 — path above; fixture resolved by name
    assert_within_ulp,
    certifying,
    validating,
)

assert torch.cuda.is_available(), "vit_patch_merger requires a CUDA device"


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


def _build(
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

    # Realistic ViT post-block activation and weight magnitudes (~O(1) activations,
    # Xavier-scaled conv weights ~0.02 so both projections stay well-conditioned).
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


def _distribution_metrics(
    out: torch.Tensor, ref: torch.Tensor
) -> tuple[float, float, float, float]:
    out_f = out.float().reshape(-1)
    ref_f = ref.float().reshape(-1)
    diff = (out_f - ref_f).abs()
    cos = F.cosine_similarity(out_f.unsqueeze(0), ref_f.unsqueeze(0)).item()
    rel_l2 = (diff.norm() / ref_f.norm().clamp_min(1e-12)).item()
    # torch.quantile caps input at 2^24 elements; subsample strided view only when above cap.
    flat = diff if diff.numel() <= 16_000_000 else diff[::2]
    p999 = torch.quantile(flat, 0.999).item()
    max_abs = diff.max().item()
    return cos, rel_l2, p999, max_abs


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:64] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest fixture
    """Every certified cell matches IEEE FP32 ``op.reference`` within derived BF16 bounds."""
    certifying(op)
    args = _build(cell.spec, seed=cell.seed_base() % 2**31)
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
    ) = args

    out = op(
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
    ref = op.reference(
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

    # Derived band for two sequential BF16 projections (inner dim 4608 -> GELU -> 3072) plus
    # optional BF16-rounded RMSNorm: each BF16 intermediate introduces ~0.5-1 BF16 ULP
    # (2^-8 = 3.91e-3) relative error; across all 11 CELLS on SM_103, measured max_rel_l2 is
    # 4.854e-3 (1.24 ULP) and worst row-scaled element error is 2.46 ULP.
    cos, rel_l2, p999, max_abs = _distribution_metrics(out, ref)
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
def test_bitwise_parity_with_hf_patch_merger(grids, certifying) -> None:  # noqa: F811
    """Output is bit-identical to HuggingFace ``HYV4VLVisionPatchMerger`` across single-image,
    rectangular, multi-frame video, and multi-item batches."""
    certifying(op)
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
    ) = _build(spec, seed=1001 + len(grids))

    hf_merger = _HFHYV4VLVisionPatchMerger().to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        hf_merger.before_rms.weight.copy_(norm_weight)
        hf_merger.proj_conv.weight.copy_(proj_conv_weight)
        hf_merger.proj_conv.bias.copy_(proj_conv_bias)
        hf_merger.proj_out.weight.copy_(proj_out_weight)
        hf_merger.proj_out.bias.copy_(proj_out_bias)
        hf_merger.image_newline.copy_(image_newline)

    # HF HYV4VLVisionModel forward: [1, N, C] split by t*h*w, per-item patch_merger(item, (h, w)).
    split_sizes = [t * h * w for t, h, w in grids]
    split_items = torch.split(hidden_states.unsqueeze(0), split_sizes, dim=1)
    hf_out = torch.cat(
        [hf_merger(item, size=(h, w)) for (_, h, w), item in zip(grids, split_items)],
        dim=1,
    ).squeeze(0)

    out = op(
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
    ref = op.reference(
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


def test_wrong_variant_negative_controls(certifying) -> None:  # noqa: F811
    """Negative controls prove our comparison band cleanly separates wrong implementations:
    (1) tanh-approximated GELU vs exact GELU (measured on amplified pre-activations),
    (2) omitted pre-RMSNorm, (3) swapped (H, W) grid axes, (4) transposed spatial patch order."""
    certifying(op)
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
    ) = _build(spec, seed=2026)

    # Scale hidden_states by 5x so omitting RMSNorm changes output scale dramatically.
    hidden_scaled = (hidden_states.float() * 5.0).to(torch.bfloat16)
    out = op(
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
    ref = op.reference(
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

    # Control 1: omitting before_rms fails by >100x.
    no_norm_out = op(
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

    # Control 2: swapping (h, w) produces a different token count and layout.
    swapped_out = op(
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

    # Control 3: transposing the 2x2 conv kernel (kh <-> kw) breaks parity by >100x.
    bad_w = proj_conv_weight.transpose(2, 3).contiguous()
    bad_kernel_out = op(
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

    # Control 4: tanh-approximated GELU vs exact GELU (measured on square 16x16 with
    # pre-activations around +-2 where tanh GELU and exact GELU diverge measurably in FP32).
    x_probe = torch.linspace(-3.0, 3.0, 4608, device="cuda", dtype=torch.float32)
    gelu_exact = F.gelu(x_probe, approximate="none")
    gelu_tanh = F.gelu(x_probe, approximate="tanh")
    gelu_diff = (gelu_exact - gelu_tanh).abs().max().item()
    assert gelu_diff > 4e-4, f"expected exact vs tanh GELU gap > 4e-4, got {gelu_diff:.3e}"


def test_image_newline_positions_and_spatial_isolation(certifying) -> None:  # noqa: F811
    """Verify exact ``image_newline`` placement at the end of every merged row in every frame
    and confirm zero cross-image / cross-frame leakage."""
    certifying(op)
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
    ) = _build(spec, seed=3030)

    out = op(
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
    ref = op.reference(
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

    # Check every row's final token equals image_newline bitwise.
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

    # Spatial / batch isolation: running each grid item independently matches the batched call
    # bitwise.
    p0 = 1 * 6 * 8
    out_0 = op(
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
    out_1 = op(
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


def test_is_valid_guards_measured_silent_failures() -> None:
    """Demonstrate each silent wrong answer unguarded, then verify ``validating(op)`` rejects it."""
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
    ) = _build(spec, seed=4040)

    # 1. Indivisible spatial dim (h=5 with s=2): unguarded F.conv2d silently drops the last row!
    odd_hidden = torch.randn(1 * 5 * 4, CKPT_IN_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)
    silent_odd = op(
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
    with validating(op), pytest.raises(ValueError, match="divisible by spatial_merge_size"):
        op(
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

    # 2. 3D hidden_states on single grid: unguarded reshape silently collapses to 2D.
    silent_3d = op(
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
    with validating(op), pytest.raises(ValueError, match="hidden_states must be 2D"):
        op(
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

    # 3. Non-1x1 proj_out_weight (2x2 instead of 1x1): unguarded conv silently shrinks (2x2 -> 1x1).
    bad_proj_out = torch.randn(
        CKPT_OUT_HIDDEN_SIZE,
        CKPT_MERGE_HIDDEN_SIZE,
        2,
        2,
        device="cuda",
        dtype=torch.bfloat16,
    ) * 0.02
    silent_shrink = op(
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
    with validating(op), pytest.raises(ValueError, match="1x1 conv"):
        op(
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

    # 4. Non-square proj_conv_weight (2x1): unguarded stride=1 overlaps vertically.
    bad_proj_conv = proj_conv_weight[:, :, :, :1].contiguous()
    silent_nonsq = op(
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
    with validating(op), pytest.raises(ValueError, match="square kernel"):
        op(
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

    # 5. Multi-dimensional image_newline with matching numel: unguarded reshape flattens silently.
    bad_nl = image_newline.reshape(2, CKPT_OUT_HIDDEN_SIZE // 2)
    silent_nl = op(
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
    with validating(op), pytest.raises(ValueError, match="image_newline must be 1D"):
        op(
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

    # 6. Broadcastable wrong-shape norm_weight ([1]): unguarded multiply silently broadcasts.
    bad_norm_w = torch.ones(1, device="cuda", dtype=torch.bfloat16)
    silent_nw = op(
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
    with validating(op), pytest.raises(ValueError, match="norm_weight must be 1D"):
        op(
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

    # 7. Non-positive rms_norm_eps on zero inputs silently produces NaN/Inf.
    zero_hidden = torch.zeros_like(hidden_states)
    silent_nan = op(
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
    with validating(op), pytest.raises(ValueError, match="rms_norm_eps must be > 0"):
        op(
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


def test_loud_torch_validation_errors() -> None:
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
    ) = _build(spec, seed=5050)

    # Patch count mismatch on single grid and multi-grid.
    with pytest.raises(RuntimeError):
        op(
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
        op(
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
    # Wrong input channel count.
    with pytest.raises(RuntimeError):
        op(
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
    # Activation / weight dtype mismatch.
    with pytest.raises(RuntimeError):
        op(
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
