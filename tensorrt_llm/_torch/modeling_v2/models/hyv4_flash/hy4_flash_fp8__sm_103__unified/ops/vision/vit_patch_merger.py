# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Target-local ViT RMSNorm/MLP 2x2 spatial patch merger for Hy4-Flash.

Implements the ``rmsnorm_mlp_adapter`` projector (``vit.perceive.*``) of HuggingFace
``HYV4VLVisionPatchMerger`` (``transformers.models.hy_v4_vl.modeling_hy_v4_vl``):
optional pre-RMSNorm (``before_rms``, width 1152, ``eps=1e-5``), 2x2 stride-2 spatial-merge
``Conv2d`` (``1152 -> 4608``), exact ``GELU`` (``approximate="none"``), 1x1 projection
``Conv2d`` (``4608 -> 3072``), and per-row ``image_newline`` token insertion along the
width axis.

Tier 4 macro entry composed from native PyTorch ops (``torch.rsqrt``,
``torch.nn.functional.conv2d``, ``torch.nn.functional.gelu``, ``torch.cat``). Searched
``torch.ops.trtllm``, the ModelingV2 catalog, other ``modeling_v2/models/`` targets,
FlashInfer, and SGLang (``hunyuan_v4_vl.py``): no single fused kernel combines 2x2 strided
spatial-merge Conv2d, exact GELU, 1x1 projection Conv2d, and per-row ``image_newline``
insertion; SGLang itself runs the same ``nn.Conv2d`` + ``nn.GELU`` + ``nn.Conv2d`` +
``torch.cat`` composition. Eager-only vision prefill runs at < 0.6 ms for a full 2048x2048
(128x128 patch) image on SM_103.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

#: Hy4-Flash checkpoint vision projector geometry (`vit.perceive.*`).
CKPT_IN_HIDDEN_SIZE = 1152
CKPT_SPATIAL_MERGE_SIZE = 2
CKPT_MERGE_HIDDEN_SIZE = CKPT_IN_HIDDEN_SIZE * CKPT_SPATIAL_MERGE_SIZE**2  # 4608
CKPT_OUT_HIDDEN_SIZE = 3072
CKPT_RMS_NORM_EPS = 1e-5


def _cell(
    grids: Tuple[Tuple[int, int, int], ...],
    why: str,
    *,
    use_norm: bool = True,
    with_bias: bool = True,
) -> Cell:
    return Cell(
        why=why,
        spec=dict(
            grids=grids,
            in_channels=CKPT_IN_HIDDEN_SIZE,
            merge_channels=CKPT_MERGE_HIDDEN_SIZE,
            out_channels=CKPT_OUT_HIDDEN_SIZE,
            spatial_merge_size=CKPT_SPATIAL_MERGE_SIZE,
            eps=CKPT_RMS_NORM_EPS,
            use_norm=use_norm,
            with_bias=with_bias,
            dtype="bfloat16",
        ),
    )


class VitPatchMerger(OpWrapper):
    """Hy4-Flash ViT RMSNorm/MLP 2x2 spatial patch merger with per-row ``image_newline``.

    Transforms packed ViT patch features ``hidden_states`` of shape ``[N, C_in]`` (where
    ``N = sum(t * h * w for t, h, w in grids)``) into packed merged visual tokens of shape
    ``[M, C_out]`` where ``M = sum(t * (h // s) * (w // s + 1) for t, h, w in grids)`` and
    ``s = spatial_merge_size`` (2 for Hy4-Flash):

    1. Optional pre-RMSNorm when ``norm_weight`` is provided:
       ``norm_weight * (x.float() * rsqrt(mean(x.float()^2) + rms_norm_eps)).to(dtype)``,
       matching ``HYV4VLRMSNorm``. Callers that run ``catalog/norm/flashinfer_rmsnorm``
       separately pass ``norm_weight=None``.
    2. For each grid ``(t, h, w)``, reshape its ``t * h * w`` patch rows to
       ``[t, h, w, C_in]`` and permute to channels-last NCHW view ``[t, C_in, h, w]`` so
       each video frame is merged independently.
    3. 2x2 stride-2 spatial-merge ``F.conv2d`` (``1152 -> 4608``), exact ``F.gelu``
       (``approximate="none"``), and 1x1 projection ``F.conv2d`` (``4608 -> 3072``).
    4. Append ``image_newline`` (``[C_out]``) along the width axis (``dim=-1``) after each
       of the ``h // s`` merged rows of every frame, giving ``[t, C_out, h // s, w // s + 1]``,
       then pack frame-major / row-major to contiguous ``[t * (h // s) * (w // s + 1), C_out]``.
    5. Concatenate all grid outputs along ``dim=0``.
    """

    ARCHS: frozenset[Arch] = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        _cell(
            ((1, 2, 2),),
            "smallest legal 2x2 patch grid (4 patches -> 1x2=2 tokens)",
        ),
        _cell(
            ((1, 32, 32),),
            "min_image_size 512x512 (32x32=1024 patches -> 16x17=272 tokens) with before_rms",
        ),
        _cell(
            ((1, 64, 64),),
            "medium 1024x1024 image (64x64=4096 patches -> 32x33=1056 tokens) with before_rms",
        ),
        _cell(
            ((1, 64, 64),),
            "medium 1024x1024 image pre-normed (norm_weight=None, external flashinfer_rmsnorm path)",
            use_norm=False,
        ),
        _cell(
            ((1, 48, 80),),
            "non-square 768x1280 image (48x80=3840 patches -> 24x41=984 tokens, catches H/W swap)",
        ),
        _cell(
            ((1, 128, 128),),
            "max_image_size 2048x2048 (max_vit_seq_len=16384 patches -> 64x65=4160 tokens)",
        ),
        _cell(
            ((1, 32, 32), (1, 48, 64), (1, 2, 4)),
            "multi-image heterogeneous batch (3 images, 4104 patches -> 1067 tokens)",
        ),
        _cell(
            ((8, 16, 16),),
            "video_min_image_size 8x256x256 (8 frames x 16x16=2048 patches -> 576 tokens)",
        ),
        _cell(
            ((4, 48, 48),),
            "video_max_image_size 4x768x768 (4 frames x 48x48=9216 patches -> 2400 tokens)",
        ),
        _cell(
            ((1, 32, 48), (3, 16, 24)),
            "mixed image + video batch pre-normed (norm_weight=None, 2688 patches -> 712 tokens)",
            use_norm=False,
        ),
        _cell(
            ((1, 128, 128), (1, 128, 128)),
            "envelope max 32768 patches/call (two 2048x2048 images -> 8320 tokens)",
        ),
    )

    note = """
    Source: tier-4 macro entry composed from native PyTorch ops
    (torch.rsqrt, torch.nn.functional.conv2d, torch.nn.functional.gelu,
    torch.cat). Searched torch.ops.trtllm, the ModelingV2 catalog, other
    modeling_v2/models/ targets, FlashInfer, and SGLang (hunyuan_v4_vl.py); no
    single fused kernel combines Hy4-Flash's 2x2 strided spatial-merge Conv2d,
    exact GELU, 1x1 projection Conv2d, and per-row image_newline token
    insertion. Eager-only vision prefill runs at ~0.52 ms for a full 2048x2048
    (128x128 patch) image on SM_103 (NVIDIA GB300).

    Numerics (SM_103): across all 11 CELLS against the IEEE FP32 reference
    (true_fp32_matmul, no TF32/cuDNN), min_cos=0.99998820,
    max_rel_l2=4.854e-03, max_p999=1.953e-02, max_abs=4.688e-02,
    max_elem_ulp=2.46 BF16 ULP, max_rms_ulp=1.24 BF16 ULP. Bit-identical
    (torch.equal on int16 bits) to HuggingFace HYV4VLVisionPatchMerger across
    single-image, rectangular, multi-frame video, and multi-item batches
    (including real Hy4-Flash checkpoint vit.perceive.* weights: bitwise
    identical to HF and cos=0.99999231, rel_l2=3.941e-03 vs IEEE FP32).

    Preconditions and guards: PyTorch rejects patch-count mismatches, channel
    mismatches, empty grids, and weight/activation dtype mismatches loudly with
    RuntimeError. is_valid guards seven measured silent wrong answers:
    non-2D hidden_states (3D silently collapses on a single grid), non-square
    proj_conv_weight, non-1x1 proj_out_weight (silently shrinks spatial dims),
    non-1D image_newline (silently flattens), non-1D/wrong-width norm_weight
    (silently broadcasts), non-positive rms_norm_eps (NaN on zero rows), and
    grid spatial dims (h, w) not divisible by spatial_merge_size (F.conv2d
    silently drops trailing patch rows/columns).

    Hard limits: all shape/split indices use exact Python/int64 integers (no
    FP32 index path). 2^31-element int32 indexing ceilings sit at 1,864,135
    input patches (width 1152) and 699,050 output tokens (width 3072); the
    Hy4-Flash vision envelope (max_vit_seq_len=16,384 patches/image, up to
    32,768 patches/call) is < 2% of that ceiling (~72 MiB input, ~49 MiB
    output in BF16).

    Uncertified: architectures other than sm_103; dtypes other than bfloat16
    (fp32 follows cuDNN TF32 by default); channel widths other than
    (1152, 4608, 3072); spatial_merge_size other than 2; bias=None
    projections (checkpoint vit.perceive.proj.{0,2} both carry BF16 biases);
    rms_norm_eps other than 1e-5; calls above 32,768 patches; CUDA-graph
    capture (Hy4-Flash vision tower is eager-only).
    """

    def __call__(
        self,
        hidden_states: torch.Tensor,
        proj_conv_weight: torch.Tensor,
        proj_conv_bias: Optional[torch.Tensor],
        proj_out_weight: torch.Tensor,
        proj_out_bias: Optional[torch.Tensor],
        image_newline: torch.Tensor,
        grids: Sequence[Tuple[int, int, int]],
        norm_weight: Optional[torch.Tensor] = None,
        rms_norm_eps: float = CKPT_RMS_NORM_EPS,
    ) -> torch.Tensor:
        dtype = hidden_states.dtype
        if norm_weight is not None:
            x_fp32 = hidden_states.to(torch.float32)
            variance = x_fp32.pow(2).mean(-1, keepdim=True)
            hidden_states = norm_weight * (x_fp32 * torch.rsqrt(variance + rms_norm_eps)).to(dtype)

        in_channels = hidden_states.shape[-1]
        out_channels = proj_out_weight.shape[0]
        merge_size = proj_conv_weight.shape[-1]
        newline_base = image_newline.reshape(1, out_channels, 1, 1).to(dtype, non_blocking=True)

        if len(grids) == 1:
            t, h, w = grids[0]
            items = ((t, h, w, hidden_states),)
        else:
            split_sizes = [t * h * w for t, h, w in grids]
            split_tensors = torch.split(hidden_states, split_sizes, dim=0)
            items = tuple((t, h, w, item) for (t, h, w), item in zip(grids, split_tensors))

        outputs = []
        for t, h, w, item in items:
            # Keep NHWC channels-last memory order via permute (matches HF HYV4VLVisionPatchMerger).
            x = item.reshape(t, h, w, in_channels).permute(0, 3, 1, 2)
            x = F.conv2d(x, proj_conv_weight, proj_conv_bias, stride=merge_size)
            x = F.gelu(x, approximate="none")
            x = F.conv2d(x, proj_out_weight, proj_out_bias)
            mh = x.shape[2]
            x = torch.cat(
                [x, newline_base.expand(t, out_channels, mh, 1)],
                dim=-1,
            )
            x = (
                x.reshape(t, out_channels, -1)
                .permute(0, 2, 1)
                .contiguous()
                .reshape(-1, out_channels)
            )
            outputs.append(x)

        if len(outputs) == 1:
            return outputs[0]
        return torch.cat(outputs, dim=0)

    def reference(
        self,
        hidden_states: torch.Tensor,
        proj_conv_weight: torch.Tensor,
        proj_conv_bias: Optional[torch.Tensor],
        proj_out_weight: torch.Tensor,
        proj_out_bias: Optional[torch.Tensor],
        image_newline: torch.Tensor,
        grids: Sequence[Tuple[int, int, int]],
        norm_weight: Optional[torch.Tensor] = None,
        rms_norm_eps: float = CKPT_RMS_NORM_EPS,
    ) -> torch.Tensor:
        """True IEEE FP32 reference (no TF32, no cuDNN), rounded once to input dtype.

        Computes the non-overlapping ``s x s`` patch merge and ``1 x 1`` output projection
        as explicit IEEE FP32 matrix products inside ``true_fp32_matmul()``, with exact FP32
        ``F.gelu(..., approximate="none")`` and FP32 ``image_newline`` append.
        """
        dtype = hidden_states.dtype
        in_channels = hidden_states.shape[-1]
        merge_channels = proj_conv_weight.shape[0]
        out_channels = proj_out_weight.shape[0]
        s = proj_conv_weight.shape[-1]

        with true_fp32_matmul():
            x_all = hidden_states.float()
            if norm_weight is not None:
                variance = x_all.pow(2).mean(-1, keepdim=True)
                x_all = norm_weight.float() * (x_all * torch.rsqrt(variance + rms_norm_eps))

            w0_t = proj_conv_weight.float().reshape(merge_channels, in_channels * s * s).t()
            b0 = proj_conv_bias.float() if proj_conv_bias is not None else None
            w2_t = proj_out_weight.float().reshape(out_channels, merge_channels).t()
            b2 = proj_out_bias.float() if proj_out_bias is not None else None
            nl_f = image_newline.float().reshape(1, 1, 1, out_channels)

            split_sizes = [t * h * w for t, h, w in grids]
            split_tensors = torch.split(x_all, split_sizes, dim=0)

            outputs = []
            for (t, h, w), item in zip(grids, split_tensors):
                mh, mw = h // s, w // s
                # Non-overlapping s x s windows in (C_in, kh, kw) order matching Conv2d weights.
                patches = (
                    item.reshape(t, mh, s, mw, s, in_channels)
                    .permute(0, 1, 3, 5, 2, 4)
                    .reshape(-1, in_channels * s * s)
                )
                merged = patches @ w0_t
                if b0 is not None:
                    merged = merged + b0
                merged = F.gelu(merged, approximate="none")
                proj = merged @ w2_t
                if b2 is not None:
                    proj = proj + b2
                proj = proj.reshape(t, mh, mw, out_channels)
                proj = torch.cat([proj, nl_f.expand(t, mh, 1, out_channels)], dim=2)
                outputs.append(proj.reshape(-1, out_channels))

            out_fp32 = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
        return out_fp32.to(dtype)

    def is_valid(
        self,
        hidden_states: torch.Tensor,
        proj_conv_weight: torch.Tensor,
        proj_conv_bias: Optional[torch.Tensor],
        proj_out_weight: torch.Tensor,
        proj_out_bias: Optional[torch.Tensor],
        image_newline: torch.Tensor,
        grids: Sequence[Tuple[int, int, int]],
        norm_weight: Optional[torch.Tensor] = None,
        rms_norm_eps: float = CKPT_RMS_NORM_EPS,
    ) -> None:
        """Guard metadata conditions where native torch silently computes wrong shapes/values."""
        if hidden_states.ndim != 2:
            raise ValueError(
                f"hidden_states must be 2D [N, C_in], got ndim={hidden_states.ndim} "
                f"with shape {tuple(hidden_states.shape)}"
            )
        if proj_conv_weight.ndim != 4 or (
            proj_conv_weight.shape[2] != proj_conv_weight.shape[3] or proj_conv_weight.shape[2] < 1
        ):
            raise ValueError(
                f"proj_conv_weight must be 4D with square kernel s >= 1, got "
                f"{tuple(proj_conv_weight.shape)}"
            )
        if proj_out_weight.ndim != 4 or proj_out_weight.shape[2:] != (1, 1):
            raise ValueError(
                f"proj_out_weight must be 4D 1x1 conv [C_out, C_mid, 1, 1], got "
                f"{tuple(proj_out_weight.shape)}"
            )
        out_channels = proj_out_weight.shape[0]
        if image_newline.ndim != 1 or image_newline.shape[0] != out_channels:
            raise ValueError(
                f"image_newline must be 1D [{out_channels}], got {tuple(image_newline.shape)}"
            )
        if norm_weight is not None:
            in_channels = hidden_states.shape[-1]
            if norm_weight.ndim != 1 or norm_weight.shape[0] != in_channels:
                raise ValueError(
                    f"norm_weight must be 1D [{in_channels}], got {tuple(norm_weight.shape)}"
                )
            if rms_norm_eps <= 0.0:
                raise ValueError(f"rms_norm_eps must be > 0, got {rms_norm_eps}")

        s = proj_conv_weight.shape[2]
        for idx, grid in enumerate(grids):
            t, h, w = grid
            if t <= 0 or h <= 0 or w <= 0:
                raise ValueError(f"grid[{idx}] must have positive (t, h, w), got {grid}")
            if h % s != 0 or w % s != 0:
                raise ValueError(
                    f"grid[{idx}] spatial dims (h={h}, w={w}) must be divisible by "
                    f"spatial_merge_size={s}; F.conv2d otherwise silently drops trailing patches"
                )


vit_patch_merger = VitPatchMerger()

__all__ = [
    "CKPT_IN_HIDDEN_SIZE",
    "CKPT_MERGE_HIDDEN_SIZE",
    "CKPT_OUT_HIDDEN_SIZE",
    "CKPT_RMS_NORM_EPS",
    "CKPT_SPATIAL_MERGE_SIZE",
    "VitPatchMerger",
    "vit_patch_merger",
]
