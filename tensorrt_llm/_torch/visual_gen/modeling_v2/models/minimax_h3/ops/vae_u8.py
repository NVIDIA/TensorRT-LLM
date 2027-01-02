# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrappers for MiniMax-H3 VAE8 fast decode, stitching, FA4 attention, and SnakeBeta."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..kernels.fused_vae_u8 import (
    apply_audio_activation1d_snake_beta,
    apply_vae_attention_fp16,
    apply_vae_scale_resid_rmsnorm_fp16_fast,
    apply_vae_stitch_boxes,
    apply_vae_stitch_boxes_to_uint8,
    apply_vae_video_to_uint8,
    cleanup_vae_attention_caches,
    vae_attention_available,
    vae_attention_backend_name,
    vae_rmsnorm_mode_name,
)

VAE_QKV_HIDDEN_DIM = 2048


class H3VaeStitchBoxes(OpWrapper):
    """Single-pass tile-box-major vectorized Triton spatial + temporal tile stitch."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "2x2 spatial grid with 2 temporal chunks and corner overlap",
            dict(batch=1, channels=3, t_kept=4, tile_h=16, tile_w=16, height=28, width=28),
        ),
    )

    def can_use(
        self,
        gathered_flat: torch.Tensor,
        tile_lut: torch.Tensor,
        box_luts: tuple[torch.Tensor, ...],
        t_luts: tuple[torch.Tensor, ...],
    ) -> bool:
        """Check device and tensor structure preconditions for the Triton tile stitch."""
        if (
            not gathered_flat.is_cuda
            or gathered_flat.ndim != 6
            or not tile_lut.is_cuda
            or tile_lut.ndim != 1
            or len(box_luts) != 8
            or len(t_luts) != 5
        ):
            return False
        device = gathered_flat.device
        return (
            tile_lut.device == device
            and all(t.is_cuda and t.device == device and t.ndim == 1 for t in box_luts)
            and all(t.is_cuda and t.device == device and t.ndim == 1 for t in t_luts)
        )

    def __call__(
        self,
        gathered_flat: torch.Tensor,
        tile_lut: torch.Tensor,
        box_luts: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        t_luts: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        height: int,
        width: int,
        max_box_h: int,
        max_box_w: int,
    ) -> torch.Tensor:
        return apply_vae_stitch_boxes(
            gathered_flat,
            tile_lut,
            *box_luts,
            *t_luts,
            height,
            width,
            max_box_h,
            max_box_w,
        )

    def reference(
        self,
        gathered_flat: torch.Tensor,
        tile_lut: torch.Tensor,
        box_luts: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        t_luts: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        height: int,
        width: int,
        max_box_h: int,
        max_box_w: int,
    ) -> torch.Tensor:
        """Pure-torch fp32 reference matching Diffusers corner-blending order and temporal blend.

        ``max_box_h`` and ``max_box_w`` are Triton launch-grid bounds ignored here.
        """
        del max_box_h, max_box_w
        _, batch, channels, _, tile_h, tile_w = gathered_flat.shape
        box_y0, box_h, box_x0, box_w, box_y_ov, box_top_sp, box_x_ov, box_left_sp = box_luts
        t_chunk_b, t_frame_b, t_chunk_a, t_frame_a, t_weight = t_luts
        t_out = int(t_chunk_b.shape[0])
        num_spatial = int(box_y0.shape[0])
        device = gathered_flat.device
        out = torch.empty(
            (batch, channels, t_out, height, width), dtype=gathered_flat.dtype, device=device
        )
        if out.numel() == 0:
            return out

        def _spatial_box(chunk_idx: int, frame_idx: int, sp_idx: int) -> torch.Tensor:
            bh = int(box_h[sp_idx].item())
            bw = int(box_w[sp_idx].item())
            y_ov = int(box_y_ov[sp_idx].item())
            top_sp = int(box_top_sp[sp_idx].item())
            x_ov = int(box_x_ov[sp_idx].item())
            left_sp = int(box_left_sp[sp_idx].item())

            f_cur = int(tile_lut[chunk_idx * num_spatial + sp_idx].item())
            val = gathered_flat[f_cur, :, :, frame_idx, :bh, :bw].float().clone()

            # Step 1: vertical blend with unmodified top tile T[i - 1, j].
            if top_sp >= 0 and y_ov > 0:
                rows = min(bh, y_ov)
                f_top = int(tile_lut[chunk_idx * num_spatial + top_sp].item())
                wy = (torch.arange(rows, device=device, dtype=torch.float32) / float(y_ov)).view(
                    1, 1, rows, 1
                )
                v_top = gathered_flat[
                    f_top, :, :, frame_idx, tile_h - y_ov : tile_h - y_ov + rows, :bw
                ].float()
                val[:, :, :rows, :] = (1.0 - wy) * v_top + wy * val[:, :, :rows, :]

            # Step 2: horizontal blend with unmodified left tile T[i, j - 1].
            if left_sp >= 0 and x_ov > 0:
                cols = min(bw, x_ov)
                f_left = int(tile_lut[chunk_idx * num_spatial + left_sp].item())
                wx = (torch.arange(cols, device=device, dtype=torch.float32) / float(x_ov)).view(
                    1, 1, 1, cols
                )
                v_left = gathered_flat[
                    f_left, :, :, frame_idx, :bh, tile_w - x_ov : tile_w - x_ov + cols
                ].float()
                val[:, :, :, :cols] = (1.0 - wx) * v_left + wx * val[:, :, :, :cols]

            return val

        for t in range(t_out):
            cb = int(t_chunk_b[t].item())
            fb = int(t_frame_b[t].item())
            ca = int(t_chunk_a[t].item())
            fa = int(t_frame_a[t].item())
            wt = float(t_weight[t].item())
            for sp_idx in range(num_spatial):
                y0 = int(box_y0[sp_idx].item())
                bh = int(box_h[sp_idx].item())
                x0 = int(box_x0[sp_idx].item())
                bw = int(box_w[sp_idx].item())
                val_b = _spatial_box(cb, fb, sp_idx)
                if ca >= 0:
                    val_a = _spatial_box(ca, fa, sp_idx)
                    val_out = (1.0 - wt) * val_a + wt * val_b
                else:
                    val_out = val_b
                out[:, :, t, y0 : y0 + bh, x0 : x0 + bw] = val_out.to(gathered_flat.dtype)
        return out

    def is_valid(
        self,
        gathered_flat: torch.Tensor,
        tile_lut: torch.Tensor,
        box_luts: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        t_luts: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        height: int,
        width: int,
        max_box_h: int,
        max_box_w: int,
    ) -> None:
        assert self.can_use(gathered_flat, tile_lut, box_luts, t_luts)
        assert height >= 0 and width >= 0 and max_box_h >= 0 and max_box_w >= 0
        num_spatial = box_luts[0].shape[0]
        assert all(t.shape == (num_spatial,) for t in box_luts)
        t_out = t_luts[0].shape[0]
        assert all(t.shape == (t_out,) for t in t_luts)


class H3VaeVideoToUint8(OpWrapper):
    """Single-pass fused FP16/FP32 [B, 3, T, H, W] -> UINT8 [B, T, H, W, 3] video postprocess."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (Cell("Video VAE uint8 postprocess", dict(frames=4, height=64, width=64)),)

    def can_use(self, video: torch.Tensor) -> bool:
        return (
            video.is_cuda
            and video.ndim == 5
            and video.shape[1] == 3
            and video.dtype in (torch.float16, torch.bfloat16, torch.float32)
        )

    def __call__(
        self,
        video: torch.Tensor,
        pixel_mean: tuple[float, float, float],
        pixel_std: tuple[float, float, float],
    ) -> torch.Tensor:
        return apply_vae_video_to_uint8(video, pixel_mean, pixel_std)

    def reference(
        self,
        video: torch.Tensor,
        pixel_mean: tuple[float, float, float],
        pixel_std: tuple[float, float, float],
    ) -> torch.Tensor:
        mean = torch.tensor(pixel_mean, device=video.device, dtype=torch.float32).view(
            1, -1, 1, 1, 1
        )
        std = torch.tensor(pixel_std, device=video.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        v = (video.float() * std + mean).clamp(0, 1)
        return (v.permute(0, 2, 3, 4, 1) * 255).round().to(torch.uint8)

    def is_valid(
        self,
        video: torch.Tensor,
        pixel_mean: tuple[float, float, float],
        pixel_std: tuple[float, float, float],
    ) -> None:
        assert self.can_use(video)
        assert len(pixel_mean) == 3 and len(pixel_std) == 3


_VAE_FAST_DECODE_ACTIVE: ContextVar[bool] = ContextVar("_h3_vae_fast_decode_active", default=False)


def is_vae_fast_decode_active() -> bool:
    """Return whether distributed fast-path Video VAE kernels are active for this call."""
    return bool(_VAE_FAST_DECODE_ACTIVE.get())


@contextmanager
def vae_fast_decode_context(enabled: bool = True) -> Iterator[None]:
    """Scope distributed Video VAE fast kernels without perturbing single-rank reference parity."""
    token = _VAE_FAST_DECODE_ACTIVE.set(bool(enabled))
    try:
        yield
    finally:
        _VAE_FAST_DECODE_ACTIVE.reset(token)


class H3VaeAttention(OpWrapper):
    """Lossless FP16 SM100 Video VAE D=64 self-attention (FlashAttention-4 default)."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Video VAE ViT tile batch B=4, S=1797, H=32, D=64",
            dict(batch=4, seq=1797, heads=32, dim=64),
        ),
    )

    def can_use(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        backend: str | None = None,
    ) -> bool:
        return (
            q.is_cuda
            and k.device == q.device
            and v.device == q.device
            and q.ndim == 4
            and k.shape == q.shape
            and v.shape == q.shape
            and q.dtype in (torch.float16, torch.bfloat16)
            and k.dtype == q.dtype
            and v.dtype == q.dtype
            and q.shape[-1] in (32, 64, 128)
            and vae_attention_available(q.device, backend=backend)
        )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        backend: str | None = None,
    ) -> torch.Tensor:
        return apply_vae_attention_fp16(q, k, v, backend=backend)

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        backend: str | None = None,
    ) -> torch.Tensor:
        del backend
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2).float(),
            k.transpose(1, 2).float(),
            v.transpose(1, 2).float(),
        )
        return out.transpose(1, 2).to(q.dtype).contiguous()

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        backend: str | None = None,
    ) -> None:
        assert self.can_use(q, k, v, backend=backend)


class H3VaeScaleResRmsNormFast(OpWrapper):
    """High-MBU 8-warp (1 row/CTA) fused ``x + a * scale`` + FP16 RMSNorm for Video VAE ViT blocks."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell("Video VAE ViT power-of-two width D=2048", dict(rows=256, hidden=VAE_QKV_HIDDEN_DIM)),
        Cell("Video VAE ViT non-power-of-two width D=1536", dict(rows=64, hidden=1536)),
    )

    def can_use(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> bool:
        return (
            x.is_cuda
            and x.dtype in (torch.float32, torch.float16)
            and a.device == x.device
            and a.shape == x.shape
            and a.dtype in (torch.float32, torch.float16)
            and scale.device == x.device
            and scale.ndim == 1
            and scale.shape[0] == x.shape[-1]
            and weight.device == x.device
            and weight.ndim == 1
            and weight.shape[0] == x.shape[-1]
            and eps > 0
        )

    def __call__(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return apply_vae_scale_resid_rmsnorm_fp16_fast(x, a, scale, weight, eps)

    def reference(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x1 = x.float() + a.float() * scale.float()
        norm = (x1 * torch.rsqrt(x1.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(
            torch.float16
        )
        return x1.to(x.dtype), norm

    def is_valid(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> None:
        assert self.can_use(x, a, scale, weight, eps)


class H3VaeStitchBoxesToUint8(OpWrapper):
    """Single-pass fused tile-box stitch + video_to_uint8 eliminating the 768 MB FP16 intermediate."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "2x2 RGB spatial grid with 2 temporal chunks directly to uint8",
            dict(batch=1, channels=3, t_kept=4, tile_h=16, tile_w=16, height=28, width=28),
        ),
    )

    def can_use(
        self,
        gathered_flat: torch.Tensor,
        tile_lut: torch.Tensor,
        box_luts: tuple[torch.Tensor, ...],
        t_luts: tuple[torch.Tensor, ...],
    ) -> bool:
        return (
            h3_vae_stitch_boxes.can_use(gathered_flat, tile_lut, box_luts, t_luts)
            and gathered_flat.shape[2] == 3
            and gathered_flat.dtype in (torch.float16, torch.bfloat16, torch.float32)
        )

    def __call__(
        self,
        gathered_flat: torch.Tensor,
        tile_lut: torch.Tensor,
        box_luts: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        t_luts: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        height: int,
        width: int,
        max_box_h: int,
        max_box_w: int,
        pixel_mean: tuple[float, float, float],
        pixel_std: tuple[float, float, float],
    ) -> torch.Tensor:
        return apply_vae_stitch_boxes_to_uint8(
            gathered_flat,
            tile_lut,
            *box_luts,
            *t_luts,
            height,
            width,
            max_box_h,
            max_box_w,
            pixel_mean,
            pixel_std,
        )

    def reference(
        self,
        gathered_flat: torch.Tensor,
        tile_lut: torch.Tensor,
        box_luts: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        t_luts: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        height: int,
        width: int,
        max_box_h: int,
        max_box_w: int,
        pixel_mean: tuple[float, float, float],
        pixel_std: tuple[float, float, float],
    ) -> torch.Tensor:
        stitched = h3_vae_stitch_boxes.reference(
            gathered_flat,
            tile_lut,
            box_luts,
            t_luts,
            height,
            width,
            max_box_h,
            max_box_w,
        )
        return h3_vae_video_to_uint8.reference(stitched, pixel_mean, pixel_std)

    def is_valid(
        self,
        gathered_flat: torch.Tensor,
        tile_lut: torch.Tensor,
        box_luts: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        t_luts: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        height: int,
        width: int,
        max_box_h: int,
        max_box_w: int,
        pixel_mean: tuple[float, float, float],
        pixel_std: tuple[float, float, float],
    ) -> None:
        assert self.can_use(gathered_flat, tile_lut, box_luts, t_luts)
        assert height >= 0 and width >= 0 and max_box_h >= 0 and max_box_w >= 0
        assert len(pixel_mean) == 3 and len(pixel_std) == 3


class H3AudioActivation1dSnakeBeta(OpWrapper):
    """Single-pass FP32 fused BigVGAN ``UpSample1d(2, k=12) -> SnakeBeta -> DownSample1d(2, k=12)``."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Audio VAE BigVGAN Activation1d stage-0 B=2, C=512, T=1035",
            dict(batch=2, channels=512, length=1035),
        ),
        Cell(
            "Audio VAE BigVGAN Activation1d stage-6 B=2, C=8, T=165600",
            dict(batch=2, channels=8, length=4096),
        ),
    )

    def can_use(
        self,
        x: torch.Tensor,
        alpha_exp: torch.Tensor,
        inv_beta: torch.Tensor,
        up_filter: torch.Tensor,
        down_filter: torch.Tensor,
    ) -> bool:
        return (
            x.is_cuda
            and x.ndim == 3
            and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and alpha_exp.is_cuda
            and alpha_exp.device == x.device
            and alpha_exp.ndim == 1
            and alpha_exp.shape[0] == x.shape[1]
            and inv_beta.is_cuda
            and inv_beta.device == x.device
            and inv_beta.shape == alpha_exp.shape
            and up_filter.is_cuda
            and up_filter.device == x.device
            and up_filter.numel() == 12
            and down_filter.is_cuda
            and down_filter.device == x.device
            and down_filter.numel() == 12
        )

    def __call__(
        self,
        x: torch.Tensor,
        alpha_exp: torch.Tensor,
        inv_beta: torch.Tensor,
        up_filter: torch.Tensor,
        down_filter: torch.Tensor,
    ) -> torch.Tensor:
        return apply_audio_activation1d_snake_beta(x, alpha_exp, inv_beta, up_filter, down_filter)

    def reference(
        self,
        x: torch.Tensor,
        alpha_exp: torch.Tensor,
        inv_beta: torch.Tensor,
        up_filter: torch.Tensor,
        down_filter: torch.Tensor,
    ) -> torch.Tensor:
        c = x.shape[1]
        xf = x.float()
        x_pad = F.pad(xf, (5, 5), mode="replicate")
        up_w = up_filter.float().reshape(1, 1, 12).expand(c, -1, -1)
        u = F.conv_transpose1d(x_pad, up_w, stride=2, groups=c)[..., 15:-15]
        a = alpha_exp.float().view(1, c, 1)
        ib = inv_beta.float().view(1, c, 1)
        s = u + ib * torch.sin(a * u).pow(2)
        s_pad = F.pad(s, (5, 6), mode="replicate")
        dn_w = down_filter.float().reshape(1, 1, 12).expand(c, -1, -1)
        out = F.conv1d(s_pad, dn_w, stride=2, groups=c)
        return out.to(x.dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        alpha_exp: torch.Tensor,
        inv_beta: torch.Tensor,
        up_filter: torch.Tensor,
        down_filter: torch.Tensor,
    ) -> None:
        assert self.can_use(x, alpha_exp, inv_beta, up_filter, down_filter)


h3_vae_scale_res_rmsnorm_fast = H3VaeScaleResRmsNormFast()
h3_vae_stitch_boxes = H3VaeStitchBoxes()
h3_vae_stitch_boxes_to_uint8 = H3VaeStitchBoxesToUint8()
h3_vae_video_to_uint8 = H3VaeVideoToUint8()
h3_vae_attention = H3VaeAttention()
h3_audio_activation1d_snake_beta = H3AudioActivation1dSnakeBeta()

__all__ = [
    "H3AudioActivation1dSnakeBeta",
    "H3VaeAttention",
    "H3VaeScaleResRmsNormFast",
    "H3VaeStitchBoxes",
    "H3VaeStitchBoxesToUint8",
    "H3VaeVideoToUint8",
    "cleanup_vae_attention_caches",
    "h3_audio_activation1d_snake_beta",
    "h3_vae_attention",
    "h3_vae_scale_res_rmsnorm_fast",
    "h3_vae_stitch_boxes",
    "h3_vae_stitch_boxes_to_uint8",
    "h3_vae_video_to_uint8",
    "is_vae_fast_decode_active",
    "vae_attention_backend_name",
    "vae_fast_decode_context",
    "vae_rmsnorm_mode_name",
]
