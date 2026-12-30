# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 FP32 K-plane fused O-B projection + mHC post update, collapse and RMSNorm (the dep target's FFN entry)."""

from __future__ import annotations

from typing import Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_mxfp8_linear import (
    _quantized_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_collapse_norm import (
    hc_post_collapse_norm,
)
from tensorrt_llm.logger import logger

# The rows the op is certified over (its CELLS; `is_valid`) and the dep target routes to it: the FP32 K-plane kernel
# and its consumer cover 33..276 (one wave of the two-plane tiles).
OB_MHC_KPLANE_MIN_ROWS, OB_MHC_KPLANE_MAX_ROWS = 33, 276
_HIDDEN = 5120
_K_DIM = 8192


def _unfused(
    o_lat,
    o_lat_sf,
    wo_b,
    wo_b_sw,
    alpha,
    residual,
    post,
    comb,
    pre,
    norm_weight,
    norm_eps,
    residual_after_wait,
):
    """The O-B GEMM (`_quantized_gemm`) and the boundary's critical half (`hc_post_collapse_norm`) on its BF16 y."""
    y = _quantized_gemm(o_lat, o_lat_sf, wo_b, wo_b_sw, alpha)
    return hc_post_collapse_norm(
        y, residual, post, comb, pre, norm_weight, norm_eps, residual_after_wait=residual_after_wait
    )


class ObMhcKplane(OpWrapper):
    """Fused `hc_post_collapse_norm(o_lat @ wo_b.T, residual, post, comb, pre, norm_weight, eps)` on SM107 through
    L2-resident FP32 K-planes (`33 <= M <= 276`), summed in plane order with y rounded to BF16 once."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(
            why="dep SM107 decode of 48 rows: 5 FP32 K-planes O-B -> mHC",
            spec=dict(m=48, residual_after_wait=False),
        ),
        Cell(
            why="dep SM107 decode of 64 rows: 5 FP32 K-planes O-B -> mHC",
            spec=dict(m=64, residual_after_wait=False),
        ),
        Cell(
            why="dep SM107 decode of 128 rows: 4 FP32 K-planes O-B -> mHC",
            spec=dict(m=128, residual_after_wait=False),
        ),
        Cell(
            why="dep SM107 decode of 192 rows: 4 FP32 K-planes O-B -> mHC, residual_after_wait",
            spec=dict(m=192, residual_after_wait=True),
        ),
        Cell(
            why="dep16 SM107 decode of 204 rows: 2 FP32 K-planes, the 640-thread consumer",
            spec=dict(m=204, residual_after_wait=False),
        ),
        Cell(
            why="dep16 SM107 MID decode of 255 rows (51 requests x k4): the 320 x 2 consumer",
            spec=dict(m=255, residual_after_wait=False),
        ),
        Cell(
            why="dep16 SM107 decode of 252 rows: 2 FP32 K-planes, residual_after_wait",
            spec=dict(m=252, residual_after_wait=True),
        ),
        Cell(
            why="dep16 SM107 decode of 260 rows: the (256, 192) tile band",
            spec=dict(m=260, residual_after_wait=False),
        ),
        Cell(
            why="dep16 SM107 decode of 276 rows: the band's last row count",
            spec=dict(m=276, residual_after_wait=False),
        ),
    )
    note = (
        "FP32 K-planes with the same MXFP8 O-B inputs and the single BF16 rounding of y of `_quantized_gemm` + "
        "`hc_post_collapse_norm`: the order of the FP32 K sum (and of the RMS sum) differs, so y can differ by "
        "one BF16 ulp and the outputs by its propagation (the test's bound)."
    )

    def __call__(
        self,
        o_lat: torch.Tensor,
        o_lat_sf: torch.Tensor,
        wo_b: torch.Tensor,
        wo_b_sw: torch.Tensor,
        alpha: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        residual_after_wait: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL
        from tensorrt_llm._torch.kernels.rubin.mxfp8_ob_mhc_fuse_sm107 import (
            default_ob_kplane_sm107_tactic,
            mhc_pcn_kplane_sm107,
            mxfp8_ob_kpfast_sm107,
            ob_mhc_kplane_sm107_compiled,
        )

        m, k_dim = o_lat.shape
        n_out = wo_b.shape[0]
        if torch.cuda.is_current_stream_capturing() and not ob_mhc_kplane_sm107_compiled(
            o_lat.device, m, n_out, k_dim, residual_after_wait=residual_after_wait
        ):
            # No eager step compiled this row count's GEMM, plane scratch or consumer (a capture cannot): the graph
            # runs the unfused O-B + boundary, the reference's kernels.
            logger.warning_once(
                f"ObMhcKplane: graph capture at {m} rows runs the unfused O-B + hc_post_collapse_norm "
                f"(no eager step compiled the fused K-plane path at {m} rows)",
                key=f"ob_mhc_kplane_capture_fallback_{m}_{residual_after_wait}",
            )
            return _unfused(
                o_lat,
                o_lat_sf,
                wo_b,
                wo_b_sw,
                alpha,
                residual,
                post_mix,
                comb_mix,
                pre_mix,
                norm_weight,
                norm_eps,
                residual_after_wait,
            )
        planes, tile, cluster, pw_k, epdl_mode = default_ob_kplane_sm107_tactic(m)
        kp = mxfp8_ob_kpfast_sm107(
            o_lat,
            o_lat_sf.view(torch.uint8),
            wo_b,
            wo_b_sw.view(torch.uint8),
            planes=planes,
            tile=tile,
            cluster=cluster,
            prewait_weight_k=pw_k,
            early_pdl_mode=epdl_mode,
        )
        res_flat = residual.reshape(m, 4 * n_out).contiguous()
        post = post_mix.reshape(m, 4).to(torch.float32).contiguous()
        comb = comb_mix.reshape(m, 16).to(torch.float32).contiguous()
        pre = pre_mix.reshape(m, 4).to(torch.float32).contiguous()
        weight = norm_weight.to(torch.bfloat16).contiguous().view(1, n_out)
        res_out = torch.empty_like(res_flat)
        out = torch.empty((m, n_out), dtype=torch.bfloat16, device=residual.device)
        mhc_pcn_kplane_sm107(
            kp,
            res_flat,
            post,
            comb,
            pre,
            weight,
            res_out,
            out,
            norm_eps=float(norm_eps),
            residual_after_wait=residual_after_wait,
            use_pdl=TRTLLM_ENABLE_PDL,
        )
        return res_out.view(m, 4, n_out), out

    def reference(
        self,
        o_lat: torch.Tensor,
        o_lat_sf: torch.Tensor,
        wo_b: torch.Tensor,
        wo_b_sw: torch.Tensor,
        alpha: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        residual_after_wait: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return _unfused(
            o_lat,
            o_lat_sf,
            wo_b,
            wo_b_sw,
            alpha,
            residual,
            post_mix,
            comb_mix,
            pre_mix,
            norm_weight,
            norm_eps,
            residual_after_wait,
        )

    def is_valid(
        self,
        o_lat: torch.Tensor,
        o_lat_sf: torch.Tensor,
        wo_b: torch.Tensor,
        wo_b_sw: torch.Tensor,
        alpha: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        residual_after_wait: bool = False,
    ) -> None:
        assert o_lat.dim() == 2 and o_lat.dtype == torch.float8_e4m3fn and o_lat.is_contiguous()
        m, k_dim = o_lat.shape
        assert OB_MHC_KPLANE_MIN_ROWS <= m <= OB_MHC_KPLANE_MAX_ROWS, f"m={m} outside 33..276"
        assert k_dim == _K_DIM and wo_b.shape == (_HIDDEN, _K_DIM)
        assert wo_b.dtype == torch.float8_e4m3fn and wo_b.is_contiguous()
        assert o_lat_sf.is_contiguous() and wo_b_sw.is_contiguous()
        assert (
            residual.shape == (m, 4, _HIDDEN)
            and residual.dtype == torch.bfloat16
            and residual.is_contiguous()
        )
        assert post_mix.shape == (m, 4) and comb_mix.shape == (m, 4, 4) and pre_mix.shape == (m, 4)
        assert norm_weight.shape == (_HIDDEN,) and norm_weight.dtype == torch.bfloat16
        assert alpha.dtype == torch.float32 and alpha.numel() == 1
        assert (
            o_lat.data_ptr() % 16 == 0
            and wo_b.data_ptr() % 16 == 0
            and residual.data_ptr() % 16 == 0
        )


ob_mhc_kplane = ObMhcKplane()
