# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The routed experts of one MoE layer on the engine's CUTLASS W4A8 MXFP4 x MXFP8 fused MoE
(`torch.ops.trtllm.fused_moe` with `use_mxfp8_act_scaling`), the kernel the built-in model's
`trtllm.cutlass.grouped_gemm.w4a8_mxfp4_mxfp8` leaf issues on SM120: permute, FC1, clamped SwiGLU with the MXFP8
requantization of its output, FC2 and the routing-weighted finalize, on this rank's expert window and intermediate
slice."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.moe.mxe4m3_mxe2m1_block_scale_moe_runner import (
    ROUND_UP_SCALE,
    quantize_mxfp8,
)

from ..gemm.mxfp8_linear import unswizzle_sf

SF_VEC = 32  # MX block: one UE8M0 scale per 32 elements along K
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)

# DeepSeek-V4.1-Flash at tp4 with moe tp2 x ep2: hidden 5120, 384 experts (192 per EP rank), top-6, the intermediate
# 2304 split in two (1152 per rank), SwiGLU limit 10.
_GEOMETRY = dict(hidden=5120, inter=1152, experts=384, local=192, top_k=6, limit=10.0, tp_size=2)


def dequant_mxfp4_prepared(w: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """One expert's prepared MXFP4 weight -> fp32 `[N, K]`: `w` int64 `[N, K/16]` (packed E2M1, the low nibble first),
    `sf` int32 `[N, K/128]` (its UE8M0 scales, 128x4-swizzled). Plain torch."""
    n = w.shape[0]
    b = w.contiguous().view(torch.uint8).reshape(n, -1)
    codes = torch.stack([b & 0xF, b >> 4], dim=-1).reshape(n, -1)
    table = torch.tensor(_E2M1, dtype=torch.float32, device=w.device)
    k = codes.shape[1]
    exps = unswizzle_sf(sf.contiguous().view(torch.uint8), n, k // SF_VEC)
    return table[codes.long()] * torch.exp2(exps.float() - 127.0).repeat_interleave(SF_VEC, dim=1)


def dequant_mxfp8_swizzled(x: torch.Tensor, x_sf: torch.Tensor) -> torch.Tensor:
    """`x` E4M3 `[n, K]` with its swizzled UE8M0 scales (`mxfp8_quantize(x, True, ...)`) -> fp32 `[n, K]`."""
    n, k = x.shape
    exps = unswizzle_sf(x_sf.view(torch.uint8), n, k // SF_VEC)
    return x.float() * torch.exp2(exps.float() - 127.0).repeat_interleave(SF_VEC, dim=1)


class CutlassW4a8Mxfp4Moe(OpWrapper):
    """This rank's partial sum of the routed experts, bf16 `[n, H]`:
    `sum_k w[t, k] * fc2_global[e] * W2_e(mxfp8(act(fc1_global[e] * W31_e x_t)))` over the picks `e = ids[t, k]` inside
    this rank's expert window `[ep_rank * El, (ep_rank + 1) * El)` (other picks contribute nothing), where
    `act(up | gate) = silu(min(gate, limit[e])) * clamp(up, -limit[e], limit[e])` and `mxfp8` is the kernel's MXFP8
    requantization of the FC1 output (one UE8M0 scale per 32, rounded up). The rows of a rank with no pick in its
    window are zero, so the layer's all-reduce over the tensor-parallel group sums the EP windows and MoE-TP slices.

    Operands (all in the layout `moe_weights.load_routed_experts` prepares at load):

    * `x` E4M3 `[n, H]` and `x_sf` its 1-D 128x4-swizzled UE8M0 scales (`mxfp8_quantize(x, True, 128)`);
    * `topk_ids` int32 `[n, k]` global expert ids, `topk_weights` fp32 `[n, k]` (`dsv4_gate_route`);
    * `w31` int64 `[El, 2I, H/16]`: per local expert the packed E2M1 rows of w3 (up) then w1 (gate), this rank's `I`
      rows of each; `w31_sf` int32 `[El, 2I, H/128]` their UE8M0 scales, 128x4-swizzled per expert;
    * `w2` int64 `[El, H, I/16]`: this rank's `I` columns of w2; `w2_sf` int32 `[El, H, I/128]` swizzled;
    * `fc1_global` / `fc2_global` fp32 `[El]` the per-expert dequant scales (ones for this checkpoint: the block
      scales carry the whole scale), `swiglu_limit` fp32 `[El]`;
    * `ep_size`, `ep_rank`, `tp_size`, `tp_rank`: the MoE layout (the weights are already this rank's slices);
      `tune_max_num_tokens`: the autotuner's largest profiled row count, fixed at load.
    """

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="one row on EP rank 0: a one-request decode step",
            spec=dict(n=1, ep_rank=0, tp_rank=0, **_GEOMETRY),
        ),
        Cell(
            why="8 rows on EP rank 1 (the upper expert window), MoE-TP rank 1",
            spec=dict(n=8, ep_rank=1, tp_rank=1, **_GEOMETRY),
        ),
        Cell(
            why="128 rows: the largest decode CUDA-graph size",
            spec=dict(n=128, ep_rank=0, tp_rank=1, **_GEOMETRY),
        ),
        Cell(
            why="1000 rows: a prefill chunk that is not a multiple of the 128-row scale tile",
            spec=dict(n=1000, ep_rank=1, tp_rank=0, **_GEOMETRY),
        ),
        Cell(
            why="an 8192-row MoE chunk of a prefill step",
            spec=dict(n=8192, ep_rank=0, tp_rank=0, **_GEOMETRY),
        ),
    )
    note = (
        "The reference models the kernel's MXFP8 requantization of the FC1 output (round-up UE8M0 scale, "
        "`cvt_warp_fp16_to_mxfp8`) but not its bf16 staging of the FC1 output and of the activation before it: "
        "those move a marginal intermediate element by one E4M3 step."
    )

    def __call__(
        self,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w31: torch.Tensor,
        w31_sf: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        fc1_global: torch.Tensor,
        fc2_global: torch.Tensor,
        swiglu_limit: torch.Tensor,
        ep_size: int,
        ep_rank: int,
        tp_size: int,
        tp_rank: int,
        tune_max_num_tokens: int = 8192,
    ) -> torch.Tensor:
        from tensorrt_llm._torch.utils import ActivationType

        return torch.ops.trtllm.fused_moe(
            x,
            topk_ids,
            topk_weights,
            w31,
            None,
            w2,
            None,
            torch.bfloat16,
            quant_scales=[w31_sf, fc1_global, w2_sf, fc2_global],
            input_sf=x_sf,
            swizzled_input_sf=True,
            # a limit promotes the SwiGLU to the clamped adaptor (gate <= limit, |up| <= limit), alpha 1, beta 0
            swiglu_alpha=None,
            swiglu_beta=None,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=False,
            tp_size=tp_size,
            tp_rank=tp_rank,
            ep_size=ep_size,
            ep_rank=ep_rank,
            cluster_size=1,
            cluster_rank=0,
            enable_alltoall=False,
            use_mxfp8_act_scaling=True,
            min_latency_mode=False,
            use_fused_finalize=True,
            tune_max_num_tokens=tune_max_num_tokens,
            activation_type=int(ActivationType.Swiglu),
            unpadded_hidden_size=x.shape[1],
        )[0]

    def reference(
        self,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w31: torch.Tensor,
        w31_sf: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        fc1_global: torch.Tensor,
        fc2_global: torch.Tensor,
        swiglu_limit: torch.Tensor,
        ep_size: int,
        ep_rank: int,
        tp_size: int,
        tp_rank: int,
        tune_max_num_tokens: int = 8192,
    ) -> torch.Tensor:
        """fp32 over the exactly dequantized operands, one used local expert at a time, rounding where the kernel
        stores: the FC1 output and the clamped SwiGLU are bf16 before the activation's MXFP8 quantization (the CUTLASS
        MoE's FC1 epilogue and activation write bf16). `tp_size`, `tp_rank` and `tune_max_num_tokens` do not change
        the result."""
        local, inter = w31.shape[0], w31.shape[1] // 2
        first = ep_rank * local
        xf = dequant_mxfp8_swizzled(x, x_sf)
        out = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
        for e in topk_ids.unique().tolist():
            if not first <= e < first + local:
                continue
            le = e - first
            tok, slot = (topk_ids == e).nonzero(as_tuple=True)
            fc1 = (xf[tok] @ dequant_mxfp4_prepared(w31[le], w31_sf[le]).t()) * fc1_global[le]
            fc1 = fc1.to(torch.bfloat16).float()
            up, gate = fc1[:, :inter], fc1[:, inter:]
            lim = swiglu_limit[le]
            gate = torch.minimum(gate, lim)
            up = torch.maximum(torch.minimum(up, lim), -lim)
            act = (gate * torch.sigmoid(gate) * up).to(torch.bfloat16).float()
            act = quantize_mxfp8(act, ROUND_UP_SCALE)
            y = (act @ dequant_mxfp4_prepared(w2[le], w2_sf[le]).t()) * fc2_global[le]
            out.index_add_(0, tok, y * topk_weights[tok, slot].float().unsqueeze(1))
        return out.to(torch.bfloat16)

    def is_valid(
        self,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w31: torch.Tensor,
        w31_sf: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        fc1_global: torch.Tensor,
        fc2_global: torch.Tensor,
        swiglu_limit: torch.Tensor,
        ep_size: int,
        ep_rank: int,
        tp_size: int,
        tp_rank: int,
        tune_max_num_tokens: int = 8192,
    ) -> None:
        n, h = x.shape
        local = w31.shape[0]
        # `swizzled_input_sf=True` reads the 128-row-padded swizzled layout; a row-major scale buffer (or one of
        # another row count) is read as if swizzled without any check.
        assert x_sf.numel() == -(-n // 128) * 128 * (h // SF_VEC), (
            "x_sf must be mxfp8_quantize(x, True, 128)'s scales"
        )
        # an id outside every rank's window is dropped by every rank: that token silently loses an expert
        assert 0 <= ep_rank < ep_size and 0 <= tp_rank < tp_size
        assert int(topk_ids.min()) >= 0 and int(topk_ids.max()) < local * ep_size, (
            "expert id out of range"
        )


cutlass_w4a8_mxfp4_moe = CutlassW4a8Mxfp4Moe()
