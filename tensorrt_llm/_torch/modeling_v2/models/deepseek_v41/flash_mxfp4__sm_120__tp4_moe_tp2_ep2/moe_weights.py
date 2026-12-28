# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight routing of the MoE block: deepseek-v4.1-flash (1017, MXFP4 experts) / sm_120 / tp4, moe tp2 x ep2.

* routed experts (`load_routed_experts`): the checkpoint's MXFP4 experts (`layers.N.ffn.experts.E.{w1,w2,w3}.weight`
  packed E2M1 in int8 `[out, in/2]`, `.scale` UE8M0 `[out, in/32]`), this rank's expert window
  `[moe_ep_rank * 192, +192)` and its `moe_tp_rank`-th half of the intermediate width, in the layout the CUTLASS
  W4A8 MXFP4 x MXFP8 MoE reads (the built-in `MXFP4WeightCutlassFusedMoEMethod`'s): per expert the rows of w3 (up)
  then w1 (gate) as `w31`, viewed as int64; w2 by columns; the scales 128x4-swizzled per expert and viewed as int32.
  The bytes are the checkpoint's (no requantization).
* shared expert (`load_shared_expert`): this rank's piece of the intermediate width (`inter / tp` rows of w1 and w3,
  the same columns of w2), the checkpoint's block-32 E4M3 dequantized exactly and requantized to E4M3 with one
  power-of-two scale per row per 128 columns (the SM120 FP8 block-scale GEMM's granularity), zero-padded to a whole
  number of 128-column blocks.
"""

import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

from ..loaders import dequant_block32, pad_cols, pad_rows, swizzle
from .ops.moe.shared_expert_fp8_1x128 import K_BLOCK

_E4M3_MAX = 448.0
_MX = 32  # MXFP4: one UE8M0 scale per 32 elements


def _bytes(t: torch.Tensor, device, key: str) -> torch.Tensor:
    if t.element_size() != 1:
        # MV2-EXCEPTION(routing): the experts' storage dtype is known only after the weights are read, so it is
        # checked at load (the load fails with this reason; no fallback to V1 at this point)
        raise NoTarget(
            f"the deepseek_v41 sm120 target does not implement: {key} in {t.dtype} (the routed experts are packed "
            "MXFP4 with UE8M0 scales in this checkpoint)"
        )
    return t.to(device).view(torch.uint8)


def load_routed_experts(moe, weights: dict, prefix: str, device) -> None:
    """Fill one layer's `_Moe` (`w31`, `w31_sf`, `w2`, `w2_sf`, `unit`, `limit`) from `<prefix>{e}.{w1,w2,w3}.{weight,
    scale}` for its experts `[moe.offset, moe.offset + moe.local)` and its intermediate rows `[tp_rank * I, +I)`."""
    i, lo = moe.inter, moe.tp_rank * moe.inter
    for local in range(moe.local):
        q = f"{prefix}{moe.offset + local}."
        w = {
            n: _bytes(weights[q + f"{n}.weight"], device, q + f"{n}.weight")
            for n in ("w1", "w2", "w3")
        }
        s = {
            n: _bytes(weights[q + f"{n}.scale"], device, q + f"{n}.scale")
            for n in ("w1", "w2", "w3")
        }
        # FC1: this rank's rows of w3 (up) then of w1 (gate); K = hidden, packed two to a byte
        moe.w31.data[local].view(torch.uint8).copy_(
            torch.cat([w["w3"][lo : lo + i], w["w1"][lo : lo + i]])
        )
        s31 = torch.cat([s["w3"][lo : lo + i], s["w1"][lo : lo + i]])
        moe.w31_sf.data[local].view(torch.uint8).copy_(swizzle(s31).view(s31.shape))
        # FC2: this rank's columns of w2 (K = the intermediate slice)
        moe.w2.data[local].view(torch.uint8).copy_(w["w2"][:, lo // 2 : (lo + i) // 2])
        s2 = s["w2"][:, lo // _MX : (lo + i) // _MX].contiguous()
        moe.w2_sf.data[local].view(torch.uint8).copy_(swizzle(s2).view(s2.shape))
    moe.unit.data.fill_(
        1.0
    )  # the format's per-expert dequant scales: the block scales carry everything
    moe.limit.data.fill_(float(moe.cfg.swiglu_limit))


def requantize_rows_128(w: torch.Tensor):
    """A dense `[R, C]` weight (`C % 128 == 0`) -> `(E4M3 [R, C], fp32 [R, C/128])` with `w ~= q * s`, `s` the
    smallest power of two at or above each row block's `amax / 448` (1 for an all-zero block). A setup helper."""
    r, c = w.shape
    blocks = w.float().view(r, c // K_BLOCK, K_BLOCK)
    ratio = blocks.abs().amax(dim=-1) / _E4M3_MAX
    scale = torch.where(
        ratio > 0, torch.exp2(torch.ceil(torch.log2(ratio))), torch.ones_like(ratio)
    )
    q = (blocks / scale.unsqueeze(-1)).view(r, c).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


def load_shared_expert(se, weights: dict, prefix: str, device, tp: int, rank: int) -> None:
    """Fill `se.w13` / `se.w13_s` (this rank's w1 rows then its w3 rows, each half zero-padded to `se.part_p`) and
    `se.w2` / `se.w2_s` (the same piece of w2 as columns, zero-padded to `se.part_p`) from
    `<prefix>{w1,w2,w3}.{weight,scale}`. The piece is rows `[rank * part, (rank + 1) * part)` of the intermediate
    width, `part = inter / tp`; the four pieces sum to the whole shared expert under the layer's all-reduce."""
    part, pp = se.part, se.part_p
    lo, hi = rank * part, (rank + 1) * part
    piece = {}
    for w in ("w1", "w3", "w2"):
        t = weights[prefix + f"{w}.weight"].to(device)
        if t.dtype != torch.float8_e4m3fn:
            # MV2-EXCEPTION(routing): the shared expert's storage dtype is known only after the weights are read, so
            # it is checked at load (the load fails with this reason; no fallback to V1 at this point)
            raise NoTarget(
                f"the deepseek_v41 sm120 target does not implement: {prefix}{w}.weight in {t.dtype} (the shared "
                "expert is E4M3 in the checkpoint)"
            )
        dense = dequant_block32(
            t, weights[prefix + f"{w}.scale"].to(device)
        )  # exact: E4M3 times a power of two
        piece[w] = dense[:, lo:hi] if w == "w2" else dense[lo:hi]
    q13, s13 = requantize_rows_128(
        torch.cat([pad_rows(piece["w1"], pp), pad_rows(piece["w3"], pp)])
    )
    q2, s2 = requantize_rows_128(pad_cols(piece["w2"], pp))
    se.w13.data.copy_(q13)
    se.w13_s.data.copy_(s13)
    se.w2.data.copy_(q2)
    se.w2_s.data.copy_(s2)
