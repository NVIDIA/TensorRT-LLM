# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The shared expert of the deepseek_v41 targets, as the built-in model runs it: the checkpoint's block-32 E4M3
weights requantized to 128x128 FP8 tiles (stock's requantization) on stock's SM100 DeepGEMM FP8 block-scale kernels,
and its loader."""

import math

import torch
from torch import nn

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.shared_expert_fp8 import (
    deep_gemm_weight_scale,
    requantize_block128,
    shared_expert_fp8_deep_gemm,
    shared_expert_fp8_deep_gemm_prequant,
)
from tensorrt_llm._torch.modules.shared_expert_scales import (
    dequant_shared_block32,
    requantize_shared_block128,
)

from .loaders import BLOCK


class SharedExpertFp8(nn.Module):
    """One SwiGLU FFN every token goes through: stock's FP8 block-scale path (the checkpoint's E4M3 requantized to
    128x128 tiles) on stock's SM100 DeepGEMM kernels (UE8M0 activation scales, SwiGLU fused with the second
    quantization), and on few rows stock's small-M GEMMs where stock's linear picks them."""

    def __init__(self, dim: int, inter: int, limit: float):
        super().__init__()
        self.limit = limit
        f8, f32, b = torch.float8_e4m3fn, torch.float32, 128
        self.w13 = nn.Parameter(torch.empty(2 * inter, dim, dtype=f8), requires_grad=False)
        self.s13 = nn.Parameter(
            torch.empty(2 * inter // b, dim // b, dtype=f32), requires_grad=False
        )
        self.w2 = nn.Parameter(torch.empty(dim, inter, dtype=f8), requires_grad=False)
        self.s2 = nn.Parameter(torch.empty(dim // b, inter // b, dtype=f32), requires_grad=False)
        self.sf13 = self.sf2 = None

    def _deep_gemm_scales(self):
        if self.sf13 is None:  # DeepGEMM's scale layout, built on first use (an eager step)
            self.sf13 = deep_gemm_weight_scale(self.s13, *self.w13.shape)
            self.sf2 = deep_gemm_weight_scale(self.s2, *self.w2.shape)
        return self.sf13, self.sf2

    def forward_fp8(self, a: torch.Tensor, a_sf: torch.Tensor) -> torch.Tensor:
        """From the input its producer quantized to FP8 1x128 (`nvfp4_fp8_quantize`)."""
        sf13, sf2 = self._deep_gemm_scales()
        return shared_expert_fp8_deep_gemm_prequant(
            a, a_sf, self.w13, sf13, self.w2, sf2, self.limit
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sf13, sf2 = self._deep_gemm_scales()
        return shared_expert_fp8_deep_gemm(
            x, self.w13, sf13, self.s13, self.w2, sf2, self.s2, self.limit
        )


def load_shared_expert_fp8(shared: SharedExpertFp8, weights: dict, prefix: str, device) -> None:
    """Fill `shared` from `<prefix>shared_experts.{w1,w2,w3}.{weight,scale}`: block-32 FP8 dequantized, then
    requantized to 128x128 FP8 tiles (`w1 | w3` stacked as the gate-up GEMM), as stock's loader does."""
    sh = {
        w: dequant_shared_block32(
            weights[prefix + f"shared_experts.{w}.weight"].to(device),
            weights[prefix + f"shared_experts.{w}.scale"].to(device),
        )
        for w in ("w1", "w2", "w3")
    }
    for name, tensor in sh.items():
        expected = shared.w2.shape if name == "w2" else shared.w2.T.shape
        if tensor.shape != expected:
            raise ValueError(f"Expected shared expert {name} shape {expected}")
    w13, s13 = requantize_block128(torch.cat([sh["w1"], sh["w3"]], 0))
    w2, s2 = requantize_block128(sh["w2"])
    updates = [(shared.w13, w13), (shared.s13, s13), (shared.w2, w2), (shared.s2, s2)]
    # Prepare packed scales before writing any weights. Graphs retain the original buffers.
    for cached, q, scale in ((shared.sf13, w13, s13), (shared.sf2, w2, s2)):
        if cached is not None:
            packed = deep_gemm_weight_scale(scale, *q.shape)
            if cached.device != packed.device or cached.stride() != packed.stride():
                raise ValueError("Refit changed the shared expert scale layout")
            updates.append((cached, packed))
    for dst, src in updates:
        if dst.shape != src.shape or dst.dtype != src.dtype:
            raise ValueError("Refit changed the shared expert layout")
    with torch.inference_mode():
        for dst, src in updates:
            dst.copy_(src)


def load_megamoe_shared(moe, weights: dict, prefix: str, device) -> None:
    """Pack checkpoint E4M3 projections for the DP and DEP shared FC12 kernels.

    Decode 32-by-32 blocks into BF16 before selecting the new K128 multipliers.
    """
    from .ops.moe.megamoe_shared_expert import megamoe_pack_shared_expert

    got = {}
    for w in ("w1", "w3", "w2"):
        stem = f"{prefix}shared_experts.{w}"
        dense = dequant_shared_block32(
            weights[stem + ".weight"].to(device), weights[stem + ".scale"].to(device)
        )
        q, scale = requantize_shared_block128(dense)
        got[w] = (q, (scale.view(torch.int32) >> 23).byte())
    moe.set_shared(
        megamoe_pack_shared_expert(
            *got["w1"], *got["w3"], *got["w2"], moe.cfg.swiglu_limit, (128, 128)
        )
    )


def load_tp_shared_expert(se, weights: dict, prefix: str, device, tp: int, rank: int) -> None:
    """`se.w13` / `se.w13_s` = this rank's w1 rows then w3 rows, `se.w2` / `se.w2_s` the same rows of w2 as columns,
    with stock's bytes: E4M3 with per-row 1x32 UE8M0 scales, zero padding (unit scales) up to `se.part_p`.

    As stock's loader (`_V41_REQUANT_STEM_TAILS` / `_requantize_dense_stem`), each projection's checkpoint 32x32 blocks
    are dequantized to bf16 and requantized to 128x128 power-of-two tiles before anything is split; the per-row scales
    are those tiles' exponents (stock's `_block128_codes`). The rows are the ones stock's decode path gives this rank
    (`full_tp_shared_expert_weights`): its TP shard is one of `gcd(inter / 128, tp)` (rank % that), and within the shard
    the `rank // that`-th of the equal pieces its replicas split it into. `se.g13` / `se.g2` take the whole shard with
    the tiles' fp32 multipliers (`g13_s` / `g2_s`), as stock's
    `GatedMLP` holds it (gate rows then up rows; w2 by columns)."""
    pp, part = se.part_p, se.part
    inter = part * tp
    shards = math.gcd(inter // _REQUANT_TILE, tp)
    start = (rank % shards) * (inter // shards) + (rank // shards) * part
    g0, gs = (
        (rank % shards) * (inter // shards),
        inter // shards,
    )  # stock's GatedMLP shard of this rank
    t0, ts = g0 // _REQUANT_TILE, gs // _REQUANT_TILE
    # Validate all projections on the host before changing either live layout.
    prepared = {}
    for w in ("w1", "w3", "w2"):
        t = weights[prefix + f"{w}.weight"].to(device)
        if t.dtype != torch.float8_e4m3fn:
            # MV2-EXCEPTION(routing): the shared expert's storage dtype is known only after the weights are read, so it
            # is declined at load; auto still falls back to V1
            raise NoTarget(
                f"the deepseek_v41 TP target does not implement: {prefix}{w}.weight in {t.dtype} (the shared "
                "expert is E4M3 in the checkpoint)"
            )
        # as stock: dequantized on the GPU, requantized on the host (no load-time device temporaries left in the cache)
        expected = (se.w2.shape[0], inter) if w == "w2" else (inter, se.w13.shape[1])
        if t.shape != expected:
            raise ValueError(f"Expected {prefix}{w}.weight shape {expected}")
        prepared[w] = requantize_shared_block128(
            dequant_shared_block32(t, weights[prefix + f"{w}.scale"].to(device)).cpu()
        )

    for t in (se.w13, se.w2):
        t.data.view(torch.uint8).zero_()
    for t in (se.w13_s, se.w2_s):
        t.data.fill_(127)
    for half, w in enumerate(("w1", "w3", "w2")):
        q, tiles = prepared[w]
        q, codes, tiles = (
            q.to(device),
            _tile_codes(tiles).to(device),
            tiles.to(device),
        )  # codes [rows / 128, cols / 32]
        if w == "w2":
            se.g2.data.copy_(q[:, g0 : g0 + gs])
            se.g2_s.data.copy_(tiles[:, t0 : t0 + ts])
            se.w2.data[:, :part].copy_(q[:, start : start + part])
            rows = torch.arange(q.shape[0], device=q.device) // _REQUANT_TILE
            se.w2_s.data[:, : part // BLOCK].copy_(
                codes[rows, start // BLOCK : (start + part) // BLOCK]
            )
        else:
            se.g13.data[half * gs : (half + 1) * gs].copy_(q[g0 : g0 + gs])
            se.g13_s.data[half * ts : (half + 1) * ts].copy_(tiles[t0 : t0 + ts])
            rows = torch.arange(start, start + part, device=q.device)
            se.w13.data[half * pp : half * pp + part].copy_(q[rows])
            se.w13_s.data[half * pp : half * pp + part].copy_(codes[rows // _REQUANT_TILE])


_REQUANT_TILE = 128


def _tile_codes(tiles: torch.Tensor) -> torch.Tensor:
    """FP32 power-of-two 128x128 tile multipliers `[R/128, C/128]` -> their UE8M0 codes, one per 32 columns
    `[R/128, C/32]` (stock's `_block128_codes`)."""
    codes = (tiles.contiguous().view(torch.int32) >> 23) & 0xFF
    return codes.to(torch.uint8).repeat_interleave(_REQUANT_TILE // BLOCK, dim=1)
