# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared experts with native K32 scales or the SM103 block-128 layout."""

import math

import torch
from torch import nn

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.shared_expert_fp8 import (
    deep_gemm_weight_scale,
    k64_prefill_supported,
    requantize_block128,
    shared_expert_fp8_deep_gemm,
    shared_expert_fp8_deep_gemm_prequant,
    shared_expert_k32,
)
from tensorrt_llm.quantization.utils.fp8_block_scales import k32_shared_piece, pack_k32_scales

from .fp8_weights import BLOCK, checkpoint_projection
from .loaders import dequant_block32
from .ops.moe.shared_expert_lowm import shared_expert_lowm, shared_expert_lowm_serves

# SMs of the shared expert's DeepGEMM grid beside an SM107 MegaMoE launch: a full grid would hold every SM as the
# MegaMoE launch starts and delay the next attention entry. Launch geometry only: the same bits.
SHARED_EXPERT_SM107_MEGAMOE_SMS = 48


class K32SharedExpert(nn.Module):
    """Keep one DeepGEMM shard and, under TP, the rank's smaller BF16 decode piece; on SM107 also its per-row K32
    codes in the R128c4 layout (`r13` / `r2`) for `shared_expert_k32`'s prefill shared expert."""

    def __init__(self, dim: int, inter: int, limit: float, tp: int = 1) -> None:
        super().__init__()
        if tp < 1 or dim % 128 or inter % 128 or inter % (BLOCK * tp):
            raise ValueError("Shared expert dimensions must fit the K128 GEMMs and K32 TP split")
        self.limit = limit
        self.tp = tp
        self.shards = math.gcd(inter // 128, tp)
        self.replicas = tp // self.shards
        width = inter // self.shards

        def projection(n: int, k: int) -> tuple[nn.Parameter, nn.Parameter]:
            weight = torch.empty(n, k, dtype=torch.float8_e4m3fn)
            sf = torch.empty_strided((n, k // 128), (1, n), dtype=torch.int32)
            return nn.Parameter(weight, requires_grad=False), nn.Parameter(sf, requires_grad=False)

        self.w13, self.sf13 = projection(2 * width, dim)
        self.w2, self.sf2 = projection(dim, width)
        self.piece = None
        self.r13 = self.r2 = None

    @torch.no_grad()
    def load(self, weights: dict, prefix: str, device, rank: int = 0) -> None:
        """Load the two row shards and the corresponding columns of the down projection."""
        if not 0 <= rank < self.tp:
            raise ValueError(f"Invalid shared expert rank {rank} for TP{self.tp}")
        hidden, width = self.w2.shape
        start = rank % self.shards * width
        rows = slice(start, start + width)
        blocks = slice(start // BLOCK, (start + width) // BLOCK)
        dev = torch.device(device)
        prefill = dev.type == "cuda" and k64_prefill_supported(
            dev.index if dev.index is not None else torch.cuda.current_device()
        )
        row_codes = []
        for half, name in enumerate(("w1", "w3")):
            w, codes = checkpoint_projection(weights, prefix + name, device)
            if w.shape != (width * self.shards, hidden):
                raise ValueError(f"{prefix}{name}: unexpected shape {w.shape}")
            dst = slice(half * width, (half + 1) * width)
            self.w13[dst].copy_(w[rows])
            self.sf13[dst].copy_(pack_k32_scales(codes[blocks]))
            if prefill:
                row_codes.append(codes[blocks].repeat_interleave(BLOCK, 0))
        w, codes = checkpoint_projection(weights, prefix + "w2", device)
        if w.shape != (hidden, width * self.shards):
            raise ValueError(f"{prefix}w2: unexpected shape {w.shape}")
        self.w2.copy_(w[:, rows])
        self.sf2.copy_(pack_k32_scales(codes[:, blocks]))
        if prefill:
            # the prefill shared expert's R128c4 copies of the per-row K32 codes (the same scales, another layout)
            r13 = torch.ops.trtllm.block_scale_interleave(torch.cat(row_codes).contiguous())
            r2 = torch.ops.trtllm.block_scale_interleave(
                codes[:, blocks].repeat_interleave(BLOCK, 0).contiguous()
            )
            if self.r13 is None:
                self.r13, self.r2 = r13, r2
            else:
                # A captured graph still reads the original buffers.
                self.r13.copy_(r13)
                self.r2.copy_(r2)
        if self.tp > 1:
            piece = k32_shared_piece(
                self.w13, self.sf13, self.w2, self.sf2, rank // self.shards, self.replicas
            )
            if self.piece is None:
                self.piece = piece
            else:
                # A captured graph still reads the original buffers.
                for cached, source in zip(self.piece, piece):
                    cached.copy_(source)

    def forward_fp8(self, a: torch.Tensor, a_sf: torch.Tensor) -> torch.Tensor:
        return shared_expert_k32(
            a, self.w13, self.sf13, self.w2, self.sf2, self.limit, a_sf, r13=self.r13, r2=self.r2
        )

    def piece_serves(self, x: torch.Tensor, fp8_1x128=None) -> bool:
        """Whether `forward` runs `x` on this rank's decode piece (`shared_expert_lowm`)."""
        return fp8_1x128 is None and self.piece is not None and shared_expert_lowm_serves(x)

    def forward(
        self,
        x: torch.Tensor,
        fp8_1x128=None,
        max_sms: int | None = None,
        release_at_exit: bool = False,
    ) -> torch.Tensor:
        """`max_sms` caps the DeepGEMM grid (fixed at load; the same bits as the full grid); `release_at_exit`: the
        piece's last launch releases its dependents only at its completion."""
        if fp8_1x128 is not None:
            y = self.forward_fp8(*fp8_1x128)
        elif self.piece_serves(x):
            return shared_expert_lowm(x, *self.piece, self.limit, release_at_exit=release_at_exit)
        else:
            y = shared_expert_k32(
                x, self.w13, self.sf13, self.w2, self.sf2, self.limit, max_sms=max_sms
            )
        # The TP all-reduce sums every replica of a full shard, but each decode piece only once.
        if self.replicas != 1:
            y *= 1.0 / self.replicas
        return y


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


def load_shared_expert_fp8(
    shared: SharedExpertFp8 | K32SharedExpert, weights: dict, prefix: str, device
) -> None:
    """Load the replicated expert from the checkpoint's gate, up and down projections."""
    if isinstance(shared, K32SharedExpert):
        shared.load(weights, prefix + "shared_experts.", device)
        return
    sh = {
        w: dequant_block32(
            weights[prefix + f"shared_experts.{w}.weight"].to(device),
            weights[prefix + f"shared_experts.{w}.scale"].to(device),
        )
        for w in ("w1", "w2", "w3")
    }
    for (wq, sq), src in (
        (("w13", "s13"), torch.cat([sh["w1"], sh["w3"]], 0)),
        (("w2", "s2"), sh["w2"]),
    ):
        q, sc = requantize_block128(src)
        getattr(shared, wq).data.copy_(q)
        getattr(shared, sq).data.copy_(sc)
