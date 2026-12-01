# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight-scale preparation for the ported kernels (no weight bytes are copied or changed).

The split-K kernels (linear_fp8_smallm, wo_a_smallm) read RAW 32x32 UE8M0 block scales: uint8 [N/32, K/32], one
byte per 32x32 block, broadcast in-kernel to each of its rows. TRT-LLM keeps:
  * native MXFP8 Linears (wq_a, wkv, wq_b, index_wq_b, o_b_proj; wq_a||wkv and wq_b||index_wq_b row-concatenated):
    E4M3 bytes unchanged, each 32x32 scale expanded to per-row 1x32 and block_scale_interleave'd to the flat 128x4
    swizzled layout (csa2_weights.expand_mxfp8_scales). The raw scales are recovered exactly: every 32 rows of a
    block carry the same byte, so raw[i, kb] = swizzled[offset(32 * i, kb)] (raw32_from_swizzled checks the other 31).
  * wo_a and the shared expert (gate_up_proj, down_proj): requantized to 128x128 power-of-two scales (FP32 table, or
    SM120's packed UE8M0 int32 layout). The live E4M3 bytes are those of the 128x128 quantization, so the exact
    32x32 description of the live weight is each 128x128 scale repeated over its sixteen 32x32 blocks
    (raw32_from_block128). The kernels then compute on exactly TRT-LLM's live weight values.
  * for the 32 < M <= 128 FlashInfer arms the shared expert also needs the flat swizzled 1x32 layout
    (swizzled_from_raw32); the MXFP8 Linears already have it.

Memory (TP4 rank, per layer): raw scales are N*K/1024 bytes: wq_a||wkv 8.75 KiB, wq_b||index_wq_b 15 KiB, o_b_proj
10 KiB, wo_a 8 KiB, shared gate_up 11.25 KiB + down 5.6 KiB (~59 KiB); the shared expert's swizzled 1x32 scales add
N*K/32 bytes: gate_up 360 KiB + down 180 KiB (only when the 33..128 arms are enabled for it).
Build them once after load (eager, outside capture): api.build_* do it from the live parameters.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def _round_up(a: int, b: int) -> int:
    return (a + b - 1) // b * b


def swizzled_numel(rows: int, kb: int) -> int:
    """Bytes of the flat padded 128x4 interleaved scale layout for [rows, kb] 1x32 scales."""
    return _round_up(rows, 128) * _round_up(kb, 4)


def swizzle_offsets(rows: torch.Tensor, kb: int) -> torch.Tensor:
    """int64 [len(rows), kb]: flat offset of 1x32 scale (row r, block kb) in the 128x4 interleaved layout
    (quant._fp8_quant_kernel's SWIZZLE expression = flashinfer / trtllm block_scale_interleave)."""
    kbp = _round_up(kb, 4)
    r = rows.to(torch.int64)[:, None]
    c = torch.arange(kb, dtype=torch.int64, device=rows.device)[None, :]
    return (r // 128) * (kbp * 128) + (c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + c % 4


def raw32_from_swizzled(scale: torch.Tensor, n: int, k: int, check: bool = True) -> torch.Tensor:
    """Flat swizzled 1x32 UE8M0 scales of an [n, k] weight -> raw 32x32 scales uint8 [n/32, k/32] (contiguous).
    check: verify every row of each 32-row block carries the same bytes (else the weight is not 32x32-scaled)."""
    if n % 32 or k % 32:
        raise ValueError(f"raw 32x32 scales need N, K multiples of 32 (got {n}, {k})")
    kb = k // 32
    flat = scale.reshape(-1).view(torch.uint8)
    if flat.numel() < swizzled_numel(n, kb):
        raise ValueError(f"swizzled scale has {flat.numel()} bytes, [{n}, {kb}] needs {swizzled_numel(n, kb)}")
    dev = flat.device
    if check:
        full = flat[swizzle_offsets(torch.arange(n, device=dev), kb)].view(n // 32, 32, kb)
        if not bool((full == full[:, :1]).all()):
            raise ValueError("1x32 scales differ inside a 32-row block: not a 32x32 block-scaled weight")
        return full[:, 0].contiguous()
    return flat[swizzle_offsets(torch.arange(0, n, 32, device=dev), kb)].contiguous()


def swizzled_from_raw32(raw32: torch.Tensor, n: int) -> torch.Tensor:
    """Raw 32x32 scales uint8 [n/32, k/32] -> flat swizzled 1x32 layout (padding 0) for an [n, k] weight
    (bitwise block_scale_interleave(raw32.repeat_interleave(32, 0)[:n]).reshape(-1))."""
    raw = raw32.view(torch.uint8)
    kb = raw.shape[1]
    rows = torch.arange(n, device=raw.device)
    out = torch.zeros(swizzled_numel(n, kb), dtype=torch.uint8, device=raw.device)
    out[swizzle_offsets(rows, kb).reshape(-1)] = raw[rows // 32].reshape(-1)
    return out


def _ue8m0_bytes(values: torch.Tensor) -> torch.Tensor:
    values = values.float()
    if not bool((torch.isfinite(values) & (values > 0)).all()):
        raise ValueError("block scales must be finite and positive")
    exps = torch.log2(values)
    if not bool(((exps == exps.round()) & (exps >= -127) & (exps <= 127)).all()):
        raise ValueError("block scales are not UE8M0 powers of two")
    return (exps.round() + 127).to(torch.uint8)


def raw32_from_block128(table: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """FP32 power-of-two 128x128 block scales [ceil(n/128), ceil(k/128)] (or [..., n/128, k/128] with leading group
    dims folded into n) -> raw 32x32 UE8M0 uint8 [n/32, k/32]: each 128x128 scale over its sixteen 32x32 blocks."""
    if n % 32 or k % 32:
        raise ValueError(f"raw 32x32 scales need N, K multiples of 32 (got {n}, {k})")
    t = table.reshape(-1, table.shape[-1])
    if t.shape != ((n + 127) // 128, (k + 127) // 128):
        raise ValueError(f"128x128 scale table {tuple(table.shape)} does not tile [{n}, {k}]")
    enc = _ue8m0_bytes(t)
    return enc.repeat_interleave(4, 0)[: n // 32].repeat_interleave(4, 1)[:, : k // 32].contiguous()


def block128_table(weight_scale: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """FP32 [ceil(n/128), ceil(k/128)] table of an FP8 block-scale Linear (raw FP32 grid or SM120's packed UE8M0
    int32 layout), as ops/fp8_shared_decode.block_scale_table reads it."""
    from ..fp8_shared_decode import block_scale_table

    return block_scale_table(weight_scale, n, k)


@dataclass(frozen=True)
class Fp8Weight:
    """An E4M3 [N, K] weight with its raw 32x32 scales (split-K kernels) and, optionally, its flat swizzled 1x32
    scales (FlashInfer arms). All three may be views of live parameters."""

    weight: torch.Tensor
    scale32: torch.Tensor
    scale_swz: torch.Tensor | None = None

    @property
    def n(self) -> int:
        return self.weight.shape[0]

    @property
    def k(self) -> int:
        return self.weight.shape[1]

    def rows(self, start: int, end: int) -> "Fp8Weight":
        """Row view [start, end) (start, end multiples of 32; the swizzled view needs multiples of 128)."""
        if start % 32 or end % 32:
            raise ValueError("row views of a 32x32-scaled weight must align to 32 rows")
        swz = None
        if self.scale_swz is not None and start % 128 == 0 and (end % 128 == 0 or end == self.n):
            per = _round_up(self.k // 32, 4) * 128
            swz = self.scale_swz.reshape(-1)[(start // 128) * per : (_round_up(end, 128) // 128) * per]
        return Fp8Weight(self.weight[start:end], self.scale32[start // 32 : end // 32], swz)


def from_mxfp8(weight: torch.Tensor, weight_scale: torch.Tensor) -> Fp8Weight:
    """A native MXFP8 Linear's (weight [N, K] E4M3, 1-D swizzled 1x32 scales) -> Fp8Weight (raw recovered, the
    swizzled scales kept as the live parameter)."""
    if weight.dim() != 2 or weight.dtype != torch.float8_e4m3fn or not weight.is_contiguous():
        raise ValueError("expected a contiguous E4M3 [N, K] weight")
    n, k = weight.shape
    raw = raw32_from_swizzled(weight_scale, n, k)
    return Fp8Weight(weight, raw, weight_scale.reshape(-1).view(torch.uint8))


def from_block128(weight: torch.Tensor, weight_scale: torch.Tensor, with_swizzled: bool = False) -> Fp8Weight:
    """An FP8 block-scale (128x128) Linear's live (weight [N, K] E4M3, scale) -> Fp8Weight."""
    if weight.dim() != 2 or weight.dtype != torch.float8_e4m3fn or not weight.is_contiguous():
        raise ValueError("expected a contiguous E4M3 [N, K] weight")
    n, k = weight.shape
    raw = raw32_from_block128(block128_table(weight_scale, n, k), n, k)
    return Fp8Weight(weight, raw, swizzled_from_raw32(raw, n) if with_swizzled else None)


def wo_a_weight(o_a_proj: torch.Tensor, block_scale: torch.Tensor) -> Fp8Weight:
    """CSA2 grouped wo_a: o_a_proj [G, R, Din] E4M3 (the live, 128x128-requantized bytes) and its power-of-two
    128x128 scales [G, R/128, Din/128] (module._o_a_proj_block_scale) -> Fp8Weight over [G*R, Din]."""
    if o_a_proj.dim() != 3 or not o_a_proj.is_contiguous() or o_a_proj.dtype != torch.float8_e4m3fn:
        raise ValueError("expected a contiguous E4M3 [G, R, Din] o_a_proj")
    g, r, din = o_a_proj.shape
    if tuple(block_scale.shape) != (g, r // 128, din // 128):
        raise ValueError(f"wo_a block scale {tuple(block_scale.shape)} != {(g, r // 128, din // 128)}")
    raw = torch.cat([raw32_from_block128(block_scale[i], r, din) for i in range(g)]).contiguous()
    return Fp8Weight(o_a_proj.view(g * r, din), raw, None)
