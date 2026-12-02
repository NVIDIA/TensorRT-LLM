# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native routed-MoE prefill kernels (csrc/czieMoeMxPrefill*.{h,cu,cpp}) on the E4M3 x E2M1 block-scaled MMA of
sm_120 (``mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32 .e4m3.e2m1`` with the stored
UE8M0 weight scale; weights by TMA ``16U4_ALIGN16B`` + ``SWIZZLE_128B``, ``ldmatrix .b8x16.b4x16_p64``; weight
scales read in place from TRT-LLM's 128x4-swizzled blocks, one 4-byte word per weight row and BK = 128 step).

Ported from czie main 04989526:
* ``czie_moe_mx_w13``: ``moe_fp4_native_ws.w13_native_ws`` at its served choice, ``w13_ws_epi_kernel<64, 3,
  HAND, RCP>`` (idea 725 mode 3: persistent, one producer warp, 8 consumer warps, 4 epilogue warps, exact
  reciprocal quant). torch.equal czie's Triton w13 (``prefill_mx.mx_grouped_gemm`` dual at BM 64) at the same
  tile table: same items, same MMA sequence per element, same ``_swiglu_q_tile`` epilogue.
* ``czie_moe_mx_w2_chunk``: ``moe_fp4_native_w2.w2_chunk`` (idea 623, ``w2_ws_kernel<128, 3, 8>``, evict 5 =
  partial store L2 evict_last + weight TMA L2 evict_first). torch.equal the Triton chunk partial.
* ``czie_moe_mx_prepare``: encodes and uploads the TMA descriptors of one layer's weights (global memory, cached
  by weight pointer; czie built them on the first call). Must run outside CUDA-graph capture.

Not ported (off in main or superseded there): ``moe_fp4_native.w13_native`` (non-persistent w13, idea 420), the
``w13_ws_kernel`` / epilogue modes 0..2, the w2 cfg arms other than 0, and the ``ctas`` / ``evict`` overrides
(one CTA per SM and evict 5 are fixed in the binding).
"""

from __future__ import annotations

import torch

BM = 64  # pair rows per tile (both kernels)
BK = 128
W13_BN = 64  # w13 h columns per item (BN of w1 + BN of w3)
W2_BN = 128  # w2 output columns per item


_OP_NAMES = ("czie_moe_mx_w13", "czie_moe_mx_w2_chunk", "czie_moe_mx_prepare")
_available = None


def _ops():
    from ...native import native_ops

    return native_ops


def available() -> bool:
    """Whether the target library carries the native ops (else every GEMM stays on its bitwise-equal Triton tile)."""
    global _available
    if _available is None:
        try:
            ops = _ops()
            _available = all(hasattr(ops, name) for name in _OP_NAMES)
        except Exception:  # library not built / not loadable: the Triton tiles serve
            _available = False
    return _available


def device_supported(t: torch.Tensor) -> bool:
    return t.is_cuda and torch.cuda.get_device_capability(t.device)[0] == 12 and available()


def _swizzled_rows(s: torch.Tensor, w: torch.Tensor) -> bool:
    """s is the swizzled scale operand of w the native kernels read (prefill_mx.scales_swizzled, plus N a whole
    number of 128-row tiles and the expert stride = the weight's, in scale bytes)."""
    from .prefill_mx import scales_swizzled

    _, n, kh = w.shape
    if s.dim() != 2 or n % 128 or not scales_swizzled(s, w):
        return False
    ks = 2 * kh // 32
    return s.stride(0) == (w.stride(0) // kh) * ks


def w13_supported(xq: torch.Tensor, w1: torch.Tensor, s1: torch.Tensor, bm: int) -> bool:
    """Shapes the native w13 serves: BM 64 tiles, N % 128 == 0 (N % 64 for the tiles, 128 for the scale row tiles),
    K % 128 == 0, swizzled scales (TRT-LLM's 128x4 blocks; raw scales stay on Triton), CUDA sm_12x."""
    if bm != BM or not device_supported(xq):
        return False
    _, n, kh = w1.shape
    return n % W13_BN == 0 and (2 * kh) % BK == 0 and _swizzled_rows(s1, w1)


def w2_supported(hq: torch.Tensor, w2: torch.Tensor, s2: torch.Tensor, bm: int, dc: int) -> bool:
    """Shapes the native w2 chunk serves: BM 64 tiles, K % 128 == 0, (K/32) % 4 == 0, BN 128 divides the chunk,
    swizzled scales."""
    if bm != BM or not device_supported(hq):
        return False
    _, n, kh = w2.shape
    k = 2 * kh
    return k % BK == 0 and (k // 32) % 4 == 0 and dc % W2_BN == 0 and n % W2_BN == 0 and _swizzled_rows(s2, w2)


def w13_native_ws(xq, xs, rows, tiles, n_tiles, w1, s1, w3, s3, wsel, limit):
    """-> (hq E4M3 [P, I], hs uint8 [P, I/32]); P = rows.shape[0] (rows of other ranks' pairs past n_pairs are left
    unwritten). tiles: route_device's w13 table at BM 64. w1 / w3 uint8 [E, I, K/2] (rows contiguous, a common
    expert stride of ES rows: row-slice views of TRT-LLM's fused w3_w1 stack are fine) and s1 / s3 their swizzled
    scales uint8 [E, I * K/32] (expert stride ES * K/32 bytes: weights.MoeFp4Weights; w13_supported)."""
    p = rows.shape[0]
    n = w1.shape[1]
    out = torch.empty(p, n, dtype=torch.float8_e4m3fn, device=xq.device)
    out_s = torch.empty(p, n // 32, dtype=torch.uint8, device=xq.device)
    _ops().czie_moe_mx_w13(xq.view(torch.uint8), xs.view(torch.uint8), rows, tiles, int(n_tiles),
                           w1.view(torch.uint8), s1.view(torch.uint8), w3.view(torch.uint8), s3.view(torch.uint8),
                           wsel, out.view(torch.uint8), out_s, float(limit))
    return out, out_s


def w2_chunk(hq, hs, tiles, n_tiles, w2, s2, out, nb0, nbc):
    """out[:, :nbc * 128] (FP32, row stride out.shape[1]) = the K-partial of w2 N-blocks nb0 .. nb0 + nbc - 1.
    s2: w2's swizzled scales uint8 [E, N * K/32] (w2_supported)."""
    _ops().czie_moe_mx_w2_chunk(hq.view(torch.uint8), hs.view(torch.uint8), tiles, int(n_tiles),
                                w2.view(torch.uint8), s2.view(torch.uint8), out, int(nb0), int(nbc))
    return out


def prepare_maps(w1: torch.Tensor, w3: torch.Tensor, w2: torch.Tensor) -> None:
    """Build the layer's TMA descriptors now (outside capture): w1 / w3 at BN 64 and w2 at BN 128."""
    _ops().czie_moe_mx_prepare(w1.view(torch.uint8), w3.view(torch.uint8), w2.view(torch.uint8))
