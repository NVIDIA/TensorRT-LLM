# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark drafter's q | k | v projection on the split-4 MXFP8 GEMV, with the q / k RMSNorm + NeoX RoPE and the
block's paged K / V append in its epilogue (kernels/gemm/m31_mx_gemv_qk_norm_rope_kernel).

One launch replaces the drafter layer's `qkv_proj(x)` (on a target's plain split-4 MXFP8 GEMV with contiguous k-tile
ranges per rank), ops/dspark/dspark_qk_norm_rope's q / k norm + RoPE and flashinfer's append_paged_kv_cache of the
block's K / V, bit for bit. Compiles happen outside CUDA-graph capture (`precompile` at load, or a first eager call).
"""

from __future__ import annotations

import threading
from typing import Dict, Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

HEAD_DIM = 128  # capacity: fixed: the head width of the epilogue (one 128-row tile per head)
ROTARY_DIM = 64  # capacity: fixed: the NeoX rotary dims
MAX_TOKENS = 8  # capacity: fixed: the MMA's token columns
MAX_RING = 12  # the weight ring's stages at most (shrunk to fit shared memory)
_SMEM_LIMIT = 220 * 1024  # capacity: fixed: the device's shared-memory limit

_lock = threading.Lock()
_compiled: Dict[tuple, object] = {}
_PLACEHOLDERS: Dict[torch.device, torch.Tensor] = {}


def _arg(t: torch.Tensor, align: int = 16):
    from cutlass.cute.runtime import from_dlpack

    return from_dlpack(t.detach(), assumed_align=align).mark_layout_dynamic(leading_dim=t.dim() - 1)


def _zeros(device) -> torch.Tensor:
    t = _PLACEHOLDERS.get(device)
    if t is None:
        t = _PLACEHOLDERS[device] = torch.zeros(16, dtype=torch.int32, device=device)
    return t


def config(n: int, k: int) -> Optional[int]:
    """The weight ring of an [N, K] weight the kernel serves, or None: N whole heads, K split over the 4 cluster ranks
    in whole 128-column tiles, the A operand and its scales fitting TMEM, the CTA fitting shared memory."""
    from ...kernels.gemm import m31_mx_gemv_qk_norm_rope_kernel as kernel

    if n % HEAD_DIM != 0 or k % (kernel.CTA_K * kernel.SPLIT) != 0:
        return None
    tiles = k // kernel.CTA_K // kernel.SPLIT
    if kernel.tmem_cols(tiles) > 512:
        return None
    ring = min(MAX_RING, tiles)
    while ring > 2 and kernel.smem_bytes(ring, tiles) > _SMEM_LIMIT:
        ring -= 1
    return ring if kernel.smem_bytes(ring, tiles) <= _SMEM_LIMIT else None


def _compile(n: int, k: int, ring: int, args: tuple, m: int, stream, scalars: tuple):
    import cutlass.cute as cute

    from ...kernels.gemm import m31_mx_gemv_qk_norm_rope_kernel as kernel

    key = (n, k, ring)
    with _lock:
        fn = _compiled.get(key)
        if fn is None:
            fn = _compiled[key] = cute.compile(
                kernel.m31_mx_gemv_qk_norm_rope, *args, m, n, k, ring, stream, *scalars
            )
    return fn


def _views(x, weight, weight_scale, qkv) -> tuple:
    return (
        _arg(weight.view(torch.uint8)),
        _arg(weight_scale.view(torch.uint8).reshape(-1)),
        _arg(qkv.view(-1)),
        _arg(x.view(torch.int32).reshape(-1)),
    )


def _stream(device):
    import cuda.bindings.driver as cuda_driver

    return cuda_driver.CUstream(torch.cuda.current_stream(device).cuda_stream)


def _launch(x, weight, weight_scale, qkv, scalars: tuple, ring: int) -> None:
    m, k = x.shape
    n = weight.shape[0]
    args = _views(x, weight, weight_scale, qkv)
    stream = _stream(x.device)
    fn = _compiled.get((n, k, ring))
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "m31_mx_gemv_qk_norm_rope must compile outside CUDA-graph capture first"
            )
        fn = _compile(n, k, ring, args, m, stream, scalars)
    fn(*args, m, stream, *scalars)


def _scalars(
    q, k, positions, cos_sin, q_weight, k_weight, append, eps, q_size, kv_size, device
) -> tuple:
    """The kernel's epilogue operands. Without an append the epilogue still reads (and discards) the index tables:
    they point at zeros."""
    zeros = _zeros(device).data_ptr()
    cache, tables = (append[0], append[1:]) if append is not None else (None, None)
    return (
        q.data_ptr(),
        k.data_ptr(),
        cache.data_ptr() if cache is not None else 0,
        *((t.data_ptr() for t in tables) if tables is not None else (zeros,) * 4),
        positions.data_ptr(),
        cos_sin.data_ptr(),
        q_weight.data_ptr(),
        k_weight.data_ptr(),
        cos_sin.stride(0),
        cache.stride(0) if cache is not None else 0,
        cache.shape[3] if cache is not None else 1,
        q_size // HEAD_DIM,
        kv_size // HEAD_DIM,
        1 if cache is not None else 0,
        float(eps),
    )


def precompile(
    weight: torch.Tensor, weight_scale: torch.Tensor, m: int, q_size: int, kv_size: int
) -> bool:
    """Compile, without launching, the kernel an M-row call against `weight` takes (outside capture). Returns
    whether such a call is served."""
    n, k = weight.shape
    ring = config(n, k)
    if (
        ring is None
        or not 0 < m <= MAX_TOKENS
        or n != q_size + 2 * kv_size
        or not weight.is_contiguous()
        or weight.data_ptr() % 16 != 0
    ):
        return False
    if (n, k, ring) in _compiled:
        return True
    dev = weight.device
    x = torch.zeros(m, k, dtype=torch.bfloat16, device=dev)
    qkv = torch.empty(m, n, dtype=torch.bfloat16, device=dev)
    q = torch.empty(m, q_size, dtype=torch.bfloat16, device=dev)
    kk = torch.empty(m, kv_size, dtype=torch.bfloat16, device=dev)
    pos = torch.zeros(m, dtype=torch.int32, device=dev)
    cos_sin = torch.zeros(1, ROTARY_DIM, dtype=torch.float32, device=dev)
    w = torch.zeros(HEAD_DIM, dtype=torch.bfloat16, device=dev)
    scalars = _scalars(q, kk, pos, cos_sin, w, w, None, 1e-6, q_size, kv_size, dev)
    _compile(n, k, ring, _views(x, weight, weight_scale, qkv), m, _stream(dev), scalars)
    return True


def _served(x, weight, q_size, kv_size, q_weight, k_weight, positions, cos_sin, append) -> bool:
    m = x.shape[0] if x.dim() == 2 else 0
    hd = HEAD_DIM
    if (
        x.dtype != torch.bfloat16
        or x.dim() != 2
        or not 0 < m <= MAX_TOKENS
        or not x.is_contiguous()
        or x.data_ptr() % 16 != 0
        or weight.dtype != torch.float8_e4m3fn
        # The weight's tensor map takes a packed row pitch from its shape.
        or not weight.is_contiguous()
        or weight.data_ptr() % 16 != 0
        or q_size % hd != 0
        or kv_size % hd != 0
        or weight.shape != (q_size + 2 * kv_size, x.shape[1])
        or positions.dtype != torch.int32
        or positions.dim() != 1
        or positions.shape[0] != m
        or not positions.is_contiguous()
        or cos_sin.dtype != torch.float32
        or cos_sin.dim() != 2
        or cos_sin.shape[1] != ROTARY_DIM
        or cos_sin.stride(1) != 1
        or any(
            w.dtype != torch.bfloat16 or w.shape != (hd,) or not w.is_contiguous()
            for w in (q_weight, k_weight)
        )
    ):
        return False
    if append is not None:
        cache, bidx, apos, kvi, kvp = append
        if (
            cache.dtype != torch.bfloat16
            or cache.dim() != 5
            or not cache.is_contiguous()
            or cache.shape[1] != 2
            or cache.shape[2] != kv_size // hd
            or cache.shape[4] != hd
            or any(
                t.dtype != torch.int32 or t.dim() != 1 or not t.is_contiguous()
                for t in (bidx, apos, kvi, kvp)
            )
            or bidx.shape[0] != m
            or apos.shape[0] != m
        ):
            return False
    return config(*weight.shape) is not None


def _unswizzle(sf: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """The UE8M0 bytes [rows, K / 32] of 128x4-swizzled scales (512-byte atom per 128 rows x 128 columns, row r at
    byte (r % 32) * 16 + (r // 32) * 4 of its atom)."""
    tiles_r, tiles_k = -(-rows // 128), k // 128
    atoms = (
        sf.view(torch.uint8).reshape(-1)[: tiles_r * tiles_k * 512].view(tiles_r, tiles_k, 32, 4, 4)
    )
    return atoms.permute(0, 3, 2, 1, 4).reshape(tiles_r * 128, tiles_k * 4)[:rows]


def _dequant(codes: torch.Tensor, sf_bytes: torch.Tensor) -> torch.Tensor:
    scale = torch.exp2(sf_bytes.float() - 127.0).repeat_interleave(32, dim=1)
    return codes.float() * scale


def _quantize_rows(x: torch.Tensor) -> torch.Tensor:
    """bf16 rows -> dequantized MXFP8 (per 32 columns: the scale 2^ceil(log2(amax / 448)), E4M3 RN codes), fp32."""
    m, k = x.shape
    blocks = x.float().view(m, k // 32, 32)
    amax = blocks.abs().amax(-1, keepdim=True)
    exp = torch.ceil(torch.log2((amax / 448.0).clamp_min(2.0**-126))).clamp(max=127)
    scale = torch.exp2(exp)
    codes = torch.where(amax > 0, blocks / scale, torch.zeros_like(blocks)).to(torch.float8_e4m3fn)
    return (codes.float() * scale).view(m, k)


class M31MxGemvQkNormRope(OpWrapper):
    """`qkv = x @ W^T` for a bf16 `x` [M <= 8, K] (quantized to MXFP8 in the kernel) and an MXFP8 `weight`
    [q_size + 2 kv_size, K] (E4M3, 128x4-swizzled UE8M0 `weight_scale`), then the per-head q / k RMSNorm (`eps`,
    bf16 `q_weight` / `k_weight` [128]) and NeoX RoPE over the leading 64 dims (fp32 cos | sin rows `cos_sin`
    [P, 64] at int32 `positions`). Returns (qkv [M, N], q [M, q_size], k [M, kv_size]), all bf16. `append` = (bf16
    paged HND cache [pages, 2, NKV, PS, 128], int32 batch indices, append positions, kv_indices, kv_indptr) also
    writes each row's k and v into the cache as flashinfer's append_paged_kv_cache would. None (nothing launched) for
    operands it does not serve."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="drafter qkv at tp8 (8 q heads, 1 kv head), one request of 7 rows, append",
            spec=dict(m=7, q_heads=8, kv_heads=1, k=6144, append=True),
        ),
        Cell(
            why="drafter qkv at tp8, 8 rows (every token column), no append",
            spec=dict(m=8, q_heads=8, kv_heads=1, k=6144, append=False),
        ),
    )

    note = """
    The qkv rows are the split-4 MXFP8 GEMV's (contiguous k-tile range per rank, partials summed in rank order), and
    q / k the bf16 RMSNorm + RoPE arithmetic of ops/dspark/dspark_qk_norm_rope; the test checks them bit for bit against
    those kernels and flashinfer. `reference` dequantizes both operands, multiplies in fp32 and runs the norm and the
    rotation in fp32 (the test's band covers the roundings).
    """

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        q_size: int,
        kv_size: int,
        eps: float,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        positions: torch.Tensor,
        cos_sin: torch.Tensor,
        append: Optional[tuple] = None,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if not _served(x, weight, q_size, kv_size, q_weight, k_weight, positions, cos_sin, append):
            return None
        m, dev = x.shape[0], x.device
        qkv = torch.empty(m, weight.shape[0], dtype=torch.bfloat16, device=dev)
        q = torch.empty(m, q_size, dtype=torch.bfloat16, device=dev)
        k = torch.empty(m, kv_size, dtype=torch.bfloat16, device=dev)
        scalars = _scalars(
            q, k, positions, cos_sin, q_weight, k_weight, append, eps, q_size, kv_size, dev
        )
        _launch(x, weight, weight_scale, qkv, scalars, config(*weight.shape))
        return qkv, q, k

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        q_size: int,
        kv_size: int,
        eps: float,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        positions: torch.Tensor,
        cos_sin: torch.Tensor,
        append: Optional[tuple] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """fp32 product of the dequantized operands, then fp32 RMSNorm and NeoX RoPE; writes the cache like the op."""
        n, kdim = weight.shape
        w = _dequant(weight.view(torch.float8_e4m3fn), _unswizzle(weight_scale, n, kdim))
        qkv32 = _quantize_rows(x) @ w.t()
        qkv = qkv32.to(torch.bfloat16)
        half = ROTARY_DIM // 2
        cos = cos_sin[positions.long(), :half].float()
        sin = cos_sin[positions.long(), half:].float()

        def norm_rope(rows: torch.Tensor, weight_: torch.Tensor) -> torch.Tensor:
            h = rows.float().view(rows.shape[0], -1, HEAD_DIM)
            h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * weight_.float()
            x1, x2 = h[..., :half].clone(), h[..., half:ROTARY_DIM].clone()
            h[..., :half] = x1 * cos[:, None] - x2 * sin[:, None]
            h[..., half:ROTARY_DIM] = x2 * cos[:, None] + x1 * sin[:, None]
            return h.reshape(rows.shape[0], -1).to(torch.bfloat16)

        q = norm_rope(qkv[:, :q_size], q_weight)
        k = norm_rope(qkv[:, q_size : q_size + kv_size], k_weight)
        if append is not None:
            cache, bidx, apos, kvi, kvp = append
            ps = cache.shape[3]
            page = kvi[(kvp[bidx.long()] + apos // ps).long()].long()
            slot = (apos % ps).long()
            nkv = kv_size // HEAD_DIM
            cache[page, 0, :, slot] = k.view(-1, nkv, HEAD_DIM)
            cache[page, 1, :, slot] = qkv[:, q_size + kv_size :].view(-1, nkv, HEAD_DIM)
        return qkv, q, k


m31_mx_gemv_qk_norm_rope = M31MxGemvQkNormRope()
