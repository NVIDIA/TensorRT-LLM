# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A decode step's K/V append into the paged FP8 cache and its queries as e4m3, in one launch.

The front half of the global layers' split-KV decode attention (``global_decode_splitkv``):
for every request ``b`` and key-value head ``h`` it writes token ``kv_lens[b] - 1``'s key
and value into the cache pages the request's block-offset row names -- the bytes the
TRT-LLM attention op's ``applyBiasRopeUpdateKVCacheV2`` writes for a NoPE layer -- and the
head group's queries as e4m3 for the CuTe decode kernel. With ``zero_out`` it also zeroes
the request's output row, which the kernel's two-split atomic reduction adds into.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper


@triton.jit
def _decode_append_q8_kernel(
    QKV,
    CACHE,
    BO,
    KV_LENS,
    Q_OUT,
    OUT,
    KV_SCALE_ORIG_QUANT,
    stride_qkv,
    stride_bo_seq,
    stride_bo_kv,
    stride_out,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    HAS_KV_SCALE: tl.constexpr,
    ZERO_OUT: tl.constexpr,
):
    """Grid (B, H_KV): store token kv_len - 1 of request b, KV head h, into the fp8 paged
    cache, write the head group's queries as e4m3, optionally zero its output."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    G: tl.constexpr = H_Q // H_KV
    pos = tl.load(KV_LENS + b) - 1
    blk = pos // PAGE
    k_page = tl.load(BO + b * stride_bo_seq + blk).to(tl.int64)
    v_page = tl.load(BO + b * stride_bo_seq + stride_bo_kv + blk).to(tl.int64)
    offs_d = tl.arange(0, D)
    offs_g = tl.arange(0, G)
    row = QKV + b.to(tl.int64) * stride_qkv
    q = tl.load(row + (h * G + offs_g)[:, None] * D + offs_d[None, :])
    k = tl.load(row + (H_Q + h) * D + offs_d)
    v = tl.load(row + (H_Q + H_KV + h) * D + offs_d)
    if HAS_KV_SCALE:
        scale = tl.load(KV_SCALE_ORIG_QUANT)
        q = q.to(tl.float32) * scale
        k = k.to(tl.float32) * scale
        v = v.to(tl.float32) * scale
    slot = (h * PAGE + pos % PAGE) * D + offs_d
    tl.store(CACHE + k_page * (H_KV * PAGE * D) + slot, k.to(CACHE.dtype.element_ty))
    tl.store(CACHE + v_page * (H_KV * PAGE * D) + slot, v.to(CACHE.dtype.element_ty))
    heads = (b.to(tl.int64) * H_Q + h * G + offs_g)[:, None] * D + offs_d[None, :]
    tl.store(Q_OUT + heads, q.to(Q_OUT.dtype.element_ty))
    if ZERO_OUT:
        out = b.to(tl.int64) * stride_out + (h * G + offs_g)[:, None] * D + offs_d[None, :]
        tl.store(OUT + out, tl.zeros((G, D), dtype=OUT.dtype.element_ty))


class DecodeAppendQ8(OpWrapper):
    """Append one token per request to the paged FP8 KV cache; queries to e4m3.

    ``qkv`` is the fused BF16 operand ``[B, (H + 2G) * D]`` (queries, keys, values; one
    row per request). ``cache`` is the layer's pool view ``[half pages, G, page, D]`` in
    e4m3 (the KV cache manager V2's HND half pages: a K half page and its V half page are
    two entries); ``block_offsets`` is the requests' ``[B, 2, max_blocks]`` int32 rows of
    that pool (row 0 the K entries, row 1 the V entries); ``kv_lens`` the int32 device
    lengths including this step's token. Writes ``cache`` at the token's slot, ``q_out``
    ``[B, H, D]`` e4m3, and with ``zero_out`` zeroes ``out[:B]``. ``kv_scale`` is the FP8
    KV scale tensor (``kv_scale_orig_quant``) multiplied into Q, K and V when
    ``has_kv_scale``. Returns ``q_out``.

    Fusion boundary: the pre-attention prep producing ``qkv`` and the decode kernel reading
    the cache, ``q_out`` and ``out`` are outside.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = tuple(
        Cell(
            why=f"{batch} request(s) appending token {kv} "
            + (
                "(a fresh sequence: page 0, slot 0)"
                if kv == 1
                else "(a page boundary: the first slot of page 64)"
                if kv == 2049
                else "(the workload's 141,632-token KV: the last slot of a page)"
            ),
            spec=dict(batch=batch, kv=kv),
        )
        for batch in (1, 2, 13, 32)
        for kv in (1, 2049, 141632)
    )

    note = """
    The bytes written equal the TRT-LLM attention op's KV append on a NoPE layer (no RoPE,
    the layer's FP8 scale); the dep8 decode parity test compares the two on the same cache.
    The queries' e4m3 rounding is the cast the trtllm-gen path applies before its FMHA.
    Requests of one call may share a page only if their slots differ (padding dummies of
    a CUDA-graph batch repeat one request id and write the same slot with the same bytes).
    No PDL: the step's first attention kernel follows a GEMM whose output it reads.
    """

    def __call__(
        self,
        qkv: torch.Tensor,
        cache: torch.Tensor,
        block_offsets: torch.Tensor,
        kv_lens: torch.Tensor,
        q_out: torch.Tensor,
        out: Optional[torch.Tensor],
        kv_scale: Optional[torch.Tensor],
        heads: int,
        kv_heads: int,
        head_dim: int,
        page: int,
        has_kv_scale: bool,
        zero_out: bool,
    ) -> torch.Tensor:
        batch = q_out.shape[0]
        out_arg = out if out is not None else q_out
        _decode_append_q8_kernel[(batch, kv_heads)](
            qkv,
            cache,
            block_offsets,
            kv_lens,
            q_out,
            out_arg,
            kv_scale if kv_scale is not None else q_out,
            qkv.stride(0),
            block_offsets.stride(0),
            block_offsets.stride(1),
            out_arg.stride(0),
            H_Q=heads,
            H_KV=kv_heads,
            D=head_dim,
            PAGE=page,
            HAS_KV_SCALE=has_kv_scale,
            ZERO_OUT=zero_out and out is not None,
            num_warps=1,
        )
        return q_out

    def reference(
        self,
        qkv: torch.Tensor,
        cache: torch.Tensor,
        block_offsets: torch.Tensor,
        kv_lens: torch.Tensor,
        q_out: torch.Tensor,
        out: Optional[torch.Tensor],
        kv_scale: Optional[torch.Tensor],
        heads: int,
        kv_heads: int,
        head_dim: int,
        page: int,
        has_kv_scale: bool,
        zero_out: bool,
    ) -> torch.Tensor:
        """The same writes in torch, request by request: each value times the scale in fp32
        (when ``has_kv_scale``), cast to e4m3 round-to-nearest-even."""
        batch = q_out.shape[0]
        scale = float(kv_scale.reshape(-1)[0]) if has_kv_scale else None
        for b in range(batch):
            pos = int(kv_lens[b]) - 1
            blk, slot = pos // page, pos % page
            row = qkv[b]
            q = row[: heads * head_dim].reshape(heads, head_dim)
            k = row[heads * head_dim : (heads + kv_heads) * head_dim].reshape(kv_heads, head_dim)
            v = row[(heads + kv_heads) * head_dim :].reshape(kv_heads, head_dim)
            if has_kv_scale:
                q, k, v = (t.float() * scale for t in (q, k, v))
            k_page = int(block_offsets[b, 0, blk])
            v_page = int(block_offsets[b, 1, blk])
            cache[k_page, :, slot, :] = k.to(cache.dtype)
            cache[v_page, :, slot, :] = v.to(cache.dtype)
            q_out[b] = q.to(q_out.dtype)
            if zero_out and out is not None:
                out[b].zero_()
        return q_out

    def is_valid(
        self,
        qkv: torch.Tensor,
        cache: torch.Tensor,
        block_offsets: torch.Tensor,
        kv_lens: torch.Tensor,
        q_out: torch.Tensor,
        out: Optional[torch.Tensor],
        kv_scale: Optional[torch.Tensor],
        heads: int,
        kv_heads: int,
        head_dim: int,
        page: int,
        has_kv_scale: bool,
        zero_out: bool,
    ) -> None:
        """A non-shared page-index layout -- a block-offset row whose V entries are not the K
        entries' halves of one cache (per-layer page tables) -- is written at the wrong
        place without error, as is a length beyond the row's pages."""
        if block_offsets.dim() != 3 or block_offsets.shape[1] != 2:
            raise ValueError(
                f"decode_append_q8 takes [B, 2, max_blocks] block-offset rows (the shared page "
                f"index), got {tuple(block_offsets.shape)}"
            )
        batch = q_out.shape[0]
        lens = kv_lens[:batch].long()
        if bool((lens < 1).any()) or bool((lens > block_offsets.shape[2] * page).any()):
            raise ValueError("decode_append_q8: a KV length outside the request's pages")
        used = -(-int(lens.max()) // page)
        rows = block_offsets[:batch, :, :used].long()
        if bool((rows < 0).any()) or bool((rows >= cache.shape[0]).any()):
            raise ValueError("decode_append_q8: a used block offset outside the cache view")


decode_append_q8 = DecodeAppendQ8()
