# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Engram KV on packed MXFP8 rows, as stock's context path runs it (`DeepseekV41Engram.precompute_lookup` /
`project_lookup`): the table gather writes each token's owned heads as packed rows (their E4M3 bytes, then their UE8M0
codes, padded to 16 bytes) instead of dequantized bf16, and the WKV projection reads those rows straight from every
head shard (`EngramPackedProjectionKernel`) with the checkpoint's MXFP8 weight, so no bf16 embedding is built, reduced
or re-quantized.

On SM107 a context-sized projection runs on SM107's K64 MXFP8 GEMM instead, as stock's context Engram does
(`EngramKVProjection.forward_mxfp8_k64`): the gathered packed rows are unpacked into the plain MXFP8 operand (E4M3
`[M, K]` and the CUTLASS-swizzled UE8M0 codes: byte copies, no requantization, `engram_packed_to_mxfp8`) and projected
by `cute_dsl_mxfp8_prefill_gemm_rubin` (`engram_wkv_k64`): the same operands, another FP32 summation order.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.kernels.blackwell.engram.lookup import (
    compile_engram_lookup,
    packed_row_bytes,
)
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.engram.engram_lookup import (
    e2m1_to_e4m3_bytes,
)


def _unpack(rows: torch.Tensor, heads: int, dim: int, block: int) -> torch.Tensor:
    """float64 `[M, heads * dim]` of packed rows `[M, row_bytes]`."""
    k = heads * dim
    vals = rows[:, :k].contiguous().view(torch.float8_e4m3fn).double()
    codes = rows[:, k : k + k // block].long()
    return (vals.unflatten(-1, (-1, block)) * (codes - 127).double().exp2().unsqueeze(-1)).flatten(
        -2
    )


class EngramLookupPacked(OpWrapper):
    """`ids` int64 `[T, num_heads]` bucket-local indices -> uint8 `[T, packed_row_bytes(local_heads, dim, block)]`
    packed rows of heads
    `[head_start, head_start + local_heads)` (head-sharded table: no ownership mask). With `mxfp4` the
    table rows are E2M1 pairs (`dim / 2` bytes), widened exactly to the same E4M3 packed rows."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="head shard of 2 (12 of 24 heads, dim 256): a context step's 9500 gathered tokens",
            spec=dict(
                tokens=9500, heads=24, local_heads=12, head_start=12, dim=256, rows=24 * 4096
            ),
        ),
        Cell(
            why="one decode token, first shard",
            spec=dict(tokens=1, heads=24, local_heads=12, head_start=0, dim=256, rows=24 * 4096),
        ),
        Cell(
            why="MXFP4 table (1017 export): head shard of 2, a context step's 9500 gathered tokens",
            spec=dict(
                tokens=9500,
                heads=24,
                local_heads=12,
                head_start=12,
                dim=256,
                rows=24 * 4096,
                mxfp4=True,
            ),
        ),
    )
    note = "A byte copy of the table's values and codes: the test compares bitwise."

    def __call__(
        self,
        weight,
        scale,
        ids,
        offsets,
        *,
        head_start: int,
        local_heads: int,
        block_size: int,
        num_ctas: int,
        mxfp4: bool = False,
    ) -> torch.Tensor:
        dim = weight.shape[1] * (2 if mxfp4 else 1)
        out = torch.empty(
            ids.shape[0],
            packed_row_bytes(local_heads, dim, block_size),
            dtype=torch.uint8,
            device=ids.device,
        )
        if ids.shape[0]:
            compile_engram_lookup(
                head_start,
                local_heads,
                ids.shape[1],
                dim,
                block_size,
                False,
                torch.uint8,
                packed=True,
                mxfp4=mxfp4,
            )(weight, scale, ids, offsets, out, 0, weight.shape[0], num_ctas)
        return out

    def reference(
        self,
        weight,
        scale,
        ids,
        offsets,
        *,
        head_start: int,
        local_heads: int,
        block_size: int,
        num_ctas: int,
        mxfp4: bool = False,
    ) -> torch.Tensor:
        dim = weight.shape[1] * (2 if mxfp4 else 1)
        row = (
            ids[:, head_start : head_start + local_heads].long() + offsets.long()
        )  # [T, local_heads]
        vals = (e2m1_to_e4m3_bytes(weight[row]) if mxfp4 else weight[row]).flatten(
            1
        )  # [T, local_heads * dim]
        codes = scale[row].flatten(1)  # [T, local_heads * dim / block]
        out = torch.zeros(
            ids.shape[0],
            packed_row_bytes(local_heads, dim, block_size),
            dtype=torch.uint8,
            device=ids.device,
        )
        out[:, : vals.shape[1]] = vals
        out[:, vals.shape[1] : vals.shape[1] + codes.shape[1]] = codes
        return out

    def is_valid(
        self,
        weight,
        scale,
        ids,
        offsets,
        *,
        head_start: int,
        local_heads: int,
        block_size: int,
        num_ctas: int,
        mxfp4: bool = False,
    ) -> None:
        dim = weight.shape[1] * (2 if mxfp4 else 1)
        assert weight.dtype == scale.dtype == torch.uint8 and scale.shape[1] * block_size == dim
        assert ids.dtype == offsets.dtype == torch.int64 and offsets.shape == (local_heads,)
        assert 0 <= head_start and head_start + local_heads <= ids.shape[1]


# Tokens from which an SM107 projection takes the K64 GEMM (context steps).
WKV_K64_MIN_ROWS = 8192


@triton.jit
def _packed_to_mxfp8_kernel(
    P, V, SF, S_STRIDE, M_STRIDE, LOCAL_W: tl.constexpr, K_W: tl.constexpr, CODE_W: tl.constexpr,
    BLOCK: tl.constexpr, CODE_P2: tl.constexpr,
):  # fmt: skip
    """One token row of one source, as int32 words: its E4M3 values to `V[m, s * local_k ...]`, its UE8M0 codes (four
    32-lane blocks a word, as the CUTLASS 128x4 swizzle groups them) to their swizzled words of `SF`."""
    m = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1)
    src = P + s * S_STRIDE + m * M_STRIDE
    for c in tl.static_range(0, LOCAL_W, BLOCK):
        off = c + tl.arange(0, BLOCK)
        tl.store(
            V + m * K_W + s * LOCAL_W + off,
            tl.load(src + off, mask=off < LOCAL_W),
            mask=off < LOCAL_W,
        )
    j = tl.arange(0, CODE_P2)
    words = tl.load(src + LOCAL_W + j, mask=j < CODE_W)
    q = s * CODE_W + j  # the word's group of four 32-lane blocks along K
    # (row // 128) * (K / 32) * 128 + group * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4 bytes, as words
    off = (m // 128) * (K_W // 8) * 32 + q * 128 + (m % 32) * 4 + (m % 128) // 32
    tl.store(SF + off, words, mask=j < CODE_W)


def engram_packed_to_mxfp8(packed: torch.Tensor, k: int):
    """Packed rows `[S, M, row_bytes]` (source `s`: `k/S` E4M3 bytes, then `k/S/32` UE8M0 codes) -> the plain MXFP8
    operand: E4M3 `[M, k]` and CUTLASS-swizzled codes (rows padded to 128 with code 0), byte copies in one launch."""
    s, m, rb = packed.shape
    local_k = k // s
    assert local_k % 512 == 0 and packed.stride(2) == 1 and rb % 4 == 0
    assert packed.stride(1) % 4 == 0 and packed.stride(0) % 4 == 0 and packed.data_ptr() % 4 == 0
    values = torch.empty(m, k, dtype=torch.uint8, device=packed.device)
    rows = -(-m // 128) * 128
    codes = torch.empty(rows * (k // 32), dtype=torch.uint8, device=packed.device)
    if rows > m:
        codes[m // 128 * 128 * (k // 32) :].zero_()
    if m:
        p32 = torch.as_strided(packed, (s, m, rb), packed.stride()).view(torch.int32)
        _packed_to_mxfp8_kernel[(m, s)](
            p32, values.view(torch.int32), codes.view(torch.int32), packed.stride(0) // 4, packed.stride(1) // 4,
            local_k // 4, k // 4, local_k // 128, 1024, triton.next_power_of_2(local_k // 128), num_warps=4,
        )  # fmt: skip
    return values.view(torch.float8_e4m3fn), codes


@functools.lru_cache(maxsize=None)
def _sm107(device_index: int) -> bool:
    """The device's capability, read once per process and device (a load-time property, not a step input)."""
    return torch.cuda.get_device_capability(device_index) == (10, 7)


def engram_wkv_k64_applies(m: int, k: int, sources: int, device) -> bool:
    """Whether `engram_wkv_k64` takes a projection of `m` tokens: SM107, from `WKV_K64_MIN_ROWS` tokens, whole 512-lane
    shards, an eager step (step input: the token count and whether this launch is captured)."""
    return (
        m >= WKV_K64_MIN_ROWS
        and k % sources == 0
        and (k // sources) % 512 == 0
        and not torch.cuda.is_current_stream_capturing()
        and _sm107(
            torch.device(device).index
            if torch.device(device).index is not None
            else torch.cuda.current_device()
        )
    )


class EngramWkvK64(OpWrapper):
    """`engram_packed_projection` on SM107's K64 MXFP8 GEMM: the packed rows unpacked (`engram_packed_to_mxfp8`) and
    projected by `cute_dsl_mxfp8_prefill_gemm_rubin`; None where its prefill tile does not take the shape."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(
            why="dep2 SM107 context step: 9500 tokens from 2 head shards, K 6144 -> N 25600",
            spec=dict(m=9500, sources=2, heads=24, dim=256, n=25600),
        ),
        Cell(
            why="dep2 SM107 48K pass: a token slice of a 2-rank gathered buffer (strided)",
            spec=dict(m=24000, sources=2, heads=24, dim=256, n=25600, slice=True),
        ),
    )
    note = (
        "The same E4M3 operands and UE8M0 scales as the packed-row kernel; fp32 accumulation order differs (K64 MMAs): "
        "gate 1e-2 rel RMS, as the packed entry's."
    )

    def __call__(self, packed, weight, scale, scale_sw, alpha):
        from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
            cute_dsl_mxfp8_prefill_gemm_rubin,
        )

        values, codes = engram_packed_to_mxfp8(packed, weight.shape[1])
        # Match the scalar rank of the other prefill callers without copying the scale.
        return cute_dsl_mxfp8_prefill_gemm_rubin(values, weight, codes, scale_sw, alpha.view(()))

    def reference(self, packed, weight, scale, scale_sw, alpha, block: int = 32) -> torch.Tensor:
        s, m, _ = packed.shape
        n, k = weight.shape
        local_k = k // s
        x = torch.cat([_unpack(packed[i], 1, local_k, block) for i in range(s)], 1)  # [M, K]
        w = weight.double() * (scale.long() - 127).double().exp2().repeat_interleave(block, 1)
        return (x @ w.t() * alpha.double()).to(torch.bfloat16)

    def is_valid(self, packed, weight, scale, scale_sw, alpha) -> None:
        s, m, rb = packed.shape
        n, k = weight.shape
        assert packed.dtype == torch.uint8 and packed.stride(2) == 1 and packed.stride(1) % 16 == 0
        assert k % s == 0 and (k // s) % 512 == 0 and rb >= k // s + k // s // 32
        assert weight.dtype == torch.float8_e4m3fn and scale.shape == (n, k // 32)
        assert alpha.dtype == torch.float32 and alpha.numel() == 1


engram_wkv_k64 = EngramWkvK64()
_K64_LOGGED: list = []  # one INFO line on the first K64 projection


class EngramPackedProjection(OpWrapper):
    """`packed` uint8 `[S, M, row_bytes]` (source `s` holds features `[s * K/S, (s + 1) * K/S)` as packed rows) ->
    bf16 `[M, N]` = rows @ W.T, `weight` E4M3 `[N, K]` with its 1x32 UE8M0 scales `scale` `[N, K/32]` (uint8),
    `scale_sw` their CUTLASS-swizzled form and `alpha` fp32 `[1]` ones. `packed` may be a token slice of a gathered
    buffer (its strides are read)."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="dep2 context step: 9500 tokens from 2 head shards, K 6144 -> N 25600",
            spec=dict(m=9500, sources=2, heads=24, dim=256, n=25600),
        ),
        Cell(
            why="a token slice of a 2-rank gathered buffer (strided)",
            spec=dict(m=700, sources=2, heads=24, dim=256, n=25600, slice=True),
        ),
        Cell(why="a short step", spec=dict(m=5, sources=2, heads=24, dim=256, n=25600)),
    )
    note = (
        "Exact operands (E4M3 x power-of-two scales) on both sides; "
        "fp32 accumulation order differs: gate 1e-2 rel RMS."
    )

    def __call__(self, packed, weight, scale, scale_sw, alpha) -> torch.Tensor:
        from tensorrt_llm._torch.kernels.blackwell.engram.packed_projection import (
            engram_packed_projection,
        )

        if engram_wkv_k64_applies(packed.shape[1], weight.shape[1], packed.shape[0], packed.device):
            got = engram_wkv_k64(packed, weight, scale, scale_sw, alpha)
            if got is not None:
                if not _K64_LOGGED:
                    _K64_LOGGED.append(True)
                    from tensorrt_llm.logger import logger

                    logger.info(
                        f"V41 dep2 Engram: the context WKV projection on the SM107 K64 MXFP8 GEMM from "
                        f"{WKV_K64_MIN_ROWS} rows"
                    )
                return got
        out = torch.empty(
            packed.shape[1], weight.shape[0], dtype=torch.bfloat16, device=packed.device
        )
        return engram_packed_projection(packed, weight, scale_sw, alpha, out=out)

    def reference(self, packed, weight, scale, scale_sw, alpha, block: int = 32) -> torch.Tensor:
        s, m, _ = packed.shape
        n, k = weight.shape
        local_k = k // s
        x = torch.cat([_unpack(packed[i], 1, local_k, block) for i in range(s)], 1)  # [M, K]
        w = weight.double() * (scale.long() - 127).double().exp2().repeat_interleave(block, 1)
        return (x @ w.t() * alpha.double()).to(torch.bfloat16)

    def is_valid(self, packed, weight, scale, scale_sw, alpha) -> None:
        s, m, rb = packed.shape
        n, k = weight.shape
        assert packed.dtype == torch.uint8 and packed.stride(2) == 1 and packed.stride(1) % 16 == 0
        assert k % s == 0 and rb >= k // s + k // s // 32 and weight.dtype == torch.float8_e4m3fn
        assert scale.shape == (n, k // 32) and alpha.dtype == torch.float32 and alpha.numel() == 1


engram_lookup_packed = EngramLookupPacked()
engram_packed_projection = EngramPackedProjection()
