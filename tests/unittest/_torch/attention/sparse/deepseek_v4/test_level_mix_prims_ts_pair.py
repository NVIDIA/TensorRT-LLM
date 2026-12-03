# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix direct read, DeepSeek-V4: the PrimTS sparse MLA kernel on an FP8 primary pool and NVFP4 records.

The level-mix read gives PrimTS the sliding-window rows and the level-0 compressed rows as its primary source
(512-byte FP8 rows, read in place) and the level-1 records as its extra source (288-byte NVFP4 records, read in
place). The reference is the kernel DeepSeek-V4 runs with the switch off (two native FP8 pools), given the same
selection with the records dequantized into FP8 rows by the level-mix decode table.
"""

import numpy as np
import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.attention.backends.fmha.prims_ts_sparse_mla import (
    get_prims_ts_toolchain_unsupported_reason,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_read import nvfp4_decode_table
from tensorrt_llm._utils import get_sm_version

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required"),
    pytest.mark.skipif(
        torch.cuda.is_available()
        and (get_sm_version() != 100 or get_prims_ts_toolchain_unsupported_reason() is not None),
        reason="the PrimTS sparse MLA kernels need SM100 and the CuTe DSL task scheduler",
    ),
]

HEADS = 64
WINDOW = 128
EXTRA = 512
DIM = 512
RECORD = 288
POOL_ROWS = 4096


def _fp8_rows(rng, rows):
    values = torch.from_numpy(rng.standard_normal((rows, DIM)).astype(np.float32) * 0.5)
    return values.cuda().to(torch.float8_e4m3fn).view(torch.uint8).contiguous()


def _records(rng, rows):
    """Random 288-byte records: 256 bytes of E2M1 codes, then 32 E4M3 scales (positive, no NaN byte)."""
    records = torch.from_numpy(rng.integers(0, 256, size=(rows, RECORD), dtype=np.uint8)).cuda()
    scales = torch.from_numpy(rng.uniform(0.05, 1.5, size=(rows, 32)).astype(np.float32)).cuda()
    records[:, 256:] = scales.to(torch.float8_e4m3fn).view(torch.uint8)
    return records.contiguous()


def _decode(records):
    """The FP8 row of each record, by the level-mix decode table (value k in the low nibble of byte k // 2)."""
    table = nvfp4_decode_table(records.device)
    cols = torch.arange(DIM, device=records.device)
    nibble = (records[:, cols // 2].to(torch.int64) >> ((cols % 2) * 4)) & 0xF
    scale = records[:, 256 + cols // 16].to(torch.int64)
    return table[nibble * 256 + scale].contiguous()


def _plan(max_topk, max_extra, *, fmt, extra_fmt, valid_prefix, fused, sinks, rows):
    from tensorrt_llm._torch.attention.backends.prims_ts import mla_decode

    kwargs = dict(
        max_topk=max_topk,
        max_extra_topk=max_extra,
        max_q_len=1,
        q_dtype=torch.float8_e4m3fn,
        kv_layout="NHD",
        use_attention_sinks=sinks,
        return_lse=False,
        assume_valid_prefix=valid_prefix,
        kv_cache_format=fmt,
        extra_kv_cache_format=extra_fmt,
    )
    if fused:
        kwargs.update(output_quant_block_size=128, out_scale_format="fp32", num_output_groups=2)
    wrapper = mla_decode.BatchSparseMLADecodePagedTSWrapper()
    wrapper.plan(torch.device("cuda", torch.cuda.current_device()), rows, HEADS, **kwargs)
    return wrapper


def _run(wrapper, query, primary, indices, lengths, extra, extra_indices, extra_lengths, fused, sinks):
    rows = query.shape[0]
    kwargs = {}
    if fused:
        groups = 2
        out = torch.zeros((groups, rows, HEADS // groups * DIM), dtype=torch.uint8, device="cuda")
        out = out.view(torch.float8_e4m3fn)
        scale = torch.zeros(
            (groups, HEADS // groups * (DIM // 128), (rows + 3) // 4 * 4),
            dtype=torch.float32,
            device="cuda",
        )
        kwargs["out"] = out.transpose(0, 1)
        kwargs["out_scale"] = scale.permute(2, 0, 1)[:rows]
        kwargs["token_positions"] = torch.arange(rows, dtype=torch.int32, device="cuda").view(rows, 1)
        angles = torch.arange(1024, dtype=torch.float32)[:, None] * torch.pow(
            10000.0, -torch.arange(32, dtype=torch.float32) / 32
        )
        kwargs["cos_sin_cache"] = torch.cat([angles.cos(), angles.sin()], dim=1).cuda().contiguous()
    else:
        out = torch.zeros((rows, 1, HEADS, DIM), dtype=torch.bfloat16, device="cuda")
        scale = None
        kwargs["out"] = out
    wrapper.run(
        query,
        primary,
        indices,
        lengths,
        extra,
        extra_indices=extra_indices,
        extra_lengths=extra_lengths,
        softmax_scale=0.02,
        output_scale=0.5,
        attention_sinks=sinks,
        validate=True,
        **kwargs,
    )
    torch.cuda.synchronize()
    return out, scale


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("use_sinks", [False, True])
def test_fp8_primary_and_nvfp4_records_match_two_fp8_pools(fused, use_sinks):
    """Level 0 as primary (window + level-0 compressed rows), level-1 records as extra, gap-free lists."""
    rng = np.random.default_rng(7 + 2 * fused + use_sinks)
    rows = 3
    primary = _fp8_rows(rng, POOL_ROWS).view(POOL_ROWS, 1, DIM)
    records = _records(rng, POOL_ROWS)
    decoded = _decode(records).view(POOL_ROWS, 1, DIM)
    query = _fp8_rows(rng, rows * HEADS).view(rows, 1, HEADS, DIM).view(torch.float8_e4m3fn)
    sinks = (
        torch.from_numpy(rng.standard_normal(HEADS).astype(np.float32)).cuda() if use_sinks else None
    )

    window_len = np.array([WINDOW, 40, 97])
    selected = np.array([EXTRA, 300, 0])
    swa = np.full((rows, WINDOW), -1, dtype=np.int32)
    compressed = np.full((rows, EXTRA), -1, dtype=np.int32)
    in_level1 = np.zeros((rows, EXTRA), dtype=bool)
    for row in range(rows):
        swa[row, : window_len[row]] = rng.choice(POOL_ROWS // 2, window_len[row], replace=False)
        # Compressed rows: the upper half of the primary pool (level 0) or a record (level 1).
        compressed[row, : selected[row]] = rng.choice(POOL_ROWS // 2, selected[row], replace=False)
        in_level1[row, : selected[row]] = rng.random(selected[row]) < 0.7

    # Reference: what DeepSeek-V4 runs with the switch off. Primary = the window; extra = every compressed row
    # as FP8, from one pool that holds the level-0 rows and the dequantized records.
    reference_extra_pool = torch.cat([primary[POOL_ROWS // 2 :], decoded], dim=0).contiguous()
    reference_extra = np.where(
        compressed < 0, -1, np.where(in_level1, compressed + POOL_ROWS // 2, compressed)
    ).astype(np.int32)
    native = _plan(
        WINDOW, EXTRA, fmt="native", extra_fmt="native", valid_prefix=True, fused=fused,
        sinks=use_sinks, rows=rows,
    )
    expected, expected_scale = _run(
        native,
        query,
        primary.view(torch.float8_e4m3fn),
        torch.from_numpy(swa).cuda(),
        torch.from_numpy(window_len.astype(np.int32)).cuda(),
        reference_extra_pool.view(torch.float8_e4m3fn),
        torch.from_numpy(reference_extra).cuda(),
        torch.from_numpy(selected.astype(np.int32)).cuda(),
        fused,
        sinks,
    )

    # Level-mix: primary = the live window rows, then the level-0 compressed rows; extra = the records. Both
    # without gaps and in selection order, as Dsv4LevelMixBatch.rows_in_place hands them over.
    primary_indices = np.full((rows, WINDOW + EXTRA), -1, dtype=np.int32)
    extra_indices = np.full((rows, EXTRA), -1, dtype=np.int32)
    primary_lengths = np.zeros(rows, dtype=np.int32)
    extra_lengths = np.zeros(rows, dtype=np.int32)
    for row in range(rows):
        chosen = compressed[row, : selected[row]]
        level0 = chosen[~in_level1[row, : selected[row]]] + POOL_ROWS // 2
        level1 = chosen[in_level1[row, : selected[row]]]
        primary_lengths[row] = window_len[row] + len(level0)
        extra_lengths[row] = len(level1)
        primary_indices[row, : window_len[row]] = swa[row, : window_len[row]]
        primary_indices[row, window_len[row] : primary_lengths[row]] = level0
        extra_indices[row, : len(level1)] = level1
    mixed = _plan(
        WINDOW + EXTRA, EXTRA, fmt="fp8", extra_fmt="nvfp4", valid_prefix=True, fused=fused,
        sinks=use_sinks, rows=rows,
    )
    got, got_scale = _run(
        mixed,
        query,
        primary,
        torch.from_numpy(primary_indices).cuda(),
        torch.from_numpy(primary_lengths).cuda(),
        records.view(POOL_ROWS, 1, RECORD),
        torch.from_numpy(extra_indices).cuda(),
        torch.from_numpy(extra_lengths).cuda(),
        fused,
        sinks,
    )
    if fused:
        # Quantized output (E4M3 with a scale per block of 128): compared with the switch-off kernel. The two
        # kernels form their KV tiles differently (the level-0 compressed rows sit in the other source), and
        # FP8 attention rounds per tile, so some values come out one or two codes apart.
        same = (got.view(torch.uint8) == expected.view(torch.uint8)).float().mean().item()
        scale_error = (got_scale - expected_scale).abs().max().item()
        error = (got.float() - expected.float()).abs().max().item()
        largest = expected.float().abs().max().item()
        print(
            f"fused={fused} sinks={use_sinks}: {same:.2%} of output bytes equal, max abs difference "
            f"{error:.3e} of max {largest:.3e}, scale error {scale_error:.3e}"
        )
        assert largest > 0 and same > 0.6 and error <= largest / 7 + 1e-3
        assert scale_error <= 5e-2 * expected_scale.abs().max().item()
    else:
        # BF16 output: both kernels against the same attention in float32 over the same FP8 values.
        values = torch.cat([primary.view(-1, DIM), decoded.view(-1, DIM)]).view(torch.float8_e4m3fn).float()
        q = query.view(rows, HEADS, DIM).float()
        reference = torch.zeros((rows, HEADS, DIM), device="cuda")
        for row in range(rows):
            chosen = compressed[row, : selected[row]]
            kv_rows = np.concatenate(
                [
                    swa[row, : window_len[row]],
                    np.where(in_level1[row, : selected[row]], chosen + POOL_ROWS, chosen + POOL_ROWS // 2),
                ]
            )
            kv = values[torch.from_numpy(kv_rows).cuda().long()]
            logits = q[row] @ kv.T * 0.02
            if sinks is not None:
                logits = torch.cat([logits, sinks.view(HEADS, 1)], dim=1)
            weights = torch.softmax(logits, dim=1)[:, : kv.shape[0]]
            reference[row] = weights @ kv * 0.5
        largest = reference.abs().max().item()
        error = (got.float().view(rows, HEADS, DIM) - reference).abs().max().item()
        native_error = (expected.float().view(rows, HEADS, DIM) - reference).abs().max().item()
        print(
            f"fused={fused} sinks={use_sinks}: max abs error against float32 attention: two levels "
            f"{error:.3e}, the switch-off kernel {native_error:.3e}, of max {largest:.3e}"
        )
        assert largest > 0 and error <= max(2 * native_error, 0.03 * largest)
