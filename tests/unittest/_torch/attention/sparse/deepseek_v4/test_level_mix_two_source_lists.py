# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix, DeepSeek-V4: the two index lists of the in-place read lose no row.

``two_source_indices`` (the path ``TRTLLM_KV_LEVEL_MIX_PRIMS_TS_RECORDS=1``) splits every query row's selection
into a list of FP8 rows and a list of NVFP4 records. One Triton program writes a row's two lists; a program is one
CUDA block of several warps and nothing orders two stores to one address, so each entry must be stored by exactly
one thread. (Before, every entry got a -1 and the listed entries then got their row: a -1 that landed late would
have removed a row from a list whose length still counted it, ``requests-to-read-path.md`` R8.)

Many query rows, wide lists, random levels, repeated: every list is compared entry by entry with a numpy
reference, so one lost or misplaced row in any repetition fails the test. No cache manager is needed.
"""

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import level_mix as lm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")

ROWS_PER_BLOCK = 32
SWA_BIAS = 1000
LEVEL0_BIAS = 500000
PAGE_ROWS = 851
ROW_OFFSET = 7


def reference_lists(requests, positions, global_indices, window_lengths, table0, table1, window, records):
    """What ``two_source_indices`` must return, in numpy (one vectorized pass, no shared writes)."""
    num_rows, width = positions.shape
    num_requests, max_blocks = table0.shape
    columns = np.arange(window)[None, :]
    window_index = global_indices[:, :window]
    live = (columns < window_lengths[:, None]) & (window_index >= 0)
    primary = np.full((num_rows, window + width), -1, dtype=np.int64)
    primary[:, :window] = np.where(live, window_index.astype(np.int64) + SWA_BIAS, -1)
    block = positions // ROWS_PER_BLOCK
    offset = positions % ROWS_PER_BLOCK
    valid = (positions >= 0) & (block < max_blocks)
    valid &= ((requests >= 0) & (requests < num_requests))[:, None]
    request = np.clip(requests, 0, num_requests - 1)[:, None]
    safe_block = np.clip(block, 0, max_blocks - 1)
    page0 = np.where(valid, table0[request, safe_block], -1)
    page1 = np.where(valid, table1[request, safe_block], -1)
    index = global_indices[:, window:]
    in0 = valid & (page0 >= 0) & (index >= 0)
    record = page1.astype(np.int64) * PAGE_ROWS + ROW_OFFSET + offset
    in1 = valid & (page0 < 0) & (page1 >= 0) & (record < records)
    count0, count1 = in0.sum(axis=1), in1.sum(axis=1)
    extra = np.full((num_rows, width), -1, dtype=np.int64)
    for row in range(num_rows):
        start = int(window_lengths[row])
        primary[row, start : start + count0[row]] = index[row][in0[row]].astype(np.int64) + LEVEL0_BIAS
        extra[row, : count1[row]] = record[row][in1[row]]
    return primary, window_lengths + count0, extra, count1


def random_step(rng, num_rows, width, window, num_requests, max_blocks):
    """One generation step's selection and page tables; every block is in level 0, in level 1 or in neither."""
    requests = rng.integers(0, num_requests, size=num_rows).astype(np.int32)
    kv_rows = max_blocks * ROWS_PER_BLOCK
    positions = np.full((num_rows, width), -1, dtype=np.int32)
    for row in range(num_rows):
        count = int(rng.integers(0, min(width, kv_rows) + 1))
        positions[row, :count] = rng.choice(kv_rows, size=count, replace=False)
    where = rng.random((num_requests, max_blocks))
    table0 = np.where(where < 0.45, rng.integers(0, 4000, size=where.shape), -1).astype(np.int32)
    table1 = np.where(where > 0.5, rng.integers(0, 2000, size=where.shape), -1).astype(np.int32)
    window_lengths = rng.integers(0, window + 1, size=num_rows).astype(np.int32)
    global_indices = rng.integers(0, 1 << 20, size=(num_rows, window + width)).astype(np.int32)
    # deepseek_v4_local_to_global_indices gives a negative index for a position that has no level-0 row.
    block = np.clip(positions // ROWS_PER_BLOCK, 0, max_blocks - 1)
    no_row = (positions < 0) | (table0[requests[:, None], block] < 0)
    global_indices[:, window:][no_row] = -1
    return requests, positions, global_indices, window_lengths, table0, table1


@pytest.mark.parametrize(
    "num_rows,width,window,repetitions",
    [
        pytest.param(2048, 512, 128, 60, id="2048-rows-of-128+512"),
        pytest.param(512, 2048, 128, 40, id="512-rows-of-128+2048"),
        pytest.param(4096, 64, 32, 60, id="4096-rows-of-32+64"),
        pytest.param(37, 100, 5, 20, id="widths-not-a-power-of-two"),
    ],
)
def test_no_row_is_lost_from_either_list(num_rows, width, window, repetitions):
    rng = np.random.default_rng(num_rows * 1000 + width)
    num_requests, max_blocks = 16, 96
    records = 2000 * PAGE_ROWS
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    listed = [0, 0]
    for repetition in range(repetitions):
        step = random_step(rng, num_rows, width, window, num_requests, max_blocks)
        requests, positions, global_indices, window_lengths, table0, table1 = step
        primary, primary_lengths, extra, extra_lengths = lm.two_source_indices(
            *(torch.from_numpy(array).cuda() for array in (requests, positions, global_indices, window_lengths)),
            counts,
            torch.from_numpy(table0).cuda(),
            torch.from_numpy(table1).cuda(),
            window=window,
            rows_per_block=ROWS_PER_BLOCK,
            swa_bias=SWA_BIAS,
            level0_bias=LEVEL0_BIAS,
            level1_page_rows=PAGE_ROWS,
            level1_row_offset=ROW_OFFSET,
            level1_records=records,
        )
        torch.cuda.synchronize()
        expected = reference_lists(
            requests, positions, global_indices, window_lengths, table0, table1, window, records
        )
        got = [tensor.cpu().numpy().astype(np.int64) for tensor in (primary, primary_lengths, extra, extra_lengths)]
        for name, have, want in zip(("primary", "primary lengths", "extra", "extra lengths"), got, expected):
            if not np.array_equal(have, want):
                row = int(np.argwhere(have != want)[0][0])
                missing = int(((have == -1) & (want != -1)).sum())
                raise AssertionError(
                    f"repetition {repetition}: {name} differs in query row {row} ({missing} listed rows are -1 "
                    f"in the whole step); got {have[row][:24]}, expected {want[row][:24]}"
                )
        listed[0] += int((expected[1] - window_lengths).sum())
        listed[1] += int(expected[3].sum())
    # The row counters of the read path grow by exactly the listed rows.
    assert counts.tolist() == listed and listed[0] > 0 and listed[1] > 0
    print(
        f"{repetitions} steps of {num_rows} query rows: {listed[0]} FP8 rows and {listed[1]} records listed, "
        "none lost or misplaced"
    )
