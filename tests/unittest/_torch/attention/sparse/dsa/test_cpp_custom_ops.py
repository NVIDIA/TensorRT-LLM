# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for DSA C++ custom ops:

- ``torch.ops.trtllm.indexer_k_cache_gather_op``
- ``torch.ops.trtllm.indexer_k_cache_scatter_op``
- ``torch.ops.trtllm.convert_req_index_to_global``
- ``torch.ops.trtllm.convert_req_index_to_global_grouped``
- ``torch.ops.trtllm.nvfp4_mla_kv_cache_gather``
- ``torch.ops.trtllm.nvfp4_mla_kv_cache_gather_direct``
- ``torch.ops.trtllm.nvfp4_mla_context_kv_cache_gather``
- ``torch.ops.trtllm.fused_cat_fp4``
- ``torch.ops.trtllm.cute_dsl_fp8_indexer_q_gemm_rope_fp4_blackwell``
"""

from unittest.mock import patch

import pytest
import torch
from utils.util import skip_pre_blackwell

# Import tensorrt_llm to load C++ custom operators
import tensorrt_llm  # noqa: F401

# ---------------------------------------------------------------------------
# Constants matching the C++ kernel (DeepSeek-V3.2 indexer config)
# ---------------------------------------------------------------------------
HEAD_DIM = 128
SCALE_BYTES = 4
BYTES_PER_TOKEN = HEAD_DIM + SCALE_BYTES


@skip_pre_blackwell
def test_nvfp4_mla_kv_cache_gather():
    """Gather GLM-5.2 residual-quantized NVFP4 rows into an FP8 scratch."""
    num_pool_tokens = 4
    head_dim = 576
    residual_dim = 64
    global_dequant_scale_value = 0.25
    residual_start = head_dim - residual_dim
    data_bytes_per_token = (head_dim + residual_dim) // 2
    scales_per_token = (head_dim + residual_dim) // 16

    data_pool = torch.full(
        (num_pool_tokens, data_bytes_per_token), 0x22, dtype=torch.uint8, device="cuda"
    )
    for group in range(residual_dim // 16):
        group_offset = residual_start // 2 + group * 16
        data_pool[:, group_offset + 8 : group_offset + 16] = 0x11
    scale_pool = torch.full(
        (num_pool_tokens, scales_per_token),
        2.0,
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    for group in range(residual_dim // 16):
        scale_pool[:, residual_start // 16 + group * 2 + 1] = 0.5

    host_pool_pointers = torch.zeros((1, 2, 2), dtype=torch.int64)
    host_pool_pointers[0, 0, 0] = data_pool.data_ptr()
    host_pool_pointers[0, 0, 1] = scale_pool.data_ptr()
    host_pool_mapping = torch.tensor([[0, 0]], dtype=torch.int32)
    global_indices = torch.tensor([[2, 0, -1], [3, 1, 2]], dtype=torch.int32, device="cuda")
    output = torch.empty(
        (*global_indices.shape, head_dim),
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    compact_indices = torch.empty_like(global_indices)
    global_dequant_scale = torch.tensor(
        [global_dequant_scale_value], dtype=torch.float32, device="cuda"
    )

    torch.ops.trtllm.nvfp4_mla_kv_cache_gather(
        host_pool_pointers,
        host_pool_mapping,
        global_indices,
        output,
        compact_indices,
        global_dequant_scale,
        0,
        residual_dim,
        num_pool_tokens,
    )

    expected_indices = torch.tensor([[0, 1, -1], [3, 4, 5]], dtype=torch.int32, device="cuda")
    assert torch.equal(compact_indices, expected_indices)
    expected = torch.full(
        (head_dim,),
        2.0 * global_dequant_scale_value,
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    expected[residual_start:] = torch.tensor(
        2.25 * global_dequant_scale_value,
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    valid = global_indices >= 0
    assert torch.equal(output[valid], expected.expand(output[valid].shape[0], -1))


@skip_pre_blackwell
def test_nvfp4_mla_kv_cache_gather_direct():
    """Gather separate COMPRESS pools and compact global indices in place."""
    num_pool_tokens = 4
    head_dim = 512
    data_pool = torch.full((num_pool_tokens, head_dim // 2), 0x22, dtype=torch.uint8, device="cuda")
    scale_pool = torch.full(
        (num_pool_tokens, head_dim // 16),
        2.0,
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    global_indices = torch.tensor([[2, 0, -1], [3, 1, 2]], dtype=torch.int32, device="cuda")
    output = torch.empty(
        (*global_indices.shape, head_dim), dtype=torch.float8_e4m3fn, device="cuda"
    )
    global_dequant_scale = torch.tensor([0.25], dtype=torch.float32, device="cuda")

    torch.ops.trtllm.nvfp4_mla_kv_cache_gather_direct(
        data_pool,
        scale_pool,
        global_indices,
        output,
        global_dequant_scale,
        0,
        num_pool_tokens,
    )

    expected_indices = torch.tensor([[0, 1, -1], [3, 4, 5]], dtype=torch.int32, device="cuda")
    assert torch.equal(global_indices, expected_indices)
    expected = torch.full((head_dim,), 0.5, dtype=torch.float8_e4m3fn, device="cuda")
    valid = expected_indices >= 0
    assert torch.equal(output[valid], expected.expand(output[valid].shape[0], -1))


@skip_pre_blackwell
def test_nvfp4_mla_context_kv_cache_gather():
    """Gather residual-quantized prefix/chunk rows through a paged table."""
    num_pool_tokens = 10
    head_dim = 576
    residual_dim = 64
    residual_start = head_dim - residual_dim
    data_bytes_per_token = (head_dim + residual_dim) // 2
    scales_per_token = (head_dim + residual_dim) // 16

    row_codes = torch.arange(1, num_pool_tokens + 1, dtype=torch.uint8, device="cuda")
    packed_codes = row_codes | (row_codes << 4)
    data_pool = packed_codes[:, None].expand(-1, data_bytes_per_token).contiguous()
    for group in range(residual_dim // 16):
        group_offset = residual_start // 2 + group * 16
        data_pool[:, group_offset + 8 : group_offset + 16] = 0x11
    scale_pool = torch.full(
        (num_pool_tokens, scales_per_token),
        2.0,
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    for group in range(residual_dim // 16):
        scale_pool[:, residual_start // 16 + group * 2 + 1] = 0.5
    host_pool_pointers = torch.zeros((1, 2, 2), dtype=torch.int64)
    host_pool_pointers[0, 0, 0] = data_pool.data_ptr()
    host_pool_pointers[0, 0, 1] = scale_pool.data_ptr()
    host_pool_mapping = torch.tensor([[0, 0]], dtype=torch.int32)

    # This models a later scheduler chunk: request 0 has three cached and two
    # new tokens; request 1 has one cached and two new tokens. TopK positions
    # deliberately select both the cached prefix and the current chunk.
    local_topk = torch.tensor(
        [[0, 3, 4, -1], [1, 2, 3, 99], [0, 2, 3, -1]],
        dtype=torch.int32,
        device="cuda",
    )
    query_req_indices = torch.tensor([0, 0, 1], dtype=torch.int32, device="cuda")
    # Request 0 token 4 is within its KV length but maps to an unmapped page.
    block_table = torch.tensor([[2, 0, -1], [1, 3, -1]], dtype=torch.int32, device="cuda")
    cu_kv_lengths = torch.tensor([0, 5, 8], dtype=torch.int64, device="cuda")
    output_capacity = min(cu_kv_lengths[-1].item(), local_topk.numel())
    output = torch.empty(
        (output_capacity, 1, head_dim),
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    compact_indices = torch.empty_like(local_topk)
    global_dequant_scale = torch.tensor([0.25], dtype=torch.float32, device="cuda")

    torch.ops.trtllm.nvfp4_mla_context_kv_cache_gather(
        host_pool_pointers,
        host_pool_mapping,
        local_topk,
        query_req_indices,
        block_table,
        cu_kv_lengths,
        output,
        compact_indices,
        global_dequant_scale,
        0,
        cu_kv_lengths[-1].item(),
        2,
        2,
        0,
        residual_dim,
        num_pool_tokens,
    )

    expected_indices = torch.tensor(
        [[0, 3, -1, -1], [1, 2, 3, -1], [4, 5, -1, -1]],
        dtype=torch.int32,
        device="cuda",
    )
    assert torch.equal(compact_indices, expected_indices)
    e2m1 = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device="cuda",
    )
    selected_physical_rows = [4, 5, 0, 1, 2, 6]
    for compact_row, physical_row in enumerate(selected_physical_rows):
        expected = (e2m1[row_codes[physical_row].long()] * 2.0).expand(head_dim).clone()
        expected[-residual_dim:] += 0.25
        expected = (expected * 0.25).to(torch.float8_e4m3fn)
        assert torch.equal(output[compact_row, 0], expected)


@skip_pre_blackwell
@pytest.mark.parametrize("head_dim,residual_dim", [(256, 0), (576, 0), (576, 16), (576, 64)])
@pytest.mark.parametrize("global_scale_value", [1.0, 0.25, 100.0 / (448 * 6)])
def test_nvfp4_mla_context_kv_cache_gather_layouts(
    head_dim: int, residual_dim: int, global_scale_value: float
) -> None:
    """Check fixed and generic layouts with paged layer offsets and invalid indices."""
    pool_tokens = 8
    residual_start = head_dim - residual_dim
    row_codes = torch.arange(1, pool_tokens + 1, dtype=torch.uint8, device="cuda")
    packed = row_codes | (row_codes << 4)
    data = packed[:, None].expand(-1, (head_dim + residual_dim) // 2).contiguous()
    scales = torch.full(
        (pool_tokens, (head_dim + residual_dim) // 16),
        2.0,
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    for group in range(residual_dim // 16):
        offset = residual_start // 2 + group * 16
        data[:, offset + 8 : offset + 16] = 0x11
        scales[:, residual_start // 16 + group * 2 + 1] = 0.5

    pointers = torch.zeros((1, 2, 2), dtype=torch.int64)
    pointers[0, 0, 0] = data.data_ptr()
    pointers[0, 0, 1] = scales.data_ptr()
    mapping = torch.tensor([[0, 0]], dtype=torch.int32)
    topk = torch.tensor([[0, 2, -1], [3, 1, 8]], dtype=torch.int32, device="cuda")
    requests = torch.zeros(2, dtype=torch.int32, device="cuda")
    block_table = torch.tensor([[1, 0]], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([0, 4], dtype=torch.int64, device="cuda")
    output = torch.empty((4, 1, head_dim), dtype=torch.float8_e4m3fn, device="cuda")
    compact = torch.empty_like(topk)
    global_scale = torch.tensor([global_scale_value], dtype=torch.float32, device="cuda")
    # Two tokens per block and two layers per physical page. Layer one maps
    # logical tokens [0, 1, 2, 3] to physical rows [6, 7, 2, 3].
    torch.ops.trtllm.nvfp4_mla_context_kv_cache_gather(
        pointers,
        mapping,
        topk,
        requests,
        block_table,
        lengths,
        output,
        compact,
        global_scale,
        0,
        4,
        2,
        4,
        1,
        residual_dim,
        pool_tokens,
    )
    expected_compact = torch.tensor([[0, 2, -1], [3, 1, -1]], dtype=torch.int32, device="cuda")
    assert torch.equal(compact, expected_compact)
    e2m1 = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device="cuda",
    )
    physical_rows = torch.tensor([6, 7, 2, 3], device="cuda")
    expected = (e2m1[row_codes[physical_rows].long()] * 2).unsqueeze(1).expand(-1, head_dim).clone()
    if residual_dim:
        expected[:, residual_start:] += 0.25
    expected = (expected * global_scale_value).to(torch.float8_e4m3fn)
    assert torch.equal(output[:, 0], expected)


_E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _make_nvfp4_mla_records(num_rows: int, seed: int = 0):
    """Random ``nvfp4.fp8rope`` records and their E4M3 rows: NoPE e4m3(e2m1 * scale), RoPE as is."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    records = torch.randint(
        0, 256, (num_rows, 352), dtype=torch.uint8, device="cuda", generator=gen
    )
    scales = (torch.rand(num_rows, 32, device="cuda", generator=gen) * 4 + 0.05).to(
        torch.float8_e4m3fn
    )
    rope = (torch.randn(num_rows, 64, device="cuda", generator=gen) * 3).to(torch.float8_e4m3fn)
    records[:, 256:320] = rope.view(torch.uint8)
    # Scale block b lives at byte 320 + 8 * (b % 4) + b // 4.
    records[:, 320:] = scales.view(torch.uint8).unflatten(-1, (8, 4)).transpose(-1, -2).flatten(-2)
    packed = records[:, :256]
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2).long()
    nope = torch.tensor(_E2M1_VALUES, device="cuda")[codes].unflatten(-1, (32, 16))
    nope = (nope * scales.float()[..., None]).flatten(-2).to(torch.float8_e4m3fn)
    return records, torch.cat((nope, rope), dim=-1)


@skip_pre_blackwell
def test_nvfp4_mla_record_kv_cache_gather():
    """Gather inline-scale ``nvfp4.fp8rope`` records (residual_dim = 2 * rope) into E4M3 rows."""
    num_pool_tokens = 6
    records, expected_rows = _make_nvfp4_mla_records(num_pool_tokens)
    # Records keep their block scales inline; the cache has no scale pool.
    host_pool_pointers = torch.zeros((1, 2, 2), dtype=torch.int64)
    host_pool_pointers[0, 0, 0] = records.data_ptr()
    host_pool_mapping = torch.tensor([[0, 0]], dtype=torch.int32)
    global_indices = torch.tensor([[5, 0, -1], [3, 1, 6]], dtype=torch.int32, device="cuda")
    output = torch.zeros((*global_indices.shape, 576), dtype=torch.float8_e4m3fn, device="cuda")
    compact_indices = torch.empty_like(global_indices)
    # Records carry no global scale: the gather does not apply the one of the residual layout.
    residual_layout_scale = torch.tensor([0.25], dtype=torch.float32, device="cuda")

    torch.ops.trtllm.nvfp4_mla_kv_cache_gather(
        host_pool_pointers,
        host_pool_mapping,
        global_indices,
        output,
        compact_indices,
        residual_layout_scale,
        0,
        128,
        num_pool_tokens,
    )

    expected_indices = torch.tensor([[0, 1, -1], [3, 4, -1]], dtype=torch.int32, device="cuda")
    assert torch.equal(compact_indices, expected_indices)
    for row, col, pool_row in ((0, 0, 5), (0, 1, 0), (1, 0, 3), (1, 1, 1)):
        assert torch.equal(
            output[row, col].view(torch.uint8), expected_rows[pool_row].view(torch.uint8)
        )


@skip_pre_blackwell
def test_nvfp4_mla_record_context_kv_cache_gather():
    """Gather inline-scale records through a paged table with layer offsets."""
    pool_tokens = 8
    records, expected_rows = _make_nvfp4_mla_records(pool_tokens, seed=1)
    pointers = torch.zeros((1, 2, 2), dtype=torch.int64)
    pointers[0, 0, 0] = records.data_ptr()
    mapping = torch.tensor([[0, 0]], dtype=torch.int32)
    topk = torch.tensor([[0, 2, -1], [3, 1, 8]], dtype=torch.int32, device="cuda")
    requests = torch.zeros(2, dtype=torch.int32, device="cuda")
    block_table = torch.tensor([[1, 0]], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([0, 4], dtype=torch.int64, device="cuda")
    output = torch.zeros((4, 1, 576), dtype=torch.float8_e4m3fn, device="cuda")
    compact = torch.empty_like(topk)
    # Records carry no global scale: the gather does not apply the one of the residual layout.
    residual_layout_scale = torch.tensor([0.25], dtype=torch.float32, device="cuda")
    # Two tokens per block and two layers per physical page. Layer one maps
    # logical tokens [0, 1, 2, 3] to physical rows [6, 7, 2, 3].
    torch.ops.trtllm.nvfp4_mla_context_kv_cache_gather(
        pointers,
        mapping,
        topk,
        requests,
        block_table,
        lengths,
        output,
        compact,
        residual_layout_scale,
        0,
        4,
        2,
        4,
        1,
        128,
        pool_tokens,
    )
    expected_compact = torch.tensor([[0, 2, -1], [3, 1, -1]], dtype=torch.int32, device="cuda")
    assert torch.equal(compact, expected_compact)
    physical_rows = [6, 7, 2, 3]
    for compact_row, physical_row in enumerate(physical_rows):
        assert torch.equal(
            output[compact_row, 0].view(torch.uint8), expected_rows[physical_row].view(torch.uint8)
        )


# ===================================================================
# Test 1: indexer_k_cache_gather_op
# ===================================================================


def _reference_indexer_k_cache_gather(
    k_cache: torch.Tensor,
    slot_mapping_fp8: torch.Tensor,
    slot_mapping_scale: torch.Tensor,
    k_token_start: int,
    num_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Python reference for indexer_k_cache_gather_op.

    The C++ op treats the 4D k_cache as a flat byte buffer (via strides)
    and gathers HEAD_DIM bytes for FP8 data and SCALE_BYTES bytes for scales
    at positions given by the slot mappings.
    """
    device = k_cache.device

    if num_tokens == 0:
        return (
            torch.empty(0, HEAD_DIM, dtype=torch.float8_e4m3fn, device=device),
            torch.empty(0, 1, dtype=torch.float32, device=device),
        )

    # Flatten the cache to a 1D byte view using a contiguous copy
    k_cache_flat = k_cache.contiguous().reshape(-1)

    fp8_bases = slot_mapping_fp8[k_token_start : k_token_start + num_tokens]
    byte_offsets_fp8 = torch.arange(HEAD_DIM, device=device, dtype=torch.int64)
    gather_fp8 = fp8_bases.unsqueeze(1) + byte_offsets_fp8.unsqueeze(0)
    out_fp8 = k_cache_flat[gather_fp8]

    scale_bases = slot_mapping_scale[k_token_start : k_token_start + num_tokens]
    byte_offsets_scale = torch.arange(SCALE_BYTES, device=device, dtype=torch.int64)
    gather_scale = scale_bases.unsqueeze(1) + byte_offsets_scale.unsqueeze(0)
    out_scale = k_cache_flat[gather_scale]

    k_fp8 = out_fp8.view(torch.float8_e4m3fn)
    k_scale = out_scale.view(torch.float32).view(num_tokens, 1)
    return k_fp8, k_scale


def _create_4d_cache_and_mappings(
    total_kv_len: int,
    num_blocks: int,
    block_size: int,
    per_token_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a random 4D k_cache with valid, non-overlapping slot mappings.

    k_cache shape: [num_blocks, block_size, 1, per_token_size]
    Each token occupies ``per_token_size`` bytes at a unique (block, slot)
    position. Slot mappings point into the *contiguous flat* byte layout.
    """
    k_cache = torch.randint(
        0,
        256,
        (num_blocks, block_size, 1, per_token_size),
        dtype=torch.uint8,
        device=device,
    )

    total_slots = num_blocks * block_size
    assert total_kv_len <= total_slots, (
        f"total_kv_len ({total_kv_len}) exceeds total slots ({total_slots})"
    )

    # Pick random unique (block, slot) positions
    perm = torch.randperm(total_slots, device=device)[:total_kv_len]
    # Flat byte offset of each token in the contiguous view
    # Each token starts at perm[i] * per_token_size (within the [total_slots, 1, per_token_size] view)
    # But the cache is [num_blocks, block_size, 1, per_token_size], so flat offset is:
    # perm[i] * (1 * per_token_size) since dim2=1
    flat_starts = perm.to(torch.int64) * per_token_size

    slot_mapping_fp8 = flat_starts
    slot_mapping_scale = flat_starts + HEAD_DIM

    return k_cache, slot_mapping_fp8, slot_mapping_scale


@pytest.mark.parametrize(
    "total_kv_len,num_blocks,block_size,k_token_start,num_tokens",
    [
        # Gather all tokens
        (64, 8, 8, 0, 64),
        # Sub-range from the middle
        (128, 16, 8, 32, 64),
        # Single token
        (10, 2, 8, 3, 1),
        # Larger test
        (512, 64, 8, 100, 300),
        # Non-power-of-2 token count
        (100, 16, 8, 10, 37),
        # Very small
        (3, 1, 4, 0, 3),
        # Larger block_size
        (64, 4, 16, 0, 64),
    ],
)
def test_indexer_k_cache_gather_contiguous(
    total_kv_len,
    num_blocks,
    block_size,
    k_token_start,
    num_tokens,
):
    """Test C++ gather op on a contiguous 4D cache against Python reference."""
    device = torch.device("cuda")
    per_token_size = BYTES_PER_TOKEN  # 132

    k_cache, slot_fp8, slot_scale = _create_4d_cache_and_mappings(
        total_kv_len, num_blocks, block_size, per_token_size, device
    )

    # C++ op
    cpp_fp8, cpp_scale = torch.ops.trtllm.indexer_k_cache_gather_op(
        k_cache, slot_fp8, slot_scale, k_token_start, num_tokens, HEAD_DIM
    )

    # Reference
    ref_fp8, ref_scale = _reference_indexer_k_cache_gather(
        k_cache, slot_fp8, slot_scale, k_token_start, num_tokens
    )

    assert cpp_fp8.shape == ref_fp8.shape
    assert cpp_scale.shape == ref_scale.shape
    assert torch.equal(cpp_fp8.view(torch.uint8), ref_fp8.view(torch.uint8)), "FP8 data mismatch"
    assert torch.equal(cpp_scale.view(torch.uint8), ref_scale.view(torch.uint8)), (
        "Scale data mismatch"
    )


@pytest.mark.parametrize(
    "total_kv_len,num_blocks,block_size,k_token_start,num_tokens",
    [
        (64, 8, 8, 0, 64),
        (128, 16, 8, 32, 64),
        (512, 64, 8, 100, 300),
    ],
)
def test_indexer_k_cache_gather_noncontiguous(
    total_kv_len,
    num_blocks,
    block_size,
    k_token_start,
    num_tokens,
):
    """Test C++ gather op on a non-contiguous 4D cache.

    The real KV cache pool is typically a large buffer viewed with
    non-contiguous strides (layer interleaving). Simulate this by
    allocating a larger buffer and taking a strided view.
    """
    device = torch.device("cuda")
    per_token_size = BYTES_PER_TOKEN
    num_layers = 3  # simulate multi-layer interleaving
    target_layer = 1

    # Allocate the full interleaved pool:
    # [num_blocks, block_size, num_layers, per_token_size]
    full_pool = torch.randint(
        0,
        256,
        (num_blocks, block_size, num_layers, per_token_size),
        dtype=torch.uint8,
        device=device,
    )

    # Select a single layer → shape [num_blocks, block_size, 1, per_token_size]
    # This slice is non-contiguous because stride(1) spans across all layers.
    k_cache_nc = full_pool[:, :, target_layer : target_layer + 1, :]
    assert not k_cache_nc.is_contiguous(), "Expected non-contiguous cache"

    # Build slot mappings based on the *contiguous* copy (what the reference sees)
    k_cache_contig = k_cache_nc.contiguous()
    total_slots = num_blocks * block_size
    perm = torch.randperm(total_slots, device=device)[:total_kv_len]
    flat_starts = perm.to(torch.int64) * per_token_size
    slot_fp8 = flat_starts
    slot_scale = flat_starts + HEAD_DIM

    # C++ op (handles non-contiguous strides internally)
    cpp_fp8, cpp_scale = torch.ops.trtllm.indexer_k_cache_gather_op(
        k_cache_nc, slot_fp8, slot_scale, k_token_start, num_tokens, HEAD_DIM
    )

    # Reference uses contiguous copy
    ref_fp8, ref_scale = _reference_indexer_k_cache_gather(
        k_cache_contig, slot_fp8, slot_scale, k_token_start, num_tokens
    )

    assert cpp_fp8.shape == ref_fp8.shape
    assert cpp_scale.shape == ref_scale.shape
    assert torch.equal(cpp_fp8.view(torch.uint8), ref_fp8.view(torch.uint8)), (
        "FP8 data mismatch (non-contiguous)"
    )
    assert torch.equal(cpp_scale.view(torch.uint8), ref_scale.view(torch.uint8)), (
        "Scale data mismatch (non-contiguous)"
    )


@pytest.mark.parametrize(
    "total_kv_len,num_blocks,block_size,k_token_start,num_tokens",
    [
        # FP4 indexer K cache layout: 64 bytes of packed E2M1 codes (two per
        # byte) + 4 bytes of int32 scale (four UE8M0 exponents packed
        # little-endian) = 68 bytes per token. The gather op must accept
        # head_dim=64 and return (num_tokens, 64) bytes that the caller
        # reinterprets as int8 via .view(torch.int8).
        (64, 8, 8, 0, 64),
        (128, 16, 8, 32, 64),
        (512, 64, 8, 100, 300),
    ],
)
def test_indexer_k_cache_gather_contiguous_fp4(
    total_kv_len,
    num_blocks,
    block_size,
    k_token_start,
    num_tokens,
):
    """Exercise the FP4 cache layout (head_dim=64, per-token size=68 B)."""
    device = torch.device("cuda")
    fp4_head_dim = 64
    fp4_bytes_per_token = fp4_head_dim + SCALE_BYTES  # 68

    k_cache = torch.randint(
        0,
        256,
        (num_blocks, block_size, 1, fp4_bytes_per_token),
        dtype=torch.uint8,
        device=device,
    )
    total_slots = num_blocks * block_size
    perm = torch.randperm(total_slots, device=device)[:total_kv_len]
    flat_starts = perm.to(torch.int64) * fp4_bytes_per_token
    slot_fp8 = flat_starts
    slot_scale = flat_starts + fp4_head_dim

    cpp_fp8, cpp_scale = torch.ops.trtllm.indexer_k_cache_gather_op(
        k_cache, slot_fp8, slot_scale, k_token_start, num_tokens, fp4_head_dim
    )

    # Reference: flat-byte gather mirroring the C++ op.
    k_cache_flat = k_cache.contiguous().reshape(-1)
    fp8_bases = slot_fp8[k_token_start : k_token_start + num_tokens]
    byte_offsets_fp8 = torch.arange(fp4_head_dim, device=device, dtype=torch.int64)
    ref_fp8 = k_cache_flat[fp8_bases.unsqueeze(1) + byte_offsets_fp8.unsqueeze(0)]
    scale_bases = slot_scale[k_token_start : k_token_start + num_tokens]
    byte_offsets_scale = torch.arange(SCALE_BYTES, device=device, dtype=torch.int64)
    ref_scale = k_cache_flat[scale_bases.unsqueeze(1) + byte_offsets_scale.unsqueeze(0)]

    assert cpp_fp8.shape == (num_tokens, fp4_head_dim)
    assert cpp_scale.shape == (num_tokens, 1)
    assert torch.equal(cpp_fp8.view(torch.uint8), ref_fp8), "FP4 gather data mismatch"
    assert torch.equal(cpp_scale.view(torch.uint8), ref_scale), "FP4 gather scale mismatch"


def test_indexer_k_cache_gather_empty():
    """Zero-length gather should return correctly shaped empty tensors."""
    device = torch.device("cuda")
    k_cache = torch.randint(0, 256, (4, 8, 1, BYTES_PER_TOKEN), dtype=torch.uint8, device=device)
    slot_fp8 = torch.zeros(10, dtype=torch.int64, device=device)
    slot_scale = torch.zeros(10, dtype=torch.int64, device=device)

    k_fp8, k_scale = torch.ops.trtllm.indexer_k_cache_gather_op(
        k_cache, slot_fp8, slot_scale, k_token_start=5, num_tokens=0, head_dim=HEAD_DIM
    )

    assert k_fp8.shape == (0, HEAD_DIM)
    assert k_scale.shape == (0, 1)
    assert k_fp8.dtype == torch.float8_e4m3fn
    assert k_scale.dtype == torch.float32


# ===================================================================
# Test 2: convert_req_index_to_global
# ===================================================================


def _reference_convert_req_index_to_global(
    req_id: torch.Tensor,
    block_table: torch.Tensor,
    token_indices: torch.Tensor,
    block_size: int,
    stride_factor: int,
    layer_id: int,
) -> torch.Tensor:
    """Python reference for convert_req_index_to_global.

    For each (token_id, indice_id):
        tok = token_indices[token_id, indice_id]
        if tok == -1:
            out = -1
        else:
            block_id = tok // block_size
            inblock_off = tok % block_size + layer_id * block_size
            req = req_id[token_id]
            base = block_table[req, block_id]
            if block_id >= max_blocks_per_req or base < 0:
                out = -1
            else:
                out = base * stride_factor + inblock_off
    """
    num_tokens, num_topk = token_indices.shape
    max_blocks_per_req = block_table.shape[1]

    out = torch.empty_like(token_indices)
    # Move to CPU for the reference loop
    req_id_cpu = req_id.cpu()
    block_table_cpu = block_table.cpu()
    token_indices_cpu = token_indices.cpu()
    out_cpu = out.cpu()

    for i in range(num_tokens):
        req = req_id_cpu[i].item()
        for j in range(num_topk):
            tok = token_indices_cpu[i, j].item()
            if tok < 0:
                out_cpu[i, j] = -1
                continue
            block_id = tok // block_size
            inblock_off = tok % block_size + layer_id * block_size
            if block_id >= max_blocks_per_req:
                out_cpu[i, j] = -1
                continue
            base = block_table_cpu[req, block_id].item()
            if base < 0:
                out_cpu[i, j] = -1
                continue
            out_cpu[i, j] = base * stride_factor + inblock_off

    return out_cpu.to(token_indices.device)


@pytest.mark.parametrize(
    "num_tokens,num_requests,num_topk,block_size,stride_factor,layer_id",
    [
        # Basic case: contiguous pool (stride_factor == block_size), layer 0
        (4, 2, 128, 64, 64, 0),
        # Layer interleaving: stride_factor > block_size
        (4, 2, 128, 64, 192, 1),
        # Single token
        (1, 1, 128, 64, 64, 0),
        # Larger batch
        (32, 8, 256, 64, 64, 0),
        # Small block_size
        (8, 4, 128, 16, 16, 0),
        # layer_id > 0 with contiguous pool
        (4, 2, 128, 64, 64, 2),
        # Large topk
        (4, 2, 2048, 64, 192, 1),
    ],
)
def test_convert_req_index_to_global(
    num_tokens,
    num_requests,
    num_topk,
    block_size,
    stride_factor,
    layer_id,
):
    """Test C++ op against Python reference."""
    device = torch.device("cuda")
    torch.manual_seed(42)

    max_kv_len = 4096
    max_blocks_per_req = (max_kv_len + block_size - 1) // block_size

    # req_id: which request each token belongs to
    req_id = torch.randint(0, num_requests, (num_tokens,), dtype=torch.int32, device=device)

    # block_table: maps (request, block_id) → physical block index
    # Use positive values; some entries can be -1 (padding)
    block_table = torch.randint(
        0, 1000, (num_requests, max_blocks_per_req), dtype=torch.int32, device=device
    )
    # Add some padding (-1) in later blocks
    block_table[:, max_blocks_per_req // 2 :] = -1

    # token_indices: request-local token positions, some -1 (invalid)
    max_valid_token = (max_blocks_per_req // 2) * block_size - 1
    token_indices = torch.randint(
        0, max(max_valid_token, 1), (num_tokens, num_topk), dtype=torch.int32, device=device
    )
    # Sprinkle -1s for invalid tokens (~20%)
    invalid_mask = torch.rand(num_tokens, num_topk, device=device) < 0.2
    token_indices[invalid_mask] = -1

    # C++ op
    cpp_out = torch.ops.trtllm.convert_req_index_to_global(
        req_id, block_table, token_indices, block_size, num_topk, stride_factor, layer_id
    )

    # Reference
    ref_out = _reference_convert_req_index_to_global(
        req_id, block_table, token_indices, block_size, stride_factor, layer_id
    )

    assert cpp_out.shape == ref_out.shape
    assert torch.equal(cpp_out, ref_out), (
        f"Mismatch found.\n"
        f"  First diff at: {(cpp_out != ref_out).nonzero(as_tuple=False)[0].tolist()}\n"
        f"  cpp: {cpp_out[(cpp_out != ref_out)][:5]}\n"
        f"  ref: {ref_out[(cpp_out != ref_out)][:5]}"
    )


def test_convert_req_index_to_global_all_invalid():
    """All token_indices are -1 → entire output should be -1."""
    device = torch.device("cuda")
    num_tokens, num_topk, block_size = 4, 128, 64

    req_id = torch.zeros(num_tokens, dtype=torch.int32, device=device)
    block_table = torch.ones(1, 16, dtype=torch.int32, device=device) * 100
    token_indices = torch.full((num_tokens, num_topk), -1, dtype=torch.int32, device=device)

    out = torch.ops.trtllm.convert_req_index_to_global(
        req_id, block_table, token_indices, block_size, num_topk, block_size, 0
    )

    assert (out == -1).all(), "All outputs should be -1 for all-invalid input"


def test_convert_req_index_to_global_block_table_padding():
    """block_table entries of -1 should produce -1 in output."""
    device = torch.device("cuda")
    num_tokens, num_topk, block_size = 2, 64, 16

    req_id = torch.zeros(num_tokens, dtype=torch.int32, device=device)
    # All block_table entries are -1 (no valid blocks)
    block_table = torch.full((1, 8), -1, dtype=torch.int32, device=device)
    # Valid-looking token indices that would map to these blocks
    token_indices = torch.randint(0, 128, (num_tokens, num_topk), dtype=torch.int32, device=device)

    out = torch.ops.trtllm.convert_req_index_to_global(
        req_id, block_table, token_indices, block_size, num_topk, block_size, 0
    )

    assert (out == -1).all(), "All outputs should be -1 when block_table is all padding"


# ===================================================================
# Test 2b: convert_req_index_to_global_grouped (cross-layer fan-out)
# ===================================================================
#
# The grouped op emits ``[group_size, num_tokens, num_topk]`` in one launch;
# slice ``[g]`` must be bit-identical to the single-layer op called with
# ``layer_id = layer_ids[g]`` (same req_id / block_table / token_indices, only
# the additive ``layer_id * block_size`` term differs per member). These tests
# pin that equivalence directly against the shipped single-layer op (and the
# Python reference), so no runtime shadow check is needed in the model path.


def _reference_convert_req_index_to_global_grouped(
    req_id: torch.Tensor,
    block_table: torch.Tensor,
    token_indices: torch.Tensor,
    block_size: int,
    stride_factor: int,
    layer_ids: torch.Tensor,
) -> torch.Tensor:
    """Reference for the grouped op: stack the single-layer reference over
    ``layer_ids`` (all members share ``stride_factor``)."""
    slices = [
        _reference_convert_req_index_to_global(
            req_id, block_table, token_indices, block_size, stride_factor, int(lid)
        )
        for lid in layer_ids.cpu().tolist()
    ]
    return torch.stack(slices, dim=0)


def _make_convert_inputs(num_tokens, num_requests, num_topk, block_size, device, seed=42):
    """Build (req_id, block_table, token_indices) with a mix of valid tokens,
    invalid (-1) tokens, and block-table padding -- mirrors the single-op test."""
    torch.manual_seed(seed)
    max_kv_len = 4096
    max_blocks_per_req = (max_kv_len + block_size - 1) // block_size

    req_id = torch.randint(0, num_requests, (num_tokens,), dtype=torch.int32, device=device)

    block_table = torch.randint(
        0, 1000, (num_requests, max_blocks_per_req), dtype=torch.int32, device=device
    )
    # Padding (-1) in later blocks.
    block_table[:, max_blocks_per_req // 2 :] = -1

    max_valid_token = (max_blocks_per_req // 2) * block_size - 1
    token_indices = torch.randint(
        0, max(max_valid_token, 1), (num_tokens, num_topk), dtype=torch.int32, device=device
    )
    # Sprinkle -1s for invalid tokens (~20%).
    invalid_mask = torch.rand(num_tokens, num_topk, device=device) < 0.2
    token_indices[invalid_mask] = -1
    return req_id, block_table, token_indices


@pytest.mark.parametrize(
    "num_tokens,num_requests,num_topk,block_size,stride_factor,layer_ids",
    [
        # group_size 1 (degenerate -- must still equal the single op).
        (4, 2, 128, 64, 64, [0]),
        # group_size 2, contiguous pool (stride_factor == block_size).
        (4, 2, 128, 64, 64, [0, 1]),
        # group_size 4, arbitrary / non-monotonic layer offsets, interleaved pool.
        (8, 4, 256, 64, 192, [3, 0, 7, 1]),
        # group_size 5 -- a typical MTP verification-window fan-out.
        (16, 8, 256, 64, 320, [0, 1, 2, 3, 4]),
        # top-k widths straddling the 256-thread block boundary.
        (4, 2, 1, 64, 64, [0, 2]),
        (4, 2, 255, 64, 64, [1, 0]),
        (4, 2, 256, 64, 64, [0, 1]),
        (4, 2, 257, 64, 64, [2, 5]),
        (4, 2, 513, 64, 192, [0, 3, 1]),
        (4, 2, 2048, 64, 192, [0, 1, 2, 3]),
        # small block_size.
        (8, 4, 128, 16, 16, [0, 1, 2]),
        # single token, large layer offsets.
        (1, 1, 128, 64, 64, [0, 4]),
    ],
)
def test_convert_req_index_to_global_grouped(
    num_tokens,
    num_requests,
    num_topk,
    block_size,
    stride_factor,
    layer_ids,
):
    """Grouped op vs (1) the shipped single-layer op per member and (2) the
    Python reference."""
    device = torch.device("cuda")
    req_id, block_table, token_indices = _make_convert_inputs(
        num_tokens, num_requests, num_topk, block_size, device
    )
    layer_ids_t = torch.tensor(layer_ids, dtype=torch.int32, device=device)

    grouped = torch.ops.trtllm.convert_req_index_to_global_grouped(
        req_id, block_table, token_indices, block_size, num_topk, stride_factor, layer_ids_t
    )
    assert grouped.shape == (len(layer_ids), num_tokens, num_topk)

    # (1) Each slice must be bit-identical to the shipped single-layer op.
    for g, lid in enumerate(layer_ids):
        single = torch.ops.trtllm.convert_req_index_to_global(
            req_id, block_table, token_indices, block_size, num_topk, stride_factor, int(lid)
        )
        assert torch.equal(grouped[g], single), (
            f"grouped slice {g} (layer_id={lid}) differs from the single-layer op"
        )

    # (2) And match the independent Python reference.
    ref = _reference_convert_req_index_to_global_grouped(
        req_id, block_table, token_indices, block_size, stride_factor, layer_ids_t
    )
    assert torch.equal(grouped, ref)


def test_convert_req_index_to_global_grouped_noncontiguous():
    """Non-contiguous inputs must produce the same result as the single op."""
    device = torch.device("cuda")
    num_tokens, num_requests, num_topk, block_size, stride_factor = 8, 4, 128, 64, 192
    layer_ids = [2, 0, 1]
    req_id, block_table, token_indices = _make_convert_inputs(
        num_tokens, num_requests, num_topk, block_size, device
    )
    # Make token_indices and block_table non-contiguous via a stride-swapped view.
    token_indices_nc = torch.as_strided(
        token_indices, token_indices.shape, (1, token_indices.shape[0])
    )
    assert not token_indices_nc.is_contiguous()
    block_table_nc = torch.as_strided(block_table, block_table.shape, (1, block_table.shape[0]))
    assert not block_table_nc.is_contiguous()
    layer_ids_t = torch.tensor(layer_ids, dtype=torch.int32, device=device)

    grouped = torch.ops.trtllm.convert_req_index_to_global_grouped(
        req_id, block_table_nc, token_indices_nc, block_size, num_topk, stride_factor, layer_ids_t
    )
    for g, lid in enumerate(layer_ids):
        single = torch.ops.trtllm.convert_req_index_to_global(
            req_id, block_table_nc, token_indices_nc, block_size, num_topk, stride_factor, int(lid)
        )
        assert torch.equal(grouped[g], single)


def test_convert_req_index_to_global_grouped_oob_block_id():
    """token indices whose block_id exceeds the block-table extent -> -1."""
    device = torch.device("cuda")
    num_tokens, num_topk, block_size, max_blocks_per_req = 2, 64, 16, 8
    req_id = torch.zeros(num_tokens, dtype=torch.int32, device=device)
    block_table = torch.full((1, max_blocks_per_req), 100, dtype=torch.int32, device=device)
    # Every token maps to a block_id >= max_blocks_per_req.
    token_indices = torch.full(
        (num_tokens, num_topk),
        max_blocks_per_req * block_size + 5,
        dtype=torch.int32,
        device=device,
    )
    layer_ids = torch.tensor([0, 1, 3], dtype=torch.int32, device=device)

    out = torch.ops.trtllm.convert_req_index_to_global_grouped(
        req_id, block_table, token_indices, block_size, num_topk, block_size, layer_ids
    )
    assert out.shape == (3, num_tokens, num_topk)
    assert (out == -1).all(), "OOB block ids should map to -1 for all members"


def test_convert_req_index_to_global_grouped_cuda_graph():
    """The grouped op must be CUDA-graph-safe: capture once, then replay with
    changed input contents and stay bit-exact vs eager."""
    device = torch.device("cuda")
    num_tokens, num_requests, num_topk, block_size, stride_factor = 8, 4, 256, 64, 192
    layer_ids = [3, 0, 1, 2]
    max_blocks_per_req = (4096 + block_size - 1) // block_size

    # Static input buffers (graph capture pins these addresses).
    req_id = torch.zeros(num_tokens, dtype=torch.int32, device=device)
    block_table = torch.zeros(num_requests, max_blocks_per_req, dtype=torch.int32, device=device)
    token_indices = torch.zeros(num_tokens, num_topk, dtype=torch.int32, device=device)
    layer_ids_t = torch.tensor(layer_ids, dtype=torch.int32, device=device)

    def fill(seed):
        r, bt, ti = _make_convert_inputs(
            num_tokens, num_requests, num_topk, block_size, device, seed=seed
        )
        req_id.copy_(r)
        block_table.copy_(bt)
        token_indices.copy_(ti)

    fill(seed=1)
    # Warmup on a side stream before capture.
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        torch.ops.trtllm.convert_req_index_to_global_grouped(
            req_id, block_table, token_indices, block_size, num_topk, stride_factor, layer_ids_t
        )
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = torch.ops.trtllm.convert_req_index_to_global_grouped(
            req_id, block_table, token_indices, block_size, num_topk, stride_factor, layer_ids_t
        )

    for seed in (2, 3):
        fill(seed=seed)
        graph.replay()
        torch.cuda.synchronize()
        ref = _reference_convert_req_index_to_global_grouped(
            req_id, block_table, token_indices, block_size, stride_factor, layer_ids_t
        )
        assert torch.equal(out, ref), f"grouped op diverged on graph replay (seed={seed})"


# ===================================================================
# Test 3: native CuTe DSL Indexer-Q projection + RoPE + FP4 fusion
# ===================================================================


@skip_pre_blackwell
@pytest.mark.parametrize("num_tokens", [1, 4, 5, 8, 16, 32, 64, 128])
def test_cute_dsl_fp8_indexer_q_gemm_rope_fp4_matches_unfused(num_tokens):
    """The CuTe DSL fusion must match the production chain bit for bit."""
    from _torch.helpers import per_block_cast_to_fp8_e8m0

    from tensorrt_llm._torch.autotuner import DistributedTuningStrategy, OptimizationProfile
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import CuteDSLIndexerQBlackwellRunner
    from tensorrt_llm.quantization.utils import fp8_utils

    torch.manual_seed(2026)
    n_heads = 64
    hidden_size = 1536
    output_size = n_heads * HEAD_DIM
    max_position = num_tokens * 2

    qr = torch.randn(num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(output_size, hidden_size, device="cuda", dtype=torch.bfloat16)
    weight_fp8, weight_scale = per_block_cast_to_fp8_e8m0(weight)

    weight_scale_deepgemm = fp8_utils.transform_sf_into_required_layout(
        weight_scale,
        mn=output_size,
        k=hidden_size,
        recipe=(1, 128, 128),
        is_sfa=False,
    )
    weight_scale_cutedsl = weight_scale.repeat_interleave(128, dim=0)[:output_size]
    weight_scale_cutedsl = weight_scale_cutedsl.repeat_interleave(4, dim=1)
    weight_scale_cutedsl = torch.ops.trtllm.block_scale_interleave(
        weight_scale_cutedsl.to(torch.float8_e8m0fnu).view(torch.uint8)
    )

    angles = torch.randn(max_position, HEAD_DIM // 4, device="cuda", dtype=torch.float32)
    cos_sin_cache = torch.stack((angles.cos(), angles.sin()), dim=1).contiguous()
    position_ids = torch.arange(num_tokens, device="cuda", dtype=torch.int32) * 2
    alpha = torch.ones(1, device="cuda", dtype=torch.float32)

    runner = CuteDSLIndexerQBlackwellRunner(use_tvm_ffi=False)
    assert runner.tuning_config.exclude_from_cache
    assert runner.tuning_config.distributed_tuning_strategy == DistributedTuningStrategy.INDEPENDENT
    inputs = [
        qr,
        weight_fp8,
        weight_scale_cutedsl,
        position_ids,
        cos_sin_cache.view(max_position, HEAD_DIM // 2),
        alpha,
    ]
    tactics = runner.get_valid_tactics(inputs, OptimizationProfile())
    if num_tokens <= 16:
        assert all(tactic in tactics for tactic in runner._small_m_tactics)
    else:
        assert all(tactic[0] != "swap_ab" for tactic in tactics)
    assert ("native", (256, 128), (2, 1), False, 0) in tactics

    packed, scale = torch.ops.trtllm.cute_dsl_fp8_indexer_q_gemm_rope_fp4_blackwell(
        *inputs, use_tvm_ffi=False
    )

    q_ref = torch.ops.trtllm.fp8_swap_ab_gemm(
        qr,
        weight_fp8,
        weight_scale_deepgemm,
        disable_ue8m0_cast=True,
    ).view(num_tokens, n_heads, HEAD_DIM)
    torch.ops.trtllm.mla_rope_inplace(
        q_ref,
        position_ids,
        cos_sin_cache,
        n_heads,
        HEAD_DIM // 2,
        HEAD_DIM // 2,
        False,
        False,
    )
    packed_ref, scale_ref = torch.ops.trtllm.fused_cat_fp4(
        q_ref[..., : HEAD_DIM // 2], q_ref[..., HEAD_DIM // 2 :]
    )

    assert packed.shape == (num_tokens, output_size // 2)
    assert scale.shape == (num_tokens, n_heads)
    assert torch.equal(packed.view_as(packed_ref), packed_ref)
    assert torch.equal(scale.view_as(scale_ref), scale_ref)

    if num_tokens == 8:
        # One CTA processes all 64 tiles and reuses the shared epilogue stages.
        # The runner cache key omits the cluster limit, so use a fresh cache.
        tactic = ("swap_ab", (128, 16), (1, 1), False, 8)
        assert tactic in tactics
        with (
            patch.object(CuteDSLIndexerQBlackwellRunner, "kernel_cache", {}),
            patch("cutlass.utils.HardwareInfo.get_max_active_clusters", return_value=1) as limit,
        ):
            packed, scale = runner(inputs, tactic=tactic)
            limit.assert_called_once_with(1)
            assert torch.equal(packed.view_as(packed_ref), packed_ref)
            assert torch.equal(scale.view_as(scale_ref), scale_ref)


# ===================================================================
# Test 4: fused_cat_fp4 — bit-exact indexer quantization
# ===================================================================


def _fp4_indexer_quantize_reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 128-wide rows with block-32 UE8M0 scales and ties toward zero."""
    rows = x.float().reshape(-1, HEAD_DIM)
    blocks = rows.reshape(-1, HEAD_DIM // 32, 32)
    amax = blocks.abs().amax(dim=-1).clamp_min(1.0e-12)
    scale_exponents = torch.ceil(torch.log2(amax / 6.0))
    scales = torch.exp2(scale_exponents)
    normalized = blocks / scales.unsqueeze(-1)

    # Ordered representable magnitudes make argmin choose the lower magnitude
    # when two values are equally close. Quantized zero has no sign bit.
    levels = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32, device=x.device
    )
    distances = (normalized.abs().unsqueeze(-1) - levels).abs()
    magnitude_codes = distances.argmin(dim=-1)
    sign_bits = ((normalized < 0) & (magnitude_codes != 0)).to(torch.int64) << 3
    codes = (magnitude_codes | sign_bits).reshape(-1, HEAD_DIM)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.int8)

    scale_bytes = scale_exponents.to(torch.int64) + 127
    byte_shifts = torch.tensor([0, 8, 16, 24], device=x.device)
    packed_scales = (scale_bytes << byte_shifts).sum(dim=-1, keepdim=True).to(torch.int32)
    return packed, packed_scales


@skip_pre_blackwell
@pytest.mark.parametrize(
    "shape",
    [
        (4, 128),
        (1, 32, 128),
        (3, 7, 128),
        (2, 5, 4, 128),
    ],
)
@pytest.mark.parametrize("seed", [0, 42, 2026])
def test_fused_cat_fp4_matches_reference(shape: tuple[int, ...], seed: int) -> None:
    """Packed bytes and UE8M0 scales must match the indexer quantization contract."""
    torch.manual_seed(seed)
    head_dim = shape[-1]
    leading = shape[:-1]
    rope_dim = head_dim // 2
    pe = torch.randn(*leading, rope_dim, device="cuda", dtype=torch.bfloat16)
    nope = torch.randn(*leading, head_dim - rope_dim, device="cuda", dtype=torch.bfloat16)

    packed, scale = torch.ops.trtllm.fused_cat_fp4(pe, nope)

    # Reference expects 2D (M, head_dim); flatten leading dims.
    cat_2d = torch.cat([pe, nope], dim=-1).reshape(-1, head_dim).contiguous()
    ref_packed, ref_scale = _fp4_indexer_quantize_reference(cat_2d)

    M = packed.size(0)
    assert packed.shape == (M, head_dim // 2)
    assert scale.shape == (M, 1)
    assert torch.equal(
        packed.view(-1).contiguous(),
        ref_packed.reshape(-1).to(torch.int8).contiguous(),
    ), "FP4 packed bytes mismatch vs indexer reference"
    assert torch.equal(
        scale.view(-1).contiguous(),
        ref_scale.reshape(-1).to(torch.int32).contiguous(),
    ), "UE8M0 scale int32 mismatch vs indexer reference"


@skip_pre_blackwell
def test_fused_cat_fp4_midpoint_rounding() -> None:
    """All signed midpoints round toward zero; scales occupy four ordered bytes."""
    boundaries = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.bfloat16, device="cuda"
    )
    block = torch.zeros((7, 32), dtype=torch.bfloat16, device="cuda")
    block[:, 0] = boundaries - 0.0625
    block[:, 1] = boundaries
    block[:, 2] = boundaries + 0.0625
    block[:, 3:6] = -block[:, :3]
    # The endpoint anchors make every block's normalized maximum exactly six.
    block[:, 30] = 6.0
    block[:, 31] = -6.0
    scales = torch.tensor([0.25, 0.5, 1.0, 2.0], dtype=torch.bfloat16, device="cuda")
    rows = (block[:, None, :] * scales[None, :, None]).reshape(7, HEAD_DIM)

    expected_prefix = torch.tensor(
        [
            [0x00, 0x01, 0x90],
            [0x11, 0x92, 0xA9],
            [0x22, 0xA3, 0xBA],
            [0x33, 0xB4, 0xCB],
            [0x44, 0xC5, 0xDC],
            [0x55, 0xD6, 0xED],
            [0x66, 0xE7, 0xFE],
        ],
        dtype=torch.uint8,
        device="cuda",
    )
    expected_block = torch.zeros((7, 16), dtype=torch.uint8, device="cuda")
    expected_block[:, :3] = expected_prefix
    expected_block[:, 15] = 0xF7
    expected_packed = expected_block.repeat(1, 4).view(torch.int8)
    # Exponents -2, -1, 0, 1 become UE8M0 bytes 125, 126, 127, 128.
    expected_scales = torch.full((7, 1), 0x807F7E7D - (1 << 32), dtype=torch.int32, device="cuda")

    ref_packed, ref_scales = _fp4_indexer_quantize_reference(rows)
    assert torch.equal(ref_packed, expected_packed)
    assert torch.equal(ref_scales, expected_scales)

    packed, packed_scales = torch.ops.trtllm.fused_cat_fp4(rows[:, :64], rows[:, 64:])
    assert torch.equal(packed, expected_packed)
    assert torch.equal(packed_scales, expected_scales)


@skip_pre_blackwell
@pytest.mark.parametrize(
    "pe_dim,nope_dim",
    [
        (64, 64),
        (32, 96),
        (16, 112),
        (96, 32),
    ],
)
def test_fused_cat_fp4_shape_dispatch(pe_dim, nope_dim):
    """Verify the op handles asymmetric pe/nope splits and returns correct shapes."""
    torch.manual_seed(0)
    M = 8
    pe = torch.randn(M, pe_dim, device="cuda", dtype=torch.bfloat16)
    nope = torch.randn(M, nope_dim, device="cuda", dtype=torch.bfloat16)

    packed, scale = torch.ops.trtllm.fused_cat_fp4(pe, nope)

    assert packed.dtype == torch.int8
    assert scale.dtype == torch.int32
    assert packed.shape == (M, (pe_dim + nope_dim) // 2)
    assert scale.shape == (M, 1)


@skip_pre_blackwell
def test_fused_cat_fp4_noncontiguous_split():
    """Op must accept non-contiguous pe/nope views from torch.split()."""
    torch.manual_seed(0)
    M = 16
    head_dim = 128
    x = torch.randn(M, head_dim, device="cuda", dtype=torch.bfloat16)
    pe, nope = x.split([head_dim // 2, head_dim // 2], dim=-1)
    assert not pe.is_contiguous()

    packed, scale = torch.ops.trtllm.fused_cat_fp4(pe, nope)

    # Contiguous reference via pre-materialized copies.
    packed_ref, scale_ref = torch.ops.trtllm.fused_cat_fp4(pe.contiguous(), nope.contiguous())

    assert torch.equal(packed, packed_ref)
    assert torch.equal(scale, scale_ref)


@skip_pre_blackwell
@pytest.mark.parametrize(
    "num_tokens,n_heads",
    [
        # DSV3.2 production shapes from the 8192-token prefill warmup that
        # caused CUDA illegal-memory-access in test_nvfp4_multi_gpus[fp4_indexer]:
        # q has shape (num_tokens, n_heads=64, head_dim=128) and is split into
        # q_pe / q_nope along dim -1 — pe/nope are 3D non-contiguous views with
        # stride(-2) = 128 (inherited from the pre-split tensor).
        (24, 64),  # generation-warmup batch size with n_heads=64
        (2048, 64),  # smaller prefill chunk
        (8192, 64),  # full prefill warmup
    ],
)
def test_fused_cat_fp4_dsv32_prefill_shape(num_tokens, n_heads):
    """Reproduces the 3D split pattern the real DSV3.2 model feeds to
    fused_cat_fp4 during prefill, across growing token counts.

    After `q.view(-1, n_heads, head_dim).split([64, 64], dim=-1)`:
      q_pe   shape (num_tokens, n_heads, 64), stride (n_heads*128, 128, 1)
      q_nope shape (num_tokens, n_heads, 64), stride (n_heads*128, 128, 1)
    """
    torch.manual_seed(0)
    head_dim = 128
    q = torch.randn(num_tokens, n_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    q_pe, q_nope = q.split([head_dim // 2, head_dim // 2], dim=-1)
    assert not q_pe.is_contiguous()
    assert q_pe.stride(-2) == head_dim, f"expected stride(-2)={head_dim}, got {q_pe.stride(-2)}"

    packed, scale = torch.ops.trtllm.fused_cat_fp4(q_pe, q_nope)

    assert packed.shape == (num_tokens * n_heads, head_dim // 2)
    assert scale.shape == (num_tokens * n_heads, 1)

    # Bit-exact vs contiguous copies — stride independence.
    packed_ref, scale_ref = torch.ops.trtllm.fused_cat_fp4(q_pe.contiguous(), q_nope.contiguous())
    assert torch.equal(packed, packed_ref)
    assert torch.equal(scale, scale_ref)


@pytest.mark.parametrize(
    "num_tokens,num_requests,num_topk,block_size,stride_factor,layer_id",
    [
        # Vectorized (int4) path: contiguous rows, num_topk % 4 == 0, row count
        # not a multiple of the 4 rows per block -> exercises the tail block.
        (7, 3, 2048, 32, 2496, 5),
        (13, 4, 1024, 32, 32, 0),
        (1, 1, 4, 32, 32, 0),
        # Production shape: GLM 5.2 prefill (16k rows would be slow in the
        # Python reference; 256 rows cover >64 blocks of 4 rows).
        (256, 8, 2048, 32, 2496, 77),
        # Decode shapes: below the 512-row switch the row is split across
        # gridDim.y blocks (one row per block). 1 / 2 / 16 rows x 2048.
        (1, 1, 2048, 32, 2496, 3),
        (2, 2, 2048, 32, 2496, 0),
        (16, 8, 2048, 32, 2496, 77),
        # Around the switch between the two vectorized launches.
        (511, 8, 2048, 32, 2496, 1),
        (600, 8, 2048, 32, 2496, 1),
        # Fallback (scalar) path: num_topk not a multiple of 4.
        (9, 2, 130, 64, 192, 1),
        (5, 2, 2049, 32, 32, 0),
    ],
)
def test_convert_req_index_to_global_vectorized_paths(
    num_tokens, num_requests, num_topk, block_size, stride_factor, layer_id
):
    """The remap kernel has an int4 fast path (rows*num_topk % 4 == 0,
    contiguous, 16B-aligned) and a scalar fallback; both must match the
    reference exactly, including -1 for negative tokens, out-of-range blocks
    and padding block-table entries."""
    device = torch.device("cuda")
    torch.manual_seed(1234 + num_tokens * 7 + num_topk)
    max_blocks_per_req = 64
    req_id = torch.randint(0, num_requests, (num_tokens,), dtype=torch.int32, device=device)
    block_table = torch.randint(0, 5000, (num_requests, max_blocks_per_req), dtype=torch.int32, device=device)
    block_table[:, 48:] = -1  # padding entries
    # Token positions spanning valid, padding and out-of-range blocks.
    token_indices = torch.randint(
        0, max_blocks_per_req * block_size + 3 * block_size, (num_tokens, num_topk), dtype=torch.int32, device=device
    )
    token_indices[torch.rand(num_tokens, num_topk, device=device) < 0.15] = -1

    cpp_out = torch.ops.trtllm.convert_req_index_to_global(
        req_id, block_table, token_indices, block_size, num_topk, stride_factor, layer_id
    )
    ref_out = _reference_convert_req_index_to_global(
        req_id, block_table, token_indices, block_size, stride_factor, layer_id
    )
    assert torch.equal(cpp_out, ref_out), (
        f"Mismatch at {(cpp_out != ref_out).nonzero(as_tuple=False)[:3].tolist()}"
    )
    # Output is a fresh tensor of the same shape/dtype; input untouched.
    assert cpp_out.shape == token_indices.shape and cpp_out.dtype == torch.int32


def test_convert_req_index_to_global_layer_offset_is_additive():
    """global(layer) == global(0) + layer * block_size wherever valid: the
    invariant that lets the per-layer remap be hoisted in the future."""
    device = torch.device("cuda")
    torch.manual_seed(5)
    num_tokens, num_topk, block_size, stride_factor = 8, 512, 32, 2496
    req_id = torch.zeros(num_tokens, dtype=torch.int32, device=device)
    block_table = torch.arange(1, 65, dtype=torch.int32, device=device).view(1, 64)
    token_indices = torch.randint(0, 64 * block_size, (num_tokens, num_topk), dtype=torch.int32, device=device)
    token_indices[:, ::7] = -1
    out0 = torch.ops.trtllm.convert_req_index_to_global(
        req_id, block_table, token_indices, block_size, num_topk, stride_factor, 0
    )
    out5 = torch.ops.trtllm.convert_req_index_to_global(
        req_id, block_table, token_indices, block_size, num_topk, stride_factor, 5
    )
    valid = out0 >= 0
    assert torch.equal(valid, out5 >= 0)
    assert torch.equal(out5[valid], out0[valid] + 5 * block_size)
