# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Dense attention over two GPU levels through main's mixed-precision staging (``MixedPrecisionKVStaging``).

A request of main's mixed-precision dtype on the dense base manager holds known FP8 values; its middle blocks are
in gpu.lo as main's NVFP4 row records. The staging copy presents gpu.hi blocks bit-exact and gpu.lo blocks as the
decode of their records; the step's new tokens are written back into level 0 only; and main's conversion kernel
neither reads nor writes a block whose page index is -1."""

import torch
from cache_levels_helpers import (
    built,
    device_bytes,
    finish,
    kv_config,
    needs_sm100,
    prefill,
    prompt,
    read_group,
    request,
)

from tensorrt_llm._torch.memory_buffer_utils import Buffers
from tensorrt_llm.bindings import DataType

pytestmark = needs_sm100

BLOCK = 32
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def _random_fp8(shape, generator):
    magnitude = torch.randint(0, 0x7F, shape, generator=generator, dtype=torch.uint8)
    sign = torch.randint(0, 2, shape, generator=generator, dtype=torch.uint8) << 7
    return (magnitude | sign).cuda().view(torch.float8_e4m3fn)


def _bytes(tensor):
    return tensor.contiguous().view(torch.uint8)


def _decode_rows(records, head_dim):
    """Independent decode of NVFP4 row records of an FP8 cache ``[..., row_bytes]`` -> ``[..., head_dim]`` FP8 (the
    oracle of main's mixed-precision tests: E2M1 value times its E4M3 block scale, divided by 6)."""
    packed = records[..., : head_dim // 2]
    scales = records[..., head_dim // 2 : head_dim // 2 + head_dim // 16].contiguous()
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).long().flatten(-2)
    block_scales = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    values = torch.tensor(E2M1, device=records.device)[codes] * block_scales / 6
    return values.to(torch.bfloat16).float().clamp(-448, 448).to(torch.float8_e4m3fn)


def _staged(manager, request_id, prompt_len, name, new=0):
    """The staging copy of one metadata, updated for a step of the request."""
    staging = manager.cache_levels_reader.create_staging(
        manager,
        Buffers(),
        rows=2,
        layout="NHD",
        pool_layout="NHD",
        tokens_per_block=BLOCK,
        name=name,
    )
    staging.update([request_id], [prompt_len], [new], capture_graph=False)
    return staging


def _low_rows(manager, layer, slot):
    """The NVFP4 row records of one layer in the gpu.lo page at ``slot``: ``[kv, tokens, heads, row bytes]``."""
    staged = manager.cache_levels_reader.layout.layers[layer]
    pages = manager.cache_levels_reader.layout.groups[staged.layer_group_id]
    rows = staged.kv_factor * BLOCK * staged.num_kv_heads
    page = device_bytes(int(pages.pool_base) + slot * int(pages.page_bytes), int(pages.page_bytes))
    region = page[staged.low_offset : staged.low_offset + rows * staged.low_row_bytes]
    return region.view(
        staged.kv_factor, BLOCK, staged.num_kv_heads, staged.low_row_bytes
    ), staged.head_dim


class _Written:
    """Known FP8 values in the level-0 pages of a request (what the forward writes), per (layer, block)."""

    def __init__(self, manager, seed):
        self.manager, self.values = manager, {}
        self.generator = torch.Generator().manual_seed(seed)

    def __call__(self, one):
        for layer in sorted(self.manager.layer_offsets):
            view = self.manager.get_buffers(layer, "NHD")
            pages = self.manager.get_batch_cache_indices([one.py_request_id], layer)[0]
            for block, page in enumerate(pages):
                if page >= 0:
                    self.values[layer, block] = _random_fp8(tuple(view.shape[1:]), self.generator)
                    view[page].copy_(self.values[layer, block])


def _mixed():
    return kv_config(
        "dense", dtype="mixed_nvfp4_fp8", mixed_precision_first_n=64, mixed_precision_last_n=64
    )


def test_the_staging_presents_both_levels():
    with built("dense", _mixed()) as b:
        manager = b.manager
        assert manager.cache_levels_reader.kind == "staging"
        written = _Written(manager, seed=1)
        one = request(1, prompt("dense", 12))
        prefill(b, one, written)
        group = read_group(manager)
        cache = manager.kv_cache_map[1]
        level1 = list(cache.get_level_page_indices(1, group))[:12]
        assert [slot >= 0 for slot in level1] == [False] * 2 + [True] * 8 + [False] * 2
        staging = _staged(manager, 1, 12 * BLOCK, "both_levels")
        for layer in sorted(manager.layer_offsets):
            staging.convert(layer)
            torch.cuda.synchronize()
            view = staging.get_buffers(layer, "NHD")
            for block in range(12):
                staged = view[block]  # batch row 0
                if level1[block] >= 0:
                    records, head_dim = _low_rows(manager, layer, level1[block])
                    expected = _decode_rows(records, head_dim)
                else:
                    expected = written.values[layer, block]
                assert torch.equal(_bytes(staged), _bytes(expected)), (layer, block)
        finish(b, one)


def test_the_new_tokens_are_written_back_into_level_0_only():
    with built("dense", _mixed()) as b:
        manager = b.manager
        written = _Written(manager, seed=2)
        one = request(1, prompt("dense", 12))
        prefill(b, one, written)
        pages = manager.cache_levels_reader.layout.groups[read_group(manager)]
        low_pool = device_bytes(int(pages.pool_base), int(pages.num_slots) * int(pages.page_bytes))
        before = low_pool.clone()
        # The next step writes one token past the prompt: block 12.
        assert manager.try_allocate_generation(one)
        cached = 12 * BLOCK
        staging = _staged(manager, 1, cached, "write_back", new=1)
        generator = torch.Generator().manual_seed(3)
        for layer in sorted(manager.layer_offsets):
            staging.convert(layer)
            view = staging.get_buffers(layer, "NHD")
            value = _random_fp8(tuple(view.shape[1:2]) + tuple(view.shape[3:]), generator)
            view[cached // BLOCK, :, cached % BLOCK].copy_(value)  # what the attention call appends
            staging.convert(layer, writeback=True)
            torch.cuda.synchronize()
            page = manager.get_batch_cache_indices([1], layer)[0][cached // BLOCK]
            level0 = manager.get_buffers(layer, "NHD")[page]
            assert torch.equal(_bytes(level0[:, cached % BLOCK]), _bytes(value)), layer
            # The cached blocks of level 0 are untouched.
            for block in (0, 1, 10, 11):
                page = manager.get_batch_cache_indices([1], layer)[0][block]
                assert torch.equal(
                    _bytes(manager.get_buffers(layer, "NHD")[page]),
                    _bytes(written.values[layer, block]),
                )
        assert torch.equal(low_pool, before), "the write-back wrote into the gpu.lo pool"
        finish(b, one)


def test_a_block_without_a_page_is_neither_read_nor_written():
    """Main's conversion kernel: a table entry of -1 is skipped, in the low pool and in the memory in front of it."""
    from tensorrt_llm._torch.attention.kernels.blackwell import mixed_precision_kv as kernels
    from tensorrt_llm._torch.attention.kernels.blackwell.mixed_precision_kv import (
        get_mixed_precision_kv_row_bytes,
    )

    dtype, width, heads, tokens = torch.bfloat16, 64, 2, 32
    generator = torch.Generator(device="cuda").manual_seed(5)
    pool = torch.randn((2, 2, tokens, heads, width), generator=generator, device="cuda").to(dtype)
    # Two pages of low pool with one page of other memory in front: page -1 of the low pool.
    memory = torch.full(
        (3, 2, tokens, heads, get_mixed_precision_kv_row_bytes(DataType.NVFP4, width)),
        23,
        dtype=torch.uint8,
        device="cuda",
    )
    high = torch.zeros((2, 2, tokens, heads, width), dtype=dtype, device="cuda")
    tables = torch.tensor([[[-1, -1]], [[1, 0]]], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([[0], [40]], dtype=torch.int32, device="cuda")
    kernels.convert_mixed_precision_kv(
        True, 40, pool, memory[1:], high, tables, lengths, "NHD", low_dtype=DataType.NVFP4
    )
    torch.cuda.synchronize()
    assert int((memory != 23).sum()) == 0, "the write touched the low pool or the memory before it"
    assert torch.equal(_bytes(high[1]), _bytes(pool[0]))
    assert torch.equal(_bytes(high[0][:, :8]), _bytes(pool[1][:, :8]))
    assert int(_bytes(high[0][:, 8:]).sum()) == 0
