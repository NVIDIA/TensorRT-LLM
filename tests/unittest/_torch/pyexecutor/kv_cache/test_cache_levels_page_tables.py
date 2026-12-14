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
"""The interface of ``KVCacheManagerV2`` for kernels that read both GPU levels: ``get_level_page_tables`` (the slot of
every block in gpu.hi and in gpu.lo) and ``get_low_level_pool_info`` (where the gpu.lo pool is and how its pages are
laid out), on a request of main's mixed-precision dtype whose middle blocks are in gpu.lo."""

import numpy as np
import pytest
import torch
from cache_levels_helpers import (
    built,
    device_bytes,
    finish,
    kv_config,
    needs_sm100,
    prefill,
    prompt,
    random_fp8,
    read_group,
    request,
)

from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.records import RECORD_BYTES, encode_records

pytestmark = needs_sm100

LATENT, INDEX_BYTES, LAYERS = 576, 132, 2  # the DSA family of cache_levels_helpers
POOL_INFO_KEYS = {
    "level",
    "layer_group_id",
    "base_address",
    "page_bytes",
    "num_slots",
    "tokens_per_block",
    "low_format",
}


def _mixed(family):
    return kv_config(
        family, dtype="mixed_nvfp4_fp8", mixed_precision_first_n=64, mixed_precision_last_n=64
    )


def _write_dsa_level0(manager, request_id, generator):
    """Known FP8 latents and indexer keys in the level-0 pages of a request (what the forward writes)."""
    block = int(manager.tokens_per_block)
    pool = manager.get_unique_primary_pool().view(torch.uint8)
    keys = [manager.get_indexer_k_cache_buffers(layer) for layer in range(LAYERS)]
    scale = int(manager.indexer_k_cache_page_scale)
    written = {}
    cache = manager.kv_cache_map[request_id]
    slots = list(cache.get_base_page_indices(read_group(manager)))[
        : -(-int(cache.capacity) // block)
    ]
    for index, slot in enumerate(slots):
        assert slot >= 0, (request_id, index)
        for layer in range(LAYERS):
            latent = random_fp8((block, LATENT), generator)
            key = random_fp8((block, INDEX_BYTES), generator)
            pool[slot, layer, 0].view(block, LATENT).copy_(latent)
            keys[layer][slot * scale].view(block, INDEX_BYTES).copy_(key)
            written[index, layer] = (latent, key)
    return written


@pytest.mark.parametrize("family", ["dsa", "dsv4", "dense"])
def test_every_block_is_in_one_of_the_two_page_tables(family):
    with built(family, _mixed(family)) as b:
        manager, native = b.manager, b.manager.impl
        one = request(1, prompt(family, 12 if family != "dsv4" else 6))
        prefill(b, one)
        group = read_group(manager)
        cache = manager.kv_cache_map[1]
        blocks = len(cache.get_page_info(group)["level"])
        lv0, lv1 = manager.get_level_page_tables([1, 999], blocks + 2, group)
        assert lv0.shape == lv1.shape == (2, blocks + 2) and lv0.dtype == lv1.dtype == np.int32
        assert (lv0[1] == -1).all() and (lv1[1] == -1).all()  # a request the manager does not know
        assert (lv0[0, blocks:] == -1).all() and (lv1[0, blocks:] == -1).all()
        assert list(lv0[0, :blocks]) == list(cache.get_base_page_indices(group))[:blocks]
        assert list(lv1[0, :blocks]) == list(cache.get_level_page_indices(1, group))[:blocks]
        assert ((lv0[0, :blocks] >= 0) != (lv1[0, :blocks] >= 0)).all()
        info = manager.get_low_level_pool_info(group)
        assert set(info) == POOL_INFO_KEYS
        assert (info["level"], info["layer_group_id"]) == (1, group)
        assert (
            info["tokens_per_block"] == b.family.block
            and info["low_format"] == manager.low_level_format
        )
        pool_base, page_bytes = native.get_level_pool(1, group)
        assert info["base_address"] == int(pool_base)
        assert info["page_bytes"] == int(page_bytes)
        assert info["num_slots"] > int(lv1[0].max())
        finish(b, one)


def test_a_gpu_lo_page_of_the_dsa_family_holds_the_records_and_the_indexer_keys_of_its_block():
    """The page a kernel reads at ``base_address + slot * page_bytes``: the 352-byte record of every token of each
    layer in layer order, then the indexer keys of each layer unchanged."""
    with built("dsa", _mixed("dsa")) as b:
        manager = b.manager
        generator = torch.Generator().manual_seed(20261204)
        written = {}
        one = request(1, prompt("dsa", 12))
        prefill(
            b, one, lambda r: written.update(_write_dsa_level0(manager, r.py_request_id, generator))
        )
        group = read_group(manager)
        tokens = int(manager.tokens_per_block)
        info = manager.get_low_level_pool_info(group)
        records_bytes = LAYERS * tokens * RECORD_BYTES
        assert info["page_bytes"] == records_bytes + LAYERS * tokens * INDEX_BYTES
        _, lv1 = manager.get_level_page_tables([1], 12, group)
        moved_blocks = np.flatnonzero(lv1[0] >= 0)
        assert list(moved_blocks) == list(range(2, 10))
        for index in moved_blocks:
            page = device_bytes(
                info["base_address"] + int(lv1[0, index]) * info["page_bytes"], info["page_bytes"]
            )
            for layer in range(LAYERS):
                latent, key = written[index, layer]
                records = page[layer * tokens * RECORD_BYTES : (layer + 1) * tokens * RECORD_BYTES]
                assert torch.equal(records.view(tokens, RECORD_BYTES), encode_records(latent)), (
                    index,
                    layer,
                )
                start = records_bytes + layer * tokens * INDEX_BYTES
                assert torch.equal(
                    page[start : start + tokens * INDEX_BYTES].view(tokens, INDEX_BYTES), key
                )
        # The blocks that stayed in gpu.hi hold the bytes written.
        pool = manager.get_unique_primary_pool().view(torch.uint8)
        lv0, _ = manager.get_level_page_tables([1], 12, group)
        for index in (0, 1, 10, 11):
            for layer in range(LAYERS):
                read = pool[int(lv0[0, index]), layer, 0].view(tokens, LATENT)
                assert torch.equal(read, written[index, layer][0]), (index, layer)
        finish(b, one)
