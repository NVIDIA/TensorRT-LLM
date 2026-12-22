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
"""CPU coverage for the extent of a pinned per-layer page-table copy."""

import random
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv

pytestmark = pytest.mark.cpu_only


def test_per_layer_copy_clears_the_old_extent() -> None:
    width = 256
    manager = object.__new__(kv.KVCacheManagerV2)
    manager.max_blocks_per_seq = width
    manager.max_beam_width = 1
    manager.kv_cache_type = kv.CacheTypeCpp.SELF
    manager._context_cache_policy = None
    manager.enable_swa_scratch_reuse = False
    manager._page_table_rows = slice(0, 2)
    manager._page_table_materializer = SimpleNamespace(uses_device_staging=False)
    manager._stream = None
    manager.kv_cache_map = {}
    source = torch.empty((2, 1, 2, width), dtype=torch.int32)
    dst = torch.empty_like(source)
    idx = torch.tensor([0], dtype=torch.int32)
    copied = []

    def copy(
        out: torch.Tensor, rows: torch.Tensor, count: int, blocks: int, stream: object
    ) -> None:
        assert count == 1 and rows is idx
        copied.append(blocks)
        out[..., :blocks].copy_(source[..., :blocks])

    def step(request_id: int, blocks: int, out: torch.Tensor) -> None:
        manager.kv_cache_map[request_id] = SimpleNamespace(num_blocks=blocks, batch_row=None)
        source.fill_(kv.BAD_PAGE_INDEX)
        source[..., :blocks].fill_(request_id)
        manager._copy_batch_block_offsets_per_layer(out, [request_id], idx, 0, 1, None)
        torch.testing.assert_close(out, source)

    with patch.object(manager, "_copy_per_layer_block_offsets", side_effect=copy):
        step(1, 120, dst)
        step(1, 121, dst)
        assert copied == [width, width]
        manager.limit_per_layer_block_offsets = True
        step(1, 121, dst)
        step(2, 2, dst)
        step(2, 6, dst)
        assert copied[-3:] == [width, 121 + 64, 6 + 64]

        # Another view can write the same physical storage.
        step(3, 110, dst.view_as(dst))
        step(4, 3, dst)
        assert copied[-2:] == [width, width]

        source.fill_(17)
        manager._copy_batch_block_offsets_per_layer(dst, [4], idx, 0, 1, 128)
        step(4, 5, dst)
        assert copied[-2:] == [128, width]

        # Check the complete destination against a full copy, including the invalid suffix.
        sizes = random.Random(23)
        for request_id in range(5, 37):
            step(request_id, sizes.randint(1, width), dst)

        manager._captured_per_layer_copy = True
        step(37, 3, dst)
        step(38, 4, dst)
        assert copied[-2:] == [width, width]
