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
"""The DFlash worker keeps a host copy of the draft block counts it builds on the host.

The context store reads that copy instead of the device tensor (whose tolist()
waits for the forward pass in flight); a table decoded on the device leaves the
copy unset, so the store falls back to the device tensor.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.speculative.dflash import DFlashWorker

pytestmark = pytest.mark.cpu_only

_SLOTS = 6
_WIDTH = 8


class _Manager:
    def __init__(self, blocks):
        self.blocks = blocks
        self.kv_cache_map = {rid: SimpleNamespace(num_blocks=n) for rid, n in blocks.items()}

    def get_draft_block_table(self, request_ids):
        return torch.arange(len(request_ids) * _WIDTH, dtype=torch.int32).view(-1, _WIDTH)

    def get_draft_num_blocks(self, request_id):
        return self.blocks[request_id]


def _worker(blocks):
    worker = DFlashWorker.__new__(DFlashWorker)
    worker._ctx_block_tables = torch.zeros(_SLOTS, _WIDTH, dtype=torch.int32)
    worker._ctx_block_counts = torch.zeros(_SLOTS, dtype=torch.long)
    worker._ctx_block_counts_host = [99]
    worker._ctx_kv_manager = _Manager(blocks)
    worker._device_draft_tables = False
    worker._has_unified_draft_cache = lambda: True
    return worker


def test_host_built_counts_are_kept_on_the_host():
    worker = _worker({7: 3, 8: 5, 9: 1})
    assert worker._refresh_ctx_block_tables(SimpleNamespace(), 3, [7, 8, 9])
    assert worker._ctx_block_counts_host == [3, 5, 1]
    assert worker._ctx_block_counts[:3].tolist() == [3, 5, 1]


def test_device_decoded_table_clears_the_host_copy(monkeypatch):
    worker = _worker({7: 3})
    worker._has_unified_draft_cache = lambda: False
    decoded = []
    monkeypatch.setattr(
        "tensorrt_llm._torch.speculative.dflash.decode_draft_block_table",
        lambda *args, **kwargs: decoded.append((args, kwargs)),
    )
    attn = SimpleNamespace(
        draft_kv_cache_block_offsets=torch.zeros(1, 2, 2, _WIDTH, dtype=torch.int32)
    )
    worker._ctx_unified_cache = False
    worker._ctx_block_offset = 0
    worker._ctx_pool_idx = 0
    worker._ctx_block_divisor = 1
    assert worker._refresh_ctx_block_tables(attn, 2, [7, 8])
    assert decoded
    assert worker._ctx_block_counts_host is None
