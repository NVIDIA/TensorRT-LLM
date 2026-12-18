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
"""The GPU physical piece size the Python side assumes (``_gpu_alloc_granularity``) must be the
one the C++ storage manager allocates (``gpuPhysMemSize`` with
``TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB``); the C++ side has the same table in
``kvCacheManagerV2PhysPieceTest``."""

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kvcm

pytestmark = pytest.mark.cpu_only

MIB = 1 << 20
GIB = 1 << 30
ENV = "TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB"


@pytest.fixture
def piece_cap(monkeypatch):
    """Set (or unset, with None) the cap."""

    def set_cap(value):
        if value is None:
            monkeypatch.delenv(ENV, raising=False)
        else:
            monkeypatch.setenv(ENV, value)

    return set_cap


def test_default_cap_keeps_32_mib_pieces(piece_cap):
    piece_cap(None)
    assert kvcm._gpu_alloc_granularity(0) == 2 * MIB
    assert kvcm._gpu_alloc_granularity(GIB - 1) == 2 * MIB
    assert kvcm._gpu_alloc_granularity(GIB) == 2 * MIB
    assert kvcm._gpu_alloc_granularity(2 * GIB) == 4 * MIB
    assert kvcm._gpu_alloc_granularity(3 * GIB) == 4 * MIB
    assert kvcm._gpu_alloc_granularity(16 * GIB) == 32 * MIB
    assert kvcm._gpu_alloc_granularity(194 * GIB) == 32 * MIB


def test_512_mib_cap_gives_128_mib_ctx_and_256_mib_gen_pieces(piece_cap):
    piece_cap("512")
    # A GB300 ctx rank's KV (81.8 GiB) and a gen rank's (about 194 GiB).
    assert kvcm._gpu_alloc_granularity(int(81.8 * GIB)) == 128 * MIB
    assert kvcm._gpu_alloc_granularity(194 * GIB) == 256 * MIB
    assert kvcm._gpu_alloc_granularity(600 * GIB) == 512 * MIB
    # 512 to 1023 pieces per GPU for quotas of 1 GiB to 512 GiB.
    for gib in (1, 2, 3, 7, 64, 100, 255, 256, 511):
        pieces = gib * GIB // kvcm._gpu_alloc_granularity(gib * GIB)
        assert 512 <= pieces <= 1023, gib


def test_a_smaller_cap_is_honoured(piece_cap):
    piece_cap("2")
    assert kvcm._gpu_alloc_granularity(194 * GIB) == 2 * MIB
    piece_cap("64")
    assert kvcm._gpu_alloc_granularity(194 * GIB) == 64 * MIB


@pytest.mark.parametrize(
    "value", ["0", "1", "3", "48", "1024", "64MiB", "+64", " 64", "abc", "0x20"]
)
def test_other_values_are_rejected(piece_cap, value):
    piece_cap(value)
    with pytest.raises(ValueError, match=ENV):
        kvcm._gpu_alloc_granularity(GIB)
