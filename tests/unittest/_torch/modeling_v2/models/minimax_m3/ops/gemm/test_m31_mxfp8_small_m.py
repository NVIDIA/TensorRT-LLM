# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ops/gemm/mxfp8_small_m (MXFP8_SMALL_M) on a stand-in native runner, CPU only: the tactic is found by its CUTLASS
configuration name, registered for every row count 1 .. min(max_rows, LARGE_M_MIN - 1) the cache misses (a tuned
entry is kept, nothing at or past the large-M bands), and a runner without the tactic or without config names installs
nothing. The tactic's bytes on the GPU are the native GEMM's (every compiled tactic accumulates in K order without
split-K); the dep2ctx GEMM tests run through it."""

import types

import pytest

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm import mxfp8_small_m

pytestmark = pytest.mark.cpu_only


class _Runner:
    """The native runner's tactic-cache surface (get_num_configs / get_config_name / get/register)."""

    def __init__(self, names, tuned=()):
        self.names = list(names)
        self.cache = {key: 0 for key in tuned}

    def get_num_configs(self):
        return len(self.names)

    def get_config_name(self, i):
        return self.names[i]

    def get_cached_tactic(self, m, n, k):
        return self.cache.get((m, n, k), mxfp8_small_m._MISS)

    def register_tactic(self, m, n, k, index):
        self.cache[(m, n, k)] = index


_NAMES = [
    "tile shape ID: 128x256x256 cluster shape ID: 4x4x1",
    "tile shape ID: 128x128x256 cluster shape ID: 1x1x1",
    "tile shape ID: 128x128x256 cluster shape ID: 2x2x1",
]


@pytest.mark.parametrize("max_rows", [1024, 100000])
def test_install_registers_the_named_tactic_below_the_large_m_bands(monkeypatch, max_rows):
    runner = _Runner(_NAMES, tuned=[(7, 6144, 8192)])
    monkeypatch.setitem(mxfp8_small_m._STATE, "runner", runner)
    index, added = mxfp8_small_m.install([(6144, 8192), (6144, 8192), (24576, 6144)], max_rows)
    top = min(max_rows, mxfp8_small_m.LARGE_M_MIN - 1)
    assert index == 2 and added == 2 * top - 1
    assert runner.cache[(7, 6144, 8192)] == 0  # a tuned entry is kept
    assert runner.cache[(top, 24576, 6144)] == 2 and (top + 1, 24576, 6144) not in runner.cache


@pytest.mark.parametrize("runner", [None, _Runner(_NAMES[:2])])
def test_install_without_the_tactic_registers_nothing(monkeypatch, runner):
    monkeypatch.setitem(mxfp8_small_m._STATE, "runner", runner)
    assert mxfp8_small_m.install([(6144, 8192)], 4096) == (None, 0)
    if runner is not None:
        assert not runner.cache
    # A build without config names cannot find the tactic.
    assert mxfp8_small_m.tactic_index(types.SimpleNamespace(get_num_configs=lambda: 3)) is None
