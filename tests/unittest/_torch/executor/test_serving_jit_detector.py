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
"""TLLM_SERVING_JIT_DETECT (serving_jit.py): after arming, every Triton specialization a process first uses is
logged by kernel name and constexpr key and counted -- a module load on every in-process cache miss, a compile only
when the on-disk cache misses too; nothing before arming, nothing on a hit. Off by default: nothing installed."""

import pytest
import torch

from tensorrt_llm._torch.pyexecutor import serving_jit


def test_the_switch_defaults_off(monkeypatch):
    monkeypatch.delenv(serving_jit.ENV, raising=False)
    assert serving_jit.enabled() is False
    assert serving_jit.detector() is None
    serving_jit.arm_from_env(0)  # a no-op with the switch off


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_after_arming_each_first_used_specialization_is_logged_and_counted(monkeypatch, tmp_path):
    import triton
    import triton.language as tl
    from triton import knobs
    from triton.runtime import cache

    @triton.jit
    def fill_kernel(out_ptr, N: tl.constexpr):
        offs = tl.arange(0, 16)
        tl.store(out_ptr + offs, offs * 0 + N)

    monkeypatch.setenv(
        "TRITON_CACHE_DIR", str(tmp_path)
    )  # a fresh on-disk cache: the first launch compiles
    hook, put_group = knobs.runtime.jit_cache_hook, cache.FileCacheManager.put_group
    lines = []
    out = torch.zeros(16, dtype=torch.int32, device="cuda")
    try:
        detector = serving_jit.ServingJitDetector(log=lines.append, report_s=0)
        detector.install()
        fill_kernel[(1,)](out, N=1)  # before arming (the start-up warm-up): not counted
        assert (detector.loads, detector.compiles) == (0, 0)
        detector.arm(rank=3)
        fill_kernel[(1,)](out, N=2)  # a new specialization while serving: compiled and loaded
        assert (detector.loads, detector.compiles) == (1, 1)
        assert any(
            "fill_kernel" in line and "'N': 2" in line and "rank 3" in line for line in lines
        ), lines
        fill_kernel[(1,)](out, N=2)  # in-process hit: nothing
        assert (detector.loads, detector.compiles) == (1, 1)
        fill_kernel.device_caches.clear()  # a process that never used it: a module load from the on-disk cache
        fill_kernel[(1,)](out, N=2)
        assert (detector.loads, detector.compiles) == (2, 1)
        torch.cuda.synchronize()
        assert int(out[0]) == 2
        assert "serving_jit_compiles 1, serving_module_loads 2" in detector.stats_line()
    finally:
        knobs.runtime.jit_cache_hook, cache.FileCacheManager.put_group = hook, put_group
