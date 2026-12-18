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
"""TLLM_MUSESPARK_ROUTER_WARMUP's other kernels (first used while serving): the dep8 flat
chain's router (router_bf16x3 at 3..32 rows, the CuTe BF16x3 GEMM and its split-K reduce above the band -- as
router_bf16x3_large, or as router_bf16x3_tiles, the op the ctx lever router_tiles installs, which the scored ctx runs)
walked over every row count, the store's scan kernel in each variant the worker launches, the keepalive spin. After each
warm-up the serving-JIT detector (armed then) counts no load and no compile for the same calls, and the router's outputs
are bitwise those of a router that was never warmed; every warm-up works on scratch tensors of its own."""

import importlib
import types

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

_DEP8 = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_107__dep8"
)
#: Rows the dep8 test walks: past where the CuTe GEMM's split-K reaches its floor of 4 (2 x 20 tiles).
DEP8_ROWS = 2600
SAMPLE_ROWS = (1, 2, 3, 16, 17, 32, 33, 64, 129, 300, 1000, 2600)


@pytest.fixture
def detector():
    from triton import knobs
    from triton.runtime import cache

    from tensorrt_llm._torch.pyexecutor import serving_jit

    hook, put_group = knobs.runtime.jit_cache_hook, cache.FileCacheManager.put_group
    lines = []
    d = serving_jit.ServingJitDetector(log=lines.append, report_s=0)
    d.install()
    d.lines = lines
    try:
        yield d
    finally:
        knobs.runtime.jit_cache_hook, cache.FileCacheManager.put_group = hook, put_group


def _large_op(name):
    """The flat chain's op above the band: router_bf16x3_large (layers.py installs it) or the ctx lever router_tiles's
    router_bf16x3_tiles (the same bits; its own CTA tiling at 2,048 rows and above)."""
    if name == "large":
        return importlib.import_module(_DEP8 + ".ops.moe.router_bf16x3_large").router_bf16x3_large
    return importlib.import_module(_DEP8 + ".ops.moe.router_bf16x3_tiles").router_bf16x3_tiles


def _dep8_router(weight, warmup, op="large"):
    M = importlib.import_module("tensorrt_llm._torch.models.modeling_musespark_open")
    D8 = importlib.import_module(_DEP8 + ".moe")
    small = importlib.import_module(_DEP8 + ".ops.moe.router_bf16x3")
    large = importlib.import_module(_DEP8 + ".ops.moe.router_bf16x3_large")
    stub = types.SimpleNamespace(
        router=types.SimpleNamespace(weight=weight),
        metap_multiplier=0.25,
        _router_warmup=warmup,
        _router_warmup_rows=DEP8_ROWS,
        _bf16x3_router_enabled=False,
        _d8_pdl=True,
        _d8_router_ops=(small.router_bf16x3, _large_op(op)),
        _d8_router_large_above=large.min_rows_exclusive(large.device_sm()),
    )
    for name, cls in (
        ("_warm_router_once", M.MuseSparkOpenMoE),
        ("router_logits", M.MuseSparkOpenMoE),
        ("_d8_warm_router_once", D8.Dep8MoE),
        ("_d8_router", D8.Dep8MoE),
    ):
        setattr(stub, name, types.MethodType(getattr(cls, name), stub))
    return stub


def _rows(n, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn((n, 8192), generator=g, device="cuda", dtype=torch.float32).to(
        torch.bfloat16
    )


@pytest.mark.parametrize("op", ["large", "tiles"])
def test_the_dep8_router_walk_leaves_nothing_to_load_and_outputs_bitwise(monkeypatch, detector, op):
    M = importlib.import_module("tensorrt_llm._torch.models.modeling_musespark_open")
    D8 = importlib.import_module(_DEP8 + ".moe")
    if op == "tiles":
        tiles = importlib.import_module(_DEP8 + ".ops.moe.router_bf16x3_tiles")
        large = importlib.import_module(_DEP8 + ".ops.moe.router_bf16x3_large")
        if large.device_sm() != tiles.SM:
            pytest.skip(f"router_bf16x3_tiles serves sm{tiles.SM} only")
    monkeypatch.setattr(M, "_ROUTER_WARMED", set())
    monkeypatch.setattr(D8, "_D8_ROUTER_WARMED", set())
    weight = torch.randn(
        (256, 8192), generator=torch.Generator(device="cuda").manual_seed(3), device="cuda"
    )
    before = {
        n: _dep8_router(weight, warmup=False, op=op)._d8_router(_rows(n, n)) for n in SAMPLE_ROWS
    }
    stub = _dep8_router(weight, warmup=True, op=op)
    stub._d8_router(
        _rows(5, 0)
    )  # the first eager call: every row count 1..DEP8_ROWS, then this one
    assert D8._D8_ROUTER_WARMED == {weight.device.index}
    detector.arm(rank=0)
    scratch = torch.zeros((DEP8_ROWS, 8192), device="cuda", dtype=torch.bfloat16)
    for n in range(1, DEP8_ROWS + 1):
        stub._d8_router(scratch[:n])
    torch.cuda.synchronize()
    assert (detector.loads, detector.compiles) == (0, 0), detector.lines
    for n in SAMPLE_ROWS:
        assert torch.equal(before[n], stub._d8_router(_rows(n, n))), n


def test_the_store_scan_variants_leave_nothing_to_load(detector):
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as W

    stub = types.SimpleNamespace(
        _device_index=torch.cuda.current_device(),
        _nonfinite_scan=True,
        _checksum=True,
        _trailer_regions=2,
        _kv_element_size=1,
    )
    W.MooncakeStoreConnectorWorker._warm_scan_kernels(stub)
    detector.arm(rank=0)
    data = torch.zeros(1 << 16, dtype=torch.uint8, device="cuda")
    counts = torch.zeros(2, dtype=torch.int64, device="cuda")
    per = torch.zeros(2, dtype=torch.int32, device="cuda")
    sums = torch.zeros(4, dtype=torch.int64, device="cuda")
    regions = [(data.data_ptr(), 4096, 1, 0, 0), (data.data_ptr() + 8192, 4096, 1, 1, 0)]
    W.scan_nonfinite(
        regions, counts, 1, None, per, sums=sums, scan=True
    )  # copy-on-save, the post-load scan
    W.scan_nonfinite(
        regions, counts, 1, None, per, sums=None, scan=True
    )  # a load without the checksum
    W.scan_nonfinite(regions, sums, 0, None, sums=sums, scan=False)  # the save's checksum-only pass
    # one region: its table's columns are views at 8-byte offsets, another specialization
    for one in (regions[:1],):
        W.scan_nonfinite(one, counts, 1, None, per, sums=sums, scan=True)
        W.scan_nonfinite(one, counts, 1, None, per, sums=None, scan=True)
        W.scan_nonfinite(one, sums, 0, None, sums=sums, scan=False)
    torch.cuda.synchronize()
    assert (detector.loads, detector.compiles) == (0, 0), detector.lines


def test_the_keepalive_spin_leaves_nothing_to_load(detector):
    from tensorrt_llm._torch.pyexecutor import gpu_keepalive as K

    K.GpuKeepalive(torch.cuda.current_device()).warm()
    detector.arm(rank=0)
    sink = torch.zeros(32, dtype=torch.float32, device="cuda")
    K._spin_kernel[(8,)](
        1000, sink, num_warps=1
    )  # an idle chunk's launch: another grid, another count
    torch.cuda.synchronize()
    assert (detector.loads, detector.compiles) == (0, 0), detector.lines
