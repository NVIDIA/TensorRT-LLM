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
"""TLLM_MUSESPARK_ROUTER_WARMUP: every router specialization launched before serving.

The switch defaults off. On, the first eager router call of a process (the executor's start-up warm-up) calls the
router once for every row count it serves with Triton kernels (1..128; 1..max_num_tokens with the CuTe BF16x3 router)
on a zeroed scratch input (warm_router_rows), which launches every variant the router picks at those counts (the
projection kernel's, the tensor-core router's token counts in [16, 128]): the router's outputs stay bitwise those of a
process without the warm-up, the router weight (the only model tensor it reads) is untouched, no CUDA graph capture or
torch.compile ever runs it, and afterwards no router call at any count up to max_num_tokens first-uses a Triton
specialization (serving_jit's detector, armed after the warm-up, counts 0). The warm-up code sits below every kernel of
the module, so no kernel's starting line (part of its Triton cache key) moves.
"""

import types

import pytest
import torch

from tensorrt_llm._torch.models import modeling_musespark_open as M

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

SAMPLE_TOKENS = (1, 2, 15, 16, 17, 31, 49, 64, 100, 127, 128, 129, 160)


#: The stub's max_num_tokens: past the tensor-core router's band (16..128). Above it the built-in router (the CuTe
#: BF16x3 router off) is the FP32 Linear, cuBLAS: the walk stops at 128, the checks still call every count up to here.
STUB_ROWS = 160


def _linear(weight):
    """The router module: an FP32 Linear on ``weight`` itself (the built-in router's fallback above 128 rows)."""
    router = torch.nn.Linear(
        weight.shape[1], weight.shape[0], bias=False, device=weight.device, dtype=weight.dtype
    )
    router.weight = torch.nn.Parameter(weight, requires_grad=False)
    return router


def _router(weight, scale=0.25, warmup=True):
    stub = types.SimpleNamespace(
        router=_linear(weight),
        metap_multiplier=scale,
        _router_warmup=warmup,
        _router_warmup_rows=STUB_ROWS,
        _bf16x3_router_enabled=False,
    )
    stub._warm_router_once = types.MethodType(M.MuseSparkOpenMoE._warm_router_once, stub)
    # the warm-up walks the module's own router_logits (without it on the stub both tests below raise)
    stub.router_logits = types.MethodType(M.MuseSparkOpenMoE.router_logits, stub)
    return stub, (lambda h: M.MuseSparkOpenMoE.router_logits(stub, h))


def _inputs(tokens, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn((tokens, 8192), generator=g, device="cuda", dtype=torch.float32).to(
        torch.bfloat16
    )


#: (kernel, line of its @triton.jit) in the files the serving-kernel warm-up edits. A
#: kernel's starting line is part of its Triton cache key: moving any of them misses every cached specialization of it
#: (the first version of the router warm-up did, with one import line). Change these only with a fresh Triton cache.
#: (The store worker's scan kernel is not pinned: its line differs between the branches this commit is picked onto --
#: so triton_line_check.py checks it per image.)
PINNED_OTHER_FILES = {
    "tensorrt_llm._torch.pyexecutor.gpu_keepalive": [("_spin_kernel", 104)],
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8"
    ".moe": [],
}
PINNED_KERNEL_LINES = [
    ("_post_expert_norm_combine_kernel", 228),
    ("_post_expert_norm_combine_sparse_kernel", 372),
    ("_gated_residual_after_rmsnorm_kernel", 590),
    ("_routing_weights_kernel", 975),
    ("_router_projection_kernel", 1037),
    ("_router_tensorcore_kernel", 1060),
    ("_router_tensorcore_reduce_kernel", 1090),
    ("_full_routing_kernel", 1102),
    ("_attention_norm_gate_kernel", 1152),
]


def _kernel_lines(lines):
    out = []
    for i, line in enumerate(lines):
        if line.lstrip().startswith("@triton.jit"):
            j = i + 1
            while not lines[j].lstrip().startswith("def "):
                j += 1
            out.append((lines[j].lstrip()[4:].split("(")[0], i + 1))
    return out


def test_no_triton_kernel_of_the_module_moved_and_the_warmup_sits_below_them():
    import inspect

    lines = inspect.getsource(M).split("\n")
    assert _kernel_lines(lines) == PINNED_KERNEL_LINES
    warmup = next(i for i, line in enumerate(lines) if line.startswith("ROUTER_WARMUP_ENV = "))
    assert warmup + 1 > PINNED_KERNEL_LINES[-1][1]
    import importlib

    for name, pinned in PINNED_OTHER_FILES.items():
        assert (
            _kernel_lines(inspect.getsource(importlib.import_module(name)).split("\n")) == pinned
        ), name


def test_the_switch_defaults_off(monkeypatch):
    monkeypatch.delenv(M.ROUTER_WARMUP_ENV, raising=False)
    assert M.router_warmup_from_env() is False
    monkeypatch.setenv(M.ROUTER_WARMUP_ENV, "1")
    assert M.router_warmup_from_env() is True


def test_the_warmup_keeps_outputs_bitwise_and_leaves_no_state(monkeypatch):
    monkeypatch.setattr(M, "_ROUTER_WARMED", set())
    g = torch.Generator(device="cuda").manual_seed(7)
    weight = torch.randn((256, 8192), generator=g, device="cuda", dtype=torch.float32)
    weight_before = weight.clone()
    _, cold = _router(weight, warmup=False)
    before = {t: cold(_inputs(t, t)) for t in SAMPLE_TOKENS}
    stub, warm = _router(weight)
    stub._warm_router_once(weight)  # every row count 1..STUB_ROWS
    assert M._ROUTER_WARMED == {weight.device.index}
    after = {t: warm(_inputs(t, t)) for t in SAMPLE_TOKENS}
    for t in SAMPLE_TOKENS:
        assert torch.equal(before[t], after[t]), t
    assert torch.equal(weight, weight_before)


def test_the_first_eager_call_warms_once_and_nothing_is_first_used_after(monkeypatch):
    from triton import knobs
    from triton.runtime import cache

    from tensorrt_llm._torch.pyexecutor import serving_jit

    monkeypatch.setattr(M, "_ROUTER_WARMED", set())
    weight = torch.randn((256, 8192), device="cuda", dtype=torch.float32)
    stub, warm = _router(weight)
    # Never inside a capture: the warm-up must not run (nor be marked done) while a graph is being captured.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stub._warm_router_once(weight)
    assert M._ROUTER_WARMED == set()
    hook, put_group = knobs.runtime.jit_cache_hook, cache.FileCacheManager.put_group
    lines = []
    try:
        detector = serving_jit.ServingJitDetector(log=lines.append, report_s=0)
        detector.install()
        warm(_inputs(16, 1))  # the first eager call: warms every specialization
        assert M._ROUTER_WARMED == {weight.device.index}
        detector.arm(rank=0)
        for t in range(1, STUB_ROWS + 1):
            warm(_inputs(t, t))
        torch.cuda.synchronize()
        assert (detector.loads, detector.compiles) == (0, 0), lines
    finally:
        knobs.runtime.jit_cache_hook, cache.FileCacheManager.put_group = hook, put_group
