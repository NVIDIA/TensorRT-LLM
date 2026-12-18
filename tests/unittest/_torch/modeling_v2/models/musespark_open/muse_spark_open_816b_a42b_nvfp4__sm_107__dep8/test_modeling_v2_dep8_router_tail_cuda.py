# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CUDA gen router tail (``MUSESPARK_OPEN_DEP8_ROUTER_TAIL_CUDA``, ``ops/moe/_router_tail/router_tail.cu``)
against the served Triton tail (``router_tail._router_tail_kernel``, Torch order): the same ids, BF16 weights and FP32
logits bit for bit at 33..64 K splits and 129..256 rows -- random partials, exact ties of the biased score, signed zeros
(the masked splits' +0.0 in the sum tree), NaN / Inf partials, the many-candidates fallback (one warp's experts far
below the rest) and the top experts all in one warp -- eagerly and replayed in a CUDA graph behind a producer kernel
(PDL). One GB300 GPU."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.ops.moe import (  # noqa: E501
    router_tail as rt,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or tuple(torch.cuda.get_device_capability()) != rt.CUDA_CAPABILITY,
    reason="the CUDA tail's bits are checked on GB300 (sm_103)",
)


def _case(kind: str, rows: int, splits: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    partials = torch.randn((splits, rows, 256), device="cuda", generator=g) * 0.05
    bias = torch.randn((256,), device="cuda", generator=g) * 0.02
    if kind == "ties":
        partials.zero_()
        partials[0] = torch.randint(-2, 3, (rows, 256), device="cuda", generator=g).float() / 64
        bias = torch.randint(-1, 2, (256,), device="cuda", generator=g).float() / 128
    elif kind == "zeros":
        z = torch.rand((splits, rows, 256), device="cuda", generator=g) < 0.5
        partials = torch.where(z, torch.full_like(partials, -0.0), partials)
        partials[:, torch.rand((rows, 256), device="cuda", generator=g) < 0.3] = -0.0
    elif kind == "naninf":
        m = torch.rand((splits, rows, 256), device="cuda", generator=g)
        partials = torch.where(m < 5e-4, torch.full_like(partials, float("nan")), partials)
        partials = torch.where(m > 1 - 5e-4, torch.full_like(partials, float("inf")), partials)
        partials = torch.where(
            (m > 0.4995) & (m < 0.5), torch.full_like(partials, float("-inf")), partials
        )
    elif kind == "many":
        partials[:, :, 224:] -= 2.0
    elif kind == "onewarp":
        partials[:, :, 32:64] += 0.2
    return partials.contiguous(), bias.contiguous()


def _tail(monkeypatch, cuda: bool, *args):
    monkeypatch.setattr(rt, "CUDA", cuda)
    return rt.router_tail(*args)


def _assert_same(a, b):
    assert torch.equal(a[0], b[0]), f"ids differ in {int((a[0] != b[0]).sum())} places"
    assert torch.equal(a[1].view(torch.int16), b[1].view(torch.int16)), "BF16 weights differ"
    assert torch.equal(a[2].view(torch.int32), b[2].view(torch.int32)), "logits differ"


@pytest.mark.parametrize("splits", [33, 38, 48, 64])
@pytest.mark.parametrize("rows", [129, 192, 232, 248, 256])
@pytest.mark.parametrize("kind", ["random", "ties", "zeros", "naninf", "many", "onewarp"])
def test_cuda_tail_is_the_served_tail_bit_for_bit(monkeypatch, kind, rows, splits):
    for seed in range(3 if kind == "random" else 1):
        partials, bias = _case(kind, rows, splits, seed)
        scale, eps = (0.5, 1e-20) if seed % 2 == 0 else (1.7320508, 1e-6)
        served = _tail(monkeypatch, False, partials, scale, bias, eps, True, False)
        cuda = _tail(monkeypatch, True, partials, scale, bias, eps, True, False)
        torch.cuda.synchronize()
        _assert_same(served, cuda)


def test_the_fallback_case_has_many_candidates():
    """The ``many`` case drives the kernel's fallback: far more keys reach the smallest warp maximum than its
    candidate capacity."""
    partials, bias = _case("many", 232, 38, 0)
    logits = partials.double().sum(0).float() * 0.5
    ranked = torch.sigmoid(logits) + bias
    lower = ranked.view(232, 8, 32).amax(-1).amin(-1, keepdim=True)
    capacity = rt.cuda_library().kernel_info()[4]
    assert int((ranked >= lower).sum(1).min()) > capacity


def test_cuda_tail_in_a_graph_behind_a_producer_with_pdl(monkeypatch):
    """Replayed in a CUDA graph, PDL on, after a kernel that writes the partials: the served tail's bits, every
    replay (new partials each time)."""
    rows, splits = 232, 38
    src, bias = _case("random", rows, splits, 7)
    partials = torch.empty_like(src)
    gain = torch.ones((), device="cuda")
    monkeypatch.setattr(rt, "CUDA", True)
    out = []

    def body():
        torch.mul(src, gain, out=partials)
        out.append(rt.router_tail(partials, 0.5, bias, 1e-20, True, True))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        body()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    captured = out[-1]
    for step in range(3):
        gain.fill_(1.0 + step / 8)
        graph.replay()
        torch.cuda.synchronize()
        expected = _tail(monkeypatch, False, src * gain, 0.5, bias, 1e-20, True, False)
        torch.cuda.synchronize()
        _assert_same(expected, captured)


@triton.jit
def _late_writer_kernel(src, dst, gain, n, SLEEP_NS: tl.constexpr, BLOCK: tl.constexpr):
    # A producer like the served router GEMM under PDL: its dependents may launch at once, the data lands later.
    tl.extra.cuda.gdc_launch_dependents()
    tl.inline_asm_elementwise(
        "nanosleep.u32 $1;\n mov.u32 $0, $1;",
        "=r,r",
        [tl.full((1,), SLEEP_NS, tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(gain)
    tl.store(dst + offsets, tl.load(src + offsets, mask=offsets < n) * g, mask=offsets < n)


def test_cuda_tail_behind_a_producer_that_writes_after_letting_it_start(monkeypatch):
    """The served order under PDL, in a CUDA graph: a tail reads the partials buffer (as the previous layer's tail read
    memory the graph pool hands to this layer), then a producer lets its dependents launch at once and writes new
    partials into that buffer only afterwards, then the tail behind it (PDL) -- already started, waiting in
    griddepcontrol.wait -- must see the new partials: the served tail's bits on them, every replay."""
    rows, splits = 232, 38
    old, bias = _case("random", rows, splits, 21)
    new, _ = _case("random", rows, splits, 22)
    partials = torch.empty_like(old)
    gain = torch.ones((), device="cuda")
    n = partials.numel()
    monkeypatch.setattr(rt, "CUDA", True)
    out = []

    def body():
        partials.copy_(old)
        rt.router_tail(partials, 0.5, bias, 1e-20, True, True)
        _late_writer_kernel[(triton.cdiv(n, 4096),)](
            new, partials, gain, n, SLEEP_NS=20000, BLOCK=4096, num_warps=4, launch_pdl=True
        )
        out.append(rt.router_tail(partials, 0.5, bias, 1e-20, True, True))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        body()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    captured = out[-1]
    for step in range(8):
        gain.fill_(1.0 + step / 16)
        graph.replay()
        torch.cuda.synchronize()
        expected = _tail(monkeypatch, False, new * gain, 0.5, bias, 1e-20, True, False)
        torch.cuda.synchronize()
        _assert_same(expected, captured)


def test_partials_are_read_through_l2():
    """The router GEMM writes the partials while the tail may already run (PDL: the tail starts before the GEMM ends and
    waits in griddepcontrol.wait), and the graph pool reuses their memory layer after layer: they must not be read
    through the read-only path (ld.global.nc), whose cached lines can predate the GEMM's writes. In the library's PTX
    the 64 partial loads are ld.global.cg and the only ld.global.nc is the bias (a constant parameter). (with
    every partial load ld.global.nc the served model's answers were garbage.)"""
    import pathlib

    data = pathlib.Path(rt.cuda_library().path).read_bytes()
    assert data.count(b"ld.global.nc") == 1
    assert data.count(b"ld.global.cg") == 64


def test_band():
    dev = torch.device("cuda", torch.cuda.current_device())
    assert rt.cuda_takes(True, 38, dev)
    assert rt.cuda_takes(True, 33, dev) and rt.cuda_takes(True, 64, dev)
    assert not rt.cuda_takes(True, 32, dev) and not rt.cuda_takes(True, 65, dev)
    assert not rt.cuda_takes(False, 38, dev)


def test_kernel_resources():
    """No local memory; at most 2 KB of shared memory (a CTA fits beside a 224 KB GEMM CTA, as the served tail's)."""
    regs, local, shared, ctas, capacity = rt.cuda_library().kernel_info()
    assert local == 0
    assert shared <= 2048
    assert ctas >= 2 and capacity == 64


@pytest.mark.parametrize("value,on", [(None, False), ("0", False), ("1", True)])
def test_the_switch_is_read_at_import(value, on):
    env = {k: v for k, v in __import__("os").environ.items() if k != rt.CUDA_ENV}
    if value is not None:
        env[rt.CUDA_ENV] = value
    code = f"import importlib; m = importlib.import_module({rt.__name__!r}); print(m.CUDA)"
    res = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    assert res.stdout.strip().splitlines()[-1] == str(on)
