# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1-Flash sm_103 tp8 ModelCore's programmatic-dependent launches against the stock results, bit for
bit, on one sm_103 GPU:

Each launch is also checked to be programmatic-dependent: captured after a kernel, it hangs off that kernel by a
programmatic graph edge.

* the target's `m3_silu_and_mul` (the family's PDL `silu_and_mul`) against `trtllm::silu_and_mul` at the dense
  MLP's and the shared expert's shapes, eager and in a captured graph;
* the vocab-dim `allgather_cast` / `allgather_f32` (the family kernel's `peer_ilp` form, PDL launches), the
  family's tagged-word `allgather_ll` and its `push` / `collect` split (PDL launches) against
  `torch.cat(shards, -1)`. The TP group is simulated on the one GPU: one workspace stands for every rank's (the
  ranks' slots and flags are disjoint), each rank has its own rank-local flags and launches on its own stream, all
  ranks together, so every rank's CTAs poll the others' writes as over NVLink.
"""

import importlib

import cuda.bindings.driver as cuda_driver
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the ModelCore's kernels run on sm_103",
)

_FAM = "tensorrt_llm._torch.modeling_v2.models.minimax_m3"
_TP8 = f"{_FAM}.minimax_m3_1_flash_nvfp4__sm_103__tp8"
WORLD = 8


def _bits(t):
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


def _equal(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(_bits(a), _bits(b))


def _edge_after_kernel(launch) -> int:
    """The dependency type of the one edge of a graph captured as a torch kernel followed by `launch()` (captured
    only, never replayed)."""
    x = torch.zeros(1024, device="cuda")
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        x.add_(1)
        launch()
    raw = graph.raw_cuda_graph()
    err, _, _, _, n = cuda_driver.cuGraphGetEdges(raw, 0)
    assert err == cuda_driver.CUresult.CUDA_SUCCESS and n == 1, (err, n)
    err, _, _, data, _ = cuda_driver.cuGraphGetEdges(raw, n)
    assert err == cuda_driver.CUresult.CUDA_SUCCESS
    return int(data[0].type)


_PROGRAMMATIC = int(cuda_driver.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC)


def _stream():
    return cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)


# ---------------------------------------------------------------------------------------------------------------------
# The target's silu_and_mul
# ---------------------------------------------------------------------------------------------------------------------


def _stock_silu_and_mul(x, limit, alpha, beta):
    """`trtllm::silu_and_mul`, or (without a TensorRT-LLM build) its kernel launched as the op launches it."""
    try:
        import tensorrt_llm._torch.custom_ops  # noqa: F401

        return torch.ops.trtllm.silu_and_mul(
            x, swiglu_limit=limit, swiglu_alpha=alpha, swiglu_beta=beta
        )
    except (ImportError, AttributeError, RuntimeError):
        import triton

        from tensorrt_llm._torch.modules.swiglu import silu_and_mul_kernel

        b, n = x.shape
        d = n // 2
        o = torch.empty((b, d), dtype=x.dtype, device=x.device)
        silu_and_mul_kernel[lambda meta: (b, triton.cdiv(d, meta["BLOCK_SIZE"]))](
            o_ptr=o, o_stride=o.stride(0), o_scale_ptr=None, x_ptr=x, x_stride=x.stride(0), d=d,
            swiglu_limit=limit or 0.0, swiglu_alpha=alpha if alpha is not None else 1.0,
            swiglu_beta=beta if beta is not None else 0.0, BLOCK_SIZE=1024, HAS_O_SCALE=False,
            HAS_SWIGLU_LIMIT=limit is not None and limit > 0.0,
        )  # fmt: skip
        return o


# The modeling's calls: the shared expert (intermediate 384 per rank) and the dense MLP (1536 per rank).
# SwiGLU-OAI (the checkpoint's) and plain SwiGLU (no clamp, alpha 1, beta 0).
@pytest.mark.parametrize("params", [(7.0, 1.702, 1.0), (None, None, None)], ids=["oai", "plain"])
@pytest.mark.parametrize("rows,inter", [(48, 384), (1, 1536)])
def test_target_silu_and_mul(rows, inter, params):
    act = importlib.import_module(f"{_TP8}.ops.activation.m3_silu_and_mul").m3_silu_and_mul
    x = (torch.randn(rows, 2 * inter, device="cuda") * 4).bfloat16()
    want = _stock_silu_and_mul(x, *params)
    assert _equal(act(x, *params), want)

    src = torch.empty_like(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = act(src, *params)
    src.copy_(x)
    graph.replay()
    torch.cuda.synchronize()
    assert _equal(out, want)
    assert _edge_after_kernel(lambda: act(x, *params)) == _PROGRAMMATIC


# ---------------------------------------------------------------------------------------------------------------------
# The multicast gathers, WORLD ranks on one GPU
# ---------------------------------------------------------------------------------------------------------------------


def _ranks(launch):
    """`launch(rank, stream)` for every rank, each on its own stream, issued together; then wait for all."""
    streams = [torch.cuda.Stream() for _ in range(WORLD)]
    torch.cuda.synchronize()
    for r in range(WORLD):
        with torch.cuda.stream(streams[r]):
            launch(r)
    torch.cuda.synchronize()


def _shards(rows, cols, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    shards = [
        (torch.randn(rows, cols, generator=g, device="cuda") * 8).to(dtype) for _ in range(WORLD)
    ]
    raw = shards[0].view(torch.int16 if dtype == torch.bfloat16 else torch.int32).view(-1)
    if dtype == torch.bfloat16:  # -0.0, a NaN payload, +inf, a negative pattern
        raw[:4] = torch.tensor([-32768, 0x7FC1, 0x7F80, -128], dtype=torch.int16, device="cuda")
    return shards


@pytest.mark.parametrize("fp32,rows", [(False, 64), (True, 32)])
def test_allgather_cast(fp32, rows):
    agc = importlib.import_module(f"{_TP8}.ops.comm.allgather_cast")
    kern = agc._kernel_module()
    cols, grid = (
        25008,
        16,
    )  # the vocabulary shard; a grid at which all ranks' CTAs are co-resident on one GPU
    ws = torch.zeros(
        kern.workspace_words(agc.MAX_ROWS, cols, WORLD, agc.MAX_GRID),
        dtype=torch.int32,
        device="cuda",
    )
    flags = [torch.zeros(kern.FLAG_WORDS, dtype=torch.int32, device="cuda") for _ in range(WORLD)]
    dtype = torch.float32 if fp32 else torch.bfloat16
    for it in range(4):  # every rotating buffer, and one reused
        shards = _shards(rows, cols, dtype, 100 * rows + it)
        outs = [
            torch.empty(rows, WORLD * cols, dtype=torch.float32, device="cuda")
            for _ in range(WORLD)
        ]
        fns = [
            agc._kernel_for(shards[r], outs[r], ws, ws, flags[r], r, WORLD, grid, fp32=fp32)
            for r in range(WORLD)
        ]

        _ranks(lambda r: fns[r][0](*fns[r][1], r, _stream()))
        want = torch.cat(shards, -1).float()
        for r in range(WORLD):
            assert _equal(outs[r], want), (it, r)
    assert _edge_after_kernel(lambda: fns[0][0](*fns[0][1], 0, _stream())) == _PROGRAMMATIC


@pytest.mark.parametrize("rows", [1, 7, 8])
def test_allgather_ll_and_split(rows):
    agl = importlib.import_module(f"{_FAM}.ops.comm.allgather_ll")
    split = importlib.import_module(f"{_FAM}.ops.comm.allgather_ll_split")
    kern = importlib.import_module(f"{_FAM}.ops.comm.allgather_ll_kernel")
    cols, cap_rows = 768, 8  # the drafter fc's column shard, its rows capacity
    ws = torch.zeros(kern.workspace_words(cap_rows, cols, WORLD), dtype=torch.int32, device="cuda")
    flags = [torch.zeros(kern.FLAG_WORDS, dtype=torch.int32, device="cuda") for _ in range(WORLD)]

    for it in range(4):
        shards = _shards(rows, cols, torch.bfloat16, 7 * rows + it)
        want = torch.cat(shards, -1)
        outs = [
            torch.empty(rows, WORLD * cols, dtype=torch.bfloat16, device="cuda")
            for _ in range(WORLD)
        ]
        if it % 2 == 0:
            fns = [
                agl._kernel_for(shards[r], outs[r], ws, ws, flags[r], r, WORLD, cap_rows)
                for r in range(WORLD)
            ]
            _ranks(lambda r: fns[r][0](*fns[r][1], r, _stream()))
        else:
            pushes = [
                split._push_call(shards[r], ws, ws, flags[r], r, WORLD, cap_rows)
                for r in range(WORLD)
            ]
            collects = [
                split._collect_call(shards[r], outs[r], ws, ws, flags[r], r, WORLD, cap_rows)
                for r in range(WORLD)
            ]
            _ranks(lambda r: pushes[r][0](*pushes[r][1], r, _stream()))
            _ranks(lambda r: collects[r][0](*collects[r][1], r, _stream()))
        for r in range(WORLD):
            assert _equal(outs[r], want), (it, r)
    for fn, args, _ in (fns[0], pushes[0], collects[0]):
        assert _edge_after_kernel(lambda: fn(*args, 0, _stream())) == _PROGRAMMATIC


@pytest.mark.parametrize("pdl", [True, False])
def test_later_key_merge_launch(pdl):
    """The family's later-key merge launches programmatic-dependent exactly when asked (`pdl`)."""
    merge = importlib.import_module(f"{_FAM}.ops.dspark.later_key_merge")
    blk, hq, hkv, hd = 7, 8, 1, 128
    q = torch.randn(1, blk, hq, hd, device="cuda").bfloat16()
    k = torch.randn(1, blk, hkv, hd, device="cuda").bfloat16()
    v = torch.randn(1, blk, hkv, hd, device="cuda").bfloat16()
    out = torch.randn(blk, hq, hd, device="cuda").bfloat16()
    lse = torch.randn(blk, hq, device="cuda")
    assert merge.merge_later_keys_(out, lse, q, k, v, hd**-0.5, 4095, pdl)
    edge = _edge_after_kernel(
        lambda: merge.merge_later_keys_(out, lse, q, k, v, hd**-0.5, 4095, pdl)
    )
    assert (edge == _PROGRAMMATIC) == pdl
