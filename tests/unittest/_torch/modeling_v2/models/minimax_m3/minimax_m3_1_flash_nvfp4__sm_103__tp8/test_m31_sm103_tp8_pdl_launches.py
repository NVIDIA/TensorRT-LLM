# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1-Flash sm_103 tp8 ModelCore's programmatic-dependent launches against the stock results, bit for
bit, on one sm_103 GPU:

Each launch is also checked to be programmatic-dependent: captured after a kernel, it hangs off that kernel by a
programmatic graph edge.

* the target's `m3_silu_and_mul` (the family's PDL `silu_and_mul`) against `trtllm::silu_and_mul` at the dense
  MLP's and the shared expert's shapes, eager and in a captured graph;
* the vocab-dim `allgather_cast` / `allgather_f32` (the family kernel's `peer_ilp` form, PDL launches), the
  family's tagged-word `allgather_ll` and its `push` / `collect` split (PDL launches, across the epoch wrap)
  against `torch.cat(shards, -1)`. The TP group is simulated on GPU 0: one workspace stands for every rank's (the ranks'
  slots and flags are disjoint), each rank has its own rank-local flags and launches on its own stream, all ranks
  together, so every rank's CTAs poll the others' writes as over NVLink. The kernels' multimem stores and
  reductions are defined only on a multicast address, so the workspace is a real multicast object: GPU 0's and GPU
  1's memory bound to it, the kernels reading GPU 0's copy through its unicast mapping. These checks need two
  multicast-capable GPUs; the launches' dependency type is checked on any one sm_103 GPU (captured only).
"""

import contextlib
import importlib
import platform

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


def _check(result, what):
    err, *rest = result
    assert err == cuda_driver.CUresult.CUDA_SUCCESS, (what, err)
    return rest[0] if rest else None


class _DeviceArray:
    """A raw int32 device allocation as `torch.as_tensor` takes it."""

    def __init__(self, ptr, words):
        self.__cuda_array_interface__ = {
            "shape": (words,), "typestr": "<i4", "data": (ptr, False), "version": 3,
        }  # fmt: skip


def _multicast_skip_reason():
    if torch.cuda.device_count() < 2:
        return "the multicast workspace binds the memory of two GPUs"
    for ordinal in (0, 1):
        dev = _check(cuda_driver.cuDeviceGet(ordinal), "cuDeviceGet")
        attr = cuda_driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED
        if not _check(cuda_driver.cuDeviceGetAttribute(attr, dev), "cuDeviceGetAttribute"):
            return f"GPU {ordinal} does not support multicast objects"
    return None


@contextlib.contextmanager
def _multicast_workspace(words):
    """`words` int32 words of a multicast object over GPUs 0 and 1, zeroed: (its unicast mapping of GPU 0's memory,
    its multicast mapping), both int32 tensors on GPU 0."""
    reason = _multicast_skip_reason()
    if reason is not None:
        pytest.skip(reason)
    for ordinal in (0, 1):  # the primary contexts the driver calls below run against
        torch.zeros(1, device=f"cuda:{ordinal}")
    drv = cuda_driver
    fd = drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    devs = [_check(drv.cuDeviceGet(ordinal), "cuDeviceGet") for ordinal in (0, 1)]
    props = []
    for ordinal in (0, 1):
        prop = drv.CUmemAllocationProp()
        prop.type = drv.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = ordinal
        prop.requestedHandleTypes = fd
        props.append(prop)
    mc_prop = drv.CUmulticastObjectProp()
    mc_prop.numDevices = 2
    mc_prop.size = words * 4
    mc_prop.handleTypes = int(fd)
    mc_prop.flags = 0
    gran = _check(
        drv.cuMulticastGetGranularity(
            mc_prop, drv.CUmulticastGranularity_flags.CU_MULTICAST_GRANULARITY_RECOMMENDED
        ),
        "cuMulticastGetGranularity",
    )
    for prop in props:
        gran = max(
            gran,
            _check(
                drv.cuMemGetAllocationGranularity(
                    prop, drv.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
                ),
                "cuMemGetAllocationGranularity",
            ),
        )
    size = -(-words * 4 // gran) * gran
    mc_prop.size = size
    access = drv.CUmemAccessDesc()
    access.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    access.location.id = 0
    access.flags = drv.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    undo = []
    try:
        mc = _check(drv.cuMulticastCreate(mc_prop), "cuMulticastCreate")
        undo.append(lambda: drv.cuMemRelease(mc))
        for dev in devs:  # every device joins before any memory is bound
            _check(drv.cuMulticastAddDevice(mc, dev), "cuMulticastAddDevice")
        mems = []
        for prop in props:
            mem = _check(drv.cuMemCreate(size, prop, 0), "cuMemCreate")
            undo.append(lambda mem=mem: drv.cuMemRelease(mem))
            mems.append(mem)
        for dev, mem in zip(devs, mems):
            _check(drv.cuMulticastBindMem(mc, 0, mem, 0, size, 0), "cuMulticastBindMem")
            undo.append(lambda dev=dev: drv.cuMulticastUnbind(mc, dev, 0, size))
        ptrs = []
        for handle in (mems[0], mc):
            ptr = _check(drv.cuMemAddressReserve(size, gran, 0, 0), "cuMemAddressReserve")
            undo.append(lambda ptr=ptr: drv.cuMemAddressFree(ptr, size))
            _check(drv.cuMemMap(ptr, size, 0, handle, 0), "cuMemMap")
            undo.append(lambda ptr=ptr: drv.cuMemUnmap(ptr, size))
            _check(drv.cuMemSetAccess(ptr, size, [access], 1), "cuMemSetAccess")
            ptrs.append(int(ptr))
        uc, mc_view = (torch.as_tensor(_DeviceArray(p, words), device="cuda:0") for p in ptrs)
        uc.zero_()  # the copy the kernels read; GPU 1's copy is only written
        torch.cuda.synchronize(0)
        yield uc, mc_view
    finally:
        torch.cuda.synchronize(0)
        for step in reversed(undo):
            step()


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


_CAST_COLS = 25008  # the vocabulary shard
_LL_COLS, _LL_CAP_ROWS = 768, 8  # the drafter fc's column shard, its rows capacity


@pytest.mark.parametrize(
    "fp32,rows",
    [
        (False, 64),
        pytest.param(
            True,
            32,
            marks=pytest.mark.skipif(
                platform.machine() == "aarch64",
                reason="Eight ranks simulated on one Grace GPU fault on the fp32 gather; it runs across GPUs.",
            ),
        ),
    ],
)
def test_allgather_cast(fp32, rows):
    agc = importlib.import_module(f"{_TP8}.ops.comm.allgather_cast")
    kern = agc._kernel_module()
    cols, grid = _CAST_COLS, 16  # a grid at which all ranks' CTAs are co-resident on one GPU
    flags = [torch.zeros(kern.FLAG_WORDS, dtype=torch.int32, device="cuda") for _ in range(WORLD)]
    dtype = torch.float32 if fp32 else torch.bfloat16
    words = kern.workspace_words(agc.MAX_ROWS, cols, WORLD, agc.MAX_GRID)
    with _multicast_workspace(words) as (ws_uc, ws_mc):
        for it in range(4):  # every rotating buffer, and one reused
            shards = _shards(rows, cols, dtype, 100 * rows + it)
            outs = [
                torch.empty(rows, WORLD * cols, dtype=torch.float32, device="cuda")
                for _ in range(WORLD)
            ]
            fns = [
                agc._kernel_for(
                    shards[r], outs[r], ws_uc, ws_mc, flags[r], r, WORLD, grid, fp32=fp32
                )
                for r in range(WORLD)
            ]
            _ranks(lambda r: fns[r][0](*fns[r][1], r, _stream()))
            want = torch.cat(shards, -1).float()
            for r in range(WORLD):
                assert _equal(outs[r], want), (it, r)


@pytest.mark.parametrize("rows", [1, 7, 8])
def test_allgather_ll_and_split(rows):
    agl = importlib.import_module(f"{_FAM}.ops.comm.allgather_ll")
    split = importlib.import_module(f"{_FAM}.ops.comm.allgather_ll_split")
    kern = importlib.import_module(f"{_FAM}.ops.comm.allgather_ll_kernel")
    cols, cap_rows = _LL_COLS, _LL_CAP_ROWS
    # Start two calls before the epoch wraps, so the four calls cross it. The calls before the first one left buffer
    # e % BUFFERS holding the tag of call e - BUFFERS, (e - 2) & TAG_MASK, with a zero value.
    start = kern.EPOCHS - 2
    flags = [torch.zeros(kern.FLAG_WORDS, dtype=torch.int32, device="cuda") for _ in range(WORLD)]
    for f in flags:
        f[0] = start
    with _multicast_workspace(kern.workspace_words(cap_rows, cols, WORLD)) as (ws_uc, ws_mc):
        bufs = ws_uc.view(kern.BUFFERS, -1)
        for e in range(start, start + kern.BUFFERS):
            bufs[e % kern.BUFFERS].fill_((e - 2) & kern.TAG_MASK)
        torch.cuda.synchronize()
        for it in range(4):
            shards = _shards(rows, cols, torch.bfloat16, 7 * rows + it)
            want = torch.cat(shards, -1)
            outs = [
                torch.empty(rows, WORLD * cols, dtype=torch.bfloat16, device="cuda")
                for _ in range(WORLD)
            ]
            if it % 2 == 0:
                fns = [
                    agl._kernel_for(shards[r], outs[r], ws_uc, ws_mc, flags[r], r, WORLD, cap_rows)
                    for r in range(WORLD)
                ]
                _ranks(lambda r: fns[r][0](*fns[r][1], r, _stream()))
            else:
                pushes = [
                    split._push_call(shards[r], ws_uc, ws_mc, flags[r], r, WORLD, cap_rows)
                    for r in range(WORLD)
                ]
                collects = [
                    split._collect_call(
                        shards[r], outs[r], ws_uc, ws_mc, flags[r], r, WORLD, cap_rows
                    )
                    for r in range(WORLD)
                ]
                _ranks(lambda r: pushes[r][0](*pushes[r][1], r, _stream()))
                _ranks(lambda r: collects[r][0](*collects[r][1], r, _stream()))
            for r in range(WORLD):
                assert _equal(outs[r], want), (it, r)
        for r in range(WORLD):
            assert flags[r][0].item() == (start + 4) % kern.EPOCHS, r


# The gathers' launches are only captured here, never run, so any int32 tensor of the workspace's size stands for it.
@pytest.mark.parametrize("fp32,rows", [(False, 64), (True, 32)])
def test_allgather_cast_launch(fp32, rows):
    agc = importlib.import_module(f"{_TP8}.ops.comm.allgather_cast")
    kern = agc._kernel_module()
    cols = _CAST_COLS
    words = kern.workspace_words(agc.MAX_ROWS, cols, WORLD, agc.MAX_GRID)
    ws = torch.empty(words, dtype=torch.int32, device="cuda")
    flags = torch.zeros(kern.FLAG_WORDS, dtype=torch.int32, device="cuda")
    shard = torch.zeros(rows, cols, dtype=torch.float32 if fp32 else torch.bfloat16, device="cuda")
    out = torch.empty(rows, WORLD * cols, dtype=torch.float32, device="cuda")
    fn, args, _ = agc._kernel_for(shard, out, ws, ws, flags, 0, WORLD, 16, fp32=fp32)
    assert _edge_after_kernel(lambda: fn(*args, 0, _stream())) == _PROGRAMMATIC


def test_allgather_ll_launches():
    agl = importlib.import_module(f"{_FAM}.ops.comm.allgather_ll")
    split = importlib.import_module(f"{_FAM}.ops.comm.allgather_ll_split")
    kern = importlib.import_module(f"{_FAM}.ops.comm.allgather_ll_kernel")
    cols, cap_rows = _LL_COLS, _LL_CAP_ROWS
    ws = torch.empty(kern.workspace_words(cap_rows, cols, WORLD), dtype=torch.int32, device="cuda")
    flags = torch.zeros(kern.FLAG_WORDS, dtype=torch.int32, device="cuda")
    shard = torch.zeros(1, cols, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(1, WORLD * cols, dtype=torch.bfloat16, device="cuda")
    for fn, args, _ in (
        agl._kernel_for(shard, out, ws, ws, flags, 0, WORLD, cap_rows),
        split._push_call(shard, ws, ws, flags, 0, WORLD, cap_rows),
        split._collect_call(shard, out, ws, ws, flags, 0, WORLD, cap_rows),
    ):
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
