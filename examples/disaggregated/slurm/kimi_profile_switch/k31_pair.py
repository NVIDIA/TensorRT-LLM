# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run two Kimi K3.1 executors on one drained worker with shared KV storage."""

from __future__ import annotations

import ctypes
import os
import threading
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.moe.routed_experts import (
        K31RoutedExperts,
    )
    from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm.executor.base_worker import BaseWorker
    from tensorrt_llm.llmapi.worker_profiles import ExecutionProfile

if not __debug__:
    raise RuntimeError("Run this experiment with Python assertions enabled.")

CHUNK = int(os.environ["K31_CHUNK_MIB"]) << 20
experts = {}
pending = None


def bind(
    module: K31RoutedExperts, name: str, shape: Sequence[int], dtype: torch.dtype
) -> torch.nn.Parameter:
    if module.use_dp:
        return torch.nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
    p = getattr(experts[module.layer_idx], name)
    assert p.is_cuda and p.shape == shape and p.dtype == dtype
    return p


def share(jobs: Sequence[tuple]) -> None:
    assert len(jobs) == len(experts) == 92
    for moe, _ in jobs:
        dst = moe.routed_experts
        src = experts[dst.layer_idx]
        assert src.initial_local_expert_ids == dst.initial_local_expert_ids
        assert len(src._packed_mxfp4_loaded_slots) == 56
        for name, param in src.named_parameters(recurse=False):
            setattr(dst, name, param)
        dst._packed_mxfp4_loaded_slots = src._packed_mxfp4_loaded_slots.copy()


def build(worker: BaseWorker, create: Callable[..., PyExecutor], args: dict) -> PyExecutor:
    """Build the DEP executor and its TEP peer before opening admission."""
    global pending
    import copy

    primary = args["llm_args"]
    assert primary.enable_attention_dp and primary.tensor_parallel_size == 16
    assert primary.max_batch_size in (8, 32) and str(primary.model) == os.environ["K31_MODEL"]
    print(
        "K31 binding",
        os.getpid(),
        worker.global_rank,
        os.environ["CUDA_VISIBLE_DEVICES"],
        torch.cuda.current_device(),
        torch.cuda.get_device_properties(torch.cuda.current_device()).uuid,
        primary.prefill_cuda_graph_backend,
        primary.max_batch_size,
        primary.max_num_tokens,
        flush=True,
    )
    alt = copy.copy(primary)
    alt.enable_attention_dp = False
    alt.validate_parallel_config()
    for name in (
        "kv_cache_config",
        "cache_transceiver_config",
        "speculative_config",
        "cuda_graph_config",
        "moe_config",
        "sparse_attention_config",
    ):
        setattr(alt, name, copy.deepcopy(getattr(primary, name)))
    if alt.kv_cache_config.disk_cache_path:
        alt.kv_cache_config.disk_cache_path += "-tep"
    pending = dict(args, llm_args=alt, start_worker=False)
    dep = create(**args, start_worker=False)
    tep = dep.model_engine.k31_other
    dep.k31_peer, tep.k31_peer = tep, dep
    prepare_resident(dep, tep)
    connect(dep, tep)
    tep.kv_cache_transceiver.prepare_profile_switch(timeout=5.0)
    for obj in (dep, tep):
        obj.k31_go = threading.Event()
        obj.k31_owner = worker
        print("K31 executor ready", obj.dist.rank, check(obj), flush=True)
    worker.engine = dep
    tep.start_worker()
    dep.k31_go.set()
    dep.start_worker()
    return dep


def prepare_other(model_engine: ModelEngine, create: Callable[..., PyExecutor]) -> None:
    global pending
    if pending is None:
        return
    kwargs, pending = pending, None
    for m in model_engine.model.modules():
        if type(m).__name__ == "K31TargetRoutedExperts":
            assert m.use_dp and m.tp_size == 1
            experts[m.layer_idx] = m
    assert len(experts) == 92, len(experts)
    print("K31 DEP weights ready", torch.cuda.mem_get_info(), flush=True)
    host = kwargs["llm_args"].max_batch_size == 8
    if host:
        fd = os.memfd_create("k31-host-tep")
        ctypes.CDLL(None).k31_host(fd)
    tep = create(**kwargs)
    check(tep)
    if host:
        tep.k31_host = active_host(fd)
    park(tep)
    if host:
        if host_views(fd, "rw-s"):
            raise RuntimeError("TEP host tier did not fully drain")
        size = os.fstat(fd).st_size
        os.ftruncate(fd, 0)
        os.ftruncate(fd, size)
        new = os.memfd_create("k31-host-dep")
        tep.k31_fds = fd, new
        ctypes.CDLL(None).k31_host(new)
    model_engine.k31_other = tep
    print("K31 TEP prepared, cache parked", torch.cuda.mem_get_info(), flush=True)


def check(ex: PyExecutor) -> dict:
    model = ex.model_engine.model
    assert ex.dist.world_size == 16 and ex.model_engine.is_spec_decode
    assert ex.llm_args.speculative_config.spec_dec_mode.is_dflash()
    assert ex.llm_args.speculative_config.max_draft_len == 4
    layers = model.llm.model.layers
    kda = [layer.linear_attn.num_heads for layer in layers if layer.is_kda]
    assert len(kda) == 69 and set(kda) == {96 if ex.enable_attention_dp else 6}, kda
    assert model.llm.draft_model is not None
    shared = [m for m in model.modules() if type(m).__name__ == "K31TargetRoutedExperts"]
    assert len(shared) == 92
    for m in shared:
        for name, param in experts[m.layer_idx].named_parameters(recurse=False):
            assert getattr(m, name).data_ptr() == param.data_ptr() and param.is_cuda
    assert ex.max_seq_len == 1048576, ex.max_seq_len
    return dict(
        prefill_backend=str(ex.llm_args.prefill_cuda_graph_backend),
        target=type(model).__name__,
        max_seq_len=ex.max_seq_len,
        attention_heads=kda[0],
        attention_tp=1 if ex.enable_attention_dp else 16,
        attention_dp_rank=ex.dist.rank if ex.enable_attention_dp else 0,
        expert_ptr=shared[0].w3_w1_weight.data_ptr(),
        shared_layers=len(shared),
        draft=type(model.llm.draft_model).__name__,
        free_bytes=torch.cuda.mem_get_info()[0],
    )


def park(ex: PyExecutor) -> None:
    from tensorrt_llm._torch.virtual_memory import RestoreMode

    torch.cuda.synchronize()
    xfer = ex.kv_cache_transceiver
    assert xfer and not xfer.pipeline_transfer_enabled and ex._kv_memory_resources()
    ex.k31_xfer_args = (
        xfer._mapping,
        xfer._dist,
        xfer._kv_cache_manager,
        ex.llm_args.cache_transceiver_config,
    )
    xfer.prepare_shutdown()
    ex._release_sleep_internal_caches()
    for manager in ex._kv_memory_resources():
        manager.release_memory(RestoreMode.NONE)
    xfer.shutdown()
    torch.cuda.synchronize()


def host_views(fd: int, mode: str) -> list[tuple[int, int, int]]:
    views = []
    inode = os.fstat(fd).st_ino
    with open("/proc/self/maps") as maps:
        for line in maps:
            if "/memfd:k31-host-" not in line:
                continue
            span, perms, offset, _, ino, *_ = line.split()
            if int(ino) == inode and perms == mode:
                a, b = (int(x, 16) for x in span.split("-"))
                views.append((a, b - a, int(offset, 16)))
    return views


def active_host(fd: int) -> list[tuple[int, int, int]]:
    # Allow the asynchronous fill workers to commit the requested host tier.
    deadline = time.monotonic() + 90
    while True:
        views = host_views(fd, "rw-s")
        size = sum(n for _, n, _ in views)
        if size >= 126 << 30:
            return views
        if time.monotonic() >= deadline:
            raise RuntimeError(f"prefill host tier has only {size} bytes mapped")
        time.sleep(0.2)


def share_host(tep: PyExecutor) -> None:
    # Map only inactive ranges owned by the parked TEP manager. All its
    # native host registrations have been released at this point.
    shim = ctypes.CDLL(None)
    shim.k31_host(-1)
    dst, src = tep.k31_fds
    available = active_host(src)
    guarded = host_views(dst, "---s")
    mmap = ctypes.CDLL(None, use_errno=True).mmap
    mmap.restype = ctypes.c_void_p
    total = 0
    for address, length, old_offset in tep.k31_host:
        if not any(
            lo <= address and address + length <= lo + n and off + address - lo == old_offset
            for lo, n, off in guarded
        ):
            raise RuntimeError("TEP host reservation is still active")
        while length and available:
            _, n, offset = available.pop()
            take = min(n, length)
            # PROT_NONE, MAP_FIXED | MAP_SHARED. Native materialization
            # opens and registers the new view before any worker can run.
            ptr = mmap(
                ctypes.c_void_p(address),
                ctypes.c_size_t(take),
                0,
                0x11,
                src,
                ctypes.c_int64(offset),
            )
            if ptr != address:
                raise OSError(ctypes.get_errno(), "remap parked host KV")
            if n > take:
                available.append((0, n - take, offset + take))
            length -= take
            address += take
            total += take
    if total < 126 << 30:
        raise RuntimeError(f"insufficient host KV overlap: {total}")
    os.close(dst)
    os.close(src)
    print("K31 host shared", tep.dist.rank, total, flush=True)


def connect(dep: PyExecutor, tep: PyExecutor) -> None:
    """Register both context endpoints with each generation layout."""
    import json
    from pathlib import Path
    from types import SimpleNamespace

    path = Path(os.environ["RUN"]) / "prefill-endpoints.json"
    if dep.llm_args.max_batch_size == 8:
        if dep.dist.rank == 0:
            endpoints = [ex.kv_cache_transceiver._context_info_endpoint for ex in (dep, tep)]
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(endpoints))
            tmp.replace(path)
        return
    deadline = time.monotonic() + 1200
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError("prefill endpoints not ready")
        time.sleep(1)
    endpoints = json.loads(path.read_text())
    assert len(set(endpoints)) == 2 and all(endpoints)
    start = time.monotonic()
    for ex in (dep, tep):
        rx = ex.kv_cache_transceiver._transfer_worker._receiver
        for endpoint in endpoints:
            rx._get_sender_info(SimpleNamespace(ctx_info_endpoint=endpoint))
            assert rx._cached_sender_info(endpoint) is not None
    print("K31 four routes registered", dep.dist.rank, time.monotonic() - start, flush=True)


def retire(ex: PyExecutor) -> None:
    ex._release_sleep_internal_caches()
    for manager in ex._kv_memory_resources():
        manager.reset_reuse_state()
        if any(
            not manager.impl.is_stats_excluded(rid) or cache.num_committed_tokens
            for rid, cache in manager.kv_cache_map.items()
        ):
            raise RuntimeError("cannot swap KV backing with live user requests")
    torch.cuda.synchronize()


def cuda(status: int) -> None:
    if status:
        raise RuntimeError(f"KV mapping driver error {status}")


def chunks(ex: PyExecutor) -> None:
    # Walk actual GPU mappings, including the tail of each registered pool.
    driver = ctypes.CDLL("libcuda.so.1")
    addresses = set()
    for desc in ex.kv_cache_transceiver._transfer_worker._registered_mem:
        if desc.type != "VRAM":
            continue
        for start, length, *_ in desc.descs:
            p = start
            while p < start + length:
                base, size = ctypes.c_uint64(), ctypes.c_size_t()
                cuda(
                    driver.cuMemGetAddressRange_v2(
                        ctypes.byref(base), ctypes.byref(size), ctypes.c_uint64(p)
                    )
                )
                assert size.value == CHUNK and base.value <= p < base.value + CHUNK
                addresses.add(base.value)
                p = base.value + CHUNK
    ex.k31_chunks = sorted(addresses)
    ex.k31_agent = ex.kv_cache_transceiver._transfer_worker._agent
    print("K31 mapped", ex.dist.rank, ex.enable_attention_dp, len(addresses), flush=True)
    assert addresses


def activate(ex: PyExecutor) -> str:
    xfer = ex.kv_cache_transceiver
    assert xfer._transfer_worker._agent is ex.k31_agent
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    zero = ctypes.CDLL("libcuda.so.1").cuMemsetD8Async
    for addr in ex.k31_chunks:
        cuda(zero(ctypes.c_uint64(addr), 0, ctypes.c_size_t(CHUNK), stream))
    torch.cuda.synchronize()
    ex._restore_sleep_internal_caches()
    return xfer._context_info_endpoint


def prepare_resident(dep: PyExecutor, tep: PyExecutor) -> None:
    """Retain GPU mappings and verify each shared allocation before serving."""
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    retire(dep)
    chunks(dep)
    torch.cuda.empty_cache()
    if hasattr(tep, "k31_fds"):
        share_host(tep)
    src = (ctypes.c_uint64 * len(dep.k31_chunks))(*dep.k31_chunks)
    shim = ctypes.CDLL(None)
    shim.k31_end.restype = ctypes.c_size_t
    shim.k31_begin(src, ctypes.c_size_t(len(src)))
    try:
        for manager in tep._kv_memory_resources():
            manager.materialize_memory()
    finally:
        shared = shim.k31_end()
    assert shared > 0, shared
    xfer = KvCacheTransceiverV2(*tep.k31_xfer_args)
    tep.disagg._transceiver = tep.kv_cache_transceiver = xfer
    tep._arm_kv_transfer_order_stream()
    chunks(tep)
    assert set(dep.k31_chunks).isdisjoint(tep.k31_chunks)
    # Check the physical overlap before admission, then scrub the DEP view.
    torch.cuda.synchronize()
    driver = ctypes.CDLL("libcuda.so.1")
    marker = 0x314B0000
    for i, addr in enumerate(dep.k31_chunks[:shared]):
        cuda(driver.cuMemsetD32_v2(ctypes.c_uint64(addr), marker + i, ctypes.c_size_t(1)))
    torch.cuda.synchronize()
    seen = []
    for addr in tep.k31_chunks:
        value = ctypes.c_uint32()
        cuda(driver.cuMemcpyDtoH_v2(ctypes.byref(value), ctypes.c_uint64(addr), ctypes.c_size_t(4)))
        if marker <= value.value < marker + shared:
            seen.append(value.value - marker)
    assert sorted(seen) == list(range(shared)), (len(seen), shared)
    dep.k31_shared = tep.k31_shared = shared
    activate(dep)
    print(
        "K31 verified physical overlap",
        dep.dist.rank,
        shared,
        torch.cuda.mem_get_info(),
        flush=True,
    )


def configure(ex: PyExecutor, profiles: Sequence[ExecutionProfile], worker_id: str) -> None:
    assert ex.dist.rank == 0 and profiles[0].enable_attention_dp
    assert len(profiles) == 2 and not profiles[1].enable_attention_dp
    assert profiles[0].role == profiles[1].role
    for engine in (ex, ex.k31_peer):
        engine.executor_request_queue.set_initial_role(profiles[0].role, worker_id)
        engine._worker_profiles = {p.name: p for p in profiles}
        engine._switch_batch_cap = False


def handoff(ex: PyExecutor, target: ExecutionProfile, epoch: int, receipt: dict) -> None:
    """Transfer ownership after the scheduler has drained requests and KV transfers."""
    peer = ex.k31_peer
    assert peer.enable_attention_dp == target.enable_attention_dp
    t = time.monotonic()
    retire(ex)
    if not all(ex.dist.tp_allgather(True)):
        raise RuntimeError("KV retirement failed")
    parked = time.monotonic()
    endpoint = activate(peer)
    receipt.update(
        check(peer),
        context_endpoint=endpoint,
        agent=peer.kv_cache_transceiver._instance_name,
        shared_bytes=peer.k31_shared * CHUNK,
        mapped_bytes=len(peer.k31_chunks) * CHUNK,
        enable_attention_dp=peer.enable_attention_dp,
        gpu=str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid),
        visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        park_s=parked - t,
        resume_s=time.monotonic() - parked,
    )
    receipts = ex.dist.tp_allgather(receipt)
    assert len(receipts) == 16 and len({r["gpu"] for r in receipts}) == 16
    assert all(
        r["rank"] == i
        and r["epoch"] == epoch
        and r["profile_name"] == target.name
        and r["enable_attention_dp"] == target.enable_attention_dp
        for i, r in enumerate(receipts)
    )
    peer.kv_cache_transceiver.finish_profile_switch()
    ex.control_requests.pop(0)
    if ex.dist.rank == 0:
        q = peer.executor_request_queue
        with q.enqueue_lock:
            assert q.request_queue.empty() and not q._role_switch_pending
            q._role_epoch = epoch
        ex.k31_owner.engine = peer
        ex.k31_owner.mapping = peer.model_engine.mapping
    ex.k31_go.clear()
    with ex.hang_detector.pause():
        peer.k31_go.set()
        if ex.dist.rank == 0:
            ex._role_switch_result.set_result(receipts)
        ex.k31_go.wait()
