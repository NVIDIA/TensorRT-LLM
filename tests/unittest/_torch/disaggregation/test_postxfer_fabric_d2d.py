# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit and 2-process GB300 tests for opt-in MNNVL PostXfer Fabric D2D KV transfer."""

from __future__ import annotations

import os
import queue
import struct
import time
import uuid
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.multiprocessing as mp

from tensorrt_llm import DisaggregatedParams
from tensorrt_llm.bindings import DataType, SamplingConfig
from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping

_FABRIC_REGIONS_TAG = 0x4641425245473031


def _probe_cuda_fabric_devices(device_ids: tuple[int, ...]) -> bool:
    """Independent CUDA Driver API probe for usable CU_MEM_HANDLE_TYPE_FABRIC access."""
    try:
        from cuda.bindings import driver as cuda
    except ImportError:
        return False

    if cuda.cuInit(0)[0] != cuda.CUresult.CUDA_SUCCESS:
        return False
    st, drv_ver = cuda.cuDriverGetVersion()
    if st != cuda.CUresult.CUDA_SUCCESS or drv_ver < 13000:
        return False
    for dev in device_ids:
        st, cu_dev = cuda.cuDeviceGet(dev)
        if st != cuda.CUresult.CUDA_SUCCESS:
            return False
        st, supported = cuda.cuDeviceGetAttribute(
            cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, cu_dev
        )
        if st != cuda.CUresult.CUDA_SUCCESS or supported == 0:
            return False
        prop = cuda.CUmemAllocationProp()
        prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = dev
        prop.requestedHandleTypes = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
        st, gran = cuda.cuMemGetAllocationGranularity(
            prop, cuda.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM
        )
        if st != cuda.CUresult.CUDA_SUCCESS or gran == 0:
            return False
        st, handle = cuda.cuMemCreate(gran, prop, 0)
        if st != cuda.CUresult.CUDA_SUCCESS:
            return False
        try:
            st, fabric_handle = cuda.cuMemExportToShareableHandle(
                handle, cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC, 0
            )
            if st != cuda.CUresult.CUDA_SUCCESS:
                return False
            st, imported = cuda.cuMemImportFromShareableHandle(
                fabric_handle.getPtr(),
                cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC,
            )
            if st != cuda.CUresult.CUDA_SUCCESS:
                return False
            cuda.cuMemRelease(imported)
        finally:
            cuda.cuMemRelease(handle)
    return True


@pytest.mark.cpu_only
def test_cpp_transceiver_warns_when_fabric_d2d_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """BindKvCacheTransceiver (C++ transceiver) logs a warning and ignores enable_fabric_d2d_transfer."""
    from tensorrt_llm._torch.disaggregation import kv_cache_transceiver as kct

    warnings: list[str] = []
    monkeypatch.setattr(kct.logger, "warning", lambda msg, *a, **kw: warnings.append(str(msg)))
    kv_mgr = SimpleNamespace(
        total_num_kv_heads_per_layer=[1],
        num_kv_heads_per_layer=[1],
        head_dim=64,
        tokens_per_block=16,
        dtype=DataType.BF16,
        impl=MagicMock(),
        enable_indexer_k_cache=False,
    )
    dist = SimpleNamespace(pp_allgather=lambda x: [x])
    mapping = Mapping(world_size=1, rank=0, tp_size=1)
    cfg = CacheTransceiverConfig(backend="NIXL", enable_fabric_d2d_transfer=True)
    with patch.object(kct, "CacheTransceiverCpp", return_value=MagicMock()):
        kct.BindKvCacheTransceiver(
            mapping=mapping,
            dist=dist,
            kv_cache_manager=kv_mgr,
            attention_type=kct.AttentionTypeCpp.DEFAULT,
            cache_transceiver_config=cfg,
        )
    assert any("enable_fabric_d2d_transfer" in msg for msg in warnings), warnings


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    ("sender_on", "receiver_on", "corrupt"),
    [
        (False, False, False),
        (True, True, False),
        (True, False, True),
        (True, False, False),
    ],
)
def test_fabric_d2d_default_off_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch, sender_on: bool, receiver_on: bool, corrupt: bool
) -> None:
    """Verify default-OFF invariance and automatic NIXL fallback on non-fabric or bad handles."""
    if sender_on and not _probe_cuda_fabric_devices((0,)):
        pytest.skip("CU_MEM_HANDLE_TYPE_FABRIC unavailable on device 0")
    monkeypatch.setenv("UCX_TLS", "^ib,gdr_copy")
    monkeypatch.setenv("TRTLLM_NIXL_NUM_THREADS", "1")
    from tensorrt_llm._torch.disaggregation.base.agent import RegMemoryDescs
    from tensorrt_llm._torch.disaggregation.nixl._agent_cpp import BindingsNixlTransferAgent
    from tensorrt_llm.tensorrt_llm_transfer_agent_binding import (
        MemoryDescs,
        MemoryType,
        TransferOp,
        TransferRequest,
    )

    nbytes = 4 * 1024 * 1024
    src = torch.randint(0, 255, (nbytes,), dtype=torch.uint8, device="cuda:0")
    dst = torch.zeros_like(src)
    torch.cuda.synchronize()
    bad_pxf2 = struct.pack("<4sIiIQQ", b"PXF2", 1, 0, 1, 0x7000_0000_0000, 2 << 20) + b"\xff" * 64

    tag = uuid.uuid4().hex[:8]
    sender = BindingsNixlTransferAgent(
        f"pxf_s_{tag}", num_threads=1, enable_fabric_d2d_transfer=sender_on
    )
    receiver = BindingsNixlTransferAgent(
        f"pxf_r_{tag}", num_threads=1, enable_fabric_d2d_transfer=receiver_on
    )
    try:
        sender.register_memory(RegMemoryDescs("VRAM", [(src.data_ptr(), nbytes, 0, "src")]))
        receiver.register_memory(RegMemoryDescs("VRAM", [(dst.data_ptr(), nbytes, 0, "dst")]))
        desc = receiver.get_local_agent_desc()
        if corrupt:
            desc += struct.pack("<QQ", _FABRIC_REGIONS_TAG, len(bad_pxf2)) + bad_pxf2
        sender.load_remote_agent(receiver.name, desc)
        if not sender_on:
            assert not sender.fabric_d2d_enabled
        else:
            assert sender.fabric_d2d_enabled
        if corrupt:
            deadline = time.monotonic() + 15.0
            while not sender.peer_fabric_d2d_failed(receiver.name):
                assert time.monotonic() < deadline, (
                    "corrupt fabric handle did not reach failed state"
                )
                time.sleep(0.01)
        assert not sender.peer_supports_fabric_d2d(receiver.name)
        req = TransferRequest(
            TransferOp.WRITE,
            MemoryDescs(MemoryType.VRAM, [(src.data_ptr(), nbytes, 0)]),
            MemoryDescs(MemoryType.VRAM, [(dst.data_ptr(), nbytes, 0)]),
            receiver.name,
            None,
        )
        status = sender.submit_transfer_requests(req)
        assert status.wait(timeout_ms=30_000) and status.is_completed() and status.release()
        assert sender.fabric_d2d_submit_count == 0
        if sender_on:
            assert sender.fabric_d2d_fallback_count >= 1
        torch.cuda.synchronize()
        torch.testing.assert_close(dst, src, rtol=0, atol=0)
    finally:
        sender.shutdown()
        receiver.shutdown()


class _SingleRankDist:
    rank = tp_rank = pp_rank = 0
    world_size = tp_size = pp_size = 1
    broadcast = staticmethod(lambda obj, root=0: obj)
    allgather = tp_allgather = pp_allgather = staticmethod(lambda obj: [obj])


def _iter_csa2_target(manager: Any) -> Iterator[tuple[int, Any, int | None]]:
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheRole

    for layer in manager.pp_layers:
        spec = manager.layout.layer(layer)
        yield layer, CSA2CacheRole.SWA, manager._swa_retention(layer)
        if spec.kv_source is not None:
            yield layer, CSA2CacheRole.GLOBAL, None
            yield layer, CSA2CacheRole.INDEX, None
        if spec.kv_source == layer and spec.compress_ratio == 2:
            yield layer, CSA2CacheRole.COMPRESSOR_KV, manager._window(2)
            yield layer, CSA2CacheRole.COMPRESSOR_SCORE, manager._window(2)


def _snapshot_pages(manager: Any, req_id: int, prompt_len: int) -> dict[str, bytes]:
    tpb, end = 128, (prompt_len + 127) // 128
    out: dict[str, bytes] = {}
    for layer, role, win in _iter_csa2_target(manager):
        pages = manager.get_cache_indices(req_id, layer, role)
        buf = manager.get_buffers(layer, role)
        for idx in range(0 if win is None else max(0, (prompt_len + 1 - win) // tpb), end):
            out[f"t_{layer}_{role.value}_{idx}"] = (
                buf[pages[idx]].view(torch.uint8).cpu().numpy().tobytes()
            )
    for lid in manager.draft_layer_ids:
        win = manager.get_layer_cache_spec(lid).sliding_window_size
        assert win is not None
        pages = manager.get_batch_cache_indices([req_id], lid)[0]
        buf = manager.get_buffers(lid, kv_layout="HND")
        for idx in range(max(0, prompt_len + 1 - win) // tpb, end):
            out[f"d_{lid}_{idx}"] = buf[pages[idx]].view(torch.uint8).cpu().numpy().tobytes()
    return out


def _build_csa2_worker_stack(dev: int) -> tuple[Any, Any, torch.Tensor]:
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
    from tensorrt_llm._torch.disaggregation.base.agent import RegMemoryDescs
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
        KVCacheLayerOwner,
        KVCacheLayerSpec,
        Role,
    )
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.runtime.kv_cache_manager_v2 import ReusePolicy

    layout = CSA2Layout((0, 2, 2, 1, 1, 1), (1, 3), (1, 3, 4), candidate_source_layer_id=3)
    mapping = Mapping(world_size=1, rank=0, tp_size=1)
    draft_specs = [
        KVCacheLayerSpec(
            global_layer_id=6 + stg,
            owner=KVCacheLayerOwner.DRAFT,
            dtype=DataType.BF16,
            num_kv_heads=1,
            head_dim=512,
            buffer_roles=(Role.KEY,),
            sliding_window_size=129,
            reuse_policy=ReusePolicy.PRIVATE,
        )
        for stg in range(3)
    ]
    manager = CSA2CacheManager(
        KvCacheConfig(max_gpu_total_bytes=128 << 20, enable_block_reuse=False, dtype="fp8"),
        CacheType.SELFKONLY,
        num_layers=6,
        tokens_per_block=128,
        max_seq_len=512,
        max_batch_size=8,
        max_num_tokens=4096,
        vocab_size=129280,
        dtype=DataType.BF16,
        mapping=mapping,
        layout=layout,
        is_disagg=True,
        layer_specs=draft_specs,
    )
    assert all(
        manager.get_layer_cache_spec(lid).reuse_policy == ReusePolicy.PRIVATE
        for lid in manager.draft_layer_ids
    )
    cfg = CacheTransceiverConfig(
        backend="NIXL",
        transceiver_runtime="PYTHON",
        max_tokens_in_buffer=512,
        enable_fabric_d2d_transfer=True,
    )
    transceiver = KvCacheTransceiverV2(mapping, _SingleRankDist(), manager, cfg)
    agent = transceiver._transfer_worker._agent
    # Register an extra non-VMM cudaMalloc buffer alongside VMM KV slabs to verify mixed-VRAM
    # isolation: VMM slabs stay fabric-exportable while non-VMM sources/regions fall back to NIXL.
    aux_vram = torch.zeros((4096,), dtype=torch.uint8, device=f"cuda:{dev}")
    aux_desc = RegMemoryDescs("VRAM", [(aux_vram.data_ptr(), 4096, dev, "aux_vram")])
    agent.register_memory(aux_desc)
    transceiver._transfer_worker._registered_mem.append(aux_desc)
    transceiver._transfer_worker._rank_info.transfer_engine_info = bytes(
        agent.get_local_agent_desc()
    )
    return manager, transceiver, aux_vram


def _two_proc_worker(
    role: str, dev: int, ctx_to_gen: mp.Queue, gen_to_ctx: mp.Queue, result_q: mp.Queue
) -> None:
    os.environ.update(
        UCX_TLS="^ib,gdr_copy", TRTLLM_NIXL_NUM_THREADS="1", TRTLLM_V41_DECODER_BOUNDED_REPLAY="1"
    )
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestType
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
    from tensorrt_llm.tensorrt_llm_transfer_agent_binding import (
        AgentDesc,
        MemoryDescs,
        MemoryType,
        TransferOp,
        TransferRequest,
    )

    manager = transceiver = None
    prompt_len = 256
    req_type = (
        LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY
        if role == "ctx"
        else LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY
    )

    def make_req(rid: int) -> LlmRequest:
        return LlmRequest(
            rid, 1, list(range(prompt_len)), SamplingConfig(), False, llm_request_type=req_type
        )

    def wait_peer_published(agent: Any, sender: Any, expected_peer: str) -> None:
        deadline = time.monotonic() + 30.0
        while expected_peer not in sender._loaded_remote_agents or (
            agent.fabric_d2d_enabled and not agent.peer_supports_fabric_d2d(expected_peer)
        ):
            assert time.monotonic() < deadline, (
                f"peer {expected_peer} did not publish fabric handles"
            )
            time.sleep(0.01)

    try:
        torch.cuda.set_device(dev)
        if role == "ctx":
            manager, transceiver, aux_vram = _build_csa2_worker_stack(dev)
            agent = transceiver._transfer_worker._agent
            sender = transceiver._transfer_worker._sender
            ctx_to_gen.put(transceiver._context_info_endpoint)

            # Wait for GEN #1 registration and async fabric import publication BEFORE round 0.
            peer1 = gen_to_ctx.get(timeout=45)
            wait_peer_published(agent, sender, peer1)
            ctx_to_gen.put("peer1_ready")

            gen_page_ptr = 0
            gen_page_bytes = b""
            for rnd in range(2):
                disagg_id, req = 1000 + rnd, make_req(rnd)
                req.py_disaggregated_params = DisaggregatedParams(disagg_request_id=disagg_id)
                assert manager.prepare_context(req) and manager.resize_context(req, prompt_len)
                # Fill each allocated page with a distinct deterministic pattern.
                for idx, (layer, csa_role, _) in enumerate(_iter_csa2_target(manager)):
                    buf = manager.get_buffers(layer, csa_role).view(torch.uint8)
                    for page_idx in manager.get_cache_indices(rnd, layer, csa_role):
                        if page_idx >= 0:
                            val = (rnd * 41 + layer * 13 + idx * 5 + page_idx * 19 + 3) % 251
                            buf[page_idx].fill_(val)
                for stg, lid in enumerate(manager.draft_layer_ids, start=1):
                    buf = manager.get_buffers(lid, kv_layout="HND").view(torch.uint8)
                    for page_idx in manager.get_batch_cache_indices([rnd], lid)[0]:
                        if page_idx >= 0:
                            val = (rnd * 67 + stg * 29 + page_idx * 23 + 7) % 251
                            buf[page_idx].fill_(val)
                torch.cuda.synchronize()
                req.context_current_position = prompt_len
                req.add_new_token(prompt_len, 0)
                batch = ScheduledRequests()
                batch.context_requests_last_chunk = [req]
                manager.update_context_resources(batch)
                ctx_to_gen.put((disagg_id, _snapshot_pages(manager, rnd, prompt_len)))
                transceiver.respond_and_send_async(req)
                deadline = time.monotonic() + 45.0
                while (
                    disagg_id
                    not in transceiver.check_context_transfer_status(
                        1, mark_complete=True
                    ).completed_request_ids
                ):
                    assert time.monotonic() < deadline, f"context transfer {disagg_id} timed out"
                ack = gen_to_ctx.get(timeout=45)
                assert ack[0] == f"verified_{rnd}"
                gen_page_ptr, gen_page_bytes = ack[1], ack[2]
                if rnd == 0:
                    manager.free_resources(req)

            # Exercise get_local_agent_desc() from another GPU and verify fabric_regions match.
            own_desc = AgentDesc.deserialize(agent.get_local_agent_desc())
            other_dev = 1 - dev
            torch.cuda.set_device(other_dev)
            cross_desc = AgentDesc.deserialize(agent.get_local_agent_desc())
            assert torch.cuda.current_device() == other_dev
            torch.cuda.set_device(dev)
            if agent.fabric_d2d_enabled:
                assert len(own_desc.fabric_regions) > 0
                assert cross_desc.fabric_regions == own_desc.fabric_regions

            assert agent.check_remote_descs(
                peer1, MemoryDescs(MemoryType.VRAM, [(gen_page_ptr, 4096, 1)])
            )
            assert not agent.check_remote_descs(
                peer1, MemoryDescs(MemoryType.VRAM, [(gen_page_ptr, 4096, 99)])
            )
            assert not agent.check_remote_descs(
                peer1, MemoryDescs(MemoryType.VRAM, [(0x1000, 4096, 1)])
            )
            was_peer_fabric = agent.peer_supports_fabric_d2d(peer1)

            # 1) READ into sentinel-filled aux_vram from a nonzero transferred GEN page must use
            #    NIXL and leave both fabric_d2d_submit_count and fabric_d2d_fallback_count unchanged.
            submits_before = agent.fabric_d2d_submit_count
            fallbacks_before = agent.fabric_d2d_fallback_count
            aux_vram.fill_(0xA5)
            torch.cuda.synchronize()
            assert any(b != 0xA5 for b in gen_page_bytes) and any(b != 0 for b in gen_page_bytes)
            read_req = TransferRequest(
                TransferOp.READ,
                MemoryDescs(MemoryType.VRAM, [(aux_vram.data_ptr(), 4096, dev)]),
                MemoryDescs(MemoryType.VRAM, [(gen_page_ptr, 4096, 1)]),
                peer1,
                None,
            )
            read_st = agent.submit_transfer_requests(read_req)
            assert read_st.wait(timeout_ms=30_000) and read_st.release()
            torch.cuda.synchronize()
            assert aux_vram.cpu().numpy().tobytes() == gen_page_bytes
            assert agent.fabric_d2d_submit_count == submits_before
            assert agent.fabric_d2d_fallback_count == fallbacks_before

            # 2) Notification-free VRAM write from non-VMM cudaMalloc aux_vram to mapped peer must
            #    fall back to NIXL and increment fabric_d2d_fallback_count by 1.
            non_vmm_req = TransferRequest(
                TransferOp.WRITE,
                MemoryDescs(MemoryType.VRAM, [(aux_vram.data_ptr(), 4096, dev)]),
                MemoryDescs(MemoryType.VRAM, [(gen_page_ptr, 4096, 1)]),
                peer1,
                None,
            )
            non_vmm_st = agent.submit_transfer_requests(non_vmm_req)
            assert non_vmm_st.wait(timeout_ms=30_000) and non_vmm_st.release()
            assert agent.fabric_d2d_submit_count == submits_before
            if agent.fabric_d2d_enabled:
                assert agent.fabric_d2d_fallback_count == fallbacks_before + 1

            # 3) sync_message write using registered VMM buffers on both ends must fall back to NIXL,
            #    deliver "sync_ping" to GEN, and leave both fabric counters unchanged.
            ctx_vmm_buf = manager.get_buffers(manager.draft_layer_ids[0], kv_layout="HND")
            fallbacks_after_non_vmm = agent.fabric_d2d_fallback_count
            sync_req = TransferRequest(
                TransferOp.WRITE,
                MemoryDescs(MemoryType.VRAM, [(ctx_vmm_buf.data_ptr(), 4096, dev)]),
                MemoryDescs(MemoryType.VRAM, [(gen_page_ptr, 4096, 1)]),
                peer1,
                "sync_ping",
            )
            sync_st = agent.submit_transfer_requests(sync_req)
            assert sync_st.wait(timeout_ms=30_000) and sync_st.release()
            assert agent.fabric_d2d_submit_count == submits_before
            assert agent.fabric_d2d_fallback_count == fallbacks_after_non_vmm
            ctx_to_gen.put("sync_sent")
            assert gen_to_ctx.get(timeout=30) == "sync_received"
            manager.free_resources(req)

            # 4) Graceful GEN #1 shutdown must deregister peer1 on live CTX and release fabric handles.
            assert gen_to_ctx.get(timeout=45) == "gen1_stopped"
            deadline = time.monotonic() + 20.0
            while (
                agent.peer_supports_fabric_d2d(peer1)
                or peer1 in sender._remote_agent_descriptors
                or peer1 in sender._loaded_remote_agents
            ):
                assert time.monotonic() < deadline, f"departed peer {peer1} was not deregistered"
                time.sleep(0.01)
            ctx_to_gen.put("ctx_deregistered")

            # 5) Restarted GEN #2 (fresh uuid4 name) connects to the same live CTX and runs Fabric D2D.
            peer2 = gen_to_ctx.get(timeout=45)
            assert peer2 != peer1
            wait_peer_published(agent, sender, peer2)
            ctx_to_gen.put("peer2_ready")

            submits_before_restart = agent.fabric_d2d_submit_count
            disagg_id, req2 = 2000, make_req(2)
            req2.py_disaggregated_params = DisaggregatedParams(disagg_request_id=disagg_id)
            assert manager.prepare_context(req2) and manager.resize_context(req2, prompt_len)
            for idx, (layer, csa_role, _) in enumerate(_iter_csa2_target(manager)):
                buf = manager.get_buffers(layer, csa_role).view(torch.uint8)
                for page_idx in manager.get_cache_indices(2, layer, csa_role):
                    if page_idx >= 0:
                        val = (83 + layer * 13 + idx * 5 + page_idx * 19 + 3) % 251
                        buf[page_idx].fill_(val)
            for stg, lid in enumerate(manager.draft_layer_ids, start=1):
                buf = manager.get_buffers(lid, kv_layout="HND").view(torch.uint8)
                for page_idx in manager.get_batch_cache_indices([2], lid)[0]:
                    if page_idx >= 0:
                        val = (131 + stg * 29 + page_idx * 23 + 7) % 251
                        buf[page_idx].fill_(val)
            torch.cuda.synchronize()
            req2.context_current_position = prompt_len
            req2.add_new_token(prompt_len, 0)
            batch2 = ScheduledRequests()
            batch2.context_requests_last_chunk = [req2]
            manager.update_context_resources(batch2)
            ctx_to_gen.put((disagg_id, _snapshot_pages(manager, 2, prompt_len)))
            transceiver.respond_and_send_async(req2)
            deadline = time.monotonic() + 45.0
            while (
                disagg_id
                not in transceiver.check_context_transfer_status(
                    1, mark_complete=True
                ).completed_request_ids
            ):
                assert time.monotonic() < deadline, "restarted GEN context transfer timed out"
            assert gen_to_ctx.get(timeout=45) == "verified_2"
            manager.free_resources(req2)
            if agent.fabric_d2d_enabled:
                assert agent.fabric_d2d_submit_count >= submits_before_restart + 1

            ctx_to_gen.put("done")
            res = (
                True,
                agent.fabric_d2d_enabled,
                was_peer_fabric,
                agent.fabric_d2d_submit_count,
                agent.fabric_d2d_bytes,
            )
            result_q.put(("ctx", res))
        else:
            endpoint = ctx_to_gen.get(timeout=45)
            # Measure GPU free memory before GEN #1 allocates its 128 MiB KV pools.
            torch.empty(1, device=f"cuda:{dev}")
            torch.cuda.synchronize()
            baseline_free, _ = torch.cuda.mem_get_info(dev)

            manager, transceiver, _aux_vram = _build_csa2_worker_stack(dev)
            agent = transceiver._transfer_worker._agent
            # Register GEN #1 with CTX before round 0 so async fabric import publishes first.
            transceiver._transfer_worker._receiver._get_sender_info(
                DisaggregatedParams(ctx_info_endpoint=endpoint)
            )
            gen_to_ctx.put(agent.name)
            assert ctx_to_gen.get(timeout=45) == "peer1_ready"

            req_last = None
            for rnd in range(2):
                disagg_id, expected = ctx_to_gen.get(timeout=45)
                req = make_req(100 + rnd)
                req.py_disaggregated_params = DisaggregatedParams(
                    ctx_request_id=rnd,
                    ctx_dp_rank=0,
                    ctx_info_endpoint=endpoint,
                    disagg_request_id=disagg_id,
                )
                assert manager.prepare_disagg_gen_init(req)
                for lid in manager.draft_layer_ids:
                    manager.get_buffers(lid, kv_layout="HND").zero_()
                torch.cuda.synchronize()
                req.context_current_position = prompt_len
                req.add_new_token(prompt_len, 0)
                transceiver.request_and_receive_async(req)
                deadline = time.monotonic() + 45.0
                while (
                    disagg_id not in transceiver.check_gen_transfer_status(1).completed_request_ids
                ):
                    assert time.monotonic() < deadline, f"gen transfer {disagg_id} timed out"
                torch.cuda.synchronize()
                actual = _snapshot_pages(manager, 100 + rnd, prompt_len)
                assert actual == expected and any(k.startswith("d_") for k in actual)
                draft_lid = manager.draft_layer_ids[0]
                draft_pages = manager.get_batch_cache_indices([100 + rnd], draft_lid)[0]
                active_page = next(p for p in draft_pages if p >= 0)
                draft_buf = manager.get_buffers(draft_lid, kv_layout="HND")
                page_slice = draft_buf[active_page].view(torch.uint8).reshape(-1)
                gen_page_bytes = page_slice[:4096].cpu().numpy().tobytes()
                gen_to_ctx.put((f"verified_{rnd}", page_slice.data_ptr(), gen_page_bytes))
                if rnd == 0:
                    manager.free_resources(req)
                else:
                    req_last = req

            assert ctx_to_gen.get(timeout=30) == "sync_sent"
            # Verify GEN actually received the "sync_ping" notification via NIXL.
            deadline = time.monotonic() + 20.0
            got_sync = False
            while not got_sync:
                notifs = agent.get_notified_sync_messages()
                got_sync = any("sync_ping" in msgs for msgs in notifs.values())
                if not got_sync:
                    assert time.monotonic() < deadline, f"sync_ping not received: {notifs}"
                    time.sleep(0.01)
            gen_to_ctx.put("sync_received")
            if req_last is not None:
                manager.free_resources(req_last)

            torch.cuda.synchronize()
            active_free, _ = torch.cuda.mem_get_info(dev)
            gen1_fabric_enabled = agent.fabric_d2d_enabled

            # Shut down GEN #1 in PyExecutor order: prepare_shutdown -> manager.shutdown -> shutdown.
            transceiver.prepare_shutdown()
            manager.shutdown()
            transceiver.shutdown()
            manager = transceiver = None
            del _aux_vram
            gen_to_ctx.put("gen1_stopped")
            assert ctx_to_gen.get(timeout=30) == "ctx_deregistered"

            # Wait briefly for CTX background reaper to unmap & release imported fabric handles,
            # then confirm GEN GPU free memory returned.
            reclaim_deadline = time.monotonic() + 15.0
            reclaimed_free = 0
            while time.monotonic() < reclaim_deadline:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                reclaimed_free, _ = torch.cuda.mem_get_info(dev)
                if reclaimed_free >= active_free + (64 << 20):
                    break
                time.sleep(0.05)
            assert reclaimed_free >= active_free + (64 << 20), (
                f"GEN GPU VRAM not reclaimed after deregistration: "
                f"baseline={baseline_free}, active={active_free}, reclaimed={reclaimed_free}"
            )

            # Restart GEN #2 on the same GPU while CTX stays alive.
            manager, transceiver, _aux_vram2 = _build_csa2_worker_stack(dev)
            agent2 = transceiver._transfer_worker._agent
            transceiver._transfer_worker._receiver._get_sender_info(
                DisaggregatedParams(ctx_info_endpoint=endpoint)
            )
            gen_to_ctx.put(agent2.name)
            assert ctx_to_gen.get(timeout=45) == "peer2_ready"

            disagg_id, expected2 = ctx_to_gen.get(timeout=45)
            req2 = make_req(200)
            req2.py_disaggregated_params = DisaggregatedParams(
                ctx_request_id=2,
                ctx_dp_rank=0,
                ctx_info_endpoint=endpoint,
                disagg_request_id=disagg_id,
            )
            assert manager.prepare_disagg_gen_init(req2)
            for lid in manager.draft_layer_ids:
                manager.get_buffers(lid, kv_layout="HND").zero_()
            torch.cuda.synchronize()
            req2.context_current_position = prompt_len
            req2.add_new_token(prompt_len, 0)
            transceiver.request_and_receive_async(req2)
            deadline = time.monotonic() + 45.0
            while disagg_id not in transceiver.check_gen_transfer_status(1).completed_request_ids:
                assert time.monotonic() < deadline, "restarted gen transfer timed out"
            torch.cuda.synchronize()
            actual2 = _snapshot_pages(manager, 200, prompt_len)
            assert actual2 == expected2 and any(k.startswith("d_") for k in actual2)
            gen_to_ctx.put("verified_2")
            manager.free_resources(req2)

            assert ctx_to_gen.get(timeout=30) == "done"
            result_q.put(("gen", (True, gen1_fabric_enabled and agent2.fabric_d2d_enabled)))
    except BaseException as exc:
        result_q.put((role, (False, f"{type(exc).__name__}: {exc}")))
    finally:
        if transceiver is not None:
            transceiver.prepare_shutdown()
        if manager is not None:
            manager.shutdown()
        if transceiver is not None:
            transceiver.shutdown()


@pytest.mark.no_xdist
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="requires >=2 CUDA GPUs"
)
@pytest.mark.timeout(180)
def test_fabric_d2d_two_process_csa2_with_dspark_private_kv() -> None:
    """2-process cross-GPU Fabric D2D with CSA2, DSpark PRIVATE draft KV, and GEN restart."""
    for dev in (0, 1):
        major, _minor = torch.cuda.get_device_capability(dev)
        if major < 10:
            pytest.skip(
                f"CSA2 requires Blackwell (SM100+) on both worker GPUs (dev {dev} is SM{major}x)"
            )
    fabric_capable = _probe_cuda_fabric_devices((0, 1))
    ctx = mp.get_context("spawn")
    ctx_to_gen, gen_to_ctx, result_q = ctx.Queue(), ctx.Queue(), ctx.Queue()
    procs = [
        ctx.Process(target=_two_proc_worker, args=(role, dev, ctx_to_gen, gen_to_ctx, result_q))
        for dev, role in enumerate(("ctx", "gen"))
    ]
    for proc in procs:
        proc.start()
    results: dict[str, Any] = {}
    try:
        deadline = time.monotonic() + 140.0
        while len(results) < len(procs):
            assert time.monotonic() < deadline, (
                f"2-process Fabric D2D test timed out; partial={results}, "
                f"exitcodes={[p.exitcode for p in procs]}"
            )
            try:
                role_key, payload = result_q.get(timeout=0.5)
                results[role_key] = payload
                continue
            except queue.Empty:
                pass
            for proc in procs:
                if proc.exitcode not in (None, 0):
                    # Give the sibling a brief moment to push any queued traceback before failing.
                    try:
                        role_key, payload = result_q.get(timeout=1.0)
                        results[role_key] = payload
                    except queue.Empty:
                        pass
                    pytest.fail(
                        f"worker process exited early with code {proc.exitcode}; results={results}"
                    )
        for proc in procs:
            rem = max(1.0, deadline - time.monotonic())
            proc.join(timeout=min(15.0, rem))
            assert proc.exitcode == 0, f"worker exitcode={proc.exitcode}, results={results}"
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5.0)
    assert results["ctx"][0] and results["gen"][0], results
    if not (results["ctx"][1] and results["gen"][1]):
        if fabric_capable:
            pytest.fail(f"Fabric D2D unexpectedly disabled on Fabric-capable GPU pair: {results}")
        pytest.skip(f"CU_MEM_HANDLE_TYPE_FABRIC unavailable in this environment: {results}")
    assert results["ctx"][2] is True and results["ctx"][3] >= 3 and results["ctx"][4] > 0
