# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit and 2-process GB300 tests for opt-in 0-SM PostXfer Fabric D2D KV transfer."""

from __future__ import annotations

import os
import struct
import time
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.multiprocessing as mp
from pydantic import ValidationError

from tensorrt_llm import DisaggregatedParams
from tensorrt_llm.bindings import DataType, SamplingConfig
from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping


@pytest.mark.cpu_only
def test_cache_transceiver_config_enable_fabric_d2d_default_off() -> None:
    """enable_fabric_d2d_transfer defaults to False, accepts bools, and stays Python-only."""
    assert CacheTransceiverConfig(backend="NIXL").enable_fabric_d2d_transfer is False
    enabled_cfg = CacheTransceiverConfig(backend="NIXL", enable_fabric_d2d_transfer=True)
    assert enabled_cfg.enable_fabric_d2d_transfer is True
    assert not any("fabric_d2d" in attr for attr in dir(enabled_cfg._to_pybind()))
    with pytest.raises(ValidationError):
        CacheTransceiverConfig(backend="NIXL", enable_fabric_d2d_transfer="not-a-bool")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        CacheTransceiverConfig(
            backend="NIXL", kv_cache_bounce_size_mb=64, enable_fabric_d2d_transfer=True
        )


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
def test_fabric_d2d_default_off_and_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify default-OFF invariance and automatic NIXL fallback on non-fabric or bad handles."""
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

    for sender_on, receiver_on, corrupt in (
        (False, False, False),
        (True, True, False),
        (True, False, True),
        (True, False, False),
    ):
        dst.zero_()
        torch.cuda.synchronize()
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
                desc += struct.pack("<Q", len(bad_pxf2)) + bad_pxf2
            sender.load_remote_agent(receiver.name, desc)
            assert not sender.peer_supports_fabric_d2d(receiver.name)
            if not sender_on:
                assert not sender.fabric_d2d_enabled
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
            if sender_on and sender.fabric_d2d_enabled:
                assert sender.fabric_d2d_fallback_count >= 1
                # sync_message and READ ops also fall back cleanly to standard NIXL.
                prev_fb = sender.fabric_d2d_fallback_count
                sync_req = TransferRequest(
                    TransferOp.WRITE,
                    MemoryDescs(MemoryType.VRAM, [(src.data_ptr(), 4096, 0)]),
                    MemoryDescs(MemoryType.VRAM, [(dst.data_ptr(), 4096, 0)]),
                    receiver.name,
                    "sync_ping",
                )
                sync_st = sender.submit_transfer_requests(sync_req)
                assert sync_st.wait(timeout_ms=30_000) and sync_st.release()
                assert sender.fabric_d2d_fallback_count == prev_fb + 1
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


def _iter_csa2_target(manager):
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


def _snapshot_pages(manager, req_id: int, prompt_len: int) -> dict[str, bytes]:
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


def _two_proc_worker(
    role: str, dev: int, ctx_to_gen: mp.Queue, gen_to_ctx: mp.Queue, result_q: mp.Queue
) -> None:
    os.environ.update(
        UCX_TLS="^ib,gdr_copy", TRTLLM_NIXL_NUM_THREADS="1", TRTLLM_V41_DECODER_BOUNDED_REPLAY="1"
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
        KVCacheLayerOwner,
        KVCacheLayerSpec,
        Role,
    )
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestType
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.runtime.kv_cache_manager_v2 import ReusePolicy
    from tensorrt_llm.tensorrt_llm_transfer_agent_binding import MemoryDescs, MemoryType

    manager = transceiver = None
    prompt_len = 256
    try:
        torch.cuda.set_device(dev)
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
        # isolation: VMM slabs stay fabric-exportable while non-VMM regions fall back to NIXL.
        from tensorrt_llm._torch.disaggregation.base.agent import RegMemoryDescs

        aux_vram = torch.zeros((4096,), dtype=torch.uint8, device=f"cuda:{dev}")
        aux_desc = RegMemoryDescs("VRAM", [(aux_vram.data_ptr(), 4096, dev, "aux_vram")])
        agent.register_memory(aux_desc)
        transceiver._transfer_worker._registered_mem.append(aux_desc)
        # Refresh cached AgentDesc so peer exchange genuinely exercises mixed VMM + non-VMM export.
        transceiver._transfer_worker._rank_info.transfer_engine_info = bytes(
            agent.get_local_agent_desc()
        )
        req_type = (
            LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY
            if role == "ctx"
            else LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY
        )

        def make_req(rid: int):
            return LlmRequest(
                rid, 1, list(range(prompt_len)), SamplingConfig(), False, llm_request_type=req_type
            )

        if role == "ctx":
            ctx_to_gen.put(transceiver._context_info_endpoint)
            gen_vram_base = 0
            gen_head_bytes = b""
            for rnd in range(2):
                disagg_id, req = 1000 + rnd, make_req(rnd)
                req.py_disaggregated_params = DisaggregatedParams(disagg_request_id=disagg_id)
                assert manager.prepare_context(req) and manager.resize_context(req, prompt_len)
                # Fill each allocated page with a distinct deterministic pattern to catch page-offset errors.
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
                deadline = time.monotonic() + 60
                while (
                    disagg_id
                    not in transceiver.check_context_transfer_status(
                        1, mark_complete=True
                    ).completed_request_ids
                ):
                    assert time.monotonic() < deadline, f"context transfer {disagg_id} timed out"
                ack = gen_to_ctx.get(timeout=60)
                assert ack[0] == f"verified_{rnd}"
                gen_vram_base, gen_head_bytes = ack[1], ack[2]
                manager.free_resources(req)
            peer = next(iter(transceiver._transfer_worker._sender._loaded_remote_agents))
            # Exercise get_local_agent_desc() (which enters ScopedCudaContext) while on another GPU.
            other_dev = 1 - dev
            torch.cuda.set_device(other_dev)
            assert len(agent.get_local_agent_desc()) > 0
            assert torch.cuda.current_device() == other_dev
            torch.cuda.set_device(dev)
            assert agent.check_remote_descs(
                peer, MemoryDescs(MemoryType.VRAM, [(gen_vram_base, 4096, 1)])
            )
            assert not agent.check_remote_descs(
                peer, MemoryDescs(MemoryType.VRAM, [(gen_vram_base, 4096, 99)])
            )
            assert not agent.check_remote_descs(
                peer, MemoryDescs(MemoryType.VRAM, [(0x1000, 4096, 1)])
            )
            was_peer_fabric = agent.peer_supports_fabric_d2d(peer)
            # On an actively Fabric-mapped peer, READ and sync_message writes must fall back to NIXL.
            from tensorrt_llm.tensorrt_llm_transfer_agent_binding import TransferOp, TransferRequest

            submits_before = agent.fabric_d2d_submit_count
            fallbacks_before = agent.fabric_d2d_fallback_count
            aux_vram.zero_()
            torch.cuda.synchronize()
            read_req = TransferRequest(
                TransferOp.READ,
                MemoryDescs(MemoryType.VRAM, [(aux_vram.data_ptr(), 4096, dev)]),
                MemoryDescs(MemoryType.VRAM, [(gen_vram_base, 4096, 1)]),
                peer,
                None,
            )
            read_st = agent.submit_transfer_requests(read_req)
            assert read_st.wait(timeout_ms=30_000) and read_st.release()
            torch.cuda.synchronize()
            assert aux_vram.cpu().numpy().tobytes() == gen_head_bytes
            sync_req = TransferRequest(
                TransferOp.WRITE,
                MemoryDescs(MemoryType.VRAM, [(aux_vram.data_ptr(), 4096, dev)]),
                MemoryDescs(MemoryType.VRAM, [(gen_vram_base, 4096, 1)]),
                peer,
                "sync_ping",
            )
            sync_st = agent.submit_transfer_requests(sync_req)
            assert sync_st.wait(timeout_ms=30_000) and sync_st.release()
            assert agent.fabric_d2d_submit_count == submits_before
            if agent.fabric_d2d_enabled:
                assert agent.fabric_d2d_fallback_count == fallbacks_before + 2
            agent.invalidate_remote_agent(peer)
            assert not agent.peer_supports_fabric_d2d(peer)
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
            endpoint = ctx_to_gen.get(timeout=60)
            for rnd in range(2):
                disagg_id, expected = ctx_to_gen.get(timeout=60)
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
                deadline = time.monotonic() + 60
                while (
                    disagg_id not in transceiver.check_gen_transfer_status(1).completed_request_ids
                ):
                    assert time.monotonic() < deadline, f"gen transfer {disagg_id} timed out"
                torch.cuda.synchronize()
                actual = _snapshot_pages(manager, 100 + rnd, prompt_len)
                assert actual == expected and any(k.startswith("d_") for k in actual)
                draft_buf = manager.get_buffers(manager.draft_layer_ids[0], kv_layout="HND")
                gen_head_bytes = (
                    draft_buf.view(torch.uint8).reshape(-1)[:4096].cpu().numpy().tobytes()
                )
                gen_to_ctx.put((f"verified_{rnd}", draft_buf.data_ptr(), gen_head_bytes))
                manager.free_resources(req)
            assert ctx_to_gen.get(timeout=60) == "done"
            result_q.put(("gen", (True, agent.fabric_d2d_enabled)))
    except BaseException as exc:
        result_q.put((role, (False, f"{type(exc).__name__}: {exc}")))
    finally:
        for obj in (transceiver, manager):
            if obj is not None:
                obj.shutdown()


@pytest.mark.no_xdist
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="requires >=2 CUDA GPUs"
)
@pytest.mark.timeout(180)
def test_fabric_d2d_two_process_csa2_with_dspark_private_kv() -> None:
    """2-process cross-GPU PostXfer Fabric D2D with CSA2 and unified DSpark PRIVATE draft KV."""
    major, minor = torch.cuda.get_device_capability(0)
    if major < 10:
        pytest.skip("CSA2 requires Blackwell (SM100+) GPUs")
    ctx = mp.get_context("spawn")
    ctx_to_gen, gen_to_ctx, result_q = ctx.Queue(), ctx.Queue(), ctx.Queue()
    procs = [
        ctx.Process(target=_two_proc_worker, args=(role, dev, ctx_to_gen, gen_to_ctx, result_q))
        for dev, role in enumerate(("ctx", "gen"))
    ]
    for proc in procs:
        proc.start()
    try:
        results = dict((result_q.get(timeout=150), result_q.get(timeout=150)))
        for proc in procs:
            proc.join(timeout=30)
            assert proc.exitcode == 0, f"worker exitcode={proc.exitcode}, results={results}"
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)
    assert results["ctx"][0] and results["gen"][0], results
    if not (results["ctx"][1] and results["gen"][1]):
        if (major, minor) >= (10, 3) and os.path.exists("/dev/nvidia-caps-imex-channels"):
            pytest.fail(f"Fabric D2D unexpectedly disabled on IMEX-capable SM103 host: {results}")
        pytest.skip(f"CU_MEM_HANDLE_TYPE_FABRIC unavailable in this environment: {results}")
    assert results["ctx"][2] is True and results["ctx"][3] >= 2 and results["ctx"][4] > 0
