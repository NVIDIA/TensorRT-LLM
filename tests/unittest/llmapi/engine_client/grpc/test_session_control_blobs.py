# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for trtllm.engine.v1 ControlClient, BlobClient, FrameDecoder, and SessionClient."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import importlib.util
import json
import math
import struct
import sys
from collections.abc import Awaitable, Callable
from http import HTTPStatus
from pathlib import Path
from types import ModuleType

import grpc
import pytest
from google.protobuf.message import Message as ProtoMessage
from grpc_health.v1 import health_pb2

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec
from tensorrt_llm.executor.grpc import EngineGrpcServer
from tensorrt_llm.executor.grpc.control_servicer import _convert_iteration_stat, _convert_kv_event
from tensorrt_llm.executor.grpc.native_server import is_native_available
from tensorrt_llm.llmapi.engine_client.grpc.blobs import (
    BlobClient,
    TensorData,
    choose_tensor_delivery,
    decode_tensor_raw,
    encode_tensor_raw,
)
from tensorrt_llm.llmapi.engine_client.grpc.control import (
    ControlClient,
    iteration_stats_proto_to_native,
    kv_event_batch_proto_to_native,
    kv_event_proto_to_native,
)
from tensorrt_llm.llmapi.engine_client.grpc.errors import EngineProtocolError, EngineRequestError
from tensorrt_llm.llmapi.engine_client.grpc.frame_decoder import DecodedRow, FrameDecoder
from tensorrt_llm.llmapi.engine_client.grpc.session import (
    RequestStream,
    SessionClient,
    SessionState,
)


def _load_local_conftest() -> ModuleType:
    name = "_trtllm_engine_grpc_client_conftest"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().with_name("conftest.py")
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_local_conftest = _load_local_conftest()
MockEngineGrpcServer = _local_conftest.MockEngineGrpcServer
MockTokenizer = _local_conftest.MockTokenizer
make_full_capabilities = _local_conftest.make_full_capabilities

# grpc.aio's CyGRPC poller thread (_poll_wrapper) outlives individual asyncio.run() loops.
pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


def _load_engine_server_conftest() -> ModuleType:
    """Load FakeLLM test doubles from tests/unittest/executor/grpc/conftest.py."""
    name = "_trtllm_executor_grpc_conftest"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[3] / "executor" / "grpc" / "conftest.py"
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ============================================================================
# 1. ControlClient: all 13 RPCs + P-1 health + Admin(get_memory_report)
# ============================================================================


def test_control_client_all_13_rpcs_p1_health_and_memory_report() -> None:
    async def _run() -> None:
        srv = MockEngineGrpcServer()
        srv.iter_stats.append(
            pb.stats_pb2.IterationStats(
                iter=10,
                timestamp_ns=123456,
                wall_time_unix_ms=1700000000000,
                iter_latency_ms=4.5,
                num_active_requests=2,
                num_queued_requests=1,
                kv=pb.stats_pb2.KvCacheStats(
                    max_num_blocks=1024,
                    free_num_blocks=900,
                    used_num_blocks=124,
                    tokens_per_block=32,
                    cache_hit_rate=0.75,
                ),
            )
        )
        srv.kv_events.append(
            pb.stats_pb2.KvEvent(
                event_id=1,
                window_size=4096,
                dp_rank=0,
                kind=pb.stats_pb2.KV_EVENT_KIND_STORED,
                stored=pb.stats_pb2.KvEventStored(
                    parent_hash=0,
                    blocks=[
                        pb.stats_pb2.KvStoredBlock(
                            block_hash=999,
                            tokens=[pb.stats_pb2.KvUniqueToken(token_id=10, token_extra_id=0)],
                            cache_level=0,
                            priority=35,
                            mm_keys=[
                                pb.stats_pb2.KvMmKey(hash=b"\xab" * 4, uuid="img-1", start_offset=0)
                            ],
                        )
                    ],
                ),
            )
        )
        endpoint = await srv.start()
        channel = grpc.aio.insecure_channel(endpoint)
        try:
            ctl = ControlClient(channel, timeout=5.0)

            # P-1 standard grpc.health.v1.Health ("" / liveness / readiness / inference)
            for svc_name in ("", "liveness", "readiness", "inference"):
                status = await ctl.grpc_health_check(svc_name)
                assert status == health_pb2.HealthCheckResponse.SERVING
            assert await ctl.is_grpc_ready() is True
            assert await ctl.is_grpc_live() is True

            # Verify NOT_SERVING mapping when DEAD
            srv.health_state = pb.control_pb2.HEALTH_STATE_DEAD
            assert await ctl.is_grpc_live() is False
            assert await ctl.is_grpc_ready() is False
            srv.health_state = pb.control_pb2.HEALTH_STATE_SERVING

            # CTL-01 GetInfo
            info = await ctl.get_info()
            assert info.capabilities.model.engine_name == "mock-engine"
            assert info.server.startup_metrics_ms["model_load_ms"] == pytest.approx(12.5)

            # CTL-02 Health
            h = await ctl.health(probe=True)
            assert h.state == pb.control_pb2.HEALTH_STATE_SERVING
            assert len(h.checks) == 2

            # CTL-03 GetLoad + P-2 sampled_at_unix_nanos
            load = await ctl.get_load()
            assert load.running_requests == 2
            assert load.HasField("sampled_at_unix_nanos") and load.sampled_at_unix_nanos > 0
            assert load.per_dp_rank[0].HasField("sampled_at_unix_nanos")

            # CTL-04 GetKvCapacity
            cap = await ctl.get_kv_capacity()
            assert cap.max_blocks == 1024 and cap.tokens_per_block == 32

            # CTL-05 GetIterationStats
            istats = await ctl.get_iteration_stats(since_iter=5, max_count=10)
            assert len(istats.stats) == 1
            native_stat = iteration_stats_proto_to_native(istats.stats[0])
            assert native_stat["iter"] == 10
            assert native_stat["kvCacheStats"]["usedNumBlocks"] == 124

            # CTL-06 SubscribeKvEvents & CTL-07 GetKvEvents
            sub_batches = [b async for b in ctl.subscribe_kv_events(from_event_id=0)]
            assert len(sub_batches) == 1
            native_evs = kv_event_batch_proto_to_native(sub_batches[0], default_hash_algo="sha256")
            assert native_evs[0]["data"]["type"] == "stored"
            assert native_evs[0]["data"]["blocks"][0]["mm_keys"][0]["uuid"] == "img-1"
            pulled = await ctl.get_kv_events(max_count=5)
            assert len(pulled.events) == 1

            # CTL-08 ReleaseHandoffs
            rel = await ctl.release_handoffs([("mock-ctx-inst-0", 12345)])
            assert rel.results[0].status == pb.control_pb2.RELEASE_HANDOFF_STATUS_RELEASED

            # CTL-09 GetTransceiverState
            tstate = await ctl.get_transceiver_state()
            assert tstate == b"mock-transceiver-state-v1"

            # CTL-10..12 LoraLoad / LoraList / LoraUnload
            loaded = await ctl.lora_load(10, "adapter10", "/tmp/lora10")
            assert loaded.adapter_id == 10
            listed = await ctl.lora_list()
            assert [a.adapter_id for a in listed] == [10]
            await ctl.lora_unload(10)
            assert await ctl.lora_list() == []

            # CTL-14 Admin (all 9 subcommands incl. GetMemoryReport inline + blob fallback)
            assert (
                await ctl.admin_start_profile(output_dir="/tmp/p", num_steps=2, activities=["cpu"])
            ).message == "ok:start_profile"
            assert (await ctl.admin_stop_profile()).message == "ok:stop_profile"
            assert (await ctl.admin_sleep(["kv_cache"])).message == "ok:sleep"
            assert (await ctl.admin_wakeup(["kv_cache"])).message == "ok:wakeup"
            assert (
                await ctl.admin_update_weights({"w": "h1"}, finalize=False)
            ).message == "ok:update_weights"
            assert (await ctl.admin_reset_prefix_cache()).message == "ok:reset_prefix_cache"
            assert (await ctl.admin_truncate_kv([([1, 2, 3], 1)])).message == "ok:truncate_kv"
            mem_status = await ctl.admin_get_memory_status()
            assert mem_status.state == pb.control_pb2.RUNTIME_MEMORY_STATE_RUNNING
            mem_report = await ctl.admin_get_memory_report()
            assert mem_report == ['{"rank":0,"allocated_bytes":1024}']
            assert len(srv.received_admin) == 9
        finally:
            await channel.close()
            await srv.stop()

    asyncio.run(_run())


# ============================================================================
# 2. BlobClient: INLINE / SHM / BLOB_FETCH / Bounds / Negotiated-delivery guards
# ============================================================================


def test_blob_client_inline_shm_remote_blob_fetch_and_security_guards() -> None:
    with pytest.raises(ValueError, match="negative dimension"):
        decode_tensor_raw(pb.common_pb2.DTYPE_F32, [-2, -3], b"\x00" * 24)

    async def _run() -> None:
        srv = MockEngineGrpcServer()
        endpoint = await srv.start()
        channel = grpc.aio.insecure_channel(endpoint)
        try:
            blobs = BlobClient(channel, session_id=101, chunk_bytes=16)

            # INLINE
            t_small = TensorData(
                pb.common_pb2.DTYPE_F32, (2, 2), struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
            )
            ref_inline, _ = await blobs.make_tensor_ref(
                t_small,
                supported_deliveries=[pb.common_pb2.TENSOR_DELIVERY_INLINE],
                max_inline_bytes=1024,
            )
            assert ref_inline.WhichOneof("location") == "inline_bytes"
            assert encode_tensor_raw(await blobs.read_tensor_ref(ref_inline)) == encode_tensor_raw(
                t_small
            )

            # SHM
            ref_shm, _ = await blobs.make_tensor_ref(
                t_small,
                supported_deliveries=[pb.common_pb2.TENSOR_DELIVERY_SHM],
                max_inline_bytes=4,
                prefer_shm=True,
            )
            assert ref_shm.WhichOneof("location") == "shm"
            assert encode_tensor_raw(
                await blobs.read_tensor_ref(ref_shm, unlink_shm=True)
            ) == encode_tensor_raw(t_small)

            # BLOB_FETCH (multi-chunk upload + range fetch + release)
            big_raw = struct.pack("<32f", *[float(i) for i in range(32)])
            t_big = TensorData(pb.common_pb2.DTYPE_F32, (8, 4), big_raw)
            ref_blob, _ = await blobs.make_tensor_ref(
                t_big,
                supported_deliveries=[
                    pb.common_pb2.TENSOR_DELIVERY_INLINE,
                    pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
                ],
                max_inline_bytes=16,
            )
            assert ref_blob.WhichOneof("location") == "blob"
            got_full = await blobs.read_tensor_ref(ref_blob)
            assert encode_tensor_raw(got_full) == encode_tensor_raw(t_big)

            # Incremental slice read (rows 2..4 -> 2*4*4 = 32 bytes at offset 32)
            got_slice = await blobs.read_tensor_ref(
                ref_blob, byte_offset=32, byte_length=32, shape_override=[2, 4]
            )
            assert encode_tensor_raw(got_slice) == (
                pb.common_pb2.DTYPE_F32,
                [2, 4],
                big_raw[32:64],
            )

            released = await blobs.release_blobs(blob_ids=[ref_blob.blob.blob_id])
            assert released == 1
            assert ref_blob.blob.blob_id not in srv.blobs

            # Reject unnegotiated SHM / CUDA_IPC delivery
            restricted_blobs = BlobClient(
                None,
                allowed_deliveries=[
                    pb.common_pb2.TENSOR_DELIVERY_INLINE,
                    pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
                ],
            )
            shm_loc = wire_codec.write_shm_bytes(b"abcd")
            try:
                with pytest.raises(EngineProtocolError, match="TENSOR_DELIVERY_SHM"):
                    await restricted_blobs.read_tensor_ref(
                        pb.common_pb2.TensorRef(
                            dtype=pb.common_pb2.DTYPE_U8, shape=[4], shm=shm_loc
                        )
                    )
                with pytest.raises(EngineProtocolError, match="TENSOR_DELIVERY_SHM"):
                    await restricted_blobs.read_payload_ref(shm=shm_loc)
            finally:
                wire_codec.unlink_shm(shm_loc)
            with pytest.raises(EngineProtocolError, match="TENSOR_DELIVERY_CUDA_IPC"):
                await restricted_blobs.read_tensor_ref(
                    pb.common_pb2.TensorRef(
                        dtype=pb.common_pb2.DTYPE_U8,
                        shape=[4],
                        cuda_ipc=pb.common_pb2.CudaIpcLocation(
                            mem_handle=b"\x01" * 64, offset=0, size=4
                        ),
                    )
                )

            # Enforce max_shm_bytes and slice bounds on SHM / CUDA_IPC
            bounded_blobs = BlobClient(channel, session_id=101, max_shm_bytes=16)
            big_shm = wire_codec.write_shm_bytes(b"x" * 32)
            small_shm = wire_codec.write_shm_bytes(b"01234567")
            try:
                with pytest.raises(ValueError, match="max_bytes"):
                    await bounded_blobs.read_tensor_ref(
                        pb.common_pb2.TensorRef(
                            dtype=pb.common_pb2.DTYPE_U8, shape=[32], shm=big_shm
                        )
                    )
                with pytest.raises(ValueError, match="max_bytes"):
                    await bounded_blobs.read_payload_ref(shm=big_shm)
                with pytest.raises(EngineProtocolError, match="exceeds location size"):
                    await bounded_blobs.read_tensor_ref(
                        pb.common_pb2.TensorRef(
                            dtype=pb.common_pb2.DTYPE_U8, shape=[8], shm=small_shm
                        ),
                        byte_offset=4,
                        byte_length=8,
                        shape_override=[8],
                    )
                with pytest.raises(EngineProtocolError, match="exceeds location size"):
                    await bounded_blobs.read_tensor_ref(
                        pb.common_pb2.TensorRef(
                            dtype=pb.common_pb2.DTYPE_U8,
                            shape=[8],
                            cuda_ipc=pb.common_pb2.CudaIpcLocation(
                                mem_handle=b"\x01" * 64, offset=0, size=8
                            ),
                        ),
                        byte_offset=4,
                        byte_length=8,
                        shape_override=[8],
                        allow_cuda_ipc=True,
                    )
            finally:
                wire_codec.unlink_shm(big_shm)
                wire_codec.unlink_shm(small_shm)
        finally:
            await channel.close()
            await srv.stop()

    asyncio.run(_run())


# ============================================================================
# 3. FrameDecoder: ROW_FLAG_HAS_LOGPROBS / HAS_CUM_LOGPROB / OMIT_FIRST_LOGPROB /
#    avg_decoded_tokens_per_iter / beam replace_from / fragments / payload_ref
# ============================================================================


def test_frame_decoder_row_flags_avg_decoded_beam_fragments_and_tensors() -> None:
    async def _run() -> None:
        srv = MockEngineGrpcServer()
        endpoint = await srv.start()
        channel = grpc.aio.insecure_channel(endpoint)
        try:
            blobs = BlobClient(channel, session_id=101)
            dec = FrameDecoder(blobs)

            # 1) Explicit ROW_FLAG_HAS_LOGPROBS, ROW_FLAG_HAS_CUM_LOGPROB, ROW_FLAG_OMIT_FIRST_LOGPROB,
            #    and avg_decoded_tokens_per_iter hot column.
            f_flags = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=100,
                        seq=0,
                        tokens=[10, 11],
                        row_flags=(
                            wire_codec.ROW_FLAG_FIRST_ROW
                            | wire_codec.ROW_FLAG_HAS_LOGPROBS
                            | wire_codec.ROW_FLAG_OMIT_FIRST_LOGPROB
                            | wire_codec.ROW_FLAG_HAS_CUM_LOGPROB
                        ),
                        cum_logprob=-0.75,
                        avg_decoded_tokens_per_iter=2.5,
                        lp_sampled=[float("nan"), -0.75],
                        lp_rank=[0, 2],
                        lp_topk=[[], [(11, -0.75)]],
                    ),
                    wire_codec.FrameRow(
                        handle=101,
                        seq=0,
                        tokens=[20],
                        row_flags=wire_codec.ROW_FLAG_FIRST_ROW,
                        cum_logprob=None,
                    ),
                ],
                frame_seq=1,
                iter_first=1,
            )
            r_flags = await dec.decode(f_flags)
            assert r_flags[0].has_logprobs is True
            assert r_flags[0].omit_first_logprob is True
            assert r_flags[0].has_cum_logprob is True
            assert r_flags[0].cum_logprob == pytest.approx(-0.75)
            assert r_flags[0].avg_decoded_tokens_per_iter == pytest.approx(2.5)
            # First slot stripped due to ROW_FLAG_OMIT_FIRST_LOGPROB
            assert r_flags[0].lp_sampled == pytest.approx([-0.75])
            assert r_flags[0].lp_rank == [2]
            assert r_flags[0].lp_topk == [[(11, pytest.approx(-0.75))]]

            # Row without ROW_FLAG_HAS_LOGPROBS / ROW_FLAG_HAS_CUM_LOGPROB ignores padding NaNs
            assert r_flags[1].has_logprobs is False
            assert r_flags[1].has_cum_logprob is False
            assert r_flags[1].lp_sampled is None
            assert r_flags[1].cum_logprob is None

            # Genuine NaN cum_logprob with ROW_FLAG_HAS_CUM_LOGPROB set is preserved
            f_nan = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=102,
                        seq=0,
                        tokens=[21],
                        row_flags=(
                            wire_codec.ROW_FLAG_FIRST_ROW
                            | wire_codec.ROW_FLAG_SEQ_FINAL
                            | wire_codec.ROW_FLAG_REQUEST_DONE
                            | wire_codec.ROW_FLAG_HAS_CUM_LOGPROB
                        ),
                        cum_logprob=float("nan"),
                    )
                ],
                frame_seq=2,
                iter_first=2,
            )
            r_nan = await dec.decode(f_nan)
            assert r_nan[0].has_cum_logprob is True
            assert r_nan[0].cum_logprob is not None and math.isnan(r_nan[0].cum_logprob)

            # 2) Beam search replace_from overwrite semantics
            f1 = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=1,
                        seq=0,
                        tokens=[10, 11, 12],
                        row_flags=(
                            wire_codec.ROW_FLAG_FIRST_ROW
                            | wire_codec.ROW_FLAG_HAS_LOGPROBS
                            | wire_codec.ROW_FLAG_HAS_CUM_LOGPROB
                        ),
                        replace_from=0,
                        cum_logprob=-1.2,
                        lp_sampled=[-0.4, -0.4, -0.4],
                    )
                ],
                frame_seq=3,
                iter_first=3,
            )
            r1 = await dec.decode(f1)
            assert r1[0].all_token_ids == [10, 11, 12]

            f2 = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=1,
                        seq=0,
                        tokens=[20, 21, 22],
                        finish=pb.common_pb2.FINISH_REASON_END_ID,
                        row_flags=(
                            wire_codec.ROW_FLAG_SEQ_FINAL
                            | wire_codec.ROW_FLAG_REQUEST_DONE
                            | wire_codec.ROW_FLAG_HAS_LOGPROBS
                            | wire_codec.ROW_FLAG_HAS_CUM_LOGPROB
                        ),
                        replace_from=1,
                        cum_logprob=-0.9,
                        lp_sampled=[-0.2, -0.2, -0.1],
                    )
                ],
                frame_seq=4,
                iter_first=4,
            )
            r2 = await dec.decode(f2)
            assert r2[0].all_token_ids == [10, 20, 21, 22]
            assert r2[0].cum_logprob == pytest.approx(-0.9)

            # 3) Fragmented PromptLogprobs (has_more=True -> False) + fragmented TimeBreakdown
            #    + streaming append-only RowExtra.tensors[]
            plp_part1 = pb.output_pb2.PromptLogprobs(
                start=0,
                count=2,
                ids=struct.pack("<2i", 10, 11),
                sampled=struct.pack("<2f", -0.5, -0.6),
                has_more=True,
            )
            plp_part2 = pb.output_pb2.PromptLogprobs(
                start=2,
                count=1,
                ids=struct.pack("<1i", 12),
                sampled=struct.pack("<1f", -0.7),
                has_more=False,
            )
            tb_part1 = pb.output_pb2.TimeBreakdown(
                steps=[pb.output_pb2.StepTiming(iter=1, token_us=100)],
                steps_offset=0,
                has_more=True,
            )
            tb_part2 = pb.output_pb2.TimeBreakdown(
                steps=[pb.output_pb2.StepTiming(iter=2, token_us=200)],
                ctx_gpu_forward_ms=1.5,
                steps_offset=1,
                has_more=False,
            )

            gen_raw = struct.pack("<6f", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
            blob_loc = await blobs.upload_blob(gen_raw)
            fa = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=2,
                        seq=0,
                        tokens=[10],
                        row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
                        extra=pb.output_pb2.RowExtra(
                            prompt_info=pb.output_pb2.PromptInfo(
                                engine_request_id=200,
                                prompt_len=3,
                                max_tokens=10,
                                prompt_logprobs=plp_part1,
                            ),
                            final_info=pb.output_pb2.FinalInfo(time_breakdown=tb_part1),
                            tensors=[
                                pb.output_pb2.OutputTensor(
                                    kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                    token_range=pb.common_pb2.TokenRange(begin=0, end=1),
                                    ref=pb.common_pb2.TensorRef(
                                        dtype=pb.common_pb2.DTYPE_F32,
                                        shape=[1, 3],
                                        blob=pb.common_pb2.BlobLocation(
                                            blob_id=blob_loc.blob_id, size=12
                                        ),
                                    ),
                                )
                            ],
                        ),
                    )
                ],
                frame_seq=5,
                iter_first=5,
            )
            ra = await dec.decode(fa)
            assert ra[0].prompt_logprobs is None
            assert ra[0].time_breakdown is None
            assert len(ra[0].tensors) == 1
            assert encode_tensor_raw(ra[0].tensors[0][4]) == (
                pb.common_pb2.DTYPE_F32,
                [1, 3],
                gen_raw[:12],
            )

            fb = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=2,
                        seq=0,
                        tokens=[11],
                        finish=pb.common_pb2.FINISH_REASON_END_ID,
                        row_flags=(
                            wire_codec.ROW_FLAG_SEQ_FINAL
                            | wire_codec.ROW_FLAG_REQUEST_DONE
                            | wire_codec.ROW_FLAG_HAS_EXTRA
                        ),
                        extra=pb.output_pb2.RowExtra(
                            prompt_info=pb.output_pb2.PromptInfo(prompt_logprobs=plp_part2),
                            final_info=pb.output_pb2.FinalInfo(time_breakdown=tb_part2),
                            tensors=[
                                pb.output_pb2.OutputTensor(
                                    kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                    token_range=pb.common_pb2.TokenRange(begin=1, end=2),
                                )
                            ],
                        ),
                    )
                ],
                frame_seq=6,
                iter_first=6,
            )
            rb = await dec.decode(fb)
            assert rb[0].prompt_logprobs is not None
            assert rb[0].prompt_logprobs.ids == [10, 11, 12]
            assert rb[0].time_breakdown is not None
            assert [s.iter for s in rb[0].time_breakdown.steps] == [1, 2]
            assert rb[0].time_breakdown.ctx_gpu_forward_ms == pytest.approx(1.5)
            assert encode_tensor_raw(rb[0].tensors[0][4]) == (
                pb.common_pb2.DTYPE_F32,
                [1, 3],
                gen_raw[12:24],
            )

            # 4) PromptLogprobs via Blob payload_ref preserving outer has_more=True
            inner_part1 = pb.output_pb2.PromptLogprobs(
                start=0,
                count=2,
                ids=struct.pack("<2i", 20, 21),
                sampled=struct.pack("<2f", -0.1, -0.2),
                has_more=False,
            )
            blob_part1 = await blobs.upload_blob(inner_part1.SerializeToString())
            fc1 = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=7,
                        seq=0,
                        tokens=[10],
                        row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
                        extra=pb.output_pb2.RowExtra(
                            prompt_info=pb.output_pb2.PromptInfo(
                                prompt_logprobs=pb.output_pb2.PromptLogprobs(
                                    start=0,
                                    count=2,
                                    blob=blob_part1,
                                    has_more=True,
                                )
                            )
                        ),
                    )
                ],
                frame_seq=7,
                iter_first=7,
            )
            rc1 = await dec.decode(fc1)
            assert rc1[0].prompt_logprobs is None

            fc2 = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=7,
                        seq=0,
                        tokens=[2],
                        finish=pb.common_pb2.FINISH_REASON_END_ID,
                        row_flags=(
                            wire_codec.ROW_FLAG_SEQ_FINAL
                            | wire_codec.ROW_FLAG_REQUEST_DONE
                            | wire_codec.ROW_FLAG_HAS_EXTRA
                        ),
                        extra=pb.output_pb2.RowExtra(
                            prompt_info=pb.output_pb2.PromptInfo(
                                prompt_logprobs=pb.output_pb2.PromptLogprobs(
                                    start=2,
                                    count=1,
                                    ids=struct.pack("<1i", 22),
                                    sampled=struct.pack("<1f", -0.3),
                                    has_more=False,
                                )
                            )
                        ),
                    )
                ],
                frame_seq=8,
                iter_first=8,
            )
            rc2 = await dec.decode(fc2)
            assert rc2[0].prompt_logprobs is not None
            assert rc2[0].prompt_logprobs.ids == [20, 21, 22]
        finally:
            await channel.close()
            await srv.stop()

    asyncio.run(_run())


# ============================================================================
# 4. SessionClient: same-turn batching, O1 Ack, Progress, CancelBatch,
#    Notices, Disconnect synthesis, Blob release, Oversize & Close guards
# ============================================================================


def test_session_client_batching_o1_ack_progress_cancel_and_notices() -> None:
    async def _run() -> None:
        srv = MockEngineGrpcServer()
        srv.reject_handles[2] = pb.common_pb2.ErrorInfo(
            code=pb.common_pb2.ERROR_CODE_OVERLOADED,
            retry_scope=pb.common_pb2.RETRY_SCOPE_SAME_REQUEST,
            field="sampling.num_sequences",
            message="queue full",
        )
        endpoint = await srv.start()
        channel = grpc.aio.insecure_channel(endpoint)
        try:
            notices_seen: list[ProtoMessage] = []
            lora_deltas: list[ProtoMessage] = []
            iter_stats_seen: list[ProtoMessage] = []

            sess = SessionClient(
                channel,
                endpoint=endpoint,
                want_iteration_stats=True,
                on_notice=notices_seen.append,
                on_lora_set_changed=lora_deltas.append,
                on_iteration_stats=iter_stats_seen.append,
            )
            st = await sess.open()
            assert st.session_id >= 100
            assert st.version_major == pb.PROTOCOL_MAJOR

            # Submit 3 requests in the same event-loop turn -> coalesced into ONE SubmitBatch
            s1 = sess.submit(
                pb.request_pb2.Request(
                    handle=1,
                    prompt_tokens=[10],
                    streaming=True,
                    stop=pb.request_pb2.StopParams(end_id=2),
                )
            )
            s2 = sess.submit(
                pb.request_pb2.Request(
                    handle=2,
                    prompt_tokens=[10],
                    streaming=True,
                    stop=pb.request_pb2.StopParams(end_id=2),
                )
            )
            s3 = sess.submit(
                pb.request_pb2.Request(
                    handle=3,
                    prompt_tokens=[10],
                    streaming=False,
                    stop=pb.request_pb2.StopParams(end_id=2),
                )
            )

            with pytest.raises(EngineRequestError) as exc_info:
                await s2.wait_accepted()
            assert exc_info.value.code == pb.common_pb2.ERROR_CODE_OVERLOADED
            assert exc_info.value.http_status == HTTPStatus.SERVICE_UNAVAILABLE
            assert exc_info.value.retry_scope == pb.common_pb2.RETRY_SCOPE_SAME_REQUEST
            assert exc_info.value.field == "sampling.num_sequences"

            rows1 = [row async for row in s1]
            rows3 = [row async for row in s3]
            assert rows1[-1].all_token_ids == [10, 11, 12, 2]
            assert rows3[-1].all_token_ids == [10, 11, 12, 2]
            assert len(srv.received_batches) == 1
            assert [r.handle for r in srv.received_batches[0].requests] == [1, 2, 3]

            # Progress feedback arrives via frame count or timer fallback
            await asyncio.sleep(0.25)
            assert srv.received_progress
            assert max(srv.received_progress) >= sess.consumed_frame_seq

            # CancelBatch on a slow streaming request
            async def slow_handler(req, ack, send_msg, _frame_seq_ref):
                if ack is not None:
                    await send_msg(pb.session_pb2.ServerMessage(submit_ack=ack))
                await asyncio.sleep(5.0)

            srv.custom_request_handler = slow_handler
            s4 = sess.submit(
                pb.request_pb2.Request(
                    handle=4,
                    prompt_tokens=[10],
                    streaming=True,
                    stop=pb.request_pb2.StopParams(end_id=2),
                )
            )
            await s4.wait_accepted()
            s4.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
            rows4 = [row async for row in s4]
            assert rows4[-1].finish == pb.common_pb2.FINISH_REASON_CANCELLED
            assert len(srv.received_cancels) == 1

            # Notices: LoraSetChanged, IterationStats, CAPABILITIES_CHANGED, DRAINING -> reconnect
            async def notice_handler(req, ack, send_msg, frame_seq_ref):
                if ack is not None:
                    await send_msg(pb.session_pb2.ServerMessage(submit_ack=ack))
                await send_msg(
                    pb.session_pb2.ServerMessage(
                        lora_set_changed=pb.common_pb2.LoraSetChanged(
                            added=[
                                pb.common_pb2.LoraAdapterInfo(
                                    adapter_id=55, name="dyn_lora", path="/tmp/dyn"
                                )
                            ]
                        )
                    )
                )
                await send_msg(
                    pb.session_pb2.ServerMessage(
                        iteration_stats=pb.stats_pb2.IterationStats(iter=77, num_active_requests=1)
                    )
                )
                new_caps = make_full_capabilities(max_num_sequences=2)
                await send_msg(
                    pb.session_pb2.ServerMessage(
                        notice=pb.session_pb2.SessionNotice(
                            kind=pb.session_pb2.SESSION_NOTICE_KIND_CAPABILITIES_CHANGED,
                            capabilities=new_caps,
                            message="updated",
                        )
                    )
                )
                await send_msg(
                    pb.session_pb2.ServerMessage(
                        notice=pb.session_pb2.SessionNotice(
                            kind=pb.session_pb2.SESSION_NOTICE_KIND_DRAINING,
                            message="shutting down",
                        )
                    )
                )
                frame_seq_ref[0] += 1
                row = wire_codec.FrameRow(
                    handle=req.handle,
                    seq=0,
                    tokens=[10, 2],
                    finish=pb.common_pb2.FINISH_REASON_END_ID,
                    row_flags=(
                        wire_codec.ROW_FLAG_FIRST_ROW
                        | wire_codec.ROW_FLAG_SEQ_FINAL
                        | wire_codec.ROW_FLAG_REQUEST_DONE
                    ),
                )
                await send_msg(
                    pb.session_pb2.ServerMessage(
                        frame=wire_codec.encode_frame(
                            [row], frame_seq=frame_seq_ref[0], iter_first=1
                        )
                    )
                )

            srv.custom_request_handler = notice_handler
            s5 = sess.submit(
                pb.request_pb2.Request(
                    handle=5, prompt_tokens=[10], stop=pb.request_pb2.StopParams(end_id=2)
                )
            )
            rows5 = [r async for r in s5]
            assert rows5[-1].all_token_ids == [10, 2]
            assert len(lora_deltas) == 1
            assert len(iter_stats_seen) == 1 and iter_stats_seen[0].iter == 77
            assert sess.draining is True
            assert sess.capabilities.capabilities.sampling.max_num_sequences == 2
            assert len(notices_seen) == 2

            with pytest.raises(EngineRequestError) as drain_exc:
                sess.submit(
                    pb.request_pb2.Request(
                        handle=6, prompt_tokens=[10], stop=pb.request_pb2.StopParams(end_id=2)
                    )
                )
            assert drain_exc.value.code == pb.common_pb2.ERROR_CODE_DRAINING
            assert drain_exc.value.http_status == HTTPStatus.SERVICE_UNAVAILABLE

            srv.custom_request_handler = None
            st2 = await sess.reconnect()
            assert st2.session_id > st.session_id
            assert sess.draining is False
            await sess.close()
        finally:
            await channel.close()
            await srv.stop()

    asyncio.run(_run())


def test_session_disconnect_batch_splitting_blob_release_and_oversize_guard() -> None:
    async def _run() -> None:
        # 1) Disconnect synthesizes SLOW_CONSUMER + RETRY_SCOPE_FROM_PREFILL for GENERATION_ONLY
        srv_disc = MockEngineGrpcServer()
        srv_disc.disconnect_mode = "slow_consumer"
        ep_disc = await srv_disc.start()
        ch_disc = grpc.aio.insecure_channel(ep_disc)
        try:
            sess = SessionClient(ch_disc, endpoint=ep_disc)
            await sess.open()
            kv = pb.disagg_pb2.KvHandoff(
                disagg_request_id=555,
                schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                first_gen_tokens=[10],
            )
            req = pb.request_pb2.Request(
                handle=10,
                prompt_tokens=[10],
                phase=pb.common_pb2.PHASE_GENERATION_ONLY,
                stop=pb.request_pb2.StopParams(end_id=2),
                disagg=pb.request_pb2.DisaggParams(
                    request_id=555,
                    schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                    handoff=wire_codec.sign_handoff(kv),
                ),
            )
            stream = sess.submit(req)
            with pytest.raises(EngineRequestError) as exc_info:
                await stream.wait_accepted()
            assert exc_info.value.code == pb.common_pb2.ERROR_CODE_SLOW_CONSUMER
            assert exc_info.value.retry_scope == pb.common_pb2.RETRY_SCOPE_FROM_PREFILL
            assert exc_info.value.http_status == HTTPStatus.SERVICE_UNAVAILABLE
            await sess.close()
        finally:
            await ch_disc.close()
            await srv_disc.stop()

        # 2) SubmitBatch splitting by max_submit_batch + ReleaseBlobs on REQUEST_DONE
        limits = pb.session_pb2.SessionLimits(
            max_rows_per_frame=64,
            max_frame_bytes=4 << 20,
            max_inflight_requests=64,
            max_submit_batch=2,
            max_submit_bytes=4 << 20,
            max_request_bytes=1 << 20,
            progress_interval_frames=16,
            progress_interval_ms=200,
        )
        srv = MockEngineGrpcServer(limits=limits)
        ep = await srv.start()
        ch = grpc.aio.insecure_channel(ep)
        try:
            sess = SessionClient(ch, endpoint=ep)
            await sess.open()
            streams = [
                sess.submit(
                    pb.request_pb2.Request(
                        handle=i + 1,
                        prompt_tokens=[10],
                        stop=pb.request_pb2.StopParams(end_id=2),
                    )
                )
                for i in range(5)
            ]
            for s in streams:
                rows = [r async for r in s]
                assert rows[-1].finish == pb.common_pb2.FINISH_REASON_END_ID
            assert [len(b.requests) for b in srv.received_batches] == [2, 2, 1]

            # Remote output blob triggers fire-and-forget ReleaseBlobs on REQUEST_DONE
            blob_payload = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
            blob_id = srv._next_blob_id
            srv._next_blob_id += 1
            srv.blobs[blob_id] = blob_payload

            async def remote_blob_handler(req, ack, send_msg, frame_seq_ref):
                frame_seq_ref[0] += 1
                extra = pb.output_pb2.RowExtra(
                    tensors=[
                        pb.output_pb2.OutputTensor(
                            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                            token_range=pb.common_pb2.TokenRange(begin=0, end=1),
                            ref=pb.common_pb2.TensorRef(
                                dtype=pb.common_pb2.DTYPE_F32,
                                shape=[1, 4],
                                blob=pb.common_pb2.BlobLocation(
                                    blob_id=blob_id, size=len(blob_payload)
                                ),
                            ),
                        )
                    ]
                )
                row = wire_codec.FrameRow(
                    handle=req.handle,
                    seq=0,
                    tokens=[10],
                    finish=pb.common_pb2.FINISH_REASON_END_ID,
                    row_flags=(
                        wire_codec.ROW_FLAG_FIRST_ROW
                        | wire_codec.ROW_FLAG_SEQ_FINAL
                        | wire_codec.ROW_FLAG_REQUEST_DONE
                        | wire_codec.ROW_FLAG_HAS_EXTRA
                    ),
                    extra=extra,
                )
                acks = [ack] if ack is not None else []
                frame = wire_codec.encode_frame(
                    [row], frame_seq=frame_seq_ref[0], iter_first=1, acks=acks
                )
                await send_msg(pb.session_pb2.ServerMessage(frame=frame))

            srv.custom_request_handler = remote_blob_handler
            s_blob = sess.submit(
                pb.request_pb2.Request(
                    handle=42,
                    prompt_tokens=[1, 10],
                    streaming=True,
                    stop=pb.request_pb2.StopParams(end_id=2),
                )
            )
            rows_blob = [row async for row in s_blob]
            assert len(rows_blob) == 1 and rows_blob[0].is_request_done is True
            for _ in range(50):
                if srv.released_blobs_calls:
                    break
                await asyncio.sleep(0.01)
            assert len(srv.released_blobs_calls) == 1
            assert list(srv.released_blobs_calls[0].handles) == [42]
            assert srv.released_blobs_calls[0].session_id == sess.session_id
            await sess.close()
        finally:
            await ch.close()
            await srv.stop()

        # 3) Oversize request guard + close() flushes CancelBatch(all=True, SHUTDOWN) without racing
        class _DummyChannel:
            def stream_stream(self, *_a: object, **_kw: object) -> object:
                return lambda *_args, **_kwargs: None

            def unary_unary(self, *_a: object, **_kw: object) -> object:
                return lambda *_args, **_kwargs: None

            def unary_stream(self, *_a: object, **_kw: object) -> object:
                return lambda *_args, **_kwargs: None

            def stream_unary(self, *_a: object, **_kw: object) -> object:
                return lambda *_args, **_kwargs: None

        sc = SessionClient(_DummyChannel(), endpoint="127.0.0.1:0")  # type: ignore[arg-type]
        sc._connected = True
        sc._state = SessionState(
            session_id=1,
            version_major=1,
            version_minor=1,
            limits=pb.session_pb2.SessionLimits(max_submit_bytes=64, max_submit_batch=4),
            host_clock_ns=0,
        )
        big_req = pb.request_pb2.Request(
            handle=1, prompt_tokens=list(range(200)), stop=pb.request_pb2.StopParams(end_id=2)
        )
        with pytest.raises(ValueError, match="max_submit_bytes"):
            sc.submit(big_req, validate=False)
        assert sc.inflight_count == 0

        sc._flush_event = asyncio.Event()
        writes: list[ProtoMessage] = []
        entered_first_write = asyncio.Event()
        release_first_write = asyncio.Event()

        class _FakeCall:
            async def write(self, msg: ProtoMessage) -> None:
                writes.append(msg)
                if len(writes) == 1:
                    entered_first_write.set()
                    await release_first_write.wait()

            async def done_writing(self) -> None:
                return None

            def cancel(self) -> None:
                return None

        sc._call = _FakeCall()
        inflight_stream = RequestStream(sc, 2, pb.common_pb2.PHASE_AGGREGATED)
        sc._inflight[2] = inflight_stream
        sc._pending_cancels.append((1, pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED))
        sc._flush_event.set()
        sc._writer_task = asyncio.create_task(sc._writer_loop())
        await asyncio.wait_for(entered_first_write.wait(), timeout=2.0)

        close_task = asyncio.create_task(sc.close(cancel_inflight=True))
        await asyncio.sleep(0.02)
        release_first_write.set()
        await asyncio.wait_for(close_task, timeout=2.0)
        with pytest.raises(EngineRequestError):
            await inflight_stream.wait_accepted()

        cancel_batches = [
            m.cancel_batch for m in writes if m.WhichOneof("payload") == "cancel_batch"
        ]
        assert any(
            cb.all and cb.all_reason == pb.common_pb2.CANCEL_REASON_SHUTDOWN
            for cb in cancel_batches
        )

    asyncio.run(_run())


# ============================================================================
# 5. Real PR-1 EngineGrpcServer loopback (Python & C++ nanobind when available)
# ============================================================================


@pytest.mark.parametrize("server_impl", ["python", "cpp"])
def test_client_loopback_against_real_engine_grpc_server(server_impl: str) -> None:
    if server_impl == "cpp" and not is_native_available():
        pytest.skip("Native C++ engine_service extension not built in this environment")

    gconf = _load_engine_server_conftest()
    FakeLLM = gconf.FakeLLM
    FakeOutput = gconf.FakeOutput
    FakeRequestHandle = gconf.FakeRequestHandle
    FakeResult = gconf.FakeResult

    async def _run() -> None:
        llm = FakeLLM()

        def _handler(inputs: object, **_kwargs: object) -> object:
            assert isinstance(inputs, dict)
            prompt = list(inputs["prompt_token_ids"])
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=prompt,
                        outputs=[
                            FakeOutput(
                                index=0,
                                token_ids=[10],
                                cumulative_logprob=-0.25,
                                logprobs=[{10: -0.25}],
                            )
                        ],
                        iter=1,
                        decoding_iter=1,
                        avg_decoded_tokens_per_iter=1.0,
                    ),
                    FakeResult(
                        prompt_token_ids=prompt,
                        outputs=[
                            FakeOutput(
                                index=0,
                                token_ids=[10, 11, 2],
                                finish_reason="stop",
                                cumulative_logprob=-0.6,
                                logprobs=[{10: -0.25}, {11: -0.25}, {2: -0.1}],
                            )
                        ],
                        finished=True,
                        iter=2,
                        decoding_iter=2,
                        avg_decoded_tokens_per_iter=1.5,
                    ),
                ]
            )

        llm.custom_handler = _handler

        server = EngineGrpcServer(
            "127.0.0.1",
            0,
            llm,
            model="loopback-model",
            server_impl=server_impl,
            admin_capabilities={"memory_status": True, "memory_report": True},
            health_check_interval_s=0,
        )
        await server.start()
        channel = grpc.aio.insecure_channel(server.address)
        try:
            ctl = ControlClient(channel, timeout=5.0)
            assert await ctl.is_grpc_ready() is True
            info = await ctl.get_info()
            assert info.capabilities.model.name == "loopback-model"

            sess = SessionClient(channel, endpoint=server.address)
            st = await sess.open()
            assert st.session_id > 0

            req = pb.request_pb2.Request(
                handle=1,
                request_id="real-loopback-1",
                prompt_tokens=[1, 10],
                streaming=True,
                stop=pb.request_pb2.StopParams(end_id=2, max_tokens=8),
                output=pb.request_pb2.OutputOptions(
                    logprobs=1,
                    metrics=pb.request_pb2.MetricsRequest(decoding_stats=True),
                ),
            )
            stream = sess.submit(req)
            rows = [r async for r in stream]
            assert len(rows) >= 1
            assert rows[-1].all_token_ids == [10, 11, 2]
            assert rows[-1].finish == pb.common_pb2.FINISH_REASON_END_ID
            assert rows[-1].has_logprobs is True
            assert rows[-1].has_cum_logprob is True
            assert rows[-1].cum_logprob == pytest.approx(-0.6)
            assert rows[-1].avg_decoded_tokens_per_iter == pytest.approx(1.5)
            await sess.close()
        finally:
            await channel.close()
            await server.stop(grace=1.0)

    asyncio.run(_run())


# ============================================================================
# 6. Cluster-2 regression tests: O(1) handles, unknown-handle cleanup,
#    RequestStream unretrieved Future warning, iteration_stats native keys,
#    BlobClient streaming cap / EOF / short-read / gating / cleanup resilience,
#    FrameDecoder omit_first_logprob beam alignment & streaming SHM OutputTensor
# ============================================================================


def test_session_o1_handle_tracking_deferred_remote_blobs_and_unknown_handle_cleanup() -> None:
    async def _run() -> None:
        class _DummyChannel:
            def stream_stream(self, *_a: object, **_kw: object) -> object:
                return lambda *_args, **_kwargs: None

            def unary_unary(self, *_a: object, **_kw: object) -> object:
                return lambda *_args, **_kwargs: None

            def unary_stream(self, *_a: object, **_kw: object) -> object:
                return lambda *_args, **_kwargs: None

            def stream_unary(self, *_a: object, **_kw: object) -> object:
                return lambda *_args, **_kwargs: None

        sc = SessionClient(_DummyChannel(), endpoint="127.0.0.1:0")  # type: ignore[arg-type]
        sc._connected = True
        sc._state = SessionState(
            session_id=7,
            version_major=1,
            version_minor=1,
            limits=pb.session_pb2.SessionLimits(max_submit_bytes=64, max_submit_batch=4),
            host_clock_ns=0,
        )

        # 1) O(1) contiguous watermark for monotonic handles 1..1000
        for expected_h in range(1, 1001):
            h = sc.allocate_handle()
            assert h == expected_h
            sc._record_used_handle(h)
        assert sc._contiguous_used_max == 1000
        assert len(sc._used_handles_above) == 0
        assert sc._is_handle_used(500) is True
        assert sc._is_handle_used(1001) is False

        # 2) Out-of-order handle + release_allocated_handle compacts watermark
        h1001 = sc.allocate_handle()
        h1002 = sc.allocate_handle()
        assert (h1001, h1002) == (1001, 1002)
        sc._record_used_handle(h1002)
        assert sc._contiguous_used_max == 1000
        assert sc._used_handles_above == {1002}
        # Pre-submit failure retires h1001 -> compacts both 1001 and 1002 out of sparse set
        sc.release_allocated_handle(h1001)
        assert sc._contiguous_used_max == 1002
        assert len(sc._used_handles_above) == 0

        # Duplicate submit of retired/used handle rejected with DUPLICATE_HANDLE
        with pytest.raises(EngineRequestError) as dup_exc:
            sc.submit(
                pb.request_pb2.Request(
                    handle=1001,
                    prompt_tokens=[1],
                    stop=pb.request_pb2.StopParams(end_id=2),
                ),
                validate=False,
            )
        assert dup_exc.value.code == pb.common_pb2.ERROR_CODE_DUPLICATE_HANDLE

        # Auto-allocated handle retired and cleared on early submit() failure (max_submit_bytes)
        oversized = pb.request_pb2.Request(
            prompt_tokens=list(range(200)),
            stop=pb.request_pb2.StopParams(end_id=2),
        )
        with pytest.raises(ValueError, match="max_submit_bytes"):
            sc.submit(oversized, validate=False)
        assert not oversized.HasField("handle")
        assert sc._contiguous_used_max == 1003
        assert len(sc._used_handles_above) == 0

        # 3) Unknown / non-inflight handle rows must not leak FrameDecoder state or remote blobs
        unknown_extra = pb.output_pb2.RowExtra(
            tensors=[
                pb.output_pb2.OutputTensor(
                    kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                    token_range=pb.common_pb2.TokenRange(begin=0, end=1),
                    ref=pb.common_pb2.TensorRef(
                        dtype=pb.common_pb2.DTYPE_F32,
                        shape=[1, 2],
                        blob=pb.common_pb2.BlobLocation(blob_id=999, size=8),
                    ),
                )
            ]
        )
        unknown_frame = wire_codec.encode_frame(
            [
                wire_codec.FrameRow(
                    handle=9999,
                    seq=0,
                    tokens=[10, 11],
                    row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
                    extra=unknown_extra,
                )
            ],
            frame_seq=1,
            iter_first=1,
        )
        await sc._apply_frame(unknown_frame)
        assert sc._decoder.get_state(9999, 0) is None
        assert 9999 not in sc._handles_with_remote_blobs

        # Pre-existing stale decoder state for non-inflight handle is cleared when a row arrives
        sc._decoder._get_or_create_state(9998, 0).token_ids.append(42)
        stale_frame = wire_codec.encode_frame(
            [
                wire_codec.FrameRow(
                    handle=9998,
                    seq=0,
                    tokens=[12],
                    row_flags=wire_codec.ROW_FLAG_NONE,
                )
            ],
            frame_seq=2,
            iter_first=2,
        )
        await sc._apply_frame(stale_frame)
        assert sc._decoder.get_state(9998, 0) is None

        # 4) defer_remote_blob_release / release_deferred_remote_blobs pins remote release
        srv = MockEngineGrpcServer()
        ep = await srv.start()
        ch = grpc.aio.insecure_channel(ep)
        try:
            sess = SessionClient(ch, endpoint=ep)
            await sess.open()
            blob_payload = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
            blob_id = srv._next_blob_id
            srv._next_blob_id += 1
            srv.blobs[blob_id] = blob_payload

            async def remote_blob_handler(req, ack, send_msg, frame_seq_ref):
                frame_seq_ref[0] += 1
                extra = pb.output_pb2.RowExtra(
                    tensors=[
                        pb.output_pb2.OutputTensor(
                            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                            token_range=pb.common_pb2.TokenRange(begin=0, end=1),
                            ref=pb.common_pb2.TensorRef(
                                dtype=pb.common_pb2.DTYPE_F32,
                                shape=[1, 4],
                                blob=pb.common_pb2.BlobLocation(
                                    blob_id=blob_id, size=len(blob_payload)
                                ),
                            ),
                        )
                    ]
                )
                row = wire_codec.FrameRow(
                    handle=req.handle,
                    seq=0,
                    tokens=[10],
                    finish=pb.common_pb2.FINISH_REASON_END_ID,
                    row_flags=(
                        wire_codec.ROW_FLAG_FIRST_ROW
                        | wire_codec.ROW_FLAG_SEQ_FINAL
                        | wire_codec.ROW_FLAG_REQUEST_DONE
                        | wire_codec.ROW_FLAG_HAS_EXTRA
                    ),
                    extra=extra,
                )
                acks = [ack] if ack is not None else []
                await send_msg(
                    pb.session_pb2.ServerMessage(
                        frame=wire_codec.encode_frame(
                            [row], frame_seq=frame_seq_ref[0], iter_first=1, acks=acks
                        )
                    )
                )

            srv.custom_request_handler = remote_blob_handler
            pinned_h = sess.allocate_handle()
            sess.defer_remote_blob_release(pinned_h)
            stream = sess.submit(
                pb.request_pb2.Request(
                    handle=pinned_h,
                    prompt_tokens=[1, 10],
                    streaming=True,
                    stop=pb.request_pb2.StopParams(end_id=2),
                )
            )
            rows = [r async for r in stream]
            assert len(rows) == 1 and rows[0].is_request_done is True
            await asyncio.sleep(0.05)
            assert srv.released_blobs_calls == []

            sess.release_deferred_remote_blobs(pinned_h)
            for _ in range(50):
                if srv.released_blobs_calls:
                    break
                await asyncio.sleep(0.01)
            assert len(srv.released_blobs_calls) == 1
            assert list(srv.released_blobs_calls[0].handles) == [pinned_h]
            await sess.close()
        finally:
            await ch.close()
            await srv.stop()

    asyncio.run(_run())


def test_request_stream_rejected_no_unretrieved_future_warning_and_duplicate_guard() -> None:
    async def _run() -> None:
        loop = asyncio.get_running_loop()
        loop_errors: list[dict[str, object]] = []
        orig_handler = loop.get_exception_handler()
        loop.set_exception_handler(lambda _lp, ctx: loop_errors.append(dict(ctx)))
        try:

            class _DummySession:
                def cancel(self, _handle: int, *, reason: int = 0) -> None:
                    del reason

            dummy_sess = _DummySession()

            # 1) Rejected stream iterated without calling wait_accepted() must not trigger
            #    "Future exception was never retrieved", and duplicate _mark_rejected is a no-op.
            s_rej = RequestStream(dummy_sess, 1, pb.common_pb2.PHASE_AGGREGATED)  # type: ignore[arg-type]
            err1 = EngineRequestError(pb.common_pb2.ERROR_CODE_OVERLOADED, "first reject")
            err2 = EngineRequestError(pb.common_pb2.ERROR_CODE_INTERNAL, "duplicate reject")
            s_rej._mark_rejected(err1)
            s_rej._mark_rejected(err2)
            assert s_rej._accepted_future is None

            with pytest.raises(EngineRequestError, match="first reject"):
                await s_rej.__anext__()
            with pytest.raises(StopAsyncIteration):
                await s_rej.__anext__()

            # 2) Failed stream iterated without calling wait_accepted() also emits zero warnings.
            s_fail = RequestStream(dummy_sess, 2, pb.common_pb2.PHASE_AGGREGATED)  # type: ignore[arg-type]
            s_fail._fail(EngineRequestError(pb.common_pb2.ERROR_CODE_ENGINE_DEAD, "dead"))
            with pytest.raises(EngineRequestError, match="dead"):
                await s_fail.__anext__()

            # 3) wait_accepted() still works both before and after rejection, and after accept+fail.
            s_wait_after = RequestStream(dummy_sess, 3, pb.common_pb2.PHASE_AGGREGATED)  # type: ignore[arg-type]
            s_wait_after._mark_rejected(
                EngineRequestError(pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT, "bad arg")
            )
            with pytest.raises(EngineRequestError, match="bad arg"):
                await s_wait_after.wait_accepted()

            s_wait_before = RequestStream(dummy_sess, 4, pb.common_pb2.PHASE_AGGREGATED)  # type: ignore[arg-type]
            waiter = asyncio.create_task(s_wait_before.wait_accepted())
            await asyncio.sleep(0)
            s_wait_before._mark_rejected(
                EngineRequestError(pb.common_pb2.ERROR_CODE_DRAINING, "draining")
            )
            with pytest.raises(EngineRequestError, match="draining"):
                await waiter

            s_acc_then_fail = RequestStream(dummy_sess, 5, pb.common_pb2.PHASE_AGGREGATED)  # type: ignore[arg-type]
            s_acc_then_fail._mark_accepted()
            s_acc_then_fail._fail(
                EngineRequestError(pb.common_pb2.ERROR_CODE_ENGINE_DEAD, "later failure")
            )
            await s_acc_then_fail.wait_accepted()

            del s_rej, s_fail, s_wait_after, s_wait_before, s_acc_then_fail
            gc.collect()
            await asyncio.sleep(0)
            assert loop_errors == []
        finally:
            loop.set_exception_handler(orig_handler)

    asyncio.run(_run())


def test_iteration_stats_native_keys_and_memory_report_fallback_timeout() -> None:
    stat = pb.stats_pb2.IterationStats(
        iter=42,
        wall_time_unix_ms=1700000000000,
        iter_latency_ms=3.25,
        max_batch_size_static=64,
        max_batch_size_tuner_recommended=48,
        max_batch_size_runtime=32,
        max_num_tokens_static=8192,
        max_num_tokens_tuner_recommended=4096,
        max_num_tokens_runtime=2048,
        host_step_ms=1.2,
        prev_device_step_ms=2.3,
        gpu_forward_ms=1.9,
        scheduler_mode=pb.stats_pb2.SCHEDULER_MODE_OVERLAP,
        rank=2,
        request_stats=[
            pb.stats_pb2.RequestIterationStats(
                engine_request_id=101,
                stage=pb.stats_pb2.REQUEST_STAGE_QUEUED,
            ),
            pb.stats_pb2.RequestIterationStats(
                engine_request_id=102,
                stage=pb.stats_pb2.REQUEST_STAGE_ENCODER_IN_PROGRESS,
            ),
            pb.stats_pb2.RequestIterationStats(
                engine_request_id=103,
                stage=pb.stats_pb2.REQUEST_STAGE_CONTEXT_IN_PROGRESS,
            ),
            pb.stats_pb2.RequestIterationStats(
                engine_request_id=104,
                stage=pb.stats_pb2.REQUEST_STAGE_GENERATION_IN_PROGRESS,
            ),
            pb.stats_pb2.RequestIterationStats(
                engine_request_id=105,
                stage=pb.stats_pb2.REQUEST_STAGE_GENERATION_COMPLETE,
            ),
            pb.stats_pb2.RequestIterationStats(
                engine_request_id=106,
                stage=pb.stats_pb2.REQUEST_STAGE_UNSPECIFIED,
            ),
        ],
    )
    native = iteration_stats_proto_to_native(stat)
    assert native["maxBatchSizeRuntime"] == 32
    assert native["maxNumTokensRuntime"] == 2048
    assert native["hostStepTimeMS"] == pytest.approx(1.2)
    assert native["prevDeviceStepTimeMS"] == pytest.approx(2.3)
    assert native["gpuForwardTimeMS"] == pytest.approx(1.9)
    assert native["schedulerMode"] == "overlap"
    assert native["rank"] == 2
    assert native["attentionDpRank"] == 2
    for legacy_wrong_key in (
        "maxBatchSizeRuntimeEffective",
        "maxNumTokensRuntimeEffective",
        "hostStepMS",
        "prevDeviceStepMS",
        "gpuForwardMS",
    ):
        assert legacy_wrong_key not in native

    req_stats = native["requestStats"]
    assert isinstance(req_stats, list)
    assert [rs["stage"] for rs in req_stats] == [
        "QUEUED",
        "ENCODER_IN_PROGRESS",
        "CONTEXT_IN_PROGRESS",
        "GENERATION_IN_PROGRESS",
        "GENERATION_COMPLETE",
        "UNSPECIFIED",
    ]

    stat_non_overlap = pb.stats_pb2.IterationStats(
        iter=43,
        scheduler_mode=pb.stats_pb2.SCHEDULER_MODE_NON_OVERLAP,
    )
    native_non_overlap = iteration_stats_proto_to_native(stat_non_overlap)
    assert native_non_overlap["schedulerMode"] == "non_overlap"
    assert "attentionDpRank" not in native_non_overlap

    # A-36: admin_get_memory_report fallback BlobClient keeps 30s timeout when timeout=None
    async def _run_timeout_check() -> None:
        captured_fetch_timeouts: list[float | None] = []
        report_bytes = b'[{"rank":0,"used":123}]'

        class _FakeFetchCall:
            def __init__(self) -> None:
                self._sent = False

            def __aiter__(self) -> _FakeFetchCall:
                return self

            async def __anext__(self) -> ProtoMessage:
                if self._sent:
                    raise StopAsyncIteration
                self._sent = True
                return pb.control_pb2.BlobChunk(data=report_bytes, offset=0, eof=True)

            def cancel(self) -> None:
                return None

        class _FakeChannel:
            def unary_unary(self, method: str, **_kw: object) -> object:
                if method.endswith("/Admin"):

                    async def _admin(
                        _req: ProtoMessage, *, timeout: float | None = None
                    ) -> ProtoMessage:
                        del timeout
                        return pb.control_pb2.AdminResponse(
                            memory_report=pb.control_pb2.MemoryReportInfo(
                                blob_session_id=99,
                                blob=pb.common_pb2.BlobLocation(blob_id=7, size=len(report_bytes)),
                            )
                        )

                    return _admin

                async def _release(
                    _req: ProtoMessage, *, timeout: float | None = None
                ) -> ProtoMessage:
                    del timeout
                    return pb.control_pb2.ReleaseBlobsResponse(released_count=1)

                return _release

            def unary_stream(self, _method: str, **_kw: object) -> object:
                def _fetch(_req: ProtoMessage, *, timeout: float | None = None) -> _FakeFetchCall:
                    captured_fetch_timeouts.append(timeout)
                    return _FakeFetchCall()

                return _fetch

            def stream_unary(self, *_a: object, **_kw: object) -> object:
                return lambda *_args, **_kwargs: None

            def stream_stream(self, *_a: object, **_kw: object) -> object:
                return lambda *_args, **_kwargs: None

        ctl = ControlClient(_FakeChannel(), timeout=5.0)  # type: ignore[arg-type]
        reports = await ctl.admin_get_memory_report()
        assert reports == ['{"rank":0,"used":123}']
        assert captured_fetch_timeouts == [30.0]

        reports_explicit = await ctl.admin_get_memory_report(timeout=12.0)
        assert reports_explicit == ['{"rank":0,"used":123}']
        assert captured_fetch_timeouts == [30.0, 12.0]

    asyncio.run(_run_timeout_check())


def test_blob_client_fetch_cap_eof_short_read_gating_and_cleanup_resilience(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        class _ScriptedFetchCall:
            def __init__(self, chunks: list[ProtoMessage]) -> None:
                self._chunks = list(chunks)
                self._idx = 0
                self.cancelled = False
                self.yielded = 0

            def __aiter__(self) -> _ScriptedFetchCall:
                return self

            async def __anext__(self) -> ProtoMessage:
                if self._idx >= len(self._chunks):
                    raise StopAsyncIteration
                item = self._chunks[self._idx]
                self._idx += 1
                self.yielded += 1
                return item

            def cancel(self) -> None:
                self.cancelled = True

        active_call: list[_ScriptedFetchCall] = []

        class _FakeStub:
            def FetchBlob(
                self, _req: ProtoMessage, *, timeout: float | None = None
            ) -> _ScriptedFetchCall:
                del timeout
                return active_call[-1]

        bc = BlobClient(None, session_id=11, max_shm_bytes=12)
        bc._stub = _FakeStub()  # type: ignore[assignment]

        # 1) Streaming byte cap enforced INSIDE loop + call.cancel() called immediately
        call_overflow = _ScriptedFetchCall(
            [
                pb.control_pb2.BlobChunk(data=b"12345678", offset=0, eof=False),
                pb.control_pb2.BlobChunk(data=b"ABCDEFGH", offset=8, eof=False),
                pb.control_pb2.BlobChunk(data=b"ZZZZZZZZ", offset=16, eof=True),
            ]
        )
        active_call.append(call_overflow)
        with pytest.raises(EngineProtocolError, match="exceeds limit"):
            await bc.fetch_blob(1, offset=0, length=0)
        assert call_overflow.cancelled is True
        assert call_overflow.yielded == 2

        # 2) Requested length exceeding max_bytes rejected fail-fast
        with pytest.raises(EngineProtocolError, match="exceeds max_bytes"):
            await bc.fetch_blob(1, offset=0, length=64)

        # 3) Explicit max_bytes kwarg overrides default cap for large blobs
        call_override = _ScriptedFetchCall(
            [
                pb.control_pb2.BlobChunk(data=b"a" * 10, offset=0, eof=False),
                pb.control_pb2.BlobChunk(data=b"b" * 10, offset=10, eof=True),
            ]
        )
        active_call.append(call_override)
        got_override = await bc.fetch_blob(1, offset=0, length=20, max_bytes=32)
        assert got_override == (b"a" * 10) + (b"b" * 10)

        # 4) Missing eof=True raises EngineProtocolError
        call_no_eof = _ScriptedFetchCall(
            [pb.control_pb2.BlobChunk(data=b"1234", offset=0, eof=False)]
        )
        active_call.append(call_no_eof)
        with pytest.raises(EngineProtocolError, match="before eof=True"):
            await bc.fetch_blob(2, offset=0, length=4)

        # 5) Short read (len(raw) < requested length even with eof=True) raises EngineProtocolError
        call_short = _ScriptedFetchCall([pb.control_pb2.BlobChunk(data=b"12", offset=0, eof=True)])
        active_call.append(call_short)
        with pytest.raises(EngineProtocolError, match="returned 2 bytes != requested 4"):
            await bc.fetch_blob(3, offset=0, length=4)

        # 6) BLOB_FETCH gating in read_tensor_ref & read_payload_ref
        inline_only_bc = BlobClient(
            None,
            session_id=11,
            allowed_deliveries=[pb.common_pb2.TENSOR_DELIVERY_INLINE],
        )
        inline_only_bc._stub = _FakeStub()  # type: ignore[assignment]
        blob_loc = pb.common_pb2.BlobLocation(blob_id=9, size=4)
        with pytest.raises(EngineProtocolError, match="TENSOR_DELIVERY_BLOB_FETCH"):
            await inline_only_bc.read_tensor_ref(
                pb.common_pb2.TensorRef(dtype=pb.common_pb2.DTYPE_U8, shape=[4], blob=blob_loc)
            )
        with pytest.raises(EngineProtocolError, match="TENSOR_DELIVERY_BLOB_FETCH"):
            await inline_only_bc.read_payload_ref(blob=blob_loc)

        # 7) FrameDecoder(blob_client=None) defaults fallback BlobClient to INLINE-only (rejects SHM)
        shm_loc = wire_codec.write_shm_bytes(b"abcd")
        try:
            dec_no_bc = FrameDecoder(blob_client=None)
            shm_frame = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=1,
                        seq=0,
                        tokens=[10],
                        row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
                        extra=pb.output_pb2.RowExtra(
                            final_info=pb.output_pb2.FinalInfo(
                                tensors=[
                                    pb.output_pb2.OutputTensor(
                                        kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                        ref=pb.common_pb2.TensorRef(
                                            dtype=pb.common_pb2.DTYPE_U8,
                                            shape=[4],
                                            shm=shm_loc,
                                        ),
                                    )
                                ]
                            )
                        ),
                    )
                ],
                frame_seq=1,
                iter_first=1,
            )
            with pytest.raises(EngineProtocolError, match="TENSOR_DELIVERY_SHM"):
                await dec_no_bc.decode(shm_frame)
        finally:
            wire_codec.unlink_shm(shm_loc)

        # 8) cleanup_handle_shm & cleanup_shm isolate per-segment OSError so remaining segments unlink
        loc_a = wire_codec.write_shm_bytes(b"aaaa")
        loc_b = wire_codec.write_shm_bytes(b"bbbb")
        loc_c = wire_codec.write_shm_bytes(b"cccc")
        loc_d = wire_codec.write_shm_bytes(b"dddd")
        path_a = wire_codec._shm_path_for_name(loc_a.name)
        path_b = wire_codec._shm_path_for_name(loc_b.name)
        path_c = wire_codec._shm_path_for_name(loc_c.name)
        path_d = wire_codec._shm_path_for_name(loc_d.name)
        orig_unlink = wire_codec.unlink_shm

        def _flaky_unlink(loc: ProtoMessage) -> None:
            if loc.name in (loc_a.name, loc_c.name):
                raise OSError(f"simulated unlink failure for {loc.name}")
            orig_unlink(loc)

        bc_clean = BlobClient(None)
        bc_clean.register_owned_shm(loc_a, handle=5)
        bc_clean.register_owned_shm(loc_b, handle=5)
        bc_clean.register_owned_shm(loc_c, handle=0)
        bc_clean.register_owned_shm(loc_d, handle=0)
        try:
            monkeypatch.setattr(wire_codec, "unlink_shm", _flaky_unlink)
            bc_clean.cleanup_handle_shm(5)
            assert not path_b.exists()
            bc_clean.cleanup_shm()
            assert not path_d.exists()
        finally:
            monkeypatch.setattr(wire_codec, "unlink_shm", orig_unlink)
            for loc in (loc_a, loc_b, loc_c, loc_d):
                orig_unlink(loc)
            assert not path_a.exists() and not path_c.exists()

    asyncio.run(_run())


def test_frame_decoder_omit_first_logprob_beam_alignment_and_streaming_shm_tensors() -> None:
    async def _run() -> None:
        blobs = BlobClient(
            None,
            allowed_deliveries=[
                pb.common_pb2.TENSOR_DELIVERY_INLINE,
                pb.common_pb2.TENSOR_DELIVERY_SHM,
            ],
        )
        dec = FrameDecoder(blobs)

        # 1) ROW_FLAG_OMIT_FIRST_LOGPROB alignment preserved across beam replace_from
        f1 = wire_codec.encode_frame(
            [
                wire_codec.FrameRow(
                    handle=50,
                    seq=0,
                    tokens=[10, 11, 12],
                    replace_from=0,
                    row_flags=(
                        wire_codec.ROW_FLAG_FIRST_ROW
                        | wire_codec.ROW_FLAG_HAS_LOGPROBS
                        | wire_codec.ROW_FLAG_OMIT_FIRST_LOGPROB
                    ),
                    lp_sampled=[float("nan"), -0.4, -0.5],
                    lp_rank=[0, 2, 3],
                    lp_topk=[[], [(11, -0.4)], [(12, -0.5)]],
                )
            ],
            frame_seq=1,
            iter_first=1,
        )
        r1 = await dec.decode(f1)
        assert r1[0].omit_first_logprob is True
        assert r1[0].lp_sampled == pytest.approx([-0.4, -0.5])
        st = dec.get_state(50, 0)
        assert st is not None
        assert st.token_ids == [10, 11, 12]
        assert len(st.lp_sampled) == len(st.token_ids) == 3
        assert st.lp_sampled[0] is None
        assert st.lp_sampled[1:] == pytest.approx([-0.4, -0.5])
        assert st.lp_rank == [None, 2, 3]
        assert st.lp_topk[0] is None

        f2 = wire_codec.encode_frame(
            [
                wire_codec.FrameRow(
                    handle=50,
                    seq=0,
                    tokens=[20, 21, 22],
                    replace_from=1,
                    row_flags=wire_codec.ROW_FLAG_HAS_LOGPROBS,
                    lp_sampled=[-0.1, -0.2, -0.3],
                    lp_rank=[1, 1, 2],
                    lp_topk=[[(20, -0.1)], [(21, -0.2)], [(22, -0.3)]],
                )
            ],
            frame_seq=2,
            iter_first=2,
        )
        r2 = await dec.decode(f2)
        assert r2[0].omit_first_logprob is False
        assert r2[0].all_token_ids == [10, 20, 21, 22]
        st_after = dec.get_state(50, 0)
        assert st_after is not None
        assert st_after.token_ids == [10, 20, 21, 22]
        assert len(st_after.lp_sampled) == len(st_after.token_ids) == 4
        assert st_after.lp_sampled[0] is None
        assert st_after.lp_sampled[1:] == pytest.approx([-0.1, -0.2, -0.3])
        assert st_after.lp_rank == [None, 1, 1, 2]
        assert st_after.lp_topk[0] is None and len(st_after.lp_topk) == 4
        dec.clear_handle(50)

        # 2) Preallocated streaming SHM OutputTensor: sliced to [begin, end) on row 1,
        #    NOT prematurely unlinked on row 1 even with unlink_shm=True, unlinked on final row.
        gen_raw = struct.pack("<6f", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
        prealloc_loc = wire_codec.write_shm_bytes(gen_raw)
        prealloc_path = wire_codec._shm_path_for_name(prealloc_loc.name)
        try:
            fa = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=60,
                        seq=0,
                        tokens=[10],
                        row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
                        extra=pb.output_pb2.RowExtra(
                            tensors=[
                                pb.output_pb2.OutputTensor(
                                    kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                    token_range=pb.common_pb2.TokenRange(begin=0, end=1),
                                    ref=pb.common_pb2.TensorRef(
                                        dtype=pb.common_pb2.DTYPE_F32,
                                        shape=[2, 3],
                                        shm=prealloc_loc,
                                    ),
                                )
                            ]
                        ),
                    )
                ],
                frame_seq=3,
                iter_first=3,
            )
            ra = await dec.decode(fa, unlink_shm=True)
            assert prealloc_path.exists()
            assert encode_tensor_raw(ra[0].tensors[0][4]) == (
                pb.common_pb2.DTYPE_F32,
                [1, 3],
                gen_raw[:12],
            )

            fb = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=60,
                        seq=0,
                        tokens=[11],
                        finish=pb.common_pb2.FINISH_REASON_END_ID,
                        row_flags=(
                            wire_codec.ROW_FLAG_SEQ_FINAL
                            | wire_codec.ROW_FLAG_REQUEST_DONE
                            | wire_codec.ROW_FLAG_HAS_EXTRA
                        ),
                        extra=pb.output_pb2.RowExtra(
                            tensors=[
                                pb.output_pb2.OutputTensor(
                                    kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                    token_range=pb.common_pb2.TokenRange(begin=1, end=2),
                                )
                            ]
                        ),
                    )
                ],
                frame_seq=4,
                iter_first=4,
            )
            rb = await dec.decode(fb, unlink_shm=True)
            assert not prealloc_path.exists()
            assert encode_tensor_raw(rb[0].tensors[0][4]) == (
                pb.common_pb2.DTYPE_F32,
                [1, 3],
                gen_raw[12:24],
            )
        finally:
            wire_codec.unlink_shm(prealloc_loc)

        # 3) Growing streaming SHM OutputTensor: segment grows past initial base_ref.shm.size
        grow_loc = wire_codec.write_shm_bytes(gen_raw[:12])
        grow_path = wire_codec._shm_path_for_name(grow_loc.name)
        try:
            fg1 = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=61,
                        seq=0,
                        tokens=[10],
                        row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
                        extra=pb.output_pb2.RowExtra(
                            tensors=[
                                pb.output_pb2.OutputTensor(
                                    kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                    token_range=pb.common_pb2.TokenRange(begin=0, end=1),
                                    ref=pb.common_pb2.TensorRef(
                                        dtype=pb.common_pb2.DTYPE_F32,
                                        shape=[1, 3],
                                        shm=grow_loc,
                                    ),
                                )
                            ]
                        ),
                    )
                ],
                frame_seq=5,
                iter_first=5,
            )
            rg1 = await dec.decode(fg1, unlink_shm=True)
            assert grow_path.exists()
            assert encode_tensor_raw(rg1[0].tensors[0][4]) == (
                pb.common_pb2.DTYPE_F32,
                [1, 3],
                gen_raw[:12],
            )

            # Server appends second step's slice to the shared SHM segment (size 12 -> 24)
            with open(grow_path, "ab") as f_shm:
                f_shm.write(gen_raw[12:24])

            fg2 = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=61,
                        seq=0,
                        tokens=[11],
                        finish=pb.common_pb2.FINISH_REASON_END_ID,
                        row_flags=(
                            wire_codec.ROW_FLAG_SEQ_FINAL
                            | wire_codec.ROW_FLAG_REQUEST_DONE
                            | wire_codec.ROW_FLAG_HAS_EXTRA
                        ),
                        extra=pb.output_pb2.RowExtra(
                            tensors=[
                                pb.output_pb2.OutputTensor(
                                    kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                    token_range=pb.common_pb2.TokenRange(begin=1, end=2),
                                )
                            ]
                        ),
                    )
                ],
                frame_seq=6,
                iter_first=6,
            )
            rg2 = await dec.decode(fg2, unlink_shm=True)
            assert not grow_path.exists()
            assert encode_tensor_raw(rg2[0].tensors[0][4]) == (
                pb.common_pb2.DTYPE_F32,
                [1, 3],
                gen_raw[12:24],
            )
        finally:
            wire_codec.unlink_shm(grow_loc)

        # 4) Inverted token_range (end < begin) raises EngineProtocolError instead of returning None
        inv_frame = wire_codec.encode_frame(
            [
                wire_codec.FrameRow(
                    handle=62,
                    seq=0,
                    tokens=[10],
                    row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
                    extra=pb.output_pb2.RowExtra(
                        tensors=[
                            pb.output_pb2.OutputTensor(
                                kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                token_range=pb.common_pb2.TokenRange(begin=3, end=1),
                                ref=pb.common_pb2.TensorRef(
                                    dtype=pb.common_pb2.DTYPE_F32,
                                    shape=[1, 3],
                                    inline_bytes=gen_raw[:12],
                                ),
                            )
                        ]
                    ),
                )
            ],
            frame_seq=7,
            iter_first=7,
        )
        with pytest.raises(EngineProtocolError, match="inverted token_range"):
            await dec.decode(inv_frame)

        # Also check inverted token_range on continuation row (has_ref=False)
        ok_first = wire_codec.encode_frame(
            [
                wire_codec.FrameRow(
                    handle=63,
                    seq=0,
                    tokens=[10],
                    row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
                    extra=pb.output_pb2.RowExtra(
                        tensors=[
                            pb.output_pb2.OutputTensor(
                                kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                token_range=pb.common_pb2.TokenRange(begin=0, end=1),
                                ref=pb.common_pb2.TensorRef(
                                    dtype=pb.common_pb2.DTYPE_F32,
                                    shape=[1, 3],
                                    inline_bytes=gen_raw[:12],
                                ),
                            )
                        ]
                    ),
                )
            ],
            frame_seq=8,
            iter_first=8,
        )
        await dec.decode(ok_first)
        inv_cont = wire_codec.encode_frame(
            [
                wire_codec.FrameRow(
                    handle=63,
                    seq=0,
                    tokens=[11],
                    row_flags=wire_codec.ROW_FLAG_HAS_EXTRA,
                    extra=pb.output_pb2.RowExtra(
                        tensors=[
                            pb.output_pb2.OutputTensor(
                                kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                token_range=pb.common_pb2.TokenRange(begin=2, end=1),
                            )
                        ]
                    ),
                )
            ],
            frame_seq=9,
            iter_first=9,
        )
        with pytest.raises(EngineProtocolError, match="inverted token_range"):
            await dec.decode(inv_cont)

    asyncio.run(_run())


# ============================================================================
# 7. SessionClient.reconnect(channel=...) BlobClient rebinding & facade
#    _on_session_reconnected + raw-bytes zero-roundtrip deserialization
# ============================================================================


def _assert_decoded_rows_equal(actual: list[DecodedRow], expected: list[DecodedRow]) -> None:
    """Compare two DecodedRow lists including resolved tensor payloads and NaN fields."""
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        assert got.frame_seq == want.frame_seq
        assert got.iter_first == want.iter_first
        assert got.iter_last == want.iter_last
        assert got.handle == want.handle
        assert got.seq == want.seq
        assert got.tokens == want.tokens
        assert got.replace_from == want.replace_from
        assert got.all_token_ids == want.all_token_ids
        assert got.finish == want.finish
        assert got.row_flags == want.row_flags
        assert got.stop_index == want.stop_index
        if got.cum_logprob is None or want.cum_logprob is None:
            assert got.cum_logprob is want.cum_logprob
        elif math.isnan(want.cum_logprob):
            assert math.isnan(got.cum_logprob)
        else:
            assert got.cum_logprob == pytest.approx(want.cum_logprob)
        assert got.decoding_iter == want.decoding_iter
        assert got.cached_tokens == want.cached_tokens
        if got.lp_sampled is None or want.lp_sampled is None:
            assert got.lp_sampled is want.lp_sampled
        else:
            assert got.lp_sampled == pytest.approx(want.lp_sampled)
        assert got.lp_rank == want.lp_rank
        assert got.lp_topk == want.lp_topk
        assert got.has_logprobs == want.has_logprobs
        assert got.omit_first_logprob == want.omit_first_logprob
        assert got.has_cum_logprob == want.has_cum_logprob
        if got.avg_decoded_tokens_per_iter is None or want.avg_decoded_tokens_per_iter is None:
            assert got.avg_decoded_tokens_per_iter is want.avg_decoded_tokens_per_iter
        else:
            assert got.avg_decoded_tokens_per_iter == pytest.approx(
                want.avg_decoded_tokens_per_iter
            )
        assert got.ctx_chunks == want.ctx_chunks
        assert got.prompt_info == want.prompt_info
        assert got.prompt_logprobs == want.prompt_logprobs
        assert got.final_info == want.final_info
        assert got.time_breakdown == want.time_breakdown
        assert got.step_metrics == want.step_metrics
        assert got.error == want.error
        assert got.handoff == want.handoff
        assert [(k, n, b, e, encode_tensor_raw(t)) for k, n, b, e, t in got.tensors] == [
            (k, n, b, e, encode_tensor_raw(t)) for k, n, b, e, t in want.tensors
        ]


def test_session_reconnect_rebinds_blob_client_and_invokes_on_session_reconnected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify reconnect(channel=...) rebinds BlobClient and health watcher invokes _on_session_reconnected."""
    from tensorrt_llm.serve.grpc_frontend.facade import ServeEngineLLM

    async def _run() -> None:
        srv = MockEngineGrpcServer()
        endpoint = await srv.start()
        try:
            # Part 1: Manual SessionClient.reconnect(channel=new_ch) rebinds BlobClient in-place
            # while keeping the shared BlobClient reference across SessionClient, FrameDecoder,
            # and ServeEngineLLM._mapper, and keeps raw_stream_responses=True on the rebound stub.
            facade = ServeEngineLLM(
                endpoint=endpoint,
                tokenizer=MockTokenizer(),
                check_tokenizer_fingerprint=False,
                tensor_delivery=[
                    pb.common_pb2.TENSOR_DELIVERY_INLINE,
                    pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
                ],
            )
            await facade.start(start_health_watcher=False)
            try:
                old_blob_client = facade.blobs
                old_session_id = facade.session.session_id
                assert old_blob_client.session_id == old_session_id
                assert facade._mapper is not None
                assert facade._mapper._blob_client is old_blob_client

                new_ch = grpc.aio.insecure_channel(endpoint)
                raw_flags: list[bool] = []
                orig_stub_cls = grpc_stubs.SessionServiceStub

                def _spy_stub(
                    channel: grpc.aio.Channel, *, raw_stream_responses: bool = False
                ) -> grpc_stubs.SessionServiceStub:
                    raw_flags.append(raw_stream_responses)
                    return orig_stub_cls(channel, raw_stream_responses=raw_stream_responses)

                try:
                    with monkeypatch.context() as mp:
                        mp.setattr(grpc_stubs, "SessionServiceStub", _spy_stub)
                        st_rebound = await facade.session.reconnect(
                            channel=new_ch, timeout=5.0, max_attempts=1
                        )
                    assert raw_flags == [True]
                    assert st_rebound.session_id > old_session_id
                    assert facade.session.blob_client is old_blob_client
                    assert facade.session._decoder._blob_client is old_blob_client
                    assert facade._mapper._blob_client is old_blob_client
                    assert old_blob_client._channel is new_ch
                    assert old_blob_client.session_id == st_rebound.session_id

                    # Confirm Blob RPCs and Session requests both succeed over the rebound channel.
                    blob_loc = await old_blob_client.upload_blob(b"rebound-channel-blob")
                    assert await old_blob_client.fetch_blob(blob_loc.blob_id) == (
                        b"rebound-channel-blob"
                    )
                    stream = facade.session.submit(
                        pb.request_pb2.Request(
                            handle=1,
                            prompt_tokens=[10],
                            streaming=True,
                            stop=pb.request_pb2.StopParams(end_id=2),
                        )
                    )
                    rows = [r async for r in stream]
                    assert rows[-1].all_token_ids == [10, 11, 12, 2]
                finally:
                    assert facade._channel is not None
                    await facade.session.reconnect(
                        channel=facade._channel, timeout=5.0, max_attempts=1
                    )
                    await new_ch.close()
            finally:
                await facade.aclose()

            # Part 2: Health watcher detects dropped session, reconnects, and invokes
            # ServeEngineLLM._on_session_reconnected() to refresh capabilities, mapper, LoRAs,
            # and reset tracking cursors.
            lost_calls: list[ServeEngineLLM] = []
            facade_hw = ServeEngineLLM(
                endpoint=endpoint,
                tokenizer=MockTokenizer(),
                check_tokenizer_fingerprint=False,
                health_poll_interval=0.05,
                engine_lost_timeout=1.5,
                on_engine_lost=lost_calls.append,
                tensor_delivery=[
                    pb.common_pb2.TENSOR_DELIVERY_INLINE,
                    pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
                ],
            )
            await facade_hw.start(start_health_watcher=True)
            try:
                reconnected_calls = 0
                orig_on_reconnected = facade_hw._on_session_reconnected

                async def _spy_on_reconnected() -> None:
                    nonlocal reconnected_calls
                    await orig_on_reconnected()
                    reconnected_calls += 1

                monkeypatch.setattr(facade_hw, "_on_session_reconnected", _spy_on_reconnected)

                shared_blobs = facade_hw.blobs
                prev_sid = facade_hw.session.session_id
                old_mapper = facade_hw._mapper
                srv.capabilities = make_full_capabilities(max_num_sequences=5)
                srv.loras[77] = pb.common_pb2.LoraAdapterInfo(
                    adapter_id=77, name="reconnected_lora", path="/tmp/reconnected_lora"
                )
                facade_hw._last_iter_seen = 42
                facade_hw._last_load_stat_key = (1, 2, 3, 4)
                facade_hw._kv_events_last_id = 99

                # Drop the underlying session stream so _watch_health triggers reconnect.
                await facade_hw.session.close(cancel_inflight=False)
                assert facade_hw.session.connected is False

                for _ in range(150):
                    if reconnected_calls >= 1 and facade_hw.session.connected:
                        break
                    await asyncio.sleep(0.02)

                assert reconnected_calls >= 1
                assert facade_hw.session.connected is True
                assert facade_hw.session.session_id > prev_sid
                assert facade_hw.blobs is shared_blobs
                assert facade_hw.blobs.session_id == facade_hw.session.session_id
                assert facade_hw.capabilities.capabilities.sampling.max_num_sequences == 5
                assert 77 in facade_hw.capabilities.loaded_loras
                assert facade_hw._mapper is not old_mapper
                assert facade_hw._mapper is not None
                assert facade_hw._mapper._blob_client is shared_blobs
                assert facade_hw._last_iter_seen is None
                assert facade_hw._last_load_stat_key is None
                assert facade_hw._kv_events_last_id is None
                assert lost_calls == []

                # Verify requests flow cleanly on the auto-reconnected session.
                stream_after = facade_hw.session.submit(
                    pb.request_pb2.Request(
                        handle=1,
                        prompt_tokens=[10],
                        streaming=False,
                        stop=pb.request_pb2.StopParams(end_id=2),
                    )
                )
                rows_after = [r async for r in stream_after]
                assert rows_after[-1].all_token_ids == [10, 11, 12, 2]
            finally:
                await facade_hw.aclose()
        finally:
            await srv.stop()

    asyncio.run(_run())


def test_session_client_raw_bytes_deserialization_and_decoded_frame_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify raw-bytes Stream deserialization bypasses ServerMessage.FromString and decode_frame."""

    async def _run() -> None:
        # 1) Exact DecodedRow parity between FrameDecoder.decode(DecodedFrame) and
        #    FrameDecoder.decode(pb.output_pb2.Frame) across multi-frame stateful rows.
        inline_raw = struct.pack("<3f", 1.5, 2.5, 3.5)
        ack_pb = pb.common_pb2.SubmitAck(batch_seq=1)
        iter_stat_pb = pb.stats_pb2.IterationStats(iter=12, num_active_requests=2)
        lora_pb = pb.common_pb2.LoraSetChanged(
            added=[pb.common_pb2.LoraAdapterInfo(adapter_id=9, name="l9", path="/tmp/l9")]
        )
        proto_f1 = wire_codec.encode_frame(
            [
                wire_codec.FrameRow(
                    handle=10,
                    seq=0,
                    tokens=[10, 11],
                    row_flags=(
                        wire_codec.ROW_FLAG_FIRST_ROW
                        | wire_codec.ROW_FLAG_HAS_LOGPROBS
                        | wire_codec.ROW_FLAG_OMIT_FIRST_LOGPROB
                        | wire_codec.ROW_FLAG_HAS_CUM_LOGPROB
                        | wire_codec.ROW_FLAG_HAS_EXTRA
                    ),
                    cum_logprob=-0.5,
                    decoding_iter=1,
                    cached_tokens=3,
                    avg_decoded_tokens_per_iter=2.0,
                    lp_sampled=[float("nan"), -0.5],
                    lp_rank=[0, 1],
                    lp_topk=[[], [(11, -0.5)]],
                    extra=pb.output_pb2.RowExtra(
                        prompt_info=pb.output_pb2.PromptInfo(
                            engine_request_id=1010,
                            prompt_len=4,
                            max_tokens=16,
                            prompt_logprobs=pb.output_pb2.PromptLogprobs(
                                start=0,
                                count=2,
                                ids=struct.pack("<2i", 1, 10),
                                sampled=struct.pack("<2f", -0.2, -0.3),
                                has_more=False,
                            ),
                        ),
                        tensors=[
                            pb.output_pb2.OutputTensor(
                                kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                token_range=pb.common_pb2.TokenRange(begin=0, end=1),
                                ref=pb.common_pb2.TensorRef(
                                    dtype=pb.common_pb2.DTYPE_F32,
                                    shape=[1, 3],
                                    inline_bytes=inline_raw,
                                ),
                            )
                        ],
                    ),
                )
            ],
            frame_seq=1,
            iter_first=1,
            iter_last=1,
            emit_time_ns=123456789,
            acks=[ack_pb],
            iteration_stats=[iter_stat_pb],
            lora_set_changed=[lora_pb],
        )
        proto_f2 = wire_codec.encode_frame(
            [
                wire_codec.FrameRow(
                    handle=10,
                    seq=0,
                    tokens=[12, 2],
                    finish=pb.common_pb2.FINISH_REASON_END_ID,
                    row_flags=(
                        wire_codec.ROW_FLAG_SEQ_FINAL
                        | wire_codec.ROW_FLAG_REQUEST_DONE
                        | wire_codec.ROW_FLAG_HAS_LOGPROBS
                        | wire_codec.ROW_FLAG_HAS_CUM_LOGPROB
                        | wire_codec.ROW_FLAG_HAS_EXTRA
                    ),
                    replace_from=1,
                    cum_logprob=-0.8,
                    decoding_iter=2,
                    cached_tokens=3,
                    avg_decoded_tokens_per_iter=1.5,
                    lp_sampled=[-0.2, -0.1],
                    lp_rank=[1, 1],
                    lp_topk=[[(12, -0.2)], [(2, -0.1)]],
                    extra=pb.output_pb2.RowExtra(
                        final_info=pb.output_pb2.FinalInfo(
                            usage=pb.output_pb2.Usage(
                                prompt_tokens=4, completion_tokens=3, cached_tokens=3
                            ),
                            time_breakdown=pb.output_pb2.TimeBreakdown(
                                steps=[pb.output_pb2.StepTiming(iter=2, token_us=150)],
                                steps_offset=0,
                                has_more=False,
                            ),
                        )
                    ),
                )
            ],
            frame_seq=2,
            iter_first=2,
            iter_last=3,
            emit_time_ns=223456789,
        )

        dec_proto = FrameDecoder(BlobClient(None))
        rows_proto_1 = await dec_proto.decode(proto_f1)
        rows_proto_2 = await dec_proto.decode(proto_f2)

        raw_smsg_1 = pb.session_pb2.ServerMessage(frame=proto_f1).SerializeToString()
        raw_smsg_2 = pb.session_pb2.ServerMessage(frame=proto_f2).SerializeToString()
        kind_1, df_1 = wire_codec.parse_server_message(raw_smsg_1)
        kind_2, df_2 = wire_codec.parse_server_message(raw_smsg_2)
        assert kind_1 == "frame" and isinstance(df_1, wire_codec.DecodedFrame)
        assert kind_2 == "frame" and isinstance(df_2, wire_codec.DecodedFrame)
        assert (df_1.frame_seq, df_1.iter_first, df_1.iter_last, df_1.emit_time_ns) == (
            1,
            1,
            1,
            123456789,
        )
        assert len(df_1.acks) == 1 and df_1.acks[0].batch_seq == 1
        assert len(df_1.iteration_stats) == 1 and df_1.iteration_stats[0].iter == 12
        assert len(df_1.lora_set_changed) == 1 and df_1.lora_set_changed[0].added[0].adapter_id == 9

        def _forbid_decode_frame(*_args: object, **_kwargs: object) -> object:
            raise AssertionError("wire_codec.decode_frame must not be called for DecodedFrame")

        with monkeypatch.context() as mp:
            mp.setattr(wire_codec, "decode_frame", _forbid_decode_frame)
            dec_raw = FrameDecoder(BlobClient(None))
            rows_raw_1 = await dec_raw.decode(df_1)
            rows_raw_2 = await dec_raw.decode(df_2)
        _assert_decoded_rows_equal(rows_raw_1, rows_proto_1)
        _assert_decoded_rows_equal(rows_raw_2, rows_proto_2)

        # 2) Real gRPC loopback: verify SessionClient registers raw_stream_responses=True
        #    (response_deserializer is _identity_bytes, NOT ServerMessage.FromString), parses
        #    raw bytes via wire_codec.parse_server_message, skips wire_codec.decode_frame,
        #    tracks wire_bytes from len(raw_msg), honors O1 ordering, and releases remote blobs.
        srv = MockEngineGrpcServer()
        srv.reject_handles[2] = pb.common_pb2.ErrorInfo(
            code=pb.common_pb2.ERROR_CODE_OVERLOADED,
            retry_scope=pb.common_pb2.RETRY_SCOPE_SAME_REQUEST,
            message="o1 rejected handle 2",
        )
        srv.reject_handles[3] = pb.common_pb2.ErrorInfo(
            code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            message="standalone ack rejected handle 3",
        )
        blob_payload = struct.pack("<4f", 10.0, 20.0, 30.0, 40.0)
        blob_id = srv._next_blob_id
        srv._next_blob_id += 1
        srv.blobs[blob_id] = blob_payload

        async def _raw_bytes_handler(
            req: ProtoMessage,
            ack: ProtoMessage | None,
            send_msg: Callable[[ProtoMessage], Awaitable[None]],
            frame_seq_ref: list[int],
        ) -> None:
            await send_msg(
                pb.session_pb2.ServerMessage(
                    notice=pb.session_pb2.SessionNotice(
                        kind=pb.session_pb2.SESSION_NOTICE_KIND_CAPABILITIES_CHANGED,
                        capabilities=make_full_capabilities(max_num_sequences=4),
                        message="raw-bytes-notice",
                    )
                )
            )
            await send_msg(
                pb.session_pb2.ServerMessage(
                    iteration_stats=pb.stats_pb2.IterationStats(iter=50, num_active_requests=1)
                )
            )
            await send_msg(
                pb.session_pb2.ServerMessage(
                    lora_set_changed=pb.common_pb2.LoraSetChanged(
                        added=[
                            pb.common_pb2.LoraAdapterInfo(
                                adapter_id=88, name="standalone_lora", path="/tmp/l88"
                            )
                        ]
                    )
                )
            )
            frame_seq_ref[0] += 1
            row = wire_codec.FrameRow(
                handle=req.handle,
                seq=0,
                tokens=[10, 11, 2],
                finish=pb.common_pb2.FINISH_REASON_END_ID,
                row_flags=(
                    wire_codec.ROW_FLAG_FIRST_ROW
                    | wire_codec.ROW_FLAG_SEQ_FINAL
                    | wire_codec.ROW_FLAG_REQUEST_DONE
                    | wire_codec.ROW_FLAG_HAS_EXTRA
                ),
                extra=pb.output_pb2.RowExtra(
                    tensors=[
                        pb.output_pb2.OutputTensor(
                            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                            token_range=pb.common_pb2.TokenRange(begin=0, end=1),
                            ref=pb.common_pb2.TensorRef(
                                dtype=pb.common_pb2.DTYPE_F32,
                                shape=[1, 4],
                                blob=pb.common_pb2.BlobLocation(
                                    blob_id=blob_id, size=len(blob_payload)
                                ),
                            ),
                        )
                    ]
                ),
            )
            frame = wire_codec.encode_frame(
                [row],
                frame_seq=frame_seq_ref[0],
                iter_first=1,
                acks=[ack] if ack is not None else (),
                iteration_stats=[pb.stats_pb2.IterationStats(iter=51, num_active_requests=1)],
                lora_set_changed=[
                    pb.common_pb2.LoraSetChanged(
                        added=[
                            pb.common_pb2.LoraAdapterInfo(
                                adapter_id=89, name="piggyback_lora", path="/tmp/l89"
                            )
                        ]
                    )
                ],
            )
            await send_msg(pb.session_pb2.ServerMessage(frame=frame))

        srv.custom_request_handler = _raw_bytes_handler
        endpoint = await srv.start()
        real_ch = grpc.aio.insecure_channel(endpoint)
        recorded_deserializers: list[object] = []

        class _RecordingChannel:
            def __init__(self, inner: grpc.aio.Channel) -> None:
                self._inner = inner

            def stream_stream(self, method: str, *args: object, **kwargs: object) -> object:
                recorded_deserializers.append(kwargs.get("response_deserializer"))
                return self._inner.stream_stream(method, *args, **kwargs)

            def __getattr__(self, name: str) -> object:
                return getattr(self._inner, name)

        parsed_records: list[tuple[type[object], str | None, type[object], int]] = []
        apply_frame_records: list[tuple[type[object], int | None]] = []
        orig_parse_smsg = wire_codec.parse_server_message

        def _spy_parse_server_message(
            data: bytes | bytearray | memoryview, *, backend: str | None = None
        ) -> tuple[str | None, wire_codec.DecodedFrame | ProtoMessage | None]:
            kind, payload = orig_parse_smsg(data, backend=backend)
            parsed_records.append((type(data), kind, type(payload), len(data)))
            return kind, payload

        notices_seen: list[ProtoMessage] = []
        stats_seen: list[ProtoMessage] = []
        loras_seen: list[ProtoMessage] = []
        try:
            with monkeypatch.context() as mp:
                mp.setattr(wire_codec, "decode_frame", _forbid_decode_frame)
                mp.setattr(wire_codec, "parse_server_message", _spy_parse_server_message)

                sess = SessionClient(
                    _RecordingChannel(real_ch),  # type: ignore[arg-type]
                    endpoint=endpoint,
                    want_iteration_stats=True,
                    on_notice=notices_seen.append,
                    on_iteration_stats=stats_seen.append,
                    on_lora_set_changed=loras_seen.append,
                )
                assert recorded_deserializers == [grpc_stubs._identity_bytes]

                orig_apply_frame = sess._apply_frame

                async def _spy_apply_frame(
                    frame: ProtoMessage | wire_codec.DecodedFrame,
                    *,
                    wire_bytes: int | None = None,
                ) -> None:
                    apply_frame_records.append((type(frame), wire_bytes))
                    await orig_apply_frame(frame, wire_bytes=wire_bytes)

                mp.setattr(sess, "_apply_frame", _spy_apply_frame)

                await sess.open()
                s_ok = sess.submit(
                    pb.request_pb2.Request(
                        handle=1,
                        prompt_tokens=[10],
                        streaming=True,
                        stop=pb.request_pb2.StopParams(end_id=2),
                    )
                )
                s_rej = sess.submit(
                    pb.request_pb2.Request(
                        handle=2,
                        prompt_tokens=[10],
                        streaming=True,
                        stop=pb.request_pb2.StopParams(end_id=2),
                    )
                )

                with pytest.raises(EngineRequestError) as rej_exc:
                    await s_rej.wait_accepted()
                assert rej_exc.value.code == pb.common_pb2.ERROR_CODE_OVERLOADED

                got_rows = [r async for r in s_ok]
                assert len(got_rows) == 1
                assert got_rows[0].all_token_ids == [10, 11, 2]
                assert len(got_rows[0].tensors) == 1
                assert encode_tensor_raw(got_rows[0].tensors[0][4]) == (
                    pb.common_pb2.DTYPE_F32,
                    [1, 4],
                    blob_payload,
                )

                # Wait for fire-and-forget ReleaseBlobs triggered by DecodedFrame remote-blob scan.
                for _ in range(50):
                    if srv.released_blobs_calls:
                        break
                    await asyncio.sleep(0.01)
                assert len(srv.released_blobs_calls) == 1
                assert list(srv.released_blobs_calls[0].handles) == [1]

                # Trigger a standalone submit_ack (all-rejected batch) over the same raw stream.
                s_rej_alone = sess.submit(
                    pb.request_pb2.Request(
                        handle=3,
                        prompt_tokens=[10],
                        streaming=True,
                        stop=pb.request_pb2.StopParams(end_id=2),
                    )
                )
                with pytest.raises(EngineRequestError) as rej3_exc:
                    await s_rej_alone.wait_accepted()
                assert rej3_exc.value.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT

                # Every stream item arrived as raw bytes and frames decoded directly via DecodedFrame.
                assert all(data_cls is bytes for data_cls, _, _, _ in parsed_records)
                seen_kinds = {k for _, k, _, _ in parsed_records}
                assert {
                    "accepted",
                    "submit_ack",
                    "notice",
                    "iteration_stats",
                    "lora_set_changed",
                    "frame",
                } <= seen_kinds
                frame_wire_lens = [sz for _, k, _, sz in parsed_records if k == "frame"]
                assert len(apply_frame_records) == 1
                assert apply_frame_records[0] == (wire_codec.DecodedFrame, frame_wire_lens[0])
                assert frame_wire_lens[0] > 0
                assert len(notices_seen) == 1
                assert [s.iter for s in stats_seen] == [50, 51]
                assert len(loras_seen) == 2
                assert sess.consumed_frame_seq == 1
                await sess.close()
        finally:
            await real_ch.close()
            await srv.stop()

        # 3) Defensive compatibility: fake streams yielding ProtoMessage directly, bytearray /
        #    memoryview raw wire frames, and malformed wire bytes raising EngineProtocolError.
        class _DummyChannel:
            def stream_stream(self, *_a: object, **_kw: object) -> object:
                return lambda *_args, **_kwargs: None

            def unary_unary(self, *_a: object, **_kw: object) -> object:
                return lambda *_args, **_kwargs: None

            def unary_stream(self, *_a: object, **_kw: object) -> object:
                return lambda *_args, **_kwargs: None

            def stream_unary(self, *_a: object, **_kw: object) -> object:
                return lambda *_args, **_kwargs: None

        class _FakeProtoCall:
            def __init__(self, first_item: object) -> None:
                self._first = first_item
                self._reads = 0
                self._hold = asyncio.Event()
                self.cancelled = False

            async def write(self, _msg: ProtoMessage) -> None:
                return None

            async def read(self) -> object:
                if self._reads == 0:
                    self._reads += 1
                    return self._first
                await self._hold.wait()
                return grpc.aio.EOF

            async def done_writing(self) -> None:
                return None

            def cancel(self) -> None:
                self.cancelled = True

        # 3a) Handshake accepts ProtoMessage ServerMessage directly (for mocked unit tests).
        acc_msg = pb.session_pb2.ServerMessage(
            accepted=pb.session_pb2.SessionAccepted(
                version=pb.common_pb2.ProtocolVersion(
                    major=pb.PROTOCOL_MAJOR, minor=pb.PROTOCOL_MINOR
                ),
                session_id=501,
                capabilities=make_full_capabilities(),
                limits=pb.session_pb2.SessionLimits(
                    progress_interval_frames=100,
                    progress_interval_ms=60000,
                ),
            )
        )
        sc_proto = SessionClient(_DummyChannel(), endpoint="127.0.0.1:0")  # type: ignore[arg-type]
        sc_proto._stub.Stream = lambda: _FakeProtoCall(acc_msg)  # type: ignore[assignment]
        st_proto = await sc_proto.open()
        assert st_proto.session_id == 501

        stream_p = RequestStream(sc_proto, 1, pb.common_pb2.PHASE_AGGREGATED)
        sc_proto._inflight[1] = stream_p
        proto_frame = wire_codec.encode_frame(
            [
                wire_codec.FrameRow(
                    handle=1,
                    seq=0,
                    tokens=[10],
                    row_flags=wire_codec.ROW_FLAG_FIRST_ROW,
                )
            ],
            frame_seq=1,
            iter_first=1,
        )
        await sc_proto._dispatch_server_message(pb.session_pb2.ServerMessage(frame=proto_frame))
        assert sc_proto.consumed_frame_seq == 1
        assert sc_proto._unreported_frame_bytes == proto_frame.ByteSize()

        # bytearray and memoryview payloads parse through wire_codec.parse_server_message.
        raw_ba_frame = pb.session_pb2.ServerMessage(
            frame=wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=1,
                        seq=0,
                        tokens=[11],
                        row_flags=wire_codec.ROW_FLAG_NONE,
                    )
                ],
                frame_seq=2,
                iter_first=2,
            )
        ).SerializeToString()
        prev_unreported = sc_proto._unreported_frame_bytes
        await sc_proto._dispatch_server_message(bytearray(raw_ba_frame))
        assert sc_proto.consumed_frame_seq == 2
        assert sc_proto._unreported_frame_bytes == prev_unreported + len(raw_ba_frame)

        raw_mv_frame = pb.session_pb2.ServerMessage(
            frame=wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=1,
                        seq=0,
                        tokens=[2],
                        finish=pb.common_pb2.FINISH_REASON_END_ID,
                        row_flags=(
                            wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE
                        ),
                    )
                ],
                frame_seq=3,
                iter_first=3,
            )
        ).SerializeToString()
        await sc_proto._dispatch_server_message(memoryview(raw_mv_frame))
        assert sc_proto.consumed_frame_seq == 3
        assert sc_proto._unreported_frame_bytes == (
            prev_unreported + len(raw_ba_frame) + len(raw_mv_frame)
        )
        got_proto_rows = [r async for r in stream_p]
        assert got_proto_rows[-1].all_token_ids == [10, 11, 2]

        # Malformed bytes and duplicate SessionAccepted raise EngineProtocolError.
        with pytest.raises(EngineProtocolError, match="Malformed ServerMessage"):
            await sc_proto._dispatch_server_message(b"\x12\x05\x0a")
        with pytest.raises(EngineProtocolError, match="Duplicate SessionAccepted"):
            await sc_proto._dispatch_server_message(acc_msg.SerializeToString())
        await sc_proto.close(cancel_inflight=False)

        # 3b) Malformed bytes during open() handshake cancel the call and raise EngineProtocolError.
        bad_call = _FakeProtoCall(b"\x12\x05\x0a")
        sc_bad = SessionClient(_DummyChannel(), endpoint="127.0.0.1:0")  # type: ignore[arg-type]
        sc_bad._stub.Stream = lambda: bad_call  # type: ignore[assignment]
        with pytest.raises(EngineProtocolError, match="Malformed ServerMessage"):
            await sc_bad.open()
        assert bad_call.cancelled is True

    asyncio.run(_run())


# ============================================================================
# 8. R1 regression tests for C2 (control / blobs / frame_decoder) & C3 (session)
# ============================================================================


def test_control_iteration_stats_envelope_roundtrip_and_metrics_collector() -> None:
    """PR-1 _convert_iteration_stat -> iteration_stats_proto_to_native unpacks KV envelope keys."""
    raw_stat: dict[str, object] = {
        "iter": 99,
        "iterLatencyMS": 5.5,
        "numActiveRequests": 3,
        "numQueuedRequests": 1,
        "attentionDpRank": 0,
        "kvCacheStats": {
            "maxNumBlocks": 256,
            "freeNumBlocks": 200,
            "usedNumBlocks": 56,
            "tokensPerBlock": 32,
            "cacheHitRate": 0.5,
        },
        "kvCacheIterationStats": {
            "0": {
                "iterReusedBlocks": 12,
                "iterFullReusedBlocks": 10,
                "iterPartialReusedBlocks": 2,
                "iterMissedBlocks": 4,
                "iterGenAllocBlocks": 3,
                "primaryEvictableNumBlocks": 20,
                "primaryPeakUsedNumBlocks": 60,
            }
        },
        "kvCacheNumConversations": 7,
        "iterDiskPrefetchBlocks": 5,
        "iterSuspendedRequests": 2,
        "iterResumedRequests": 1,
        "iterCachedTokensByLevel": [64, 32],
        "kvCacheLevelTiers": ["gpu", "host"],
        "iterConnectorCachedTokens": 16,
        "iterAlignmentForfeitedConnectorTokens": 4,
        "iterAlignmentForfeitedRecomputedTokens": 2,
    }
    proto = _convert_iteration_stat(raw_stat)
    native = iteration_stats_proto_to_native(proto)

    assert native["kvCacheIterationStats"] == raw_stat["kvCacheIterationStats"]
    assert native["kvCacheNumConversations"] == 7
    assert native["iterDiskPrefetchBlocks"] == 5
    assert native["iterSuspendedRequests"] == 2
    assert native["iterResumedRequests"] == 1
    assert native["iterCachedTokensByLevel"] == [64, 32]
    assert native["kvCacheLevelTiers"] == ["gpu", "host"]
    assert native["iterConnectorCachedTokens"] == 16
    assert native["iterAlignmentForfeitedConnectorTokens"] == 4
    assert native["iterAlignmentForfeitedRecomputedTokens"] == 2
    # Must not double-nest the envelope dict under kvCacheIterationStats.
    kv_iter = native["kvCacheIterationStats"]
    assert isinstance(kv_iter, dict)
    assert "kvCacheIterationStats" not in kv_iter
    assert "kvCacheNumConversations" not in kv_iter

    # Legacy raw window-map payload (no envelope keys) still maps to kvCacheIterationStats.
    legacy_windows = {"window_0": {"iterReusedBlocks": 3, "iterMissedBlocks": 1}}
    legacy_proto = pb.stats_pb2.IterationStats(
        iter=100,
        kv_iter_stats_json=json.dumps(legacy_windows).encode("utf-8"),
    )
    legacy_native = iteration_stats_proto_to_native(legacy_proto)
    assert legacy_native["kvCacheIterationStats"] == legacy_windows

    # Non-mapping values in an unrecognized dict do not crash or attach malformed kvCacheIterationStats.
    bad_scalar_proto = pb.stats_pb2.IterationStats(
        iter=101,
        kv_iter_stats_json=json.dumps({"unknownScalar": 42}).encode("utf-8"),
    )
    bad_scalar_native = iteration_stats_proto_to_native(bad_scalar_proto)
    assert "kvCacheIterationStats" not in bad_scalar_native

    # End-to-end verification against real MetricsCollector when prometheus_client is installed.
    prometheus_client = pytest.importorskip("prometheus_client")
    from tensorrt_llm.metrics.collector import MetricsCollector

    registry = prometheus_client.CollectorRegistry()
    collector = MetricsCollector(
        {"model_name": "test-model", "engine_type": "trtllm"},
        registry=registry,
    )
    collector.log_iteration_stats(native)

    rank_labels = {"model_name": "test-model", "engine_type": "trtllm", "dp_rank": "0"}
    assert (
        registry.get_sample_value("trtllm_kv_cache_iter_reused_blocks_total", rank_labels) == 12.0
    )
    assert registry.get_sample_value("trtllm_kv_cache_num_conversations", rank_labels) == 7.0
    assert (
        registry.get_sample_value("trtllm_kv_cache_disk_prefetch_blocks_total", rank_labels) == 5.0
    )
    assert registry.get_sample_value("trtllm_kv_cache_requests_suspended_total", rank_labels) == 2.0


def test_control_kv_event_mm_key_v1_uuid_only_and_v2_digest_roundtrip() -> None:
    """PR-1 _convert_kv_event -> kv_event_proto_to_native preserves V1 UUID-only and V2 digest+UUID."""
    digest_hex = "ab" * 32
    raw_event: dict[str, object] = {
        "event_id": 77,
        "window_size": 4096,
        "attention_dp_rank": 1,
        "hash_algo": "sha256",
        "data": {
            "type": "stored",
            "parent_hash": 11,
            "blocks": [
                {
                    "type": "stored_block",
                    "block_hash": 222,
                    "tokens": [{"token_id": 10, "token_extra_id": 0}],
                    "cache_level": 0,
                    "priority": 35,
                    "mm_keys": [
                        {
                            "type": "mm_key",
                            "hash": "uuid-v1-only-img-1",
                            "start_offset": 0,
                        },
                        {
                            "type": "mm_key",
                            "hash": digest_hex,
                            "uuid": "uuid-v2-img-2",
                            "start_offset": 16,
                        },
                        {
                            "type": "mm_key",
                            "hash": digest_hex,
                            "start_offset": 32,
                        },
                    ],
                }
            ],
        },
    }

    proto_ev = _convert_kv_event(raw_event, fallback_id=1)
    assert len(proto_ev.stored.blocks) == 1
    proto_mms = proto_ev.stored.blocks[0].mm_keys
    assert proto_mms[0].hash == b"" and proto_mms[0].uuid == "uuid-v1-only-img-1"
    assert proto_mms[1].hash == bytes.fromhex(digest_hex) and proto_mms[1].uuid == "uuid-v2-img-2"
    assert proto_mms[2].hash == bytes.fromhex(digest_hex) and not proto_mms[2].HasField("uuid")

    native_ev = kv_event_proto_to_native(proto_ev, default_hash_algo="sha256")
    data = native_ev["data"]
    assert isinstance(data, dict)
    blocks = data["blocks"]
    assert isinstance(blocks, list)
    mm_keys = blocks[0]["mm_keys"]
    assert mm_keys == [
        {
            "type": "mm_key",
            "hash": "uuid-v1-only-img-1",
            "start_offset": 0,
        },
        {
            "type": "mm_key",
            "hash": digest_hex,
            "uuid": "uuid-v2-img-2",
            "start_offset": 16,
        },
        {
            "type": "mm_key",
            "hash": digest_hex,
            "start_offset": 32,
        },
    ]

    # Empty KvMmKey with neither hash nor uuid still decodes hash as None.
    empty_ev = pb.stats_pb2.KvEvent(
        event_id=78,
        kind=pb.stats_pb2.KV_EVENT_KIND_STORED,
        stored=pb.stats_pb2.KvEventStored(
            blocks=[
                pb.stats_pb2.KvStoredBlock(
                    block_hash=333,
                    mm_keys=[pb.stats_pb2.KvMmKey(hash=b"", start_offset=4)],
                )
            ]
        ),
    )
    empty_native = kv_event_proto_to_native(empty_ev)
    empty_data = empty_native["data"]
    assert isinstance(empty_data, dict)
    assert empty_data["blocks"][0]["mm_keys"] == [
        {"type": "mm_key", "hash": None, "start_offset": 4}
    ]


def test_blob_client_delivery_rejection_and_slice_bounds_and_grow_digest() -> None:
    """Verify choose_tensor_delivery/make_tensor_ref fail-fast and read_tensor_ref slice/digest semantics."""
    # 1) choose_tensor_delivery rejects INLINE-only oversized, CUDA_IPC-only, and negative sizes.
    with pytest.raises(ValueError, match="Cannot deliver tensor"):
        choose_tensor_delivery(
            4096,
            supported_deliveries=[pb.common_pb2.TENSOR_DELIVERY_INLINE],
            max_inline_bytes=1024,
        )
    with pytest.raises(ValueError, match="Cannot deliver tensor"):
        choose_tensor_delivery(
            64,
            supported_deliveries=[pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC],
            max_inline_bytes=1024,
        )
    with pytest.raises(ValueError, match="negative tensor raw_size"):
        choose_tensor_delivery(-1)

    async def _run() -> None:
        srv = MockEngineGrpcServer()
        endpoint = await srv.start()
        channel = grpc.aio.insecure_channel(endpoint)
        try:
            blobs = BlobClient(channel, session_id=101, chunk_bytes=16)

            # 2) make_tensor_ref rejects INLINE-only oversized payload and CUDA_IPC-only CPU tensor.
            t_large = TensorData(pb.common_pb2.DTYPE_U8, (64,), b"\x11" * 64)
            with pytest.raises(ValueError, match="Cannot deliver tensor"):
                await blobs.make_tensor_ref(
                    t_large,
                    supported_deliveries=[pb.common_pb2.TENSOR_DELIVERY_INLINE],
                    max_inline_bytes=16,
                )
            t_cpu = TensorData(pb.common_pb2.DTYPE_U8, (8,), b"12345678")
            with pytest.raises(ValueError, match="Cannot deliver tensor"):
                await blobs.make_tensor_ref(
                    t_cpu,
                    supported_deliveries=[pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC],
                    max_inline_bytes=1024,
                    allow_cuda_ipc=True,
                )

            # 3) read_tensor_ref on blob with byte_offset > 0, byte_length == 0 computes eff_len = size - offset.
            full_raw = struct.pack("<6f", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
            blob_loc = await blobs.upload_blob(full_raw)
            ref_blob = pb.common_pb2.TensorRef(
                dtype=pb.common_pb2.DTYPE_F32,
                shape=[2, 3],
                blob=blob_loc,
            )
            tail = await blobs.read_tensor_ref(
                ref_blob,
                byte_offset=12,
                byte_length=0,
                shape_override=[1, 3],
            )
            assert encode_tensor_raw(tail) == (
                pb.common_pb2.DTYPE_F32,
                [1, 3],
                full_raw[12:24],
            )

            # Blob OOB rejected when allow_grow=False.
            with pytest.raises(EngineProtocolError, match="exceeds location size"):
                await blobs.read_tensor_ref(
                    ref_blob,
                    byte_offset=28,
                    byte_length=0,
                    shape_override=[1, 3],
                    allow_grow=False,
                )
            with pytest.raises(EngineProtocolError, match="exceeds location size"):
                await blobs.read_tensor_ref(
                    ref_blob,
                    byte_offset=12,
                    byte_length=16,
                    shape_override=[1, 4],
                    allow_grow=False,
                )

            # Negative bounds and OOB slices rejected on inline_bytes.
            ref_inline = pb.common_pb2.TensorRef(
                dtype=pb.common_pb2.DTYPE_U8,
                shape=[8],
                inline_bytes=b"abcdefgh",
            )
            with pytest.raises(EngineProtocolError, match="Invalid TensorRef slice bounds"):
                await blobs.read_tensor_ref(ref_inline, byte_offset=-1, byte_length=4)
            with pytest.raises(EngineProtocolError, match="Invalid TensorRef slice bounds"):
                await blobs.read_tensor_ref(ref_inline, byte_offset=0, byte_length=-4)
            with pytest.raises(EngineProtocolError, match="exceeds payload size"):
                await blobs.read_tensor_ref(
                    ref_inline, byte_offset=9, byte_length=0, shape_override=[0]
                )
            with pytest.raises(EngineProtocolError, match="exceeds payload size"):
                await blobs.read_tensor_ref(
                    ref_inline, byte_offset=6, byte_length=4, shape_override=[4]
                )
            with pytest.raises(EngineProtocolError, match="Invalid TensorRef slice bounds"):
                await blobs.read_tensor_ref(ref_blob, byte_offset=-4, byte_length=4)

            # 4) allow_grow=True skips stale loc.digest when server overwrote blob bytes [0, k).
            step1_raw = struct.pack("<3f", 1.0, 2.0, 3.0)
            step2_overwritten = struct.pack("<3f", 9.0, 8.0, 7.0)
            stale_loc = await blobs.upload_blob(step1_raw, with_digest=True)
            assert stale_loc.digest == hashlib.sha256(step1_raw).digest()
            # Simulate beam overwrite on server with fresh data of identical size.
            srv.blobs[stale_loc.blob_id] = step2_overwritten
            ref_grow_blob = pb.common_pb2.TensorRef(
                dtype=pb.common_pb2.DTYPE_F32,
                shape=[1, 3],
                blob=stale_loc,
            )
            with pytest.raises(EngineProtocolError, match="SHA-256 digest mismatch"):
                await blobs.read_tensor_ref(
                    ref_grow_blob,
                    byte_offset=0,
                    byte_length=len(step2_overwritten),
                    shape_override=[1, 3],
                    allow_grow=False,
                )
            overwritten_got = await blobs.read_tensor_ref(
                ref_grow_blob,
                byte_offset=0,
                byte_length=len(step2_overwritten),
                shape_override=[1, 3],
                allow_grow=True,
            )
            assert encode_tensor_raw(overwritten_got) == (
                pb.common_pb2.DTYPE_F32,
                [1, 3],
                step2_overwritten,
            )
        finally:
            await channel.close()
            await srv.stop()

    asyncio.run(_run())


def test_frame_decoder_streaming_shm_lifecycle_and_payload_ref_decode_errors() -> None:
    """Verify streaming OutputTensor SHM validation/replacement/clear unlink and payload_ref DecodeError."""

    async def _run() -> None:
        srv = MockEngineGrpcServer()
        endpoint = await srv.start()
        channel = grpc.aio.insecure_channel(endpoint)
        try:
            blobs = BlobClient(
                channel,
                session_id=101,
                allowed_deliveries=[
                    pb.common_pb2.TENSOR_DELIVERY_INLINE,
                    pb.common_pb2.TENSOR_DELIVERY_SHM,
                    pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
                ],
            )
            dec = FrameDecoder(blobs)
            gen_raw = struct.pack("<6f", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)

            # 1) Initial n_toks == 0 registers SHM ref; continuation validates it and final unlinks it.
            loc_zero = wire_codec.write_shm_bytes(gen_raw)
            path_zero = wire_codec._shm_path_for_name(loc_zero.name)
            try:
                f_zero = wire_codec.encode_frame(
                    [
                        wire_codec.FrameRow(
                            handle=70,
                            seq=0,
                            tokens=[10],
                            row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
                            extra=pb.output_pb2.RowExtra(
                                tensors=[
                                    pb.output_pb2.OutputTensor(
                                        kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                        token_range=pb.common_pb2.TokenRange(begin=0, end=0),
                                        ref=pb.common_pb2.TensorRef(
                                            dtype=pb.common_pb2.DTYPE_F32,
                                            shape=[2, 3],
                                            shm=loc_zero,
                                        ),
                                    )
                                ]
                            ),
                        )
                    ],
                    frame_seq=1,
                    iter_first=1,
                )
                r_zero = await dec.decode(f_zero, unlink_shm=True)
                assert r_zero[0].tensors == []
                assert path_zero.exists()

                f_cont = wire_codec.encode_frame(
                    [
                        wire_codec.FrameRow(
                            handle=70,
                            seq=0,
                            tokens=[11],
                            finish=pb.common_pb2.FINISH_REASON_END_ID,
                            row_flags=(
                                wire_codec.ROW_FLAG_SEQ_FINAL
                                | wire_codec.ROW_FLAG_REQUEST_DONE
                                | wire_codec.ROW_FLAG_HAS_EXTRA
                            ),
                            extra=pb.output_pb2.RowExtra(
                                tensors=[
                                    pb.output_pb2.OutputTensor(
                                        kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                        token_range=pb.common_pb2.TokenRange(begin=0, end=1),
                                    )
                                ]
                            ),
                        )
                    ],
                    frame_seq=2,
                    iter_first=2,
                )
                r_cont = await dec.decode(f_cont, unlink_shm=True)
                assert encode_tensor_raw(r_cont[0].tensors[0][4]) == (
                    pb.common_pb2.DTYPE_F32,
                    [1, 3],
                    gen_raw[:12],
                )
                assert not path_zero.exists()
            finally:
                wire_codec.unlink_shm(loc_zero)

            # 2) Replacing base SHM with a different SHM segment unlinks the prior validated segment,
            #    and clear_handle() unlinks the remaining validated segment tracked with unlink_on_clear.
            loc_old = wire_codec.write_shm_bytes(gen_raw[:12])
            loc_new = wire_codec.write_shm_bytes(gen_raw[12:24])
            path_old = wire_codec._shm_path_for_name(loc_old.name)
            path_new = wire_codec._shm_path_for_name(loc_new.name)
            try:
                f_old = wire_codec.encode_frame(
                    [
                        wire_codec.FrameRow(
                            handle=71,
                            seq=0,
                            tokens=[10],
                            row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
                            extra=pb.output_pb2.RowExtra(
                                tensors=[
                                    pb.output_pb2.OutputTensor(
                                        kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                        token_range=pb.common_pb2.TokenRange(begin=0, end=1),
                                        ref=pb.common_pb2.TensorRef(
                                            dtype=pb.common_pb2.DTYPE_F32,
                                            shape=[1, 3],
                                            shm=loc_old,
                                        ),
                                    )
                                ]
                            ),
                        )
                    ],
                    frame_seq=3,
                    iter_first=3,
                )
                await dec.decode(f_old, unlink_shm=True)
                assert path_old.exists()

                f_new = wire_codec.encode_frame(
                    [
                        wire_codec.FrameRow(
                            handle=71,
                            seq=0,
                            tokens=[11],
                            row_flags=wire_codec.ROW_FLAG_HAS_EXTRA,
                            extra=pb.output_pb2.RowExtra(
                                tensors=[
                                    pb.output_pb2.OutputTensor(
                                        kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                        token_range=pb.common_pb2.TokenRange(begin=0, end=1),
                                        ref=pb.common_pb2.TensorRef(
                                            dtype=pb.common_pb2.DTYPE_F32,
                                            shape=[1, 3],
                                            shm=loc_new,
                                        ),
                                    )
                                ]
                            ),
                        )
                    ],
                    frame_seq=4,
                    iter_first=4,
                )
                await dec.decode(f_new, unlink_shm=True)
                assert not path_old.exists()
                assert path_new.exists()

                dec.clear_handle(71)
                assert not path_new.exists()
            finally:
                wire_codec.unlink_shm(loc_old)
                wire_codec.unlink_shm(loc_new)

            # 3) Continuation omitting both ref and token_range raises EngineProtocolError.
            f_base = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=72,
                        seq=0,
                        tokens=[10],
                        row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
                        extra=pb.output_pb2.RowExtra(
                            tensors=[
                                pb.output_pb2.OutputTensor(
                                    kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                    token_range=pb.common_pb2.TokenRange(begin=0, end=1),
                                    ref=pb.common_pb2.TensorRef(
                                        dtype=pb.common_pb2.DTYPE_F32,
                                        shape=[1, 3],
                                        inline_bytes=gen_raw[:12],
                                    ),
                                )
                            ]
                        ),
                    )
                ],
                frame_seq=5,
                iter_first=5,
            )
            await dec.decode(f_base)
            f_missing = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=72,
                        seq=0,
                        tokens=[11],
                        row_flags=wire_codec.ROW_FLAG_HAS_EXTRA,
                        extra=pb.output_pb2.RowExtra(
                            tensors=[
                                pb.output_pb2.OutputTensor(
                                    kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                )
                            ]
                        ),
                    )
                ],
                frame_seq=6,
                iter_first=6,
            )
            with pytest.raises(EngineProtocolError, match="omitted both ref and token_range"):
                await dec.decode(f_missing)
            dec.clear_handle(72)

            # 4) Corrupt protobuf bytes in PromptLogprobs / TimeBreakdown payload_ref raise EngineProtocolError.
            bad_blob = await blobs.upload_blob(b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01")
            f_bad_plp = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=73,
                        seq=0,
                        tokens=[10],
                        row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
                        extra=pb.output_pb2.RowExtra(
                            prompt_info=pb.output_pb2.PromptInfo(
                                prompt_logprobs=pb.output_pb2.PromptLogprobs(
                                    start=0,
                                    count=1,
                                    blob=bad_blob,
                                )
                            )
                        ),
                    )
                ],
                frame_seq=7,
                iter_first=7,
            )
            with pytest.raises(EngineProtocolError, match="Invalid PromptLogprobs payload_ref"):
                await dec.decode(f_bad_plp)

            f_bad_tb = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=74,
                        seq=0,
                        tokens=[10],
                        row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
                        extra=pb.output_pb2.RowExtra(
                            final_info=pb.output_pb2.FinalInfo(
                                time_breakdown=pb.output_pb2.TimeBreakdown(blob=bad_blob)
                            )
                        ),
                    )
                ],
                frame_seq=8,
                iter_first=8,
            )
            with pytest.raises(EngineProtocolError, match="Invalid TimeBreakdown payload_ref"):
                await dec.decode(f_bad_tb)
        finally:
            await channel.close()
            await srv.stop()

    asyncio.run(_run())


def test_session_per_row_decode_error_isolation_and_frame_level_fatal() -> None:
    """Per-row blob/SHM/RowExtra decode failure isolates only that handle; corrupt frame kills session."""

    async def _run() -> None:
        srv = MockEngineGrpcServer()
        endpoint = await srv.start()
        channel = grpc.aio.insecure_channel(endpoint)
        try:
            sess = SessionClient(channel, endpoint=endpoint)
            await sess.open()

            # Build a multi-row frame: handle 1 references missing blob_id 99999 (non-terminal),
            # while handle 2 completes cleanly in the same frame.
            missing_blob_extra = pb.output_pb2.RowExtra(
                tensors=[
                    pb.output_pb2.OutputTensor(
                        kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                        token_range=pb.common_pb2.TokenRange(begin=0, end=1),
                        ref=pb.common_pb2.TensorRef(
                            dtype=pb.common_pb2.DTYPE_F32,
                            shape=[1, 4],
                            blob=pb.common_pb2.BlobLocation(blob_id=99999, size=16),
                        ),
                    )
                ]
            )
            batch_seen: list[int] = []
            saved_ack: list[ProtoMessage] = []

            async def _mixed_handler(
                req: ProtoMessage,
                ack: ProtoMessage | None,
                send_msg: Callable[[ProtoMessage], Awaitable[None]],
                frame_seq_ref: list[int],
            ) -> None:
                batch_seen.append(int(req.handle))
                if ack is not None:
                    saved_ack.append(ack)
                if len(batch_seen) < 2:
                    return
                frame_seq_ref[0] += 1
                bad_row = wire_codec.FrameRow(
                    handle=1,
                    seq=0,
                    tokens=[10],
                    row_flags=wire_codec.ROW_FLAG_FIRST_ROW | wire_codec.ROW_FLAG_HAS_EXTRA,
                    extra=missing_blob_extra,
                )
                good_row = wire_codec.FrameRow(
                    handle=2,
                    seq=0,
                    tokens=[10, 11, 2],
                    finish=pb.common_pb2.FINISH_REASON_END_ID,
                    row_flags=(
                        wire_codec.ROW_FLAG_FIRST_ROW
                        | wire_codec.ROW_FLAG_SEQ_FINAL
                        | wire_codec.ROW_FLAG_REQUEST_DONE
                    ),
                )
                frame = wire_codec.encode_frame(
                    [bad_row, good_row],
                    frame_seq=frame_seq_ref[0],
                    iter_first=1,
                    acks=saved_ack,
                )
                await send_msg(pb.session_pb2.ServerMessage(frame=frame))

            srv.custom_request_handler = _mixed_handler
            s_bad = sess.submit(
                pb.request_pb2.Request(
                    handle=1,
                    prompt_tokens=[10],
                    phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                    streaming=True,
                    stop=pb.request_pb2.StopParams(end_id=2),
                ),
                validate=False,
            )
            s_good = sess.submit(
                pb.request_pb2.Request(
                    handle=2,
                    prompt_tokens=[10],
                    streaming=True,
                    stop=pb.request_pb2.StopParams(end_id=2),
                ),
                validate=False,
            )

            # Good handle completes normally despite sibling handle 1 failing FetchBlob NOT_FOUND.
            good_rows = [r async for r in s_good]
            assert len(good_rows) == 1
            assert good_rows[0].all_token_ids == [10, 11, 2]

            # Offending handle fails with phase-aware ERROR_CODE_INTERNAL (HTTP 500) and redacted endpoint.
            with pytest.raises(EngineRequestError) as bad_exc:
                _ = [r async for r in s_bad]
            assert bad_exc.value.code == pb.common_pb2.ERROR_CODE_INTERNAL
            assert bad_exc.value.http_status == HTTPStatus.INTERNAL_SERVER_ERROR
            assert bad_exc.value.retry_scope == pb.common_pb2.RETRY_SCOPE_NEW_DISAGG_ID
            assert endpoint not in str(bad_exc.value)

            # Session stays connected, advances consumed_frame_seq, and cancels non-terminal handle 1.
            assert sess.connected is True
            assert sess.consumed_frame_seq >= 1
            for _ in range(50):
                if any(any(c.handle == 1 for c in cb.cancels) for cb in srv.received_cancels):
                    break
                await asyncio.sleep(0.01)
            assert any(
                any(
                    c.handle == 1 and c.reason == pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED
                    for c in cb.cancels
                )
                for cb in srv.received_cancels
            )

            # Subsequent request on the same session still succeeds.
            srv.custom_request_handler = None
            s_after = sess.submit(
                pb.request_pb2.Request(
                    handle=3,
                    prompt_tokens=[10],
                    streaming=False,
                    stop=pb.request_pb2.StopParams(end_id=2),
                )
            )
            after_rows = [r async for r in s_after]
            assert after_rows[-1].all_token_ids == [10, 11, 12, 2]

            # Corrupt frame-level columnar bytes remain session-fatal (EngineProtocolError).
            bad_frame = pb.output_pb2.Frame(
                frame_seq=99,
                row_count=2,
                handles=struct.pack("<1Q", 3),  # truncated column for 2 rows
            )
            with pytest.raises(EngineProtocolError, match="Invalid columnar Frame"):
                await sess._apply_frame(bad_frame)

            await sess.close()
        finally:
            await channel.close()
            await srv.stop()

    asyncio.run(_run())


def test_session_lifecycle_concurrency_cancellation_and_phase_aware_retry_scope() -> None:
    """Verify phase-aware RetryScope, close() concurrency & cancellation cleanup, and reconnect() cancel propagation."""

    async def _run() -> None:
        class _DummyChannel:
            def stream_stream(self, *_a: object, **_kw: object) -> object:
                return lambda *_args, **_kwargs: None

            def unary_unary(self, *_a: object, **_kw: object) -> object:
                return lambda *_args, **_kwargs: None

            def unary_stream(self, *_a: object, **_kw: object) -> object:
                return lambda *_args, **_kwargs: None

            def stream_unary(self, *_a: object, **_kw: object) -> object:
                return lambda *_args, **_kwargs: None

        # 1) Phase-aware RetryScope in submit() for disconnected, engine_dead, and draining states.
        phase_to_expected = [
            (pb.common_pb2.PHASE_CONTEXT_ONLY, pb.common_pb2.RETRY_SCOPE_NEW_DISAGG_ID),
            (pb.common_pb2.PHASE_GENERATION_ONLY, pb.common_pb2.RETRY_SCOPE_FROM_PREFILL),
            (pb.common_pb2.PHASE_AGGREGATED, pb.common_pb2.RETRY_SCOPE_SAME_REQUEST),
        ]
        sc = SessionClient(_DummyChannel(), endpoint="127.0.0.1:0")  # type: ignore[arg-type]
        for phase, expected_scope in phase_to_expected:
            req = pb.request_pb2.Request(
                handle=1,
                prompt_tokens=[10],
                phase=phase,
                stop=pb.request_pb2.StopParams(end_id=2),
            )
            with pytest.raises(EngineRequestError) as disc_exc:
                sc.submit(req, validate=False)
            assert disc_exc.value.code == pb.common_pb2.ERROR_CODE_ENGINE_DEAD
            assert disc_exc.value.retry_scope == expected_scope

        sc._connected = True
        sc._state = SessionState(
            session_id=11,
            version_major=1,
            version_minor=1,
            limits=pb.session_pb2.SessionLimits(),
            host_clock_ns=0,
            engine_dead=True,
        )
        for phase, expected_scope in phase_to_expected:
            req = pb.request_pb2.Request(
                handle=2,
                prompt_tokens=[10],
                phase=phase,
                stop=pb.request_pb2.StopParams(end_id=2),
            )
            with pytest.raises(EngineRequestError) as dead_exc:
                sc.submit(req, validate=False)
            assert dead_exc.value.code == pb.common_pb2.ERROR_CODE_ENGINE_DEAD
            assert dead_exc.value.engine_fatal is True
            assert dead_exc.value.retry_scope == expected_scope

        sc._state.engine_dead = False
        sc._state.draining = True
        for phase, expected_scope in phase_to_expected:
            req = pb.request_pb2.Request(
                handle=3,
                prompt_tokens=[10],
                phase=phase,
                stop=pb.request_pb2.StopParams(end_id=2),
            )
            with pytest.raises(EngineRequestError) as drain_exc:
                sc.submit(req, validate=False)
            assert drain_exc.value.code == pb.common_pb2.ERROR_CODE_DRAINING
            assert drain_exc.value.retry_scope == expected_scope

        # 2) Concurrent close(cancel_inflight=True) + close(cancel_inflight=False) does not clobber
        #    CancelBatch(all=True, SHUTDOWN) because _lifecycle_lock serializes lifecycle transitions.
        sc_conc = SessionClient(_DummyChannel(), endpoint="127.0.0.1:0")  # type: ignore[arg-type]
        sc_conc._connected = True
        sc_conc._state = SessionState(
            session_id=12,
            version_major=1,
            version_minor=1,
            limits=pb.session_pb2.SessionLimits(),
            host_clock_ns=0,
        )
        sc_conc._flush_event = asyncio.Event()
        writes: list[ProtoMessage] = []
        entered_first = asyncio.Event()
        release_first = asyncio.Event()

        class _BlockingCall:
            def __init__(self) -> None:
                self.cancelled = False

            async def write(self, msg: ProtoMessage) -> None:
                writes.append(msg)
                if len(writes) == 1:
                    entered_first.set()
                    await release_first.wait()

            async def done_writing(self) -> None:
                return None

            def cancel(self) -> None:
                self.cancelled = True

        blocking_call = _BlockingCall()
        sc_conc._call = blocking_call
        inflight_s = RequestStream(sc_conc, 10, pb.common_pb2.PHASE_AGGREGATED)
        sc_conc._inflight[10] = inflight_s
        sc_conc._pending_cancels.append((9, pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED))
        sc_conc._flush_event.set()
        sc_conc._writer_task = asyncio.create_task(sc_conc._writer_loop())
        await asyncio.wait_for(entered_first.wait(), timeout=2.0)

        t_close1 = asyncio.create_task(sc_conc.close(cancel_inflight=True))
        await asyncio.sleep(0.02)
        t_close2 = asyncio.create_task(sc_conc.close(cancel_inflight=False))
        await asyncio.sleep(0.02)
        release_first.set()
        await asyncio.wait_for(asyncio.gather(t_close1, t_close2), timeout=2.0)

        cancel_batches = [
            m.cancel_batch for m in writes if m.WhichOneof("payload") == "cancel_batch"
        ]
        assert any(
            cb.all and cb.all_reason == pb.common_pb2.CANCEL_REASON_SHUTDOWN
            for cb in cancel_batches
        )
        assert blocking_call.cancelled is True
        assert sc_conc.connected is False
        assert sc_conc.inflight_count == 0

        # 3) External cancellation during close() still runs full cleanup in finally and re-raises CancelledError.
        sc_cancel = SessionClient(_DummyChannel(), endpoint="127.0.0.1:0")  # type: ignore[arg-type]
        sc_cancel._connected = True
        sc_cancel._state = SessionState(
            session_id=13,
            version_major=1,
            version_minor=1,
            limits=pb.session_pb2.SessionLimits(),
            host_clock_ns=0,
        )
        sc_cancel._flush_event = asyncio.Event()
        shm_loc = wire_codec.write_shm_bytes(b"cleanup-on-cancel")
        shm_path = wire_codec._shm_path_for_name(shm_loc.name)
        sc_cancel._blob_client.register_owned_shm(shm_loc, handle=20)
        sc_cancel._decoder._get_or_create_state(20, 0).token_ids.append(1)

        stuck_writer_entered = asyncio.Event()

        async def _stuck_writer() -> None:
            stuck_writer_entered.set()
            await asyncio.Event().wait()

        class _CancelTrackingCall:
            def __init__(self) -> None:
                self.cancelled = False

            async def done_writing(self) -> None:
                return None

            def cancel(self) -> None:
                self.cancelled = True

        cancel_call = _CancelTrackingCall()
        sc_cancel._call = cancel_call
        s_inflight_cancel = RequestStream(sc_cancel, 20, pb.common_pb2.PHASE_GENERATION_ONLY)
        sc_cancel._inflight[20] = s_inflight_cancel
        sc_cancel._writer_task = asyncio.create_task(_stuck_writer())
        await asyncio.wait_for(stuck_writer_entered.wait(), timeout=2.0)

        try:
            close_task = asyncio.create_task(sc_cancel.close(cancel_inflight=True))
            await asyncio.sleep(0.02)
            close_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await close_task

            assert sc_cancel.connected is False
            assert sc_cancel._call is None
            assert cancel_call.cancelled is True
            assert sc_cancel.inflight_count == 0
            assert sc_cancel._decoder.get_state(20, 0) is None
            assert not shm_path.exists()
            with pytest.raises(EngineRequestError) as fail_exc:
                await s_inflight_cancel.wait_accepted()
            assert fail_exc.value.retry_scope == pb.common_pb2.RETRY_SCOPE_FROM_PREFILL
        finally:
            wire_codec.unlink_shm(shm_loc)

        # 4) reconnect() propagates asyncio.CancelledError immediately without retrying and cancels half-open call.
        open_calls: list[_HandshakeBlockCall] = []

        class _HandshakeBlockCall:
            def __init__(self) -> None:
                self.cancelled = False
                self.read_entered = asyncio.Event()

            async def write(self, _msg: ProtoMessage) -> None:
                return None

            async def read(self) -> object:
                self.read_entered.set()
                await asyncio.Event().wait()
                return grpc.aio.EOF

            async def done_writing(self) -> None:
                return None

            def cancel(self) -> None:
                self.cancelled = True

        sc_rec = SessionClient(_DummyChannel(), endpoint="127.0.0.1:0")  # type: ignore[arg-type]

        def _make_handshake_call() -> _HandshakeBlockCall:
            c = _HandshakeBlockCall()
            open_calls.append(c)
            return c

        sc_rec._stub.Stream = _make_handshake_call  # type: ignore[assignment]
        rec_task = asyncio.create_task(sc_rec.reconnect(timeout=5.0, max_attempts=3, backoff_s=0.5))
        for _ in range(50):
            if open_calls and open_calls[0].read_entered.is_set():
                break
            await asyncio.sleep(0.01)
        assert len(open_calls) == 1
        rec_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await rec_task
        assert len(open_calls) == 1
        assert open_calls[0].cancelled is True
        assert sc_rec._call is None
        assert sc_rec.connected is False

    asyncio.run(_run())
