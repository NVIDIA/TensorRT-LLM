# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lightweight CPU test bootstrap and real loopback trtllm.engine.v1 mock server."""

from __future__ import annotations

import asyncio
import hashlib
import os
import sys
import time
import types
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path

# Stub top-level tensorrt_llm package before any subpackage import so CPU-only
# VMs without libtensorrt_llm.so / torch / numpy can import contracts & llmapi.engine_client.grpc cleanly.
_REPO_ROOT = str(Path(__file__).resolve().parents[5])
_PKG_DIR = os.path.join(_REPO_ROOT, "tensorrt_llm")
if "tensorrt_llm" not in sys.modules:
    _pkg = types.ModuleType("tensorrt_llm")
    _pkg.__path__ = [_PKG_DIR]
    _pkg.__version__ = "0.0.0-cpu-test"
    sys.modules["tensorrt_llm"] = _pkg

import grpc  # noqa: E402
from google.protobuf.message import Message as ProtoMessage  # noqa: E402
from grpc_health.v1 import health_pb2, health_pb2_grpc  # noqa: E402

from tensorrt_llm.contracts.engine.v1 import bindings as pb  # noqa: E402
from tensorrt_llm.contracts.engine.v1 import grpc_stubs, wire_codec  # noqa: E402


class MockTokenizer:
    """Minimal HF-like tokenizer for pure-CPU unit testing."""

    def __init__(
        self, vocab: dict[int, str] | None = None, *, eos_token_id: int = 2, bos_token_id: int = 1
    ) -> None:
        self._id_to_tok = vocab or {
            0: "<pad>",
            1: "<bos>",
            2: "<eos>",
            10: "Hello",
            11: " ",
            12: "world",
            13: "!",
            14: "STOP",
            15: "END",
            16: "foo",
            17: "bar",
            18: "<think>",
            19: "</think>",
            20: "A",
            21: "B",
            22: "C",
        }
        self._tok_to_id = {v: k for k, v in self._id_to_tok.items()}
        self.eos_token_id = eos_token_id
        self.bos_token_id = bos_token_id
        self.pad_token_id = 0
        self.vocab_size = len(self._id_to_tok)

    def __len__(self) -> int:
        return self.vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = [self.bos_token_id] if add_special_tokens else []
        i = 0
        while i < len(text):
            matched = False
            for tok, tid in sorted(self._tok_to_id.items(), key=lambda kv: -len(kv[0])):
                if tok and text.startswith(tok, i):
                    out.append(tid)
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                out.append(ord(text[i]) % 100 + 100)
                i += 1
        return out

    def decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = True,
        spaces_between_special_tokens: bool = True,
    ) -> str:
        specials = {0, 1, 2}
        parts = []
        for tid in token_ids:
            if skip_special_tokens and tid in specials:
                continue
            parts.append(self._id_to_tok.get(int(tid), f"<{tid}>"))
        return "".join(parts)


def make_full_capabilities(
    *,
    vocab_size: int = 16,
    eos_token_ids: list[int] | None = None,
    bos_token_id: int | None = 1,
    files_sha256: bytes = b"",
    max_seq_len: int = 4096,
    max_num_sequences: int = 8,
    max_beam_width: int = 4,
    enable_disagg: bool = True,
    disagg_phases: list[int] | None = None,
) -> ProtoMessage:
    """Build a complete CAP-01..21 Capabilities snapshot for trtllm.engine.v1 testing."""
    eos = eos_token_ids if eos_token_ids is not None else [2]
    tok_fp = pb.capabilities_pb2.TokenizerFingerprint(
        vocab_size=vocab_size,
        eos_token_ids=eos,
        files_sha256=files_sha256,
    )
    if bos_token_id is not None:
        tok_fp.bos_token_id = bos_token_id

    caps = pb.capabilities_pb2.Capabilities(
        model=pb.capabilities_pb2.ModelCapabilities(
            name="mock-llama",
            served_names=["mock-llama"],
            architecture="LlamaForCausalLM",
            engine_name="mock-engine",
            engine_build="test-v1.1",
            vocab_size=vocab_size,
            is_encoder_decoder=True,
            max_seq_len=max_seq_len,
            max_num_tokens=4096,
            max_batch_size=32,
            chunked_prefill=True,
            eos_token_ids=eos,
            bos_token_id=bos_token_id if bos_token_id is not None else 1,
            pad_token_id=0,
            stream_interval=1,
        ),
        tokenizer=tok_fp,
        sampling=pb.capabilities_pb2.SamplingCapabilities(
            max_num_sequences=max_num_sequences,
            temperature=pb.capabilities_pb2.FloatParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE, min_value=0.0, max_value=2.0
            ),
            top_k=pb.capabilities_pb2.Uint32ParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE, min_value=0, max_value=1000
            ),
            top_p=pb.capabilities_pb2.FloatParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE,
                min_value=0.0,
                max_value=1.0,
                min_exclusive=True,
            ),
            top_p_decay=pb.capabilities_pb2.FloatParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE,
                min_value=0.0,
                max_value=1.0,
                min_exclusive=True,
            ),
            top_p_min=pb.capabilities_pb2.FloatParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE,
                min_value=0.0,
                max_value=1.0,
                min_exclusive=True,
            ),
            top_p_reset_ids=pb.capabilities_pb2.Int32ParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY
            ),
            min_p=pb.capabilities_pb2.FloatParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE, min_value=0.0, max_value=1.0
            ),
            seed=pb.capabilities_pb2.Uint64ParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY
            ),
            seed_scope=pb.capabilities_pb2.SEED_SCOPE_PER_REQUEST,
            repetition_penalty=pb.capabilities_pb2.FloatParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE,
                min_value=0.0,
                min_exclusive=True,
            ),
            presence_penalty=pb.capabilities_pb2.FloatParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE, min_value=-2.0, max_value=2.0
            ),
            frequency_penalty=pb.capabilities_pb2.FloatParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE, min_value=-2.0, max_value=2.0
            ),
            prompt_ignore_length=pb.capabilities_pb2.Uint32ParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY
            ),
            no_repeat_ngram_size=pb.capabilities_pb2.Uint32ParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY
            ),
            logit_bias=pb.capabilities_pb2.LogitBiasCapability(supported=True, max_entries=300),
        ),
        beam=pb.capabilities_pb2.BeamCapabilities(
            max_beam_width=max_beam_width,
            beam_width=pb.capabilities_pb2.Uint32ParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE,
                min_value=1,
                max_value=max_beam_width,
            ),
            width_array=True,
            length_penalty=pb.capabilities_pb2.FloatParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE, min_value=0.0
            ),
            early_stopping=pb.capabilities_pb2.Int32ParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_VALUES, values=[-1, 0, 1, 2]
            ),
            diversity_rate=pb.capabilities_pb2.FloatParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY
            ),
        ),
        stop=pb.capabilities_pb2.StopCapabilities(
            min_tokens=pb.capabilities_pb2.Uint32ParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY
            ),
            max_sequences=32,
            max_sequence_len=32,
            bad_sequences=True,
            max_bad_sequences=32,
            max_bad_sequence_len=32,
        ),
        logprobs=pb.capabilities_pb2.LogprobsCapabilities(
            max_top_k=20,
            rank=True,
            prompt=pb.capabilities_pb2.PromptLogprobsCapability(
                supported=True,
                max_top_k=20,
                cached_prefix=pb.capabilities_pb2.PROMPT_LOGPROBS_CACHED_PREFIX_PARTIAL,
            ),
            modes=[pb.request_pb2.LOGPROBS_MODE_RAW, pb.request_pb2.LOGPROBS_MODE_PROCESSED],
        ),
        outputs=pb.capabilities_pb2.OutputTensorCapabilities(
            context_logits=True,
            generation_logits=True,
            encoder_output=True,
            routed_experts=True,
            additional_names=[
                pb.capabilities_pb2.AdditionalOutputSpec(
                    name="ctx_hidden",
                    axis=pb.capabilities_pb2.ADDITIONAL_OUTPUT_AXIS_CONTEXT,
                    dtype=pb.common_pb2.DTYPE_F32,
                ),
                pb.capabilities_pb2.AdditionalOutputSpec(
                    name="gen_hidden",
                    axis=pb.capabilities_pb2.ADDITIONAL_OUTPUT_AXIS_GENERATION,
                    dtype=pb.common_pb2.DTYPE_F32,
                ),
            ],
        ),
        metrics=pb.capabilities_pb2.MetricsCapabilities(
            perf=True,
            time_breakdown=True,
            decoding_stats=True,
            forced_perf=False,
            iteration_stats=True,
            iteration_stats_max=64,
            request_stats=True,
        ),
        proc=pb.capabilities_pb2.ProcessorCapabilities(
            registered_names=["my_batch_proc", "watermark_proc"],
        ),
        guided=pb.capabilities_pb2.GuidedDecodingCapabilities(
            kinds=[
                pb.capabilities_pb2.GUIDED_DECODING_KIND_JSON_SCHEMA,
                pb.capabilities_pb2.GUIDED_DECODING_KIND_JSON_OBJECT,
                pb.capabilities_pb2.GUIDED_DECODING_KIND_REGEX,
                pb.capabilities_pb2.GUIDED_DECODING_KIND_EBNF_GRAMMAR,
                pb.capabilities_pb2.GUIDED_DECODING_KIND_STRUCTURAL_TAG,
                pb.capabilities_pb2.GUIDED_DECODING_KIND_CHOICE,
            ],
            backend="xgrammar",
        ),
        lora=pb.capabilities_pb2.LoraCapabilities(
            supported=True,
            max_loras=8,
            path_loading=True,
            preload=True,
            formats=[pb.common_pb2.LORA_FORMAT_HF, pb.common_pb2.LORA_FORMAT_NEMO],
        ),
        mm=pb.capabilities_pb2.MultimodalCapabilities(
            modes=[
                pb.request_pb2.MULTIMODAL_MODE_MEDIA,
                pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
            ],
            modalities=[
                pb.common_pb2.MODALITY_IMAGE,
                pb.common_pb2.MODALITY_VIDEO,
                pb.common_pb2.MODALITY_AUDIO,
            ],
            media_sources=[
                pb.capabilities_pb2.MEDIA_SOURCE_KIND_URL,
                pb.capabilities_pb2.MEDIA_SOURCE_KIND_DATA,
                pb.capabilities_pb2.MEDIA_SOURCE_KIND_BLOB,
            ],
            model_input_names=[
                pb.capabilities_pb2.ModelInputSpec(
                    path="image.pixel_values",
                    kind=pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_TENSOR,
                    dtype=pb.common_pb2.DTYPE_F32,
                    rank=2,
                ),
                pb.capabilities_pb2.ModelInputSpec(
                    path="image.grid_thw",
                    kind=pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_I64_LIST,
                ),
                pb.capabilities_pb2.ModelInputSpec(
                    path="video.fps",
                    kind=pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_F64,
                ),
                pb.capabilities_pb2.ModelInputSpec(
                    path="image.is_cropped",
                    kind=pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_BOOL,
                ),
                pb.capabilities_pb2.ModelInputSpec(
                    path="image.tile_count",
                    kind=pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_I64,
                ),
                pb.capabilities_pb2.ModelInputSpec(
                    path="image.layout",
                    kind=pb.capabilities_pb2.MODEL_INPUT_VALUE_KIND_STRING,
                ),
            ],
            item_metadata=False,
            precomputed_embeddings=True,
            max_items=8,
            image_routing_version=1,
        ),
        sched=pb.capabilities_pb2.SchedulingCapabilities(
            priority=pb.capabilities_pb2.PriorityCapability(supported=True, effective=True),
            dp_targeting=True,
            agent_hierarchy=True,
            subagent_affinity=True,
            conversation_id=True,
            queue_age=True,
        ),
        kv=pb.capabilities_pb2.KvCapabilities(
            tokens_per_block=32,
            total_blocks=1024,
            host_blocks=256,
            block_reuse=True,
            hash_algo="sha256",
            events=pb.capabilities_pb2.KvEventsCapability(
                mode=pb.capabilities_pb2.KV_EVENTS_MODE_BOTH,
                buffer_max=1024,
                sources=[
                    pb.capabilities_pb2.KvEventSourceInfo(
                        transport="zmq",
                        encoding="msgpack",
                        schema_version=1,
                        endpoint="tcp://127.0.0.1:5557",
                        topic="kv",
                        dp_rank=0,
                    )
                ],
            ),
            cache_salt=True,
            retention=True,
            hints=pb.capabilities_pb2.KvHintsCapability(versions=["0.1"], max_bytes=65536),
        ),
        parallel=pb.capabilities_pb2.ParallelCapabilities(
            tp=1, pp=1, cp=1, ep=1, attention_dp_size=2, attention_dp_enabled=True
        ),
        tensor=pb.capabilities_pb2.TensorCapabilities(
            deliveries=[
                pb.common_pb2.TENSOR_DELIVERY_INLINE,
                pb.common_pb2.TENSOR_DELIVERY_SHM,
                pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
            ],
            max_inline_bytes=1024,
            blob_ttl_ms=60000,
            session_blob_quota_bytes=64 << 20,
            host_blob_quota_bytes=256 << 20,
        ),
        trace=pb.capabilities_pb2.TraceCapabilities(engine_spans=True),
        admin=pb.capabilities_pb2.AdminCapabilities(
            profile=True,
            sleep_wakeup=True,
            update_weights=True,
            reset_prefix_cache=True,
            truncate_kv=True,
            memory_status=True,
            memory_report=True,
        ),
        ext=pb.capabilities_pb2.ExtensionCapabilities(
            namespaces=[
                pb.capabilities_pb2.ExtensionNamespaceSpec(
                    ext_namespace="mm.io",
                    keys=[
                        pb.capabilities_pb2.ExtensionKeySpec(
                            key="video.num_frames",
                            kind=pb.common_pb2.TYPED_VALUE_KIND_I64,
                        ),
                        pb.capabilities_pb2.ExtensionKeySpec(
                            key="image.resize",
                            kind=pb.common_pb2.TYPED_VALUE_KIND_BOOL,
                        ),
                    ],
                ),
                pb.capabilities_pb2.ExtensionNamespaceSpec(
                    ext_namespace="mm.processor",
                    keys=[
                        pb.capabilities_pb2.ExtensionKeySpec(
                            key="do_rescale",
                            kind=pb.common_pb2.TYPED_VALUE_KIND_BOOL,
                        ),
                    ],
                ),
            ],
            max_bytes=4096,
        ),
        spec=pb.capabilities_pb2.SpeculativeCapabilities(
            mode=pb.capabilities_pb2.SPECULATIVE_MODE_NONE, max_draft_len=0
        ),
    )

    if enable_disagg:
        caps.disagg.CopyFrom(
            pb.capabilities_pb2.DisaggCapabilities(
                instance_id="mock-ctx-inst-0",
                phases=disagg_phases
                or [
                    pb.common_pb2.PHASE_AGGREGATED,
                    pb.common_pb2.PHASE_CONTEXT_ONLY,
                    pb.common_pb2.PHASE_GENERATION_ONLY,
                ],
                schedule_styles=[
                    pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                    pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
                ],
                transfer_backend="nixl",
                rendezvous=[
                    pb.disagg_pb2.RendezvousTicket(
                        ctx_instance_id="mock-ctx-inst-0",
                        transfer_backend="nixl",
                        attention_dp_rank=0,
                        endpoint="10.0.0.1:9001",
                        issued_at_unix_ms=int(time.time() * 1000),
                        ttl_ms=60000,
                    )
                ],
                handoff_ttl_ms=60000,
                kv_transfer_timeout_ms=60000,
                gen_max_wait_ms=90000,
                supports_release=False,
                max_beam_width=max_beam_width,
                max_num_sequences=1,
                first_gen_logits=True,
                remote_tail=True,
                multimodal_pd=True,
                queue_age=True,
                routed_experts=True,
                max_handoff_bytes=1 << 20,
                digest_versions=[1],
                uses_engine_state=True,
                ctx_forces_single_token=True,
                integrity=pb.capabilities_pb2.IntegrityCapability(
                    scheme=pb.capabilities_pb2.INTEGRITY_SCHEME_NONE
                ),
            )
        )
    return caps


CustomRequestHandler = Callable[
    [ProtoMessage, ProtoMessage | None, Callable[[ProtoMessage], Awaitable[None]], list[int]],
    Awaitable[None],
]


class MockEngineGrpcServer(
    grpc_stubs.SessionServiceServicer,
    grpc_stubs.ControlServiceServicer,
    grpc_stubs.BlobServiceServicer,
    health_pb2_grpc.HealthServicer,
):
    """Loopback trtllm.engine.v1 gRPC server covering Session, Control(13), Blob(3), Health(P-1)."""

    def __init__(
        self, capabilities: ProtoMessage | None = None, limits: ProtoMessage | None = None
    ) -> None:
        self.capabilities = capabilities or make_full_capabilities()
        self.limits = limits or pb.session_pb2.SessionLimits(
            max_rows_per_frame=64,
            max_frame_bytes=4 << 20,
            max_inflight_requests=128,
            max_submit_batch=16,
            max_submit_bytes=4 << 20,
            max_request_bytes=1 << 20,
            max_inline_tensor_bytes=1024,
            progress_interval_frames=2,
            merge_unconsumed_frames=8,
            merge_unconsumed_bytes=1 << 20,
            session_soft_unconsumed_bytes=2 << 20,
            session_hard_unconsumed_bytes=4 << 20,
            session_stall_timeout_ms=2000,
            session_blob_quota_bytes=64 << 20,
            progress_interval_ms=80,
        )
        self.health_state = pb.control_pb2.HEALTH_STATE_SERVING
        self.received_batches: list[ProtoMessage] = []
        self.received_cancels: list[ProtoMessage] = []
        self.received_progress: list[int] = []
        self.received_admin: list[ProtoMessage] = []
        self.loras: dict[int, ProtoMessage] = {}
        self.blobs: dict[int, bytes] = {}
        self._next_blob_id = 1
        self._next_session_id = 100
        self.released_blobs_calls: list[ProtoMessage] = []
        self.kv_events: list[ProtoMessage] = []
        self.iter_stats: list[ProtoMessage] = []
        self.transceiver_state: bytes = b"mock-transceiver-state-v1"
        self.memory_report_json: list[str] = ['{"rank":0,"allocated_bytes":1024}']
        self.custom_request_handler: CustomRequestHandler | None = None
        self.disconnect_mode: str | None = None  # "slow_consumer" | "engine_dead" | None
        self.reject_handles: dict[int, ProtoMessage] = {}
        self.server: grpc.aio.Server | None = None
        self.endpoint: str = ""

    async def start(self) -> str:
        self.server = grpc.aio.server()
        grpc_stubs.add_SessionServiceServicer_to_server(self, self.server)
        grpc_stubs.add_ControlServiceServicer_to_server(self, self.server)
        grpc_stubs.add_BlobServiceServicer_to_server(self, self.server)
        health_pb2_grpc.add_HealthServicer_to_server(self, self.server)
        port = self.server.add_insecure_port("127.0.0.1:0")
        await self.server.start()
        self.endpoint = f"127.0.0.1:{port}"
        return self.endpoint

    async def stop(self) -> None:
        if self.server is not None:
            await self.server.stop(grace=0.5)
            self.server = None

    # --- P-1 grpc.health.v1 ---------------------------------------------------

    async def Check(
        self, request: health_pb2.HealthCheckRequest, context: grpc.aio.ServicerContext
    ) -> health_pb2.HealthCheckResponse:
        svc = request.service
        if svc == "liveness":
            serving = self.health_state != pb.control_pb2.HEALTH_STATE_DEAD
        elif svc in ("", "readiness", "inference"):
            serving = self.health_state in (
                pb.control_pb2.HEALTH_STATE_SERVING,
                pb.control_pb2.HEALTH_STATE_DEGRADED,
            )
        else:
            await context.abort(grpc.StatusCode.NOT_FOUND, f"unknown service {svc}")
            return health_pb2.HealthCheckResponse()
        status = (
            health_pb2.HealthCheckResponse.SERVING
            if serving
            else health_pb2.HealthCheckResponse.NOT_SERVING
        )
        return health_pb2.HealthCheckResponse(status=status)

    # --- ControlService (13 RPCs) ---------------------------------------------

    async def GetInfo(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        return pb.control_pb2.GetInfoResponse(
            capabilities=self.capabilities,
            server=pb.control_pb2.ServerRuntimeInfo(
                version=pb.common_pb2.ProtocolVersion(
                    major=pb.PROTOCOL_MAJOR, minor=pb.PROTOCOL_MINOR
                ),
                host_build="mock-host-1.1",
                started_at_unix_ms=int(time.time() * 1000),
                host_clock_ns=time.monotonic_ns(),
                startup_metrics_ms={"model_load_ms": 12.5},
            ),
        )

    async def Health(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        return pb.control_pb2.HealthResponse(
            state=self.health_state,
            checks=[
                pb.control_pb2.HealthCheckItem(name="executor_loop", ok=True, message="ok"),
                pb.control_pb2.HealthCheckItem(name="adapter", ok=True, message="ok"),
            ],
            active_handoffs=0,
        )

    async def GetLoad(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        now_ns = time.time_ns()
        return pb.control_pb2.LoadInfo(
            running_requests=2,
            queued_requests=1,
            inflight_handles=3,
            kv_blocks_used=128,
            kv_blocks_total=1024,
            running_tokens=512,
            waiting_tokens=64,
            prefill_batch_size=1,
            decode_batch_size=1,
            per_dp_rank=[
                pb.control_pb2.DpRankLoad(
                    dp_rank=0,
                    running_requests=2,
                    queued_requests=1,
                    kv_blocks_used=128,
                    kv_blocks_total=1024,
                    sampled_at_unix_nanos=now_ns,
                )
            ],
            sampled_at_unix_nanos=now_ns,
        )

    async def GetKvCapacity(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        return pb.control_pb2.KvCapacityResponse(
            max_blocks=1024, tokens_per_block=32, max_tokens=32768, host_blocks=256
        )

    async def GetIterationStats(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        since = request.since_iter if request.HasField("since_iter") else None
        stats = [s for s in self.iter_stats if since is None or s.iter > since]
        if request.max_count > 0:
            stats = stats[: request.max_count]
        return pb.control_pb2.GetIterationStatsResponse(stats=stats)

    async def SubscribeKvEvents(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> AsyncIterator[ProtoMessage]:
        from_id = request.from_event_id if request.HasField("from_event_id") else None
        evs = [e for e in self.kv_events if from_id is None or e.event_id > from_id]
        yield pb.stats_pb2.KvEventBatch(events=evs, truncated=False)

    async def GetKvEvents(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        evs = list(self.kv_events)
        if request.max_count > 0:
            evs = evs[: request.max_count]
        return pb.stats_pb2.KvEventBatch(events=evs, truncated=False)

    async def ReleaseHandoffs(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        results = [
            pb.control_pb2.ReleaseHandoffResult(
                key=k, status=pb.control_pb2.RELEASE_HANDOFF_STATUS_RELEASED
            )
            for k in request.items
        ]
        return pb.control_pb2.ReleaseHandoffsResponse(results=results)

    async def GetTransceiverState(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        return pb.control_pb2.GetTransceiverStateResponse(state=self.transceiver_state)

    async def LoraLoad(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        adapter = request.adapter
        existing = self.loras.get(adapter.adapter_id)
        if existing is not None and existing.path != adapter.path:
            await context.abort(grpc.StatusCode.ALREADY_EXISTS, "lora conflict")
        self.loras[adapter.adapter_id] = adapter
        return pb.control_pb2.LoraLoadResponse(adapter=adapter)

    async def LoraUnload(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        self.loras.pop(request.adapter_id, None)
        return pb.control_pb2.LoraUnloadResponse()

    async def LoraList(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        return pb.control_pb2.LoraListResponse(adapters=list(self.loras.values()))

    async def Admin(self, request: ProtoMessage, context: grpc.aio.ServicerContext) -> ProtoMessage:
        self.received_admin.append(request)
        cmd = request.WhichOneof("command")
        if cmd == "get_memory_status":
            return pb.control_pb2.AdminResponse(
                message="ok",
                memory_status=pb.control_pb2.RuntimeMemoryStatusInfo(
                    state=pb.control_pb2.RUNTIME_MEMORY_STATE_RUNNING,
                    parked_tags=[],
                ),
            )
        if cmd == "get_memory_report":
            return pb.control_pb2.AdminResponse(
                message="ok",
                memory_report=pb.control_pb2.MemoryReportInfo(
                    reports_json=list(self.memory_report_json),
                ),
            )
        return pb.control_pb2.AdminResponse(message=f"ok:{cmd}")

    # --- BlobService (3 RPCs) -------------------------------------------------

    async def FetchBlob(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> AsyncIterator[ProtoMessage]:
        data = self.blobs.get(request.blob_id)
        if data is None:
            await context.abort(grpc.StatusCode.NOT_FOUND, f"blob {request.blob_id} not found")
            return
        start = int(request.offset)
        end = start + int(request.length) if request.length > 0 else len(data)
        sliced = data[start:end]
        chunk_sz = max(1, len(sliced) // 2) if len(sliced) > 8 else max(1, len(sliced))
        digest = hashlib.sha256(sliced).digest()
        if not sliced:
            yield pb.control_pb2.BlobChunk(data=b"", offset=start, eof=True, digest=digest)
            return
        pos = 0
        while pos < len(sliced):
            part = sliced[pos : pos + chunk_sz]
            eof = pos + len(part) >= len(sliced)
            yield pb.control_pb2.BlobChunk(
                data=part,
                offset=start + pos,
                eof=eof,
                digest=digest if eof else b"",
            )
            pos += len(part)

    async def UploadBlob(
        self, request_iterator: AsyncIterator[ProtoMessage], context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        header = None
        buf = bytearray()
        async for req in request_iterator:
            kind = req.WhichOneof("payload")
            if kind == "header":
                header = req.header
            elif kind == "chunk":
                buf.extend(req.chunk)
        raw = bytes(buf)
        if header is not None and header.digest:
            if hashlib.sha256(raw).digest() != bytes(header.digest):
                await context.abort(grpc.StatusCode.DATA_LOSS, "digest mismatch")
        bid = self._next_blob_id
        self._next_blob_id += 1
        self.blobs[bid] = raw
        return pb.control_pb2.UploadBlobResponse(
            blob=pb.common_pb2.BlobLocation(
                blob_id=bid,
                size=len(raw),
                digest=hashlib.sha256(raw).digest(),
            )
        )

    async def ReleaseBlobs(
        self, request: ProtoMessage, context: grpc.aio.ServicerContext
    ) -> ProtoMessage:
        self.released_blobs_calls.append(request)
        cnt = 0
        for bid in request.blob_ids:
            if self.blobs.pop(bid, None) is not None:
                cnt += 1
        return pb.control_pb2.ReleaseBlobsResponse(released_count=cnt)

    # --- SessionService.Stream ------------------------------------------------

    async def Stream(
        self, request_iterator: AsyncIterator[ProtoMessage], context: grpc.aio.ServicerContext
    ) -> None:
        first = await request_iterator.__anext__()
        if first.WhichOneof("payload") != "open":
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "expected SessionOpen first")
            return
        sid = self._next_session_id
        self._next_session_id += 1
        eff_minor = min(first.open.version.minor, pb.PROTOCOL_MINOR)
        await context.write(
            pb.session_pb2.ServerMessage(
                accepted=pb.session_pb2.SessionAccepted(
                    version=pb.common_pb2.ProtocolVersion(major=pb.PROTOCOL_MAJOR, minor=eff_minor),
                    session_id=sid,
                    capabilities=self.capabilities,
                    limits=self.limits,
                    host_clock_ns=time.monotonic_ns(),
                )
            )
        )

        frame_seq = [0]
        batch_seq = 0
        active_tasks: dict[int, asyncio.Task[None]] = {}
        write_lock = asyncio.Lock()

        async def send_msg(msg: ProtoMessage) -> None:
            async with write_lock:
                await context.write(msg)

        async def handle_default_request(
            req: ProtoMessage, ack_to_piggyback: ProtoMessage | None
        ) -> None:
            if self.custom_request_handler is not None:
                await self.custom_request_handler(req, ack_to_piggyback, send_msg, frame_seq)
                return

            if req.phase == pb.common_pb2.PHASE_CONTEXT_ONLY:
                kv = pb.disagg_pb2.KvHandoff(
                    disagg_request_id=req.disagg.request_id or 7777,
                    ctx_instance_id="mock-ctx-inst-0",
                    ctx_engine_request_id=9001,
                    ctx_dp_rank=0,
                    ctx_endpoint="10.0.0.1:9001",
                    transfer_backend="nixl",
                    opaque_state=b"opaque-bytes-123",
                    schedule_style=req.disagg.schedule_style,
                    first_gen_tokens=[10],
                )
                signed = wire_codec.sign_handoff(kv, key=None, key_id="")
                frame_seq[0] += 1
                row = wire_codec.FrameRow(
                    handle=req.handle,
                    seq=0,
                    tokens=[],
                    finish=pb.common_pb2.FINISH_REASON_CONTEXT_DONE,
                    row_flags=(
                        wire_codec.ROW_FLAG_FIRST_ROW
                        | wire_codec.ROW_FLAG_SEQ_FINAL
                        | wire_codec.ROW_FLAG_REQUEST_DONE
                        | wire_codec.ROW_FLAG_HAS_EXTRA
                    ),
                    cached_tokens=2,
                    extra=pb.output_pb2.RowExtra(
                        prompt_info=pb.output_pb2.PromptInfo(
                            engine_request_id=9001,
                            prompt_len=len(req.prompt_tokens),
                            max_tokens=1,
                        ),
                        final_info=pb.output_pb2.FinalInfo(
                            usage=pb.output_pb2.Usage(
                                prompt_tokens=len(req.prompt_tokens),
                                completion_tokens=0,
                                cached_tokens=2,
                            ),
                            prefill_usage=pb.common_pb2.PrefillUsage(
                                prompt_tokens=len(req.prompt_tokens),
                                cached_tokens=2,
                            ),
                            decoding=pb.output_pb2.DecodingStats(
                                decoding_iter=1, avg_decoded_tokens_per_iter=1.0
                            ),
                        ),
                        handoff=signed,
                    ),
                )
                acks = [ack_to_piggyback] if ack_to_piggyback is not None else []
                frame = wire_codec.encode_frame(
                    [row], frame_seq=frame_seq[0], iter_first=1, acks=acks
                )
                await send_msg(pb.session_pb2.ServerMessage(frame=frame))
                return

            num_seqs = max(
                1, int(req.sampling.num_sequences or 1), int(req.sampling.beam_width or 1)
            )
            toks_to_emit = [10, 11, 12]
            finish_reason = pb.common_pb2.FINISH_REASON_END_ID
            stop_idx = wire_codec.NO_STOP_INDEX
            if req.stop.sequences:
                toks_to_emit = [10, 11] + list(req.stop.sequences[0].tokens)
                finish_reason = pb.common_pb2.FINISH_REASON_STOP_SEQUENCE
                stop_idx = 0
            else:
                toks_to_emit.append(req.stop.end_id)

            if req.streaming:
                first_acks = [ack_to_piggyback] if ack_to_piggyback is not None else []
                for step_i, tok in enumerate(toks_to_emit):
                    is_first = step_i == 0
                    is_last = step_i == len(toks_to_emit) - 1
                    rows = []
                    for s in range(num_seqs):
                        flags = wire_codec.ROW_FLAG_HAS_CUM_LOGPROB
                        if is_first:
                            flags |= wire_codec.ROW_FLAG_FIRST_ROW
                        if is_last:
                            flags |= wire_codec.ROW_FLAG_SEQ_FINAL
                            if s == num_seqs - 1:
                                flags |= wire_codec.ROW_FLAG_REQUEST_DONE
                        extra = None
                        if is_first or is_last:
                            extra = pb.output_pb2.RowExtra()
                            if is_first and s == 0:
                                extra.prompt_info.CopyFrom(
                                    pb.output_pb2.PromptInfo(
                                        engine_request_id=req.handle + 1000,
                                        prompt_len=len(req.prompt_tokens),
                                        max_tokens=req.stop.max_tokens or 32,
                                    )
                                )
                            if is_last:
                                extra.final_info.CopyFrom(
                                    pb.output_pb2.FinalInfo(
                                        usage=pb.output_pb2.Usage(
                                            prompt_tokens=len(req.prompt_tokens),
                                            completion_tokens=len(toks_to_emit),
                                            cached_tokens=1,
                                        ),
                                        decoding=pb.output_pb2.DecodingStats(
                                            decoding_iter=len(toks_to_emit),
                                            avg_decoded_tokens_per_iter=1.0,
                                        ),
                                    )
                                )
                        rows.append(
                            wire_codec.FrameRow(
                                handle=req.handle,
                                seq=s,
                                tokens=[tok],
                                finish=finish_reason
                                if is_last
                                else pb.common_pb2.FINISH_REASON_NOT_FINISHED,
                                row_flags=flags,
                                stop_index=stop_idx if is_last else wire_codec.NO_STOP_INDEX,
                                cum_logprob=-0.5 * (step_i + 1) - 0.1 * s,
                                cached_tokens=1,
                                extra=extra,
                            )
                        )
                    frame_seq[0] += 1
                    frame = wire_codec.encode_frame(
                        rows,
                        frame_seq=frame_seq[0],
                        iter_first=step_i + 1,
                        acks=first_acks if is_first else (),
                    )
                    await send_msg(pb.session_pb2.ServerMessage(frame=frame))
                    await asyncio.sleep(0.002)
            else:
                rows = []
                for s in range(num_seqs):
                    flags = (
                        wire_codec.ROW_FLAG_FIRST_ROW
                        | wire_codec.ROW_FLAG_SEQ_FINAL
                        | wire_codec.ROW_FLAG_HAS_CUM_LOGPROB
                    )
                    if s == num_seqs - 1:
                        flags |= wire_codec.ROW_FLAG_REQUEST_DONE
                    extra = pb.output_pb2.RowExtra(
                        final_info=pb.output_pb2.FinalInfo(
                            usage=pb.output_pb2.Usage(
                                prompt_tokens=len(req.prompt_tokens),
                                completion_tokens=len(toks_to_emit),
                                cached_tokens=1,
                            ),
                            decoding=pb.output_pb2.DecodingStats(
                                decoding_iter=len(toks_to_emit),
                                avg_decoded_tokens_per_iter=1.0,
                            ),
                        )
                    )
                    if s == 0:
                        extra.prompt_info.CopyFrom(
                            pb.output_pb2.PromptInfo(
                                engine_request_id=req.handle + 1000,
                                prompt_len=len(req.prompt_tokens),
                                max_tokens=req.stop.max_tokens or 32,
                            )
                        )
                    rows.append(
                        wire_codec.FrameRow(
                            handle=req.handle,
                            seq=s,
                            tokens=list(toks_to_emit),
                            finish=finish_reason,
                            row_flags=flags,
                            stop_index=stop_idx,
                            cum_logprob=-1.0 * (num_seqs - s),
                            cached_tokens=1,
                            extra=extra,
                        )
                    )
                frame_seq[0] += 1
                acks = [ack_to_piggyback] if ack_to_piggyback is not None else []
                frame = wire_codec.encode_frame(
                    rows, frame_seq=frame_seq[0], iter_first=1, acks=acks
                )
                await send_msg(pb.session_pb2.ServerMessage(frame=frame))

        try:
            async for cmsg in request_iterator:
                kind = cmsg.WhichOneof("payload")
                if kind == "submit_batch":
                    batch_seq += 1
                    sb = cmsg.submit_batch
                    self.received_batches.append(sb)
                    if sb.consumed_frame_seq:
                        self.received_progress.append(int(sb.consumed_frame_seq))

                    if self.disconnect_mode == "slow_consumer":
                        await context.abort(
                            grpc.StatusCode.UNAVAILABLE, "slow consumer hard limit exceeded"
                        )
                        return
                    if self.disconnect_mode == "engine_dead":
                        await context.abort(grpc.StatusCode.INTERNAL, "engine crashed")
                        return

                    rejected = []
                    accepted_reqs = []
                    for idx, req in enumerate(sb.requests):
                        if req.handle in self.reject_handles:
                            rejected.append(
                                pb.common_pb2.RejectedRequest(
                                    index=idx,
                                    handle=req.handle,
                                    error=self.reject_handles[req.handle],
                                )
                            )
                        else:
                            accepted_reqs.append(req)
                    ack = pb.common_pb2.SubmitAck(batch_seq=batch_seq, rejected=rejected)
                    if not accepted_reqs:
                        await send_msg(pb.session_pb2.ServerMessage(submit_ack=ack))
                    else:
                        for i, req in enumerate(accepted_reqs):
                            t = asyncio.create_task(
                                handle_default_request(req, ack if i == 0 else None)
                            )
                            active_tasks[req.handle] = t

                elif kind == "cancel_batch":
                    cb = cmsg.cancel_batch
                    self.received_cancels.append(cb)
                    if cb.consumed_frame_seq:
                        self.received_progress.append(int(cb.consumed_frame_seq))
                    targets = (
                        list(active_tasks.keys())
                        if cb.all
                        else [item.handle for item in cb.cancels]
                    )
                    for h in targets:
                        task = active_tasks.pop(h, None)
                        if task is not None and not task.done():
                            task.cancel()
                        frame_seq[0] += 1
                        row = wire_codec.FrameRow(
                            handle=h,
                            seq=0,
                            tokens=[],
                            finish=pb.common_pb2.FINISH_REASON_CANCELLED,
                            row_flags=(
                                wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE
                            ),
                            extra=pb.output_pb2.RowExtra(
                                final_info=pb.output_pb2.FinalInfo(
                                    usage=pb.output_pb2.Usage(prompt_tokens=1, completion_tokens=0),
                                    decoding=pb.output_pb2.DecodingStats(decoding_iter=0),
                                    cancel_reason=(
                                        cb.all_reason
                                        if cb.all
                                        else pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED
                                    ),
                                )
                            ),
                        )
                        frame = wire_codec.encode_frame([row], frame_seq=frame_seq[0], iter_first=1)
                        await send_msg(pb.session_pb2.ServerMessage(frame=frame))

                elif kind == "progress":
                    self.received_progress.append(int(cmsg.progress.consumed_frame_seq))
        finally:
            for t in active_tasks.values():
                if not t.done():
                    t.cancel()
