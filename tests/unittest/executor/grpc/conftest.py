# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pytest conftest and shared FakeLLM helpers for trtllm.engine.v1 CPU unit tests."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import queue
import struct
import sys
import time
import types
from collections.abc import AsyncIterator, Callable, Coroutine, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from google.protobuf.message import Message as ProtoMessage

if TYPE_CHECKING:
    import grpc

    from tensorrt_llm.executor.grpc import EngineGrpcServer

_T = TypeVar("_T")


def ensure_tensorrt_llm_stub() -> None:
    """Stub top-level tensorrt_llm package when running without libtensorrt_llm.so."""
    if "tensorrt_llm" not in sys.modules:
        repo_root = Path(__file__).resolve().parents[4]
        pkg = types.ModuleType("tensorrt_llm")
        pkg.__path__ = [str(repo_root / "tensorrt_llm")]
        pkg.__version__ = "0.0.0-cpu-test"
        sys.modules["tensorrt_llm"] = pkg


ensure_tensorrt_llm_stub()

from tensorrt_llm.contracts.engine.v1 import bindings as pb  # noqa: E402


@dataclasses.dataclass
class FakeOutput:
    index: int = 0
    token_ids: list[int] = dataclasses.field(default_factory=list)
    finish_reason: str | int | None = None
    stop_index: int | None = None
    replace_from: int | None = None
    cumulative_logprob: float | None = None
    logprobs: list[object] | None = None
    prompt_logprobs: list[object] | None = None
    prompt_logprobs_start: int = 0
    generation_logits: object = None
    generation_logits_diff: object = None
    additional_context_outputs: dict[str, object] | None = None
    additional_generation_outputs: dict[str, object] | None = None
    routed_experts: object = None
    disaggregated_params: object = None
    request_perf_metrics: object = None
    time_breakdown: object = None
    _spec_dec_counters: object = None
    cached_tokens: int = 0
    decoding_iter: int = 0
    diag: dict[str, object] | None = None


@dataclasses.dataclass
class FakeResult:
    outputs: list[FakeOutput] = dataclasses.field(default_factory=list)
    prompt_token_ids: list[int] = dataclasses.field(default_factory=list)
    finished: bool = False
    error: object = None
    iter: int = 0
    decoding_iter: int = 0
    cached_tokens: int = 0
    avg_decoded_tokens_per_iter: float | None = None
    context_logits: object = None
    encoder_output: object = None
    prompt_logprobs: list[object] | None = None
    per_pos_drafted: list[int] | None = None
    per_pos_accepted: list[int] | None = None
    spec_dec_totals: tuple[int, int] | None = None
    time_breakdown_metrics: dict[str, object] | None = None


class FakeTokenizer:
    """Minimal HuggingFace-compatible tokenizer for fingerprint tests."""

    def __init__(
        self, vocab_size: int = 1000, eos_token_id: int = 2, bos_token_id: int = 1
    ) -> None:
        self._vocab_size = vocab_size
        self.eos_token_id = eos_token_id
        self.bos_token_id = bos_token_id
        self.pad_token_id = 0

    def __len__(self) -> int:
        return self._vocab_size


class FakeRequestHandle:
    """Async iterable engine handle yielding scripted or generated FakeResults."""

    def __init__(
        self,
        steps: list[FakeResult],
        *,
        step_delay_s: float = 0.0,
        gate: asyncio.Event | None = None,
    ) -> None:
        self._steps = list(steps)
        self._step_delay_s = step_delay_s
        self._gate = gate
        self.aborted = False

    def abort(self) -> None:
        self.aborted = True

    async def aresult(self) -> FakeResult:
        last = FakeResult(finished=True)
        async for step in self:
            last = step
        return last

    async def __aiter__(self) -> AsyncIterator[FakeResult]:
        for step in self._steps:
            if self.aborted:
                return
            if self._gate is not None:
                await self._gate.wait()
            if self.aborted:
                return
            if self._step_delay_s > 0:
                await asyncio.sleep(self._step_delay_s)
            if self.aborted:
                return
            yield step


def make_raw_tensor_dict(
    dtype: int, shape: list[int], values: list[int | float]
) -> dict[str, object]:
    """Build a raw tensor dict accepted by wire_codec / _output_builder without torch/numpy."""
    fmt_map = {
        pb.common_pb2.DTYPE_F32: "f",
        pb.common_pb2.DTYPE_I32: "i",
        pb.common_pb2.DTYPE_I16: "h",
        pb.common_pb2.DTYPE_I64: "q",
        pb.common_pb2.DTYPE_U8: "B",
    }
    ch = fmt_map[dtype]
    raw = struct.pack(f"<{len(values)}{ch}", *values)
    return {"dtype": dtype, "shape": shape, "raw_bytes": raw}


@dataclasses.dataclass
class FakeRuntimeMemoryStatus:
    """Minimal duck-typed RuntimeMemoryStatus matching ``llm_args.RuntimeMemoryStatus``."""

    state: str = "running"
    parked_tags: list[str] = dataclasses.field(default_factory=list)
    failure_reason: str | None = None


class FakeResourceGovernorQueue:
    """Minimal in-memory queue matching ``executor.resource_governor_queue.put/drain``."""

    def __init__(self, on_put: Callable[[object], None] | None = None) -> None:
        self._items: queue.SimpleQueue[object] = queue.SimpleQueue()
        self._on_put = on_put
        self.received: list[object] = []

    def put(self, item: object) -> None:
        self._items.put(item)
        self.received.append(item)
        if self._on_put is not None:
            self._on_put(item)

    def drain(self) -> list[object]:
        out: list[object] = []
        while True:
            try:
                out.append(self._items.get_nowait())
            except queue.Empty:
                return out


class FakeExecutor:
    def __init__(
        self,
        *,
        max_blocks: int = 1024,
        tokens_per_block: int = 32,
        host_blocks: int = 256,
        per_dp_ranks: list[dict[str, object]] | None = None,
        transceiver_state: bytes = b"\xde\xad\xbe\xef",
        release_handler: Callable[[list[tuple[str, int]]], list[str]] | None = None,
        kv_events_streaming: bool = False,
        resource_governor_queue: FakeResourceGovernorQueue | None = None,
        collective_rpc_handler: Callable[..., list[object]] | None = None,
    ) -> None:
        self._shutdown = False
        self._engine_dead = False
        self._fatal_error: object = None
        self._max_blocks = max_blocks
        self._tokens_per_block = tokens_per_block
        self._host_blocks = host_blocks
        self._per_dp_ranks = per_dp_ranks or []
        self._transceiver_state = transceiver_state
        self._kv_events_streaming = kv_events_streaming
        self.resource_governor_queue: FakeResourceGovernorQueue | None = resource_governor_queue
        self._collective_rpc_handler = collective_rpc_handler
        self.collective_rpc_calls: list[
            tuple[str, tuple[object, ...], dict[str, object] | None]
        ] = []
        if release_handler is not None:
            self.release_handoffs = release_handler

    def is_shutdown(self) -> bool:
        return self._shutdown

    def get_kv_cache_capacity(self) -> dict[str, object]:
        return {
            "maxNumBlocks": self._max_blocks,
            "tokensPerBlock": self._tokens_per_block,
            "maxNumTokens": self._max_blocks * self._tokens_per_block,
            "hostMaxNumBlocks": self._host_blocks,
            "kvEventsEnabled": self._kv_events_streaming,
        }

    def get_kv_cache_load(self) -> dict[str, object]:
        return {
            "timestampUnixNanos": time.time_ns(),
            "runningRequests": 2,
            "queuedRequests": 1,
            "usedKvBlocks": 128,
            "totalKvBlocks": self._max_blocks,
            "hostUsedKvBlocks": 16,
            "hostTotalKvBlocks": self._host_blocks,
            "runningTokens": 512,
            "waitingTokens": 64,
            "prefillBatchSize": 1,
            "decodeBatchSize": 1,
            "ranks": self._per_dp_ranks,
        }

    def get_data_transceiver_state(self) -> bytes:
        return self._transceiver_state

    def collective_rpc(
        self,
        method: str,
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
        non_block: bool = False,
        unique_reply_rank: int | None = None,
        target_ranks: int | list[int] | None = None,
    ) -> list[object]:
        del non_block, unique_reply_rank, target_ranks
        self.collective_rpc_calls.append((method, args, kwargs))
        if self._collective_rpc_handler is not None:
            return self._collective_rpc_handler(method, args, kwargs)
        return [None]


class FakeLLM:
    """Configurable FakeLLM aligned with real TRT-LLM ``LLM`` / ``TorchLlmArgs`` interfaces."""

    def __init__(
        self,
        *,
        vocab_size: int = 1000,
        max_seq_len: int = 512,
        max_num_tokens: int = 1024,
        max_batch_size: int = 32,
        max_beam_width: int = 1,
        guided_backend: str = "xgrammar",
        lora_max: int | None = 8,
        disagg_backend: str | None = "nixl",
        enable_one_model_spec: bool = False,
        enable_attention_dp: bool = False,
        tp: int = 1,
        enable_routed_experts: bool = True,
        is_encoder_decoder: bool = False,
        modalities: tuple[str, ...] = ("image", "video"),
        image_routing_version: int = 1,
        kv_events_enabled: bool = True,
        kv_events_streaming: bool = False,
        enable_admin: bool = True,
        enable_resource_governor: bool | None = None,
        otlp_traces_endpoint: str | None = "http://127.0.0.1:4318",
        ray_worker_extension_cls: str | None = None,
        release_handoffs_fn: Callable[[list[tuple[str, int]]], list[str]] | None = None,
        registered_logits_processors: tuple[str, ...] = ("custom_bias", "boost_json"),
        per_dp_ranks: list[dict[str, object]] | None = None,
        model_dir: str | None = None,
        memory_reports: list[dict[str, object]] | None = None,
        startup_metrics: dict[str, object] | None = None,
    ) -> None:
        self.llm_id = "fake-engine-01"
        self.model = "fake-model"
        self._hf_model_dir = model_dir
        self._hf_model_config = types.SimpleNamespace(
            vocab_size=vocab_size,
            architectures=["LlamaForCausalLM"],
            eos_token_id=2,
            bos_token_id=1,
            pad_token_id=0,
            is_encoder_decoder=is_encoder_decoder,
            model_type="qwen3_vl" if modalities else "llama",
        )
        self.tokenizer = FakeTokenizer(vocab_size=vocab_size, eos_token_id=2, bos_token_id=1)
        self.is_encoder_decoder = is_encoder_decoder
        self.supported_modalities = list(modalities)
        self.image_routing_version = image_routing_version
        self.registered_logits_processors = list(registered_logits_processors)
        self.startup_metrics: dict[str, object] = (
            dict(startup_metrics)
            if startup_metrics is not None
            else {
                "py_executor": {"init_seconds": 0.12, "backend": "pytorch"},
                "model_loader": {"load_seconds": 0.34, "format": "hf"},
            }
        )
        self._memory_reports: list[dict[str, object]] = (
            list(memory_reports)
            if memory_reports is not None
            else [{"rank": 0, "allocated_bytes": 1024, "reserved_bytes": 2048}]
        )

        spec_cfg = None
        if enable_one_model_spec:
            spec_cfg = types.SimpleNamespace(
                is_one_model=True,
                mode="one_model",
                max_draft_len=3,
                advanced_sampling_mode=types.SimpleNamespace(
                    skips_top_k=False,
                    skips_top_p=False,
                    is_fused=False,
                ),
            )

        # Match real KvCacheConfig mutual exclusion: streaming kv_events_config (ZMQ) vs
        # buffered event_buffer_max_size polling (GetKvEvents / SubscribeKvEvents).
        streaming_kv = bool(kv_events_enabled and kv_events_streaming)
        kv_events_cfg = (
            types.SimpleNamespace(enable_kv_cache_events=True, publisher="zmq")
            if streaming_kv
            else None
        )
        kv_cache_cfg = types.SimpleNamespace(
            tokens_per_block=32,
            enable_block_reuse=True,
            use_kv_cache_manager_v2=True,
            event_buffer_max_size=1024 if (kv_events_enabled and not streaming_kv) else 0,
            kv_events_config=kv_events_cfg,
            kv_cache_event_hash_algo="auto",
        )
        lora_cfg = (
            types.SimpleNamespace(max_loras=lora_max, lora_ckpt_source="hf")
            if lora_max is not None
            else None
        )
        transceiver_cfg = (
            types.SimpleNamespace(backend=disagg_backend, kv_transfer_timeout_ms=60_000)
            if disagg_backend
            else None
        )
        sched_cfg = types.SimpleNamespace(waiting_queue_policy="PRIORITY")
        reorder_cfg = types.SimpleNamespace(
            policy_args=types.SimpleNamespace(agent_types=["root", "sub"])
        )
        adp_cfg = types.SimpleNamespace(kv_cache_routing_conversation_affinity=enable_attention_dp)
        rg_enabled = enable_admin if enable_resource_governor is None else enable_resource_governor
        effective_ray_ext = (
            ray_worker_extension_cls
            if ray_worker_extension_cls is not None
            else ("tensorrt_llm.llmapi.rlhf_utils.WorkerExtension" if enable_admin else None)
        )
        sleep_cfg = types.SimpleNamespace(restore_modes={}) if enable_admin else None

        # Align with real TorchLlmArgs fields (no nonexistent gather_context_logits / enable_telemetry).
        self.args = types.SimpleNamespace(
            model="fake-model",
            max_seq_len=max_seq_len,
            max_num_tokens=max_num_tokens,
            max_batch_size=max_batch_size,
            max_beam_width=max_beam_width,
            enable_chunked_prefill=True,
            stream_interval=1,
            reasoning_parser="deepseek_r1",
            tool_call_parser="qwen3_coder",
            guided_decoding_backend=guided_backend,
            lora_config=lora_cfg,
            cache_transceiver_config=transceiver_cfg,
            speculative_config=spec_cfg,
            kv_cache_config=kv_cache_cfg,
            scheduler_config=sched_cfg,
            reorder_policy_config=reorder_cfg,
            attention_dp_config=adp_cfg,
            enable_attention_dp=enable_attention_dp,
            tensor_parallel_size=tp,
            pipeline_parallel_size=1,
            context_parallel_size=1,
            moe_expert_parallel_size=1,
            gather_generation_logits=True,
            enable_return_routed_experts=enable_routed_experts,
            enable_iter_perf_stats=True,
            iter_stats_max_iterations=500,
            enable_iter_req_stats=True,
            return_perf_metrics=False,
            otlp_traces_endpoint=otlp_traces_endpoint,
            sleep_config=sleep_cfg,
            ray_worker_extension_cls=effective_ray_ext,
            enable_resource_governor=rg_enabled,
        )

        self.submitted_calls: list[dict[str, object]] = []
        self.custom_handler: Callable[..., FakeRequestHandle] | None = None
        self.healthy = True
        self.admin_log: list[tuple[str, object]] = []
        self._memory_state = "running"
        self._parked_tags: list[str] = []
        self._kv_events_queue: list[dict[str, object]] = []
        self._iter_stats_queue: list[dict[str, object]] = []

        rg_queue = (
            FakeResourceGovernorQueue(
                on_put=lambda item: self.admin_log.append(("truncate_kv", item))
            )
            if rg_enabled
            else None
        )
        self._executor = FakeExecutor(
            per_dp_ranks=per_dp_ranks,
            release_handler=release_handoffs_fn,
            kv_events_streaming=streaming_kv,
            resource_governor_queue=rg_queue,
            collective_rpc_handler=self._handle_collective_rpc if enable_admin else None,
        )

        if enable_admin:
            self.start_profile = self._admin_start_profile
            self.stop_profile = self._admin_stop_profile
            self.release = self._admin_release
            self.resume = self._admin_resume
            self.update_weights = self._admin_update_weights
            self.reset_prefix_cache = self._admin_reset_prefix_cache
            self.truncate_kv_cache = self._admin_truncate_kv_cache
            self.get_memory_status = self._admin_get_memory_status
            self.get_memory_report = self._admin_get_memory_report
            self._collective_rpc = self._executor.collective_rpc

    def _check_health(self) -> bool:
        return self.healthy and not self._executor._engine_dead

    def get_data_transceiver_state(self) -> bytes:
        return self._executor.get_data_transceiver_state()

    def get_stats(self, timeout: float = 0) -> list[dict[str, object]]:
        del timeout
        out = list(self._iter_stats_queue)
        self._iter_stats_queue.clear()
        return out

    def get_kv_cache_events(self, timeout: float = 0) -> list[dict[str, object]]:
        del timeout
        out = list(self._kv_events_queue)
        self._kv_events_queue.clear()
        return out

    def _handle_collective_rpc(
        self,
        method: str,
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> list[object]:
        del kwargs
        if method == "update_weights":
            weights = args[0] if args else None
            self.admin_log.append(("update_weights", weights))
        elif method == "reset_prefix_cache":
            self.admin_log.append(("reset_prefix_cache", None))
        elif method == "sleep":
            tags = list(args[0]) if args and isinstance(args[0], (list, tuple)) else None
            self._admin_release(tags)
        elif method == "wakeup":
            tags = list(args[0]) if args and isinstance(args[0], (list, tuple)) else None
            self._admin_resume(tags)
        elif method == "get_memory_status":
            return [self._admin_get_memory_status()]
        elif method == "get_memory_report":
            return [self._admin_get_memory_report()]
        else:
            self.admin_log.append((method, args))
        return [None]

    def _admin_start_profile(self, **kwargs: object) -> None:
        self.admin_log.append(("start_profile", kwargs))

    def _admin_stop_profile(self) -> None:
        self.admin_log.append(("stop_profile", None))

    def _admin_release(self, tags: Sequence[str] | None = None) -> None:
        if self.args.sleep_config is None:
            raise ValueError(
                "Runtime memory checkpointing is not enabled. Set sleep_config "
                "when constructing the LLM."
            )
        released = list(tags) if tags else ["model", "kv_cache"]
        self._memory_state = "parked"
        self._parked_tags = sorted(set(self._parked_tags) | set(released))
        self.admin_log.append(("release", list(tags) if tags is not None else None))

    def _admin_resume(self, tags: Sequence[str] | None = None) -> None:
        if self.args.sleep_config is None:
            raise ValueError(
                "Runtime memory checkpointing is not enabled. Set sleep_config "
                "when constructing the LLM."
            )
        if tags:
            restored = set(tags)
            self._parked_tags = sorted(t for t in self._parked_tags if t not in restored)
        else:
            self._parked_tags = []
        self._memory_state = "parked" if self._parked_tags else "running"
        self.admin_log.append(("resume", list(tags) if tags is not None else None))

    def _admin_update_weights(self, weights: dict[str, str] | None = None) -> None:
        self.admin_log.append(("update_weights", weights))

    def _admin_reset_prefix_cache(self) -> None:
        self.admin_log.append(("reset_prefix_cache", None))

    def _admin_truncate_kv_cache(self, entries: list[object]) -> None:
        self.admin_log.append(("truncate_kv", entries))

    def _admin_get_memory_status(self) -> FakeRuntimeMemoryStatus:
        self.admin_log.append(("get_memory_status", None))
        return FakeRuntimeMemoryStatus(
            state=self._memory_state,
            parked_tags=sorted(self._parked_tags),
        )

    def _admin_get_memory_report(self) -> list[dict[str, object]]:
        self.admin_log.append(("get_memory_report", None))
        return list(self._memory_reports)

    def generate_async(
        self,
        inputs: object,
        sampling_params: object = None,
        lora_request: object = None,
        prompt_adapter_request: object = None,
        streaming: bool = False,
        kv_cache_retention_config: object = None,
        disaggregated_params: object = None,
        trace_headers: Mapping[str, str] | None = None,
        _postproc_params: object = None,
        scheduling_params: object = None,
        conversation_params: object = None,
        cache_salt: str | None = None,
        priority: float = 0.5,
        kv_hints: object = None,
    ) -> FakeRequestHandle:
        kwargs: dict[str, object] = {
            "sampling_params": sampling_params,
            "lora_request": lora_request,
            "prompt_adapter_request": prompt_adapter_request,
            "streaming": streaming,
            "kv_cache_retention_config": kv_cache_retention_config,
            "disaggregated_params": disaggregated_params,
            "trace_headers": trace_headers,
            "_postproc_params": _postproc_params,
            "scheduling_params": scheduling_params,
            "conversation_params": conversation_params,
            "cache_salt": cache_salt,
            "priority": priority,
            "kv_hints": kv_hints,
        }
        call = {"inputs": inputs, **kwargs}
        self.submitted_calls.append(call)
        if self.custom_handler is not None:
            return self.custom_handler(inputs, **kwargs)

        prompt_ids = (
            list(inputs["prompt_token_ids"]) if isinstance(inputs, dict) else list(inputs)  # type: ignore[arg-type]
        )
        sp = sampling_params
        disagg = disaggregated_params

        if disagg is not None and getattr(disagg, "request_type", None) == "context_only":
            out_disagg = types.SimpleNamespace(
                request_type="context_only",
                ctx_request_id=9001,
                disagg_request_id=getattr(disagg, "disagg_request_id", None) or 9001,
                ctx_info_endpoint="tcp://127.0.0.1:9500",
                ctx_dp_rank=0,
                opaque_state=b"kv-opaque-bytes",
                first_gen_tokens=[42],
                first_gen_log_probs=[{42: {"logprob": -0.25, "rank": 1}}],
                draft_tokens=[43],
                schedule_style=getattr(disagg, "schedule_style", 0),
                ctx_usage={
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": 0,
                    "total_tokens": len(prompt_ids),
                    "prompt_tokens_details": {"cached_tokens": 1},
                },
            )
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=prompt_ids,
                        finished=True,
                        iter=1,
                        decoding_iter=1,
                        cached_tokens=1,
                        outputs=[
                            FakeOutput(
                                index=0,
                                token_ids=[42],
                                finish_reason="stop",
                                disaggregated_params=out_disagg,
                                cached_tokens=1,
                                decoding_iter=1,
                            )
                        ],
                    )
                ]
            )

        n = int(getattr(sp, "n", 1) or 1)
        max_toks = min(int(getattr(sp, "max_tokens", 3) or 3), 4)
        steps: list[FakeResult] = []
        for step_i in range(1, max_toks + 1):
            outs = []
            for seq_i in range(n):
                toks = [10 + seq_i * 100 + j for j in range(step_i)]
                lps = (
                    [
                        {
                            t: {"logprob": -0.1 * (k + 1), "rank": 1},
                            t + 1: {"logprob": -1.5, "rank": 2},
                        }
                        for k, t in enumerate(toks)
                    ]
                    if getattr(sp, "logprobs", None) is not None
                    else None
                )
                outs.append(
                    FakeOutput(
                        index=seq_i,
                        token_ids=toks,
                        finish_reason="length" if step_i == max_toks else None,
                        cumulative_logprob=-0.1 * step_i,
                        logprobs=lps,
                        cached_tokens=1,
                        decoding_iter=step_i,
                    )
                )
            steps.append(
                FakeResult(
                    prompt_token_ids=prompt_ids,
                    finished=(step_i == max_toks),
                    iter=step_i,
                    decoding_iter=step_i,
                    cached_tokens=1,
                    outputs=outs,
                )
            )
        return FakeRequestHandle(steps)


class FakeAsyncLLM(FakeLLM):
    """Subclass mirroring ``AsyncLLM`` (thin ``(*args, **kwargs)`` forwarder + async admin RPCs)."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self._paused = False
        if hasattr(self, "release"):
            self.release = self._async_admin_release  # type: ignore[assignment]
            self.resume = self._async_admin_resume  # type: ignore[assignment]
            self.update_weights = self._async_admin_update_weights  # type: ignore[assignment]
            self.get_memory_status = self._async_admin_get_memory_status  # type: ignore[assignment]
            self.get_memory_report = self._async_admin_get_memory_report  # type: ignore[assignment]
            self.collective_rpc = self._async_collective_rpc

    def generate_async(self, *args: object, **kwargs: object) -> FakeRequestHandle:
        if self._paused:
            raise RuntimeError(
                "AsyncLLM is paused. Call resume_generation() before submitting new requests."
            )
        return super().generate_async(*args, **kwargs)  # type: ignore[arg-type]

    async def _async_admin_release(self, tags: Sequence[str] | None = None) -> None:
        self._admin_release(tags)

    async def _async_admin_resume(self, tags: Sequence[str] | None = None) -> None:
        self._admin_resume(tags)

    async def _async_admin_update_weights(self, weights: dict[str, str] | None = None) -> None:
        await self._async_collective_rpc("update_weights", args=(weights,))

    async def _async_admin_get_memory_status(self) -> FakeRuntimeMemoryStatus:
        return self._admin_get_memory_status()

    async def _async_admin_get_memory_report(self) -> list[dict[str, object]]:
        return self._admin_get_memory_report()

    async def _async_collective_rpc(
        self,
        method: str,
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
        unique_reply_rank: int | None = None,
        target_ranks: int | list[int] | None = None,
    ) -> list[object]:
        return self._executor.collective_rpc(
            method,
            args=args,
            kwargs=kwargs,
            unique_reply_rank=unique_reply_rank,
            target_ranks=target_ranks,
        )


def make_basic_request(
    handle: int | None = 1,
    *,
    prompt_tokens: list[int] | None = None,
    max_tokens: int | None = 3,
    end_id: int = 2,
    streaming: bool = True,
    phase: int = pb.common_pb2.PHASE_AGGREGATED,
    request_id: str = "req-1",
    **extra_fields: object,
) -> ProtoMessage:
    stop = pb.request_pb2.StopParams(end_id=end_id)
    if max_tokens is not None:
        stop.max_tokens = max_tokens
    kw: dict[str, object] = {
        "request_id": request_id,
        "prompt_tokens": prompt_tokens if prompt_tokens is not None else [10, 20, 30],
        "phase": phase,
        "streaming": streaming,
        "stop": stop,
    }
    if handle is not None:
        kw["handle"] = handle
    kw.update(extra_fields)
    return pb.request_pb2.Request(**kw)


def run_async(coro: Coroutine[object, object, _T]) -> _T:
    """Run an async coroutine in a fresh event loop (no pytest-asyncio required)."""
    return asyncio.run(coro)


class EngineDeadError(RuntimeError):
    """Test error mirroring fatal engine death raised during request iteration."""


class DyingRequestHandle:
    """Async iterable engine handle yielding prefix step(s), awaiting a gate, then raising EngineDeadError."""

    def __init__(
        self,
        prompt_ids: list[int],
        gate: asyncio.Event,
        *,
        reason: str = "worker rank 0 exited",
        prefix_steps: Sequence[FakeResult] | None = None,
    ) -> None:
        self._prompt_ids = list(prompt_ids)
        self._gate = gate
        self._reason = reason
        self._prefix_steps = list(prefix_steps) if prefix_steps is not None else None
        self.aborted = False

    def abort(self) -> None:
        self.aborted = True

    async def __aiter__(self) -> AsyncIterator[FakeResult]:
        if self._prefix_steps is not None:
            for step in self._prefix_steps:
                yield step
        else:
            yield FakeResult(
                prompt_token_ids=self._prompt_ids,
                iter=1,
                decoding_iter=1,
                cached_tokens=2,
                avg_decoded_tokens_per_iter=1.0,
                outputs=[FakeOutput(index=0, token_ids=[10], cached_tokens=2, decoding_iter=1)],
            )
        await self._gate.wait()
        raise EngineDeadError(self._reason)


@contextlib.asynccontextmanager
async def running_server(
    llm: object,
    model: str = "fake-model",
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    health_check_interval_s: float = 0,
    grace: float | None = None,
    **server_kwargs: object,
) -> AsyncIterator[EngineGrpcServer]:
    """Start an EngineGrpcServer, yield it, and guarantee stop() on exit."""
    from tensorrt_llm.executor.grpc import EngineGrpcServer

    server_ctor: Callable[..., EngineGrpcServer] = EngineGrpcServer
    server = server_ctor(
        host,
        port,
        llm,
        model,
        health_check_interval_s=health_check_interval_s,
        **server_kwargs,
    )
    try:
        await server.start()
        yield server
    finally:
        if grace is not None:
            await server.stop(grace=grace)
        else:
            await server.stop()


@contextlib.asynccontextmanager
async def running_server_channel(
    llm: object,
    model: str = "fake-model",
    *,
    channel_options: Sequence[tuple[str, object]] | None = None,
    **kwargs: object,
) -> AsyncIterator[tuple[EngineGrpcServer, grpc.aio.Channel]]:
    """Start an EngineGrpcServer and yield ``(server, channel)`` with clean teardown."""
    import grpc

    server_cm: Callable[..., contextlib.AbstractAsyncContextManager[EngineGrpcServer]] = (
        running_server
    )
    async with server_cm(llm, model, **kwargs) as server:
        options = list(channel_options) if channel_options is not None else None
        async with grpc.aio.insecure_channel(server.address, options=options) as ch:
            yield server, ch
