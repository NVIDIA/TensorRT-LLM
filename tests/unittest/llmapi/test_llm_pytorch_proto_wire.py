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
"""End-to-end single-GPU coverage for TLLM_ENGINE_PROTO_MODE=strict|auto.

With TLLM_ENGINE_PROTO_MODE defaulting to 'off' for opt-in rollout, existing
GPU suites stay on the legacy pickle transport. This suite explicitly enables
the trtllm.engine.v1 ZeroMQ protobuf wire on real PyTorch LLM instances to keep
the high-risk proxy <-> rank-0 worker paths exercised in pre-merge GPU CI:

- Strict zero-fallback core features (logprobs, prompt_logprobs, perf_metrics,
  sparse embedding_bias, streaming generation_logits, *_simple_format,
  dict prompt_logprobs chunk alignment, beam search, n>1 streaming, abort/cancel,
  error propagation & worker survival, profile control round-trip).
- Strict batched request sender (TRTLLM_PROXY_BATCH_REQUESTS=1) + multi-frontend
  routing (GenerationExecutorFrontendProxy attached to a live engine).
- Strict N-gram speculative decoding (spec_dec_totals / per_pos_* + logits).
- Auto-mode fallback transitions (uncarried fields, real GPU SharedTensorContainer
  REBUILD_CUDA/REBUILD_CPU preservation, and postprocess workers) plus strict
  fail-fast rejection of postprocess workers.
"""

import asyncio
import json
import os
import pathlib

import pytest
import torch
from utils.util import skip_ray

from tensorrt_llm import LLM
from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
from tensorrt_llm.executor import RequestError
from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.executor.zmq_wire.worker_bridge import (
    reset_global_wire_stats,
    worker_decode_raw_frame,
)
from tensorrt_llm.inputs.multimodal import MultimodalParams
from tensorrt_llm.llmapi.engine_client.proxy import (
    GenerationExecutorFrontendProxy,
    GenerationExecutorProxy,
)
from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_send_request
from tensorrt_llm.llmapi.llm_args import NGramDecodingConfig
from tensorrt_llm.sampling_params import LogitsProcessor, SamplingParams

from .llm_test_utils import global_kvcache_config, prompts
from .model_paths import llama_model_path


class _NoOpLogitsProcessor(LogitsProcessor):
    """Picklable custom logits processor that exercises auto-mode pickle fallback."""

    def __call__(self, req_id, logits, token_ids, stream_ptr, client_id):
        pass


def _read_wire_stats(stats_path: pathlib.Path) -> list[dict[str, object]]:
    assert stats_path.is_file(), f"TLLM_ENGINE_PROTO_STATS_PATH was not written: {stats_path}"
    records = [
        json.loads(line)
        for line in stats_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert records, "No wire stats records emitted"
    return records


def _split_proxy_worker_records(
    records: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    proxy_pid = os.getpid()
    proxy_records = [r for r in records if r.get("pid") == proxy_pid]
    worker_records = [
        r
        for r in records
        if isinstance(r.get("pid"), int)
        and not isinstance(r.get("pid"), bool)
        and r["pid"] != proxy_pid
    ]
    return proxy_records, worker_records


def _stat_int(record: dict[str, object], key: str) -> int:
    val = record.get(key, 0)
    assert isinstance(val, int) and not isinstance(val, bool)
    return val


def _assert_strict_zero_fallback(
    stats_path: pathlib.Path, *, require_control: bool = False
) -> list[dict[str, object]]:
    records = _read_wire_stats(stats_path)
    assert sum(_stat_int(r, "proto_frames_sent") for r in records) > 0
    assert sum(_stat_int(r, "proto_frames_recv") for r in records) > 0
    assert sum(_stat_int(r, "pickle_fallbacks") for r in records) == 0

    proxy_records, worker_records = _split_proxy_worker_records(records)
    assert any(
        _stat_int(r, "proto_frames_sent") > 0
        and _stat_int(r, "proto_frames_recv") > 0
        and _stat_int(r, "pickle_fallbacks") == 0
        for r in proxy_records
    ), f"Expected proxy (pid={os.getpid()}) proto stats with zero fallbacks, got {records}"
    assert any(
        _stat_int(r, "proto_frames_sent") > 0
        and _stat_int(r, "proto_frames_recv") > 0
        and _stat_int(r, "pickle_fallbacks") == 0
        for r in worker_records
    ), f"Expected worker (pid!={os.getpid()}) proto stats with zero fallbacks, got {records}"

    if require_control:
        assert any(_stat_int(r, "control_frames_sent") > 0 for r in proxy_records), (
            f"Expected proxy control_frames_sent > 0, got {records}"
        )
        assert any(_stat_int(r, "control_frames_recv") > 0 for r in worker_records), (
            f"Expected worker control_frames_recv > 0, got {records}"
        )
    return records


@skip_ray
@pytest.mark.threadleak(enabled=False)
def test_engine_proto_strict_core_features_and_control(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Exercise strict zero-fallback wire on one live LLM across core, beam, n>1, abort, error, and profile."""
    stats_path = tmp_path / "strict_core_stats.jsonl"
    profile_dir = tmp_path / "profile_trace"
    profile_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
    monkeypatch.setenv("TLLM_ENGINE_PROTO_STATS_PATH", str(stats_path))
    reset_global_wire_stats()
    try:
        with LLM(
            model=llama_model_path,
            kv_cache_config=global_kvcache_config,
        ) as llm:
            assert isinstance(llm._executor, GenerationExecutorProxy)

            # 1. Non-streaming + logprobs + prompt_logprobs + perf metrics + sparse embedding_bias.
            out = llm.generate(
                "Hello, my name is",
                sampling_params=SamplingParams(
                    max_tokens=8,
                    temperature=0.0,
                    logprobs=2,
                    prompt_logprobs=2,
                    return_perf_metrics=True,
                    embedding_bias=((42, -0.5),),
                ),
            )
            assert len(out.outputs[0].token_ids) > 0
            assert out.outputs[0].logprobs is not None
            assert out.outputs[0].prompt_logprobs is not None
            assert out.outputs[0].request_perf_metrics is not None
            assert out.outputs[0].request_perf_metrics.iter > 0

            # 2. Sparse embedding_bias observably alters the generated token.
            baseline = llm.generate(
                "Hello, my name is",
                sampling_params=SamplingParams(max_tokens=1, temperature=0.0),
            )
            assert len(baseline.outputs[0].token_ids) == 1
            base_tok = baseline.outputs[0].token_ids[0]
            target_tok = 42 if base_tok != 42 else 43
            biased = llm.generate(
                "Hello, my name is",
                sampling_params=SamplingParams(
                    max_tokens=1,
                    temperature=0.0,
                    embedding_bias=((target_tok, 100.0),),
                ),
            )
            assert biased.outputs[0].token_ids[0] == target_tok

            # 3. Streaming + generation_logits + simple_format logprobs/prompt_logprobs.
            # GenerationResult.__next__ mutates and yields `self` in place, so inspect inside loop.
            non_final_chunks_with_logits = 0
            total_chunks = 0
            simple_out = None
            for chunk in llm.generate_async(
                "The capital of France is",
                sampling_params=SamplingParams(
                    max_tokens=4,
                    temperature=0.0,
                    logprobs=0,
                    logprobs_simple_format=True,
                    prompt_logprobs=0,
                    prompt_logprobs_simple_format=True,
                    return_generation_logits=True,
                ),
                streaming=True,
            ):
                total_chunks += 1
                assert chunk.outputs[0].generation_logits is not None
                if not chunk.finished:
                    non_final_chunks_with_logits += 1
                simple_out = chunk
            assert total_chunks >= 2 and non_final_chunks_with_logits >= 1
            assert simple_out is not None
            assert len(simple_out.outputs[0].token_ids) > 0
            assert simple_out.outputs[0].logprobs
            assert len(simple_out.outputs[0].logprobs) == len(simple_out.outputs[0].token_ids)
            assert all(isinstance(x, float) for x in simple_out.outputs[0].logprobs)
            assert simple_out.outputs[0].prompt_logprobs
            assert len(simple_out.outputs[0].prompt_logprobs) == len(simple_out.prompt_token_ids)
            assert all(isinstance(x, float) for x in simple_out.outputs[0].prompt_logprobs)

            # 4. Streaming + dict-format prompt_logprobs keeps final prompt entry aligned.
            dict_chunks = 0
            dict_non_final = 0
            dict_last = None
            first_gen_tok: int | None = None
            for chunk in llm.generate_async(
                "Once upon a time in a distant galaxy",
                sampling_params=SamplingParams(
                    max_tokens=4,
                    temperature=0.0,
                    prompt_logprobs=2,
                ),
                streaming=True,
            ):
                dict_chunks += 1
                if not chunk.finished:
                    dict_non_final += 1
                if first_gen_tok is None and chunk.outputs[0].token_ids:
                    first_gen_tok = chunk.outputs[0].token_ids[0]
                dict_last = chunk
            assert dict_chunks >= 2 and dict_non_final >= 1
            assert dict_last is not None and first_gen_tok is not None
            plp_dict = dict_last.outputs[0].prompt_logprobs
            assert plp_dict and len(plp_dict) == len(dict_last.prompt_token_ids)
            assert first_gen_tok in plp_dict[-1]
            assert len(plp_dict[-1]) <= 3

            # 5. Context logits + generation logits over classic ZMQ proxy (no TP1 bypass).
            logits_out = llm.generate(
                "Hello world",
                sampling_params=SamplingParams(
                    max_tokens=3,
                    temperature=0.0,
                    return_context_logits=True,
                    return_generation_logits=True,
                ),
            )
            assert isinstance(logits_out.context_logits, torch.Tensor)
            assert isinstance(logits_out.outputs[0].generation_logits, torch.Tensor)
            assert logits_out.outputs[0].generation_logits.shape[0] == len(
                logits_out.outputs[0].token_ids
            )

            # 6. Multi-sequence n=2 streaming with prompt_logprobs.
            n2_chunks = 0
            n2_last = None
            for chunk in llm.generate_async(
                "A quick brown fox jumps over",
                sampling_params=SamplingParams(
                    max_tokens=4,
                    n=2,
                    temperature=0.8,
                    top_p=0.95,
                    prompt_logprobs=2,
                ),
                streaming=True,
            ):
                n2_chunks += 1
                n2_last = chunk
            assert n2_chunks >= 2 and n2_last is not None
            assert len(n2_last.outputs) == 2
            for seq_out in n2_last.outputs:
                assert len(seq_out.token_ids) > 0
                assert seq_out.prompt_logprobs is not None
                assert len(seq_out.prompt_logprobs) == len(n2_last.prompt_token_ids)

            # 7. Cancel / abort request (CancelBatch frame).
            async def _run_abort() -> str | None:
                cancel_sp = SamplingParams(
                    max_tokens=64,
                    end_id=-1,
                    temperature=0.0,
                    return_perf_metrics=True,
                )
                future = llm.generate_async(prompts[0], sampling_params=cancel_sp, streaming=True)
                future.abort()
                last_finish: str | None = None
                chunk_count = 0
                async for out_chunk in future:
                    chunk_count += 1
                    last_finish = out_chunk.outputs[-1].finish_reason
                assert 1 <= chunk_count < 64
                return last_finish

            assert asyncio.run(_run_abort()) == "cancelled"

            # 8. Error propagation (invalid token id & out-of-range sparse embedding_bias)
            #    must surface cleanly without killing the rank-0 worker.
            with pytest.raises((RequestError, RuntimeError), match="Token ID out of range"):
                llm.generate([[-1]], sampling_params=SamplingParams(max_tokens=4))
            with pytest.raises((RequestError, RuntimeError), match="Embedding bias index"):
                llm.generate(
                    [[0]],
                    sampling_params=SamplingParams(
                        max_tokens=4,
                        embedding_bias=((42, -0.5), (999999, -2.5)),
                    ),
                )

            # 9. Profiling control frames (start_profile / stop_profile + CONTROL_RESPONSE ack).
            llm.start_profile(output_dir=str(profile_dir), start_step=0, num_steps=2)
            after_err = llm.generate(
                "Engine health check after errors",
                sampling_params=SamplingParams(max_tokens=4, temperature=0.0),
            )
            assert len(after_err.outputs[0].token_ids) > 0
            llm.stop_profile()

        _assert_strict_zero_fallback(stats_path, require_control=True)
    finally:
        reset_global_wire_stats()


@skip_ray
@pytest.mark.threadleak(enabled=False)
def test_engine_proto_strict_beam_search(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Exercise strict zero-fallback wire with beam search (non-streaming and streaming)."""
    stats_path = tmp_path / "strict_beam_stats.jsonl"
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
    monkeypatch.setenv("TLLM_ENGINE_PROTO_STATS_PATH", str(stats_path))
    reset_global_wire_stats()
    try:
        with LLM(
            model=llama_model_path,
            kv_cache_config=global_kvcache_config,
            max_beam_width=2,
        ) as llm:
            assert isinstance(llm._executor, GenerationExecutorProxy)
            beam_params = SamplingParams(
                max_tokens=4,
                n=2,
                best_of=2,
                use_beam_search=True,
                logprobs=0,
            )
            beam_out = llm.generate("The future of computing is", sampling_params=beam_params)
            assert len(beam_out.outputs) == 2
            for seq_out in beam_out.outputs:
                assert len(seq_out.token_ids) > 0
                assert seq_out.logprobs is not None
                assert len(seq_out.logprobs) == len(seq_out.token_ids)

            beam_stream_chunks = 0
            beam_stream_last = None
            for chunk in llm.generate_async(
                "The future of computing is",
                sampling_params=beam_params,
                streaming=True,
            ):
                beam_stream_chunks += 1
                beam_stream_last = chunk
            assert beam_stream_chunks >= 2 and beam_stream_last is not None
            assert len(beam_stream_last.outputs) == 2
            assert all(len(o.token_ids) > 0 for o in beam_stream_last.outputs)

        _assert_strict_zero_fallback(stats_path)
    finally:
        reset_global_wire_stats()


@skip_ray
@pytest.mark.threadleak(enabled=False)
def test_engine_proto_strict_batch_sender_and_multi_frontend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Exercise strict mode with TRTLLM_PROXY_BATCH_REQUESTS=1 and 2 classic frontends."""
    stats_path = tmp_path / "strict_batch_multife_stats.jsonl"
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
    monkeypatch.setenv("TRTLLM_PROXY_BATCH_REQUESTS", "1")
    monkeypatch.setenv("TLLM_ENGINE_PROTO_STATS_PATH", str(stats_path))
    reset_global_wire_stats()
    try:
        with LLM(
            model=llama_model_path,
            kv_cache_config=global_kvcache_config,
            num_serve_frontends=2,
        ) as llm:
            launcher = llm._executor
            assert isinstance(launcher, GenerationExecutorProxy)
            assert launcher._request_sender is not None
            attach_info = launcher.multi_frontend_attach_info()
            assert attach_info is not None

            attached = GenerationExecutorFrontendProxy(
                attach_info,
                frontend_id=1,
            )
            try:
                assert attached._request_sender is not None
                token_ids = list(llm.tokenizer.encode("The capital of France is"))
                assert token_ids

                # Submit concurrent work through launcher (lane 0) and attached frontend (lane 1).
                fut_lane0 = llm.generate_async(
                    "Hello from launcher frontend",
                    sampling_params=SamplingParams(max_tokens=4, temperature=0.0),
                )
                req_lane1 = GenerationRequest(
                    prompt_token_ids=token_ids,
                    sampling_params=SamplingParams(max_tokens=4, temperature=0.0),
                )
                fut_lane1 = attached.submit(req_lane1)

                out_lane0 = fut_lane0.result(timeout=60)
                out_lane1 = fut_lane1.result(timeout=60)
                assert len(out_lane0.outputs[0].token_ids) > 0
                assert len(out_lane1.outputs[0].token_ids) > 0
            finally:
                attached.shutdown()

            # Shutting down attached frontend must NOT send engine shutdown sentinel.
            assert launcher.check_health() is True
            post_detach = llm.generate(
                "Launcher still serves after frontend 1 detaches",
                sampling_params=SamplingParams(max_tokens=4, temperature=0.0),
            )
            assert len(post_detach.outputs[0].token_ids) > 0

        _assert_strict_zero_fallback(stats_path)
    finally:
        reset_global_wire_stats()


@pytest.mark.post_merge
@skip_ray
@pytest.mark.threadleak(enabled=False)
def test_engine_proto_strict_ngram_speculative(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Exercise strict zero-fallback wire with N-gram speculative decoding metrics."""
    stats_path = tmp_path / "strict_ngram_stats.jsonl"
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
    monkeypatch.setenv("TLLM_ENGINE_PROTO_STATS_PATH", str(stats_path))
    reset_global_wire_stats()
    try:
        spec_config = NGramDecodingConfig(
            max_draft_len=4,
            max_matching_ngram_size=2,
            is_keep_all=True,
            is_use_oldest=True,
            is_public_pool=True,
        )
        with LLM(
            model=llama_model_path,
            kv_cache_config=global_kvcache_config,
            speculative_config=spec_config,
        ) as llm:
            assert isinstance(llm._executor, GenerationExecutorProxy)
            repeated_prompt = "alpha beta gamma delta " * 8
            out = llm.generate(
                repeated_prompt,
                sampling_params=SamplingParams(
                    max_tokens=12,
                    temperature=0.0,
                    return_perf_metrics=True,
                ),
            )
            assert len(out.outputs[0].token_ids) > 0
            rpm = out.outputs[0].request_perf_metrics
            assert rpm is not None
            assert rpm.speculative_decoding is not None
            assert rpm.speculative_decoding.total_draft_tokens > 0

        _assert_strict_zero_fallback(stats_path)
    finally:
        reset_global_wire_stats()


@skip_ray
@pytest.mark.threadleak(enabled=False)
def test_engine_proto_auto_fallbacks_real_gpu_shared_tensors_and_postproc(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Verify auto fallback transitions, real CUDA/CPU SharedTensorContainer preservation, and postproc."""

    class _CaptureQueue:
        def __init__(self) -> None:
            self.hmac_key = b"k" * 32
            self.sent: list[bytes] = []

        def send_raw(self, data: bytes) -> None:
            self.sent.append(data)

    # 1. Real GPU CUDA (REBUILD_CUDA) + CPU (REBUILD_CPU) SharedTensorContainer handles:
    #    - v1.2 peers (peer_protocol_minor=2) must fall back cleanly in auto mode without
    #      CUDA_ERROR_INVALID_CONTEXT or SHM ENOENT.
    #    - v1.3 peers carry both descriptors natively over the proto wire without consuming them.
    cuda_tensor = torch.arange(16, dtype=torch.float32, device="cuda")
    cuda_dict = SharedTensorContainer.from_tensor(cuda_tensor).dump_to_dict()
    cpu_tensor = torch.arange(16, dtype=torch.float32, device="cpu")
    cpu_dict = SharedTensorContainer.from_tensor(cpu_tensor).dump_to_dict()

    mixed_req = GenerationRequest(
        prompt_token_ids=[1, 2, 3],
        sampling_params=SamplingParams(max_tokens=4),
        multimodal_params=MultimodalParams(
            multimodal_data={"cpu_img": cpu_dict, "cuda_img": cuda_dict}
        ),
    )
    cap_q = _CaptureQueue()
    assert proxy_send_request(cap_q, mixed_req, mode="auto", peer_protocol_minor=2) is False
    assert cap_q.sent == []

    assert proxy_send_request(cap_q, mixed_req, mode="auto") is True
    assert len(cap_q.sent) == 1
    (rebuilt_mixed,) = worker_decode_raw_frame(cap_q.sent.pop(), cap_q.hmac_key)
    assert isinstance(rebuilt_mixed, GenerationRequest)
    assert rebuilt_mixed.multimodal_params is not None
    assert rebuilt_mixed.multimodal_params.multimodal_data is not None
    rebuilt_cpu = rebuilt_mixed.multimodal_params.multimodal_data["cpu_img"]
    rebuilt_cuda = rebuilt_mixed.multimodal_params.multimodal_data["cuda_img"]
    assert rebuilt_cuda["storage_handle"] == cuda_dict["storage_handle"]
    restored_cpu = SharedTensorContainer.from_dict(rebuilt_cpu).get_local_view()
    assert torch.equal(restored_cpu, cpu_tensor)

    # Pure CPU SharedTensorContainer with a later non-tensor field restores SHM in-place on
    # v1.2 rollback and remains untouched on v1.3 fallback.
    cpu_tensor_rb = torch.arange(32, dtype=torch.float32, device="cpu")
    cpu_dict_rb = SharedTensorContainer.from_tensor(cpu_tensor_rb).dump_to_dict()
    rollback_req = GenerationRequest(
        prompt_token_ids=[1, 2, 3],
        sampling_params=SamplingParams(max_tokens=4),
        multimodal_params=MultimodalParams(
            multimodal_data={"cpu_ok": cpu_dict_rb, "bad_obj": object()}
        ),
    )
    assert proxy_send_request(cap_q, rollback_req, mode="auto", peer_protocol_minor=2) is False
    assert cap_q.sent == []
    assert proxy_send_request(cap_q, rollback_req, mode="auto") is False
    assert cap_q.sent == []
    restored_cpu_rb = SharedTensorContainer.from_dict(cpu_dict_rb).get_local_view()
    assert torch.equal(restored_cpu_rb, cpu_tensor_rb)

    # Release exported CUDA IPC handle cleanly before spawning LLM workers.
    SharedTensorContainer.release_dict(cuda_dict)
    del cuda_dict
    del cuda_tensor

    # 2. Live auto-mode transitions: proto -> uncarried field fallback -> proto.
    stats_auto = tmp_path / "auto_transitions_stats.jsonl"
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "auto")
    monkeypatch.setenv("TLLM_ENGINE_PROTO_STATS_PATH", str(stats_auto))
    reset_global_wire_stats()
    try:
        with LLM(
            model=llama_model_path,
            kv_cache_config=global_kvcache_config,
        ) as llm:
            assert isinstance(llm._executor, GenerationExecutorProxy)
            out_proto = llm.generate(
                "Hello, my name is",
                sampling_params=SamplingParams(max_tokens=4, temperature=0.0),
            )
            assert len(out_proto.outputs[0].token_ids) > 0

            out_fallback = llm.generate(
                "The capital of France is",
                sampling_params=SamplingParams(
                    max_tokens=4,
                    temperature=0.0,
                    logits_processor=_NoOpLogitsProcessor(),
                ),
            )
            assert len(out_fallback.outputs[0].token_ids) > 0

            out_after = llm.generate(
                "Once upon a time",
                sampling_params=SamplingParams(max_tokens=4, temperature=0.0),
            )
            assert len(out_after.outputs[0].token_ids) > 0

        records = _read_wire_stats(stats_auto)
        proxy_records, worker_records = _split_proxy_worker_records(records)
        assert any(
            _stat_int(r, "proto_frames_sent") > 0
            and _stat_int(r, "proto_frames_recv") > 0
            and _stat_int(r, "pickle_fallbacks") >= 1
            for r in proxy_records
        ), f"Expected proxy auto-mode proto traffic plus >=1 fallback, got {records}"
        assert any(
            _stat_int(r, "proto_frames_sent") > 0 and _stat_int(r, "proto_frames_recv") > 0
            for r in worker_records
        ), f"Expected worker auto-mode proto traffic, got {records}"
    finally:
        reset_global_wire_stats()

    # 3. Real postprocess worker startup: both auto and strict run cleanly via frontend postproc.
    stats_pp = tmp_path / "auto_postproc_stats.jsonl"
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "auto")
    monkeypatch.setenv("TLLM_ENGINE_PROTO_STATS_PATH", str(stats_pp))
    reset_global_wire_stats()
    try:
        with LLM(
            model=llama_model_path,
            kv_cache_config=global_kvcache_config,
            num_postprocess_workers=1,
            postprocess_tokenizer_dir=llama_model_path,
        ) as llm:
            pp_out = llm.generate(
                "A B C",
                sampling_params=SamplingParams(max_tokens=4, temperature=0.0),
            )
            assert len(pp_out.outputs[0].token_ids) > 0

        stats_pp_strict = tmp_path / "strict_postproc_stats.jsonl"
        monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "strict")
        monkeypatch.setenv("TLLM_ENGINE_PROTO_STATS_PATH", str(stats_pp_strict))
        reset_global_wire_stats()
        with LLM(
            model=llama_model_path,
            kv_cache_config=global_kvcache_config,
            num_postprocess_workers=1,
            postprocess_tokenizer_dir=llama_model_path,
        ) as llm:
            strict_pp_out = llm.generate(
                "A B C",
                sampling_params=SamplingParams(max_tokens=4, temperature=0.0),
            )
            assert len(strict_pp_out.outputs[0].token_ids) > 0
        _assert_strict_zero_fallback(stats_pp_strict)
    finally:
        reset_global_wire_stats()
