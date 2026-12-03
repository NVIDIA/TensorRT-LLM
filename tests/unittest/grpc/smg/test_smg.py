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
"""Unit tests for the SMG gRPC adapter."""

import asyncio
import io
import os
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from tensorrt_llm import LLM
from tensorrt_llm.llmapi import KvCacheConfig

# The SMG adapter depends on the optional 'smg-grpc-proto' package
# (pip install "tensorrt_llm[grpc-smg]"). Skip the whole module cleanly when it
# is absent so collection does not fail in an environment without the dependency.
pytest.importorskip(
    "smg_grpc_proto",
    reason='SMG gRPC adapter dependency not installed (pip install "tensorrt_llm[grpc-smg]")',
)

import grpc  # noqa: E402

from tensorrt_llm.grpc.smg.bindings import trtllm_service_pb2 as pb2  # noqa: E402
from tensorrt_llm.grpc.smg.request_manager import (  # noqa: E402
    GrpcRequestManager,
    create_disaggregated_params_from_proto,
    create_lora_request_from_proto,
    create_sampling_params_from_proto,
)
from tensorrt_llm.grpc.smg.servicer import TrtllmServiceServicer  # noqa: E402

# isort: off
from utils.llm_data import llm_models_root

# isort: on

skip_no_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU not available")

pytestmark = pytest.mark.threadleak(enabled=False)


@pytest.mark.cpu_only
def test_streaming_deltas_preserve_sequences_logprobs_and_final_tokens() -> None:
    servicer = TrtllmServiceServicer(None)
    first = SimpleNamespace(index=0, token_ids=[10], logprobs=[-0.5], finish_reason=None)
    second = SimpleNamespace(index=1, token_ids=[20, 21], logprobs=[-1.0, -1.5], finish_reason=None)
    result = SimpleNamespace(outputs=[first, second], cached_tokens=2)
    sent: dict[int, int] = {}
    initial = servicer._chunk_responses("request", result, [1, 2, 3], sent)
    initial_bytes = [response.SerializeToString() for response in initial]
    assert [list(response.chunk.token_ids) for response in initial] == [[10], [20, 21]]
    assert sent == {0: 1, 1: 2}

    first.token_ids.append(11)
    first.logprobs.append(-0.25)
    delta = servicer._chunk_responses("request", result, [1, 2, 3], sent)
    assert len(delta) == 1
    assert delta[0].chunk.sequence_index == 0
    assert list(delta[0].chunk.token_ids) == [11]
    assert delta[0].chunk.completion_tokens == 2
    assert delta[0].chunk.prompt_tokens == 3
    assert delta[0].chunk.cached_tokens == 2
    assert [(entry.token_id, entry.logprob) for entry in delta[0].chunk.logprobs] == [(11, -0.25)]
    assert [response.SerializeToString() for response in initial] == initial_bytes
    assert servicer._chunk_responses("request", result, [1, 2, 3], sent) == []

    first.finish_reason = second.finish_reason = "length"
    final = servicer._complete_responses("request", result, [1, 2, 3])
    assert [list(response.complete.output_token_ids) for response in final] == [[10, 11], [20, 21]]
    assert [response.complete.sequence_index for response in final] == [0, 1]
    assert all(response.complete.finish_reason == "length" for response in final)
    final_bytes = [response.SerializeToString() for response in final]
    first.token_ids.append(12)
    second.token_ids.clear()
    assert [response.SerializeToString() for response in final] == final_bytes


@pytest.mark.cpu_only
@pytest.mark.parametrize("token_ids", [None, []])
def test_streaming_empty_token_history(token_ids: list[int] | None) -> None:
    servicer = TrtllmServiceServicer(None)
    result = SimpleNamespace(outputs=[SimpleNamespace(index=0, token_ids=token_ids)])
    sent: dict[int, int] = {}
    assert servicer._chunk_responses("request", result, [], sent) == []
    assert sent == {}


@pytest.mark.cpu_only
def test_generate_with_guided_decoding_without_backend_matches_http() -> None:
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.result import GenerationResult
    from tensorrt_llm.llmapi.llm import BaseLLM
    from tensorrt_llm.sampling_params import GuidedDecodingParams, SamplingParams

    class _RecordingExecutor:
        def __init__(self) -> None:
            self.submitted_sampling_params: list[SamplingParams] = []

        def is_shutdown(self) -> bool:
            return False

        def shutdown(self) -> None:
            pass

        def generate_async(
            self,
            prompt_token_ids: list[int],
            *,
            sampling_params: SamplingParams,
            streaming: bool = False,
            **_kwargs: object,
        ) -> GenerationResult:
            self.submitted_sampling_params.append(sampling_params)
            req = GenerationRequest(prompt_token_ids, sampling_params, streaming=streaming)
            req.set_id(len(self.submitted_sampling_params))
            result = GenerationResult(req)
            result._done = True
            return result

    class _RecordingInputProcessor:
        multimodal_hashing_supported = False

        def __init__(self) -> None:
            self.calls: list[object] = []

        def __call__(
            self, inputs: object, sampling_params: SamplingParams
        ) -> tuple[list[int], None]:
            del sampling_params
            self.calls.append(inputs)
            return [1, 2, 3], None

    class _SmgExecutorStubLLM(BaseLLM):
        def __init__(self, processor: _RecordingInputProcessor) -> None:
            self._stub_executor = _RecordingExecutor()
            self._stub_processor = processor
            self._stub_tokenizer = SimpleNamespace(
                vocab_size=1024,
                name_or_path=None,
                eos_token_id=2,
                pad_token_id=0,
                encode=lambda *a, **k: [1, 2, 3],
            )
            super().__init__(
                model="dummy",
                backend="pytorch",
                skip_tokenizer_init=True,
                guided_decoding_backend=None,
            )

        def _build_model(self) -> None:
            self._tokenizer = self._stub_tokenizer
            self.input_processor = self._stub_processor
            self._executor = self._stub_executor

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (255, 0, 0)).save(buf, format="PNG")
    image_bytes = buf.getvalue()
    schema = '{"type": "object"}'

    processor = _RecordingInputProcessor()
    with _SmgExecutorStubLLM(processor) as llm:
        servicer = TrtllmServiceServicer(GrpcRequestManager(llm), model_path="dummy")
        request = pb2.GenerateRequest(
            request_id="smg-guided-no-backend",
            tokenized=pb2.TokenizedInput(input_token_ids=[1, 2, 3]),
            multimodal_input=pb2.MultimodalInput(image_data=[image_bytes]),
            sampling_config=pb2.SamplingConfig(temperature=0.0),
            guided_decoding=pb2.GuidedDecodingParams(
                guide_type=pb2.GuidedDecodingParams.GUIDE_TYPE_JSON_SCHEMA,
                guide=schema,
            ),
            max_tokens=8,
            streaming=False,
        )

        async def _run() -> tuple[list[pb2.GenerateResponse], _MockContext]:
            ctx = _MockContext()
            responses = [resp async for resp in servicer.Generate(request, ctx)]
            return responses, ctx

        _, ctx = _run_async(_run())

        assert ctx.code is None, f"Unexpected abort: {ctx.code}: {ctx.details}"
        assert len(processor.calls) == 1
        assert len(llm._stub_executor.submitted_sampling_params) == 1
        guided = llm._stub_executor.submitted_sampling_params[0].guided_decoding
        assert guided is not None
        assert guided.json == schema

        with pytest.raises(ValueError, match="guided_decoding_backend"):
            llm.generate_async(
                "direct prompt",
                sampling_params=SamplingParams(
                    end_id=2,
                    guided_decoding=GuidedDecodingParams(json={"type": "object"}),
                ),
            )
        assert len(processor.calls) == 1
        assert len(llm._stub_executor.submitted_sampling_params) == 1


@pytest.mark.cpu_only
class TestSamplingParamsConversion:
    """Tests for proto to SamplingParams conversion."""

    def test_basic_sampling_config(self):
        """Test basic sampling config conversion."""
        proto_config = pb2.SamplingConfig(
            beam_width=1,
            num_return_sequences=1,
            temperature=0.7,
            top_k=50,
            top_p=0.9,
        )
        output_config = pb2.OutputConfig()

        params = create_sampling_params_from_proto(
            proto_config=proto_config,
            output_config=output_config,
            max_tokens=100,
        )

        assert params.max_tokens == 100
        assert params.temperature == 0.7
        assert params.top_k == 50
        assert params.top_p == 0.9

    def test_beam_search_config(self):
        """Test beam search configuration."""
        proto_config = pb2.SamplingConfig(
            beam_width=4,
            num_return_sequences=2,
            length_penalty=1.2,
            early_stopping=1,
        )
        output_config = pb2.OutputConfig()

        params = create_sampling_params_from_proto(
            proto_config=proto_config,
            output_config=output_config,
            max_tokens=50,
        )

        assert params.use_beam_search is True
        assert params.best_of == 4
        assert params.n == 2
        assert params.length_penalty == 1.2

    def test_penalties_config(self):
        """Test penalty parameters conversion."""
        proto_config = pb2.SamplingConfig(
            repetition_penalty=1.1,
            presence_penalty=0.5,
            frequency_penalty=0.3,
        )
        output_config = pb2.OutputConfig()

        params = create_sampling_params_from_proto(
            proto_config=proto_config,
            output_config=output_config,
            max_tokens=100,
        )

        assert params.repetition_penalty == 1.1
        assert params.presence_penalty == 0.5
        assert params.frequency_penalty == 0.3

    def test_logprobs_config(self):
        """Test logprobs configuration."""
        proto_config = pb2.SamplingConfig()
        output_config = pb2.OutputConfig(
            logprobs=5,
            prompt_logprobs=3,
        )

        params = create_sampling_params_from_proto(
            proto_config=proto_config,
            output_config=output_config,
            max_tokens=100,
        )

        assert params.logprobs == 5
        assert params.prompt_logprobs == 3

    def test_guided_decoding_json_schema(self):
        """Test guided decoding with JSON schema."""
        proto_config = pb2.SamplingConfig()
        output_config = pb2.OutputConfig()
        guided_decoding = pb2.GuidedDecodingParams(
            guide_type=pb2.GuidedDecodingParams.GUIDE_TYPE_JSON_SCHEMA,
            guide='{"type": "object", "properties": {"name": {"type": "string"}}}',
        )

        params = create_sampling_params_from_proto(
            proto_config=proto_config,
            output_config=output_config,
            max_tokens=100,
            guided_decoding=guided_decoding,
        )

        assert params.guided_decoding is not None
        assert params.guided_decoding.json is not None

    def test_guided_decoding_regex(self):
        """Test guided decoding with regex."""
        proto_config = pb2.SamplingConfig()
        output_config = pb2.OutputConfig()
        guided_decoding = pb2.GuidedDecodingParams(
            guide_type=pb2.GuidedDecodingParams.GUIDE_TYPE_REGEX,
            guide=r"\d{3}-\d{4}",
        )

        params = create_sampling_params_from_proto(
            proto_config=proto_config,
            output_config=output_config,
            max_tokens=100,
            guided_decoding=guided_decoding,
        )

        assert params.guided_decoding is not None
        assert params.guided_decoding.regex is not None


@pytest.mark.cpu_only
class TestLoraRequestConversion:
    """Tests for proto to LoRARequest conversion."""

    def test_basic_lora_config(self):
        """Test basic LoRA config conversion."""
        lora_config = pb2.LoraConfig(task_id=123)

        request = create_lora_request_from_proto(lora_config)

        assert request is not None
        assert request.task_id == 123

    def test_none_lora_config(self):
        """Test None LoRA config returns None."""
        request = create_lora_request_from_proto(None)
        assert request is None


@pytest.mark.cpu_only
class TestDisaggregatedParamsConversion:
    """Tests for proto to DisaggregatedParams conversion."""

    def test_context_only_request(self):
        """Test context-only disaggregated request."""
        proto_params = pb2.DisaggregatedParams(
            request_type=pb2.DisaggregatedParams.REQUEST_TYPE_CONTEXT_ONLY,
            ctx_request_id="ctx-123",
        )

        params = create_disaggregated_params_from_proto(proto_params)

        assert params is not None
        assert params.ctx_request_id == "ctx-123"

    def test_generation_only_request(self):
        """Test generation-only disaggregated request."""
        proto_params = pb2.DisaggregatedParams(
            request_type=pb2.DisaggregatedParams.REQUEST_TYPE_GENERATION_ONLY,
            ctx_request_id="gen-456",
        )

        params = create_disaggregated_params_from_proto(proto_params)

        assert params is not None

    def test_context_phase_params(self):
        """Test context_phase_params maps first_gen_token_id to first_gen_tokens list."""
        proto_params = pb2.DisaggregatedParams(
            request_type=pb2.DisaggregatedParams.REQUEST_TYPE_GENERATION_ONLY,
            ctx_request_id="gen-789",
            context_phase_params=pb2.ContextPhaseParams(
                first_gen_token_id=42,
            ),
        )

        params = create_disaggregated_params_from_proto(proto_params)

        assert params is not None
        assert params.request_type == "generation_only"
        assert params.first_gen_tokens == [42]

    def test_context_phase_params_no_token(self):
        """Test context_phase_params with no first_gen_token_id leaves first_gen_tokens as None."""
        proto_params = pb2.DisaggregatedParams(
            request_type=pb2.DisaggregatedParams.REQUEST_TYPE_GENERATION_ONLY,
            context_phase_params=pb2.ContextPhaseParams(),
        )

        params = create_disaggregated_params_from_proto(proto_params)

        assert params is not None
        assert params.first_gen_tokens is None

    def test_none_params(self):
        """Test None disaggregated params returns None."""
        params = create_disaggregated_params_from_proto(None)
        assert params is None


@pytest.mark.cpu_only
class TestProtoMessages:
    """Tests for proto message structure."""

    def test_generate_request_structure(self):
        """Test GenerateRequest message structure."""
        request = pb2.GenerateRequest(
            request_id="test-123",
            tokenized=pb2.TokenizedInput(
                input_token_ids=[1, 2, 3, 4, 5],
                original_text="Hello world",
            ),
            sampling_config=pb2.SamplingConfig(temperature=0.8),
            max_tokens=50,
            streaming=True,
        )

        assert request.request_id == "test-123"
        assert list(request.tokenized.input_token_ids) == [1, 2, 3, 4, 5]
        assert request.tokenized.original_text == "Hello world"
        assert request.sampling_config.temperature == 0.8
        assert request.max_tokens == 50
        assert request.streaming is True

    def test_generate_response_chunk(self):
        """Test GenerateResponse with chunk."""
        response = pb2.GenerateResponse(
            request_id="test-123",
            chunk=pb2.GenerateStreamChunk(
                token_ids=[10, 11, 12],
                sequence_index=0,
                prompt_tokens=5,
                completion_tokens=3,
            ),
        )

        assert response.request_id == "test-123"
        assert list(response.chunk.token_ids) == [10, 11, 12]
        assert response.chunk.prompt_tokens == 5
        assert response.chunk.completion_tokens == 3

    def test_generate_response_complete(self):
        """Test GenerateResponse with complete."""
        response = pb2.GenerateResponse(
            request_id="test-123",
            complete=pb2.GenerateComplete(
                output_token_ids=[10, 11, 12, 13],
                finish_reason="stop",
                prompt_tokens=5,
                completion_tokens=4,
            ),
        )

        assert response.request_id == "test-123"
        assert list(response.complete.output_token_ids) == [10, 11, 12, 13]
        assert response.complete.finish_reason == "stop"

    def test_health_check_messages(self):
        """Test HealthCheck messages."""
        _request = pb2.HealthCheckRequest()  # noqa: F841 - verify message construction
        response = pb2.HealthCheckResponse(status="healthy")

        assert response.status == "healthy"

    def test_model_info_response(self):
        """Test GetModelInfoResponse message."""
        response = pb2.GetModelInfoResponse(
            model_id="meta-llama/Meta-Llama-3-8B",
            max_input_len=4096,
            max_seq_len=8192,
            vocab_size=32000,
        )

        assert response.model_id == "meta-llama/Meta-Llama-3-8B"
        assert response.max_input_len == 4096
        assert response.max_seq_len == 8192
        assert response.vocab_size == 32000

    def test_server_info_response(self):
        """Test GetServerInfoResponse message."""
        response = pb2.GetServerInfoResponse(
            version="0.17.0",
            backend="tensorrt-llm",
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            world_size=2,
        )

        assert response.version == "0.17.0"
        assert response.backend == "tensorrt-llm"
        assert response.tensor_parallel_size == 2
        assert response.world_size == 2

    def test_embed_messages(self):
        """Test Embed request and response messages."""
        request = pb2.EmbedRequest(
            request_id="embed-123",
            tokenized=pb2.TokenizedInput(input_token_ids=[1, 2, 3]),
        )
        response = pb2.EmbedResponse(
            request_id="embed-123",
            embedding=[0.1, 0.2, 0.3, 0.4],
            prompt_tokens=3,
        )

        assert request.request_id == "embed-123"
        assert response.request_id == "embed-123"
        assert list(response.embedding) == [0.1, 0.2, 0.3, 0.4]
        assert response.prompt_tokens == 3

    def test_abort_messages(self):
        """Test Abort request and response messages."""
        request = pb2.AbortRequest(request_id="abort-123")
        response = pb2.AbortResponse(success=True, message="Request aborted")

        assert request.request_id == "abort-123"
        assert response.success is True
        assert response.message == "Request aborted"


# ============================================================================
# Comprehensive SamplingParams conversion test
# ============================================================================


@pytest.mark.cpu_only
class TestComprehensiveSamplingParamsConversion:
    """Comprehensive test covering all proto fields for SamplingParams conversion.

    Ensures the proto version stays consistent with the actual SamplingParams.
    """

    def test_all_sampling_config_fields(self):
        """Test conversion of ALL SamplingConfig fields to SamplingParams.

        Sets every proto field to a non-default value and verifies the
        corresponding SamplingParams field is correctly mapped.
        """
        proto_config = pb2.SamplingConfig(
            beam_width=4,
            num_return_sequences=2,
            top_k=40,
            top_p=0.95,
            top_p_min=0.01,
            top_p_reset_ids=5,
            top_p_decay=0.99,
            seed=42,
            temperature=0.8,
            min_tokens=10,
            beam_search_diversity_rate=0.5,
            repetition_penalty=1.2,
            presence_penalty=0.6,
            frequency_penalty=0.4,
            length_penalty=1.1,
            early_stopping=1,
            no_repeat_ngram_size=3,
            min_p=0.05,
        )
        output_config = pb2.OutputConfig(
            logprobs=5,
            prompt_logprobs=3,
            return_context_logits=True,
            return_generation_logits=True,
            exclude_input_from_output=True,
        )
        embedding_bias = [0.0] * 10 + [1.5, -1.5]

        params = create_sampling_params_from_proto(
            proto_config=proto_config,
            output_config=output_config,
            max_tokens=256,
            stop=["<|endoftext|>", "<|end|>"],
            stop_token_ids=[50256],
            ignore_eos=True,
            bad=["badword1"],
            bad_token_ids=[100, 101],
            embedding_bias=embedding_bias,
        )

        # Beam search fields
        assert params.use_beam_search is True
        assert params.best_of == 4
        assert params.n == 2

        # Sampling fields
        assert params.top_k == 40
        assert params.top_p == pytest.approx(0.95)
        assert params.top_p_min == pytest.approx(0.01)
        assert params.top_p_reset_ids == 5
        assert params.top_p_decay == pytest.approx(0.99)
        assert params.seed == 42
        assert params.temperature == pytest.approx(0.8)
        assert params.min_tokens == 10
        assert params.min_p == pytest.approx(0.05)

        # Beam search specific
        assert params.beam_search_diversity_rate == pytest.approx(0.5)
        assert params.length_penalty == pytest.approx(1.1)
        assert params.early_stopping == 1
        assert params.no_repeat_ngram_size == 3

        # Penalties
        assert params.repetition_penalty == pytest.approx(1.2)
        assert params.presence_penalty == pytest.approx(0.6)
        assert params.frequency_penalty == pytest.approx(0.4)

        # OutputConfig fields
        assert params.logprobs == 5
        assert params.prompt_logprobs == 3
        assert params.return_context_logits is True
        assert params.return_generation_logits is True
        assert params.exclude_input_from_output is True

        # Other params
        assert params.max_tokens == 256
        assert params.detokenize is False  # key optimization
        assert params.ignore_eos is True

        # Stop/bad words (passed as strings/token IDs for TRT-LLM's _setup() to tokenize)
        assert params.stop == ["<|endoftext|>", "<|end|>"]
        assert params.stop_token_ids == [50256]
        assert params.bad == ["badword1"]
        assert params.bad_token_ids == [100, 101]

        # Embedding bias converted to torch.Tensor
        assert params.embedding_bias is not None
        assert params.embedding_bias == embedding_bias

    def test_embedding_bias_must_match_vocab_size(self):
        """Embedding bias is rejected when it cannot match model vocabulary."""
        with pytest.raises(ValueError, match="embedding_bias length"):
            create_sampling_params_from_proto(
                proto_config=pb2.SamplingConfig(),
                output_config=pb2.OutputConfig(),
                max_tokens=16,
                embedding_bias=[0.0, 0.0, 0.0],
                vocab_size=4,
            )

    def test_ignore_eos_flag(self):
        """Test that ignore_eos=True correctly sets ignore_eos on SamplingParams."""
        proto_config = pb2.SamplingConfig(temperature=0.7)
        output_config = pb2.OutputConfig()

        params = create_sampling_params_from_proto(
            proto_config=proto_config,
            output_config=output_config,
            max_tokens=100,
            ignore_eos=True,
        )

        assert params.ignore_eos is True

    def test_defaults_when_fields_unset(self):
        """Test that sensible defaults are applied for unset proto fields.

        Proto optional fields default to unset, but the conversion function
        applies safety defaults for temperature, top_p, and repetition_penalty.
        """
        proto_config = pb2.SamplingConfig()
        output_config = pb2.OutputConfig()

        params = create_sampling_params_from_proto(
            proto_config=proto_config,
            output_config=output_config,
            max_tokens=100,
        )

        assert params.temperature == 1.0  # default safety guard
        assert params.top_p == 1.0  # default safety guard
        assert params.repetition_penalty == 1.0  # default = no penalty
        assert params.detokenize is False

    def test_guided_decoding_all_types(self):
        """Test all guided decoding types map to correct GuidedDecodingParams fields."""
        proto_config = pb2.SamplingConfig()
        output_config = pb2.OutputConfig()

        # JSON (object mode)
        params = create_sampling_params_from_proto(
            proto_config=proto_config,
            output_config=output_config,
            max_tokens=100,
            guided_decoding=pb2.GuidedDecodingParams(
                guide_type=pb2.GuidedDecodingParams.GUIDE_TYPE_JSON,
                guide="{}",
            ),
        )
        assert params.guided_decoding is not None
        assert params.guided_decoding.json_object is True

        # JSON Schema
        schema = '{"type": "object", "properties": {"name": {"type": "string"}}}'
        params = create_sampling_params_from_proto(
            proto_config=proto_config,
            output_config=output_config,
            max_tokens=100,
            guided_decoding=pb2.GuidedDecodingParams(
                guide_type=pb2.GuidedDecodingParams.GUIDE_TYPE_JSON_SCHEMA,
                guide=schema,
            ),
        )
        assert params.guided_decoding is not None
        assert params.guided_decoding.json == schema

        # Regex
        params = create_sampling_params_from_proto(
            proto_config=proto_config,
            output_config=output_config,
            max_tokens=100,
            guided_decoding=pb2.GuidedDecodingParams(
                guide_type=pb2.GuidedDecodingParams.GUIDE_TYPE_REGEX,
                guide=r"\d{3}-\d{4}",
            ),
        )
        assert params.guided_decoding is not None
        assert params.guided_decoding.regex == r"\d{3}-\d{4}"

        # EBNF Grammar
        grammar = 'root ::= "hello" | "world"'
        params = create_sampling_params_from_proto(
            proto_config=proto_config,
            output_config=output_config,
            max_tokens=100,
            guided_decoding=pb2.GuidedDecodingParams(
                guide_type=pb2.GuidedDecodingParams.GUIDE_TYPE_EBNF_GRAMMAR,
                guide=grammar,
            ),
        )
        assert params.guided_decoding is not None
        assert params.guided_decoding.grammar == grammar


# ============================================================================
# Servicer validation tests (no GPU required)
# ============================================================================


@pytest.mark.cpu_only
class TestGenerateValidation:
    """Test that invalid gRPC requests return INVALID_ARGUMENT status.

    No GPU or model required — validation happens before LLM interaction.
    """

    def _servicer(self):
        """Create a servicer with no real LLM (validation aborts before use)."""
        return TrtllmServiceServicer(request_manager=None)

    def _assert_invalid_argument(self, request):
        """Assert that a GenerateRequest results in INVALID_ARGUMENT abort."""
        servicer = self._servicer()

        async def run():
            ctx = _MockContext()
            try:
                async for _ in servicer.Generate(request, ctx):
                    pass
            except grpc.aio.AbortError:
                # context.abort() raises AbortError to stop the RPC;
                # we catch it so we can inspect ctx.code / ctx.details below.
                pass
            return ctx.code, ctx.details

        code, details = _run_async(run())
        assert code == grpc.StatusCode.INVALID_ARGUMENT, (
            f"Expected INVALID_ARGUMENT, got {code}: {details}"
        )
        return details

    def test_missing_tokenized_input(self):
        """Request without tokenized field should be rejected."""
        request = pb2.GenerateRequest(
            request_id="test-no-tokenized",
            max_tokens=10,
        )
        details = self._assert_invalid_argument(request)
        assert "Missing tokenized input" in details


# ============================================================================
# End-to-end gRPC service tests (with real model)
# ============================================================================

default_model_name = "Qwen3/Qwen3-0.6B"


def get_model_path(model_name):
    engine_dir = os.environ.get("LLM_ENGINE_DIR", None)
    if engine_dir:
        return engine_dir
    return str(llm_models_root() / model_name)


@pytest.fixture(scope="class")
def grpc_service():
    """Create a real LLM, request manager, and servicer for e2e testing.

    Uses Qwen3-0.6B for minimal GPU resource usage.
    Shared across all tests in the class; class scope (not module) so the
    LLM is shut down and its GPU memory released before the multimodal
    class below creates its own LLM — with module scope both models are
    alive at once and the second one OOMs on A10.
    """
    model_path = get_model_path(default_model_name)
    llm = LLM(
        model=model_path,
        kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.4),
    )
    tokenizer = llm.tokenizer

    request_manager = GrpcRequestManager(llm)
    servicer = TrtllmServiceServicer(request_manager, model_path=model_path)

    yield llm, tokenizer, request_manager, servicer

    llm.shutdown()


def _run_async(coro):
    """Helper to run async code in sync tests."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


class _MockContext:
    """Minimal mock for grpc.aio.ServicerContext."""

    def __init__(self):
        self.code = None
        self.details = None

    def cancelled(self):
        return False

    async def abort(self, code, details=""):
        self.code = code
        self.details = details
        raise grpc.aio.AbortError(code, details)


@skip_no_gpu
class TestGrpcServiceEndToEnd:
    """End-to-end tests for the gRPC service flow.

    Tests the full pipeline: gRPC request -> servicer -> request manager -> LLM -> response.
    Uses Qwen3-0.6B for minimal GPU resource usage.
    """

    def test_generate_non_streaming(self, grpc_service):
        """Test non-streaming generation returns a complete response with token IDs."""
        llm, tokenizer, request_manager, servicer = grpc_service
        prompt_token_ids = tokenizer.encode("A B C")

        request = pb2.GenerateRequest(
            request_id="e2e-non-stream",
            tokenized=pb2.TokenizedInput(input_token_ids=prompt_token_ids),
            sampling_config=pb2.SamplingConfig(temperature=0.0),
            max_tokens=8,
            streaming=False,
        )

        async def run():
            responses = []
            async for resp in servicer.Generate(request, _MockContext()):
                responses.append(resp)
            return responses

        responses = _run_async(run())

        completes = [r for r in responses if r.HasField("complete")]
        assert len(completes) == 1

        resp = completes[0]
        assert resp.request_id == "e2e-non-stream"
        assert len(resp.complete.output_token_ids) > 0
        assert resp.complete.prompt_tokens == len(prompt_token_ids)
        assert resp.complete.completion_tokens == len(resp.complete.output_token_ids)
        assert resp.complete.finish_reason in ("stop", "length")

    def test_generate_streaming(self, grpc_service):
        """Test streaming generation returns delta chunks followed by a complete response."""
        llm, tokenizer, request_manager, servicer = grpc_service
        prompt_token_ids = tokenizer.encode("A B C")

        request = pb2.GenerateRequest(
            request_id="e2e-stream",
            tokenized=pb2.TokenizedInput(input_token_ids=prompt_token_ids),
            sampling_config=pb2.SamplingConfig(temperature=0.0),
            max_tokens=8,
            streaming=True,
        )

        async def run():
            responses = []
            async for resp in servicer.Generate(request, _MockContext()):
                responses.append(resp)
            return responses

        responses = _run_async(run())

        chunks = [r for r in responses if r.HasField("chunk")]
        completes = [r for r in responses if r.HasField("complete")]

        # Should have at least one streaming chunk
        assert len(chunks) >= 1
        # Each chunk should have delta tokens
        for chunk_resp in chunks:
            assert len(chunk_resp.chunk.token_ids) > 0

        # Reassemble all delta tokens and verify they match the complete response
        all_streamed_tokens = []
        for chunk_resp in chunks:
            all_streamed_tokens.extend(chunk_resp.chunk.token_ids)

        assert len(completes) == 1
        complete_tokens = list(completes[0].complete.output_token_ids)
        assert all_streamed_tokens == complete_tokens

    def test_health_check(self, grpc_service):
        """Test HealthCheck RPC returns healthy status."""
        _, _, _, servicer = grpc_service

        async def run():
            return await servicer.HealthCheck(pb2.HealthCheckRequest(), _MockContext())

        response = _run_async(run())
        assert response.status == "OK"

    def test_abort_nonexistent_request(self, grpc_service):
        """Test aborting a request that doesn't exist returns failure."""
        _, _, _, servicer = grpc_service

        async def run():
            return await servicer.Abort(pb2.AbortRequest(request_id="nonexistent"), _MockContext())

        response = _run_async(run())
        assert response.success is False

    def test_get_model_info(self, grpc_service):
        """Test GetModelInfo RPC returns model metadata."""
        _, _, _, servicer = grpc_service

        async def run():
            return await servicer.GetModelInfo(pb2.GetModelInfoRequest(), _MockContext())

        response = _run_async(run())
        assert response.vocab_size > 0

    def test_get_server_info(self, grpc_service):
        """Test GetServerInfo RPC returns server metadata."""
        _, _, _, servicer = grpc_service

        async def run():
            return await servicer.GetServerInfo(pb2.GetServerInfoRequest(), _MockContext())

        response = _run_async(run())
        assert response.backend == "tensorrt-llm"
        assert response.world_size >= 1


# ============================================================================
# End-to-end multimodal gRPC service tests (with VLM model)
# ============================================================================

vlm_model_name = "Qwen3/Qwen3-VL-2B-Instruct"


def get_test_image_path():
    return str(llm_models_root() / "multimodals" / "test_data" / "seashore.png")


@pytest.fixture(scope="class")
def grpc_vlm_service():
    """Create a real VLM LLM, request manager, and servicer for multimodal e2e testing.

    Uses Qwen3-VL-2B-Instruct for vision-language model testing.
    Shared across all tests in the class; class scope so this LLM does not
    coexist with the one from grpc_service (see note there).
    """
    model_path = get_model_path(vlm_model_name)
    llm = LLM(
        model=model_path,
        kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.6, use_kv_cache_manager_v2=True),
        load_format="dummy",
    )
    tokenizer = llm.tokenizer

    request_manager = GrpcRequestManager(llm)
    servicer = TrtllmServiceServicer(request_manager, model_path=model_path)

    yield llm, tokenizer, request_manager, servicer

    llm.shutdown()


@skip_no_gpu
class TestGrpcMultimodalEndToEnd:
    """End-to-end tests for multimodal gRPC service flow.

    Tests the full pipeline: gRPC request with image bytes -> servicer ->
    request manager -> VLM -> response.
    Uses Qwen3-VL-2B-Instruct with test images from LLM_MODELS_ROOT.
    """

    def test_generate_with_image(self, grpc_vlm_service):
        """Test non-streaming generation with a single image input."""
        llm, tokenizer, request_manager, servicer = grpc_vlm_service

        # Build a chat prompt with image placeholder
        prompt = (
            "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
            "Describe this image briefly.<|im_end|>\n<|im_start|>assistant\n"
        )
        prompt_token_ids = tokenizer.encode(prompt)

        # Load test image as raw bytes
        image_path = get_test_image_path()
        with open(image_path, "rb") as f:
            image_bytes = f.read()

        request_id = "e2e-mm-single"
        request = pb2.GenerateRequest(
            request_id=request_id,
            tokenized=pb2.TokenizedInput(input_token_ids=prompt_token_ids),
            multimodal_input=pb2.MultimodalInput(image_data=[image_bytes]),
            sampling_config=pb2.SamplingConfig(temperature=0.0),
            max_tokens=32,
            streaming=False,
        )

        async def run():
            responses = []
            async for resp in servicer.Generate(request, _MockContext()):
                responses.append(resp)
            return responses

        responses = _run_async(run())

        completes = [r for r in responses if r.HasField("complete")]
        assert len(completes) == 1

        resp = completes[0]
        assert resp.request_id == request_id
        assert len(resp.complete.output_token_ids) > 0
        assert resp.complete.finish_reason in ("stop", "length")

    def test_generate_with_image_streaming(self, grpc_vlm_service):
        """Test streaming generation with a single image input."""
        llm, tokenizer, request_manager, servicer = grpc_vlm_service

        prompt = (
            "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
            "What do you see?<|im_end|>\n<|im_start|>assistant\n"
        )
        prompt_token_ids = tokenizer.encode(prompt)

        image_path = get_test_image_path()
        with open(image_path, "rb") as f:
            image_bytes = f.read()

        request_id = "e2e-mm-stream"
        request = pb2.GenerateRequest(
            request_id=request_id,
            tokenized=pb2.TokenizedInput(input_token_ids=prompt_token_ids),
            multimodal_input=pb2.MultimodalInput(image_data=[image_bytes]),
            sampling_config=pb2.SamplingConfig(temperature=0.0),
            max_tokens=32,
            streaming=True,
        )

        async def run():
            responses = []
            async for resp in servicer.Generate(request, _MockContext()):
                responses.append(resp)
            return responses

        responses = _run_async(run())

        chunks = [r for r in responses if r.HasField("chunk")]
        completes = [r for r in responses if r.HasField("complete")]

        assert len(chunks) >= 1
        for chunk_resp in chunks:
            assert len(chunk_resp.chunk.token_ids) > 0

        # Reassemble all delta tokens and verify they match the complete response
        all_streamed_tokens = []
        for chunk_resp in chunks:
            all_streamed_tokens.extend(chunk_resp.chunk.token_ids)

        assert len(completes) == 1
        complete_tokens = list(completes[0].complete.output_token_ids)
        assert all_streamed_tokens == complete_tokens

    def test_generate_with_rgba_image(self, grpc_vlm_service):
        """Test that RGBA images (PNG with alpha) are handled correctly via RGB conversion."""
        llm, tokenizer, request_manager, servicer = grpc_vlm_service

        prompt = (
            "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
            "Describe this image.<|im_end|>\n<|im_start|>assistant\n"
        )
        prompt_token_ids = tokenizer.encode(prompt)

        # Create a synthetic RGBA image to test RGB conversion
        rgba_image = Image.new("RGBA", (64, 64), (255, 0, 0, 128))
        buf = io.BytesIO()
        rgba_image.save(buf, format="PNG")
        image_bytes = buf.getvalue()

        request = pb2.GenerateRequest(
            request_id="e2e-mm-rgba",
            tokenized=pb2.TokenizedInput(input_token_ids=prompt_token_ids),
            multimodal_input=pb2.MultimodalInput(image_data=[image_bytes]),
            sampling_config=pb2.SamplingConfig(temperature=0.0),
            max_tokens=16,
            streaming=False,
        )

        async def run():
            responses = []
            async for resp in servicer.Generate(request, _MockContext()):
                responses.append(resp)
            return responses

        responses = _run_async(run())

        completes = [r for r in responses if r.HasField("complete")]
        assert len(completes) == 1
        assert len(completes[0].complete.output_token_ids) > 0
