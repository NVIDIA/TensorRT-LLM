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

import threading
import time
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

from tensorrt_llm._torch.pyexecutor.engine.runners.encoder_decoder import EncoderDecoderRunner
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._torch.pyexecutor.scheduler import SchedulerOutput
from tensorrt_llm.bindings import DataType
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.llmapi import (
    LLM,
    CudaGraphConfig,
    EncodeCudaGraphConfig,
    KvCacheConfig,
    RequestError,
    RequestOutput,
    SamplingParams,
    SchedulerConfig,
)

from ..conftest import llm_models_root, skip_pre_ada

_SOURCE_TEXT = "translate English to German: The house is wonderful."
_MIXED_ENCODER_SOURCE_TEXTS = [
    _SOURCE_TEXT,
    "translate English to German: The book is on the table.",
]
_MAX_NEW_TOKENS = 4
_MAX_SEQUENCE_LENGTH = 64
_MAX_KV_TOKENS = 256
_MIN_GPU_MEMORY_MB = 16_000
_FLAN_T5_XXL_MIN_GPU_MEMORY_MB = 80_000
_FREE_GPU_MEMORY_FRACTION = 0.2
_CROSS_KV_CACHE_FRACTION = 0.5
_EXPECTED_TRANSLATION_FRAGMENT = "Haus"
_EXPECTED_OUTPUT_TOKEN_IDS_BY_MODEL = {
    "t5-small": [644, 4598, 229, 19250],
    "t5-base": [644, 4598, 229, 19250],
    "t5-large": [644, 4598, 229, 19250],
    "flan-t5-small": [644, 4598, 229, 9685],
    "byt5-small": [258, 35, 119, 114],
}
# Known HF references for returned beam hypotheses. The tests exact-match greedy
# outputs and the best beam when a reference is available; lower-ranked BF16
# alternatives can differ on very close scores, so beam tests also assert that
# all requested outputs are present, non-empty, and distinct.
_HF_BEAM_OUTPUT_TOKEN_IDS_BY_MODEL_AND_BEAMS = {
    ("t5-small", 2): [
        [644, 4598, 229, 19250],
        [644, 4598, 229, 3],
    ],
    ("t5-base", 2): [
        [644, 4598, 229, 19250],
        [644, 4598, 229, 3],
    ],
    ("t5-large", 2): [
        [644, 4598, 229, 19250],
        [644, 4598, 229, 26820],
    ],
    ("flan-t5-small", 2): [
        [644, 4598, 229, 9685],
        [644, 4598, 229, 19250],
    ],
}
_MIXED_ENCODER_OUTPUT_TOKEN_IDS_BY_MODEL_AND_BEAMS = {
    ("t5-small", 1): [
        [[644, 4598, 229, 19250]],
        [[644, 4675, 4186, 219]],
    ],
    ("t5-small", 2): [
        _HF_BEAM_OUTPUT_TOKEN_IDS_BY_MODEL_AND_BEAMS[("t5-small", 2)],
        [
            [644, 4675, 4186, 219],
            [644, 4675, 229, 219],
        ],
    ],
    ("flan-t5-small", 2): [
        _HF_BEAM_OUTPUT_TOKEN_IDS_BY_MODEL_AND_BEAMS[("flan-t5-small", 2)],
        [
            [316, 4675, 229, 219],
            [316, 4675, 229, 256],
        ],
    ],
}
_MIXED_ENCODER_EXPECTED_TEXT_FRAGMENTS_BY_MODEL = {
    "t5-small": [_EXPECTED_TRANSLATION_FRAGMENT, "Buch"],
    "flan-t5-small": [_EXPECTED_TRANSLATION_FRAGMENT, "Buch"],
}
_MIXED_CONTEXT_GENERATION_MAX_NEW_TOKENS = 8


def _test_case(
    model_name: str,
    torch_dtype: str,
    use_kv_cache_manager_v2: bool,
    enable_cuda_graph: bool,
    num_beams: int,
    num_return_sequences: int,
    exact_match: bool,
    feature_id: str,
    cuda_graph_batch_sizes: list[int] | None = None,
    disable_overlap_scheduler: bool = True,
    tensor_parallel_size: int = 1,
    marks=None,
):
    if num_beams == 1:
        expected_output_token_ids = (
            [_EXPECTED_OUTPUT_TOKEN_IDS_BY_MODEL[model_name]]
            if model_name in _EXPECTED_OUTPUT_TOKEN_IDS_BY_MODEL
            else None
        )
    elif num_return_sequences == num_beams:
        expected_output_token_ids = _HF_BEAM_OUTPUT_TOKEN_IDS_BY_MODEL_AND_BEAMS.get(
            (model_name, num_beams)
        )
    else:
        expected_output_token_ids = (
            [_EXPECTED_OUTPUT_TOKEN_IDS_BY_MODEL[model_name]]
            if model_name in _EXPECTED_OUTPUT_TOKEN_IDS_BY_MODEL
            else None
        )

    assert not exact_match or expected_output_token_ids is not None

    param_kwargs = {"id": f"{feature_id}-{model_name}"}
    if marks is not None:
        param_kwargs["marks"] = marks

    return pytest.param(
        model_name,
        expected_output_token_ids,
        torch_dtype,
        use_kv_cache_manager_v2,
        enable_cuda_graph,
        num_beams,
        num_return_sequences,
        exact_match,
        cuda_graph_batch_sizes,
        disable_overlap_scheduler,
        tensor_parallel_size,
        **param_kwargs,
    )


_TEST_CASES = [
    # Primary coverage: V2 cache manager and beam search across model sizes.
    # CUDA graphs are enabled everywhere except one eager greedy smoke case
    # because deployments almost always enable them.
    _test_case(
        model_name="flan-t5-small",
        torch_dtype="bfloat16",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=True,
        num_beams=2,
        num_return_sequences=2,
        exact_match=False,
        cuda_graph_batch_sizes=[2],
        feature_id="bf16-kv-v2-cuda-graph-on-beam2",
    ),
    _test_case(
        model_name="t5-base",
        torch_dtype="bfloat16",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=True,
        num_beams=2,
        num_return_sequences=2,
        exact_match=False,
        cuda_graph_batch_sizes=[2],
        feature_id="bf16-kv-v2-cuda-graph-on-beam2",
    ),
    _test_case(
        model_name="t5-large",
        torch_dtype="bfloat16",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=True,
        num_beams=2,
        num_return_sequences=2,
        exact_match=False,
        cuda_graph_batch_sizes=[2],
        feature_id="bf16-kv-v2-cuda-graph-on-beam2",
    ),
    _test_case(
        model_name="flan-t5-base",
        torch_dtype="bfloat16",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=True,
        num_beams=2,
        num_return_sequences=2,
        exact_match=False,
        cuda_graph_batch_sizes=[2],
        feature_id="bf16-kv-v2-cuda-graph-on-beam2",
    ),
    _test_case(
        model_name="flan-t5-large",
        torch_dtype="bfloat16",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=True,
        num_beams=2,
        num_return_sequences=2,
        exact_match=False,
        cuda_graph_batch_sizes=[2],
        feature_id="bf16-kv-v2-cuda-graph-on-beam2",
    ),
    _test_case(
        model_name="flan-t5-xl",
        torch_dtype="bfloat16",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=True,
        num_beams=2,
        num_return_sequences=2,
        exact_match=False,
        cuda_graph_batch_sizes=[2],
        feature_id="bf16-kv-v2-cuda-graph-on-beam2",
    ),
    _test_case(
        model_name="flan-t5-xxl",
        torch_dtype="bfloat16",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=True,
        num_beams=2,
        num_return_sequences=2,
        exact_match=False,
        cuda_graph_batch_sizes=[2],
        feature_id="bf16-kv-v2-cuda-graph-on-beam2",
        marks=pytest.mark.skip_less_device_memory(_FLAN_T5_XXL_MIN_GPU_MEMORY_MB),
    ),
    # Eager (non-CUDA-graph) greedy smoke.
    _test_case(
        model_name="t5-small",
        torch_dtype="bfloat16",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=False,
        num_beams=1,
        num_return_sequences=1,
        exact_match=True,
        feature_id="bf16-kv-v2-cuda-graph-off-greedy",
    ),
    _test_case(
        model_name="t5-small",
        torch_dtype="bfloat16",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=True,
        num_beams=1,
        num_return_sequences=1,
        exact_match=True,
        cuda_graph_batch_sizes=[2],
        feature_id="bf16-kv-v2-cuda-graph-on-greedy",
    ),
    _test_case(
        model_name="t5-small",
        torch_dtype="bfloat16",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=True,
        num_beams=2,
        num_return_sequences=2,
        exact_match=False,
        cuda_graph_batch_sizes=[2],
        feature_id="bf16-kv-v2-cuda-graph-on-beam2",
    ),
    # Precision coverage for beam search.
    _test_case(
        model_name="t5-small",
        torch_dtype="float16",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=True,
        num_beams=2,
        num_return_sequences=2,
        exact_match=False,
        cuda_graph_batch_sizes=[2],
        feature_id="fp16-kv-v2-cuda-graph-on-beam2",
    ),
    _test_case(
        model_name="t5-small",
        torch_dtype="float32",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=True,
        num_beams=2,
        num_return_sequences=2,
        exact_match=False,
        cuda_graph_batch_sizes=[2],
        feature_id="fp32-kv-v2-cuda-graph-on-beam2",
    ),
    _test_case(
        model_name="flan-t5-small",
        torch_dtype="float16",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=True,
        num_beams=2,
        num_return_sequences=2,
        exact_match=False,
        cuda_graph_batch_sizes=[2],
        feature_id="fp16-kv-v2-cuda-graph-on-beam2",
    ),
    _test_case(
        model_name="flan-t5-small",
        torch_dtype="float32",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=True,
        num_beams=2,
        num_return_sequences=2,
        exact_match=False,
        cuda_graph_batch_sizes=[2],
        feature_id="fp32-kv-v2-cuda-graph-on-beam2",
    ),
    # Precision coverage for greedy decoding.
    _test_case(
        model_name="t5-small",
        torch_dtype="float16",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=True,
        num_beams=1,
        num_return_sequences=1,
        exact_match=True,
        cuda_graph_batch_sizes=[2],
        feature_id="fp16-kv-v2-cuda-graph-on-greedy",
    ),
    _test_case(
        model_name="t5-small",
        torch_dtype="float32",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=True,
        num_beams=1,
        num_return_sequences=1,
        exact_match=True,
        cuda_graph_batch_sizes=[2],
        feature_id="fp32-kv-v2-cuda-graph-on-greedy",
    ),
    _test_case(
        model_name="flan-t5-small",
        torch_dtype="bfloat16",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=True,
        num_beams=1,
        num_return_sequences=1,
        exact_match=True,
        cuda_graph_batch_sizes=[2],
        feature_id="bf16-kv-v2-cuda-graph-on-greedy",
    ),
    _test_case(
        model_name="flan-t5-small",
        torch_dtype="float16",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=True,
        num_beams=1,
        num_return_sequences=1,
        exact_match=True,
        cuda_graph_batch_sizes=[2],
        feature_id="fp16-kv-v2-cuda-graph-on-greedy",
    ),
    _test_case(
        model_name="flan-t5-small",
        torch_dtype="float32",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=True,
        num_beams=1,
        num_return_sequences=1,
        exact_match=True,
        cuda_graph_batch_sizes=[2],
        feature_id="fp32-kv-v2-cuda-graph-on-greedy",
    ),
    # ByT5 sanity coverage keeps the known-stable expected output path. Its
    # byte-level greedy logits are numerically borderline (the pinned
    # reference already differs on Blackwell even in eager mode), so keep the
    # exact eager configuration that the L40S/H100 CI has validated instead
    # of re-pinning outputs under CUDA graphs.
    _test_case(
        model_name="byt5-small",
        torch_dtype="bfloat16",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=False,
        num_beams=1,
        num_return_sequences=1,
        exact_match=True,
        feature_id="bf16-kv-v2-cuda-graph-off-greedy",
    ),
    # Overlap-scheduler cases: outputs must be identical to the non-overlap
    # runs above.
    _test_case(
        model_name="t5-small",
        torch_dtype="bfloat16",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=True,
        num_beams=1,
        num_return_sequences=1,
        exact_match=True,
        cuda_graph_batch_sizes=[2],
        disable_overlap_scheduler=False,
        feature_id="bf16-kv-v2-cuda-graph-on-greedy-overlap",
    ),
    _test_case(
        model_name="t5-small",
        torch_dtype="bfloat16",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=True,
        num_beams=2,
        num_return_sequences=2,
        exact_match=False,
        cuda_graph_batch_sizes=[2],
        disable_overlap_scheduler=False,
        feature_id="bf16-kv-v2-cuda-graph-on-beam2-overlap",
    ),
    # Tensor parallelism (TP=2) coverage
    _test_case(
        model_name="t5-small",
        torch_dtype="bfloat16",
        use_kv_cache_manager_v2=True,
        enable_cuda_graph=True,
        num_beams=1,
        num_return_sequences=1,
        exact_match=True,
        tensor_parallel_size=2,
        feature_id="bf16-kv-v2-cuda-graph-on-greedy-tp2",
        marks=pytest.mark.skip_less_device(2),
    ),
]


def _mixed_batch_test_case(
    model_name: str,
    torch_dtype: str,
    use_kv_cache_manager_v2: bool,
    num_beams: int,
    num_return_sequences: int,
    exact_match: bool,
    feature_id: str,
):
    expected_output_token_ids_by_request = (
        _MIXED_ENCODER_OUTPUT_TOKEN_IDS_BY_MODEL_AND_BEAMS.get((model_name, num_beams))
        if exact_match or num_beams > 1
        else None
    )
    assert not exact_match or expected_output_token_ids_by_request is not None

    return pytest.param(
        model_name,
        expected_output_token_ids_by_request,
        torch_dtype,
        use_kv_cache_manager_v2,
        num_beams,
        num_return_sequences,
        exact_match,
        id=f"{feature_id}-{model_name}",
    )


_MIXED_BATCH_TEST_CASES = [
    _mixed_batch_test_case(
        model_name="t5-small",
        torch_dtype="bfloat16",
        use_kv_cache_manager_v2=True,
        num_beams=2,
        num_return_sequences=2,
        exact_match=False,
        feature_id="bf16-kv-v2-decoder-cuda-graph-on-beam2-batch2",
    ),
    _mixed_batch_test_case(
        model_name="flan-t5-small",
        torch_dtype="bfloat16",
        use_kv_cache_manager_v2=True,
        num_beams=2,
        num_return_sequences=2,
        exact_match=False,
        feature_id="bf16-kv-v2-decoder-cuda-graph-on-beam2-batch2",
    ),
    _mixed_batch_test_case(
        model_name="t5-small",
        torch_dtype="bfloat16",
        use_kv_cache_manager_v2=True,
        num_beams=1,
        num_return_sequences=1,
        exact_match=True,
        feature_id="bf16-kv-v2-decoder-cuda-graph-on-greedy-batch2",
    ),
    _mixed_batch_test_case(
        model_name="t5-small",
        torch_dtype="float32",
        use_kv_cache_manager_v2=True,
        num_beams=1,
        num_return_sequences=1,
        exact_match=True,
        feature_id="fp32-kv-v2-decoder-cuda-graph-on-greedy-batch2",
    ),
]


pytestmark = [
    pytest.mark.skip_less_device(1),
    pytest.mark.skip_less_device_memory(_MIN_GPU_MEMORY_MB),
    pytest.mark.threadleak(enabled=False),
]


def _get_t5_model_path(model_name: str) -> str:
    try:
        models_root = Path(llm_models_root())
    except AssertionError as exc:
        pytest.skip(str(exc))

    model_path = models_root / model_name
    if not model_path.exists():
        pytest.skip(f"{model_name} is not available under {models_root}")
    return str(model_path)


def _sampling_params(num_beams: int, num_return_sequences: int) -> SamplingParams:
    if num_beams == 1:
        assert num_return_sequences == 1
        return SamplingParams(
            max_tokens=_MAX_NEW_TOKENS,
            temperature=0.0,
        )

    return SamplingParams(
        best_of=num_beams,
        max_tokens=_MAX_NEW_TOKENS,
        n=num_return_sequences,
        temperature=0.0,
        use_beam_search=True,
    )


def _decoder_cuda_graph_config(
    batch_sizes: list[int] | None = None,
) -> CudaGraphConfig:
    # CudaGraphConfig is decode-only. It keeps encoder CUDA graphs disabled,
    # which is what mixed encoder-length tests want while still covering
    # decoder graph capture/replay.
    return CudaGraphConfig(
        batch_sizes=batch_sizes or [1],
        enable_padding=True,
    )


def _assert_decoder_cuda_graphs_captured(llm: LLM) -> None:
    """Introspect the in-process engine (single-process mode only).

    Guards against the engine silently declining decoder graphs: without it a
    workspace-sizing regression that disables capture would still pass the
    output checks. The enc-dec encoder step stays eager.
    """
    assert isinstance(llm._executor, BaseWorker)
    assert llm._executor.engine is not None
    model_engine = llm._executor.engine.model_engine
    assert isinstance(model_engine._runner, EncoderDecoderRunner)
    assert not model_engine._runner._encoder_stage._encoder_cuda_graph_runner.enabled
    assert model_engine.cuda_graph_runner.enabled
    assert model_engine.cuda_graph_runner.graphs


class _SleepLogitsProcessor:
    def __init__(self, delay_seconds: float) -> None:
        self.delay_seconds = delay_seconds

    def __call__(self, req_id, logits, token_ids, stream_ptr, client_id) -> None:
        time.sleep(self.delay_seconds)


def _assert_t5_response(
    response: RequestOutput,
    num_return_sequences: int,
    max_tokens: int = _MAX_NEW_TOKENS,
) -> list[list[int]]:
    assert response.finished

    assert len(response.outputs) == num_return_sequences
    token_ids_by_output = []
    for output in response.outputs:
        assert output.token_ids is not None
        assert 0 < len(output.token_ids) <= max_tokens
        token_ids_by_output.append(output.token_ids)
    return token_ids_by_output


def _print_generated_text(
    tokenizer, case_id: str, label: str, token_ids_by_output: list[list[int]]
) -> None:
    for output_idx, token_ids in enumerate(token_ids_by_output):
        text = tokenizer.decode(token_ids, skip_special_tokens=True)
        print(f"{case_id} {label}[{output_idx}]: {text!r} token_ids={token_ids}")


def _assert_expected_generation(
    tokenizer,
    token_ids_by_output: list[list[int]],
    exact_match: bool,
    expected_token_ids_by_output: list[list[int]] | None,
    expected_text_fragment: str = _EXPECTED_TRANSLATION_FRAGMENT,
) -> None:
    decoded_text_by_output = [
        tokenizer.decode(token_ids, skip_special_tokens=True) for token_ids in token_ids_by_output
    ]
    assert all(decoded_text_by_output)
    if expected_token_ids_by_output is None:
        assert all(expected_text_fragment in text for text in decoded_text_by_output)
    elif exact_match:
        assert token_ids_by_output == expected_token_ids_by_output
    elif len(expected_token_ids_by_output) > 1:
        assert {tuple(token_ids) for token_ids in token_ids_by_output} == {
            tuple(token_ids) for token_ids in expected_token_ids_by_output
        }
    else:
        assert token_ids_by_output[0] == expected_token_ids_by_output[0]
    if len(token_ids_by_output) > 1:
        assert len({tuple(token_ids) for token_ids in token_ids_by_output}) == len(
            token_ids_by_output
        )
    if not exact_match:
        return

    assert expected_token_ids_by_output is not None
    assert token_ids_by_output == expected_token_ids_by_output


@pytest.mark.parametrize("disable_overlap_scheduler", [False, True])
def test_t5_v2_decode_beyond_encoder_length(
    monkeypatch: pytest.MonkeyPatch, disable_overlap_scheduler: bool
) -> None:
    monkeypatch.setenv("TRTLLM_SKIP_KV_CACHE_ESTIMATION", "1")
    monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
    model_path = _get_t5_model_path("t5-small")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    max_new_tokens = 32
    assert max(len(tokenizer.encode(text)) for text in _MIXED_ENCODER_SOURCE_TEXTS) < max_new_tokens
    sampling_params = SamplingParams(max_tokens=max_new_tokens, temperature=0.0, ignore_eos=True)
    outputs_by_manager = []
    for use_v2 in (False, True):
        with LLM(
            model_path,
            backend="pytorch",
            attn_backend="TRTLLM",
            cuda_graph_config=_decoder_cuda_graph_config([1, 2]),
            disable_overlap_scheduler=disable_overlap_scheduler,
            dtype="bfloat16",
            enable_chunked_prefill=False,
            kv_cache_config=KvCacheConfig(
                use_kv_cache_manager_v2=use_v2,
                enable_block_reuse=use_v2,
                max_tokens=_MAX_KV_TOKENS,
                free_gpu_memory_fraction=_FREE_GPU_MEMORY_FRACTION,
                cross_kv_cache_fraction=_CROSS_KV_CACHE_FRACTION,
            ),
            max_batch_size=2,
            max_input_len=_MAX_SEQUENCE_LENGTH,
            max_num_tokens=_MAX_SEQUENCE_LENGTH,
            max_seq_len=_MAX_SEQUENCE_LENGTH,
            model_kwargs={"torch_dtype": "bfloat16"},
            scheduler_config=SchedulerConfig(use_python_scheduler=True),
        ) as llm:
            assert not llm._executor.engine.model_engine.attn_runtime_features.cache_reuse
            rounds = []
            for _ in range(2):
                responses = llm.generate(
                    _MIXED_ENCODER_SOURCE_TEXTS, sampling_params=sampling_params, use_tqdm=False
                )
                tokens = [list(response.outputs[0].token_ids) for response in responses]
                assert all(len(output) == max_new_tokens for output in tokens)
                rounds.append(tokens)
            _assert_decoder_cuda_graphs_captured(llm)
            assert rounds[0] == rounds[1]
            outputs_by_manager.append(rounds[0])
    assert outputs_by_manager[0] == outputs_by_manager[1]


def _run_t5_pytorch_generate_encoder_decoder(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    expected_output_token_ids_by_output: list[list[int]] | None,
    torch_dtype: str,
    use_kv_cache_manager_v2: bool,
    enable_cuda_graph: bool,
    num_beams: int,
    num_return_sequences: int,
    exact_match: bool,
    cuda_graph_batch_sizes: list[int] | None,
    disable_overlap_scheduler: bool = True,
    tensor_parallel_size: int = 1,
) -> None:
    monkeypatch.setenv("TRTLLM_SKIP_KV_CACHE_ESTIMATION", "1")

    model_path = _get_t5_model_path(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    case_id = (
        f"model={model_name}, dtype={torch_dtype}, kv_v2={use_kv_cache_manager_v2}, "
        f"cuda_graph={enable_cuda_graph}, beams={num_beams}, returns={num_return_sequences}, "
        f"overlap={not disable_overlap_scheduler}, tp={tensor_parallel_size}"
    )
    sampling_params = _sampling_params(num_beams, num_return_sequences)

    with LLM(
        model_path,
        backend="pytorch",
        attn_backend="TRTLLM",
        cuda_graph_config=_decoder_cuda_graph_config(cuda_graph_batch_sizes)
        if enable_cuda_graph
        else None,
        disable_overlap_scheduler=disable_overlap_scheduler,
        dtype=torch_dtype,
        enable_chunked_prefill=False,
        tensor_parallel_size=tensor_parallel_size,
        kv_cache_config=KvCacheConfig(
            enable_block_reuse=False,
            max_tokens=_MAX_KV_TOKENS,
            free_gpu_memory_fraction=_FREE_GPU_MEMORY_FRACTION,
            cross_kv_cache_fraction=_CROSS_KV_CACHE_FRACTION,
            use_kv_cache_manager_v2=use_kv_cache_manager_v2,
        ),
        max_batch_size=max(cuda_graph_batch_sizes or [1]),
        max_beam_width=num_beams,
        max_input_len=_MAX_SEQUENCE_LENGTH,
        max_num_tokens=_MAX_SEQUENCE_LENGTH,
        max_seq_len=_MAX_SEQUENCE_LENGTH,
        model_kwargs={"torch_dtype": torch_dtype},
        scheduler_config=SchedulerConfig(use_python_scheduler=True),
    ) as llm:
        response = llm.generate(
            _SOURCE_TEXT,
            sampling_params=sampling_params,
            use_tqdm=False,
        )
        token_ids = _assert_t5_response(
            response,
            num_return_sequences=num_return_sequences,
        )
        _print_generated_text(tokenizer, case_id, "output", token_ids)
        _assert_expected_generation(
            tokenizer,
            token_ids,
            exact_match,
            expected_output_token_ids_by_output,
        )


@skip_pre_ada
def test_t5_pytorch_fp8_self_cache_with_model_dtype_cross_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRTLLM_SKIP_KV_CACHE_ESTIMATION", "1")
    monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
    model_path = _get_t5_model_path("t5-small")
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    with LLM(
        model_path,
        backend="pytorch",
        attn_backend="TRTLLM",
        dtype="bfloat16",
        model_kwargs={"torch_dtype": "bfloat16"},
        cuda_graph_config=None,
        disable_overlap_scheduler=True,
        enable_chunked_prefill=False,
        kv_cache_config=KvCacheConfig(
            dtype="fp8",
            enable_block_reuse=False,
            max_tokens=_MAX_KV_TOKENS,
            free_gpu_memory_fraction=_FREE_GPU_MEMORY_FRACTION,
            cross_kv_cache_fraction=_CROSS_KV_CACHE_FRACTION,
            use_kv_cache_manager_v2=False,
        ),
        max_batch_size=1,
        max_beam_width=1,
        max_input_len=_MAX_SEQUENCE_LENGTH,
        max_num_tokens=_MAX_SEQUENCE_LENGTH,
        max_seq_len=_MAX_SEQUENCE_LENGTH,
        scheduler_config=SchedulerConfig(use_python_scheduler=True),
    ) as llm:
        resources = llm._executor.engine.resource_manager
        self_cache = resources.get_resource_manager(ResourceManagerType.KV_CACHE_MANAGER)
        cross_cache = resources.get_resource_manager(ResourceManagerType.CROSS_KV_CACHE_MANAGER)
        assert self_cache.dtype == DataType.FP8
        assert cross_cache.dtype == DataType.BF16

        previous_token_ids = None
        for _ in range(3):
            response = llm.generate(_SOURCE_TEXT, _sampling_params(1, 1), use_tqdm=False)
            token_ids = _assert_t5_response(response, num_return_sequences=1)
            _assert_expected_generation(
                tokenizer, token_ids, exact_match=False, expected_token_ids_by_output=None
            )
            if previous_token_ids is not None:
                assert token_ids == previous_token_ids
            previous_token_ids = token_ids


@pytest.mark.parametrize(
    "model_name,expected_output_token_ids_by_output,torch_dtype,use_kv_cache_manager_v2,"
    "enable_cuda_graph,num_beams,num_return_sequences,exact_match,cuda_graph_batch_sizes,"
    "disable_overlap_scheduler,tensor_parallel_size",
    _TEST_CASES,
)
def test_t5_pytorch_generate_encoder_decoder_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    expected_output_token_ids_by_output: list[list[int]] | None,
    torch_dtype: str,
    use_kv_cache_manager_v2: bool,
    enable_cuda_graph: bool,
    num_beams: int,
    num_return_sequences: int,
    exact_match: bool,
    cuda_graph_batch_sizes: list[int] | None,
    disable_overlap_scheduler: bool,
    tensor_parallel_size: int,
) -> None:
    _run_t5_pytorch_generate_encoder_decoder(
        monkeypatch,
        model_name,
        expected_output_token_ids_by_output,
        torch_dtype,
        use_kv_cache_manager_v2,
        enable_cuda_graph,
        num_beams,
        num_return_sequences,
        exact_match,
        cuda_graph_batch_sizes,
        disable_overlap_scheduler,
        tensor_parallel_size,
    )


@pytest.mark.parametrize(
    "model_name,expected_output_token_ids_by_request,torch_dtype,use_kv_cache_manager_v2,"
    "num_beams,num_return_sequences,exact_match",
    _MIXED_BATCH_TEST_CASES,
)
def test_t5_pytorch_generate_encoder_decoder_mixed_encoder_lengths_batch(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    expected_output_token_ids_by_request: list[list[list[int]] | None] | None,
    torch_dtype: str,
    use_kv_cache_manager_v2: bool,
    num_beams: int,
    num_return_sequences: int,
    exact_match: bool,
) -> None:
    monkeypatch.setenv("TRTLLM_SKIP_KV_CACHE_ESTIMATION", "1")
    # Single-process worker so _assert_decoder_cuda_graphs_captured can reach the engine; the
    # default proxy executor runs it in another process.
    monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")

    model_path = _get_t5_model_path(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    sampling_params = _sampling_params(num_beams, num_return_sequences)
    case_id = (
        f"model={model_name}, dtype={torch_dtype}, kv_v2={use_kv_cache_manager_v2}, "
        f"decoder_cuda_graph=True, beams={num_beams}, returns={num_return_sequences}, "
        "mixed_encoder_lengths=True, batch_size=2"
    )
    with LLM(
        model_path,
        backend="pytorch",
        attn_backend="TRTLLM",
        cuda_graph_config=_decoder_cuda_graph_config([2]),
        disable_overlap_scheduler=True,
        dtype=torch_dtype,
        enable_chunked_prefill=False,
        kv_cache_config=KvCacheConfig(
            enable_block_reuse=False,
            max_tokens=_MAX_KV_TOKENS,
            free_gpu_memory_fraction=_FREE_GPU_MEMORY_FRACTION,
            cross_kv_cache_fraction=_CROSS_KV_CACHE_FRACTION,
            use_kv_cache_manager_v2=use_kv_cache_manager_v2,
        ),
        max_batch_size=len(_MIXED_ENCODER_SOURCE_TEXTS),
        max_beam_width=num_beams,
        max_input_len=_MAX_SEQUENCE_LENGTH,
        max_num_tokens=_MAX_SEQUENCE_LENGTH,
        max_seq_len=_MAX_SEQUENCE_LENGTH,
        model_kwargs={"torch_dtype": torch_dtype},
        scheduler_config=SchedulerConfig(use_python_scheduler=True),
    ) as llm:
        responses = llm.generate(
            _MIXED_ENCODER_SOURCE_TEXTS,
            sampling_params=sampling_params,
            use_tqdm=False,
        )

        assert len(responses) == len(_MIXED_ENCODER_SOURCE_TEXTS)
        _assert_decoder_cuda_graphs_captured(llm)

        for request_idx, response in enumerate(responses):
            expected_token_ids = (
                None
                if expected_output_token_ids_by_request is None
                else expected_output_token_ids_by_request[request_idx]
            )
            expected_text_fragment = _MIXED_ENCODER_EXPECTED_TEXT_FRAGMENTS_BY_MODEL[model_name][
                request_idx
            ]

            token_ids = _assert_t5_response(
                response,
                num_return_sequences=num_return_sequences,
            )
            _print_generated_text(
                tokenizer,
                f"{case_id}, request={request_idx}",
                "output",
                token_ids,
            )
            _assert_expected_generation(
                tokenizer,
                token_ids,
                exact_match=exact_match,
                expected_token_ids_by_output=expected_token_ids,
                expected_text_fragment=expected_text_fragment,
            )


def test_t5_pytorch_continuous_admission_replays_encoder_and_mixed_cuda_graphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve mixed-length encoder outputs during continuous admission."""
    monkeypatch.setenv("TRTLLM_SKIP_KV_CACHE_ESTIMATION", "1")
    monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")

    model_name = "t5-small"
    model_path = _get_t5_model_path(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    first_sampling_params = SamplingParams(
        max_tokens=_MIXED_CONTEXT_GENERATION_MAX_NEW_TOKENS,
        temperature=0.0,
        ignore_eos=True,
        logits_processor=_SleepLogitsProcessor(delay_seconds=0.02),
    )
    second_sampling_params = SamplingParams(
        max_tokens=_MAX_NEW_TOKENS,
        temperature=0.0,
    )
    encoder_graph_config = EncodeCudaGraphConfig(
        batch_sizes=[1, 2],
        num_tokens=[64, 128],
        seq_lens=[64],
        enable_padding=True,
    )

    with LLM(
        model_path,
        backend="pytorch",
        attn_backend="TRTLLM",
        cuda_graph_config=_decoder_cuda_graph_config([3]),
        encoder_cuda_graph_config=encoder_graph_config,
        enable_encoder_decoder_mixed_cuda_graph=True,
        disable_overlap_scheduler=False,
        dtype="bfloat16",
        enable_chunked_prefill=False,
        encoder_max_batch_size=2,
        encoder_max_num_tokens=128,
        kv_cache_config=KvCacheConfig(
            enable_block_reuse=False,
            max_tokens=_MAX_KV_TOKENS,
            free_gpu_memory_fraction=_FREE_GPU_MEMORY_FRACTION,
            cross_kv_cache_fraction=_CROSS_KV_CACHE_FRACTION,
            use_kv_cache_manager_v2=True,
        ),
        max_batch_size=3,
        max_beam_width=1,
        max_input_len=_MAX_SEQUENCE_LENGTH,
        max_num_tokens=_MAX_SEQUENCE_LENGTH,
        max_seq_len=_MAX_SEQUENCE_LENGTH,
        model_kwargs={"torch_dtype": "bfloat16"},
        scheduler_config=SchedulerConfig(use_python_scheduler=True),
        batch_wait_timeout_iters=2,
    ) as llm:
        model_engine = llm._executor.engine.model_engine
        assert isinstance(model_engine._runner, EncoderDecoderRunner)
        encoder_runner = model_engine._runner._encoder_stage._encoder_cuda_graph_runner
        decoder_runner = model_engine.cuda_graph_runner

        assert encoder_runner.enabled
        assert encoder_runner.graphs
        assert encoder_runner.use_fixed_sequence_slots
        captured_mixed_keys = {
            key for key in decoder_runner.graphs if key.num_contexts and key.num_encoder_tokens
        }
        assert captured_mixed_keys

        encoder_replay_keys = []
        decoder_replay_keys = []
        original_encoder_replay = encoder_runner.replay
        original_decoder_replay = decoder_runner.replay

        def record_encoder_replay(key, inputs):
            encoder_replay_keys.append(key)
            return original_encoder_replay(key, inputs)

        def record_decoder_replay(key, inputs, **kwargs):
            decoder_replay_keys.append(key)
            return original_decoder_replay(key, inputs, **kwargs)

        monkeypatch.setattr(encoder_runner, "replay", record_encoder_replay)
        monkeypatch.setattr(decoder_runner, "replay", record_decoder_replay)

        expected_token_ids_by_request = _MIXED_ENCODER_OUTPUT_TOKEN_IDS_BY_MODEL_AND_BEAMS[
            (model_name, 1)
        ]
        first_response = llm.generate_async(
            _SOURCE_TEXT,
            sampling_params=first_sampling_params,
            streaming=True,
        )
        first_stream_step = next(first_response)
        assert not first_stream_step.finished

        encoder_replay_count_before_admission = len(encoder_replay_keys)
        admitted_responses = [
            llm.generate_async(
                source_text,
                sampling_params=second_sampling_params,
                streaming=False,
            )
            for source_text in _MIXED_ENCODER_SOURCE_TEXTS
        ]

        first_response.result()
        for response in admitted_responses:
            response.result()

        first_token_ids = _assert_t5_response(
            first_response,
            num_return_sequences=1,
            max_tokens=_MIXED_CONTEXT_GENERATION_MAX_NEW_TOKENS,
        )
        assert first_token_ids[0][:_MAX_NEW_TOKENS] == expected_token_ids_by_request[0][0]

        for request_idx, response in enumerate(admitted_responses):
            token_ids = _assert_t5_response(response, num_return_sequences=1)
            _assert_expected_generation(
                tokenizer,
                token_ids,
                exact_match=True,
                expected_token_ids_by_output=expected_token_ids_by_request[request_idx],
                expected_text_fragment=(
                    _MIXED_ENCODER_EXPECTED_TEXT_FRAGMENTS_BY_MODEL[model_name][request_idx]
                ),
            )

        admitted_encoder_keys = encoder_replay_keys[encoder_replay_count_before_admission:]
        assert any(key[0] == 2 for key in admitted_encoder_keys)
        assert set(encoder_replay_keys) <= set(encoder_runner.graphs)
        replayed_mixed_keys = {
            key for key in decoder_replay_keys if key.num_contexts and key.num_encoder_tokens
        }
        assert replayed_mixed_keys
        assert replayed_mixed_keys <= captured_mixed_keys


def test_t5_pytorch_block_reuse_is_disabled_for_v2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """V2 disables encoder-decoder prefix reuse while preserving generation."""
    monkeypatch.setenv("TRTLLM_SKIP_KV_CACHE_ESTIMATION", "1")
    # Keep the worker in-process to inspect the effective attention features.
    monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")

    model_path = _get_t5_model_path("t5-small")
    sampling_params = _sampling_params(num_beams=1, num_return_sequences=1)

    with LLM(
        model_path,
        backend="pytorch",
        attn_backend="TRTLLM",
        cuda_graph_config=None,
        disable_overlap_scheduler=True,
        dtype="bfloat16",
        enable_chunked_prefill=False,
        kv_cache_config=KvCacheConfig(
            use_kv_cache_manager_v2=True,
            enable_block_reuse=True,
            max_tokens=_MAX_KV_TOKENS,
            free_gpu_memory_fraction=_FREE_GPU_MEMORY_FRACTION,
            cross_kv_cache_fraction=_CROSS_KV_CACHE_FRACTION,
        ),
        max_batch_size=1,
        max_beam_width=1,
        max_input_len=_MAX_SEQUENCE_LENGTH,
        max_num_tokens=_MAX_SEQUENCE_LENGTH,
        max_seq_len=_MAX_SEQUENCE_LENGTH,
        model_kwargs={"torch_dtype": "bfloat16"},
        scheduler_config=SchedulerConfig(use_python_scheduler=True),
    ) as llm:
        assert not llm._executor.engine.model_engine.attn_runtime_features.cache_reuse
        response = llm.generate(_SOURCE_TEXT, sampling_params=sampling_params, use_tqdm=False)
        assert (
            list(response.outputs[0].token_ids) == _EXPECTED_OUTPUT_TOKEN_IDS_BY_MODEL["t5-small"]
        )


@pytest.mark.parametrize(
    "use_kv_cache_manager_v2,use_python_scheduler",
    [(True, False), (False, True), (False, False)],
    ids=["kv-v2", "kv-v1-python-scheduler", "kv-v1-cpp-scheduler"],
)
def test_t5_encoder_input_above_max_num_tokens_fails_alone(
    monkeypatch: pytest.MonkeyPatch,
    use_kv_cache_manager_v2: bool,
    use_python_scheduler: bool,
) -> None:
    """An encoder input longer than max_num_tokens fails only its own request."""
    monkeypatch.setenv("TRTLLM_SKIP_KV_CACHE_ESTIMATION", "1")

    model_path = _get_t5_model_path("t5-small")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    source_ids = tokenizer.encode(" ".join([_SOURCE_TEXT] * 8), add_special_tokens=False)
    assert len(source_ids) > _MAX_SEQUENCE_LENGTH
    longest_ids = source_ids[: _MAX_SEQUENCE_LENGTH - 1] + [tokenizer.eos_token_id]
    too_long_ids = source_ids[:_MAX_SEQUENCE_LENGTH] + [tokenizer.eos_token_id]
    sampling_params = _sampling_params(num_beams=1, num_return_sequences=1)

    with LLM(
        model_path,
        backend="pytorch",
        attn_backend="TRTLLM",
        cuda_graph_config=None,
        dtype="bfloat16",
        enable_chunked_prefill=False,
        kv_cache_config=KvCacheConfig(
            use_kv_cache_manager_v2=use_kv_cache_manager_v2,
            enable_block_reuse=False,
            max_tokens=_MAX_KV_TOKENS,
            free_gpu_memory_fraction=_FREE_GPU_MEMORY_FRACTION,
            cross_kv_cache_fraction=_CROSS_KV_CACHE_FRACTION,
        ),
        max_batch_size=1,
        max_beam_width=1,
        max_input_len=_MAX_SEQUENCE_LENGTH,
        max_num_tokens=_MAX_SEQUENCE_LENGTH,
        max_seq_len=_MAX_SEQUENCE_LENGTH,
        model_kwargs={"torch_dtype": "bfloat16"},
        scheduler_config=SchedulerConfig(use_python_scheduler=use_python_scheduler),
    ) as llm:
        with pytest.raises(
            RequestError,
            match=(
                rf"encoder tokens \({len(too_long_ids)}\) exceeds the limit value "
                rf"\({_MAX_SEQUENCE_LENGTH}\) of one encoder iteration "
                rf"\(max_num_tokens={_MAX_SEQUENCE_LENGTH},"
            ),
        ):
            llm.generate(too_long_ids, sampling_params=sampling_params, use_tqdm=False)

        # The executor keeps serving: the longest encoder input that fits, then
        # the reference prompt with its exact greedy output.
        _assert_t5_response(
            llm.generate(longest_ids, sampling_params=sampling_params, use_tqdm=False),
            num_return_sequences=1,
        )
        response = llm.generate(_SOURCE_TEXT, sampling_params=sampling_params, use_tqdm=False)
        assert (
            list(response.outputs[0].token_ids) == _EXPECTED_OUTPUT_TOKEN_IDS_BY_MODEL["t5-small"]
        )


# More than 16 requests with equal sort keys, which the V1 C++ micro-batch
# scheduler's unstable sort returns out of arrival order.
_ARRIVAL_ORDER_REQUESTS = 20
# How long the first scheduling iteration waits for the other requests to be queued.
_SUBMIT_TIMEOUT_S = 60


@pytest.mark.parametrize(
    "use_kv_cache_manager_v2,use_python_scheduler",
    [(True, False), (False, True), (False, False)],
    ids=["kv-v2", "kv-v1-python-scheduler", "kv-v1-cpp-scheduler"],
)
def test_t5_encoder_steps_take_requests_in_arrival_order(
    monkeypatch: pytest.MonkeyPatch,
    use_kv_cache_manager_v2: bool,
    use_python_scheduler: bool,
) -> None:
    """Encoder steps within encoder_max_num_tokens run the requests in arrival order.

    Requests alternate between two source texts of different lengths, and
    encoder_max_num_tokens is their summed length, so one encoder step holds two
    consecutive requests. max_num_tokens and max_batch_size let the scheduler
    offer every request's encoder work in one iteration. Each iteration that
    offers encoder requests runs one encoder step with the two oldest, and every
    request translates exactly.
    """
    monkeypatch.setenv("TRTLLM_SKIP_KV_CACHE_ESTIMATION", "1")
    monkeypatch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")

    model_path = _get_t5_model_path("t5-small")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    source_ids = [tokenizer.encode(text) for text in _MIXED_ENCODER_SOURCE_TEXTS]
    assert len(source_ids[0]) != len(source_ids[1])
    expected_token_ids = _MIXED_ENCODER_OUTPUT_TOKEN_IDS_BY_MODEL_AND_BEAMS[("t5-small", 1)]
    sampling_params = _sampling_params(num_beams=1, num_return_sequences=1)

    with LLM(
        model_path,
        backend="pytorch",
        attn_backend="TRTLLM",
        cuda_graph_config=None,
        disable_overlap_scheduler=True,
        dtype="bfloat16",
        enable_chunked_prefill=False,
        encoder_max_num_tokens=len(source_ids[0]) + len(source_ids[1]),
        kv_cache_config=KvCacheConfig(
            use_kv_cache_manager_v2=use_kv_cache_manager_v2,
            enable_block_reuse=False,
            max_tokens=2 * _ARRIVAL_ORDER_REQUESTS * _MAX_SEQUENCE_LENGTH,
            free_gpu_memory_fraction=_FREE_GPU_MEMORY_FRACTION,
            cross_kv_cache_fraction=_CROSS_KV_CACHE_FRACTION,
        ),
        max_batch_size=_ARRIVAL_ORDER_REQUESTS,
        max_beam_width=1,
        max_input_len=_MAX_SEQUENCE_LENGTH,
        max_num_tokens=_ARRIVAL_ORDER_REQUESTS * _MAX_SEQUENCE_LENGTH,
        max_seq_len=_MAX_SEQUENCE_LENGTH,
        model_kwargs={"torch_dtype": "bfloat16"},
        scheduler_config=SchedulerConfig(use_python_scheduler=use_python_scheduler),
    ) as llm:
        executor = llm._executor.engine
        schedule_request = executor.scheduler.schedule_request
        forward_encoder = executor.model_engine.forward_encoder
        offered_encoder_batch_sizes: list[int] = []
        encoder_steps: list[list[int]] = []
        all_submitted = threading.Event()
        # Whether each scheduling iteration saw every request queued in time.
        submit_waits: list[bool] = []

        def recording_schedule_request(*args: object, **kwargs: object) -> SchedulerOutput:
            """Hold the first scheduling iteration, then record what the scheduler offered."""
            # The first iteration waits until every request is queued, so that
            # the next request fetch takes all the others at once.
            submit_waits.append(all_submitted.wait(timeout=_SUBMIT_TIMEOUT_S))
            scheduler_output = schedule_request(*args, **kwargs)
            offered_encoder_batch_sizes.append(len(scheduler_output.encoder_requests))
            return scheduler_output

        def recording_forward_encoder(
            encoder_requests: list[LlmRequest], *args: object, **kwargs: object
        ) -> tuple[torch.Tensor, list[int]]:
            """Record which requests the encoder step runs, in its order."""
            encoder_steps.append([request.py_client_id for request in encoder_requests])
            return forward_encoder(encoder_requests, *args, **kwargs)

        monkeypatch.setattr(executor.scheduler, "schedule_request", recording_schedule_request)
        monkeypatch.setattr(executor.model_engine, "forward_encoder", recording_forward_encoder)
        try:
            responses = [
                llm.generate_async(source_ids[i % 2], sampling_params=sampling_params)
                for i in range(_ARRIVAL_ORDER_REQUESTS)
            ]
        finally:
            all_submitted.set()
        for i, response in enumerate(responses):
            assert list(response.result().outputs[0].token_ids) == expected_token_ids[i % 2][0]

    assert all(submit_waits), f"the requests were not all queued within {_SUBMIT_TIMEOUT_S} s"
    assert max(offered_encoder_batch_sizes) > 16
    assert [len(step) for step in encoder_steps] == [
        min(num_offered, 2) for num_offered in offered_encoder_batch_sizes if num_offered
    ]
    assert [client_id for step in encoder_steps for client_id in step] == [
        response.request_id for response in responses
    ]
