# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LLM API tests of the PyTorch backend on one GPU.

Building an LLM dominates these tests, so tests that need the same LLM share
one: each class builds its LLM once (class-scoped fixture) and shuts it down
when its last test finishes, so at most one shared LLM holds GPU memory at a
time. Tests that need an LLM of their own build it in a ``with`` block, so it
is shut down when the test ends instead of when it is garbage-collected.
"""

import asyncio
import os
import pathlib
from contextlib import contextmanager, nullcontext
from typing import Generator, Optional

import pytest
import torch
from transformers import AutoConfig, AutoTokenizer
from transformers.configuration_utils import PretrainedConfig
from utils.util import force_ampere

from tensorrt_llm import LLM
from tensorrt_llm._torch.model_config import ModelConfig as _ModelConfig
from tensorrt_llm._torch.models.checkpoints import \
    HfCheckpointLoader as _HfCheckpointLoader
from tensorrt_llm._torch.models.checkpoints.base_config_loader import \
    BaseConfigLoader as _BaseConfigLoader
from tensorrt_llm._torch.models.checkpoints.base_weight_loader import \
    BaseWeightLoader as _BaseWeightLoader
from tensorrt_llm._torch.models.modeling_utils import \
    register_auto_model as _register_auto_model
from tensorrt_llm._torch.models.modeling_utils import \
    register_checkpoint_weight_loader as _register_checkpoint_weight_loader
from tensorrt_llm._torch.models.modeling_utils import \
    register_config_loader as _register_config_loader
from tensorrt_llm.llmapi import KvCacheConfig
from tensorrt_llm.llmapi.llm_args import NGramDecodingConfig
from tensorrt_llm.sampling_params import EmbeddingBias, SamplingParams

from .llm_test_utils import (MyLogitsProcessor, global_kvcache_config,
                             llm_check_output, prompts, run_llm_abort_request,
                             sampling_params_for_aborting_request,
                             tinyllama_logits_processor_test_harness)
from .model_paths import llama_model_path


def _warm_up_request_path(llm: LLM,
                          sampling_params: Optional[SamplingParams] = None
                          ) -> None:
    """Send one short request so that the LLM starts its request-path threads.

    Called by the class-scoped fixtures before the tests run, so that the
    threadleak check of the first test does not count those threads.

    Args:
        llm: The LLM to warm up.
        sampling_params: Parameters of the request; one token by default. An
            LLM built with max_beam_width > 1 needs a request at that width.
    """
    llm.generate(prompts[0], sampling_params or SamplingParams(max_tokens=1))


@contextmanager
def _shared_llm(warm_up_params: Optional[SamplingParams] = None,
                **llm_kwargs) -> Generator[LLM, None, None]:
    """Build an LLM that several tests share, warmed up; shut down on exit."""
    with LLM(model=llama_model_path,
             kv_cache_config=global_kvcache_config,
             **llm_kwargs) as llm:
        _warm_up_request_path(llm, warm_up_params)
        yield llm


def _biased_word_id(tokenizer) -> int:
    return tokenizer.encode("Z", add_special_tokens=False)[-1]


@force_ampere
def test_tinyllama_logits_processor_chunked_prefill():
    """Check the logits processor with chunked prefill, on an LLM of its own.

    The long prompt is chunked at max_num_tokens=256. Without chunked prefill
    the check runs on the shared LLM (TestSharedLlm.test_logits_processor).
    """
    tinyllama_logits_processor_test_harness(backend="pytorch",
                                            enable_chunked_prefill=True)


def _abort_request_max_beam_width(sampling_params: SamplingParams) -> int:
    """Beam width an LLM needs to serve these abort-request sampling params."""
    if not sampling_params.use_beam_search:
        return 1
    if sampling_params.best_of is None:
        return sampling_params.n
    return sampling_params.best_of


_ABORT_REQUEST_BEAM_WIDTHS = {
    _abort_request_max_beam_width(sp)
    for sp in sampling_params_for_aborting_request if sp.use_beam_search
}
# The beam-search cases share one LLM, so they must need the same beam width.
assert len(_ABORT_REQUEST_BEAM_WIDTHS) == 1, _ABORT_REQUEST_BEAM_WIDTHS
_ABORT_REQUEST_BEAM_WIDTH = _ABORT_REQUEST_BEAM_WIDTHS.pop()


def _ray_variant_requested(config: pytest.Config) -> bool:
    """Whether mpi_ray_parity tests run as their [ray] variant.

    Mirrors pytest_generate_tests in tests/unittest/conftest.py. Its LLM patch
    (_maybe_force_ray) is function-scoped, so it does not reach LLMs built by
    class-scoped fixtures; those pass the orchestrator themselves.
    """
    return bool(
        config.getoption("--run-ray")
        or os.environ.get("TLLM_RUN_RAY_TESTS") == "1")


@contextmanager
def _abort_request_llm(max_beam_width: int,
                       ray: bool) -> Generator[LLM, None, None]:
    """Build the LLM that the abort-request checks of one beam width share."""
    llm_kwargs = {}
    if ray:
        llm_kwargs["orchestrator_type"] = "ray"
    warm_up_params = None
    if max_beam_width > 1:
        llm_kwargs["max_beam_width"] = max_beam_width
        # Requests must run at exactly max_beam_width.
        warm_up_params = SamplingParams(max_tokens=1,
                                        n=max_beam_width,
                                        use_beam_search=True)
    with _shared_llm(warm_up_params, **llm_kwargs) as llm:
        yield llm


@force_ampere
@pytest.mark.mpi_ray_parity
class TestLlmAbortRequest:
    """Abort checks without beam search, on one shared LLM."""

    @pytest.fixture(scope="class")
    def llm(self, request: pytest.FixtureRequest) -> Generator[LLM, None, None]:
        with _abort_request_llm(max_beam_width=1,
                                ray=_ray_variant_requested(
                                    request.config)) as llm:
            yield llm

    @pytest.mark.parametrize("sampling_params", [
        sp
        for sp in sampling_params_for_aborting_request if not sp.use_beam_search
    ])
    def test_llm_abort_request(self, llm: LLM,
                               sampling_params: SamplingParams) -> None:
        run_llm_abort_request(llm=llm, sampling_params=sampling_params)


@force_ampere
@pytest.mark.mpi_ray_parity
class TestLlmAbortRequestBeamSearch:
    """Abort checks with beam search, on one shared beam-search LLM."""

    @pytest.fixture(scope="class")
    def llm(self, request: pytest.FixtureRequest) -> Generator[LLM, None, None]:
        with _abort_request_llm(max_beam_width=_ABORT_REQUEST_BEAM_WIDTH,
                                ray=_ray_variant_requested(
                                    request.config)) as llm:
            yield llm

    @pytest.mark.parametrize("sampling_params", [
        sp for sp in sampling_params_for_aborting_request if sp.use_beam_search
    ])
    def test_llm_abort_request(self, llm: LLM,
                               sampling_params: SamplingParams) -> None:
        run_llm_abort_request(llm=llm, sampling_params=sampling_params)


@force_ampere
def test_llm_abort_queued_request() -> None:
    """Aborting a request queued behind a full batch finishes its stream."""

    async def run(llm: LLM) -> None:
        params = SamplingParams(max_tokens=1024, ignore_eos=True)
        active = llm.generate_async(prompts[0],
                                    sampling_params=params,
                                    streaming=True)
        await active.__aiter__().__anext__()  # holds the only batch slot
        queued = llm.generate_async(prompts[0],
                                    sampling_params=params,
                                    streaming=True)
        queued.abort()
        outputs = [output async for output in queued]
        assert outputs[-1].outputs[0].finish_reason == "cancelled"
        # The active request still held the only slot, so the cancelled one
        # was never admitted.
        active.abort()
        outputs = [output async for output in active]
        assert outputs[-1].outputs[0].finish_reason == "cancelled"

    with LLM(model=llama_model_path,
             kv_cache_config=global_kvcache_config,
             max_batch_size=1) as llm:
        asyncio.run(asyncio.wait_for(run(llm), timeout=120))


class TestSharedLlm:
    """Checks that need nothing but the default LLM, on one shared LLM.

    The logits processor, input validation, and embedding bias in
    TorchSampler. The embedding-bias cases run on every architecture (the
    H100 stage runs them with the Ray orchestrator); the other checks are
    Ampere-only, as before.
    """

    @pytest.fixture(scope="class")
    def llm(self) -> Generator[LLM, None, None]:
        with _shared_llm() as llm:
            yield llm

    @force_ampere
    def test_logits_processor(self, llm: LLM):
        tokenizer = AutoTokenizer.from_pretrained(llama_model_path)
        biased_word_id = _biased_word_id(tokenizer)
        max_tokens = 6
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            logits_processor=MyLogitsProcessor(biased_word_id))
        # The biased token's decoded text is tokenizer-specific, so derive the
        # expected repeated-token output instead of hardcoding it.
        expected_output = tokenizer.decode([biased_word_id] * max_tokens)
        llm_check_output(llm, ["A B C"], [expected_output],
                         sampling_params=sampling_params)

    @staticmethod
    @contextmanager
    def _validate_invalid_token_error_scope():
        with pytest.raises(RuntimeError) as exc_info:
            yield
        assert "Token ID out of range" in str(exc_info.value)

    @force_ampere
    @pytest.mark.threadleak(enabled=False)
    def test_llm_invalid_input_token(self, llm: LLM):
        prompts = [
            [-1],
        ]
        with self._validate_invalid_token_error_scope():
            llm.generate(
                prompts,
                sampling_params=SamplingParams(max_tokens=5),
            )

    @force_ampere
    @pytest.mark.threadleak(enabled=False)
    def test_llm_invalid_input_token_async(self, llm: LLM):
        prompts = [
            [-1],
            [42],
        ]
        fail_idx = [0]
        for submit_order in [[0, 1], [1, 0]]:
            for collect_order in [[0, 1], [1, 0]]:
                print(f"submitting {submit_order}")
                futures = [
                    llm.generate_async(
                        prompts[submit_idx],
                        sampling_params=SamplingParams(max_tokens=5),
                    ) for submit_idx in submit_order
                ]
                for collect_idx in collect_order:
                    with self._validate_invalid_token_error_scope(
                    ) if submit_order[collect_idx] in fail_idx else nullcontext(
                    ):
                        print(
                            f"collect order {collect_order}, collecting {collect_idx}"
                        )
                        futures[collect_idx].result()

    @force_ampere
    @pytest.mark.threadleak(enabled=False)
    @pytest.mark.parametrize(
        "embedding_bias_in, error_regex",
        [
            (
                torch.tensor([1] * 32001, dtype=torch.float32),
                ".*Length of embedding bias tensor must match vocabulary size \\(151936\\).*",
            ),
            (
                torch.tensor([[1] * 32001, [2] * 32001], dtype=torch.float32),
                ".*bias\\.value\\(\\)\\.getShape\\(\\)\\.size\\(\\) == 1.*",
            ),
            (
                [[1] * 32001, [2] * 32001],
                ".*bias\\.value\\(\\)\\.getShape\\(\\)\\.size\\(\\) == 1.*",
            ),
            (
                [1] * 32001,
                ".*Length of embedding bias tensor must match vocabulary size \\(151936\\).*",
            ),
            (
                ((42, -0.5), (-1, -2.5)),
                ".*Embedding bias index must be in \\[0, 151935\\].*",
            ),
            (
                ((42, -0.5), (999999, -2.5)),
                ".*Embedding bias index must be in \\[0, 151935\\].*",
            ),
        ],
    )
    def test_llm_invalid_embedding_bias(
        self,
        embedding_bias_in: torch.Tensor | list[float] | EmbeddingBias,
        error_regex: str,
        llm: LLM,
    ):
        prompts = [
            [0],
        ]
        with pytest.raises(
                RuntimeError,
                match=error_regex,
        ):
            llm.generate(
                prompts,
                sampling_params=SamplingParams(
                    max_tokens=5, embedding_bias=embedding_bias_in),
            )

        # ensure engine remains responsive
        llm.generate(prompts)

    @force_ampere
    @pytest.mark.threadleak(enabled=False)
    @pytest.mark.parametrize(
        "embedding_bias_in, error_regex",
        [
            (
                ((42, -0.5), (999999, -2.5)),
                ".*Embedding bias index must be in \\[0, 151935\\].*",
            ),
        ],
    )
    def test_llm_invalid_embedding_bias_with_child_requests(
        self,
        embedding_bias_in: torch.Tensor | list[float] | EmbeddingBias,
        error_regex: str,
        llm: LLM,
    ):
        prompts = [
            [0],
        ]
        with pytest.raises(
                RuntimeError,
                match=error_regex,
        ):
            llm.generate(
                prompts,
                sampling_params=SamplingParams(max_tokens=5,
                                               embedding_bias=embedding_bias_in,
                                               n=2,
                                               temperature=0.9),
            )

        # ensure engine remains responsive
        llm.generate(prompts)

    @pytest.mark.parametrize("sparse", [True, False])
    def test_embedding_bias_with_torch_sampler_strategies(
            self, llm: LLM, sparse: bool):
        """Test embedding bias application in TorchSampler."""
        tokenizer = AutoTokenizer.from_pretrained(llama_model_path)
        biased_word_id = _biased_word_id(tokenizer)
        if sparse:
            embedding_bias = ((biased_word_id,
                               torch.finfo(torch.float32).max), )
        else:
            vocab_size_padded = AutoConfig.from_pretrained(
                llama_model_path).vocab_size
            embedding_bias = torch.zeros(vocab_size_padded)
            embedding_bias[biased_word_id] = torch.finfo(torch.float32).max

        max_tokens = 6
        # Greedy sampling for simplicity.
        sampling_params = SamplingParams(max_tokens=max_tokens,
                                         embedding_bias=embedding_bias)

        # The biased token's decoded text (e.g. with or without a leading
        # space) is tokenizer-specific, so derive the expected repeated-token
        # output rather than hardcoding a particular tokenizer's rendering.
        expected_output = tokenizer.decode([biased_word_id] * max_tokens)

        llm_check_output(llm,
                         prompts, [expected_output],
                         sampling_params=sampling_params)


_MIN_TOKENS_LLM_KWARGS = dict(max_batch_size=2, max_num_tokens=2048)


class TestMinTokens:
    """min_tokens checks without speculation, on one shared LLM."""

    @pytest.fixture(scope="class")
    def llm(self) -> Generator[LLM, None, None]:
        with _shared_llm(**_MIN_TOKENS_LLM_KWARGS) as llm:
            yield llm

    def test_min_tokens(self, llm: LLM):
        """Check min_tokens is respected."""
        _check_min_tokens(llm)

    def test_min_tokens_long_prompt(self, llm: LLM):
        """Check min_tokens is respected when prompt is longer than min_tokens.

        Regression test for NVBug 5823135: the min-length EOS suppression
        compared total token count (prompt + generated) against the raw
        min_tokens value instead of comparing generated token count only.
        When prompt_len >= min_tokens the EOS suppression was never activated,
        allowing early termination.
        """
        min_tok = 50
        max_tok = 100
        # Prompt long enough so that prompt_len > min_tok.  "Hello " tokenises
        # to ~1-2 tokens with most tokenizers, so 200 repetitions ≈ 200-400
        # tokens >> min_tok.
        long_prompt = "Hello " * 200

        sampling_params = SamplingParams(
            max_tokens=max_tok,
            min_tokens=min_tok,
            temperature=1,
        )
        res = llm.generate(long_prompt, sampling_params=sampling_params)

        assert len(res.outputs) == 1
        generated_len = len(res.outputs[0].token_ids)
        assert generated_len >= min_tok, (
            f"Generated only {generated_len} tokens with min_tokens={min_tok} "
            f"and a long prompt.  Bug 5823135 regression.")


def _check_min_tokens(llm: LLM) -> None:
    output_len = 2000
    sampling_params = SamplingParams(max_tokens=output_len,
                                     min_tokens=output_len,
                                     temperature=1)
    res = llm.generate("The end.", sampling_params=sampling_params)

    assert len(res.outputs) == 1
    assert len(res.outputs[0].token_ids) == output_len


def test_min_tokens_speculative():
    """Check min_tokens is respected with NGram speculative decoding.

    The speculative LLM is built here; without speculation see TestMinTokens.
    """
    spec_config = NGramDecodingConfig(
        max_draft_len=4,
        max_matching_ngram_size=2,
        is_keep_all=True,
        is_use_oldest=True,
        is_public_pool=True,
    )
    with LLM(model=llama_model_path,
             kv_cache_config=global_kvcache_config,
             speculative_config=spec_config,
             **_MIN_TOKENS_LLM_KWARGS) as llm:
        _check_min_tokens(llm)


_LAST_VOCAB_TOKEN_ID = 255

_LAST_VOCAB_EOS_TOKEN_ID = 2


class _LastVocabConfig(PretrainedConfig):

    def __init__(self):
        self.architectures = ["_LastVocabModel"]
        self.torch_dtype = torch.float16
        self.num_key_value_heads = 4
        self.num_attention_heads = 4
        self.hidden_size = 64
        self.vocab_size = 256
        self.num_hidden_layers = 1
        self.eos_token_id = _LAST_VOCAB_EOS_TOKEN_ID

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attention_heads


@_register_auto_model("_LastVocabModel")
class _LastVocabModel(torch.nn.Module):
    """Dummy model whose logits always favour the last vocab token (id 255).

    The original bug made logits[..., -1] suppress this token via Python
    negative indexing when ignore_eos + min_tokens were both set.
    """

    def __init__(self, model_config: _ModelConfig):
        super().__init__()
        self.model_config = model_config

    def infer_max_seq_len(self):
        return 2048

    @property
    def config(self):
        return self.model_config.pretrained_config

    def forward(self, *, input_ids, attn_metadata, **kwargs):
        num_batch_tokens = input_ids.size(0)
        last_tokens = torch.cumsum(
            attn_metadata.seq_lens_cuda, dim=0, dtype=torch.long) - 1

        logits = torch.zeros((num_batch_tokens, self.config.vocab_size),
                             device="cuda",
                             dtype=self.config.torch_dtype)
        logits[:, _LAST_VOCAB_TOKEN_ID] = 100.0

        if not kwargs.get("return_context_logits", False):
            logits = logits[last_tokens]
        return {"logits": logits}

    def load_weights(self, weights, weight_mapper=None, skip_modules=None):
        pass


@_register_checkpoint_weight_loader("_LAST_VOCAB_FMT")
class _LastVocabWeightLoader(_BaseWeightLoader):

    def load_weights(self, checkpoint_dir, **kwargs):
        return {}


@_register_config_loader("_LAST_VOCAB_FMT")
class _LastVocabConfigLoader(_BaseConfigLoader):

    def load(self, checkpoint_dir, **kwargs):
        return _ModelConfig(pretrained_config=_LastVocabConfig())


def test_min_tokens_with_ignore_eos():
    """Check ignore_eos + min_tokens does not suppress the last vocab token.

    The original bug: ignore_eos sets end_id to -1. The min_length penalty
    used that value, so logits[..., -1] suppressed the last vocab token
    (id 255) instead of the actual EOS token.

    Uses a dummy model that always outputs the last vocab token (id 255).
    Verifies that token still appears in the output when ignore_eos + min_tokens
    are both set.
    """
    max_tok = 20

    llm = LLM(
        model=pathlib.Path("dummy_last_vocab_path"),
        backend="pytorch",
        max_batch_size=2,
        max_seq_len=128,
        max_num_tokens=32,
        kv_cache_config=KvCacheConfig(enable_block_reuse=False),
        disable_overlap_scheduler=True,
        checkpoint_loader=_HfCheckpointLoader(
            weight_loader=_LastVocabWeightLoader(),
            config_loader=_LastVocabConfigLoader()),
    )

    sampling_params = SamplingParams(
        max_tokens=max_tok,
        min_tokens=10,
        ignore_eos=True,
        temperature=0.0,
        end_id=_LAST_VOCAB_EOS_TOKEN_ID,
    )

    with llm:
        res = llm.generate([[1, 2, 3]], sampling_params=sampling_params)

    assert len(res) == 1
    token_ids = res[0].outputs[0].token_ids

    # With ignore_eos, generation must run for exactly max_tokens.
    assert len(token_ids) == max_tok, (
        f"Generated {len(token_ids)} tokens, expected {max_tok}.")

    # The dummy model always outputs the last vocab token (id 255).
    # The original bug suppressed logits[..., -1] which is this token.
    # After the fix, the last vocab token must NOT be suppressed.
    assert all(t == _LAST_VOCAB_TOKEN_ID for t in token_ids), (
        f"Expected all tokens to be {_LAST_VOCAB_TOKEN_ID}, got {token_ids}. "
        f"logits[..., -1] may be incorrectly suppressing the last vocab token.")
