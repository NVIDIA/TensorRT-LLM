# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os
from itertools import product
from types import SimpleNamespace
from typing import Any, Final, Generator, cast

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils.llm_data import llm_models_root
from utils.util import force_ampere

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm._torch.pyexecutor.llm_request import (
    LlmRequest,
    LlmRequestState,
    get_draft_token_length,
)
from tensorrt_llm._torch.pyexecutor.sampler.logprobs import get_logprobs_from_request
from tensorrt_llm._torch.pyexecutor.sampler.ops.custom import fused_compute_probs_from_logits
from tensorrt_llm._torch.pyexecutor.sampler.ops.triton import (
    selected_processed_logprobs,
    selected_raw_logprobs,
)
from tensorrt_llm._torch.pyexecutor.sampler.sampler import Logprob, ScheduledRequests, TorchSampler
from tensorrt_llm._torch.pyexecutor.sampler.sampler_common import SampleType
from tensorrt_llm.bindings import SamplingConfig
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig
from tensorrt_llm.llmapi.engine_client.result import TokenLogprobs
from tensorrt_llm.sampling_params import LogprobMode

prompts = ["A B C"]
global_kvcache_config = KvCacheConfig(
    max_tokens=10000,
    enable_block_reuse=True,
)


@pytest.fixture(autouse=True)
def _dynamo_recompile_headroom(request: pytest.FixtureRequest) -> Generator[None, None, None]:
    """Recompile headroom for the fullgraph=True beam-search step.

    The beam-search cases here build a fresh engine per parametrization in one
    process, and Dynamo counts recompiles per code object across the process,
    so the default limit (8) is exhausted partway through and the rest hard-fail
    under fullgraph. The limit guards against runaway recompilation and is not a
    correctness property; a served model has a fixed set of shapes.
    """
    if request.node.get_closest_marker("cpu_only") is not None:
        yield
        return

    import torch._dynamo

    with torch._dynamo.config.patch(recompile_limit=128):
        yield


@pytest.fixture(
    scope="module",
    params=[(False, False), (False, True), (True, False)],
    ids=["overlap", "overlap_early_first_token", "no_overlap"],
)
def scheduler_mode(request: pytest.FixtureRequest) -> tuple[bool, bool]:
    return cast(tuple[bool, bool], request.param)


class CacheSalter:
    _salt = 0

    @classmethod
    def get_salt_unique(cls) -> str:
        cls._salt += 1
        return str(cls._salt)

    @classmethod
    def get_salt_shared(cls) -> str:
        return str(0)

    @classmethod
    def get_salt(cls, reuse_cache: bool) -> str:
        if reuse_cache:
            salt = cls.get_salt_shared()
        else:
            salt = cls.get_salt_unique()
        return salt


@pytest.fixture(scope="module")
def llm(scheduler_mode: tuple[bool, bool]) -> Generator[LLM, None, None]:
    disable_overlap_scheduler, enable_early_first_token_response = scheduler_mode
    llm = LLM(
        model=os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B"),
        kv_cache_config=global_kvcache_config,
        max_batch_size=4,
        max_seq_len=128,
        max_num_tokens=128,
        cuda_graph_config=CudaGraphConfig(batch_sizes=[1]),
        disable_overlap_scheduler=disable_overlap_scheduler,
        enable_early_first_token_response=enable_early_first_token_response,
    )
    with llm:
        yield llm


@pytest.fixture(scope="module")
def simple_llm() -> Generator[LLM, None, None]:
    with LLM(
        model=os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B"),
        max_batch_size=8,
        max_seq_len=128,
        max_num_tokens=128,
        cuda_graph_config=CudaGraphConfig(batch_sizes=[1, 6], enable_padding=True),
        kv_cache_config=global_kvcache_config,
    ) as llm:
        yield llm


def check_generated_output(
    gather_context_logits,
    gather_generation_logits,
    sampling_params,
    reuse_cache,
    return_log_probs,
    idx,
    output,
    streaming,
):
    if gather_context_logits:
        assert output.context_logits is not None
        expected_len = len(output.prompt_token_ids)
        assert expected_len == output.context_logits.shape[0]
    else:
        assert output.context_logits is None

    for sequence in output.outputs:
        if streaming:
            assert sequence.length == idx + 1
        else:
            assert sequence.length == sampling_params.max_tokens

        if gather_generation_logits:
            gen_logits = sequence.generation_logits
            assert gen_logits is not None
            assert gen_logits.ndim == 2
            if streaming:
                assert gen_logits.shape[0] == 1
                assert torch.argmax(gen_logits, dim=1).tolist()[0] == sequence.token_ids[-1]
            else:
                assert gen_logits.shape[0] == sampling_params.max_tokens
                assert torch.argmax(gen_logits, dim=1).tolist() == sequence.token_ids
        else:
            assert sequence.generation_logits is None
        if return_log_probs:
            assert len(sequence.logprobs) == sequence.length
        else:
            assert len(sequence.logprobs) == 0


@force_ampere  # Save H100 resource
# Context logits with cache reuse are omitted until https://nvbugs/5577178 is fixed:
# context logits may be missing for reused blocks.
@pytest.mark.parametrize(
    "gather_context_logits,gather_generation_logits,return_log_probs,reuse_cache",
    [
        pytest.param(True, True, True, False, id="all_outputs-no_reuse"),
        pytest.param(False, True, True, True, id="gen_and_logprobs-reuse"),
        pytest.param(True, False, False, False, id="ctx_only-no_reuse"),
        pytest.param(False, True, False, False, id="gen_only-no_reuse"),
        pytest.param(False, False, True, True, id="logprobs_only-reuse"),
    ],
)
@pytest.mark.parametrize("async_generation", [False, True], ids=["sync", "streaming"])
@pytest.mark.timeout(120, method="signal")
@pytest.mark.threadleak(enabled=False)
def test_generation_with_return_logits(
    llm: LLM,
    gather_context_logits: bool,
    gather_generation_logits: bool,
    reuse_cache: bool,
    return_log_probs: bool,
    async_generation: bool,
) -> None:
    sampling_params = SamplingParams(
        max_tokens=8,
        return_context_logits=gather_context_logits,
        return_generation_logits=gather_generation_logits,
        logprobs=return_log_probs,
    )

    if async_generation:
        for idx, output in enumerate(
            llm.generate_async(
                prompts[0],
                sampling_params=sampling_params,
                streaming=True,
                cache_salt=CacheSalter.get_salt(reuse_cache),
            )
        ):
            check_generated_output(
                gather_context_logits=gather_context_logits,
                gather_generation_logits=gather_generation_logits,
                sampling_params=sampling_params,
                reuse_cache=reuse_cache,
                return_log_probs=return_log_probs,
                idx=idx,
                output=output,
                streaming=True,
            )
        assert idx == sampling_params.max_tokens - 1
    else:
        for idx, output in enumerate(
            llm.generate(
                prompts,
                sampling_params=sampling_params,
                cache_salt=[CacheSalter.get_salt(reuse_cache) for _ in prompts],
            )
        ):
            check_generated_output(
                gather_context_logits=gather_context_logits,
                gather_generation_logits=gather_generation_logits,
                sampling_params=sampling_params,
                reuse_cache=reuse_cache,
                return_log_probs=return_log_probs,
                idx=idx,
                output=output,
                streaming=False,
            )
        assert idx == len(prompts) - 1


@force_ampere  # Save H100 resource
@pytest.mark.parametrize("end_index", [0, 2])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.timeout(120, method="signal")
@pytest.mark.threadleak(enabled=False)
def test_generation_logits_of_request_stopped_by_end_id(llm, end_index: int, streaming: bool):
    """A request that stops on its end id keeps one generation logits row per output token.

    With the overlap scheduler, such a request is still in the next batch, which stores no logits
    for it, so there is no extra row for exclude_last_generation_logits to drop.
    """
    reference = llm.generate(
        prompts[0], SamplingParams(max_tokens=8, temperature=0.0, end_id=-1)
    ).outputs[0]
    end_id = reference.token_ids[end_index]
    assert end_id not in reference.token_ids[:end_index], "pick an end id the output reaches once"
    sampling_params = SamplingParams(
        max_tokens=8, temperature=0.0, end_id=end_id, return_generation_logits=True
    )

    if streaming:
        sequence = None
        rows = 0
        # The streamed output is updated in place, so check each chunk as it arrives.
        for output in llm.generate_async(
            prompts[0], sampling_params=sampling_params, streaming=True
        ):
            sequence = output.outputs[0]
            assert sequence.generation_logits is not None
            assert sequence.generation_logits.shape[0] == 1
            assert torch.argmax(sequence.generation_logits, dim=1).tolist() == [
                sequence.token_ids[-1]
            ]
            rows += sequence.generation_logits.shape[0]
        assert sequence is not None
        # One row per output token across the chunks, not only one for the last token.
        assert rows == len(sequence.token_ids)
    else:
        sequence = llm.generate(prompts[0], sampling_params=sampling_params).outputs[0]
        assert sequence.generation_logits is not None
        assert torch.argmax(sequence.generation_logits, dim=1).tolist() == sequence.token_ids

    assert sequence.token_ids == reference.token_ids[: end_index + 1]
    assert sequence.finish_reason == "stop"


@force_ampere  # Save H100 resource
@pytest.mark.timeout(120, method="signal")
@pytest.mark.threadleak(enabled=False)
def test_generation_logits_of_request_stopped_by_stop_token(llm):
    """Stop-word trimming drops the stop token's row, and the rows left still match the tokens."""
    reference = llm.generate(
        prompts[0], SamplingParams(max_tokens=8, temperature=0.0, end_id=-1)
    ).outputs[0]
    stop_token = reference.token_ids[2]
    assert stop_token not in reference.token_ids[:2], "pick a stop token the output reaches once"
    sampling_params = SamplingParams(
        max_tokens=8,
        temperature=0.0,
        end_id=-1,
        stop_token_ids=[stop_token],
        return_generation_logits=True,
    )

    sequence = llm.generate(prompts[0], sampling_params=sampling_params).outputs[0]

    assert sequence.token_ids == reference.token_ids[:2]
    assert sequence.finish_reason == "stop"
    assert sequence.generation_logits is not None
    assert torch.argmax(sequence.generation_logits, dim=1).tolist() == sequence.token_ids


@pytest.mark.parametrize("logprobs_k", [0, 1, 3], ids=["top_0", "top_1", "top_3"])
@pytest.mark.parametrize("logprobs_mode", ["raw", "processed"])
@pytest.mark.threadleak(enabled=False)
def test_sampled_token_always_in_logprobs(logprobs_k: int, logprobs_mode: str, simple_llm: LLM):
    """Two scenarios:
    - logprobs=0: Returns only sampled token (1 element)
    - logprobs=K (K>0): Returns top-K tokens + sampled token if not in top-K (up to K+1 elements)
    """

    sampling_params = SamplingParams(
        max_tokens=8,
        temperature=0.7,
        top_p=0.9,
        logprobs=logprobs_k,
        logprobs_mode=logprobs_mode,
    )

    for output in simple_llm.generate(["The future of AI is"], sampling_params=sampling_params):
        print(f"\n{'=' * 80}")
        print(f"Generated text: {output.outputs[0].text!r}")
        print(f"Generated token IDs: {output.outputs[0].token_ids}")

        logprobs = output.outputs[0].logprobs
        token_ids = output.outputs[0].token_ids

        assert len(logprobs) == sampling_params.max_tokens, (
            f"Expected {sampling_params.max_tokens} logprob entries, got {len(logprobs)}"
        )

        for token_idx, (sampled_token_id, token_logprobs) in enumerate(zip(token_ids, logprobs)):
            assert isinstance(token_logprobs, dict)
            print(
                f"\n  Token {token_idx}: "
                f"ID={sampled_token_id}, "
                f"Text={simple_llm.tokenizer.decode([sampled_token_id])!r}"
            )

            assert sampled_token_id in token_logprobs, (
                f"Token {token_idx}: Sampled token ID {sampled_token_id} not in logprobs dict: {token_logprobs.keys()}"
            )

            if logprobs_k == 0:
                assert len(token_logprobs) == 1, (
                    f"Token {token_idx}: Expected 1 logprob (sampled only), got {len(token_logprobs)}"
                )
            else:
                assert len(token_logprobs) <= logprobs_k + 1, (
                    f"Token {token_idx}: Expected at most {logprobs_k + 1} logprobs, got {len(token_logprobs)}"
                )
                assert len(token_logprobs) >= max(logprobs_k, 1)

            sorted_tokens_by_prob = sorted(
                token_logprobs.items(), key=lambda x: (x[1].logprob, -x[1].rank), reverse=True
            )

            sampled_in_topk = False
            if logprobs_k > 0:
                sampled_token_rank = token_logprobs[sampled_token_id].rank
                sampled_in_topk = sampled_token_rank <= logprobs_k

                if not sampled_in_topk:
                    assert sorted_tokens_by_prob[-1][0] == sampled_token_id, (
                        f"Token {token_idx}: Sampled token (ID={sampled_token_id}, rank={sampled_token_rank}) "
                        f"not in top-{logprobs_k}, should be last in sorted list, "
                        f"but last token is ID={sorted_tokens_by_prob[-1][0]}"
                    )

            for rank_idx, (token_id, logprob_obj) in enumerate(sorted_tokens_by_prob, start=1):
                token_text = simple_llm.tokenizer.decode([token_id])
                is_sampled = "← SAMPLED" if token_id == sampled_token_id else ""
                print(
                    f"    • Token {token_id:5d} ({token_text:15s}): "
                    f"logprob={logprob_obj.logprob:8.4f}, "
                    f"rank={logprob_obj.rank} {is_sampled}"
                )

                if logprobs_k > 0 and sampled_in_topk:
                    assert logprob_obj.rank == rank_idx, (
                        f"Token {token_idx}: Token {token_id} rank mismatch. "
                        f"Expected rank {rank_idx} (by sorted position), got {logprob_obj.rank}"
                    )

        print(f"{'=' * 80}\n")


@pytest.mark.parametrize("logprobs_k", [0, 1, 3], ids=["top_0", "top_1", "top_3"])
@pytest.mark.threadleak(enabled=False)
def test_sampled_token_always_in_prompt_logprobs(logprobs_k: int, simple_llm: LLM):
    """Two scenarios:
    - logprobs=0: Returns only sampled token (1 element)
    - logprobs=K (K>0): Returns top-K tokens + sampled token if not in top-K (up to K+1 elements)
    """

    sampling_params = SamplingParams(
        max_tokens=1,
        prompt_logprobs=logprobs_k,
    )

    for output in simple_llm.generate(["The future of AI is"], sampling_params=sampling_params):
        print(f"\n{'=' * 80}")
        print(f"Prompt text: {output.prompt!r}")
        print(f"Prompt token IDs: {output.prompt_token_ids}")

        logprobs = output.outputs[0].prompt_logprobs
        token_ids = output.prompt_token_ids[1:] + output.outputs[0].token_ids[:1]

        assert len(logprobs) == len(token_ids), (
            f"Expected {len(token_ids)} logprob entries, got {len(logprobs)}"
        )

        for token_idx, (sampled_token_id, token_logprobs) in enumerate(zip(token_ids, logprobs)):
            assert isinstance(token_logprobs, dict)
            print(
                f"\n  Token {token_idx}: "
                f"ID={sampled_token_id}, "
                f"Text={simple_llm.tokenizer.decode([sampled_token_id])!r}"
            )

            assert sampled_token_id in token_logprobs, (
                f"Token {token_idx}: Sampled token ID {sampled_token_id} not in logprobs dict: {token_logprobs.keys()}"
            )

            if logprobs_k == 0:
                assert len(token_logprobs) == 1, (
                    f"Token {token_idx}: Expected 1 logprob (sampled only), got {len(token_logprobs)}"
                )
            else:
                assert len(token_logprobs) <= logprobs_k + 1, (
                    f"Token {token_idx}: Expected at most {logprobs_k + 1} logprobs, got {len(token_logprobs)}"
                )
                assert len(token_logprobs) >= 1

            sorted_tokens_by_prob = sorted(
                token_logprobs.items(), key=lambda x: (x[1].logprob, -x[1].rank), reverse=True
            )

            if logprobs_k > 0:
                sampled_token_rank = token_logprobs[sampled_token_id].rank
                sampled_in_topk = sampled_token_rank <= logprobs_k

                if not sampled_in_topk:
                    assert sorted_tokens_by_prob[-1][0] == sampled_token_id, (
                        f"Token {token_idx}: Sampled token (ID={sampled_token_id}, rank={sampled_token_rank}) "
                        f"not in top-{logprobs_k}, should be last in sorted list, "
                        f"but last token is ID={sorted_tokens_by_prob[-1][0]}"
                    )

        print(f"{'=' * 80}\n")


@pytest.mark.threadleak(enabled=False)
def test_logprobs_simple_format(simple_llm: LLM):
    """When ``logprobs_simple_format=True`` and ``prompt_logprobs_simple_format=True``
    with the corresponding K==0, the per-token logprobs are returned as a flat
    ``list[float]`` instead of the default ``list[dict[int, Logprob]]`` and the
    numeric values match the dict-format path within tolerance."""

    prompt = "The future of AI is"
    common_kwargs = dict(max_tokens=8, temperature=0.0)

    dict_params = SamplingParams(logprobs=0, prompt_logprobs=0, **common_kwargs)
    simple_params = SamplingParams(
        logprobs=0,
        prompt_logprobs=0,
        logprobs_simple_format=True,
        prompt_logprobs_simple_format=True,
        **common_kwargs,
    )

    [dict_out] = list(simple_llm.generate([prompt], sampling_params=dict_params))
    [simple_out] = list(simple_llm.generate([prompt], sampling_params=simple_params))

    dict_gen_logprobs = dict_out.outputs[0].logprobs
    simple_gen_logprobs = simple_out.outputs[0].logprobs

    # Simple format must be list[float]; dict format must remain list[dict].
    assert all(isinstance(x, float) for x in simple_gen_logprobs), (
        f"Expected list[float], got element types: {[type(x) for x in simple_gen_logprobs]}"
    )
    assert all(isinstance(x, dict) for x in dict_gen_logprobs)

    for token_id, lp_simple, lp_dict in zip(
        dict_out.outputs[0].token_ids, simple_gen_logprobs, dict_gen_logprobs, strict=True
    ):
        torch.testing.assert_close(
            torch.tensor(lp_simple, dtype=torch.float32),
            torch.tensor(lp_dict[token_id].logprob, dtype=torch.float32),
            atol=1e-4,
            rtol=0,
        )

    dict_prompt_logprobs = dict_out.outputs[0].prompt_logprobs
    simple_prompt_logprobs = simple_out.outputs[0].prompt_logprobs
    assert all(isinstance(x, float) for x in simple_prompt_logprobs)
    assert all(isinstance(x, dict) for x in dict_prompt_logprobs)
    prompt_token_ids = dict_out.prompt_token_ids[1:] + dict_out.outputs[0].token_ids[:1]
    for token_id, lp_simple, lp_dict in zip(
        prompt_token_ids, simple_prompt_logprobs, dict_prompt_logprobs, strict=True
    ):
        torch.testing.assert_close(
            torch.tensor(lp_simple, dtype=torch.float32),
            torch.tensor(lp_dict[token_id].logprob, dtype=torch.float32),
            atol=1e-4,
            rtol=0,
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("prompt", [[], [11, 12, 13]])
def test_simple_logprobs_use_generated_token_ids(prompt: list[int]) -> None:
    generated = [41, 42]
    tokens = prompt + generated
    request = cast(
        LlmRequest,
        SimpleNamespace(
            max_beam_num_tokens=len(tokens),
            py_prompt_len=len(prompt),
            py_num_logprobs=0,
            py_beam_width=1,
            py_logprobs_simple_format=True,
            get_tokens=lambda: [tokens],
            py_result=SimpleNamespace(log_probs=[[-0.25, -0.5]]),
        ),
    )

    values, ids = get_logprobs_from_request(request, pin_memory=False, preallocate_extra_steps=1)

    assert values.shape == ids.shape == (1, 3, 1)
    assert ids[0, :2, 0].tolist() == generated
    assert values[0, :2, 0].tolist() == [-0.25, -0.5]


@pytest.mark.cpu_only
def test_logprobs_simple_format_validation() -> None:
    """``SamplingParams`` rejects incompatible combinations of the simple-format
    flag with non-zero / unset ``logprobs`` and with beam search."""
    SamplingParams(max_tokens=4, logprobs=0, logprobs_simple_format=True)
    SamplingParams(max_tokens=4, prompt_logprobs=0, prompt_logprobs_simple_format=True)

    with pytest.raises(ValueError, match=r"logprobs_simple_format=True requires logprobs == 0"):
        SamplingParams(max_tokens=4, logprobs=2, logprobs_simple_format=True)
    with pytest.raises(ValueError, match=r"logprobs_simple_format=True requires logprobs == 0"):
        SamplingParams(max_tokens=4, logprobs=None, logprobs_simple_format=True)
    with pytest.raises(
        ValueError, match=r"prompt_logprobs_simple_format=True requires prompt_logprobs == 0"
    ):
        SamplingParams(max_tokens=4, prompt_logprobs=3, prompt_logprobs_simple_format=True)
    with pytest.raises(
        ValueError, match=r"prompt_logprobs_simple_format=True requires prompt_logprobs == 0"
    ):
        SamplingParams(max_tokens=4, prompt_logprobs=None, prompt_logprobs_simple_format=True)
    with pytest.raises(ValueError, match="beam search"):
        SamplingParams(
            max_tokens=4,
            logprobs=0,
            logprobs_simple_format=True,
            use_beam_search=True,
            best_of=2,
            n=2,
        )


@pytest.mark.parametrize("logprobs_k", [None, 0, 3], ids=["None", "top_0", "top_3"])
@pytest.mark.parametrize("prompt_logprobs_k", [None, 0, 3], ids=["None", "top_0", "top_3"])
@pytest.mark.threadleak(enabled=False)
def test_logprobs_against_logits(
    logprobs_k: int | None, prompt_logprobs_k: int | None, simple_llm: LLM
):
    """
    Test combination of logprobs and prompt_logprobs against manually calculated log probabilities from logits
    """

    sampling_params = SamplingParams(
        max_tokens=8,
        logprobs=logprobs_k,
        prompt_logprobs=prompt_logprobs_k,
        return_generation_logits=True,
        return_context_logits=True,
    )

    def check_logprobs(
        num_logprobs: int,
        tokens: list[int],
        logprobs: TokenLogprobs,
        logits_cuda: torch.Tensor,
        case_str: str,
        logprobs_offset: int = 0,
    ):
        """Checks if the provided logprobs match the logprobs calculated from the logits"""
        expected_logprobs = torch.nn.functional.log_softmax(logits_cuda, dim=-1).to(device="cpu")
        sorted_expected_logprobs = torch.sort(expected_logprobs, descending=True, dim=-1)[0]
        for generation_idx, token_logprobs in enumerate(logprobs):
            assert len(token_logprobs) <= num_logprobs + 1, "too many logprobs provided"
            assert len(token_logprobs) >= num_logprobs, "not enough logprobs provided"
            expected_logprobs_per_token = expected_logprobs[generation_idx]
            sorted_expected_logprobs_per_token = sorted_expected_logprobs[generation_idx]
            # For each rank store the corresponding logprob to ensure that shared ranks have the same logprob
            processed_ranks_and_logprobs: dict[int, float] = {}
            for token_id, logprob_obj in token_logprobs.items():
                # the sampled token may have any rank > 0
                if token_id != tokens[generation_idx + logprobs_offset]:
                    # All other tokens should have a rank <= num_logprobs
                    assert logprob_obj.rank <= num_logprobs, (
                        f"{case_str} logprob rank is greater than {num_logprobs}"
                    )
                assert logprob_obj.rank >= 1, f"{case_str} logprob rank is smaller than 1"

                # Shared ranks should not exist
                assert logprob_obj.rank not in processed_ranks_and_logprobs, (
                    f"Found shared rank {logprob_obj.rank} with logprob {logprob_obj.logprob}"
                )
                processed_ranks_and_logprobs[logprob_obj.rank] = logprob_obj.logprob

                # Check if the logprob matches the top-rank logprob from the logits
                torch.testing.assert_close(
                    torch.tensor(logprob_obj.logprob, dtype=torch.float32),
                    torch.tensor(
                        sorted_expected_logprobs_per_token[logprob_obj.rank - 1],
                        dtype=torch.float32,
                    ),
                    msg=f"Returned {case_str} logprob {logprob_obj.logprob} does not match expected logprob \
                        {sorted_expected_logprobs_per_token[logprob_obj.rank - 1]} at rank {logprob_obj.rank}",
                )
                # Check if the logprob matches the token-id logprob from the logits
                torch.testing.assert_close(
                    torch.tensor(logprob_obj.logprob, dtype=torch.float32),
                    torch.tensor(expected_logprobs_per_token[token_id], dtype=torch.float32),
                    msg=f"Returned {case_str} logprob {logprob_obj.logprob} does not match expected logprob \
                        {expected_logprobs_per_token[token_id]} for token {token_id}",
                )

    for output in simple_llm.generate(["The future of AI is"], sampling_params=sampling_params):
        if logprobs_k is not None:
            generation_tokens = output.outputs[0].token_ids
            generation_logprobs = output.outputs[0].logprobs
            generation_logits = output.outputs[0].generation_logits.to(device="cuda")
            check_logprobs(
                logprobs_k,
                generation_tokens,
                generation_logprobs,
                generation_logits,
                "generation",
                logprobs_offset=0,
            )
        if prompt_logprobs_k is not None:
            context_tokens = output.prompt_token_ids + output.outputs[0].token_ids[:1]
            context_logprobs = output.outputs[0].prompt_logprobs
            context_logits = output.context_logits.to(device="cuda")
            check_logprobs(
                prompt_logprobs_k,
                context_tokens,
                context_logprobs,
                context_logits,
                "context",
                logprobs_offset=1,  # Prompt logprobs are offset by 1 relative to the prompt token ids
            )
        # The last context logprob dict and the first generation logprob dict should agree on
        # the top-n entries (n = min(prompt_logprobs_k, logprobs_k)) and the sampled token's logprob.
        if prompt_logprobs_k is not None and logprobs_k is not None:
            last_context_logprob = output.outputs[0].prompt_logprobs[-1]
            first_generation_logprob = output.outputs[0].logprobs[0]
            assert isinstance(last_context_logprob, dict)
            assert isinstance(first_generation_logprob, dict)
            less_prompt_logprobs = prompt_logprobs_k <= logprobs_k
            expected = last_context_logprob if less_prompt_logprobs else first_generation_logprob
            compare = first_generation_logprob if less_prompt_logprobs else last_context_logprob
            sampled_token_id = output.outputs[0].token_ids[0]
            assert sampled_token_id in last_context_logprob, (
                f"Sampled token {sampled_token_id} is not a valid key in the last entry "
                f"of the context logprob dict: {list(last_context_logprob.keys())}"
            )
            assert sampled_token_id in first_generation_logprob, (
                f"Sampled token {sampled_token_id} is not a valid key in the first entry "
                f"of the generation logprob dict: {list(first_generation_logprob.keys())}"
            )
            # Context and selected generation logprobs use different FP32 reductions.
            torch.testing.assert_close(
                last_context_logprob[sampled_token_id].logprob,
                first_generation_logprob[sampled_token_id].logprob,
                atol=2e-6,
                rtol=1e-6,
                msg=(
                    f"logprob {last_context_logprob[sampled_token_id].logprob} in the last "
                    f"entry of the context logprob dict does not match the corresponding "
                    f"logprob {first_generation_logprob[sampled_token_id].logprob} in the "
                    f"first entry of the generation logprob dict for token {sampled_token_id}"
                ),
            )
            for token_id, logprob_obj in expected.items():
                assert token_id in compare, (
                    f"Token {token_id} is not a valid key in the other dict: {list(compare.keys())}"
                )
                expected_logprob = logprob_obj.logprob
                compare_logprob = compare[token_id].logprob
                torch.testing.assert_close(
                    expected_logprob,
                    compare_logprob,
                    atol=2e-6,
                    rtol=1e-6,
                    msg=(
                        f"logprob {expected_logprob} does not match the corresponding "
                        f"logprob {compare_logprob} in the other dict for token {token_id}"
                    ),
                )


def _assert_raw_logprobs_match_model_logits(completion) -> None:
    """Check that each raw logprob is the log-softmax of the model's logits for that step."""
    expected = torch.log_softmax(completion.generation_logits.to(device="cuda"), dim=-1).cpu()
    assert len(completion.logprobs) == len(completion.token_ids)
    for step, token_logprobs in enumerate(completion.logprobs):
        assert completion.token_ids[step] in token_logprobs
        for token_id, logprob_obj in token_logprobs.items():
            torch.testing.assert_close(
                torch.tensor(logprob_obj.logprob, dtype=torch.float32),
                expected[step, token_id],
                msg=f"raw logprob {logprob_obj.logprob} of token {token_id} at step {step} "
                f"does not match the model's {expected[step, token_id].item()}",
            )


@pytest.mark.parametrize(
    "logit_rewrite",
    [
        {"repetition_penalty": 1.3},
        {"presence_penalty": 1.0, "frequency_penalty": 0.5},
        {"bad": [" C"]},
    ],
    ids=["repetition_penalty", "presence_frequency_penalty", "bad_words"],
)
@pytest.mark.threadleak(enabled=False)
def test_raw_logprobs_ignore_logit_rewrites(logit_rewrite: dict[str, Any], simple_llm: LLM):
    """Raw logprobs come from the model's logits, before penalties and token bans rewrite them.

    The prompt repeats its tokens, so the penalties and the banned word already change the
    logits of the first generated token.
    """
    sampling_params = SamplingParams(
        max_tokens=8,
        logprobs=3,
        logprobs_mode=LogprobMode.RAW,
        return_generation_logits=True,
        **logit_rewrite,
    )
    for output in simple_llm.generate(["A B C A B C A B"], sampling_params=sampling_params):
        _assert_raw_logprobs_match_model_logits(output.outputs[0])


@pytest.mark.threadleak(enabled=False)
def test_raw_logprobs_ignore_logit_rewrites_in_a_mixed_batch(simple_llm: LLM):
    """In a batch, the logits of each raw-logprob request are kept and put back in its own rows.

    A processed-logprob request with a penalty comes first, so the raw requests' rows do not
    start at 0, and each request has its own prompt, so a row put back in the wrong place
    would not match the model's logits.
    """
    common = dict(max_tokens=8, logprobs=3, return_generation_logits=True)
    sampling_params = [
        SamplingParams(logprobs_mode=LogprobMode.PROCESSED, repetition_penalty=1.3, **common),
        SamplingParams(logprobs_mode=LogprobMode.RAW, repetition_penalty=1.3, **common),
        SamplingParams(logprobs_mode=LogprobMode.RAW, **common),
    ]
    outputs = simple_llm.generate(
        ["A B C A B C A B", "1 2 3 1 2 3 1 2", "x y z x y z x y"], sampling_params=sampling_params
    )
    for output in outputs[1:]:
        _assert_raw_logprobs_match_model_logits(output.outputs[0])


@pytest.mark.parametrize("logprobs_k", [0, 2], ids=["top_0", "top_2"])
@pytest.mark.threadleak(enabled=False)
def test_logprobs_with_grouped_samplings_strategies(logprobs_k: int, simple_llm: LLM):
    """Test logprobs when requests are reordered by sampling strategy grouping"""

    test_prompts = [
        "The capital of France is",
        "The future of AI is",
        "Hello, my name is",
        "Hello, my name is",
        "Write a short story about a cat",
    ]

    # Causes reordering: [0,1,2,3,4] → [0,2,3,1,4]
    sampling_params_list = [
        SamplingParams(
            max_tokens=6,
            temperature=0.8,
            top_k=50,
            logprobs=logprobs_k,
            return_generation_logits=True,
        ),
        SamplingParams(
            max_tokens=6,
            temperature=0.8,
            top_p=0.9,
            logprobs=logprobs_k,
            return_generation_logits=True,
        ),
        SamplingParams(
            max_tokens=6,
            temperature=0.8,
            top_k=50,
            logprobs=logprobs_k,
            return_generation_logits=True,
        ),
        SamplingParams(
            max_tokens=6, temperature=0.8, top_k=50, logprobs=None, return_generation_logits=True
        ),
        SamplingParams(
            max_tokens=6,
            temperature=0.8,
            top_p=0.9,
            logprobs=logprobs_k,
            return_generation_logits=True,
        ),
    ]

    outputs = list(simple_llm.generate(test_prompts, sampling_params=sampling_params_list))

    for req_idx, output in enumerate(outputs):
        generation_logits = output.outputs[0].generation_logits.to(device="cuda")
        token_ids = output.outputs[0].token_ids
        logprobs = output.outputs[0].logprobs
        if sampling_params_list[req_idx].logprobs is None:
            assert len(logprobs) == 0
            continue

        assert generation_logits is not None
        assert len(logprobs) == len(token_ids), "Logprobs length mismatch"

        # generation_logits might be shorter than token_ids
        num_logits = len(generation_logits)

        for token_idx, (sampled_token_id, token_logprobs_dict) in enumerate(
            zip(token_ids[:num_logits], logprobs[:num_logits])
        ):
            returned_logprob = token_logprobs_dict[sampled_token_id].logprob

            logits_for_token = generation_logits[token_idx]
            expected_logprobs = torch.nn.functional.log_softmax(logits_for_token, dim=-1).to(
                device="cpu"
            )
            expected_logprob = expected_logprobs[sampled_token_id]
            print(
                f"Req {req_idx}, Token {token_idx}: returned={returned_logprob:.6f}, "
                f"expected={expected_logprob.item():.6f}"
            )
            torch.testing.assert_close(
                torch.tensor(returned_logprob, dtype=torch.float32),
                expected_logprob,
            )


@pytest.mark.cpu_only
@pytest.mark.parametrize("logprobs_k", [-5], ids=["invalid_negative_value"])
@pytest.mark.threadleak(enabled=False)
def test_invalid_logprobs(logprobs_k: int) -> None:
    """Test invalid logprobs values"""
    with pytest.raises(ValueError):
        SamplingParams(logprobs=logprobs_k)
    with pytest.raises(ValueError):
        SamplingParams(prompt_logprobs=logprobs_k)


@pytest.mark.parametrize("logprobs_k", [0, 2], ids=["top_0", "top_2"])
@pytest.mark.threadleak(enabled=False)
def test_processed_logprobs_e2e(logprobs_k: int, simple_llm: LLM):
    """Test logprobs when requests are reordered by sampling strategy grouping"""
    test_prompts = [
        "The capital of France is",
        "The future of AI is",
        "Hello, my name is",
        "Write a short story about a cat",
        "Hello, my name is",
        "Write a short story about a cat",
    ]

    sampling_params_list = [
        # greedy decoding
        SamplingParams(
            max_tokens=6,
            temperature=0.0,
            logprobs=logprobs_k,
            return_generation_logits=True,
            logprobs_mode="processed",
        ),
        # temperature sampling
        SamplingParams(
            max_tokens=6,
            temperature=0.8,
            logprobs=logprobs_k,
            return_generation_logits=True,
            logprobs_mode="processed",
        ),
        # top-p sampling
        SamplingParams(
            max_tokens=6,
            temperature=0.8,
            top_p=0.9,
            logprobs=logprobs_k,
            return_generation_logits=True,
            logprobs_mode="processed",
        ),
        # top-k sampling
        SamplingParams(
            max_tokens=6,
            temperature=0.8,
            top_k=50,
            logprobs=logprobs_k,
            return_generation_logits=True,
            logprobs_mode="processed",
        ),
        # top-p sampling 2
        SamplingParams(
            max_tokens=6,
            temperature=0.8,
            top_p=0.9,
            logprobs=logprobs_k,
            return_generation_logits=True,
            logprobs_mode="processed",
        ),
        # top-p and top-k sampling
        SamplingParams(
            max_tokens=6,
            temperature=0.8,
            top_p=0.9,
            top_k=50,
            logprobs=logprobs_k,
            return_generation_logits=True,
            logprobs_mode="processed",
        ),
    ]

    outputs = list(simple_llm.generate(test_prompts, sampling_params=sampling_params_list))

    for req_idx, output in enumerate(outputs):
        generation_logits = output.outputs[0].generation_logits.to(device="cuda")
        token_ids = output.outputs[0].token_ids
        logprobs = output.outputs[0].logprobs

        assert generation_logits is not None
        assert len(logprobs) == len(token_ids), "Logprobs length mismatch"

        # generation_logits might be shorter than token_ids
        num_logits = len(generation_logits)

        for token_idx, token_logprobs_dict in enumerate(logprobs[:num_logits]):
            assert token_ids[token_idx] in token_logprobs_dict, "Sampled token not in logprobs"

            logits_for_token = generation_logits[token_idx : token_idx + 1]
            topk = sampling_params_list[req_idx].top_k
            topp = sampling_params_list[req_idx].top_p
            temperature = sampling_params_list[req_idx].temperature
            if sampling_params_list[req_idx]._greedy_decoding:
                probs = torch.zeros_like(logits_for_token)
                probs[0, token_ids[token_idx]] = 1.0
            else:
                topk = topk if topk is not None else logits_for_token.shape[-1]
                topp = topp if topp is not None else 1.0
                temperature = temperature if temperature is not None else 1.0

                # perform masking top-k top-p via the sampler's fused kernel
                probs = fused_compute_probs_from_logits(
                    logits_for_token,
                    torch.tensor([temperature], dtype=torch.float32, device="cuda"),
                    torch.tensor([topk], dtype=torch.int32, device="cuda"),
                    torch.tensor([topp], dtype=torch.float32, device="cuda"),
                    torch.zeros(1, dtype=torch.float32, device="cuda"),
                )

            if temperature != 0:
                logits_for_token /= temperature
            adjusted_logits_for_token = torch.where(probs != 0, logits_for_token, float("-inf"))[0]
            expected_logprobs = torch.nn.functional.log_softmax(
                adjusted_logits_for_token, dim=-1
            ).to(device="cpu")
            assert isinstance(token_logprobs_dict, dict)
            for logprob_token, logprob_values in token_logprobs_dict.items():
                expected_logprob = expected_logprobs[logprob_token]
                returned_logprob = logprob_values.logprob
                print(
                    f"Req {req_idx}, Token {token_idx}: "
                    f"returned={returned_logprob:.6f}, expected={expected_logprob.item():.6f}"
                )
                torch.testing.assert_close(
                    torch.tensor(returned_logprob, dtype=torch.float32),
                    expected_logprob,
                )


@force_ampere
@pytest.mark.gpu2
def test_logprobs_match_hf_tp2():
    model_path = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    llm = LLM(
        model=model_path,
        tensor_parallel_size=2,
    )

    prompts = ["The future of the AI is"]

    sampling_params = SamplingParams(
        max_tokens=10,
        temperature=1.0,
        logprobs=0,
    )

    hf_model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).to(
        "cuda"
    )
    hf_tokenizer = AutoTokenizer.from_pretrained(model_path)

    output = list(llm.generate(prompts, sampling_params=sampling_params))[0]

    trtllm_token_ids = output.outputs[0].token_ids
    logprobs = []
    for entry in output.outputs[0].logprobs:
        assert isinstance(entry, dict)
        logprobs.append(next(iter(entry.values())).logprob)
    trtllm_logprobs = torch.tensor(logprobs)

    base_ids = hf_tokenizer.encode(prompts[0], return_tensors="pt").to("cuda")
    hf_logprobs = []

    for i, token_id in enumerate(trtllm_token_ids):
        if i > 0:
            prev_tokens = torch.tensor([trtllm_token_ids[:i]], device="cuda")
            input_ids = torch.cat([base_ids, prev_tokens], dim=1)
        else:
            input_ids = base_ids
        with torch.no_grad():
            logits = hf_model(input_ids).logits[0, -1, :]
        hf_logprobs.append(torch.log_softmax(logits, dim=-1)[token_id].item())

    hf_logprobs = torch.tensor(hf_logprobs)

    print(f"\nTensorRT-LLM logprobs: {trtllm_logprobs}")
    print(f"HuggingFace logprobs:  {hf_logprobs}")
    print(f"Diff: {(trtllm_logprobs - hf_logprobs).abs()}")

    torch.testing.assert_close(trtllm_logprobs, hf_logprobs, atol=0.15, rtol=0)


@pytest.mark.gpu2
def test_logprobs_pp2():
    """Test that logprobs count matches generated token count with PP=2.

    Regression test for https://github.com/NVIDIA/TensorRT-LLM/issues/12444
    Without the fix, logprobs length = 2N-1 instead of N due to duplication
    in the PP ring broadcast diff mechanism.
    """
    model_path = os.path.join(llm_models_root(), "Qwen3", "Qwen3-0.6B")
    max_tokens = 16
    llm = LLM(
        model=model_path,
        pipeline_parallel_size=2,
        max_batch_size=1,
        max_num_tokens=128,
        max_seq_len=256,
    )

    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        logprobs=5,
    )

    output = list(llm.generate(["The future of the AI is"], sampling_params=sampling_params))[0]

    num_tokens = len(output.outputs[0].token_ids)
    num_logprobs = len(output.outputs[0].logprobs)
    assert num_logprobs == num_tokens, (
        f"logprobs length {num_logprobs} != generated tokens {num_tokens} "
        f"(expected 1:1 ratio, got {num_logprobs / num_tokens:.2f}:1)"
    )


class TestLogsprobsInBatchedSampling:
    """Validate logprobs handling in batched/mixed sampling.

    This is adapted from TestBatchedSampling. Direct testing of the sampler is needed, because request batching in tests
    like test_processed_logprobs_e2e is non-deterministic.
    """

    VOCAB_SIZE = 123

    @staticmethod
    def _build_test_cases(
        max_draft_len: int, vocab_size: int
    ) -> list[tuple[list[SamplingParams], str]]:
        """Return test cases for testing logprobs handling in batched sampling.

        Each test case consists of a list of sampling parameters and a human-readable
        test case name.
        """

        include_beam_search: Final[bool] = (
            max_draft_len == 0
        )  # logprobs for beam search with drafting not supported

        LOGPROBS_CASES = [
            ("nologprobs", {}),
            ("raw_logprobs0", {"logprobs": 0}),
            ("raw_logprobs3", {"logprobs": 3}),
            ("proc_logprobs0", {"logprobs": 0, "logprobs_mode": LogprobMode.PROCESSED}),
            ("proc_logprobs3", {"logprobs": 3, "logprobs_mode": LogprobMode.PROCESSED}),
        ]
        BASE_CASES = {
            **{
                f"single-{label}": SamplingParams(temperature=0.7, top_k=2, **kwargs)
                for label, kwargs in LOGPROBS_CASES
                if (
                    # FIXME: fails with "Beam search does not support returning multiple logprobs per request"
                    not include_beam_search or kwargs.get("logprobs") != 3
                )
            },
            **{
                f"beamsearch-{label}": SamplingParams(use_beam_search=True, best_of=5, **kwargs)
                for label, kwargs in LOGPROBS_CASES
                if (
                    include_beam_search
                    and kwargs.get("logprobs") != 3  # top-k logprobs not supported for beam search
                    and "logprobs_mode"
                    not in kwargs  # processed logprobs not defined for beam search
                )
            },
        }

        test_cases = []

        # Base cases (single-request batches)
        for base_label, params in BASE_CASES.items():
            test_cases.append(
                (
                    [params],
                    f"single_{base_label}",
                )
            )

        rng = np.random.default_rng(seed=42)

        # Homogeneous batches (all requests use the same sampling params)
        for base_label, params in BASE_CASES.items():
            batch_size = int(rng.integers(low=2, high=6))
            test_cases.append(
                (
                    [params] * batch_size,
                    f"uniform_batch_{base_label}",
                )
            )

        # Mixed batches, each in contiguous and shuffled order. Raw/processed logprobs handling
        # does not interact with beam width, so mixes of raw, processed, and no logprobs use the
        # "single" strategy only. Beam-search requests mix only with raw logprobs=0 or none:
        # top-k and processed logprobs are not supported for beam search, and BASE_CASES has no
        # logprobs=3 cases when include_beam_search is set.
        def _mix(
            sub_batches: tuple[list[SamplingParams], ...], labels: tuple[str, ...]
        ) -> list[tuple[list[SamplingParams], str]]:
            ordered_batch = [params for sub_batch in sub_batches for params in sub_batch]
            joint_label = "_".join(labels)
            shuffled_batch = ordered_batch.copy()
            rng.shuffle(shuffled_batch)  # inplace
            return [
                (ordered_batch, joint_label),
                (shuffled_batch, f"shuffled-{joint_label}"),
            ]

        def _make_sub_batch(key: str) -> tuple[list[SamplingParams], str]:
            size = int(rng.integers(low=2, high=5))
            return [BASE_CASES[key]] * size, f"{key}_x{size}"

        def _mix_keys(*keys: str) -> list[tuple[list[SamplingParams], str]]:
            sub_batches, labels = zip(*(_make_sub_batch(key) for key in keys))
            return _mix(sub_batches, labels)

        single_mix_groups: list[tuple[str, ...]] = [
            ("single-nologprobs", "single-raw_logprobs0", "single-proc_logprobs0"),
        ]
        if include_beam_search:
            single_mix_groups.append(("single-proc_logprobs0", "single-raw_logprobs0"))
        else:
            single_mix_groups += [
                ("single-raw_logprobs3", "single-proc_logprobs3", "single-nologprobs"),
                ("single-raw_logprobs0", "single-raw_logprobs3", "single-proc_logprobs0"),
                ("single-proc_logprobs3", "single-raw_logprobs0", "single-proc_logprobs0"),
            ]

        for keys in single_mix_groups:
            for batch, label in _mix_keys(*keys):
                # Prepend a different sampling strategy to test interplay of strategy
                # batching and logprob output.
                test_cases.append(([SamplingParams(temperature=0.7)] * 2 + batch, label))

        if include_beam_search:
            test_cases += _mix_keys("beamsearch-nologprobs", "beamsearch-raw_logprobs0")
            test_cases += _mix_keys(
                "single-raw_logprobs0",
                "beamsearch-raw_logprobs0",
                "beamsearch-nologprobs",
            )

        # Raw logprobs of rows the sampler rewrites before sampling (embedding bias, bad words,
        # min_length), alone and mixed with requests it leaves alone.
        logit_rewrites = {
            "embedding_bias": {
                "embedding_bias": tuple(enumerate(torch.linspace(-5.0, 5.0, vocab_size).tolist()))
            },
            "bad_words": {"bad_token_ids": list(range(0, vocab_size, 2))},
            "min_length": {"end_id": 5, "min_tokens": 10},
        }
        rewritten_configs = []
        for rewrite_label, rewrite in logit_rewrites.items():
            configs = [
                SamplingParams(temperature=0.7, top_k=2, logprobs=params.logprobs, **rewrite)
                for label, params in BASE_CASES.items()
                if label.startswith("single-raw")
            ]
            assert configs
            test_cases.append((configs, f"single_raw_rewritten_{rewrite_label}"))
            rewritten_configs += configs
        test_cases += _mix(
            (
                rewritten_configs,
                [params for label, params in BASE_CASES.items() if label.startswith("single")],
            ),
            ("raw_rewritten", "single"),
        )

        return test_cases

    @pytest.fixture(scope="function")
    def draft_lens(
        self,
        max_draft_len: int,
        sampling_params_list: list[SamplingParams],
    ) -> list[int]:
        """Generate per-request draft lengths.

        Currently drawn at random, every draft length is between 0
        and max_draft_len.
        """
        draft_len = list(
            np.random.default_rng(seed=42).integers(
                0,
                max_draft_len + 1,
                size=(
                    len(
                        sampling_params_list,
                    )
                ),
            )
        )
        return draft_len

    @pytest.fixture(scope="function")
    def total_seq_slots(self) -> int:
        return 128

    @pytest.fixture(scope="function")
    def seq_slots(
        self, sampling_params_list: list[SamplingParams], total_seq_slots: int
    ) -> list[int]:
        # Returns list of seq slots associated with each request.
        #
        # Using a single sparse assignment with margin/padding to limit test complexity.
        # Update selectivity is independently validated by poisoning unrelated entries
        # of the relevant tensors in the 'sampler' fixture.
        rng = np.random.default_rng(seed=42)

        margin: Final = 12

        start = rng.integers(2, margin).item()
        end = total_seq_slots - rng.integers(2, margin).item()
        allowed_slots = np.arange(start, end)
        num_seq_slots = len(sampling_params_list)
        assert num_seq_slots <= 2 * allowed_slots.size  # want a sparse assignment
        seq_slots = list(rng.choice(allowed_slots, num_seq_slots, replace=False))

        return seq_slots

    @pytest.fixture(scope="function")
    def mock_requests(
        self,
        sampling_params_list: list[SamplingParams],
        seq_slots: list[int],
        draft_lens: list[int],
    ) -> ScheduledRequests:
        return self._build_mock_requests(
            sampling_params_list=sampling_params_list,
            seq_slots=seq_slots,
            draft_lens=draft_lens,
        )

    def _build_mock_requests(
        self,
        sampling_params_list: list[SamplingParams],
        *,
        seq_slots: list[int],
        draft_lens: list[int],
        max_new_tokens: int | None = None,
        is_streaming: bool = False,
    ) -> ScheduledRequests:
        """Build a batch of test requests consumable by sample_async."""
        with torch.inference_mode(True):
            scheduled_requests = ScheduledRequests()
            # Logprobs handling does not depend on context vs. generation requests in general
            # NB: For beam search, finished context requests have different input and output beam widths.
            #     The tests could be extended to cover this case in the future.
            scheduled_requests.context_requests_chunking = []
            scheduled_requests.context_requests_last_chunk = []
            scheduled_requests.generation_requests = [
                LlmRequest(
                    request_id=seq_slot,
                    max_new_tokens=draft_len if max_new_tokens is None else max_new_tokens,
                    input_tokens=[],  # not used by tested code
                    sampling_config=SamplingConfig(sampling_params._get_sampling_config()),
                    seq_slot=seq_slot,
                    is_streaming=is_streaming,
                    draft_tokens=(  # 'len(.py_draft_tokens)' is inspected by get_draft_token_length
                        torch.testing.make_tensor(
                            (draft_len,),
                            dtype=torch.int32,
                            device="cpu",
                        ).tolist()
                        if draft_len
                        else None
                    ),
                    logprobs_mode=sampling_params.logprobs_mode,
                    num_logprobs=sampling_params.logprobs or 0,
                    return_log_probs=sampling_params.logprobs is not None,
                    embedding_bias=sampling_params.embedding_bias,
                    end_id=sampling_params.end_id,
                )
                for sampling_params, seq_slot, draft_len in zip(
                    sampling_params_list, seq_slots, draft_lens, strict=True
                )
            ]
            # Patch up request state to correctly infer input beam width (inspects req.is_context_init_state)
            for req, sampling_params in zip(
                scheduled_requests.generation_requests, sampling_params_list
            ):
                req.state = LlmRequestState.GENERATION_IN_PROGRESS
                req.py_bad_words = sampling_params._get_bad_words() or None
            return scheduled_requests

    @pytest.fixture(scope="function")
    def model_outputs(
        self,
        mock_requests: ScheduledRequests,
        vocab_size: int,
    ) -> Generator[dict[str, torch.Tensor], None, None]:
        """Provide a batch of random logits for use as input to sample_async.

        This fixture also validates that the logits are not altered by the UUT.
        """
        total_steps = sum(
            req.py_beam_width * (get_draft_token_length(req) + 1)
            for req in mock_requests.all_requests()
        )
        logits = torch.testing.make_tensor(
            (total_steps, vocab_size),
            dtype=torch.float32,
            device="cuda",
        )
        logits_orig = logits.clone()
        try:
            yield {
                "logits": logits,
            }
        finally:
            torch.testing.assert_close(logits, logits_orig)

    @pytest.fixture(scope="function")
    def sampler(
        self,
        max_draft_len: int,
        total_seq_slots: int,
        seq_slots: list[int],
    ) -> Generator[TorchSampler, None, None]:
        sampler = TorchSampler(
            TorchSampler.Args(
                max_seq_len=127,
                max_draft_len=max_draft_len,
                max_num_sequences=total_seq_slots,
                max_beam_width=1 if max_draft_len else 5,
                max_total_draft_tokens=max_draft_len,
                disable_overlap_scheduler=True,  # this only affects bad-words handling
            )
        )
        assert sampler.store.log_probs_store is not None
        log_probs_store = sampler.store.log_probs_store
        logprobs_buffers = [
            log_probs_store.sampled_log_prob_indices,
            log_probs_store.sampled_log_probs,
            log_probs_store.sampled_log_prob_ranks,
            log_probs_store.topk_indices,
            log_probs_store.topk_vals,
        ]
        # poison buffers
        bystander_seq_slots = torch.arange(total_seq_slots)
        bystander_seq_slots = bystander_seq_slots[
            ~torch.isin(bystander_seq_slots, torch.tensor(seq_slots, dtype=torch.int32))
        ]
        for logprobs_buffer in logprobs_buffers:
            logprobs_buffer[bystander_seq_slots] = torch.testing.make_tensor(
                (bystander_seq_slots.size(0), *logprobs_buffer.shape[1:]),
                dtype=logprobs_buffer.dtype,
                device=logprobs_buffer.device,
            )
        # snapshot buffers
        logprobs_buffer_snapshots = [
            logprobs_buffer.clone() for logprobs_buffer in logprobs_buffers
        ]
        try:
            yield sampler
        finally:
            # validate buffers
            for buffer, snapshot in zip(logprobs_buffers, logprobs_buffer_snapshots, strict=True):
                assert torch.equal(buffer[bystander_seq_slots], snapshot[bystander_seq_slots])

    def _validate_logprobs(
        self,
        *,
        mock_requests: ScheduledRequests,
        model_outputs: dict[str, Any],
        sampler: TorchSampler,
    ):
        logits: torch.Tensor = model_outputs["logits"]
        logits_offset = 0
        for req in mock_requests.all_requests():
            num_logits = req.py_beam_width * (get_draft_token_length(req) + 1)

            if not req.py_return_log_probs:
                logits_offset += num_logits
                continue
            assert req.py_num_logprobs >= 0

            is_processed_logprobs = req.py_logprobs_mode == LogprobMode.PROCESSED

            # compute probs in float32 (matching TorchSampler's dtype contract)
            req_logits = logits[logits_offset : (logits_offset + num_logits)].float()
            if is_processed_logprobs:
                # NB: Test considers only temperature + top-k or beam search without temperature
                if req.sampling_config.temperature is not None:
                    req_logits = req_logits / req.sampling_config.temperature
            req_log_probs = req_logits.log_softmax(dim=-1)
            if is_processed_logprobs:
                # NB: Test considers only temperature + top-k or beam search without temperature
                if req.sampling_config.top_k is not None:
                    # Computing req_log_probs by renormalizing without masking. This avoids issues
                    # with non-deterministic tie-breaking in top-k.
                    req_log_probs += torch.topk(req_log_probs, k=req.sampling_config.top_k)[
                        0
                    ].log_softmax(dim=-1).amax(dim=-1, keepdim=True) - req_log_probs.amax(
                        dim=-1, keepdim=True
                    )

            sampled_tokens = req.get_tokens()
            assert req.py_result is not None
            assert req.py_result.log_probs is not None
            returned_log_probs = cast(list[list[dict]], req.py_result.log_probs)
            for beam_idx in range(req.py_beam_width):
                num_steps = get_draft_token_length(req) + 1
                returned_log_probs_beam = returned_log_probs[beam_idx]

                sampled_tokens_beam = sampled_tokens[beam_idx][-num_steps:]
                for step_idx, sampled_token in zip(range(num_steps), sampled_tokens_beam):
                    if req.py_beam_width > 1:
                        assert sampler.store.beam_search_store is not None
                        pred_beam_idx = cast(
                            int,
                            sampler.store.beam_search_store.predecessor_beams[
                                req.py_seq_slot, beam_idx
                            ].item(),
                        )
                    else:
                        pred_beam_idx = beam_idx
                    returned_log_probs_step = returned_log_probs_beam[step_idx]
                    returned_sampled_logprob = returned_log_probs_step[sampled_token]

                    req_logit_offset = step_idx * req.py_beam_width + pred_beam_idx

                    def validate_logprob_and_rank(token_id: int, returned_logprob: Logprob):
                        # Validate logprob
                        recomputed_logprob = req_log_probs[req_logit_offset, token_id].item()
                        torch.testing.assert_close(
                            returned_logprob.logprob,
                            recomputed_logprob,
                            rtol=0,
                            atol=(5e-6 if is_processed_logprobs else 1e-6),  # equals rtol for probs
                        )

                        # Validate sampled rank
                        if req.py_beam_width == 1:
                            # FIXME: "rank" is not behaving as expected for beam search requests.
                            #   There are two factors. First, "rank" is not clearly specified for beam search
                            #   (could be logprob rank within beam or across all beams) and therefore
                            #   'rank=1' is returned for all finished beams
                            #   via finalize_beam and convert_logprobs_tensor_to_list. Second,
                            #   during decoding (unfinished beam, in general this is the case in this test),
                            #   request logprobs are set via handle_logprobs and store_logprobs_list_to_request,
                            #   which inspects uninitialized elements of log_probs_store.sampled_log_prob_ranks.
                            min_rank = (
                                req_log_probs[req_logit_offset] > recomputed_logprob
                            ).sum().item() + 1
                            tie_fuzz = (
                                (req_log_probs[req_logit_offset] == recomputed_logprob).sum().item()
                            )
                            assert min_rank <= cast(int, returned_logprob.rank)
                            assert cast(int, returned_logprob.rank) <= min_rank + tie_fuzz

                    validate_logprob_and_rank(sampled_token, returned_sampled_logprob)

                    # Validate top-k logprobs
                    if req.py_num_logprobs > 0:
                        # validate result size and remove sampled-token if more than k logprobs returned
                        returned_topk_logprobs = returned_log_probs_step.copy()
                        if len(returned_log_probs_step) != req.py_num_logprobs:
                            assert len(returned_log_probs_step) == req.py_num_logprobs + 1
                            returned_topk_logprobs.pop(sampled_token)

                        # validate ranks and suppress masked tokens
                        req_top_k = req.sampling_config.top_k
                        returned_ranks = set()
                        for token, logprob in returned_topk_logprobs.items():
                            assert logprob.rank not in returned_ranks
                            returned_ranks.add(logprob.rank)
                            if (
                                is_processed_logprobs
                                and req_top_k is not None
                                and logprob.rank > req_top_k
                            ):
                                assert logprob.logprob == float("-inf")
                        assert returned_ranks == set(range(1, req.py_num_logprobs + 1))

                        # validate that remaining set is a top-k set
                        returned_topk_tokens = [
                            token
                            for token, logprob in returned_topk_logprobs.items()
                            if not is_processed_logprobs
                            or req_top_k is None
                            or logprob.rank <= req_top_k
                        ]
                        returned_topk_tokens_tensor = torch.tensor(
                            returned_topk_tokens, dtype=torch.int32
                        )
                        returned_topk_mask = torch.zeros((self.VOCAB_SIZE,), dtype=torch.bool)
                        returned_topk_mask[returned_topk_tokens_tensor] = True
                        topk_min = req_log_probs[req_logit_offset, returned_topk_mask].amin().item()
                        other_max = (
                            req_log_probs[req_logit_offset, ~returned_topk_mask].amax().item()
                        )
                        assert topk_min >= other_max

                        # validate logprobs (-inf already validated above)
                        for token in returned_topk_tokens:
                            validate_logprob_and_rank(token, returned_topk_logprobs[token])

            logits_offset += num_logits

    @pytest.mark.parametrize(
        (
            "max_draft_len",
            "sampling_params_list",
            "vocab_size",
        ),
        [
            pytest.param(
                max_draft_len,
                sampling_params_list,
                vocab_size,
                id=(f"draft_len=0..{max_draft_len}-{params_label}"),
            )
            # https://stackoverflow.com/a/75421799, does not work with nested loops
            for (
                max_draft_len,
                _build_test_cases,
                vocab_size,
            ) in product(
                [0, 3],
                [_build_test_cases],
                [VOCAB_SIZE],
            )
            for (sampling_params_list, params_label) in _build_test_cases(
                max_draft_len=max_draft_len, vocab_size=vocab_size
            )
        ],
    )
    def test_logprobs(
        self,
        max_draft_len: int,  # used by fixtures
        vocab_size: int,  # used by fixtures
        sampling_params_list: list[SamplingParams],  # used by fixtures
        mock_requests: ScheduledRequests,
        sampler: TorchSampler,
        model_outputs: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Override some caching smartness in setup_sampler_step
        def _eager_collect_new_requests_for_setup(
            scheduled_requests: ScheduledRequests,
        ) -> list[LlmRequest]:
            return scheduled_requests.all_requests()

        monkeypatch.setattr(
            sampler, "_collect_new_requests_for_setup", _eager_collect_new_requests_for_setup
        )

        sample_batched = sampler._sample_batched_by_strategy

        def _check_logprobs_capacity(logits_cuda, requests, **kwargs):
            result = sample_batched(logits_cuda, requests, **kwargs)
            if any(req.py_return_log_probs for req in requests):
                expected_rows = sum(
                    get_draft_token_length(req) + 1
                    for req in requests
                    if req.py_return_log_probs
                    and req.py_beam_width == 1
                    and req.py_logprobs_mode == LogprobMode.PROCESSED
                )
                assert result.processed_logprobs_end == expected_rows
                if expected_rows > 0:
                    assert result.processed_logprobs_selected is not None
                    vals, ranks, top_vals, top_toks = result.processed_logprobs_selected
                    top_k = sampler._log_probs.batch_max_topk_logprobs
                    assert vals.shape == (expected_rows,)
                    assert ranks.shape == (expected_rows,)
                    assert top_vals.shape == (expected_rows, top_k)
                    assert top_toks.shape == (expected_rows, top_k)
                else:
                    assert result.processed_logprobs_selected is None
            else:
                assert result.processed_logprobs_selected is None
            return result

        monkeypatch.setattr(sampler, "_sample_batched_by_strategy", _check_logprobs_capacity)
        sampler.setup_sampler_step(mock_requests)

        # The logits as the sampler receives them; sample_async may rewrite its input in place.
        reference_outputs = {"logits": model_outputs["logits"].clone()}
        sample_state = sampler.sample_async(
            mock_requests,
            model_outputs,
            num_context_logits_prefix_sum=[0],
        )

        sampler.update_requests(sample_state)

        self._validate_logprobs(
            mock_requests=mock_requests,
            model_outputs=reference_outputs,
            sampler=sampler,
        )

        requests = mock_requests.all_requests()
        if len(requests) == 1 and requests[0].py_beam_width > 1 and requests[0].py_return_log_probs:
            # Keep the request active so logprobs come from the step store rather
            # than beam-history finalization, which supplies its own token IDs.
            request = requests[0]
            active_requests = self._build_mock_requests(
                sampling_params_list,
                seq_slots=[request.py_seq_slot],
                draft_lens=[0],
                max_new_tokens=2,
                is_streaming=True,
            )
            sampler.store.log_probs_store.sampled_log_prob_indices[request.py_seq_slot].fill_(-1)
            sampler.setup_sampler_step(active_requests)
            active_state = sampler.sample_async(
                active_requests, model_outputs, num_context_logits_prefix_sum=[0]
            )
            sampler.update_requests(active_state)
            assert active_requests.all_requests()[0].state == LlmRequestState.GENERATION_IN_PROGRESS
            self._validate_logprobs(
                mock_requests=active_requests, model_outputs=reference_outputs, sampler=sampler
            )

    def test_low_precision_logits_dtype_contract(self):
        """Mixed greedy, sampled, and beam requests with bf16/fp16 logits match fp32 math,
        and unsupported logit dtypes are rejected at the TorchSampler boundary."""
        vocab_size = self.VOCAB_SIZE
        params_list = [
            SamplingParams(temperature=0.0, logprobs=0, logprobs_mode=LogprobMode.PROCESSED),
            SamplingParams(
                temperature=0.7, top_k=2, seed=13, logprobs=0, logprobs_mode=LogprobMode.PROCESSED
            ),
            SamplingParams(temperature=0.7, top_k=2, seed=17, logprobs=0),
            SamplingParams(use_beam_search=True, best_of=3, logprobs=0),
        ]
        seq_slots = [5, 11, 2, 8]
        draft_lens = [0, 0, 0, 0]

        def _run_once(input_logits: torch.Tensor) -> tuple[TorchSampler, ScheduledRequests]:
            sampler = TorchSampler(
                TorchSampler.Args(
                    max_seq_len=64,
                    max_draft_len=0,
                    max_num_sequences=16,
                    max_beam_width=3,
                    max_total_draft_tokens=0,
                    disable_overlap_scheduler=True,
                )
            )
            requests = self._build_mock_requests(
                params_list,
                seq_slots=seq_slots,
                draft_lens=draft_lens,
                max_new_tokens=2,
                is_streaming=True,
            )
            admission = ScheduledRequests()
            admission.context_requests_last_chunk = list(requests.generation_requests)
            sampler.setup_sampler_step(admission)
            state = sampler.sample_async(
                requests, {"logits": input_logits}, num_context_logits_prefix_sum=[0]
            )
            sampler.update_requests(state)
            return sampler, requests

        total_rows = sum((p.best_of if p.use_beam_search else 1) for p in params_list)
        gen = torch.Generator(device="cuda").manual_seed(7)
        base_logits = torch.randn((total_rows, vocab_size), device="cuda", generator=gen)
        # Keep the top-3 entries per row strictly separated after bf16/fp16 rounding so
        # _validate_logprobs's tie-free top_k=2 formula applies deterministically.
        base_logits[:, 0] = 6.0
        base_logits[:, 1] = 5.0
        base_logits[:, 2] = 4.0

        for dtype in (torch.bfloat16, torch.float16):
            lowp_logits = base_logits.to(dtype)
            ref_logits = lowp_logits.float()

            sampler, requests = _run_once(lowp_logits.clone())
            ref_sampler, ref_requests = _run_once(ref_logits.clone())

            # Greedy request (index 0) with processed logprobs: argmax has logprob 0.0, rank 1.
            greedy_req = requests.generation_requests[0]
            expected_greedy_tok = int(lowp_logits[0].argmax().item())
            assert greedy_req.get_tokens()[0][-1] == expected_greedy_tok
            greedy_lp = greedy_req.py_result.log_probs[0][0][expected_greedy_tok]
            assert greedy_lp.logprob == 0.0
            assert greedy_lp.rank == 1

            # Validate sampled (processed + raw) and beam requests against float32 reference.
            non_greedy_reqs = ScheduledRequests()
            non_greedy_reqs.generation_requests = requests.generation_requests[1:]
            self._validate_logprobs(
                mock_requests=non_greedy_reqs,
                model_outputs={"logits": lowp_logits[1:]},
                sampler=sampler,
            )

            # Every request must match running TorchSampler on the exact same values in float32.
            for req, ref_req in zip(
                requests.generation_requests, ref_requests.generation_requests, strict=True
            ):
                assert req.get_tokens() == ref_req.get_tokens()
                assert req.py_result.log_probs == ref_req.py_result.log_probs

            # Unsupported dtypes (e.g. float64, int32) must fail fast at the boundary.
            for bad_dtype in (torch.float64, torch.int32):
                bad_logits = torch.zeros((total_rows, vocab_size), device="cuda", dtype=bad_dtype)
                with pytest.raises(ValueError, match="Unsupported logits dtype"):
                    sampler.sample_async(
                        requests, {"logits": bad_logits}, num_context_logits_prefix_sum=[0]
                    )

            # sample_in_graph rejects unsupported dtypes and drops staged state.
            fast_req = self._build_mock_requests(
                [SamplingParams(temperature=0.7, top_k=2)],
                seq_slots=[1],
                draft_lens=[0],
                max_new_tokens=2,
            )
            fast_admission = ScheduledRequests()
            fast_admission.context_requests_last_chunk = list(fast_req.generation_requests)
            sampler.setup_sampler_step(fast_admission)
            sampler.stage_in_graph_sampling(fast_req, SampleType.FAST)
            bad_graph_logits = torch.zeros((1, vocab_size), device="cuda", dtype=torch.float64)
            with pytest.raises(ValueError, match="Unsupported logits dtype"):
                sampler.sample_in_graph({"logits": bad_graph_logits}, SampleType.FAST)
            assert not sampler._in_graph_staged
            assert ref_sampler is not None


def test_selected_raw_logprobs():
    generator = torch.Generator(device="cuda").manual_seed(123)
    for vocab_size in (123, 4099, 131072):
        logits = torch.randn((4, vocab_size + 7), device="cuda", generator=generator)
        logits = logits[:, :vocab_size]
        logits[1].zero_()
        logits[2, ::2] = -torch.inf
        logits[3].fill_(-torch.inf)
        logits[3, 0] = 0
        rows = torch.tensor([2, 1, 0, 2, 3], device="cuda")
        tokens = torch.tensor([3, 10, 9, 0, 0], device="cuda")
        reference = logits[rows].log_softmax(-1)
        sampled = reference.gather(1, tokens[:, None]).squeeze(1)
        ranks = (reference > sampled[:, None]).sum(-1, dtype=torch.int32)
        for num_rows, top_k in ((5, 0), (5, 3), (5, 100), (1, 100)):
            reference_rows = reference[:num_rows]
            values, actual_ranks, top_values, top_tokens = selected_raw_logprobs(
                logits, rows[:num_rows], tokens[:num_rows], top_k
            )
            torch.testing.assert_close(values, sampled[:num_rows], atol=2e-6, rtol=1e-6)
            torch.testing.assert_close(actual_ranks, ranks[:num_rows], atol=0, rtol=0)
            torch.testing.assert_close(
                top_values, reference_rows.topk(top_k).values, atol=2e-6, rtol=1e-6
            )
            torch.testing.assert_close(
                top_values, reference_rows.gather(1, top_tokens.long()), atol=2e-6, rtol=1e-6
            )
            sorted_tokens = top_tokens.sort(-1).values
            assert (sorted_tokens[:, 1:] != sorted_tokens[:, :-1]).all()

        sparse_logits = logits[:1].expand(65, -1)
        values, _, top_values, top_tokens = selected_raw_logprobs(
            sparse_logits, rows.new_zeros(1), tokens[:1], 100
        )
        sparse_reference = logits[:1].log_softmax(-1)
        torch.testing.assert_close(values, sparse_reference[:, tokens[0]], atol=2e-6, rtol=1e-6)
        torch.testing.assert_close(
            top_values, sparse_reference.topk(100).values, atol=2e-6, rtol=1e-6
        )
        torch.testing.assert_close(
            top_values, sparse_reference.gather(1, top_tokens.long()), atol=2e-6, rtol=1e-6
        )

    # Sparse selection above 16 rows exercises the 512-token tile top-k path.
    sparse_logits = torch.randn((65, 4099), device="cuda", generator=generator)
    sparse_rows = torch.arange(17, device="cuda") * 3
    sparse_tokens = torch.arange(17, device="cuda") * 7
    reference = sparse_logits[sparse_rows].log_softmax(-1)
    sampled = reference.gather(1, sparse_tokens[:, None]).squeeze(1)
    values, ranks, top_values, top_tokens = selected_raw_logprobs(
        sparse_logits, sparse_rows, sparse_tokens, 100
    )
    torch.testing.assert_close(values, sampled, atol=2e-6, rtol=1e-6)
    torch.testing.assert_close(
        ranks, (reference > sampled[:, None]).sum(-1, dtype=torch.int32), atol=0, rtol=0
    )
    torch.testing.assert_close(top_values, reference.topk(100).values, atol=2e-6, rtol=1e-6)
    torch.testing.assert_close(
        top_values, reference.gather(1, top_tokens.long()), atol=2e-6, rtol=1e-6
    )
    sorted_tokens = top_tokens.sort(-1).values
    assert (sorted_tokens[:, 1:] != sorted_tokens[:, :-1]).all()

    # Non-fp32 logits (bf16/fp16) must promote to fp32 across single-tile
    # (vocab <= 4096), tiled/direct-topk (vocab > 4096), and tiled non-direct top-k
    # (sparse selection on >= 33 rows with top_k > 8) paths.
    for dtype in (torch.bfloat16, torch.float16):
        for vocab_size in (123, 4099):
            lowp_logits = torch.randn((4, vocab_size), device="cuda", generator=generator).to(dtype)
            rows = torch.tensor([2, 0, 3], device="cuda")
            tokens = torch.tensor([5, 11, 0], device="cuda")
            ref = lowp_logits[rows].float().log_softmax(-1)
            ref_sampled = ref.gather(1, tokens[:, None]).squeeze(1)
            ref_ranks = (ref > ref_sampled[:, None]).sum(-1, dtype=torch.int32)
            for top_k in (3, 64):
                vals, act_ranks, top_vals, top_toks = selected_raw_logprobs(
                    lowp_logits, rows, tokens, top_k
                )
                assert vals.dtype == torch.float32
                assert top_vals.dtype == torch.float32
                torch.testing.assert_close(vals, ref_sampled, atol=2e-6, rtol=1e-6)
                torch.testing.assert_close(act_ranks, ref_ranks, atol=0, rtol=0)
                torch.testing.assert_close(top_vals, ref.topk(top_k).values, atol=2e-6, rtol=1e-6)
                torch.testing.assert_close(
                    top_vals, ref.gather(1, top_toks.long()), atol=2e-6, rtol=1e-6
                )
        lowp_sparse = torch.randn((65, 4099), device="cuda", generator=generator).to(dtype)
        lowp_srows = torch.arange(17, device="cuda") * 3
        lowp_stoks = torch.arange(17, device="cuda") * 7
        ref_s = lowp_sparse[lowp_srows].float().log_softmax(-1)
        ref_s_sampled = ref_s.gather(1, lowp_stoks[:, None]).squeeze(1)
        vals, act_ranks, top_vals, top_toks = selected_raw_logprobs(
            lowp_sparse, lowp_srows, lowp_stoks, 64
        )
        assert vals.dtype == torch.float32
        assert top_vals.dtype == torch.float32
        torch.testing.assert_close(vals, ref_s_sampled, atol=2e-6, rtol=1e-6)
        torch.testing.assert_close(
            act_ranks, (ref_s > ref_s_sampled[:, None]).sum(-1, dtype=torch.int32), atol=0, rtol=0
        )
        torch.testing.assert_close(top_vals, ref_s.topk(64).values, atol=2e-6, rtol=1e-6)
        torch.testing.assert_close(top_vals, ref_s.gather(1, top_toks.long()), atol=2e-6, rtol=1e-6)


def test_selected_processed_logprobs():
    generator = torch.Generator(device="cuda").manual_seed(456)
    for vocab_size in (123, 4099, 131072):
        logits = torch.randn((4, vocab_size + 7), device="cuda", generator=generator)
        logits = logits[:, :vocab_size]
        # Row 0: top-k masked with non-unit temperature; Row 1: tied maxima where first tie is masked;
        # Row 2: one-hot (greedy-like); Row 3: all unmasked.
        logits[1, :4] = 5.0
        temps = torch.tensor([0.7, 1.3, 1.0, 0.5], device="cuda", dtype=torch.float32)
        scaled = logits / temps.unsqueeze(-1)
        probs = torch.softmax(scaled, dim=-1)
        top5 = scaled[0].topk(5).indices
        mask0 = torch.ones(vocab_size, device="cuda", dtype=torch.bool)
        mask0[top5] = False
        probs[0, mask0] = 0.0
        probs[0] /= probs[0].sum()
        probs[1, 0] = 0.0
        probs[1] /= probs[1].sum()
        argmax2 = scaled[2].argmax()
        probs[2].zero_()
        probs[2, argmax2] = 1.0

        rows = torch.tensor([2, 1, 0, 3], device="cuda", dtype=torch.int64)
        tokens = torch.tensor([int(argmax2.item()), 1, int(top5[2].item()), 9], device="cuda")

        ref_scaled = scaled[rows]
        ref_probs = probs[rows]
        active_scaled = ref_scaled.masked_fill(ref_probs == 0, float("-inf"))
        max_vals, max_idx = active_scaled.max(dim=-1)
        offsets = ref_probs.gather(1, max_idx.unsqueeze(-1)).log().squeeze(-1) - max_vals
        reference = (ref_scaled + offsets.unsqueeze(-1)).masked_fill(ref_probs == 0, float("-inf"))
        ref_sampled = reference.gather(1, tokens[:, None]).squeeze(1)
        ref_ranks = (reference > ref_sampled[:, None]).sum(-1, dtype=torch.int32)

        for top_k in (0, 3, 100):
            values, actual_ranks, top_values, top_tokens = selected_processed_logprobs(
                logits,
                probs,
                tokens,
                top_k,
                temperatures=temps[rows],
                rows=rows,
            )
            torch.testing.assert_close(values, ref_sampled, atol=2e-6, rtol=1e-6)
            torch.testing.assert_close(actual_ranks, ref_ranks, atol=0, rtol=0)
            if top_k > 0:
                torch.testing.assert_close(
                    top_values, reference.topk(top_k).values, atol=2e-6, rtol=1e-6
                )
                torch.testing.assert_close(
                    top_values, reference.gather(1, top_tokens.long()), atol=2e-6, rtol=1e-6
                )
                sorted_tokens = top_tokens.sort(-1).values
                assert (sorted_tokens[:, 1:] != sorted_tokens[:, :-1]).all()

        # Also test rows=None and temperatures=None with bf16 logits.
        bf16_logits = logits.to(torch.bfloat16)
        bf16_probs = torch.softmax(bf16_logits.float(), dim=-1)
        bf16_probs[:, ::2] = 0.0
        bf16_probs /= bf16_probs.sum(dim=-1, keepdim=True)
        bf16_tokens = torch.tensor([1, 3, 5, 7], device="cuda", dtype=torch.int32)
        bf16_active = bf16_logits.float().masked_fill(bf16_probs == 0, float("-inf"))
        bf16_ref = (
            bf16_logits.float()
            + (
                bf16_probs.gather(1, bf16_active.argmax(dim=-1, keepdim=True)).log()
                - bf16_active.amax(dim=-1, keepdim=True)
            )
        ).masked_fill(bf16_probs == 0, float("-inf"))
        vals, rks, tvals, ttoks = selected_processed_logprobs(
            bf16_logits, bf16_probs, bf16_tokens, 8
        )
        torch.testing.assert_close(
            vals, bf16_ref.gather(1, bf16_tokens.long()[:, None]).squeeze(1), atol=2e-6, rtol=1e-6
        )
        torch.testing.assert_close(
            rks,
            (bf16_ref > bf16_ref.gather(1, bf16_tokens.long()[:, None])).sum(-1, dtype=torch.int32),
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(tvals, bf16_ref.topk(8).values, atol=2e-6, rtol=1e-6)

    # Peak memory check: selecting processed logprobs for 256 rows x 131072 vocab must NOT
    # materialize a full [256, 131072] FP32 buffer (128 MiB).
    big_rows, big_vocab = 256, 131072
    big_logits = torch.randn((big_rows, big_vocab), device="cuda", dtype=torch.float32)
    big_probs = torch.softmax(big_logits, dim=-1)
    big_tokens = big_logits.argmax(dim=-1).to(torch.int32)
    big_temps = torch.full((big_rows,), 0.8, device="cuda", dtype=torch.float32)
    selected_processed_logprobs(
        big_logits[:2], big_probs[:2], big_tokens[:2], 16, temperatures=big_temps[:2]
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated()
    vals, rks, tvals, ttoks = selected_processed_logprobs(
        big_logits, big_probs, big_tokens, 16, temperatures=big_temps
    )
    torch.cuda.synchronize()
    peak_extra = torch.cuda.max_memory_allocated() - base_alloc
    full_vocab_bytes = big_rows * big_vocab * 4
    assert peak_extra < full_vocab_bytes // 2, (
        f"Expected tiled processed logprobs peak ({peak_extra / (1 << 20):.1f} MiB) "
        f"to stay well below a full-vocab FP32 buffer ({full_vocab_bytes / (1 << 20):.1f} MiB)"
    )
    assert vals.shape == (big_rows,) and tvals.shape == (big_rows, 16)


def test_greedy_processed_logprobs_skips_full_vocab_probs(monkeypatch):
    """Greedy requests with LogprobMode.PROCESSED compute logprobs without allocating
    a full-vocabulary one-hot probability matrix."""
    from tensorrt_llm._torch.pyexecutor.sampler import sampler as sampler_mod

    vocab_size = 256
    orig_greedy = sampler_mod.greedy_search_sampling_batch
    seen_return_probs: list[bool] = []

    def _spy_greedy(logits, *, return_probs=True):
        seen_return_probs.append(return_probs)
        return orig_greedy(logits, return_probs=return_probs)

    monkeypatch.setattr(sampler_mod, "greedy_search_sampling_batch", _spy_greedy)

    sampler = TorchSampler(
        TorchSampler.Args(
            max_seq_len=32,
            max_draft_len=0,
            max_num_sequences=4,
            max_beam_width=1,
            max_total_draft_tokens=0,
            disable_overlap_scheduler=True,
        )
    )
    params_list = [
        SamplingParams(temperature=0.0, logprobs=0, logprobs_mode=LogprobMode.PROCESSED),
        SamplingParams(temperature=0.0, logprobs=4, logprobs_mode=LogprobMode.PROCESSED),
    ]
    reqs = ScheduledRequests()
    reqs.context_requests_chunking = []
    reqs.context_requests_last_chunk = []
    reqs.generation_requests = [
        LlmRequest(
            request_id=slot,
            max_new_tokens=4,
            input_tokens=[],
            sampling_config=SamplingConfig(p._get_sampling_config()),
            seq_slot=slot,
            is_streaming=False,
            logprobs_mode=p.logprobs_mode,
            num_logprobs=p.logprobs or 0,
            return_log_probs=True,
        )
        for slot, p in zip((2, 0), params_list)
    ]
    for r in reqs.generation_requests:
        r.state = LlmRequestState.GENERATION_IN_PROGRESS

    logits = torch.randn((2, vocab_size), device="cuda", dtype=torch.float32)
    logits[0, 17] = 100.0
    logits[1, 0] = 100.0
    monkeypatch.setattr(sampler, "_collect_new_requests_for_setup", lambda sr: sr.all_requests())
    sampler.setup_sampler_step(reqs)
    state = sampler.sample_async(reqs, {"logits": logits}, num_context_logits_prefix_sum=[0])
    sampler.update_requests(state)

    assert seen_return_probs == [False]
    lp0 = reqs.generation_requests[0].py_result.log_probs[0][0]
    assert lp0 == {17: Logprob(logprob=0.0, rank=1)}
    lp1 = reqs.generation_requests[1].py_result.log_probs[0][0]
    assert isinstance(lp1, dict)
    assert len(lp1) == 4
    assert lp1[0] == Logprob(logprob=0.0, rank=1)
    assert all(
        tok != 0 and val.logprob == float("-inf") for tok, val in lp1.items() if val.rank > 1
    )
    assert {val.rank for val in lp1.values()} == {1, 2, 3, 4}

    # Boundary checks: k == vocab succeeds with all valid token IDs; k == vocab + 1 raises ValueError.
    small_vocab = 3
    for k, should_raise in ((small_vocab, False), (small_vocab + 1, True)):
        p = SamplingParams(temperature=0.0, logprobs=k, logprobs_mode=LogprobMode.PROCESSED)
        b_reqs = ScheduledRequests()
        b_reqs.context_requests_chunking = []
        b_reqs.context_requests_last_chunk = []
        b_req = LlmRequest(
            request_id=10 + k,
            max_new_tokens=4,
            input_tokens=[],
            sampling_config=SamplingConfig(p._get_sampling_config()),
            seq_slot=1,
            is_streaming=False,
            logprobs_mode=p.logprobs_mode,
            num_logprobs=k,
            return_log_probs=True,
        )
        b_req.state = LlmRequestState.GENERATION_IN_PROGRESS
        b_reqs.generation_requests = [b_req]
        b_logits = torch.tensor([[10.0, 1.0, 0.0]], device="cuda", dtype=torch.float32)
        sampler.setup_sampler_step(b_reqs)
        if should_raise:
            with pytest.raises(ValueError, match="vocabulary size"):
                sampler.sample_async(
                    b_reqs, {"logits": b_logits}, num_context_logits_prefix_sum=[0]
                )
        else:
            b_state = sampler.sample_async(
                b_reqs, {"logits": b_logits}, num_context_logits_prefix_sum=[0]
            )
            sampler.update_requests(b_state)
            b_lp = b_req.py_result.log_probs[0][0]
            assert isinstance(b_lp, dict)
            assert set(b_lp.keys()) == {0, 1, 2}
            assert b_lp[0] == Logprob(logprob=0.0, rank=1)
