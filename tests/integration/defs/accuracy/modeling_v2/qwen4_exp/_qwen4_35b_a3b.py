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
"""Shared harness of the Qwen4-35B-A3B accuracy tests.

The cases are in ``qwen4_35b_a3b_fp8__sm_103__default/test_accuracy.py`` and
``qwen4_35b_a3b_bf16__sm_103__default/test_accuracy.py``. Each case starts one deployment,
usually the engine of a configuration in ``examples/configs/curated``, and runs every check that
deployment can carry on that one engine: GSM8K, the acceptance length of its drafts, MMMU, and
pass keys in prompts past the QSA indexer's 2048-token budget. A failed check does not stop the
checks after it; the case reports every failed check at the end (``deferred_checks``).

GSM8K runs the short-reasoning chat-template protocol (matching ``TestQwen3_8_Flash_Next``), the
one the ``Qwen/Qwen4-35B-A3B`` rows of references/gsm8k.yaml were measured under. Every case passes
``modeling_v2="require"``: under ``"auto"`` a deployment that missed its ModelCore would run the
built-in implementation and report the built-in's numbers as the ModelCore's.
"""

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tensorrt_llm import LLM
from tensorrt_llm._torch.modeling_v2 import MODELING_V2_VALIDATE_ENV
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.conversation_params import ConversationParams
from tensorrt_llm.inputs import load_video
from tensorrt_llm.llmapi import SamplingParams
from tensorrt_llm.llmapi.llm_utils import update_llm_args_with_extra_dict

from ....conftest import get_llm_root, llm_models_root
from ...accuracy_core import GSM8K, assert_acceptance_length, compute_acceptance_length
from .._env import scoped_env_overrides

# References are keyed by this name plus the quantization the engine resolves: FP8_BLOCK_SCALES
# for the FP8 checkpoint, MIXED_PRECISION for the NVFP4 one, none for the BF16 one.
MODEL_NAME = "Qwen/Qwen4-35B-A3B"
FP8_PATH = f"{llm_models_root()}/Qwen4-35B-A3B-FP8"
BF16_PATH = f"{llm_models_root()}/Qwen4-35B-A3B"
NVFP4_PATH = f"{llm_models_root()}/nvidia-Qwen4-35B-A3B-NVFP4"

GSM8K_MAX_OUTPUT_LEN = 512
GSM8K_EVALUATOR_KWARGS = dict(
    apply_chat_template=True,
    fewshot_as_multiturn=True,
    system_prompt=(
        "Use at most three short reasoning sentences, then "
        "end with `#### NUMBER`. Do not restate the problem."
    ),
    chat_template_kwargs=dict(enable_thinking=True, reasoning_effort="xhigh"),
)

# Read only where a GPU is present, so the module collects on a CPU-only node.
_GPU = divmod(get_sm_version(), 10) if torch.cuda.is_available() else None
skip_unless_sm_103 = pytest.mark.skipif(
    _GPU != archs.SM_103, reason="Modeling V2 serves Qwen4-35B-A3B on sm_103 only"
)
skip_unless_sm_10x = pytest.mark.skipif(
    _GPU not in archs.SERVED,
    reason=f"Modeling V2 serves Qwen4-35B-A3B NVFP4 on {archs.served_names()} only",
)

# Check the step contract on the first forward; the flag has to reach every rank.
VALIDATE_ENV = {MODELING_V2_VALIDATE_ENV: "1"}

# Pass-key prompts of about 3k to 30k tokens, three key depths each.
LONG_CONTEXT_LENGTHS = (3000, 10000, 20000, 30000)

Check = Callable[..., Any]


def curated_config(name: str) -> dict:
    """``examples/configs/curated/<name>`` as a dict."""
    path = Path(get_llm_root()) / "examples" / "configs" / "curated" / name
    return yaml.safe_load(path.read_text())


def _merged(base: dict, update: dict) -> dict:
    merged = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merged(merged[key], value)
        else:
            merged[key] = value
    return merged


def curated_engine(name: str, **overrides) -> dict:
    """The ``LLM`` arguments of the curated configuration ``name``, with ``overrides`` merged in.

    A dict in ``overrides`` updates the section of that name field by field (``kv_cache_config``
    keeps the fields it does not name); any other value replaces the field.
    """
    return update_llm_args_with_extra_dict({}, _merged(curated_config(name), overrides))


@contextmanager
def launch(model_path: str, engine: dict) -> Iterator[LLM]:
    """``LLM`` of ``engine`` under ``modeling_v2="require"``.

    Every rank checks the step contract, and the engine keeps every iteration's statistics
    (``max_stats_len=-1``), which the acceptance length of GSM8K is read from.
    """
    engine = dict(engine)
    env = {**engine.pop("env_overrides", {}), **VALIDATE_ENV}
    with (
        scoped_env_overrides(env) as rank_env,
        LLM(
            model_path,
            **engine,
            enable_iter_perf_stats=True,
            max_stats_len=-1,
            modeling_v2="require",
            env_overrides=rank_env,
        ) as llm,
    ):
        yield llm


@contextmanager
def deferred_checks(case: str) -> Iterator[Check]:
    """Run one deployment's checks in order and report every failed one at the end.

    Yields ``check(name, fn, *args, **kwargs)``, which returns what ``fn`` returns, or records
    the error and returns None, so a failed check does not hide the checks after it.
    """
    failures = []

    def check(name: str, fn: Callable, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as error:  # noqa: BLE001 - reported with the others below
            print(f"[CHECK FAILED] {case}: {name}: {error}")
            failures.append(f"{name}: {type(error).__name__}: {error}")
            return None

    yield check
    if failures:
        pytest.fail(
            f"{case}: {len(failures)} check(s) failed:\n" + "\n\n".join(failures), pytrace=False
        )


def acceptance_length(check: Check, key: str, value: float, label: str) -> None:
    """Hold ``value`` to the floor under ``key`` in references/acceptance_length.yaml.

    Rejection of wrong drafts keeps the text the target model's, so a miscomputed draft path
    leaves every score in place and shows only in the acceptance length.
    """
    check(
        f"{label} acceptance length {value:.3f} against {key}",
        assert_acceptance_length,
        key,
        value,
    )


def gsm8k(check: Check, llm: LLM, label: str, acceptance_key: str | None = None) -> None:
    """GSM8K against the engine's row of references/gsm8k.yaml; with drafts, their acceptance."""
    check(
        f"{label} gsm8k",
        GSM8K(MODEL_NAME).evaluate,
        llm,
        extra_evaluator_kwargs=GSM8K_EVALUATOR_KWARGS,
        sampling_params=SamplingParams(max_tokens=GSM8K_MAX_OUTPUT_LEN),
    )
    if acceptance_key is None:
        return
    value = check(f"{label} gsm8k acceptance length", compute_acceptance_length, llm)
    if value is not None:
        print(f"[AL] {label} gsm8k acceptance_length = {value:.3f}")
        acceptance_length(check, acceptance_key, value, f"{label} gsm8k")


# The Sora "Tokyo walk" clip the repository's video tests use: a woman walking down a neon-lit
# Tokyo street at night. Four frames (two temporal patches) keep the request at about 4k tokens.
_VIDEO = "multimodals/test_data/OAI-sora-tokyo-walk.mp4"
_VIDEO_FRAMES = 4
_VIDEO_QUESTION = "Describe what you see in the video in one sentence."
_VIDEO_PERSON = re.compile(r"\b(woman|women|lady|ladies|person|girls?|she)\b")
_VIDEO_SCENE = re.compile(r"\b(street|city|cities|tokyo|neon|night|urban|sidewalk)")


def _nvfp4_accuracy_helpers():
    """Imported lazily so CPU-only collection does not trigger `get_sm_version()` at import."""
    from .qwen3_8_flash_next_nvfp4__sm_10x__default import test_accuracy as _nvfp4

    return _nvfp4


def mmmu(check: Check, llm: LLM, label: str) -> None:
    """MMMU, thinking off, against the engine's row of references/mmmu.yaml: the vision tower."""
    check(f"{label} mmmu", _nvfp4_accuracy_helpers()._mmmu, llm, MODEL_NAME)


def _assert_video_is_described(llm: LLM) -> None:
    """A video request, as the LLM API sends one, answered greedily with thinking off.

    The frames are decoded by the loader `trtllm-serve` uses and passed with their count, so the
    processor keeps them as decoded. The answer must name a person and the street scene.
    """
    path = Path(llm_models_root()) / _VIDEO
    assert path.is_file(), f"the video fixture is missing: {path}"
    request = _nvfp4_accuracy_helpers()._media_request(
        llm.tokenizer,
        getattr(llm.input_processor, "processor"),
        _VIDEO_QUESTION,
        [("video", load_video(str(path), num_frames=_VIDEO_FRAMES))],
    )
    request["mm_processor_kwargs"] = {"num_frames": _VIDEO_FRAMES}
    greedy = SamplingParams(max_tokens=96, temperature=0)
    output = llm.generate([request], greedy, use_tqdm=False)[0]
    answer = output.outputs[0].text.lower()
    print(f"[VIDEO] {len(output.prompt_token_ids)} prompt tokens: {answer!r}")
    assert _VIDEO_PERSON.search(answer) and _VIDEO_SCENE.search(answer), (
        f"the answer names no person or no street scene: {answer!r}"
    )


def video(check: Check, llm: LLM, label: str) -> None:
    """One video request on the loaded engine: the vision tower on video frames."""
    check(f"{label} video", _assert_video_is_described, llm)


def passkey_prompts(tokenizer, lengths):
    return _nvfp4_accuracy_helpers()._passkey_prompts(tokenizer, lengths)


def passkey_max_tokens() -> int:
    return _nvfp4_accuracy_helpers()._PASSKEY_MAX_TOKENS


def _passkey_acceptance(llm: LLM, prompts: list[tuple[str, str]], label: str) -> float:
    """Pass-key retrieval on ``llm`` and the requests' mean acceptance length.

    Every key must be stated back (including the duplicate copy of the middle prompt) without
    leaking another prompt's key into that slot. When every request runs together in one
    non-chunked batch without prefix reuse, the two copies must also produce bitwise-identical
    tokens.
    """
    nvfp4 = _nvfp4_accuracy_helpers()
    max_tokens = nvfp4._PASSKEY_MAX_TOKENS
    mid = len(prompts) // 2
    expected = list(prompts) + [prompts[mid]]
    texts = [prompt for prompt, _ in expected]
    outputs = llm.generate(
        texts,
        SamplingParams(max_tokens=max_tokens, temperature=0, return_perf_metrics=True),
        use_tqdm=False,
    )
    missed = [
        key
        for (_, key), output in zip(expected, outputs)
        if key not in output.outputs[0].text[:max_tokens]
    ]
    assert not missed, (
        f"{label}: pass keys not stated back: {missed} of {[key for _, key in expected]}"
    )
    all_keys = {key for _, key in prompts}
    leaked = [
        (idx, key, sorted(found))
        for idx, ((_, key), output) in enumerate(zip(expected, outputs))
        if (
            found := {
                other for other in all_keys if other != key and other in output.outputs[0].text
            }
        )
    ]
    assert not leaked, f"{label}: pass key from another slot leaked into output: {leaked}"
    # Requests split across batches or steps (past max_batch_size, past max_num_tokens, or under
    # chunked prefill), or reusing target KV blocks with an unpaired MTP draft KV cache
    # (enable_block_reuse), execute at different step row counts, targets, or draft acceptance
    # splits, where small BF16 numerical differences can produce different greedy tokens.
    max_batch_size = llm.args.max_batch_size or len(texts)
    max_num_tokens = getattr(llm.args, "max_num_tokens", None)
    prompt_tokens = [getattr(output, "prompt_token_ids", None) for output in outputs]
    fits_token_budget = (
        max_num_tokens is None
        or any(ids is None for ids in prompt_tokens)
        or sum(len(ids) for ids in prompt_tokens) <= max_num_tokens
    )
    chunked = bool(getattr(llm.args, "enable_chunked_prefill", False))
    block_reuse = bool(
        getattr(getattr(llm.args, "kv_cache_config", None), "enable_block_reuse", False)
    )
    if len(texts) <= max_batch_size and fits_token_budget and not chunked and not block_reuse:
        twins = outputs[mid], outputs[-1]
        assert twins[0].outputs[0].token_ids == twins[1].outputs[0].token_ids, (
            f"{label}: the same prompt in two slots gave different tokens"
        )
    draft_len = llm.args.speculative_config.max_draft_len
    acceptance_length = nvfp4._acceptance_length_from_requests(outputs, draft_len)
    print(f"[AL] {label} acceptance_length = {acceptance_length:.3f}")
    return acceptance_length


def passkeys(check: Check, llm: LLM, label: str, acceptance_key: str) -> None:
    """Pass keys over ``LONG_CONTEXT_LENGTHS``, and the acceptance length of the answers.

    The prompts are past the QSA indexer's budget, so the decode steps of the model and of its
    draft layer take the sparse attention path, which GSM8K never leaves. Every key must be
    stated back without cross-slot key leakage, and, when all requests run together in one
    non-chunked batch without prefix reuse, the same prompt in two slots must give
    bitwise-identical tokens.
    """
    prompts = passkey_prompts(llm.tokenizer, LONG_CONTEXT_LENGTHS)
    value = check(f"{label} pass keys", _passkey_acceptance, llm, prompts, f"{label} pass keys")
    if value is not None:
        acceptance_length(check, acceptance_key, value, f"{label} pass keys")


def assert_resend_reuses_conversation(llm: LLM, conversation_id: str) -> None:
    """Send a ~6k-token pass-key prompt twice in one conversation and verify block reuse."""
    max_tokens = passkey_max_tokens()
    prompt, key = passkey_prompts(llm.tokenizer, (6000,))[1]
    params = SamplingParams(max_tokens=max_tokens, temperature=0, return_perf_metrics=True)
    conversation = ConversationParams(conversation_id=conversation_id)
    turns = [
        llm.generate([prompt], params, conversation_params=conversation, use_tqdm=False)[0]
        for _ in range(2)
    ]
    texts = [turn.outputs[0].text for turn in turns]
    assert all(key in text[:max_tokens] for text in texts), (key, texts)
    reused = turns[1].outputs[0].request_perf_metrics.kv_cache_metrics.num_reused_blocks
    assert reused > 0, "the second turn reused no KV block of the first"


def stochastic_passkey(
    check: Check, llm: LLM, label: str, *, include_temperature_only: bool = False
) -> None:
    """Verify non-greedy sampling (top-k/top-p, plus optional temperature-only) on the loaded engine."""
    max_tokens = passkey_max_tokens()
    prompt, key = passkey_prompts(llm.tokenizer, (3000,))[1]
    modes = [
        (
            "top-k/top-p",
            SamplingParams(max_tokens=max_tokens, temperature=0.3, top_k=20, top_p=0.95, seed=42),
        )
    ]
    if include_temperature_only:
        modes.append(
            ("temperature-only", SamplingParams(max_tokens=max_tokens, temperature=0.3, seed=42))
        )

    def _run(params: SamplingParams) -> None:
        text = llm.generate([prompt], params, use_tqdm=False)[0].outputs[0].text
        assert key in text[:max_tokens], f"{label}: key {key!r} missing from {text[:max_tokens]!r}"

    for mode_name, params in modes:
        check(f"{label} stochastic passkey ({mode_name})", _run, params)
