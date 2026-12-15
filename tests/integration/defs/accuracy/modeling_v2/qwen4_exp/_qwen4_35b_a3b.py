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

GSM8K runs the harness's default protocol (few-shot, no chat template), the one the
``Qwen/Qwen4-35B-A3B`` rows of references/gsm8k.yaml were measured under. Every case passes
``modeling_v2="require"``: under ``"auto"`` a deployment that missed its ModelCore would run the
built-in implementation and report the built-in's numbers as the ModelCore's.
"""

import copy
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
from tensorrt_llm.inputs import load_video
from tensorrt_llm.llmapi import SamplingParams
from tensorrt_llm.llmapi.llm_utils import update_llm_args_with_extra_dict

from ....conftest import get_llm_root, llm_models_root
from ...accuracy_core import GSM8K, assert_acceptance_length, compute_acceptance_length
from .._env import scoped_env_overrides

# References are keyed by this name plus the quantization the engine resolves: FP8_BLOCK_SCALES
# for the FP8 checkpoint, none for the BF16 one.
MODEL_NAME = "Qwen/Qwen4-35B-A3B"
FP8_PATH = f"{llm_models_root()}/Qwen4-35B-A3B-FP8"
BF16_PATH = f"{llm_models_root()}/Qwen4-35B-A3B"

# Read only where a GPU is present, so the module collects on a CPU-only node.
_GPU = divmod(get_sm_version(), 10) if torch.cuda.is_available() else None
skip_unless_sm_103 = pytest.mark.skipif(
    _GPU != archs.SM_103, reason="Modeling V2 serves Qwen4-35B-A3B on sm_103 only"
)

# Check the step contract on the first forward; the flag has to reach every rank.
VALIDATE_ENV = {MODELING_V2_VALIDATE_ENV: "1"}

# Pass-key prompts of about 3k to 30k tokens, three key depths each.
LONG_CONTEXT_LENGTHS = (3000, 10000, 20000, 30000)

Check = Callable[..., Any]


_SERVING_PROFILES: dict[str, dict] = {
    "qwen4-35b-a3b-bf16.yaml": {
        "trust_remote_code": True,
        "max_batch_size": 16,
        "max_num_tokens": 32768,
        "encoder_max_batch_size": 8,
        "encoder_max_num_tokens": 65536,
        "cuda_graph_config": {"enable_padding": True, "max_batch_size": 16},
        "kv_cache_config": {"free_gpu_memory_fraction": 0.5},
        "speculative_config": {"decoding_type": "MTP", "max_draft_len": 3},
    },
    "qwen4-35b-a3b-fp8.yaml": {
        "trust_remote_code": True,
        "max_batch_size": 16,
        "enable_chunked_prefill": True,
        "encoder_max_batch_size": 8,
        "encoder_max_num_tokens": 65536,
        "cuda_graph_config": {"enable_padding": True, "max_batch_size": 16},
        "kv_cache_config": {
            "free_gpu_memory_fraction": 0.5,
            "enable_block_reuse": True,
            "mamba_state_config": {"periodic_snapshot_interval": 256},
        },
        "speculative_config": {"decoding_type": "MTP", "max_draft_len": 3},
    },
    "qwen4-35b-a3b-fp8-tp4-low-latency.yaml": {
        "trust_remote_code": True,
        "tensor_parallel_size": 4,
        "moe_tensor_parallel_size": 4,
        "moe_expert_parallel_size": 1,
        "max_batch_size": 4,
        "enable_chunked_prefill": True,
        "encoder_max_batch_size": 8,
        "encoder_max_num_tokens": 65536,
        "cuda_graph_config": {"enable_padding": True, "max_batch_size": 4},
        "kv_cache_config": {
            "free_gpu_memory_fraction": 0.5,
            "enable_block_reuse": True,
            "mamba_state_config": {"periodic_snapshot_interval": 256},
        },
        "speculative_config": {"decoding_type": "MTP", "max_draft_len": 3},
    },
    "qwen4-35b-a3b-fp8-high-throughput.yaml": {
        "trust_remote_code": True,
        "max_batch_size": 160,
        "max_seq_len": 262144,
        "enable_chunked_prefill": True,
        "cuda_graph_config": {"enable_padding": True, "max_batch_size": 160},
        "kv_cache_config": {
            "dtype": "nvfp4",
            "free_gpu_memory_fraction": 0.85,
            "host_cache_size": 137438953472,
            "avg_seq_len": 65536,
            "mamba_ssm_cache_dtype": "bfloat16",
            "enable_block_reuse": True,
            "block_reuse_config": {"policy": "per_conversation", "max_num_turns": 3},
            "mamba_state_config": {"additional_snapshot_offsets_from_end": [2]},
        },
        "speculative_config": {"decoding_type": "MTP", "max_draft_len": 3},
        "sparse_attention_config": {"algorithm": "qsa", "index_share_for_mtp_iteration": True},
        "prefill_cuda_graph_backend": "breakable",
        "prefill_capture_num_tokens": [128, 256, 512, 1024, 2048, 4096, 8192],
    },
}


def curated_config(name: str) -> dict:
    """``examples/configs/curated/<name>`` as a dict, or the inline GB300 profile when absent."""
    path = Path(get_llm_root()) / "examples" / "configs" / "curated" / name
    if path.is_file():
        return yaml.safe_load(path.read_text())
    return copy.deepcopy(_SERVING_PROFILES[name])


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
    check(f"{label} gsm8k", GSM8K(MODEL_NAME).evaluate, llm)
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

    Every key must be stated back. The middle prompt is sent twice; when every request fits
    one batch, the two copies must give the same tokens, which fails if a request's selection
    leaks into another slot.
    """
    nvfp4 = _nvfp4_accuracy_helpers()
    max_tokens = nvfp4._PASSKEY_MAX_TOKENS
    texts = [prompt for prompt, _ in prompts] + [prompts[len(prompts) // 2][0]]
    outputs = llm.generate(
        texts,
        SamplingParams(max_tokens=max_tokens, temperature=0, return_perf_metrics=True),
        use_tqdm=False,
    )
    missed = [
        key
        for (_, key), output in zip(prompts, outputs)
        if key not in output.outputs[0].text[:max_tokens]
    ]
    assert not missed, (
        f"{label}: pass keys not stated back: {missed} of {[key for _, key in prompts]}"
    )
    # Requests past max_batch_size run in later batches, at other step row counts and kernels.
    if len(texts) <= (llm.args.max_batch_size or len(texts)):
        twins = outputs[len(prompts) // 2], outputs[-1]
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
    stated back, and, when all the requests fit one batch, the same prompt in two slots must give
    the same tokens.
    """
    prompts = passkey_prompts(llm.tokenizer, LONG_CONTEXT_LENGTHS)
    value = check(f"{label} pass keys", _passkey_acceptance, llm, prompts, f"{label} pass keys")
    if value is not None:
        acceptance_length(check, acceptance_key, value, f"{label} pass keys")
