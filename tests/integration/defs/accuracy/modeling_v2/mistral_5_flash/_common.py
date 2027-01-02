# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared accuracy harness for Mistral 5 Flash ModelingV2 targets.

Every test runs with ``modeling_v2="require"`` and ``checkpoint_format="mistral"`` so a
configuration that misses the target fails loudly instead of falling back.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm._torch.modeling_v2 import MODELING_V2_VALIDATE_ENV
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig, MTPDecodingConfig
from tensorrt_llm.llmapi.llm_args import MambaStateConfig

from ....conftest import llm_models_root
from ...accuracy_core import (
    GSM8K,
    MMMU,
    LlmapiAccuracyTestHarness,
    acceptance_length_from_iteration_stats,
    assert_acceptance_length,
)
from .._env import scoped_env_overrides
from .._extra_checks import sparse_topk_exceeded
from . import llguidance_panel, multimodal

#: Supported Blackwell/Rubin SM architectures for ``mxfp4__sm_10x__default`` (SM103 uses dedicated TEP/DEP targets).
SUPPORTED_SMS = (100, 107)
skip_not_sm10x = pytest.mark.skipif(
    get_sm_version() not in SUPPORTED_SMS,
    reason=f"mistral_5_flash mxfp4__sm_10x__default target requires SM {SUPPORTED_SMS}",
)

#: Top-k budget of Mistral 5 Flash's 8-head FP8 DSA lightning indexer.
INDEX_TOPK = 2048
#: Default MTP draft depth for Mistral 5 Flash speculative decoding checks.
MTP_DRAFT_LEN = 3
#: Periodic GDP recurrent-state snapshot interval when KV block reuse is enabled.
DEFAULT_MAMBA_SNAPSHOT_INTERVAL = 1024
#: Profiles for unified single-load deployment accuracy checks.
PROFILES = ("quick", "full")
#: Reasoning parser used for Tekken v15 [THINK] blocks.
REASONING_PARSER = "mistral_large_4"
#: Output token budget for MMMU reasoning-enabled evaluations.
MMMU_OUTPUT_LEN = 8192

_EIGHT_RANKS = pytest.mark.skip_less_mpi_world_size(8)

#: Certified 32K serving bounds (unchunked context up to 32768 tokens).
_BOUNDS_32K = dict(
    max_batch_size=16,
    max_num_tokens=32768,
    max_seq_len=32768,
    enable_chunked_prefill=False,
    cuda_graph_config=CudaGraphConfig(max_batch_size=16, enable_padding=True),
)
#: Long-context chunked-prefill envelope for >32K prompts.
_BOUNDS_LONG = dict(
    _BOUNDS_32K,
    max_seq_len=131072,
    enable_chunked_prefill=True,
)
_KV_DEFAULT = KvCacheConfig(enable_block_reuse=False, free_gpu_memory_fraction=0.85)

_BOOT_PROMPTS = (
    "Answer with the city name only. The capital of France is",
    "In one concise sentence, photosynthesis is",
)
_MTP_PROMPTS = (
    "Explain step by step how to solve 3x + 7 = 28.",
    "Write a short Python function that checks whether a string is a palindrome.",
    "List the first fifteen prime numbers and explain why 2 is the only even prime.",
    "Compute 144 / 12 + 7 * 9 and show every arithmetic step.",
)
_PASSKEY_FILLER = (
    "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
)
_PASSKEY_DEPTHS = ((0.2, "71432"), (0.5, "58219"), (0.8, "30476"))


@dataclass(frozen=True)
class _RequestLength:
    prompt: int
    total: int


class _SparseCheckResultAdapter:
    """Minimal ``_e2e.CaseResult`` adapter for running ``_extra_checks.sparse_topk_exceeded``."""

    def __init__(self, lengths: list[_RequestLength], index_topk: int = INDEX_TOPK) -> None:
        self.options = {"sparse_attention_config": {"index_topk": index_topk}}
        self._lengths = lengths

    def model_config(self) -> dict[str, Any]:
        return {"index_topk": self.options["sparse_attention_config"]["index_topk"]}

    def lengths(self) -> list[_RequestLength]:
        return list(self._lengths)


def assert_sparse_topk_exceeded(
    request_outputs: list[Any],
    *,
    index_topk: int = INDEX_TOPK,
) -> str:
    """Verify via shared ``_extra_checks.sparse_topk_exceeded`` that sparse selection ran."""
    recorded: list[_RequestLength] = []
    for req in request_outputs:
        prompt_len = len(getattr(req, "prompt_token_ids", []) or [])
        gen_len = 0
        outputs = getattr(req, "outputs", None) or []
        if outputs:
            gen_len = len(getattr(outputs[0], "token_ids", []) or [])
        recorded.append(_RequestLength(prompt=prompt_len, total=prompt_len + gen_len))
    return sparse_topk_exceeded(_SparseCheckResultAdapter(recorded, index_topk=index_topk))


def pytest_generate_tests(metafunc):
    """Parametrize each test across the target's declared parallel deployments."""
    if "deployment" not in metafunc.fixturenames:
        return
    deployments = metafunc.cls.deployments_for(metafunc.function.__name__)
    metafunc.parametrize(
        "deployment",
        [
            pytest.param(name, marks=_EIGHT_RANKS) if name.split("_")[0].endswith("8") else name
            for name in deployments
        ],
    )


@contextlib.contextmanager
def _collect_spec_stats(llm: LLM, path: Path):
    """Stream iteration stats to ``path`` and collect ``specDecodingStats`` records."""
    stop = threading.Event()
    errors: list[str] = []
    spec_stats: list[dict[str, Any]] = []
    llm.get_stats(timeout=0.1)

    def _drain(stream) -> None:
        for item in llm.get_stats(timeout=0.1):
            row = json.loads(item) if isinstance(item, str) else item
            stream.write(json.dumps(row) + "\n")
            if row.get("specDecodingStats"):
                spec_stats.append({"specDecodingStats": row["specDecodingStats"]})
        stream.flush()

    def _worker() -> None:
        try:
            with path.open("w") as stream:
                while not stop.is_set():
                    _drain(stream)
                    stop.wait(0.2)
                _drain(stream)
        except Exception as exc:  # pragma: no cover - background reader diagnostics
            errors.append(str(exc))

    thread = threading.Thread(target=_worker, name="m5f-iter-stats", daemon=True)
    thread.start()
    try:
        yield errors, spec_stats
    finally:
        stop.set()
        thread.join(timeout=15)
        assert not thread.is_alive(), "Iteration stats reader thread did not terminate"


class _Mistral5FlashTarget(LlmapiAccuracyTestHarness):
    """Base accuracy gate for Mistral 5 Flash MXFP4 targets."""

    MODEL_NAME = "mistralai/NemoChonk-Flash-422B-A24B-Preview"
    MODEL_NAME_24SHOT = "mistralai/NemoChonk-Flash-422B-A24B-Preview-gsm8k-24shot"
    DEFAULT_MODEL_SUBDIR = "NemoChonk-Flash-422B-A24B-Preview"
    KV = _KV_DEFAULT
    PASSKEY_TOKENS = 8192

    LAYOUTS: dict[str, dict[str, Any]] = {
        "tp4": dict(
            tensor_parallel_size=4,
            moe_tensor_parallel_size=4,
            moe_expert_parallel_size=1,
            enable_attention_dp=False,
        ),
        "tep4": dict(
            tensor_parallel_size=4,
            moe_expert_parallel_size=4,
            enable_attention_dp=False,
        ),
        "dep4": dict(
            tensor_parallel_size=4,
            moe_expert_parallel_size=4,
            enable_attention_dp=True,
        ),
        "tp8": dict(
            tensor_parallel_size=8,
            moe_tensor_parallel_size=8,
            moe_expert_parallel_size=1,
            enable_attention_dp=False,
        ),
        "tep8": dict(
            tensor_parallel_size=8,
            moe_expert_parallel_size=8,
            enable_attention_dp=False,
        ),
        "dep8": dict(
            tensor_parallel_size=8,
            moe_expert_parallel_size=8,
            enable_attention_dp=True,
        ),
    }
    DEPLOYMENTS: dict[str, tuple[str, ...]] = {}

    class GSM8K24Shot(GSM8K):
        MAX_INPUT_LEN = 8192

    @classmethod
    def model_path(cls) -> str:
        override = os.environ.get("MISTRAL_5_FLASH_CHECKPOINT_DIR")
        if override:
            return override
        return f"{llm_models_root()}/{cls.DEFAULT_MODEL_SUBDIR}"

    @classmethod
    def deployments_for(cls, test_name: str) -> tuple[str, ...]:
        if test_name in cls.DEPLOYMENTS:
            return cls.DEPLOYMENTS[test_name]
        return ("tep8",)

    @classmethod
    def serving(cls, deployment: str) -> tuple[dict[str, Any], dict[str, Any]]:
        base, _, suffix = deployment.partition("_")
        if base not in cls.LAYOUTS:
            raise ValueError(
                f"Unknown deployment {deployment!r}; expected one of {sorted(cls.LAYOUTS)}"
            )
        bounds = _BOUNDS_LONG if suffix == "long" else _BOUNDS_32K
        return dict(cls.LAYOUTS[base]), dict(bounds)

    def _open_llm(
        self,
        deployment: str,
        *,
        speculative_config: Any = None,
        enable_block_reuse: bool = False,
        mamba_periodic_snapshot_interval: int | None = DEFAULT_MAMBA_SNAPSHOT_INTERVAL,
        enable_iter_perf_stats: bool = False,
        guided_decoding_backend: str | None = None,
        reasoning_parser: str | None = None,
    ):
        layout, bounds = self.serving(deployment)
        model_path = self.model_path()
        if not Path(model_path).is_dir():
            pytest.skip(f"Mistral 5 Flash checkpoint directory unavailable: {model_path}")
        kv_updates: dict[str, Any] = {"enable_block_reuse": enable_block_reuse}
        if enable_block_reuse and mamba_periodic_snapshot_interval:
            kv_updates["mamba_state_config"] = MambaStateConfig(
                periodic_snapshot_interval=mamba_periodic_snapshot_interval
            )
        kv_cfg = KvCacheConfig(**{**self.KV.model_dump(exclude_unset=True), **kv_updates})
        extra: dict[str, Any] = {}
        if speculative_config is not None:
            extra["speculative_config"] = speculative_config
        if guided_decoding_backend is not None:
            extra["guided_decoding_backend"] = guided_decoding_backend
        if reasoning_parser is not None:
            extra["reasoning_parser"] = reasoning_parser
        overrides = {MODELING_V2_VALIDATE_ENV: "1"}

        @contextlib.contextmanager
        def _cm():
            with (
                scoped_env_overrides(overrides) as rank_env,
                LLM(
                    model_path,
                    checkpoint_format="mistral",
                    kv_cache_config=kv_cfg,
                    modeling_v2="require",
                    enable_iter_perf_stats=enable_iter_perf_stats,
                    env_overrides=rank_env,
                    **layout,
                    **bounds,
                    **extra,
                ) as llm,
            ):
                yield llm

        return _cm()

    @staticmethod
    def _run_boot_smoke(llm: LLM) -> None:
        params = SamplingParams(temperature=0.0, top_k=1, max_tokens=32)
        outputs = llm.generate(list(_BOOT_PROMPTS), params)
        assert len(outputs) == len(_BOOT_PROMPTS)
        for out in outputs:
            assert out.outputs[0].text.strip(), "Empty generation from boot smoke prompt"
        assert "paris" in outputs[0].outputs[0].text.lower()

    def _run_gsm8k(
        self,
        llm: LLM,
        *,
        num_fewshot: int = 5,
        reasoning_effort: str = "low",
        require_sparse_topk: bool = False,
    ) -> None:
        model_key = self.MODEL_NAME_24SHOT if num_fewshot >= 24 else self.MODEL_NAME
        task = self.GSM8K24Shot(model_key) if num_fewshot >= 24 else GSM8K(model_key)
        eval_kwargs: dict[str, Any] = dict(
            num_fewshot=num_fewshot,
            apply_chat_template=True,
            reasoning_parser=REASONING_PARSER,
            chat_template_kwargs={"reasoning_effort": reasoning_effort},
        )
        if require_sparse_topk:
            sample_prompt = "Question: A store sells 12 apples per box.\nAnswer: 12.\n" * (
                num_fewshot * 6
            )
            probe_out = llm.generate([sample_prompt], SamplingParams(temperature=0.0, max_tokens=8))
            assert_sparse_topk_exceeded(probe_out, index_topk=INDEX_TOPK)
        task.evaluate(llm, extra_evaluator_kwargs=eval_kwargs)

    def _run_mmmu(
        self,
        llm: LLM,
        deployment: str,
        mm_root: Path,
        *,
        reasoning_effort: str = "low",
        run_panel: bool = True,
        extra_acc_spec: str | None = None,
    ) -> dict[str, Any] | None:
        _, bounds = self.serving(deployment)
        mm_root.mkdir(parents=True, exist_ok=True)
        panel: dict[str, Any] | None = None
        if run_panel:
            panel = multimodal.evaluate_panel(llm, mm_root, reasoning_effort=reasoning_effort)
            assert not panel["failures"], f"Multimodal panel failures: {panel['failures']}"
        budget = bounds["max_seq_len"] - MMMU_OUTPUT_LEN
        MMMU(self.MODEL_NAME).evaluate(
            llm,
            extra_acc_spec=extra_acc_spec,
            extra_evaluator_kwargs=multimodal.mmmu_evaluator_kwargs(
                reasoning_parser=REASONING_PARSER,
                reasoning_effort=reasoning_effort,
                output_dir=mm_root / "mmmu",
            ),
            sampling_params=SamplingParams(
                max_tokens=MMMU_OUTPUT_LEN,
                truncate_prompt_tokens=budget,
            ),
        )
        return panel

    def _run_long_context_passkey(self, llm: LLM, deployment: str) -> str:
        _, bounds = self.serving(deployment)
        params = SamplingParams(max_tokens=16, temperature=0.0, top_k=1)
        recorded_outputs = []
        unit = max(1.0, len(llm.tokenizer.encode(_PASSKEY_FILLER * 10)) / 10.0)
        target_tokens = self.PASSKEY_TOKENS
        if (
            bounds.get("enable_chunked_prefill")
            and bounds["max_seq_len"] > bounds["max_num_tokens"]
        ):
            target_tokens = max(
                target_tokens,
                min(
                    bounds["max_num_tokens"] + 4096, bounds["max_seq_len"] - params.max_tokens - 512
                ),
            )
        reps = max(int(target_tokens / unit), int((INDEX_TOPK + 1024) / unit))
        for depth, key in _PASSKEY_DEPTHS:
            before = int(reps * depth)
            prompt = (
                "There is an important piece of information hidden inside a lot of "
                "irrelevant text. Find it and memorize it. I will quiz you about it.\n\n"
                + _PASSKEY_FILLER * before
                + f"\nThe pass key is {key}. Remember it. {key} is the pass key.\n"
                + _PASSKEY_FILLER * (reps - before)
                + "\nWhat is the pass key? The pass key is"
            )
            prompt_tokens = len(llm.tokenizer.encode(prompt))
            assert INDEX_TOPK < prompt_tokens <= bounds["max_seq_len"] - params.max_tokens, (
                f"Prompt length {prompt_tokens} must fall in ({INDEX_TOPK}, "
                f"{bounds['max_seq_len'] - params.max_tokens}]"
            )
            out = llm.generate([prompt], params)[0]
            recorded_outputs.append(out)
            answer = out.outputs[0].text
            assert key in answer, (
                f"Passkey {key!r} missed at depth={depth} ({prompt_tokens} tokens): {answer!r}"
            )
        evidence = assert_sparse_topk_exceeded(recorded_outputs, index_topk=INDEX_TOPK)
        print(f"sparse_topk_exceeded evidence ({deployment}): {evidence}", flush=True)
        return evidence

    def _test_boot_smoke(self, deployment: str) -> None:
        """Boot the target under ``modeling_v2='require'`` and verify coherent greedy output."""
        with self._open_llm(deployment) as llm:
            self._run_boot_smoke(llm)

    @staticmethod
    def _render_chat_prompts(llm: LLM, prompts: tuple[str, ...]) -> list[Any]:
        """Render prompts via Tekken v15 chat format so instruct weights never emit immediate EOS."""
        mistral_tok = getattr(llm.tokenizer, "mistral", None)
        if mistral_tok is None:
            return list(prompts)
        from mistral_common.protocol.instruct.request import ChatCompletionRequest

        rendered = []
        for message in prompts:
            req = ChatCompletionRequest.from_openai(
                messages=[{"role": "user", "content": message}],
                reasoning_effort="low",
            )
            rendered.append({"prompt_token_ids": mistral_tok.encode_chat_completion(req).tokens})
        return rendered

    def _test_mtp_acceptance_smoke(self, deployment: str, tmp_path: Path) -> None:
        """Run MTP speculative decoding and verify non-degenerate acceptance (> 1.0)."""
        spec_cfg = MTPDecodingConfig(max_draft_len=MTP_DRAFT_LEN)
        params = SamplingParams(temperature=0.0, max_tokens=128)
        stats_path = tmp_path / f"mtp-{deployment}-iterations.jsonl"
        with self._open_llm(
            deployment,
            speculative_config=spec_cfg,
            enable_iter_perf_stats=True,
        ) as llm:
            assert llm.args.speculative_config is not None
            prompts = self._render_chat_prompts(llm, _MTP_PROMPTS)
            with _collect_spec_stats(llm, stats_path) as (errors, spec_stats):
                outputs = llm.generate(prompts, params)
                for out in outputs:
                    assert out.outputs[0].text.strip(), "Empty output under MTP decoding"
            assert not errors, f"MTP stats reader errors: {errors}"
            assert spec_stats, "No specDecodingStats recorded during MTP smoke workload"
            al = acceptance_length_from_iteration_stats(spec_stats)
            assert al > 1.0, f"MTP acceptance length {al:.3f} <= 1.0 (every draft rejected)"

    def _test_gsm8k(
        self,
        deployment: str,
        *,
        num_fewshot: int = 5,
        reasoning_effort: str = "low",
        require_sparse_topk: bool = False,
    ) -> None:
        """Evaluate GSM8K using Tekken v15 chat template and optional reasoning parser."""
        with self._open_llm(deployment) as llm:
            self._run_gsm8k(
                llm,
                num_fewshot=num_fewshot,
                reasoning_effort=reasoning_effort,
                require_sparse_topk=require_sparse_topk,
            )

    def _test_mmmu(
        self,
        deployment: str,
        tmp_path: Path,
        *,
        reasoning_effort: str = "low",
        run_panel: bool = True,
    ) -> None:
        """Run native image functional panel and MMMU multimodal accuracy benchmark."""
        mm_root = tmp_path / f"mmmu-{deployment}"
        with self._open_llm(
            deployment,
            enable_block_reuse=True,
            mamba_periodic_snapshot_interval=DEFAULT_MAMBA_SNAPSHOT_INTERVAL,
            guided_decoding_backend="xgrammar",
        ) as llm:
            self._run_mmmu(
                llm,
                deployment,
                mm_root,
                reasoning_effort=reasoning_effort,
                run_panel=run_panel,
            )

    def _test_long_context_passkey(self, deployment: str) -> None:
        """Verify long-context (>2048 tokens) needle retrieval and ``sparse_topk_exceeded``."""
        with self._open_llm(deployment) as llm:
            self._run_long_context_passkey(llm, deployment)

    def _test_accuracy(
        self,
        deployment: str,
        profile: str,
        tmp_path: Path,
        *,
        use_mtp: bool = True,
        reasoning_effort: str = "low",
    ) -> None:
        """Boot one engine per deployment and run boot, passkey, MTP+GSM8K, and MMMU checks."""
        if profile not in PROFILES:
            raise ValueError(f"Unknown profile {profile!r}; expected one of {PROFILES}")
        root = Path(os.environ.get("TRTLLM_ACCURACY_OUTPUT_DIR", tmp_path)) / (
            f"{deployment}-{profile}"
        )
        root.mkdir(parents=True, exist_ok=True)
        spec_cfg = MTPDecodingConfig(max_draft_len=MTP_DRAFT_LEN) if use_mtp else None
        summary: dict[str, Any] = {"deployment": deployment, "profile": profile, "use_mtp": use_mtp}
        with self._open_llm(
            deployment,
            speculative_config=spec_cfg,
            enable_block_reuse=True,
            mamba_periodic_snapshot_interval=DEFAULT_MAMBA_SNAPSHOT_INTERVAL,
            enable_iter_perf_stats=use_mtp,
            guided_decoding_backend="xgrammar",
        ) as llm:
            self._run_boot_smoke(llm)
            summary["sparse_topk_evidence"] = self._run_long_context_passkey(llm, deployment)
            if use_mtp:
                stats_path = root / "gsm8k-mtp-iterations.jsonl"
                with _collect_spec_stats(llm, stats_path) as (errors, spec_stats):
                    self._run_gsm8k(llm, num_fewshot=5, reasoning_effort=reasoning_effort)
                assert not errors, f"MTP stats reader errors: {errors}"
                assert spec_stats, "No specDecodingStats recorded during GSM8K MTP evaluation"
                al = acceptance_length_from_iteration_stats(spec_stats)
                summary["mtp_acceptance_length"] = al
                assert al > 1.0, f"MTP acceptance length {al:.3f} <= 1.0 (every draft rejected)"
                assert_acceptance_length(
                    f"ModelingV2Mistral5FlashMxfp4::{deployment.removesuffix('_long')}::mtp3",
                    al,
                )
            else:
                self._run_gsm8k(llm, num_fewshot=5, reasoning_effort=reasoning_effort)

            summary["multimodal_panel"] = self._run_mmmu(
                llm,
                deployment,
                root / "multimodal",
                reasoning_effort=reasoning_effort,
                run_panel=True,
                extra_acc_spec=f"native-mm-{profile}",
            )
            if profile == "full":
                self._run_gsm8k(
                    llm,
                    num_fewshot=24,
                    reasoning_effort=reasoning_effort,
                    require_sparse_topk=True,
                )
        (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    def _test_llguidance(self, deployment: str, tmp_path: Path) -> None:
        """Run JSON-schema and tool-calling checks under ``guided_decoding_backend='llguidance'``."""
        out = Path(os.environ.get("TRTLLM_ACCURACY_OUTPUT_DIR", tmp_path)) / (
            f"llguidance-{deployment}"
        )
        with self._open_llm(
            deployment,
            enable_block_reuse=True,
            mamba_periodic_snapshot_interval=DEFAULT_MAMBA_SNAPSHOT_INTERVAL,
            guided_decoding_backend="llguidance",
            reasoning_parser=REASONING_PARSER,
        ) as llm:
            summary = llguidance_panel.evaluate(llm, out)
        assert not summary["failures"], (
            f"llguidance failures on {deployment}: {summary['failures']}"
        )
