# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression tests for the Qwen4-35B-A3B pass-key acceptance helper."""

from types import SimpleNamespace

import pytest

__extra_import_path__ = ["~/tests/integration"]
from defs.accuracy.modeling_v2.qwen4_exp import _qwen4_35b_a3b as passkey_mod  # noqa: E402

pytestmark = pytest.mark.cpu_only

_PROMPTS = [("p0", "111111"), ("p1", "222222"), ("p2", "333333")]


def _make_output(text: str, token_ids: list[int], prompt_len: int = 100) -> SimpleNamespace:
    spec = SimpleNamespace(total_accepted_draft_tokens=6, total_draft_tokens=9)
    metrics = SimpleNamespace(speculative_decoding=spec)
    return SimpleNamespace(
        prompt_token_ids=[0] * prompt_len,
        outputs=[
            SimpleNamespace(
                text=text,
                token_ids=token_ids,
                request_perf_metrics=metrics,
            )
        ],
    )


def _make_llm(
    outputs: list[SimpleNamespace],
    *,
    max_batch_size: int = 16,
    max_num_tokens: int = 8192,
    enable_chunked_prefill: bool = False,
    enable_block_reuse: bool = False,
) -> SimpleNamespace:
    args = SimpleNamespace(
        max_batch_size=max_batch_size,
        max_num_tokens=max_num_tokens,
        enable_chunked_prefill=enable_chunked_prefill,
        kv_cache_config=SimpleNamespace(enable_block_reuse=enable_block_reuse),
        speculative_config=SimpleNamespace(max_draft_len=3),
    )
    return SimpleNamespace(
        args=args,
        generate=lambda texts, params, use_tqdm=False: outputs,
    )


@pytest.fixture(autouse=True)
def _stub_nvfp4_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid importing the sibling GPU test module on CPU-only nodes."""
    helpers = SimpleNamespace(
        _PASSKEY_MAX_TOKENS=160,
        _acceptance_length_from_requests=lambda outputs, draft_len: 3.0,
    )
    monkeypatch.setattr(passkey_mod, "_nvfp4_accuracy_helpers", lambda: helpers)


def test_missing_duplicate_slot_key_rejected() -> None:
    outputs = [
        _make_output("Pass key: 111111", [1]),
        _make_output("Pass key: 222222", [2]),
        _make_output("Pass key: 333333", [3]),
        _make_output("Pass key: 999999", [2]),
    ]
    llm = _make_llm(outputs, enable_chunked_prefill=True)
    with pytest.raises(AssertionError, match="pass keys not stated back"):
        passkey_mod._passkey_acceptance(llm, _PROMPTS, "duplicate_slot")


def test_cross_slot_key_leakage_rejected() -> None:
    outputs = [
        _make_output("Pass key: 111111\n" + ("Section X: text\n" * 15) + "222222", [1]),
        _make_output("Pass key: 222222", [2]),
        _make_output("Pass key: 333333", [3]),
        _make_output("Pass key: 222222", [2]),
    ]
    llm = _make_llm(outputs, enable_chunked_prefill=True)
    with pytest.raises(AssertionError, match="pass key from another slot leaked"):
        passkey_mod._passkey_acceptance(llm, _PROMPTS, "cross_slot")


def test_lockstep_twin_mismatch_rejected() -> None:
    outputs = [
        _make_output("Pass key: 111111", [1]),
        _make_output("Pass key: 222222\n\nSection 1", [2, 9333]),
        _make_output("Pass key: 333333", [3]),
        _make_output("Pass key: 222222\n\n1.", [2, 16]),
    ]
    llm = _make_llm(outputs)
    with pytest.raises(AssertionError, match="gave different tokens"):
        passkey_mod._passkey_acceptance(llm, _PROMPTS, "lockstep_mismatch")


def test_lockstep_identical_twins_accepted() -> None:
    outputs = [
        _make_output("Pass key: 111111", [1]),
        _make_output("Pass key: 222222\n\nSection 1", [2, 9333]),
        _make_output("Pass key: 333333", [3]),
        _make_output("Pass key: 222222\n\nSection 1", [2, 9333]),
    ]
    al = passkey_mod._passkey_acceptance(_make_llm(outputs), _PROMPTS, "lockstep_match")
    assert al == 3.0


@pytest.mark.parametrize(
    "engine_kwargs",
    [
        pytest.param({"enable_chunked_prefill": True}, id="chunked_prefill"),
        pytest.param({"enable_block_reuse": True}, id="block_reuse"),
        pytest.param({"max_num_tokens": 300}, id="over_token_budget"),
        pytest.param({"max_batch_size": 2}, id="over_batch_size"),
    ],
)
def test_non_lockstep_twin_formatting_diff_accepted(engine_kwargs: dict) -> None:
    outputs = [
        _make_output("Pass key: 111111", [1]),
        _make_output("Pass key: 222222\n\nSection 1", [2, 9333]),
        _make_output("Pass key: 333333", [3]),
        _make_output("Pass key: 222222\n\n1.", [2, 16]),
    ]
    llm = _make_llm(outputs, **engine_kwargs)
    al = passkey_mod._passkey_acceptance(llm, _PROMPTS, "non_lockstep")
    assert al == 3.0
