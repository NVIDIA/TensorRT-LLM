# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metadata discovery must describe the loaded artifacts, not a served alias."""

from types import SimpleNamespace

import pytest

from tensorrt_llm.grpc.openengine.model_source import model_source

pytestmark = pytest.mark.cpu_only


def test_model_source_preserves_distinct_resolved_snapshots_and_template(tmp_path):
    model = tmp_path / "model-revision-a"
    tokenizer = tmp_path / "tokenizer-revision-b"
    model.mkdir()
    tokenizer.mkdir()
    llm = SimpleNamespace(
        args=SimpleNamespace(model="org/model", tokenizer_revision="revision-b"),
        _hf_model_dir=model,
        _tokenizer_dir=tokenizer,
        tokenizer=SimpleNamespace(tokenizer=SimpleNamespace(chat_template="{{ messages }}")),
    )
    assert model_source(llm) == {
        "version": 1,
        "model_path": str(model),
        "tokenizer_path": str(tokenizer),
        "chat_template": "{{ messages }}",
    }


def test_model_source_uses_loaded_model_snapshot_for_default_tokenizer(tmp_path):
    llm = SimpleNamespace(
        args=SimpleNamespace(model="org/model"),
        _hf_model_dir=tmp_path,
        tokenizer=SimpleNamespace(name_or_path="org/model"),
    )
    assert model_source(llm)["tokenizer_path"] == str(tmp_path)


@pytest.mark.parametrize("tokenizer_revision", [None, "different-revision"])
def test_model_source_refuses_to_guess_an_unresolved_tokenizer(tmp_path, tokenizer_revision):
    llm = SimpleNamespace(
        args=SimpleNamespace(model="org/model", tokenizer_revision=tokenizer_revision),
        _hf_model_dir=tmp_path,
        tokenizer=SimpleNamespace(name_or_path="org/model") if tokenizer_revision else object(),
    )
    metadata = model_source(llm)
    assert "unavailable_reason" in metadata
    assert "model_path" not in metadata


def test_model_source_does_not_choose_an_arbitrary_named_template(tmp_path):
    llm = SimpleNamespace(
        args=SimpleNamespace(model=str(tmp_path)),
        tokenizer=SimpleNamespace(
            name_or_path=str(tmp_path), chat_template={"default": "chat", "tool_use": "tools"}
        ),
    )
    assert "unavailable_reason" in model_source(llm)
