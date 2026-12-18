# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metadata discovery must describe the loaded artifacts, not a served alias."""

import pickle
from pathlib import Path
from types import SimpleNamespace

import pytest
from transformers import PreTrainedTokenizerFast

from tensorrt_llm.grpc.openengine.model_source import model_source
from tensorrt_llm.tokenizer import TransformersTokenizer, tokenizer_factory

pytestmark = pytest.mark.cpu_only


def test_model_source_preserves_effective_tokenizer_after_processor_replacement(
    tmp_path, metadata_tokenizer
):
    model = tmp_path / "model-revision-a"
    configured = tmp_path / "configured-tokenizer"
    effective = tmp_path / "effective-tokenizer"
    for path in (model, configured, effective):
        path.mkdir()
    metadata_tokenizer.save_pretrained(str(effective))
    loaded = TransformersTokenizer.from_pretrained(str(effective), local_files_only=True)
    llm = SimpleNamespace(
        args=SimpleNamespace(model="org/model", tokenizer_revision="revision-b"),
        _hf_model_dir=model,
        _tokenizer_dir=configured,
        tokenizer=loaded,
    )
    assert model_source(llm) == {
        "version": 1,
        "model_path": str(model),
        "tokenizer_path": str(effective),
        "chat_template": "{{ messages }}",
    }


def test_model_source_uses_loaded_local_tokenizer(tmp_path, metadata_tokenizer):
    metadata_tokenizer.save_pretrained(str(tmp_path))
    loaded = TransformersTokenizer.from_pretrained(str(tmp_path), local_files_only=True)
    llm = SimpleNamespace(args=SimpleNamespace(model=str(tmp_path)), tokenizer=loaded)
    assert model_source(llm)["tokenizer_path"] == str(tmp_path)


@pytest.mark.parametrize("cached", [True, False])
def test_tokenizer_load_captures_and_pins_snapshot(
    tmp_path, metadata_tokenizer, monkeypatch, cached
):
    import huggingface_hub
    from transformers import AutoTokenizer
    from transformers.models.auto import tokenization_auto

    snapshot = tmp_path / "snapshots" / ("b" * 40)
    artifacts = snapshot / "tokenizer-subfolder"
    metadata_tokenizer.save_pretrained(str(artifacts))
    original_config = tokenization_auto.get_tokenizer_config
    original_load = AutoTokenizer.from_pretrained
    calls = []

    def config(source, **kwargs):
        if source == "org/tokenizer":
            assert kwargs["revision"] == "tokenizer-branch"
            assert kwargs["subfolder"] == "tokenizer-subfolder"
            return {"_commit_hash": "b" * 40}
        return original_config(source, **kwargs)

    def cache(repo, filename, *, cache_dir, revision):
        calls.append((repo, filename, cache_dir, revision))
        return str(artifacts / "tokenizer_config.json") if cached else None

    def load(source, **kwargs):
        assert source == "org/tokenizer"
        assert kwargs["_commit_hash"] == "b" * 40
        assert kwargs["revision"] == "b" * 40
        tokenizer = original_load(str(snapshot), **kwargs)
        tokenizer.name_or_path = source
        return tokenizer

    monkeypatch.setattr(tokenization_auto, "get_tokenizer_config", config)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", cache)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load)
    loaded = TransformersTokenizer.from_pretrained(
        "org/tokenizer",
        revision="tokenizer-branch",
        cache_dir=str(tmp_path),
        subfolder="tokenizer-subfolder",
        local_files_only=True,
    )
    assert calls == [
        ("org/tokenizer", "tokenizer-subfolder/tokenizer_config.json", str(tmp_path), "b" * 40)
    ]
    # The inner tokenizer is serialized by the worker's existing wrapper protocol.
    loaded = pickle.loads(pickle.dumps(loaded))
    llm = SimpleNamespace(
        args=SimpleNamespace(model="org/model", tokenizer_revision="tokenizer-branch"),
        _hf_model_dir=tmp_path,
        tokenizer=loaded,
    )
    metadata = model_source(llm)
    if cached:
        assert metadata["tokenizer_path"] == str(artifacts)
        assert metadata["model_path"] == str(tmp_path)
    else:
        assert "unavailable_reason" in metadata
        assert "tokenizer_path" not in metadata


@pytest.mark.parametrize(
    "source, commit", [("org/model", None), ("org/model", "b" * 40), ("", None)]
)
def test_model_source_never_substitutes_same_repo_model_snapshot(
    tmp_path, metadata_tokenizer, source, commit
):
    raw = PreTrainedTokenizerFast.from_pretrained(str(tmp_path), local_files_only=True)
    raw.name_or_path = source
    raw.init_kwargs["_commit_hash"] = commit
    llm = SimpleNamespace(
        args=SimpleNamespace(model="org/model", tokenizer_revision=None),
        _hf_model_dir=tmp_path,
        tokenizer=tokenizer_factory(raw),
    )
    metadata = model_source(llm)
    assert "unavailable_reason" in metadata
    assert "model_path" not in metadata


@pytest.mark.parametrize(
    "templates, available",
    [
        ({"default": "chat"}, True),
        ({"tool_use": "tools"}, False),
        ({"default": "chat", "tool_use": "tools"}, False),
    ],
)
def test_model_source_requires_one_unconditional_default(
    tmp_path, metadata_tokenizer, templates, available
):
    metadata_tokenizer.tokenizer.chat_template = templates
    directory = tmp_path / "templates"
    metadata_tokenizer.save_pretrained(str(directory))
    loaded = TransformersTokenizer.from_pretrained(str(directory), local_files_only=True)
    llm = SimpleNamespace(args=SimpleNamespace(model=str(tmp_path)), tokenizer=loaded)
    metadata = model_source(llm)
    if available:
        assert metadata["chat_template"] == "chat"
    else:
        assert "unavailable_reason" in metadata


@pytest.mark.parametrize("override_inner", [False, True])
def test_model_source_refuses_python_prompt_renderers(tmp_path, metadata_tokenizer, override_inner):
    class CustomWrapper(TransformersTokenizer):
        def apply_chat_template(self, *args, **kwargs):
            return "custom Python prompt"

    class CustomInner(PreTrainedTokenizerFast):
        def apply_chat_template(self, *args, **kwargs):
            return "custom Python prompt"

    if override_inner:
        metadata_tokenizer.tokenizer.__class__ = CustomInner
        loaded = metadata_tokenizer
    else:
        loaded = CustomWrapper(metadata_tokenizer.tokenizer)
    assert loaded.apply_chat_template([]) == "custom Python prompt"
    llm = SimpleNamespace(args=SimpleNamespace(model=str(tmp_path)), tokenizer=loaded)
    metadata = model_source(llm)
    assert "custom prompt formatting" in metadata["unavailable_reason"]
    assert "chat_template" not in metadata


def test_model_source_refuses_modified_untracked_tokenizer(tmp_path, metadata_tokenizer):
    raw = PreTrainedTokenizerFast.from_pretrained(str(tmp_path), local_files_only=True)
    raw.add_tokens(["<custom>"])
    loaded = tokenizer_factory(raw)
    llm = SimpleNamespace(args=SimpleNamespace(model=str(tmp_path)), tokenizer=loaded)
    metadata = model_source(llm)
    assert raw.convert_tokens_to_ids("<custom>") != raw.unk_token_id
    assert "unavailable_reason" in metadata
    assert "tokenizer_path" not in metadata


@pytest.mark.parametrize("argument", ["default", "string", "path", "raw", "wrapper"])
def test_model_source_rejects_caller_objects_before_argument_normalization(
    tmp_path, metadata_tokenizer, argument
):
    from tensorrt_llm.llmapi.llm import BaseLLM

    class StopBeforeModelLoad(Exception):
        pass

    class MetadataLLM(BaseLLM):
        def _process_env_overrides(self, overrides):
            raise StopBeforeModelLoad

        def shutdown(self):
            pass

    supplied = {
        "default": None,
        "string": str(tmp_path),
        "path": Path(tmp_path),
        "raw": metadata_tokenizer.tokenizer,
        "wrapper": metadata_tokenizer,
    }[argument]
    llm = MetadataLLM.__new__(MetadataLLM)
    with pytest.raises(StopBeforeModelLoad):
        llm.__init__(model=str(tmp_path), tokenizer=supplied)
    llm.args = SimpleNamespace(model=str(tmp_path))
    llm.tokenizer = metadata_tokenizer
    metadata = model_source(llm)
    if argument in ("raw", "wrapper"):
        assert "Caller-supplied" in metadata["unavailable_reason"]
        assert "tokenizer_path" not in metadata
    else:
        assert metadata["tokenizer_path"] == str(tmp_path)


@pytest.mark.parametrize(
    "mutation", ["vocabulary", "special_tokens", "post_processor", "settings", "backend"]
)
def test_model_source_refuses_state_changed_after_file_load(tmp_path, metadata_tokenizer, mutation):
    from tokenizers.processors import TemplateProcessing

    loaded = pickle.loads(pickle.dumps(metadata_tokenizer))
    llm = SimpleNamespace(args=SimpleNamespace(model=str(tmp_path)), tokenizer=loaded)
    assert model_source(llm)["tokenizer_path"] == str(tmp_path)
    tokenizer = loaded.tokenizer
    if mutation == "vocabulary":
        tokenizer.add_tokens(["<custom>"])
    elif mutation == "special_tokens":
        tokenizer.add_special_tokens({"eos_token": "hello"})
    elif mutation == "post_processor":
        tokenizer.backend_tokenizer.post_processor = TemplateProcessing(
            single="$A hello", special_tokens=[("hello", 1)]
        )
    elif mutation == "settings":
        tokenizer.model_max_length = 1
    else:
        tokenizer._tokenizer = None
    metadata = model_source(llm)
    assert "unavailable_reason" in metadata
    assert "tokenizer_path" not in metadata


def test_model_source_ignores_temporary_encode_configuration(tmp_path, metadata_tokenizer):
    metadata_tokenizer.tokenizer(
        ["hello", "hello hello hello"], padding="max_length", truncation=True, max_length=3
    )
    llm = SimpleNamespace(args=SimpleNamespace(model=str(tmp_path)), tokenizer=metadata_tokenizer)
    assert model_source(llm)["tokenizer_path"] == str(tmp_path)
