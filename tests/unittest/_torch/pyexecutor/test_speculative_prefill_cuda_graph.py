# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-model speculation defaults to breakable prefill CUDA graphs."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
from tensorrt_llm._torch.pyexecutor import model_engine
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import DecoderRunner
from tensorrt_llm._torch.pyexecutor.model_engine import (
    ModelEngine,
    speculation_defaults_to_breakable_prefill,
)
from tensorrt_llm.llmapi.llm_args import (
    _DEFAULT_PREFILL_CAPTURE_NUM_TOKENS,
    Eagle3DecodingConfig,
    MoeConfig,
    MoeLoadBalancerConfig,
    MTPDecodingConfig,
    NGramDecodingConfig,
    PrefillCudaGraphBackend,
    TorchCompileConfig,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


def _eagle3() -> Eagle3DecodingConfig:
    return Eagle3DecodingConfig(max_draft_len=3, speculative_model="eagle3-draft")


def _args(**fields) -> TorchLlmArgs:
    # model_construct keeps model_fields_set to the fields given here, as a
    # user configuration that leaves prefill_cuda_graph_backend unset would.
    fields.setdefault("speculative_config", _eagle3())
    return TorchLlmArgs.model_construct(model="unused", **fields)


@pytest.mark.parametrize(
    "spec_config",
    [_eagle3(), MTPDecodingConfig(max_draft_len=1)],
    ids=["eagle3", "mtp"],
)
def test_one_model_speculation_defaults_to_breakable_prefill(spec_config):
    args = _args(speculative_config=spec_config)
    assert speculation_defaults_to_breakable_prefill(args, spec_config, Mapping())


@pytest.mark.parametrize(
    "backend", [PrefillCudaGraphBackend.DISABLED, PrefillCudaGraphBackend.BREAKABLE]
)
def test_explicit_prefill_backend_is_kept(backend):
    args = _args(prefill_cuda_graph_backend=backend)
    assert not speculation_defaults_to_breakable_prefill(args, args.speculative_config, Mapping())


@pytest.mark.parametrize(
    ("fields", "mapping"),
    [
        ({"speculative_config": None}, Mapping()),
        ({"speculative_config": NGramDecodingConfig(max_draft_len=3)}, Mapping()),
        ({"cuda_graph_config": None}, Mapping()),
        ({"torch_compile_config": TorchCompileConfig()}, Mapping()),
        ({"enable_lora": True}, Mapping()),
        ({"attn_backend": "FLASHINFER"}, Mapping()),
        ({"max_beam_width": 2}, Mapping()),
        ({"env_overrides": {"TRTLLM_ENABLE_CHECKPOINT_LIFECYCLE": "1"}}, Mapping()),
        ({"moe_config": MoeConfig(load_balancer=MoeLoadBalancerConfig(num_slots=8))}, Mapping()),
        ({}, Mapping(world_size=2, tp_size=2, enable_attention_dp=True)),
        ({}, Mapping(world_size=2, pp_size=2)),
        ({}, Mapping(world_size=2, cp_size=2)),
    ],
    ids=[
        "no_speculation",
        "ngram",
        "no_cuda_graphs",
        "torch_compile",
        "lora",
        "flashinfer",
        "beam_search",
        "checkpoint",
        "moe_load_balancer",
        "attention_dp",
        "pipeline_parallel",
        "context_parallel",
    ],
)
def test_other_configurations_keep_eager_prefill(fields, mapping):
    args = _args(**fields)
    assert not speculation_defaults_to_breakable_prefill(args, args.speculative_config, mapping)


def _engine(args: TorchLlmArgs, model=None) -> ModelEngine:
    engine = object.__new__(ModelEngine)
    engine.llm_args = args
    engine.spec_config = args.speculative_config
    engine.mapping = Mapping()
    engine.model = object.__new__(SpecDecOneEngineForCausalLM) if model is None else model
    engine.input_processor = None
    engine._prefill_graphs_selected_by_default = False
    return engine


def test_engine_selects_breakable_prefill_on_its_own_copy(monkeypatch):
    monkeypatch.setattr(ModelEngine, "_validate_breakable_cuda_graph_compatibility", lambda _: None)
    args = _args()
    engine = _engine(args)

    engine._default_speculation_to_breakable_prefill()

    assert engine.llm_args is not args
    assert engine.llm_args.prefill_cuda_graph_backend == PrefillCudaGraphBackend.BREAKABLE
    assert engine.llm_args.prefill_capture_num_tokens == _DEFAULT_PREFILL_CAPTURE_NUM_TOKENS
    assert args.prefill_cuda_graph_backend == PrefillCudaGraphBackend.DISABLED
    assert args.prefill_capture_num_tokens is None


def test_engine_keeps_requested_prefill_buckets(monkeypatch):
    monkeypatch.setattr(ModelEngine, "_validate_breakable_cuda_graph_compatibility", lambda _: None)
    engine = _engine(_args(prefill_capture_num_tokens=[256, 512]))

    engine._default_speculation_to_breakable_prefill()

    assert engine.llm_args.prefill_cuda_graph_backend == PrefillCudaGraphBackend.BREAKABLE
    assert engine.llm_args.prefill_capture_num_tokens == [256, 512]


def test_engine_keeps_eager_prefill_for_an_unsupported_model(monkeypatch):
    def reject(_):
        raise ValueError("unsupported layer")

    monkeypatch.setattr(ModelEngine, "_validate_breakable_cuda_graph_compatibility", reject)
    args = _args()
    engine = _engine(args)

    engine._default_speculation_to_breakable_prefill()

    assert engine.llm_args is args
    assert args.prefill_cuda_graph_backend == PrefillCudaGraphBackend.DISABLED


def _model_with_config(**model_config):
    model = object.__new__(SpecDecOneEngineForCausalLM)
    model.__dict__["model_config"] = SimpleNamespace(**model_config)
    return model


@pytest.mark.parametrize(
    "model",
    [
        object(),
        _model_with_config(modeling_v2_target=object()),
        # The checkpoint can enable sparse attention without sparse_attention_config.
        _model_with_config(sparse_attention_config=object()),
    ],
    ids=["no_decoder_body", "modeling_v2_target", "checkpoint_sparse_attention"],
)
def test_engine_keeps_eager_prefill_for_other_models(monkeypatch, model):
    def validate(_):
        raise AssertionError("the model is not validated for breakable prefill")

    monkeypatch.setattr(ModelEngine, "_validate_breakable_cuda_graph_compatibility", validate)
    args = _args()
    engine = _engine(args, model=model)

    engine._default_speculation_to_breakable_prefill()

    assert engine.llm_args is args


@pytest.mark.parametrize("selected_by_default", [True, False])
def test_warmup_out_of_memory_names_the_setting(monkeypatch, selected_by_default):
    def out_of_memory(self, resource_manager):
        raise torch.OutOfMemoryError("injected out of memory")

    errors = []
    monkeypatch.setattr(ModelEngine, "_validate_breakable_cuda_graph_compatibility", lambda _: None)
    monkeypatch.setattr(ModelEngine, "_configure_allreduce_tuning", lambda _: None)
    monkeypatch.setattr(DecoderRunner, "warmup", out_of_memory)
    monkeypatch.setattr(model_engine.logger, "error", errors.append)
    args = (
        _args()
        if selected_by_default
        else _args(prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE)
    )
    engine = _engine(args)
    engine._default_speculation_to_breakable_prefill()
    engine._runner = object.__new__(DecoderRunner)

    with pytest.raises(torch.OutOfMemoryError):
        engine._warmup_impl(resource_manager=object())
    if selected_by_default:
        assert len(errors) == 1 and "prefill_cuda_graph_backend='disabled'" in errors[0]
    else:
        assert not errors
