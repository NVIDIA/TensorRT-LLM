# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tep target's DSpark build (``K31ForCausalLM._build_dspark``), on a model built without its constructor.

A disaggregated context server with ``TRTLLM_K31_DSPARK_CONTEXT_ROWS=1`` builds the family's GQA DSpark drafter,
context only, and ``K31DSparkContextRowsWorker``: its context is then one ``[K | V]`` row per token and layer, which a
generation server on the general or the Helix target reads. Every other server, and a context server without the
setting, builds the engine's GQA drafter and ``K31DSparkWorker``, as before the setting existed.

The drafters and workers are stand-ins that keep what they were built with: the test is of which ones the target
builds, with which arguments, and what it leaves on the speculative config.
"""

import types

import pytest

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__tep import modeling
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dspark_config import (
    ENV_DSPARK_CONTEXT_ROWS,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dspark_drafter import (
    K31DSparkDraftModel,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dspark_worker import (
    K31DSparkWorkerMixin,
)

_ROLE_ENV = "TRTLLM_DISAGG_ROLE"
_WINDOW = 2048
_BUILT = (
    "K31DSparkDraftModel",
    "K31GqaDSparkForCausalLM",
    "K31DSparkWorker",
    "K31DSparkContextRowsWorker",
)


class _Built:
    """Stands for a drafter or a worker: keeps its constructor arguments and what the build sets on it."""

    block_size = 5

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs

    def set_draft_model(self, draft_model):
        self.draft_model = draft_model

    def set_target_model(self, target_model):
        self.target_model = target_model


def _spec_config():
    mode = types.SimpleNamespace(
        use_one_engine=lambda: True,
        is_dflash=lambda: False,
        is_dspark=lambda: True,
        is_sa=lambda: False,
    )
    return types.SimpleNamespace(
        spec_dec_mode=mode,
        speculative_model="/models/DSpark",
        max_draft_len=5,
        mask_token_id=163839,
        attention_backend="TRTLLM",
        draft_is_embedded_in_target=False,
        _use_shared_kv_cache=False,
        _allow_separate_draft_kv_cache=True,
    )


def _build(monkeypatch, role, setting):
    """``_build_dspark`` under ``role`` (None: an aggregated server) and ``setting`` (None: unset): the model, the
    speculative config and the drafter config it was given."""
    for name, value in ((_ROLE_ENV, role), (ENV_DSPARK_CONTEXT_ROWS, setting)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    for name in _BUILT:
        monkeypatch.setattr(modeling, name, type(name, (_Built,), {}))
    draft_config = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(kv_cache_quant_algo="FP8")
    )
    monkeypatch.setattr(modeling, "dflash2_draft_config", lambda model_config, spec: draft_config)
    monkeypatch.setattr(
        modeling,
        "dspark_checkpoint_config",
        lambda checkpoint: {"sliding_window": _WINDOW, "checkpoint": checkpoint},
    )
    monkeypatch.setattr(modeling, "dspark_sliding_window", lambda raw: raw["sliding_window"])
    model = modeling.K31ForCausalLM.__new__(modeling.K31ForCausalLM)
    model.epilogue = []
    model.logits_processor = object()
    model_config = types.SimpleNamespace(
        mapping=types.SimpleNamespace(mapping_for_full_rows=lambda: "full rows")
    )
    spec_config = _spec_config()
    model._build_dspark(model_config, spec_config)
    return model, spec_config, draft_config


def _names(model):
    return type(model.draft_model).__name__, type(model.spec_worker).__name__


def test_a_context_server_with_the_setting_builds_the_family_drafter(monkeypatch):
    model, spec_config, draft_config = _build(monkeypatch, "context", "1")
    assert _names(model) == ("K31DSparkDraftModel", "K31DSparkContextRowsWorker")
    drafter, worker = model.draft_model, model.spec_worker
    assert drafter.args == (draft_config,)
    assert drafter.kwargs == dict(
        max_draft_len=5,
        window=_WINDOW,
        mask_token_id=163839,
        context_kv_only=True,
        helix_mapping=None,
    )
    # The rows live in the KV cache manager's unified draft cache: no separate draft KV cache, and the drafter's
    # config keeps the KV dtype the target gave it.
    assert spec_config._allow_separate_draft_kv_cache is False
    assert model.use_separate_draft_kv_cache is False
    assert worker.args == (spec_config, "full rows", False)
    assert draft_config.quant_config.kv_cache_quant_algo == "FP8"
    assert model.draft_config is draft_config
    assert drafter.logits_processor is model.logits_processor
    assert (worker.draft_model, worker.target_model) == (drafter, model)
    assert model.epilogue == [drafter, worker]


@pytest.mark.parametrize(
    "role, setting",
    [
        ("context", None),
        ("context", "0"),
        ("generation", "1"),
        (None, "1"),
        ("generation", None),
        (None, None),
    ],
    ids=[
        "context-unset",
        "context-off",
        "generation-set",
        "aggregated-set",
        "generation",
        "aggregated",
    ],
)
def test_every_other_server_builds_the_gqa_drafter_as_before(monkeypatch, role, setting):
    model, spec_config, draft_config = _build(monkeypatch, role, setting)
    assert _names(model) == ("K31GqaDSparkForCausalLM", "K31DSparkWorker")
    drafter, worker = model.draft_model, model.spec_worker
    assert drafter.args == (draft_config,)
    assert drafter.kwargs == dict(dflash_attention_backend="TRTLLM", spec_mask_token_id=163839)
    # The engine's GQA drafter keeps its separate draft KV cache and unquantized KV.
    assert spec_config._allow_separate_draft_kv_cache is True
    assert model.use_separate_draft_kv_cache is True
    assert worker.args == (spec_config, "full rows", True)
    assert draft_config.quant_config.kv_cache_quant_algo is None
    assert model.epilogue == [drafter, worker]


def test_a_drafter_without_a_config_is_refused(monkeypatch):
    monkeypatch.setenv(_ROLE_ENV, "context")
    monkeypatch.setenv(ENV_DSPARK_CONTEXT_ROWS, "1")
    monkeypatch.setattr(modeling, "dspark_checkpoint_config", lambda checkpoint: None)
    model = modeling.K31ForCausalLM.__new__(modeling.K31ForCausalLM)
    with pytest.raises(ValueError, match="'/models/DSpark' has no readable config.json"):
        model._build_dspark(types.SimpleNamespace(), _spec_config())


def test_the_context_rows_worker_is_the_dflash_worker_over_the_family_drafter():
    """The worker stores the prompt's context through ``K31DFlashWorker``'s path, with the DSpark head policies
    ahead of it, and the drafter it serves keeps one row per token and layer (what the unified draft cache reads
    to lay the draft layers out)."""
    worker = modeling.K31DSparkContextRowsWorker
    assert worker.__mro__[1:3] == (K31DSparkWorkerMixin, modeling.K31DFlashWorker)
    assert modeling.K31DSparkDraftModel is K31DSparkDraftModel
    assert (K31DSparkDraftModel._kv_factor, K31DSparkDraftModel._num_kv_heads) == (1, 1)
    # The engine's GQA drafter's worker is another branch: the two do not share the context layout.
    assert not issubclass(worker, modeling.K31DSparkWorker)
    assert not issubclass(modeling.K31DSparkWorker, modeling.K31DFlashWorker)
