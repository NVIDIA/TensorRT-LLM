# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The helix8 target's DSpark build (``K31ForCausalLM._build_dspark``), on a model built without its constructor.

The build is the family's ``build_dspark_drafter``. The drafter and the worker are stand-ins that keep what they
were built with. The drafter's Helix mapping is the real ``helix8_dspark_helix_mapping`` on a real Helix TP 1 x CP 8
mapping. The test checks that the drafter gets the
page-sharded CP mapping, that the worker gets the full-row mapping, and that the engine builds no separate draft KV
cache.
"""

import types

import pytest

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm.mapping import Mapping

# Stand-in drafters and workers on CPU: no GPU runs it.
pytestmark = pytest.mark.cpu_only

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the helix8 target imports the CuTe DSL kernels", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__helix8 import (  # noqa: E402, E501
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec import dspark_build  # noqa: E402

_ROLE_ENV = "TRTLLM_DISAGG_ROLE"
_WINDOW = 2048
_VOCAB = 163840
_CP = 8


class _Built:
    """Stands for the drafter or the worker: keeps its constructor arguments and what the build sets on it."""

    block_size = 5

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs
        self.context_kv_only = kwargs.get("context_kv_only", False)
        self.mask_token_id = kwargs.get("mask_token_id")

    def set_draft_model(self, draft_model):
        self.draft_model = draft_model

    def set_target_model(self, target_model):
        self.target_model = target_model


def _spec_config(mask_token_id: int = _VOCAB - 1) -> types.SimpleNamespace:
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
        mask_token_id=mask_token_id,
        attention_backend="VANILLA",
        draft_is_embedded_in_target=False,
        _use_shared_kv_cache=False,
        _allow_separate_draft_kv_cache=True,
    )


def _target_mapping(rank: int, tp: int = 1, cp: int = _CP) -> Mapping:
    return Mapping(
        world_size=tp * cp,
        rank=rank,
        tp_size=tp,
        cp_size=cp,
        cp_config={"cp_type": "HELIX"},
        moe_tp_size=4,
        moe_ep_size=2,
    )


def _build(monkeypatch, target: Mapping, role=None, spec_config=None):
    """``_build_dspark`` on the drafter config that the causal LM builds on the repurposed mapping."""
    if role is None:
        monkeypatch.delenv(_ROLE_ENV, raising=False)
    else:
        monkeypatch.setenv(_ROLE_ENV, role)
    monkeypatch.setattr(
        dspark_build, "K31DSparkDraftModel", type("K31DSparkDraftModel", (_Built,), {})
    )
    monkeypatch.setattr(
        modeling, "K31HelixDSparkWorker", type("K31HelixDSparkWorker", (_Built,), {})
    )
    draft_config = types.SimpleNamespace(mapping=target.repurpose_helix_cp_to_tp(), _frozen=True)
    monkeypatch.setattr(modeling, "dflash2_draft_config", lambda model_config, spec: draft_config)
    monkeypatch.setattr(
        dspark_build, "dspark_checkpoint_config", lambda checkpoint: {"sliding_window": _WINDOW}
    )
    monkeypatch.setattr(dspark_build, "dspark_sliding_window", lambda raw: raw["sliding_window"])
    model = modeling.K31ForCausalLM.__new__(modeling.K31ForCausalLM)
    model.epilogue = []
    model.logits_processor = object()
    model_config = types.SimpleNamespace(
        mapping=types.SimpleNamespace(mapping_for_full_rows=lambda: "full rows"),
        pretrained_config=types.SimpleNamespace(vocab_size=_VOCAB),
    )
    spec_config = spec_config or _spec_config()
    model._build_dspark(model_config, spec_config)
    return model, spec_config, draft_config


@pytest.mark.parametrize("role", [None, "generation", "context"])
def test_the_drafter_gets_the_page_sharded_helix_mapping(monkeypatch, role):
    for rank in range(_CP):
        target = _target_mapping(rank)
        model, spec_config, draft_config = _build(monkeypatch, target, role)
        drafter, worker = model.draft_model, model.spec_worker
        helix = drafter.kwargs["helix_mapping"]
        # Rank r of the CP group keeps the global pages g % 8 == r, merged over the target's CP group.
        assert draft_config.mapping is helix and draft_config._frozen
        assert helix.has_cp_helix()
        assert (helix.tp_size, helix.cp_size, helix.cp_rank) == (1, _CP, rank)
        assert helix.cp_group == target.cp_group
        assert (helix.moe_tp_size, helix.moe_ep_size) == (4, 2)
        assert drafter.args == (draft_config,)
        assert drafter.kwargs["window"] == _WINDOW
        assert drafter.kwargs["context_kv_only"] is (role == "context")
        # The context rows live in the unified draft cache: no separate draft KV cache.
        assert spec_config._allow_separate_draft_kv_cache is False
        assert model.use_separate_draft_kv_cache is False
        assert worker.args == (spec_config, "full rows", False)
        assert (worker.draft_model, worker.target_model) == (drafter, model)
        assert drafter.logits_processor is model.logits_processor
        assert model.epilogue == [drafter, worker]


def test_a_mask_token_outside_the_vocabulary_is_refused(monkeypatch):
    with pytest.raises(
        ValueError, match="mask token 163840 is not a row of the Kimi K3.1 embedding"
    ):
        _build(monkeypatch, _target_mapping(0), spec_config=_spec_config(mask_token_id=_VOCAB))
    # A context-only drafter does not draft, so it never looks the mask token up.
    model, _, _ = _build(
        monkeypatch, _target_mapping(0), "context", _spec_config(mask_token_id=_VOCAB)
    )
    assert model.draft_model.context_kv_only


def test_a_target_tp_split_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="DSpark Helix requires target TP1 without attention DP"):
        _build(monkeypatch, _target_mapping(0, tp=2, cp=4))
