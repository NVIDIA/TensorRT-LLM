# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine opt-ins the MiniMax-M3.1-Flash targets request reach the engine, CPU only.

The DSpark ancestral override: the targets' hooks request it, the worker turns it on unless the speculative config
turns ancestral sampling off explicitly or the kill switch is set, and an opted-in worker draws through the installed
block override. Cheap padding rows: padding rows get the one-hot sentinel logit. ADP-ONE is requested by the family
module every target imports, and every disaggregated target keeps a separate draft KV cache by default.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import tensorrt_llm._torch.modeling_v2.models.minimax_m3 as _family
from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import (
    m31_engine_features,
    runtime_hooks_compat,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.m31_engine_features import (
    M31_ENGINE_FEATURES,
)
from tensorrt_llm._torch.speculative import dspark
from tensorrt_llm._torch.speculative import interface as spec_interface

pytestmark = pytest.mark.cpu_only

KILL = "TRTLLM_DSPARK_DISABLE_ANCESTRAL_OVERRIDE"


def _worker(fields_set=(), use_ancestral=False):
    worker = object.__new__(dspark.DSparkWorker)
    worker.spec_config = SimpleNamespace(
        model_fields_set=set(fields_set), use_ancestral_draft_sampling=use_ancestral
    )
    return worker


def test_target_hooks_request_the_ancestral_override():
    hooks = runtime_hooks_compat.build(dict(M31_ENGINE_FEATURES), target=__name__)
    assert hooks.dspark_ancestral_override is True


def test_requested_override_turns_the_worker_flag_on(monkeypatch):
    monkeypatch.delenv(KILL, raising=False)
    worker = _worker()
    assert worker.enable_ancestral_override() is True
    assert worker._ancestral_override_enabled is True


def test_explicit_config_off_keeps_the_override_off(monkeypatch):
    monkeypatch.delenv(KILL, raising=False)
    worker = _worker(fields_set={"use_ancestral_draft_sampling"}, use_ancestral=False)
    assert worker.enable_ancestral_override() is False


def test_kill_switch_keeps_the_override_off(monkeypatch):
    monkeypatch.setenv(KILL, "1")
    assert _worker().enable_ancestral_override() is False


@pytest.mark.parametrize("enabled", [True, False])
def test_block_override_is_called_only_when_opted_in(monkeypatch, enabled):
    calls = []
    sentinel = (torch.zeros(1, 2, dtype=torch.int32), 4)

    def draw_block(*args):
        calls.append(args)
        return sentinel

    monkeypatch.setattr(dspark, "_ANCESTRAL_BLOCK_OVERRIDE", draw_block)
    worker = _worker()
    worker._ancestral_override_enabled = enabled
    monkeypatch.setattr(worker, "_draws_block_ancestrally", lambda *args: True, raising=False)
    if not enabled:
        # Without the opt-in the stock path runs; stop it right there.
        monkeypatch.setattr(
            dspark.DSparkWorker,
            "maybe_gather_sharded_draft_logits",
            lambda self, *args: (_ for _ in ()).throw(RuntimeError("stock path")),
        )
    spec_metadata = SimpleNamespace(advanced_sampling_mode=None)
    gen_logits = torch.zeros(1, 2, 4)
    if enabled:
        drawn = worker._sample_block_draft_tokens(None, gen_logits, None, {}, spec_metadata, 0, 1)
        assert drawn is sentinel and len(calls) == 1
    else:
        with pytest.raises(RuntimeError, match="stock path"):
            worker._sample_block_draft_tokens(None, gen_logits, None, {}, spec_metadata, 0, 1)
        assert not calls


def test_cheap_padding_rows_write_the_one_hot_sentinel(monkeypatch):
    monkeypatch.setattr(spec_interface, "_PADDING_FILL_OVERRIDE", None)
    is_padding = torch.tensor([False, True])
    monkeypatch.setattr(
        spec_interface.SpecWorkerBase, "_padding_row_mask", staticmethod(lambda *a, **k: is_padding)
    )
    logits = torch.full((2, 4), 3.0)
    spec_interface.set_cheap_padding_rows(True)
    try:
        out = spec_interface.SpecWorkerBase._zero_padding_rows(logits.clone(), None, 0, 2, 1)
    finally:
        spec_interface.set_cheap_padding_rows(False)
    assert torch.equal(out[0], logits[0])
    assert out[1, 0].item() == spec_interface._PADDING_ONEHOT_LOGIT
    assert torch.count_nonzero(out[1, 1:]) == 0


def test_family_engine_features_request_adp_one_and_deterministic_top_p():
    assert m31_engine_features.M31_ENGINE_FEATURES["adp_one"] is True
    assert m31_engine_features.M31_ENGINE_FEATURES["top_p_renorm_deterministic"] is True


_TARGET_DIRS = sorted(
    Path(_family.__file__).resolve().parent.glob("minimax_m3_1_flash_nvfp4__sm_107__*/modeling.py")
)
