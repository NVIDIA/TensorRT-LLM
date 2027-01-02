# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DecoderRunner.forward scopes the model's copier and upload records to its own step."""

from typing import Callable
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.msa_copy import (
    MsaCopySite,
    copy_msa_metadata,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.copy_plan import msa_copy_plan
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.spec.fold_copy import FoldCopySite
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import DecoderRunner
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import runner as decoder_runner_module
from tensorrt_llm._torch.pyexecutor.sampler.sampler import (
    GREEDY_HIDDEN_STATES_KEY,
    GREEDY_TOKENS_KEY,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


class _ModelWithoutWeights(torch.nn.Module):
    """What DecoderRunner.forward reads from the model before it runs a step."""

    extra_attrs: dict = {}


class _StepFailed(RuntimeError):
    pass


def _runner(step: Callable[..., object], copier: device_copy.DeviceCopier | None) -> DecoderRunner:
    runner = object.__new__(DecoderRunner)
    runner._model = _ModelWithoutWeights()
    runner._copier = copier
    runner._forward_decoder = step
    return runner


def _copier() -> device_copy.DeviceCopier:
    return device_copy.DeviceCopier(
        msa_copy_plan(changed_span=True), torch.device("cuda", torch.cuda.current_device())
    )


def test_forward_scopes_metadata_records_to_one_engine():
    dst = torch.zeros(2, 4, dtype=torch.int32, device="cuda")
    host = torch.arange(6, dtype=torch.int32).view(2, 3)
    site = MsaCopySite.BLOCK_TABLE
    copier = _copier()

    def step(inputs, resource_manager, is_dummy=False):
        device_copy.begin()
        assert copy_msa_metadata(site, dst, host)
        assert copier.pending_sites(dst) == [site]
        assert not copy_msa_metadata(site, dst, host)
        device_copy.flush()
        return "outputs"

    assert _runner(step, copier).forward(object(), resource_manager=None) == "outputs"
    assert device_copy.current() is None
    assert torch.equal(dst[:, :3].cpu(), host)
    with device_copy.active(copier):
        assert not copy_msa_metadata(site, dst, host)
    other = _copier()
    with device_copy.active(other):
        assert copy_msa_metadata(site, dst, host)
        assert not copy_msa_metadata(site, dst, host)
    other.metadata_copies.clear()
    with device_copy.active(copier):
        assert not copy_msa_metadata(site, dst, host)
    with device_copy.active(other):
        assert copy_msa_metadata(site, dst, host)


def test_forward_without_a_plan_hides_the_outer_copier():
    def step(inputs, resource_manager, is_dummy=False):
        device_copy.begin()
        assert device_copy.current() is None
        assert not device_copy.is_open()

    outer = _copier()
    with device_copy.active(outer):
        outer.begin()
        _runner(step, None).forward(object(), resource_manager=None)
        assert device_copy.is_active(outer) and device_copy.is_open()
        outer.discard()


def test_a_failed_step_discards_its_pack_and_clears_its_cache(monkeypatch):
    # Inspect an unissued destination without check-mode poisoning.
    monkeypatch.setattr(device_copy, "CHECK_MODE", False)
    copier = _copier()
    dst = torch.zeros(3, dtype=torch.int32, device="cuda")
    values = torch.tensor([7, 8, 9], dtype=torch.int32)
    site = FoldCopySite.SLOTS

    def step(inputs, resource_manager, is_dummy=False):
        device_copy.begin()
        assert copy_msa_metadata(site, dst, values)
        if is_dummy:
            assert dst.tolist() == [0, 0, 0]
            raise _StepFailed("forward failed after staging its inputs")
        device_copy.flush()

    runner = _runner(step, copier)
    with pytest.raises(_StepFailed):
        runner.forward(object(), resource_manager=None, is_dummy=True)
    assert not copier.is_open and len(copier.metadata_copies) == 0
    assert device_copy.current() is None
    assert dst.tolist() == [0, 0, 0]
    runner.forward(object(), resource_manager=None)
    assert dst.tolist() == [7, 8, 9]


class _LogitsProcessor:
    def forward(self, hidden_states, lm_head, attn_metadata, return_context_logits):
        return lm_head(hidden_states) * 2


class _GreedyFallbackModel(torch.nn.Module):
    """The LM head and logits processor the greedy fallback runs eagerly."""

    def __init__(self) -> None:
        super().__init__()
        self.lm_head = torch.nn.Identity()
        self.logits_processor = _LogitsProcessor()


class _ScheduledWithContext:
    """A batch with a context request: greedy tokens cannot serve it."""

    num_context_requests = 1
    generation_requests = ()


def test_greedy_fallback_leaves_the_replayed_graph_outputs_intact():
    runner = object.__new__(DecoderRunner)
    runner._model = _GreedyFallbackModel()
    # max_beam_width is read from the runner config; the fallback reads nothing else from it.
    runner._config = Mock(spec_set=["max_beam_width"], max_beam_width=1)
    runner.sample_in_graph_callable = None
    hidden = torch.ones(2, 4, device="cuda")
    tokens = torch.zeros(2, dtype=torch.int32, device="cuda")
    # The dict a CUDA graph runner returns on every replay of its key.
    graph_outputs = {GREEDY_TOKENS_KEY: tokens, GREEDY_HIDDEN_STATES_KEY: hidden}

    outputs = runner._logits_for_greedy_tokens(_ScheduledWithContext(), graph_outputs)

    assert GREEDY_TOKENS_KEY not in outputs and GREEDY_HIDDEN_STATES_KEY not in outputs
    assert torch.equal(outputs["logits"], hidden * 2)
    # The next replay of the same graph still sees its greedy outputs and takes the fallback again.
    assert graph_outputs == {GREEDY_TOKENS_KEY: tokens, GREEDY_HIDDEN_STATES_KEY: hidden}


class _ScheduledGenerationOnly:
    """A generation-only batch every request of which greedy tokens could serve (greedy_tokens_usable patched)."""

    num_context_requests = 0
    generation_requests = (object(),)


class _ScheduledIdle:
    """An idle attention-DP rank's empty batch."""

    num_context_requests = 0
    generation_requests = ()


@pytest.mark.parametrize("keep", [True, False])
def test_greedy_only_outputs_follow_the_guided_decoder_switch(keep, monkeypatch):
    """With an executor-side guided decoder (keep_greedy_only_outputs False) the batch gets logits; otherwise the
    forward's greedy-only outputs are returned as they are."""
    runner = object.__new__(DecoderRunner)
    runner._model = _GreedyFallbackModel()
    runner._config = Mock(spec_set=["max_beam_width"], max_beam_width=1)
    runner.sample_in_graph_callable = None
    runner.keep_greedy_only_outputs = keep
    monkeypatch.setattr(decoder_runner_module, "greedy_tokens_usable", lambda request: True)
    hidden = torch.ones(2, 4, device="cuda")
    tokens = torch.zeros(2, dtype=torch.int32, device="cuda")
    graph_outputs = {GREEDY_TOKENS_KEY: tokens, GREEDY_HIDDEN_STATES_KEY: hidden}

    outputs = runner._logits_for_greedy_tokens(_ScheduledGenerationOnly(), graph_outputs)

    if keep:
        assert outputs is graph_outputs and "logits" not in outputs
    else:
        assert torch.equal(outputs["logits"], hidden * 2)


def test_an_idle_batch_gets_logits_for_its_dummy_row():
    """An empty batch (an idle attention-DP rank's dummy row) never keeps greedy-only outputs."""
    runner = object.__new__(DecoderRunner)
    runner._model = _GreedyFallbackModel()
    runner._config = Mock(spec_set=["max_beam_width"], max_beam_width=1)
    runner.sample_in_graph_callable = None
    hidden = torch.ones(1, 4, device="cuda")
    tokens = torch.zeros(1, dtype=torch.int32, device="cuda")
    outputs = runner._logits_for_greedy_tokens(
        _ScheduledIdle(), {GREEDY_TOKENS_KEY: tokens, GREEDY_HIDDEN_STATES_KEY: hidden}
    )
    assert torch.equal(outputs["logits"], hidden * 2)
