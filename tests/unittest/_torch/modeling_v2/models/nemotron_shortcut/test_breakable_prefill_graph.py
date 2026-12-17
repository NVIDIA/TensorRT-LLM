# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for breakable prefill CUDA graph support on ShortcutForCausalLM."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder as decoder_mod
from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._features import AdvancedFeature
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import (
    ShortcutDecoder,
    ShortcutForCausalLM,
    _use_breakable_prefill,
)
from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend, TorchLlmArgs

pytestmark = pytest.mark.cpu_only


def test_breakable_prefill_env_evaluated_dynamically(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TLLM_SHORTCUT_BREAKABLE_PREFILL", raising=False)
    monkeypatch.delenv("FORCE_DETERMINISTIC", raising=False)
    assert _use_breakable_prefill() is True

    monkeypatch.setenv("TLLM_SHORTCUT_BREAKABLE_PREFILL", "0")
    assert _use_breakable_prefill() is False

    monkeypatch.setenv("TLLM_SHORTCUT_BREAKABLE_PREFILL", "1")
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    assert _use_breakable_prefill() is False


def test_prefill_and_decode_target_feature_support(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TLLM_SHORTCUT_BREAKABLE_PREFILL", raising=False)
    monkeypatch.delenv("FORCE_DETERMINISTIC", raising=False)
    config = ModelConfig(pretrained_config=NemotronShortcutTextConfig())
    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
    )
    refusals, warnings = AdvancedFeature.partition_gaps(ShortcutForCausalLM, config, args)
    assert refusals == []
    assert warnings == []


def test_replay_hook_and_break_tail_zeroing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify replay hook refreshes metadata across live==0 / live>0 and breaks zero padded rows."""
    bind_calls: list[object] = []
    attn_step_calls: list[tuple[int, bool]] = []

    monkeypatch.setattr(
        decoder_mod,
        "attention_step_args",
        lambda md, n_rows, decode: attn_step_calls.append((n_rows, decode)) or {"n_rows": n_rows},
    )
    monkeypatch.setattr(decoder_mod, "prepare_gdp_step", lambda md, n_rows: ("gdp", n_rows))
    monkeypatch.setattr(
        decoder_mod,
        "gdp_mixer",
        lambda core, p, x, md, layer_idx, step, projection=None, out_buf=None: torch.full(
            (x.shape[0], 4), float(layer_idx + 1)
        ),
    )

    core = ShortcutDecoder.__new__(ShortcutDecoder)
    core._init_bcg_state()
    core._kv_layer = {}
    core._bind_cache_layout = lambda md: bind_calls.append(md) or core._kv_layer.update({0: "kv0"})
    core.index = None
    core.has_gdp = True
    core._layers = [{"id": 0}]
    core.tp_reduce = lambda t: t
    core._attend = lambda kv, p, qkv, iq, step, md, plan, layer_idx: (
        torch.full((qkv.shape[0], 6), 3.0),
        None,
    )

    holder = ShortcutForCausalLM.__new__(ShortcutForCausalLM)
    holder.__dict__["model"] = core

    # 1. Idle rank (live == 0): skips _bind_cache_layout and zeroes entire output buffers.
    md0 = SimpleNamespace(num_tokens=0, num_contexts=0)
    holder.prepare_breakable_cuda_graph_replay({"attn_metadata": md0})
    assert bind_calls == []
    assert core._bcg_live == 0
    assert core._bcg_step is None and core._bcg_gdp_step is None
    g_buf = torch.ones((8, 4))
    a_buf = torch.ones((8, 6))
    core._bcg_gdp_break(0, torch.zeros((8, 4)), g_buf)
    core._bcg_attn_break(0, torch.zeros((8, 6)), torch.zeros((8, 6)), a_buf)
    assert torch.equal(g_buf, torch.zeros((8, 4)))
    assert torch.equal(a_buf, torch.zeros((8, 6)))

    # 2. Clearing _bcg_prepped ensures direct replay refreshes metadata cleanly.
    core._bcg_prepped = False
    md1 = SimpleNamespace(num_tokens=3, num_contexts=1)
    holder.prepare_breakable_cuda_graph_replay({"attn_metadata": md1})
    assert len(bind_calls) == 1
    assert core._bcg_live == 3
    assert core._bcg_step == {"n_rows": 3}
    assert core._bcg_gdp_step == ("gdp", 3)
    assert attn_step_calls == [(3, False)]

    g_buf.fill_(9.0)
    a_buf.fill_(9.0)
    core._bcg_gdp_break(0, torch.zeros((8, 4)), g_buf)
    core._bcg_attn_break(0, torch.zeros((8, 6)), torch.zeros((8, 6)), a_buf)
    assert torch.equal(g_buf[:3], torch.full((3, 4), 1.0))
    assert torch.equal(g_buf[3:], torch.zeros((5, 4)))
    assert torch.equal(a_buf[:3], torch.full((3, 6), 3.0))
    assert torch.equal(a_buf[3:], torch.zeros((5, 6)))


def test_mtp_forward_slices_padded_tokens_and_resets_bcg_prepped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ShortcutForCausalLM.forward slices padded MTP tensors and always clears _bcg_prepped."""
    captured: dict[str, object] = {}

    class _DummyEplb:
        def forward_scope(self):
            import contextlib

            return contextlib.nullcontext()

    class _DummyCore:
        def __init__(self) -> None:
            self.eplb = _DummyEplb()
            self._kv_layer = {0: "kv0"}
            self.index = None
            self.has_gdp = False
            self._bcg_prepped = False

        def __call__(self, *, attn_metadata, input_ids, position_ids, inputs_embeds, lora_params):
            return torch.arange(attn_metadata.padded_num_tokens * 4, dtype=torch.float32).reshape(
                attn_metadata.padded_num_tokens, 4
            )

    monkeypatch.setattr(decoder_mod, "is_in_breakable_cuda_graph", lambda: True)
    monkeypatch.setattr(
        decoder_mod, "attention_step_args", lambda md, n_rows, decode: {"n_rows": n_rows}
    )

    holder = ShortcutForCausalLM.__new__(ShortcutForCausalLM)
    core = _DummyCore()
    holder.__dict__["model"] = core
    holder.__dict__["lm_head"] = object()
    holder.__dict__["draft_model"] = object()
    holder.__dict__["logits_processor"] = lambda h, head, md, gather: h
    holder.__dict__["spec_worker"] = lambda **kw: captured.update(kw) or kw

    md = SimpleNamespace(num_tokens=3, padded_num_tokens=8, num_contexts=1)
    spec_md = SimpleNamespace(gather_ids=torch.tensor([0, 2]))
    input_ids = torch.arange(8, dtype=torch.int32)
    position_ids = torch.arange(8, dtype=torch.int32).unsqueeze(0)

    holder.forward(
        attn_metadata=md,
        input_ids=input_ids,
        position_ids=position_ids,
        spec_metadata=spec_md,
    )
    assert core._bcg_prepped is False
    assert captured["hidden_states"].shape == (3, 4)
    assert captured["input_ids"].shape == (3,)
    assert captured["position_ids"].shape == (1, 3)
    assert ShortcutDecoder.supports_prefill_cuda_graph is True
