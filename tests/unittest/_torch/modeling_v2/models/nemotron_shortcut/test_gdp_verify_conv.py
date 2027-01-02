# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MTP verify convolution each decoder binds, and the GDP mixer's use of it."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch


@pytest.mark.cpu_only
def test_decoders_bind_the_per_step_convolution_unless_a_target_opts_in() -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_10x__default.modeling import (
        ShortcutBf16ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.bf16__sm_90__default.modeling import (
        ShortcutBf16Sm90ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import (
        ShortcutDecoder,
        Sm90ShortcutDecoder,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.gdp import _verify_conv
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_10x__default.modeling import (
        ShortcutMxfp8ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.modeling import (
        ShortcutMxfp8Sm90ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default.modeling import (
        ShortcutNvfp4ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default.modeling import (
        ShortcutNvfp4Sm90ForCausalLM,
        ShortcutNvfp4Sm90Tp4Adp4ForCausalLM,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.causal_conv_verify import (
        causal_conv_verify,
    )

    class OptedIn(Sm90ShortcutDecoder):
        gdp_verify_conv = causal_conv_verify

    # gdp_mixer reads the binding off the decoder instance: a function, not a bound method.
    for cls in (ShortcutDecoder, Sm90ShortcutDecoder):
        assert object.__new__(cls).gdp_verify_conv is _verify_conv, cls.__name__
    # Each routed target binds exactly this op. An SM90 target that opts in to the one-launch
    # SM90 op changes its own entry.
    for target, op in (
        (ShortcutBf16ForCausalLM, _verify_conv),
        (ShortcutMxfp8ForCausalLM, _verify_conv),
        (ShortcutNvfp4ForCausalLM, _verify_conv),
        (ShortcutBf16Sm90ForCausalLM, _verify_conv),
        (ShortcutMxfp8Sm90ForCausalLM, _verify_conv),
        # The NVFP4 SM90 constructors bind the SM90 op where the verify steps are in its domain
        # (test_nvfp4_sm90_family_options.py).
        (ShortcutNvfp4Sm90ForCausalLM, _verify_conv),
        (ShortcutNvfp4Sm90Tp4Adp4ForCausalLM, _verify_conv),
    ):
        assert object.__new__(target.decoder_cls).gdp_verify_conv is op, target.__name__
    assert object.__new__(OptedIn).gdp_verify_conv is causal_conv_verify


def _verify_step(core: Any, width: int, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Mix a decode step of two requests with `width` candidates each; record what ran."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import gdp
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import ShortcutDecoder

    seen = {"update": 0}

    def decode(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        decay: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
        slots: torch.Tensor,
        out: torch.Tensor,
        intermediate: torch.Tensor | None,
        rows: torch.Tensor | None,
        tokens_per_decode: int,
    ) -> None:
        seen.update(q=q, rows=rows, width=tokens_per_decode)
        out.zero_()

    def update(
        x: torch.Tensor, weight: torch.Tensor, state: torch.Tensor, slots: torch.Tensor
    ) -> None:
        seen["update"] += 1

    monkeypatch.setattr(gdp, "gdp_decode", decode)
    monkeypatch.setattr(gdp, "causal_conv_update", update)
    heads, m, dk, dv, batch = 2, 3, 16, 8, 2
    conv = heads * (m * (dv + dk) + dk)
    geometry = dict(gdp_heads=heads, m=m, gdp_dk=dk, gdp_dv=dv, gdp_v=heads * dv, gdp_conv=conv)
    for name, value in geometry.items():
        setattr(core, name, value)
    core.gdp_eps, core.gdp_g_clamp_value = 1e-5, 20.0
    core._apply_rows = ShortcutDecoder._direct_rows
    layer = dict(
        gdp_in=lambda x, out_dtype=None: x,
        gdp_conv=torch.zeros(conv, 4),
        gdp_a_log=torch.zeros(heads),
        gdp_dt_bias=torch.zeros(heads),
        gdp_norm=torch.ones(heads * dv),
    )
    cache = SimpleNamespace(
        conv=torch.zeros(3, conv, 3),
        temporal=torch.zeros(3, heads, dv, dk),
        intermediate_conv_window=torch.zeros(batch, width, conv, 3),
        intermediate_ssm=torch.zeros(batch, width, heads, dv, dk),
    )
    rows = torch.tensor([1, 0], dtype=torch.int32)
    md = SimpleNamespace(
        num_contexts=0,
        seq_lens=torch.full((batch,), width),
        mamba_metadata=SimpleNamespace(state_indices=torch.tensor([2, -1], dtype=torch.int32)),
        kv_cache_manager=SimpleNamespace(
            intermediate_state_indices=rows, mamba_layer_cache=lambda _: cache
        ),
    )
    x = torch.randn(batch * width, heads * dv + conv + (m + 1) * heads).bfloat16()
    gdp.gdp_mixer(core, layer, x, md, 0)
    seen.update(x=x, cache=cache, conv=conv, rows_in=rows, weight=layer["gdp_conv"])
    return seen


@pytest.mark.cpu_only
def test_gdp_mixer_convolves_a_verify_step_with_the_decoder_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A verify step calls the decoder's binding once, and the recurrence reads its result."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import Sm90ShortcutDecoder

    calls = []

    def verify(
        raw: torch.Tensor,
        weight: torch.Tensor,
        cache: Any,
        slots: torch.Tensor,
        intermediate_rows: torch.Tensor,
        width: int,
    ) -> torch.Tensor:
        calls.append((raw, weight, cache, slots, intermediate_rows, width))
        convolved = torch.arange(raw.numel(), dtype=torch.float32).reshape(raw.shape)
        return convolved.to(raw.dtype)

    class OptedIn(Sm90ShortcutDecoder):
        gdp_verify_conv = staticmethod(verify)

    seen = _verify_step(object.__new__(OptedIn), 3, monkeypatch)
    assert len(calls) == 1 and seen["update"] == 0
    raw, weight, cache, slots, rows, width = calls[0]
    gdp_v, conv = 2 * 8, seen["conv"]
    assert torch.equal(raw, seen["x"][:, gdp_v : gdp_v + conv]) and width == 3
    assert weight is seen["weight"] and cache is seen["cache"]
    assert torch.equal(rows, seen["rows_in"])
    assert slots.tolist() == [2, -1]
    # The queries the recurrence reads are the binding's convolved rows.
    expected = torch.arange(raw.numel(), dtype=torch.float32).reshape(raw.shape).bfloat16()
    assert torch.equal(seen["q"], expected[:, -2 * 16 :].reshape(-1, 2, 16))
    assert seen["rows"] is rows and seen["width"] == 3


@pytest.mark.cpu_only
def test_plain_decode_keeps_the_one_token_update(monkeypatch: pytest.MonkeyPatch) -> None:
    """One candidate per request commits its token in place and never reaches the binding."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import Sm90ShortcutDecoder

    def verify(*args: object) -> torch.Tensor:
        raise AssertionError("a plain decode step must not run the verify convolution")

    class OptedIn(Sm90ShortcutDecoder):
        gdp_verify_conv = staticmethod(verify)

    seen = _verify_step(object.__new__(OptedIn), 1, monkeypatch)
    assert seen["update"] == 1 and seen["rows"] is None and seen["width"] == 1
