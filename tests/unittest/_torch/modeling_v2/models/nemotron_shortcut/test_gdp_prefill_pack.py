# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The GDP prefill layout and recurrence each decoder binds, and the GDP mixer's use of them."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch


def _decoders() -> tuple[tuple[type, ...], tuple[type, ...]]:
    """The family decoders and the SM10x target decoders, then the SM90 target decoders."""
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
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_10x__default.modeling import (
        Mxfp8Decoder,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.modeling import (
        Mxfp8Sm90Decoder,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default.modeling import (
        Nvfp4Decoder,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default.modeling import (
        Nvfp4Sm90Decoder,
        Nvfp4Sm90Tp4Adp4Decoder,
    )

    family = (ShortcutDecoder, Sm90ShortcutDecoder)
    blackwell = (ShortcutBf16ForCausalLM.decoder_cls, Mxfp8Decoder, Nvfp4Decoder)
    hopper = (
        ShortcutBf16Sm90ForCausalLM.decoder_cls,
        Mxfp8Sm90Decoder,
        Nvfp4Sm90Decoder,
        Nvfp4Sm90Tp4Adp4Decoder,
    )
    return (*family, *blackwell), hopper


def _assert_same_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    bits = {2: torch.int16, 4: torch.int32}[actual.element_size()]
    assert torch.equal(actual.contiguous().view(bits), expected.contiguous().view(bits))


@pytest.mark.cpu_only
def test_decoders_bind_the_pytorch_layout_unless_a_target_opts_in() -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import Sm90ShortcutDecoder
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.gdp import pack_substeps
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_pack import gdp_pack

    class OptedIn(Sm90ShortcutDecoder):
        gdp_prefill_pack = gdp_pack

    others, hopper = _decoders()
    bf16, mxfp8, *nvfp4 = hopper
    # gdp_mixer reads the binding off the decoder instance. Each routed target binds exactly this
    # layout; an SM90 target that opts in to the SM90 copy kernel changes its own entry.
    for cls in (*others, bf16, mxfp8):
        assert object.__new__(cls).gdp_prefill_pack is pack_substeps, cls.__name__
    # Both NVFP4 SM90 decoders bind the SM90 copy kernel, which gives the bits of
    # `pack_substeps`. The mixer reads it only for a bound recurrence.
    for cls in nvfp4:
        assert object.__new__(cls).gdp_prefill_pack is gdp_pack, cls.__name__
    assert object.__new__(OptedIn).gdp_prefill_pack is gdp_pack


@pytest.mark.cpu_only
def test_decoders_bind_the_recurrence_unless_a_target_opts_in() -> None:
    """The family and SM10x decoders keep `gdp_recurrent`. The recurrence of each SM90 target is
    the entry of `_CHUNK_SM90_TARGETS` in `test_sm90_prefill_route.py`."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import Sm90ShortcutDecoder
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp import gdp_recurrent
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_chunk_prefill import (
        gdp_chunk_prefill,
    )

    class OptedIn(Sm90ShortcutDecoder):
        gdp_prefill_recurrence = gdp_chunk_prefill

    others, _ = _decoders()
    for cls in others:
        assert object.__new__(cls).gdp_prefill_recurrence is gdp_recurrent, cls.__name__
    assert object.__new__(OptedIn).gdp_prefill_recurrence is gdp_chunk_prefill


@pytest.mark.cpu_only
def test_gdp_mixer_packs_prefill_with_the_decoder_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    """On a prefill step the bound recurrence reads the values of the bound layout. The mixer
    normalizes the recurrence's output for the last substep of each token."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import gdp
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import (
        ShortcutDecoder,
        Sm90ShortcutDecoder,
    )

    packed: list[tuple[torch.Tensor, ...]] = []
    read: list[dict[str, torch.Tensor]] = []
    returned: list[torch.Tensor] = []
    normed: list[torch.Tensor] = []

    def pack(*args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # Values other than those of the family layout, so that a recurrence which reads the
        # family layout fails the check below.
        packed.append(tuple(t + 1 for t in gdp.pack_substeps(*args)))
        return packed[-1]

    def recurrent(**kwargs: torch.Tensor) -> torch.Tensor:
        read.append(kwargs)
        v = kwargs["v"]
        returned.append(torch.arange(v.numel(), dtype=torch.float32).reshape(v.shape).to(v.dtype))
        return returned[-1]

    def convolve(
        x: torch.Tensor,
        weight: torch.Tensor,
        state: torch.Tensor,
        bounds: torch.Tensor,
        slots: torch.Tensor,
        resumed: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        out.copy_(x)

    def gated_norm(
        x: torch.Tensor,
        gate: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        normed.append(x)
        return gate.new_zeros(gate.shape)

    monkeypatch.setattr(gdp, "causal_conv_prefill", convolve)
    monkeypatch.setattr(gdp, "gdp_gated_rmsnorm", gated_norm)

    class OptedIn(Sm90ShortcutDecoder):
        gdp_prefill_pack = staticmethod(pack)
        gdp_prefill_recurrence = staticmethod(recurrent)

    heads, m, dk, dv, tokens = 2, 3, 16, 8, 5
    conv = heads * (m * (dv + dk) + dk)
    core = object.__new__(OptedIn)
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
    starts = torch.tensor([0, 2, tokens])
    md = SimpleNamespace(
        num_contexts=2,
        num_ctx_tokens=tokens,
        seq_lens=torch.tensor([2, 3]),
        mamba_metadata=SimpleNamespace(
            state_indices=torch.tensor([1, 0], dtype=torch.int32),
            query_start_loc=starts.int(),
            query_start_loc_long=starts,
            has_initial_states=torch.tensor([False, True]),
        ),
        kv_cache_manager=SimpleNamespace(
            mamba_layer_cache=lambda _: SimpleNamespace(
                conv=torch.zeros(2, conv, 3), temporal=torch.zeros(2, heads, dv, dk)
            )
        ),
    )
    x = torch.randn(tokens, heads * dv + conv + (m + 1) * heads).bfloat16()
    gdp.gdp_mixer(core, layer, x, md, 0)
    assert len(packed) == len(read) == len(normed) == 1
    for name, tensor in zip(("q", "k", "v", "g", "beta"), packed[0]):
        _assert_same_bits(read[0][name], tensor.unsqueeze(0))
    # Only the last substep of each token reads its query.
    _assert_same_bits(normed[0], returned[0].squeeze(0).unflatten(0, (tokens, m))[:, -1])
