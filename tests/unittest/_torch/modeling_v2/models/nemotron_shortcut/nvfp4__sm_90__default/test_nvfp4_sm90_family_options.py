# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the SM90 family options that the NVFP4 SM90 ModelCore selects.

They check each selection, and the decoder methods whose family versions a selection relies
on.
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default import (
    modeling as nvfp4_modeling,
)

pytestmark = pytest.mark.cpu_only

_DECODER = nvfp4_modeling.Nvfp4Sm90Decoder
#: The decoder that applies the load-time switches.
_SWITCHED = nvfp4_modeling.Nvfp4Sm90Tp4Adp4Decoder
_SM90 = dec_mod.Sm90ShortcutDecoder

_INDEX_SCORES_SWITCH = "TRTLLM_SHORTCUT_SM90_NVFP4_INDEX_SCORES"
_RELU2_SWITCH = "TRTLLM_SHORTCUT_SM90_NVFP4_RELU2"
#: The load-time switches that the ModelCore constructors read.
_LOAD_SWITCHES = (
    "TRTLLM_SHORTCUT_SM90_NVFP4_MARLIN",
    "TRTLLM_SHORTCUT_SM90_FP8_SMALL_M",
    "TRTLLM_SHORTCUT_SM90_NVFP4_TC_DENSE",
    "TRTLLM_SHORTCUT_SM90_NVFP4_WGMMA_MOE",
    _INDEX_SCORES_SWITCH,
    _RELU2_SWITCH,
    "TRTLLM_SHORTCUT_SM90_NVFP4_LARGE_M_DENSE",
)
_SWITCH_VALUES = pytest.mark.parametrize("value", [None, "0", "1"], ids=["unset", "off", "on"])


def _set_only(monkeypatch: pytest.MonkeyPatch, name: str, value: str | None) -> None:
    """Clear every load-time switch and FORCE_DETERMINISTIC, then set `name` to `value` unless it
    is None."""
    for switch in (*_LOAD_SWITCHES, "FORCE_DETERMINISTIC"):
        monkeypatch.delenv(switch, raising=False)
    if value is not None:
        monkeypatch.setenv(name, value)


def _model_config(index_topk: int | None = None) -> SimpleNamespace:
    """A stand-in of the `ModelConfig` fields that the constructor reads before the family
    constructor, which the tests replace."""
    quant_mode = SimpleNamespace(has_fp4_kv_cache=lambda: True)
    return SimpleNamespace(
        quant_config=SimpleNamespace(quant_mode=quant_mode),
        pretrained_config=SimpleNamespace(index_topk=index_topk),
    )


def _set_step_limits(
    decoder: Any, max_batch_size: int | None = None, max_draft_len: int = 0, channels: int = 0
) -> None:
    """Set the step limits that the family constructor sets: `max_batch_size`, `max_draft_len`
    and the GDP convolution channels of a rank."""
    decoder._max_batch_size = max_batch_size
    decoder._max_draft_len = max_draft_len
    decoder.gdp_conv = channels


def _keeps_family_methods(names: tuple[str, ...]) -> None:
    for cls in (_DECODER, _SWITCHED):
        for name in names:
            assert getattr(cls, name) is getattr(_SM90, name), (cls.__name__, name)


def test_keeps_the_family_moe_and_mlp_methods() -> None:
    """Both classes keep the family MoE path, its expert selection and its MLP. The routed experts
    run on the family's MoE stream beside the mixer and the shared experts; that only the routed
    expert op gets the Marlin lock buffer and the TC workspace is checked on the bound views
    (test_nvfp4_sm90_marlin_plan.py, `test_marlin_expert_op_binding`). The activation switch binds
    its kernel on the instance (test_nvfp4_sm90_relu2_switch.py)."""
    _keeps_family_methods(
        ("moe", "_moe_routed_tp_local", "_moe_routed_dep_nccl", "_call_experts", "_route", "_mlp")
    )


def test_only_the_tp4_adp4_classes_read_the_load_time_switches() -> None:
    """The class of the other deployments applies no load-time switch; it reads a set switch only
    to log that the switch has no effect. The classes that routing returns for attention TP4 and
    DP4 build the decoder that applies them (test_nvfp4_sm90_small_m_plan.py,
    `test_switches_take_effect_only_in_the_tp4_adp4_decoder`)."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default import (
        multimodal as nvfp4_multimodal,
    )

    assert _DECODER.load_time_switches is False and _SWITCHED.load_time_switches is True
    for target, decoder in (
        (nvfp4_modeling.ShortcutNvfp4Sm90ForCausalLM, _DECODER),
        (nvfp4_multimodal.ShortcutNvfp4Sm90ForConditionalGenerationV2.llm_class, _DECODER),
        (nvfp4_modeling.ShortcutNvfp4Sm90Tp4Adp4ForCausalLM, _SWITCHED),
        (nvfp4_multimodal.ShortcutNvfp4Sm90Tp4Adp4ForConditionalGenerationV2.llm_class, _SWITCHED),
    ):
        assert target.decoder_cls is decoder, target.__name__


def test_binds_the_bitwise_equal_sm90_kernels() -> None:
    """The GDP prefill layout takes the SM90 kernel. The index top-k order and the MTP verify
    convolution keep the family ops on the class; the constructor binds their SM90 kernels in
    the domain of each kernel (`test_binds_the_sm90_kernels_in_their_domains`)."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_pack import gdp_pack

    family = dec_mod.ShortcutDecoder
    # gdp_mixer reads the binding off the decoder instance.
    assert object.__new__(_DECODER).gdp_prefill_pack is gdp_pack
    assert _DECODER.index_topk_op is family.index_topk_op
    assert object.__new__(_DECODER).gdp_verify_conv is family.gdp_verify_conv


def test_binds_the_chunked_gdp_prefill() -> None:
    """Long GDP prefill steps take the SM90 chunked recurrence only in `Nvfp4Sm90Tp4Adp4Decoder`.
    That class adds only this binding and the load-time switches, and the class of the other
    deployments keeps `gdp_recurrent`. Under FORCE_DETERMINISTIC=1 the family constructor, which
    both constructors call, keeps `gdp_recurrent` (test_decoder_math)."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp import gdp_recurrent
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_chunk_prefill import (
        gdp_chunk_prefill,
    )

    chunked = nvfp4_modeling.Nvfp4Sm90Tp4Adp4Decoder
    assert nvfp4_modeling.ShortcutNvfp4Sm90ForCausalLM.decoder_cls is _DECODER
    assert nvfp4_modeling.ShortcutNvfp4Sm90Tp4Adp4ForCausalLM.decoder_cls is chunked
    assert dec_mod.ShortcutDecoder.gdp_prefill_recurrence is gdp_recurrent
    # gdp_mixer reads the binding off the decoder instance: the op itself, not a bound method.
    assert object.__new__(_DECODER).gdp_prefill_recurrence is gdp_recurrent
    assert chunked.__bases__ == (_DECODER,)
    assert {name for name in vars(chunked) if not name.startswith("__")} == {
        "gdp_prefill_recurrence",
        "load_time_switches",
    }
    assert vars(chunked)["gdp_prefill_recurrence"] is gdp_chunk_prefill
    assert object.__new__(chunked).gdp_prefill_recurrence is gdp_chunk_prefill


def test_keeps_the_family_defaults_that_change_results() -> None:
    """The SM90 index scores sum in another order; the ModelCore class keeps the default, and
    only a load-time switch replaces it."""
    family = dec_mod.ShortcutDecoder
    assert _DECODER.index_scores_op is family.index_scores_op


@_SWITCH_VALUES
@pytest.mark.parametrize("cls", (_DECODER, _SWITCHED), ids=("default", "tp4_adp4"))
def test_index_scores_switch(monkeypatch: pytest.MonkeyPatch, cls: type, value: str | None) -> None:
    """With TRTLLM_SHORTCUT_SM90_NVFP4_INDEX_SCORES=1 the family constructor, which builds the
    index state, reads the SM90 index scores op off `Nvfp4Sm90Tp4Adp4Decoder`; otherwise the
    family's op. `Nvfp4Sm90Decoder` keeps the family's op and warns once that the switch has no
    effect."""
    _set_only(monkeypatch, _INDEX_SCORES_SWITCH, value)
    warned: list[str] = []
    monkeypatch.setattr(
        nvfp4_modeling.logger, "warning_once", lambda msg, *a, **k: warned.append(msg)
    )
    reads: list[object] = []

    def family_constructor(self: object, model_config: object) -> None:
        reads.append(getattr(self, "index_scores_op", None))
        _set_step_limits(self)

    monkeypatch.setattr(_SM90, "__init__", family_constructor)
    monkeypatch.setattr(nvfp4_modeling, "plan_weights", lambda model_config, **kwargs: ({}, {}, {}))
    decoder = cls(_model_config())

    family = dec_mod.ShortcutDecoder
    ignored = value == "1" and cls is _DECODER
    assert len(warned) == (1 if ignored else 0)
    if ignored:
        assert _INDEX_SCORES_SWITCH in warned[0] and "TP4" in warned[0]
    if value == "1" and cls is _SWITCHED:
        from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_scores_sm90 import (
            index_scores_sm90,
        )

        expected = index_scores_sm90
    else:
        expected = family.index_scores_op
    # The op itself, not a bound method.
    assert len(reads) == 1 and reads[0] is expected
    assert decoder.index_scores_op is expected


@pytest.mark.parametrize(
    "switch", (_INDEX_SCORES_SWITCH, _RELU2_SWITCH), ids=("index_scores", "relu2")
)
def test_force_deterministic_refuses_the_kernel_switches(
    monkeypatch: pytest.MonkeyPatch, switch: str
) -> None:
    """Under FORCE_DETERMINISTIC=1 the index scores and ReLU2 switches have no effect on the
    decoder that applies them. The family constructor reads the family index scores op. The MLP
    runs the family code and no SM90 kernel. The load warns once why."""
    _set_only(monkeypatch, switch, "1")
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    warned: list[str] = []
    monkeypatch.setattr(
        nvfp4_modeling.logger, "warning_once", lambda msg, *a, **k: warned.append(msg)
    )
    calls: list[str] = []
    reads: list[object] = []

    def family_constructor(self: Any, model_config: Any) -> None:
        reads.append(getattr(self, "index_scores_op", None))
        # A geometry that the ReLU2 kernel takes.
        self.dtype, self.clamp = torch.bfloat16, 8.0
        _set_step_limits(self)

    def record(name: str) -> Callable[..., object]:
        def call(*args: Any, **kwargs: Any) -> object:
            calls.append(name)
            return name

        return call

    monkeypatch.setattr(_SM90, "__init__", family_constructor)
    monkeypatch.setattr(_SM90, "_mlp", record("family_mlp"), raising=False)
    monkeypatch.setattr(nvfp4_modeling, "nvfp4_sm90_clamped_relu2", record("relu2_kernel"))
    monkeypatch.setattr(nvfp4_modeling, "plan_weights", lambda model_config, **kwargs: ({}, {}, {}))
    decoder = _SWITCHED(_model_config())
    decoder._adapted_mm = lambda x, *args, **kwargs: x

    family = dec_mod.ShortcutDecoder.index_scores_op
    assert len(reads) == 1 and reads[0] is family and decoder.index_scores_op is family
    x = torch.zeros(3, 8)
    identity = dec_mod.ShortcutDecoder._identity_reduce
    assert decoder._mlp(x, None, None, identity) == "family_mlp"
    assert calls == ["family_mlp"]
    assert decoder.relu2_kernel is False
    assert len(warned) == 1 and "FORCE_DETERMINISTIC=1" in warned[0] and switch in warned[0]


#: The GDP convolution channels of the NVFP4 checkpoint on a rank: each of its 40 GDP heads
#: convolves three 64-wide value rows, three 128-wide key rows and one 128-wide query row. A rank
#: holds all 40 heads under attention DP4 and 10 under attention TP4.
_ADP4_CHANNELS = 40 * (3 * 64 + 4 * 128)
_TP4_CHANNELS = _ADP4_CHANNELS // 4


@pytest.mark.parametrize("cls", (_DECODER, _SWITCHED), ids=("default", "tp4_adp4"))
@pytest.mark.parametrize(
    ("index_topk", "max_batch_size", "max_draft_len", "channels", "sm90_index", "sm90_conv"),
    [
        # The checkpoint's top-k, 2048, with the step limits of its attention TP4 deployment
        # (MTP with 4 drafts) and attention DP4 deployments (MTP with 5 drafts).
        (2048, 64, 4, _TP4_CHANNELS, True, True),
        (2048, 32, 5, _ADP4_CHANNELS, True, True),
        (2048, 64, 5, _ADP4_CHANNELS, True, True),
        (4096, 1024, 15, 32768, True, True),
        (32, 1, 0, 1, True, True),
        (16, 64, 4, _TP4_CHANNELS, False, True),
        (48, 64, 4, _TP4_CHANNELS, False, True),
        (8192, 64, 4, _TP4_CHANNELS, False, True),
        (None, 64, 4, _TP4_CHANNELS, False, True),
        (2048, 1025, 4, _TP4_CHANNELS, True, False),
        (2048, 64, 16, _TP4_CHANNELS, True, False),
        (2048, 64, 4, 32769, True, False),
        (2048, None, 4, _TP4_CHANNELS, True, False),
    ],
    ids=[
        "tp4-checkpoint_recipe",
        "adp4-checkpoint_recipe_batch_32",
        "adp4-checkpoint_recipe_batch_64",
        "domain_upper_bounds",
        "domain_lower_bounds",
        "index_topk_16",
        "index_topk_48",
        "index_topk_8192",
        "no_index_topk",
        "max_batch_size_1025",
        "max_draft_len_16",
        "conv_channels_32769",
        "unknown_max_batch_size",
    ],
)
def test_binds_the_sm90_kernels_in_their_domains(
    monkeypatch: pytest.MonkeyPatch,
    cls: type,
    index_topk: int | None,
    max_batch_size: int | None,
    max_draft_len: int,
    channels: int,
    sm90_index: bool,
    sm90_conv: bool,
) -> None:
    """Both constructors bind each SM90 kernel with the bits of the family op only in its domain.

    `index_topk_rows_sm90` takes a top-k that is a power of two from 32 to 4096. The family
    constructor reads the op when it builds the index state. `causal_conv_verify` takes at most
    1024 requests of at most 16 tokens of at most 32768 channels. A verify step holds at most
    `max_batch_size` requests of `max_draft_len + 1` tokens. Outside a domain, without a top-k or
    without a known `max_batch_size`, the decoder keeps the family op. The checkpoint stays in both
    domains with the step limits of its attention TP4 and DP4 deployments.
    """
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_topk_rows_sm90 import (
        index_topk_rows_sm90,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.causal_conv_verify import (
        causal_conv_verify,
    )

    _set_only(monkeypatch, _INDEX_SCORES_SWITCH, None)
    reads: list[object] = []

    def family_constructor(self: object, model_config: object) -> None:
        reads.append(self.index_topk_op)
        _set_step_limits(self, max_batch_size, max_draft_len, channels)

    monkeypatch.setattr(_SM90, "__init__", family_constructor)
    monkeypatch.setattr(nvfp4_modeling, "plan_weights", lambda model_config, **kwargs: ({}, {}, {}))
    decoder = cls(_model_config(index_topk))

    family = dec_mod.ShortcutDecoder
    index_op = index_topk_rows_sm90 if sm90_index else family.index_topk_op
    # The ops themselves, not methods bound to the decoder.
    assert reads == [index_op] and decoder.index_topk_op is index_op
    assert decoder.gdp_verify_conv is (causal_conv_verify if sm90_conv else family.gdp_verify_conv)


def test_domain_copies_match_the_ops() -> None:
    """The ModelCore's copies of the private domain constants of the SM90 ops equal them."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention import (
        index_topk_rows_sm90,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm import (
        gdp_chunk_prefill,
        gdp_pack,
    )

    assert nvfp4_modeling._INDEX_TOPK_RANGE == (
        index_topk_rows_sm90._MIN_TOPK,
        index_topk_rows_sm90._MAX_TOPK,
    )
    for module in (gdp_pack, gdp_chunk_prefill):
        geometry = tuple(module._CHECKPOINT[name] for name in ("m", "dk", "dv"))
        assert nvfp4_modeling._GDP_CHECKPOINT == geometry, module.__name__
