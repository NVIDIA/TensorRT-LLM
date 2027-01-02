# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the Marlin layout plan of the NVFP4 SM90 ModelCore.

They cover the load-time switches, the step limit of the Marlin layout with attention data
parallelism, the load log of a refusal after a selection, the expert workspaces and the WGMMA
config that the ModelCore binds for each layout, which projections take the Marlin layout, the
declared Marlin parameter layouts, the plain-torch Marlin decoder that the op references use,
the Marlin load of sharded checkpoint windows and EPLB slots with its global-scale check, the
shape limits of the TC and WGMMA expert kernels, the pairs per block of the WGMMA kernels,
and the size of the TC expert workspace.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.manifest import (
    WeightLayout,
    build_manifest,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default import (
    modeling as nvfp4_modeling,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default import (
    ops as nvfp4_ops,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default import (
    weights as nvfp4_weights,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm import nvfp4_marlin
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.nvfp4_marlin import (
    _dequant_marlin_nvfp4_2d,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.nvfp4_w4a16 import (
    _dequant_linear_reference,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.common import (
    marlin_nvfp4_scale_transform,
    marlin_nvfp4_weight_transform,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig
from tensorrt_llm.quantization.utils import marlin_utils

pytestmark = pytest.mark.cpu_only

_SWITCH = "TRTLLM_SHORTCUT_SM90_NVFP4_MARLIN"
_WGMMA_SWITCH = "TRTLLM_SHORTCUT_SM90_NVFP4_WGMMA_MOE"
_LARGE_M_SWITCH = "TRTLLM_SHORTCUT_SM90_NVFP4_LARGE_M_DENSE"
_RELU2_SWITCH = "TRTLLM_SHORTCUT_SM90_NVFP4_RELU2"
_LOAD_TIME_SWITCHES = (
    _SWITCH,
    "TRTLLM_SHORTCUT_SM90_FP8_SMALL_M",
    "TRTLLM_SHORTCUT_SM90_NVFP4_TC_DENSE",
    _WGMMA_SWITCH,
    "TRTLLM_SHORTCUT_SM90_NVFP4_INDEX_SCORES",
    _RELU2_SWITCH,
    _LARGE_M_SWITCH,
)
#: The decoder that applies the load-time switches.
_DECODER = nvfp4_modeling.Nvfp4Sm90Tp4Adp4Decoder


def _no_device_query(*args: object) -> None:
    raise AssertionError("the Marlin switch queried the device before checking CUDA")


def _cpu_stream(priority: int = 0) -> SimpleNamespace:
    """Stand in for a CUDA stream that the ModelCore creates at load, such as the stream of
    the routed experts."""
    return SimpleNamespace(priority=priority)


@pytest.mark.parametrize(
    ("switch", "deterministic", "cuda", "capability", "ops", "expected"),
    [
        (None, None, True, (9, 0), True, False),
        ("0", None, True, (9, 0), True, False),
        ("1", "1", True, (9, 0), True, False),
        ("1", None, False, None, True, False),
        ("1", None, True, (10, 0), True, False),
        ("1", None, True, (9, 0), False, False),
        ("1", None, True, (9, 0), True, True),
    ],
    ids=[
        "unset",
        "off",
        "deterministic",
        "no-cuda",
        "not-sm90",
        "no-marlin-ops",
        "sm90-with-ops",
    ],
)
def test_marlin_switch(
    monkeypatch: pytest.MonkeyPatch,
    switch: str | None,
    deterministic: str | None,
    cuda: bool,
    capability: tuple[int, int] | None,
    ops: bool,
    expected: bool,
) -> None:
    for name, value in ((_SWITCH, switch), ("FORCE_DETERMINISTIC", deterministic)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        _no_device_query if capability is None else lambda *args: capability,
    )
    monkeypatch.setattr(nvfp4_modeling, "has_marlin_nvfp4", lambda: ops)
    assert (nvfp4_modeling._marlin_requested() and nvfp4_modeling._marlin_available()) is expected


def _nvfp4_model_config(disable_finalize_fusion: bool) -> ModelConfig:
    """A one-rank NVFP4 recipe with an FP8 index and head, and Marlin-eligible expert banks."""
    cfg = NemotronShortcutTextConfig(
        architectures=[NemotronShortcutTextConfig.causal_lm_architecture],
        dtype=torch.bfloat16,
        vocab_size=64,
        hidden_size=32,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        index_topk=16,
        index_head_dim=32,
        gdp_num_heads=4,
        gdp_num_groups=4,
        gdp_head_dim=32,
        gdp_key_head_dim=32,
        n_routed_experts=4,
        num_experts_per_tok=2,
        # The up and down banks are [4, 128, 128], multiples of the Marlin tiles.
        moe_intermediate_size=128,
        moe_shared_expert_intermediate_size=128,
        moe_latent_size=128,
        block_types=["shortcut_moe_gdp", "shortcut_moe_attn"],
        residual_in_fp32=True,
        moe_router_bias_space="logit",
        gdp_g_clamp_value=20.0,
    )
    mapping = Mapping(world_size=1, rank=0, tp_size=1)
    quant = dict(quant_algo=QuantAlgo.MIXED_PRECISION, kv_cache_quant_algo=QuantAlgo.NVFP4)
    layout = WeightLayout.from_config(
        ModelConfig(pretrained_config=cfg, mapping=mapping, quant_config=QuantConfig(**quant))
    )
    manifest = build_manifest(layout)
    excluded: list[str] = []
    recipe: dict[str, QuantConfig] = {"lm_head": QuantConfig(quant_algo="FP8")}
    for name in layout.matrix_shapes():
        sources = {key for key, *_ in manifest[name]}
        if name.endswith("_router"):
            excluded.extend(key.removesuffix(".weight") for key in sources)
            continue
        for key in sources:
            recipe[key.rsplit(".", 1)[0]] = (
                QuantConfig(quant_algo="FP8")
                if name.endswith("_idx")
                else QuantConfig(quant_algo="NVFP4", group_size=16)
            )
    return ModelConfig(
        pretrained_config=cfg,
        mapping=mapping,
        quant_config=QuantConfig(**quant, exclude_modules=excluded),
        quant_config_dict=recipe,
        moe_disable_finalize_fusion=disable_finalize_fusion,
    )


@pytest.mark.parametrize(
    ("deterministic", "disable_finalize_fusion", "marlin_banks", "tc"),
    [
        (None, False, True, True),
        (None, True, True, False),
        ("1", False, False, False),
    ],
    ids=["marlin", "moe-disable-finalize-fusion", "deterministic"],
)
def test_marlin_expert_op_binding(
    monkeypatch: pytest.MonkeyPatch,
    deterministic: str | None,
    disable_finalize_fusion: bool,
    marlin_banks: bool,
    tc: bool,
) -> None:
    """The ModelCore binds the expert op of each MoE layer to the workspaces of its layout.

    With the switch on, the Marlin banks get the lock buffer and the TC workspace.
    With moe_disable_finalize_fusion the banks keep the Marlin layout but get no TC
    workspace, so every step runs the Marlin kernels and their decode of subnormal block
    scales. FORCE_DETERMINISTIC=1 keeps the linear layout and its batch-invariant
    expert op. The ModelCore is built and bound on the CPU, as for an SM90 GPU that
    registers the Marlin ops.
    """
    monkeypatch.setenv(_SWITCH, "1")
    monkeypatch.delenv("FORCE_MOE_KERNEL_DETERMINISTIC", raising=False)
    if deterministic is None:
        monkeypatch.delenv("FORCE_DETERMINISTIC", raising=False)
    else:
        monkeypatch.setenv("FORCE_DETERMINISTIC", deterministic)
    model_config = _nvfp4_model_config(disable_finalize_fusion)
    sms = 2
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (9, 0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *args: SimpleNamespace(multi_processor_count=sms),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "Stream", _cpu_stream)
    monkeypatch.setattr(nvfp4_modeling, "has_marlin_nvfp4", lambda: True)
    compiled: list[torch.device] = []
    monkeypatch.setattr(nvfp4_modeling, "precompile_tc_experts", compiled.append)

    core = _DECODER(model_config)
    core.build_layer_views()

    moe_layers = [layer for layer in core._layers if "expert_op" in layer]
    assert len(moe_layers) == 2
    for layer in moe_layers:
        expert_op = layer["expert_op"]
        if not marlin_banks:
            assert isinstance(layer["experts_up"], nvfp4_ops.Nvfp4W4A16Projection)
            assert expert_op.func is nvfp4_ops.grouped_nvfp4_w4a16_experts
            assert expert_op.keywords == {"batch_invariant": True}
            continue
        assert isinstance(layer["experts_up"], nvfp4_ops.Nvfp4MarlinExpertBank)
        assert isinstance(layer["experts_down"], nvfp4_ops.Nvfp4MarlinExpertBank)
        assert expert_op.func is nvfp4_ops.grouped_nvfp4_marlin_experts
        assert expert_op.keywords["workspace"] is core.marlin_workspace
        assert core.marlin_workspace.numel() == 4 * sms
        tc_workspace = expert_op.keywords["tc_workspace"]
        if tc:
            assert isinstance(tc_workspace, nvfp4_marlin.Nvfp4MarlinTcMoeWorkspace)
            # The fields are the buffers that memory init gives CUDA storage.
            assert tc_workspace.activation is core.marlin_tc_activation
        else:
            assert tc_workspace is None
    # Only the routed expert op gets the Marlin lock buffer and the TC workspace: no other view,
    # such as a shared-expert projection that runs on the main stream beside it, holds either.
    workspaces = [w for w in (core.marlin_workspace, core.marlin_tc_workspace) if w is not None]
    for views in (*core._layers, getattr(core, "mtp", {})):
        for name, view in views.items():
            if name == "expert_op" or not isinstance(view, partial):
                continue
            assert not any(v is w for v in view.keywords.values() for w in workspaces), name
    assert (core.marlin_workspace is not None) is marlin_banks
    tc_buffers = [name for name, _ in core.named_buffers() if name.startswith("marlin_tc_")]
    assert bool(tc_buffers) is tc
    assert compiled == ([core.marlin_workspace.device] if tc else [])


def _part(name: str, shape: tuple[int, ...], algorithm: str = "NVFP4") -> nvfp4_weights.Projection:
    return nvfp4_weights.Projection(
        name=name, source=f"model.{name}.weight", algorithm=algorithm, shape=shape, windows=[]
    )


@pytest.mark.parametrize(
    ("num_tokens", "topk", "inter", "latent", "expected"),
    [
        (64, 2, 128, 128, True),
        (65, 2, 128, 128, False),
        (64, 16, 128, 128, True),
        (41, 25, 128, 128, False),
        (8, 2, 192, 64, True),
        (8, 2, 160, 128, False),
        (8, 2, 128, 96, False),
    ],
    ids=[
        "64-tokens",
        "65-tokens",
        "1024-pairs",
        "1025-pairs",
        "64-multiples",
        "inter-not-64-multiple",
        "latent-not-64-multiple",
    ],
)
def test_tc_expert_shape_limits(
    num_tokens: int, topk: int, inter: int, latent: int, expected: bool
) -> None:
    """The expert op runs the TC kernels only inside their shape limits.

    Above 1024 pairs the pair index no longer fits the sort key of the grouping kernel and
    the sort block is larger than the workspace. An N that is not a multiple of 64 leaves
    part of a CTA tile outside the bank. Both give a wrong result without an error.
    """
    assert nvfp4_marlin._uses_tc(num_tokens, topk, inter, latent) is expected


@pytest.mark.parametrize(("switch", "expected"), [(None, False), ("0", False), ("1", True)])
def test_wgmma_switch(monkeypatch: pytest.MonkeyPatch, switch: str | None, expected: bool) -> None:
    """The WGMMA expert switch is off by default."""
    if switch is None:
        monkeypatch.delenv(_WGMMA_SWITCH, raising=False)
    else:
        monkeypatch.setenv(_WGMMA_SWITCH, switch)
    assert nvfp4_modeling._wgmma_moe_requested() is expected


@pytest.mark.parametrize(
    ("wgmma", "deterministic", "disable_finalize_fusion", "bound"),
    [
        ("1", None, False, True),
        (None, None, False, False),
        ("1", None, True, False),
        ("1", "1", False, False),
    ],
    ids=["wgmma", "switch-unset", "moe-disable-finalize-fusion", "deterministic"],
)
def test_wgmma_expert_config_binding(
    monkeypatch: pytest.MonkeyPatch,
    wgmma: str | None,
    deterministic: str | None,
    disable_finalize_fusion: bool,
    bound: bool,
) -> None:
    """The ModelCore gives the Marlin expert op a WGMMA config only where the kernels can run.

    The config holds the EP size of the banks and the SM count, and build_layer_views
    compiles the WGMMA and routing kernels for the slot count of the banks. Without the
    switch, with moe_disable_finalize_fusion, or under FORCE_DETERMINISTIC=1, which keeps the
    linear layout, no step runs them. The ModelCore is built and bound on the CPU, as for an
    SM90 GPU that registers the Marlin ops.
    """
    monkeypatch.setenv(_SWITCH, "1")
    for name, value in ((_WGMMA_SWITCH, wgmma), ("FORCE_DETERMINISTIC", deterministic)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.delenv("FORCE_MOE_KERNEL_DETERMINISTIC", raising=False)
    model_config = _nvfp4_model_config(disable_finalize_fusion)
    sms = 3
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (9, 0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *args: SimpleNamespace(multi_processor_count=sms),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "Stream", _cpu_stream)
    monkeypatch.setattr(nvfp4_modeling, "has_marlin_nvfp4", lambda: True)
    monkeypatch.setattr(nvfp4_modeling, "precompile_tc_experts", lambda device: None)
    compiled: list[tuple[torch.device, frozenset[int]]] = []
    monkeypatch.setattr(
        nvfp4_modeling,
        "precompile_wgmma_experts",
        lambda device, local_experts: compiled.append((device, frozenset(local_experts))),
    )

    core = _DECODER(model_config)
    core.build_layer_views()

    moe_layers = [layer for layer in core._layers if "expert_op" in layer]
    assert len(moe_layers) == 2
    if bound:
        assert core.marlin_wgmma == nvfp4_marlin.Nvfp4MarlinWgmmaMoeConfig(ep_size=1, num_sms=sms)
        # Both MoE layers have banks of 4 expert slots.
        assert compiled == [(core.marlin_workspace.device, frozenset({4}))]
    else:
        assert core.marlin_wgmma is None
        assert compiled == []
    for layer in moe_layers:
        if deterministic:
            assert layer["expert_op"].func is nvfp4_ops.grouped_nvfp4_w4a16_experts
        else:
            assert layer["expert_op"].keywords["wgmma"] is core.marlin_wgmma


def _clear_load_time_switches(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (*_LOAD_TIME_SWITCHES, "FORCE_DETERMINISTIC", "FORCE_MOE_KERNEL_DETERMINISTIC"):
        monkeypatch.delenv(name, raising=False)


def _sm90_with_marlin_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand in for an SM90 GPU that registers the Marlin ops."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (9, 0))
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda *args: SimpleNamespace(multi_processor_count=2)
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "Stream", _cpu_stream)
    monkeypatch.setattr(nvfp4_modeling, "has_marlin_nvfp4", lambda: True)


@pytest.mark.parametrize(
    ("attention_dp", "max_num_tokens", "applied"),
    [(True, 4096, True), (True, 4097, False), (True, None, False), (False, 8192, True)],
    ids=["adp4-4096", "adp4-4097", "adp4-unknown", "tp4-8192"],
)
def test_attention_dp_takes_marlin_up_to_4096_tokens(
    monkeypatch: pytest.MonkeyPatch, attention_dp: bool, max_num_tokens: int | None, applied: bool
) -> None:
    """With attention data parallelism, the Marlin layout applies only for a known
    `max_num_tokens` of at most 4096: the step size of the attention DP4 deployment with
    whole-model evidence for Marlin.

    The Marlin expert op allocates its activation buffers for all token-slot pairs of a step
    after the attention-DP allgather. For a larger or unknown step size, the decoder keeps linear
    W4A16 and warns once why. Attention TP keeps Marlin with steps of 8192 tokens. The family
    constructor is a stand-in that sets only the step limits.
    """
    _clear_load_time_switches(monkeypatch)
    monkeypatch.setenv(_SWITCH, "1")
    _sm90_with_marlin_ops(monkeypatch)
    warned: list[str] = []
    monkeypatch.setattr(
        nvfp4_modeling.logger, "warning_once", lambda msg, *a, **k: warned.append(msg)
    )

    def family_constructor(self: Any, model_config: Any) -> None:
        self._max_batch_size, self._max_draft_len, self.gdp_conv = None, 0, 0

    monkeypatch.setattr(dec_mod.Sm90ShortcutDecoder, "__init__", family_constructor)
    monkeypatch.setattr(nvfp4_modeling, "plan_weights", lambda model_config, **kwargs: ({}, {}, {}))
    quant_mode = SimpleNamespace(has_fp4_kv_cache=lambda: True)
    model_config = SimpleNamespace(
        quant_config=SimpleNamespace(quant_mode=quant_mode),
        pretrained_config=SimpleNamespace(activation_clamp_value=16.0, index_topk=None),
        mapping=SimpleNamespace(enable_attention_dp=attention_dp),
        max_num_tokens=max_num_tokens,
        moe_disable_finalize_fusion=False,
    )

    assert _DECODER(model_config).use_marlin is applied
    if applied:
        assert warned == []
    else:
        [message] = warned
        assert f"{_SWITCH}=1 has no effect" in message
        assert f"max_num_tokens={max_num_tokens}" in message and "4096" in message


class _OnceLogger:
    """Logs each key once, at the level of its first message, as `Logger.log_once` does."""

    def __init__(self) -> None:
        self.keys: set[str] = set()
        self.infos: list[str] = []
        self.warnings: list[str] = []

    def info(self, msg: str) -> None:
        self.infos.append(msg)

    def info_once(self, msg: str, *, key: str) -> None:
        if key not in self.keys:
            self.keys.add(key)
            self.infos.append(msg)

    def warning_once(self, msg: str, *, key: str) -> None:
        if key not in self.keys:
            self.keys.add(key)
            self.warnings.append(msg)


def _load_wgmma(monkeypatch: pytest.MonkeyPatch, selected: bool) -> None:
    """Build the decoder with the WGMMA expert switch; without finalize fusion it has no effect."""
    monkeypatch.setenv(_SWITCH, "1")
    monkeypatch.setenv(_WGMMA_SWITCH, "1")
    _sm90_with_marlin_ops(monkeypatch)
    _DECODER(_nvfp4_model_config(disable_finalize_fusion=not selected))


def _load_large_m(monkeypatch: pytest.MonkeyPatch, selected: bool) -> None:
    """Select the large-M plan; without the Marlin layout the switch has no effect."""
    monkeypatch.setenv(_LARGE_M_SWITCH, "1")
    decoder = object.__new__(_DECODER)
    decoder.use_marlin, decoder.projections, decoder.marlin_names = selected, {}, frozenset()
    decoder._select_large_m()


def _load_relu2(monkeypatch: pytest.MonkeyPatch, selected: bool) -> None:
    """Select the one-kernel MLP activation; with FP16 activations the switch has no effect."""
    monkeypatch.setenv(_RELU2_SWITCH, "1")
    decoder = object.__new__(_DECODER)
    decoder.dtype = torch.bfloat16 if selected else torch.float16
    decoder._select_relu2()


@pytest.mark.parametrize(
    ("switch", "load"),
    [(_WGMMA_SWITCH, _load_wgmma), (_LARGE_M_SWITCH, _load_large_m), (_RELU2_SWITCH, _load_relu2)],
    ids=["wgmma", "large_m", "relu2"],
)
def test_load_logs_a_refusal_after_a_selection(
    monkeypatch: pytest.MonkeyPatch, switch: str, load: Callable[..., None]
) -> None:
    """The logger logs each key once, at any level. A selection logs its info message, and a
    refusal of the same switch logs its warning under another key. So a refusal after a
    selection in one process still logs why the switch has no effect."""
    _clear_load_time_switches(monkeypatch)
    once = _OnceLogger()
    monkeypatch.setattr(nvfp4_modeling, "logger", once)
    refusal = f"{switch}=1 has no effect"

    load(monkeypatch, selected=True)
    assert once.infos
    assert not any(refusal in message for message in once.warnings)
    load(monkeypatch, selected=False)
    assert any(refusal in message for message in once.warnings)


@pytest.mark.parametrize(
    ("num_tokens", "inter", "latent", "tc", "wgmma", "expected"),
    [
        (64, 128, 128, True, True, "tc"),
        (64, 128, 128, False, True, "marlin"),
        (65, 128, 128, True, True, "marlin"),
        (255, 128, 128, True, True, "marlin"),
        (256, 128, 128, True, True, "wgmma"),
        (256, 128, 128, True, False, "marlin"),
        (16384, 7168, 1536, True, True, "wgmma"),
        (256, 192, 128, True, True, "marlin"),
        (256, 128, 192, True, True, "marlin"),
    ],
    ids=[
        "tc-64-tokens",
        "64-tokens-without-tc",
        "marlin-65-tokens",
        "marlin-255-tokens",
        "wgmma-256-tokens",
        "256-tokens-without-wgmma",
        "wgmma-adp4-prefill",
        "inter-not-128-multiple",
        "latent-not-128-multiple",
    ],
)
def test_expert_branch_limits(
    num_tokens: int, inter: int, latent: int, tc: bool, wgmma: bool, expected: str
) -> None:
    """The expert op picks the TC, WGMMA or Marlin kernels by the shape and its workspaces.

    The TC kernels take up to 64 tokens and the WGMMA kernels from 256 tokens; Marlin runs
    the rest. FC1 of the WGMMA kernels tiles inter, and FC2 latent, in 128 columns, so
    another multiple leaves part of a tile outside the bank without an error.
    """
    tc_workspace = nvfp4_marlin.make_tc_workspace(16, 128, "meta") if tc else None
    config = nvfp4_marlin.Nvfp4MarlinWgmmaMoeConfig(ep_size=4, num_sms=132) if wgmma else None
    branch = nvfp4_marlin._expert_branch(num_tokens, 10, inter, latent, tc_workspace, config)
    assert branch == expected


def _meta_expert_args(inter: int, latent: int, num_local: int = 4) -> tuple[torch.Tensor, ...]:
    """Meta operands of `nvfp4_marlin_experts` up to its Marlin lock buffer, for one token."""

    def meta(*shape: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(*shape, dtype=dtype, device="meta")

    return (
        meta(1, latent, dtype=torch.bfloat16),
        meta(1, 2, dtype=torch.int32),
        meta(1, 2, dtype=torch.float32),
        meta(num_local, latent // 16, inter, dtype=torch.int64),
        meta(num_local, latent // 16, inter // 4, dtype=torch.int32),
        meta(num_local, dtype=torch.bfloat16),
        meta(num_local, inter // 16, latent, dtype=torch.int64),
        meta(num_local, inter // 16, latent // 4, dtype=torch.int32),
        meta(num_local, dtype=torch.bfloat16),
        meta(4, dtype=torch.int32),
    )


def test_tc_workspace_covers_every_marlin_expert_layer() -> None:
    """The ModelCore picks the Marlin parts and sizes the TC workspace for their largest ``inter``.

    Each dense NVFP4 part takes the Marlin layout on its own. The up and down banks of one
    layer take it together or not at all. FP8 and BF16 parts never take it. The TC kernels
    write the activation of every pair into the workspace without a bounds check. The
    workspace passes the guard of the expert op for each Marlin layer. One 64-column tile
    less fails it. Banks that do not take the Marlin layout do not count. A Marlin lock
    buffer that is short, strided or on another device fails the guard.
    """
    projections = {
        # Dense NVFP4 parts pad N and K, so each takes Marlin on its own; FP8 never does.
        "l0_gdp_in": [_part("l0_gdp_in", (96, 80))],
        "l0_qkv": [_part("l0_qkv_0", (64, 128)), _part("l0_qkv_1", (32, 128), "FP8")],
        "l0_experts_up": [_part("l0_experts_up", (4, 256, 128))],
        "l0_experts_down": [_part("l0_experts_down", (4, 128, 256))],
        "l1_experts_up": [_part("l1_experts_up", (4, 384, 128))],
        "l1_experts_down": [_part("l1_experts_down", (4, 128, 384))],
        # The up bank is eligible, but N=64 of the down bank is not a multiple of 128, so
        # neither bank takes the Marlin layout.
        "l2_experts_up": [_part("l2_experts_up", (4, 512, 64))],
        "l2_experts_down": [_part("l2_experts_down", (4, 64, 512))],
        # The sort step of the Marlin MoE path takes at most 991 local expert slots.
        "l3_experts_up": [_part("l3_experts_up", (991, 128, 128))],
        "l3_experts_down": [_part("l3_experts_down", (991, 128, 128))],
        "l4_experts_up": [_part("l4_experts_up", (992, 640, 128))],
        "l4_experts_down": [_part("l4_experts_down", (992, 128, 640))],
        "mtp_experts_up": [_part("mtp_experts_up", (4, 640, 128), "BF16")],
        "mtp_experts_down": [_part("mtp_experts_down", (4, 128, 640), "BF16")],
    }
    dense = {"l0_gdp_in", "l0_qkv_0"}
    banks = {f"l{layer}_experts_{side}" for layer in (0, 1, 3) for side in ("up", "down")}
    names = nvfp4_weights.marlin_projection_names(projections)
    assert names == dense | banks
    # A clamp that is not finite and above zero keeps every bank linear but not the dense parts.
    assert nvfp4_modeling._marlin_layout_names(projections, 10.0) == names
    for clamp in (-10.0, math.inf, math.nan):
        assert nvfp4_modeling._marlin_layout_names(projections, clamp) == dense
    max_inter = nvfp4_modeling._marlin_max_inter(projections, names)
    assert max_inter == 384
    assert nvfp4_modeling._marlin_max_inter(projections, frozenset(dense)) == 0

    op, slots = nvfp4_marlin.nvfp4_marlin_experts, nvfp4_marlin._TC_MAX_SLOTS
    workspace = nvfp4_marlin.make_tc_workspace(slots, max_inter, "meta")
    for inter, num_local in ((256, 4), (384, 4), (128, 991)):
        op.is_valid(*_meta_expert_args(inter, 128, num_local), workspace, 0, 10.0)
    # Without a TC workspace, the op runs only the Marlin kernels and needs no TC buffers.
    op.is_valid(*_meta_expert_args(max_inter, 128), None, 0, 10.0)
    short = nvfp4_marlin.make_tc_workspace(slots, max_inter - 64, "meta")
    with pytest.raises(AssertionError, match="activation"):
        op.is_valid(*_meta_expert_args(max_inter, 128), short, 0, 10.0)
    # The Marlin and TC activations agree with clamped_relu2 only for a finite clamp above 0.
    for clamp in (-10.0, math.inf):
        with pytest.raises(AssertionError):
            op.is_valid(*_meta_expert_args(max_inter, 128), workspace, 0, clamp)
    # The Marlin MoE GEMMs use one lock for each CTA through a raw pointer on the device of x.
    # A meta device has no SMs, so the guard asks for the 4 locks of one SM. The GPU test of
    # the op checks the count for the SMs of a real device.
    operands = _meta_expert_args(max_inter, 128)[:-1]
    for locks in (
        torch.empty(3, dtype=torch.int32, device="meta"),
        torch.empty(8, dtype=torch.int32, device="meta")[::2],
        torch.zeros(4, dtype=torch.int32),
    ):
        with pytest.raises(AssertionError):
            op.is_valid(*operands, locks, workspace, 0, 10.0)


def _param_on(device: str) -> Callable[..., torch.nn.Parameter]:
    """The parameter factory `Projection.declare` takes, allocating on ``device``."""

    def make(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.nn.Parameter:
        return torch.nn.Parameter(
            torch.empty(*shape, dtype=dtype, device=device), requires_grad=False
        )

    return make


def _layout(
    params: dict[str, torch.nn.Parameter], name: str
) -> list[tuple[tuple[int, ...], torch.dtype]]:
    """Return the shape and dtype of each parameter that part ``name`` declares, in order."""
    names = (name, name + "_weight_scale", name + "_weight_scale_2")
    assert list(params) == list(names)
    return [(tuple(params[n].shape), params[n].dtype) for n in names]


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        (
            (256, 256),
            [((16, 512), torch.int32), ((16, 256), torch.float8_e4m3fn), ((1,), torch.bfloat16)],
        ),
        (
            (4, 256, 128),
            [((4, 8, 256), torch.int64), ((4, 8, 64), torch.int32), ((4,), torch.bfloat16)],
        ),
    ],
    ids=["dense-aligned", "bank"],
)
def test_declared_marlin_layouts(
    shape: tuple[int, ...], expected: list[tuple[tuple[int, ...], torch.dtype]]
) -> None:
    """The padded dense layout and the linear layout are checked by the load test below."""
    part = _part("w", shape)
    params: dict[str, torch.nn.Parameter] = {}
    part.declare(params, _param_on("meta"), marlin=True)
    assert _layout(params, "w") == expected
    view = part.view(params, marlin=True)
    if part.is_bank:
        assert isinstance(view, nvfp4_ops.Nvfp4MarlinExpertBank)
    else:
        assert isinstance(view, nvfp4_ops.Nvfp4MarlinProjection)
        assert (view.size_n, view.size_k) == shape
        assert (view.size_n_pad, view.size_k_pad) == part.marlin_padding()


def _linear_nvfp4(
    shape: tuple[int, ...], seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random linear NVFP4: uint8 nibbles, E4M3 block scales, BF16-representable FP32 scale_2.

    Some block scales are subnormal E4M3 (2^-8) or zero; the rest are normal.
    """
    gen = torch.Generator().manual_seed(seed)
    *bank, n, k = shape
    packed = torch.randint(0, 256, (*bank, n, k // 2), generator=gen, dtype=torch.uint8)
    choices = torch.tensor([0.0, 2.0**-8, 0.5, 0.75, 1.0, 1.25, 448.0])
    sf = choices[torch.randint(0, len(choices), (*bank, n, k // 16), generator=gen)]
    # The Marlin global scale is BF16, so both sides use a BF16-representable scale_2.
    scale_2 = torch.linspace(0.1, 0.7, bank[0] if bank else 1).bfloat16().float()
    return packed, sf.to(torch.float8_e4m3fn), scale_2


def _flush_subnormal(sf: torch.Tensor) -> torch.Tensor:
    """Block scales as Marlin decodes them: a subnormal E4M3 scale gives a zero block."""
    return torch.where(sf.float() < 2.0**-6, 0.0, sf.float()).to(torch.float8_e4m3fn)


@pytest.mark.parametrize(
    "shape",
    [(64, 16), (128, 64), (256, 192), (2, 128, 128)],
    ids=["one-scale-group", "dense", "dense-wide-k", "bank"],
)
def test_marlin_decoder_inverts_marlin_layout(shape: tuple[int, ...]) -> None:
    """The decoder of the op references inverts the plain-torch Marlin layout transforms.

    The weight transform gives int64 ``[..., K/16, N]``; one matrix of it viewed as int32
    is the ``[K/16, 2N]`` layout that ``gptq_marlin_repack`` returns. The scale transform
    gives int32 ``[..., K/16, N/4]``, the bytes of ``nvfp4_marlin_process_scales``. The GPU
    test of the ops checks the same decoder on operands that ``gptq_marlin_repack`` packs.
    """
    packed, sf, scale_2 = _linear_nvfp4(shape, seed=sum(shape))
    *bank, n, k = shape
    weight = marlin_nvfp4_weight_transform().apply(packed)
    scale = marlin_nvfp4_scale_transform().apply(sf)
    global_scale = marlin_utils.nvfp4_marlin_process_global_scale(scale_2.bfloat16())
    assert weight.dtype == torch.int64 and tuple(weight.shape) == (*bank, k // 16, n)
    assert scale.dtype == torch.int32 and tuple(scale.shape) == (*bank, k // 16, n // 4)
    expected = _dequant_linear_reference(packed, _flush_subnormal(sf).view(torch.uint8), scale_2)
    # Without the flush, as for the TC expert kernels, subnormal blocks decode exactly.
    exact = _dequant_linear_reference(packed, sf.view(torch.uint8), scale_2)
    if not bank:
        native = marlin_utils.nvfp4_marlin_process_scales(
            marlin_utils.marlin_permute_scales(sf.half().T.contiguous(), k, n, group_size=16)
        )
        assert torch.equal(scale.view(torch.float8_e4m3fn), native)
        args = (weight.view(torch.int32), native, global_scale, n, k)
        assert torch.equal(_dequant_marlin_nvfp4_2d(*args), expected)
        assert torch.equal(_dequant_marlin_nvfp4_2d(*args, flush_subnormal=False), exact)
        return
    for e in range(bank[0]):
        args = (weight[e], scale[e], global_scale[e], n, k)
        assert torch.equal(_dequant_marlin_nvfp4_2d(*args), expected[e])
        assert torch.equal(_dequant_marlin_nvfp4_2d(*args, flush_subnormal=False), exact[e])


def _marlin_words_on_cpu(weight: torch.Tensor, size_n: int, size_k: int) -> torch.Tensor:
    """Plain-torch stand-in for the ``gptq_marlin_repack`` step, which needs CUDA.

    It gives the same int32 ``[K/16, 2N]`` words (see the decoder test above).
    """
    assert weight.dtype == torch.uint8 and tuple(weight.shape) == (size_n, size_k // 2)
    return marlin_nvfp4_weight_transform().apply(weight.contiguous()).view(torch.int32)


@pytest.mark.parametrize(
    "bank", [False, True], ids=["dense-segmented-rows-padded", "bank-eplb-slots"]
)
def test_marlin_load_matches_linear_load(monkeypatch: pytest.MonkeyPatch, bank: bool) -> None:
    """The Marlin load of each shard decodes to the values of its linear load.

    The dense part gathers two row windows of a K-sharded checkpoint, and pads N=96 and
    K=80 to 128. The bank loads EPLB slots [3, 0, 3] of a K-sharded checkpoint: not the
    default order, and expert 3 in two slots. The comparison takes the BF16 value of
    scale_2 and zero for a subnormal block scale, as the Marlin kernels do. A packed global
    scale that is not finite fails the load check.
    """
    monkeypatch.setattr(nvfp4_marlin, "_marlin_weight_words", _marlin_words_on_cpu)
    checkpoint: dict[str, torch.Tensor] = {}
    if bank:
        experts = [3, 0, 3]
        part = nvfp4_weights.Projection(
            name="experts_up",
            source="blk.experts.up_proj",
            algorithm="NVFP4",
            shape=(3, 128, 64),
            windows=[((experts, slice(None), slice(64, 128)), None)],
        )
        for e in range(4):
            packed, sf, _ = _linear_nvfp4((128, 128), seed=40 + e)
            module = f"blk.experts.{e}.up_proj"
            checkpoint[module + ".weight"] = packed
            checkpoint[module + ".weight_scale"] = sf
            checkpoint[module + ".weight_scale_2"] = torch.tensor(0.3 + 0.1 * e)
        slots: tuple[int | None, ...] = tuple(range(len(experts)))
    else:
        part = nvfp4_weights.Projection(
            name="proj",
            source="blk.proj.weight",
            algorithm="NVFP4",
            shape=(96, 80),
            windows=[
                ((slice(2, 50), slice(16, 96)), (slice(0, 48),)),
                ((slice(60, 108), slice(16, 96)), (slice(48, 96),)),
            ],
        )
        packed, sf, _ = _linear_nvfp4((128, 112), seed=30)
        checkpoint["blk.proj.weight"] = packed
        checkpoint["blk.proj.weight_scale"] = sf
        checkpoint["blk.proj.weight_scale_2"] = torch.tensor(0.3)
        slots = (None,)

    linear: dict[str, torch.nn.Parameter] = {}
    marlin: dict[str, torch.nn.Parameter] = {}
    part.declare(linear, _param_on("cpu"))
    part.declare(marlin, _param_on("cpu"), marlin=True)
    if not bank:
        # N=96 pads to 128 and K=80 to 128 in the Marlin layout.
        assert _layout(linear, part.name) == [
            ((96, 40), torch.uint8),
            ((96, 5), torch.uint8),
            ((1,), torch.float32),
        ]
        assert _layout(marlin, part.name) == [
            ((8, 256), torch.int32),
            ((8, 128), torch.float8_e4m3fn),
            ((1,), torch.bfloat16),
        ]
        assert isinstance(part.view(linear), nvfp4_ops.Nvfp4W4A16Projection)
        view = part.view(marlin, marlin=True)
        assert isinstance(view, nvfp4_ops.Nvfp4MarlinProjection)
        assert (view.size_n, view.size_k, view.size_n_pad, view.size_k_pad) == (96, 80, 128, 128)
    nvfp4_weights._load_projection(part, linear, checkpoint)
    nvfp4_weights._load_projection(part, marlin, checkpoint, marlin=True)

    n, k = part.shape[-2:]
    n_pad, k_pad = (n, k) if bank else part.marlin_padding()
    names = (part.name, part.name + "_weight_scale", part.name + "_weight_scale_2")
    for slot in slots:
        lin_w, lin_sf, lin_s2 = (linear[x] if slot is None else linear[x][slot] for x in names)
        mar_w, mar_sf, mar_gs = (marlin[x] if slot is None else marlin[x][slot] for x in names)
        decoded = _dequant_marlin_nvfp4_2d(mar_w, mar_sf, mar_gs, n_pad, k_pad)
        flushed = _flush_subnormal(lin_sf.view(torch.float8_e4m3fn)).view(torch.uint8)
        expected = _dequant_linear_reference(lin_w, flushed, lin_s2.bfloat16().float())
        assert torch.equal(decoded[:n, :k], expected)
        # The padded rows and K blocks hold zero weights.
        assert not decoded[n:].any() and not decoded[:, k:].any()

    nvfp4_weights._check_marlin_global_scales(marlin, [part])
    # 512 in BF16 times 2^119 is 2^128, above the largest finite BF16 value.
    checkpoint[part.module(0 if bank else None) + ".weight_scale_2"] = torch.tensor(512.0)
    nvfp4_weights._load_projection(part, marlin, checkpoint, marlin=True)
    with pytest.raises(ValueError, match="not finite"):
        nvfp4_weights._check_marlin_global_scales(marlin, [part])
