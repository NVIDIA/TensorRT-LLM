# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the small-M kernel plan of the NVFP4 SM90 ModelCore.

They cover the two load-time switches, the token limits of the FP8 projections and the
shape table of the dense NVFP4 parts, the views that the ModelCore binds for each of them,
the linear copy that a Marlin part keeps for the dense kernel and its byte count in the load
log, and the kernel variants that the ModelCore compiles at load for the bound shapes. They
also check that only the decoder of the attention TP4 and DP4 deployments applies the load-time
switches.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
from tensorrt_llm._torch.model_config import ModelConfig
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
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm import (
    nvfp4_sm90_fp8_small_m,
    nvfp4_sm90_tc_dense,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

pytestmark = pytest.mark.cpu_only

_FP8_SWITCH = "TRTLLM_SHORTCUT_SM90_FP8_SMALL_M"
_TC_SWITCH = "TRTLLM_SHORTCUT_SM90_NVFP4_TC_DENSE"
_MARLIN_SWITCH = "TRTLLM_SHORTCUT_SM90_NVFP4_MARLIN"
#: The decoder that applies the load-time switches.
_DECODER = nvfp4_modeling.Nvfp4Sm90Tp4Adp4Decoder
#: Every load-time switch of the ModelCore.
_LOAD_TIME_SWITCHES = (
    _MARLIN_SWITCH,
    _FP8_SWITCH,
    _TC_SWITCH,
    "TRTLLM_SHORTCUT_SM90_NVFP4_WGMMA_MOE",
    "TRTLLM_SHORTCUT_SM90_NVFP4_LARGE_M_DENSE",
    "TRTLLM_SHORTCUT_SM90_NVFP4_RELU2",
    "TRTLLM_SHORTCUT_SM90_NVFP4_INDEX_SCORES",
)


def _set_env(monkeypatch: pytest.MonkeyPatch, name: str, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)


def _no_device_query(*args: object) -> None:
    raise AssertionError("the switch queried the device before checking CUDA")


def _cpu_stream(priority: int = 0) -> SimpleNamespace:
    """Stand in for a CUDA stream that the ModelCore creates at load, such as the stream of
    the routed experts."""
    return SimpleNamespace(priority=priority)


@pytest.mark.parametrize(
    ("switch", "deterministic", "cuda", "capability", "expected"),
    [
        (None, None, True, (9, 0), False),
        ("0", None, True, (9, 0), False),
        ("1", "1", True, (9, 0), False),
        ("1", None, False, None, False),
        ("1", None, True, (10, 0), False),
        ("1", None, True, (9, 0), True),
    ],
    ids=["unset", "off", "deterministic", "no-cuda", "not-sm90", "sm90"],
)
@pytest.mark.parametrize("name", [_FP8_SWITCH, _TC_SWITCH])
def test_small_m_switches(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    switch: str | None,
    deterministic: str | None,
    cuda: bool,
    capability: tuple[int, int] | None,
    expected: bool,
) -> None:
    """Each switch is off by default and takes effect only on SM90 without FORCE_DETERMINISTIC."""
    _set_env(monkeypatch, name, switch)
    _set_env(monkeypatch, "FORCE_DETERMINISTIC", deterministic)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        _no_device_query if capability is None else lambda *args: capability,
    )
    requested = (
        nvfp4_modeling._fp8_small_m_requested
        if name == _FP8_SWITCH
        else nvfp4_modeling._tc_dense_requested
    )
    assert (requested() and nvfp4_modeling._small_m_available(name)) is expected


@pytest.mark.parametrize(
    ("segments", "k", "expected"),
    [
        ((2048, 256, 256), 5632, 24),
        ((128, 128), 5632, 24),
        ((5632,), 2048, 24),
        ((1536,), 5632, 24),
        ((5632,), 1536, 24),
        ((65568,), 5632, 8),
        ((8192,), 5632, 24),
        ((8192, 16), 5632, 8),
        ((64, 64, 64, 64), 5632, 0),
        ((2056,), 5632, 0),
        ((2048,), 5640, 0),
        ((), 5632, 0),
    ],
    ids=[
        "tp4-qkv",
        "tp4-index",
        "tp4-o",
        "tp4-latent-down",
        "tp4-latent-up",
        "tp4-head",
        "8192-columns",
        "8208-columns-in-two",
        "four-weights",
        "n-not-16-multiple",
        "k-not-64-multiple",
        "no-weight",
    ],
)
def test_fp8_small_m_token_limits(segments: tuple[int, ...], k: int, expected: int) -> None:
    """The kernel takes up to 24 tokens, 8 above 8192 output columns, and only its tiles.

    A row count that is not a multiple of 16 puts two segments in one CTA, a K that is not a
    multiple of 64 leaves lanes of the last K step without a full MMA, and the kernel reads
    at most three weights: all give a wrong result without an error.
    """
    assert nvfp4_sm90_fp8_small_m.fp8_small_m_max_rows(segments, k) == expected


def _part(name: str, shape: tuple[int, ...], algorithm: str = "NVFP4") -> nvfp4_weights.Projection:
    return nvfp4_weights.Projection(
        name=name, source=f"model.{name}.weight", algorithm=algorithm, shape=shape, windows=[]
    )


def test_tc_dense_plan_takes_the_tp4_shapes() -> None:
    """Only dense NVFP4 parts of the shape table run the dense kernel, each with its limit.

    The GDP in-projection stops at 32 tokens, where Marlin becomes faster. FP8 parts, expert
    banks and the dense shapes of attention data parallelism keep their op. With attention
    data parallelism no part runs it.
    """
    projections = {
        "l0_gdp_in": [_part("l0_gdp_in", (7720, 5632))],
        "l0_gdp_out": [_part("l0_gdp_out", (5632, 640))],
        "l1_shared_up": [_part("l1_shared_up", (1792, 5632))],
        "l1_shared_down": [_part("l1_shared_down", (5632, 1792))],
        "l2_up": [_part("l2_up", (5632, 5632))],
        "l2_down": [_part("l2_down", (5632, 5632))],
        "l3_qkv": [_part("l3_qkv_0", (2048, 5632), "FP8"), _part("l3_qkv_1", (256, 5632), "FP8")],
        "l3_experts_up": [_part("l3_experts_up", (128, 1792, 1536))],
        # The GDP in-projection of attention data parallelism, with the whole weight.
        "l4_gdp_in": [_part("l4_gdp_in", (30880, 5632))],
    }
    plan = nvfp4_modeling._tc_dense_plan(projections, attention_dp=False)
    assert plan == {
        "l0_gdp_in": 32,
        "l0_gdp_out": 64,
        "l1_shared_up": 64,
        "l1_shared_down": 40,
        "l2_up": 8,
        "l2_down": 8,
    }
    assert nvfp4_modeling._tc_dense_plan(projections, attention_dp=True) == {}
    # Every limit is within the kernel's tiles, and every shape meets its K multiple.
    for (n, k), max_rows in nvfp4_modeling._TC_DENSE_MAX_ROWS.items():
        assert 0 < max_rows <= 64 and nvfp4_sm90_tc_dense.tc_dense_supports(n, k)


def _model_config() -> ModelConfig:
    """A one-rank recipe with FP8 Q/K/V, O and index parts and NVFP4 elsewhere.

    hidden_size=64 gives the FP8 parts K=64, a multiple of the FP8 kernel's K step. The dense
    NVFP4 parts with K=128 are the GDP out-projection, the latent up projections and the
    shared-expert down projections, all [64, 128]. The expert banks are [4, 128, 128], so
    they take the Marlin layout.
    """
    cfg = NemotronShortcutTextConfig(
        architectures=[NemotronShortcutTextConfig.causal_lm_architecture],
        dtype=torch.bfloat16,
        vocab_size=64,
        hidden_size=64,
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
        fp8 = name.endswith(("_qkv", "_o", "_idx"))
        for key in sources:
            recipe[key.rsplit(".", 1)[0]] = (
                QuantConfig(quant_algo="FP8")
                if fp8
                else QuantConfig(quant_algo="NVFP4", group_size=16)
            )
    return ModelConfig(
        pretrained_config=cfg,
        mapping=mapping,
        quant_config=QuantConfig(**quant, exclude_modules=excluded),
        quant_config_dict=recipe,
    )


def _bound_view(projection: partial) -> object:
    """The view that `bind_projection` bound, or the tuple of views of a segmented one."""
    if "weight" in projection.keywords:
        return projection.keywords["weight"]
    return tuple(_bound_view(part) for part in projection.keywords["parts"])


@pytest.mark.parametrize(
    ("marlin", "deterministic"),
    [(True, None), (False, None), (True, "1")],
    ids=["marlin", "linear", "deterministic"],
)
def test_small_m_views_and_kernel_variants(
    monkeypatch: pytest.MonkeyPatch, marlin: bool, deterministic: str | None
) -> None:
    """The ModelCore binds the small-M views at load and compiles the variants they call.

    FP8 matrices take one view for all their parts, which keeps the parts' order and
    scales. A dense NVFP4 part of the table takes the dense view: with the Marlin layout it
    keeps a linear copy, which the load log counts, and falls back to Marlin; with the linear
    layout it needs no copy. For each bound shape, every step of 1 to its limit runs a
    compiled variant. FORCE_DETERMINISTIC=1 binds none of them. The ModelCore is built and
    bound on the CPU, as for an SM90 GPU.
    """
    for name in (_FP8_SWITCH, _TC_SWITCH):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv(_MARLIN_SWITCH, "1" if marlin else "0")
    _set_env(monkeypatch, "FORCE_DETERMINISTIC", deterministic)
    monkeypatch.delenv("FORCE_MOE_KERNEL_DETERMINISTIC", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (9, 0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *args: SimpleNamespace(multi_processor_count=2),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "Stream", _cpu_stream)
    monkeypatch.setattr(nvfp4_modeling, "has_marlin_nvfp4", lambda: True)
    monkeypatch.setattr(nvfp4_modeling, "precompile_tc_experts", lambda device: None)
    monkeypatch.setattr(nvfp4_modeling, "_TC_DENSE_MAX_ROWS", {(64, 128): 40})
    compiled: dict[str, set] = {"fp8": set(), "dense": set()}
    monkeypatch.setattr(
        nvfp4_modeling,
        "precompile_fp8_small_m",
        lambda device, configs: compiled["fp8"].update(configs),
    )
    monkeypatch.setattr(
        nvfp4_modeling,
        "precompile_tc_dense",
        lambda device, configs: compiled["dense"].update(configs),
    )

    core = _DECODER(_model_config())
    core.build_layer_views()

    attn = next(layer for layer in core._layers if "qkv" in layer)
    gdp = next(layer for layer in core._layers if "gdp_out" in layer)
    fp8_views = {name: _bound_view(attn[name]) for name in ("qkv", "o", "idx")}
    dense_views = [
        _bound_view(layer[name])
        for layer in core._layers
        for name in ("gdp_out", "fc2_latent", "shared_down")
        if name in layer
    ]
    if deterministic:
        assert not any(isinstance(v, nvfp4_ops.Fp8SmallMProjection) for v in fp8_views.values())
        assert not any(isinstance(v, nvfp4_ops.Nvfp4TcDenseProjection) for v in dense_views)
        assert not core.tc_dense_copies
        assert compiled == {"fp8": set(), "dense": set()}
        return

    for name, segments in (("qkv", 3), ("o", 1), ("idx", 2)):
        view = fp8_views[name]
        assert isinstance(view, nvfp4_ops.Fp8SmallMProjection)
        parts = core.projections[f"l{attn['layer_idx']}_{name}"]
        assert len(view.weights) == len(parts) == segments
        for weight, input_scale, part in zip(view.weights, view.input_scales, parts, strict=True):
            assert weight is core.w[part.name]
            assert input_scale is core.w[part.name + "_input_scale"]
        assert view.max_rows == 24

    # The GDP out-projection of layer 0 and the latent up and shared-expert down
    # projections of both MoE layers.
    assert len(dense_views) == 5
    for view in dense_views:
        assert isinstance(view, nvfp4_ops.Nvfp4TcDenseProjection)
        assert view.max_rows == 40
        assert view.weight.dtype == torch.uint8 and tuple(view.weight.shape) == (64, 64)
        assert (view.marlin_weight is not None) is marlin
    # The parts that keep their op: K=64 is not a multiple of 128.
    assert not isinstance(_bound_view(gdp["gdp_in"]), nvfp4_ops.Nvfp4TcDenseProjection)

    copy_names = [name for name in core.w if name.endswith(nvfp4_weights.LINEAR_COPY_SUFFIX)]
    assert len(copy_names) == (5 if marlin else 0)
    assert len(core.tc_dense_copies) == (5 if marlin else 0)
    copy_bytes = sum(
        core.w[name + suffix].numel() * core.w[name + suffix].element_size()
        for name in copy_names
        for suffix in ("", "_weight_scale", "_weight_scale_2")
    )
    assert nvfp4_modeling._linear_copy_bytes(core.projections, core.tc_dense_copies) == copy_bytes

    for n, k, max_rows in core.tc_dense_shapes:
        for rows in range(1, max_rows + 1):
            assert nvfp4_sm90_tc_dense._config(rows, n, k) in compiled["dense"]
    assert core.tc_dense_shapes == {(64, 128, 40)}
    # Q/K/V (256 rows), O (64) and the index (64), each with K=64 or 128.
    assert {(n, k) for n, k, _ in core.fp8_small_m_shapes} == {(256, 64), (64, 128), (64, 64)}
    for n, k, max_rows in core.fp8_small_m_shapes:
        for rows in range(1, max_rows + 1):
            assert nvfp4_sm90_fp8_small_m._config(rows, n, k) in compiled["fp8"]


def _kind(value: object) -> object:
    """What load fixes in a bound view, op or plan: types, functions, shapes and constants."""
    if isinstance(value, partial):
        return (value.func, _kind(value.keywords))
    if isinstance(value, dict):
        return {key: _kind(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return tuple(_kind(item) for item in value)
    if isinstance(value, torch.Tensor):
        return (tuple(value.shape), value.dtype)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
        return (type(value), _kind(fields))
    if inspect.ismethod(value):
        return value.__func__
    if value is None or isinstance(
        value, (bool, int, float, str, slice, frozenset, set, torch.dtype, torch.device)
    ):
        return value
    if inspect.isfunction(value) or isinstance(value, type):
        return value
    return type(value)


def _load_state(core: nvfp4_modeling.Nvfp4Sm90Decoder) -> dict[str, object]:
    """The parameters, buffers, views, ops and plans that a built and bound decoder holds."""
    return {
        "weights": _kind(dict(core.w)),
        "buffers": _kind(dict(core.named_buffers())),
        "layers": _kind(core._layers),
        "mtp": _kind(getattr(core, "mtp", None)),
        "projections": _kind(core.projections),
        "index_scores_op": core.index_scores_op,
        "mlp": core._mlp.__func__,
        "plans": _kind(
            {
                name: getattr(core, name)
                for name in (
                    "use_marlin",
                    "marlin_names",
                    "fp8_small_m",
                    "tc_dense_plan",
                    "tc_dense_copies",
                    "large_m_plan",
                    "large_m_workspace",
                    "marlin_workspace",
                    "marlin_tc",
                    "marlin_wgmma",
                    "relu2_kernel",
                    "fp8_small_m_shapes",
                    "tc_dense_shapes",
                )
            }
        ),
    }


def test_switches_take_effect_only_in_the_tp4_adp4_decoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With every load-time switch set, `Nvfp4Sm90Decoder` loads and binds as with none.

    It keeps the linear W4A16 layout, with no linear copy or workspace; `weights.load` reads
    `marlin_names` and `tc_dense_copies`. It keeps the family MLP and index scores op. No
    small-M kernel runs; the CausalLM reads `fp8_small_m` for its output head. Nothing compiles.
    The decoder warns once for each switch. The same switches change `Nvfp4Sm90Tp4Adp4Decoder`.
    Both decoders are built and bound on the CPU, as for an SM90 GPU that registers the Marlin
    ops.
    """
    for name in ("FORCE_DETERMINISTIC", "FORCE_MOE_KERNEL_DETERMINISTIC"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (9, 0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *args: SimpleNamespace(multi_processor_count=2),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "Stream", _cpu_stream)
    monkeypatch.setattr(nvfp4_modeling, "has_marlin_nvfp4", lambda: True)
    monkeypatch.setattr(nvfp4_modeling, "_TC_DENSE_MAX_ROWS", {(64, 128): 40})
    compiled: list[str] = []
    for name in (
        "precompile_tc_experts",
        "precompile_wgmma_experts",
        "precompile_tc_dense",
        "precompile_fp8_small_m",
    ):
        monkeypatch.setattr(nvfp4_modeling, name, lambda *args, _name=name: compiled.append(_name))
    warned: list[str] = []

    def warning_once(msg: str, *args: object, **kwargs: object) -> None:
        if msg.startswith("NVFP4 SM90:"):
            warned.append(msg)

    monkeypatch.setattr(nvfp4_modeling.logger, "warning_once", warning_once)

    def build(cls: type, switches: bool) -> nvfp4_modeling.Nvfp4Sm90Decoder:
        for name in _LOAD_TIME_SWITCHES:
            _set_env(monkeypatch, name, "1" if switches else None)
        compiled.clear()
        warned.clear()
        core = cls(_model_config())
        core.build_layer_views()
        return core

    default = _load_state(build(nvfp4_modeling.Nvfp4Sm90Decoder, switches=False))
    assert compiled == [] and warned == []
    assert _load_state(build(nvfp4_modeling.Nvfp4Sm90Decoder, switches=True)) == default
    assert compiled == []
    assert len(warned) == len(_LOAD_TIME_SWITCHES)
    for name in _LOAD_TIME_SWITCHES:
        [message] = [message for message in warned if f"{name}=1 has no effect" in message]
        assert "TP4" in message

    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_scores_sm90 import (
        index_scores_sm90,
    )

    switched = build(_DECODER, switches=True)
    assert warned == []
    assert switched.use_marlin and switched.marlin_names
    assert switched.fp8_small_m and switched.fp8_small_m_shapes
    assert switched.tc_dense_plan and switched.tc_dense_copies
    assert switched.large_m_plan and switched.large_m_workspace is not None
    assert switched.marlin_tc and switched.marlin_wgmma is not None
    assert switched.relu2_kernel and switched._mlp.__func__ is _DECODER._relu2_mlp
    assert switched.index_scores_op is index_scores_sm90
    assert set(compiled) == {
        "precompile_tc_experts",
        "precompile_wgmma_experts",
        "precompile_tc_dense",
        "precompile_fp8_small_m",
    }
    assert _load_state(switched) != default


def test_linear_copy_declares_the_linear_layout() -> None:
    """A dense Marlin part's linear copy has the linear layout under its own names.

    `linear_bytes` is the byte count of what it declares, so the load log reports the
    memory that the copies take. An expert bank and an FP8 part have no linear copy.
    """
    part = _part("l0_gdp_out", (5632, 640))
    params: dict[str, torch.nn.Parameter] = {}

    def meta(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.nn.Parameter:
        return torch.nn.Parameter(torch.empty(*shape, dtype=dtype, device="meta"), False)

    part.linear_copy().declare(params, meta)
    name = part.name + nvfp4_weights.LINEAR_COPY_SUFFIX
    assert list(params) == [name, name + "_weight_scale", name + "_weight_scale_2"]
    assert [(tuple(p.shape), p.dtype) for p in params.values()] == [
        ((5632, 320), torch.uint8),
        ((5632, 40), torch.uint8),
        ((1,), torch.float32),
    ]
    nbytes = sum(math.prod(p.shape) * p.element_size() for p in params.values())
    assert part.linear_bytes() == nbytes
    view = part.linear_copy().view(params)
    assert isinstance(view, nvfp4_ops.Nvfp4W4A16Projection) and view.weight is params[name]
    for other in (_part("bank", (4, 128, 128)), _part("fp8", (64, 64), "FP8")):
        with pytest.raises(ValueError, match="linear copy"):
            other.linear_copy()
