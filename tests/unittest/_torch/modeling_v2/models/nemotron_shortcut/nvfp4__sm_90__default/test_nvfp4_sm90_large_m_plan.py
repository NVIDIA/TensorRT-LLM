# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the large-M dense plan of the NVFP4 SM90 ModelCore.

They cover the load-time switch, which dense Marlin parts take the large-M path from which
token count, the plan of the parts that the checkpoint's attention-DP and TP4 layouts name, and
the views and op calls of those parts with the switch on and off. With the switch off, a part
keeps the view and the op call of the default.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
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
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm import nvfp4_sm90_large_m
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

_SWITCH = "TRTLLM_SHORTCUT_SM90_NVFP4_LARGE_M_DENSE"
#: The decoder that applies the load-time switches.
_DECODER = nvfp4_modeling.Nvfp4Sm90Tp4Adp4Decoder
#: The dense NVFP4 parts of the attention-DP and TP4 deployments, by matrix name, with the
#: fewest tokens of a step that takes the large-M path.
_DEPLOYMENTS = {
    "attention-dp": {
        "l0_gdp_in": ((30880, 5632), 1024),
        "l0_gdp_out": ((5632, 2560), 1024),
        "l1_up": ((22528, 5632), 1024),
        "l1_down": ((5632, 22528), 4096),
        "l2_shared_up": ((7168, 5632), 1024),
        "l2_shared_down": ((5632, 7168), 1024),
    },
    "tp4": {
        "l0_gdp_in": ((7720, 5632), 512),
        "l0_gdp_out": ((5632, 640), 4096),
        "l1_up": ((5632, 5632), 1024),
        "l1_down": ((5632, 5632), 1024),
        "l2_shared_up": ((1792, 5632), 1024),
        "l2_shared_down": ((5632, 1792), 1024),
        "mtp_shared_up": ((1792, 5632), 1024),
    },
}


@pytest.mark.parametrize(("switch", "expected"), [(None, False), ("0", False), ("1", True)])
def test_large_m_switch(
    monkeypatch: pytest.MonkeyPatch, switch: str | None, expected: bool
) -> None:
    if switch is None:
        monkeypatch.delenv(_SWITCH, raising=False)
    else:
        monkeypatch.setenv(_SWITCH, switch)
    assert nvfp4_modeling._large_m_requested() is expected


def _part(name: str, shape: tuple[int, ...], algorithm: str = "NVFP4") -> nvfp4_weights.Projection:
    return nvfp4_weights.Projection(
        name=name, source=f"model.{name}.weight", algorithm=algorithm, shape=shape, windows=[]
    )


@pytest.mark.parametrize("deployment", sorted(_DEPLOYMENTS))
def test_large_m_plan_takes_the_dense_sites(deployment: str) -> None:
    """The GDP, MLP and shared-expert parts in the Marlin layout take the limit of their shape,
    a shape outside the timed ones takes 1024 tokens. The routed experts' latent projections
    and router, which can run on the MoE stream, an expert bank, an FP8 projection and a part
    in the linear layout keep their ops."""
    sites = _DEPLOYMENTS[deployment]
    projections = {name: [_part(name, shape)] for name, (shape, _) in sites.items()}
    projections["l3_up"] = [_part("l3_up", (512, 256))]
    outside = {
        "l2_fc1_latent": [_part("l2_fc1_latent", (1024, 5632))],
        "l2_fc2_latent": [_part("l2_fc2_latent", (5632, 1024))],
        "l2_experts_up": [_part("l2_experts_up", (4, 1024, 1024))],
        "l4_qkv": [_part("l4_qkv", (1024, 5632), "FP8")],
        "l5_down": [_part("l5_down", (256, 512))],
    }
    projections.update(outside)
    marlin_names = frozenset(name for name in projections if name != "l5_down")
    plan = nvfp4_modeling._large_m_plan(projections, marlin_names)
    expected = {name: rows for name, (_, rows) in sites.items()}
    assert plan == {**expected, "l3_up": 1024}


#: The block order of the NVFP4 checkpoint: L a GDP block, M a dense MLP block, A an attention
#: block with MoE and G a GDP block with MoE.
_CHECKPOINT_BLOCKS = "LMLMLAGG" + "LAGG" * 6 + "G" + "LAGG" * 4 + "LAG" + "LMLM"
_BLOCK_KINDS = {
    "L": "linear_attention",
    "M": "mlp",
    "A": "shortcut_moe_attn",
    "G": "shortcut_moe_gdp",
}
#: The matrices of each block whose parts take the large-M path.
_BLOCK_SITES = {
    "L": ("gdp_in", "gdp_out"),
    "M": ("up", "down"),
    "A": ("shared_up", "shared_down"),
    "G": ("gdp_in", "gdp_out", "shared_up", "shared_down"),
}


def _checkpoint_model_config(deployment: str, recipe: str) -> SimpleNamespace:
    """The NVFP4 checkpoint's text config on rank 0 of four, with MTP, in a stand-in of the
    deployment's `ModelConfig` with the fields that the weight plan reads.

    The "checkpoint" recipe is the checkpoint's: FP8 attention and latent projections, NVFP4
    GDP, MLP, shared and routed experts, a BF16 router and BF16 MTP weights. The
    "nvfp4-latent" recipe also quantizes the latent projections and every MTP projection but
    the attention ones to NVFP4, so that dense Marlin parts outside the sites exist.
    """
    cfg = NemotronShortcutTextConfig(
        architectures=[NemotronShortcutTextConfig.causal_lm_architecture],
        dtype=torch.bfloat16,
        vocab_size=262272,
        hidden_size=5632,
        intermediate_size=22528,
        num_attention_heads=32,
        num_key_value_heads=1,
        head_dim=256,
        index_topk=2048,
        index_head_dim=128,
        gdp_num_heads=40,
        gdp_num_groups=40,
        gdp_head_dim=64,
        gdp_key_head_dim=128,
        gdp_num_householder=3,
        n_routed_experts=512,
        num_experts_per_tok=10,
        moe_intermediate_size=7168,
        moe_shared_expert_intermediate_size=7168,
        moe_latent_size=1536,
        block_types=[_BLOCK_KINDS[block] for block in _CHECKPOINT_BLOCKS],
        residual_in_fp32=True,
        moe_router_bias_space="logit",
        gdp_g_clamp_value=20.0,
        activation_clamp_value=16.0,
    )
    mapping = Mapping(
        world_size=4,
        rank=0,
        tp_size=4,
        moe_ep_size=4,
        enable_attention_dp=deployment == "attention-dp",
    )
    spec = SimpleNamespace(
        spec_dec_mode=SimpleNamespace(is_mtp_eagle_one_model=lambda: True),
        max_draft_len=2,
        num_nextn_predict_layers=2,
    )
    model_config = SimpleNamespace(
        pretrained_config=cfg, mapping=mapping, spec_config=spec, moe_load_balancer=None
    )
    layout = WeightLayout.from_config(model_config)
    manifest = build_manifest(layout)
    excluded: set[str] = set()
    rules = {"lm_head": SimpleNamespace(quant_algo="FP8", group_size=None)}
    fp8 = ("_qkv", "_o", "_idx") if recipe == "nvfp4-latent" else ("_qkv", "_o", "_idx", "_latent")
    for name in layout.matrix_shapes():
        sources = {key for key, *_ in manifest[name]}
        if name.endswith("_router") or (recipe == "checkpoint" and name.startswith("mtp_")):
            excluded.update(key.removesuffix(".weight") for key in sources)
            continue
        for key in sources:
            rules[key.rsplit(".", 1)[0]] = (
                SimpleNamespace(quant_algo="FP8", group_size=None)
                if name.endswith(fp8)
                else SimpleNamespace(quant_algo="NVFP4", group_size=16)
            )
    model_config.quant_config = SimpleNamespace(
        is_module_excluded_from_quantization=excluded.__contains__
    )
    model_config.quant_config_dict = rules
    return model_config


@pytest.mark.parametrize("recipe", ["checkpoint", "nvfp4-latent"])
@pytest.mark.parametrize("deployment", sorted(_DEPLOYMENTS))
def test_large_m_plan_of_the_checkpoint_layout(
    monkeypatch: pytest.MonkeyPatch, deployment: str, recipe: str
) -> None:
    """The plan of the checkpoint's layout holds exactly the parts of the GDP in- and
    out-projections, the dense MLP up and down projections and the shared-expert up and down
    projections of every block (and of the MTP block when its shared experts are NVFP4), each
    with the limit of its shape. No routed-expert, router, latent, attention or MTP input part
    takes it. The parts and the Marlin names come from `plan_weights`, as the decoder plans them
    at load."""
    model_config = _checkpoint_model_config(deployment, recipe)
    _, _, projections = nvfp4_weights.plan_weights(model_config)
    marlin_names = nvfp4_modeling._marlin_layout_names(projections, 16.0)
    plan = nvfp4_modeling._large_m_plan(projections, marlin_names)
    expected = {
        f"l{i}_{site}" for i, block in enumerate(_CHECKPOINT_BLOCKS) for site in _BLOCK_SITES[block]
    }
    if recipe == "nvfp4-latent":
        expected |= {"mtp_shared_up", "mtp_shared_down"}
        # The parts outside the sites that the Marlin layout takes, so that the plan leaves them.
        assert {"l5_fc1_latent", "l5_fc2_latent", "mtp_fc1_latent", "mtp_eh"} <= marlin_names
    assert set(plan) == expected
    parts = {part.name: part for name in projections for part in projections[name]}
    limits = {
        (name.split("_", 1)[1], tuple(parts[name].shape), rows) for name, rows in plan.items()
    }
    assert limits == {
        (name.split("_", 1)[1], shape, rows)
        for name, (shape, rows) in _DEPLOYMENTS[deployment].items()
    }


@pytest.mark.parametrize("deployment", sorted(_DEPLOYMENTS))
def test_large_m_workspace_stays_within_64_mib(deployment: str) -> None:
    """The one workspace of a deployment's dense shapes holds a chunk of each and at most
    64 MiB, the memory that the KV cache gives up on each rank."""
    shapes = {shape for shape, _ in _DEPLOYMENTS[deployment].values()}
    elements = nvfp4_sm90_large_m.large_m_workspace_elements(
        shapes, nvfp4_modeling._LARGE_M_WORKSPACE_BYTES
    )
    assert 0 < 2 * elements <= 64 << 20
    assert all(nvfp4_sm90_large_m.large_m_chunk_rows(n, k, elements) > 0 for n, k in shapes)


def _declare(part: nvfp4_weights.Projection, weights: dict, *, linear_copy: bool) -> None:
    def P(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.nn.Parameter:
        return torch.nn.Parameter(torch.zeros(shape, dtype=dtype), requires_grad=False)

    part.declare(weights, P, marlin=True)
    if linear_copy:
        part.linear_copy().declare(weights, P)


class _Recorder:
    """Stands in for the ops that a view calls and records each call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []

    def op(self, name: str) -> Any:
        def call(*args: Any, **kwargs: Any) -> torch.Tensor:
            self.calls.append((name, args, kwargs))
            return torch.zeros(())

        return call


@pytest.mark.parametrize("switch", ["off", "on"])
def test_large_m_views_and_op_calls(monkeypatch: pytest.MonkeyPatch, switch: str) -> None:
    """With the switch off a Marlin part and a Marlin part of the TC plan keep the default views
    and op calls. With it on they call the large-M path with their limit and the decoder's one
    workspace; the TC part keeps its small-M kernel limit."""
    recorder = _Recorder()
    for name in ("nvfp4_marlin_mm", "nvfp4_tc_dense_mm", "nvfp4_sm90_large_m_mm"):
        monkeypatch.setattr(nvfp4_ops, name, recorder.op(name))
    dense = _part("l1_up", (192, 128))
    tc = _part("l2_shared_up", (256, 256))
    weights: dict[str, torch.nn.Parameter] = {}
    _declare(dense, weights, linear_copy=False)
    _declare(tc, weights, linear_copy=True)
    workspace = torch.empty(256 * 256, dtype=torch.bfloat16)
    # Limits other than the default 1024, so that a view that drops its part's limit fails.
    plan = {} if switch == "off" else {"l1_up": 768, "l2_shared_up": 512}
    decoder = type(
        "Decoder",
        (),
        dict(
            w=weights,
            marlin_names=frozenset({"l1_up", "l2_shared_up"}),
            tc_dense_plan={"l2_shared_up": 8},
            tc_dense_shapes=set(),
            large_m_plan=plan,
            large_m_workspace=workspace if plan else None,
        ),
    )()
    dense_view = _DECODER._part_view(decoder, dense)
    tc_view = _DECODER._part_view(decoder, tc)
    x = torch.zeros((4, 128), dtype=torch.bfloat16)
    dense_view.apply(x)
    tc_view.apply(x)
    marlin = (weights["l1_up"], weights["l1_up_weight_scale"], weights["l1_up_weight_scale_2"])
    tc_marlin = tuple(weights["l2_shared_up" + s] for s in ("", "_weight_scale", "_weight_scale_2"))
    tc_linear = tuple(
        weights["l2_shared_up_tc_linear" + s] for s in ("", "_weight_scale", "_weight_scale_2")
    )
    tc_args = (x, *tc_linear, 8, *tc_marlin, 256, 256)
    if switch == "off":
        assert type(dense_view) is nvfp4_ops.Nvfp4MarlinProjection
        assert type(tc_view) is nvfp4_ops.Nvfp4TcDenseProjection
        expected = [
            ("nvfp4_marlin_mm", (x, *marlin, 192, 128, 256, 128), {}),
            ("nvfp4_tc_dense_mm", tc_args, {}),
        ]
    else:
        assert type(dense_view) is nvfp4_ops.Nvfp4MarlinLargeMProjection
        assert type(tc_view) is nvfp4_ops.Nvfp4TcDenseLargeMProjection
        expected = [
            ("nvfp4_sm90_large_m_mm", (x, *marlin, 192, 128, 256, 128, 768, workspace), {}),
            ("nvfp4_tc_dense_mm", tc_args, dict(large_m_rows=512, large_m_workspace=workspace)),
        ]
    assert len(recorder.calls) == len(expected)
    for (name, args, kwargs), (want_name, want_args, want_kwargs) in zip(
        recorder.calls, expected, strict=True
    ):
        assert name == want_name
        assert len(args) == len(want_args)
        assert all(
            a is b if isinstance(b, torch.Tensor) else a == b for a, b in zip(args, want_args)
        )
        assert kwargs.keys() == want_kwargs.keys()
        assert all(
            kwargs[key] is value or kwargs[key] == value for key, value in want_kwargs.items()
        )
    assert decoder.tc_dense_shapes == {(256, 256, 8)}
