# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only synthetic weight-loading tests for SM90 quantized Nemotron Shortcut loaders."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import expert_placement as ep_mod
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.manifest import (
    WeightLayout,
    build_manifest,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default import (
    modeling as mxfp8_modeling,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default import (
    weights as mxfp8_weights,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default import (
    modeling as nvfp4_modeling,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default import (
    weights as nvfp4_weights,
)
from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

pytestmark = pytest.mark.cpu_only


def _patch_cpu_init(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dec_mod, "allreduce_group_args", lambda m, strategy=0: {})
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(multi_processor_count=1),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def _fake_register(
        slots: Any, topk: int, repeat_count: int = 1, *, view: Any = None, aux_stream: Any = None
    ):
        del topk, repeat_count, view, aux_stream
        return SimpleNamespace(slots=slots, _order=None, online=False)

    monkeypatch.setattr(ep_mod.EplbLayer, "register", staticmethod(_fake_register))


def _tiny_cfg() -> NemotronShortcutTextConfig:
    return NemotronShortcutTextConfig(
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
        moe_intermediate_size=64,
        moe_shared_expert_intermediate_size=128,
        moe_latent_size=32,
        block_types=["shortcut_moe_gdp", "shortcut_moe_attn"],
        residual_in_fp32=True,
        moe_router_bias_space="logit",
        gdp_g_clamp_value=20.0,
    )


def _tiny_mapping() -> Mapping:
    # tp_rank=3, moe_ep_rank=1, moe_tp_rank=1 exercises non-zero row/col/K/EP sharding.
    return Mapping(world_size=4, rank=3, tp_size=4, moe_tp_size=2, moe_ep_size=2)


def _tiny_eplb() -> MoeLoadBalancerConfig:
    # On moe_ep_rank=1, local slots are [3, 0, 3] (layer 0) and [2, 0, 1] (layer 1).
    return MoeLoadBalancerConfig(
        num_slots=6,
        layer_updates_per_iter=0,
        initial_global_assignments={
            0: [2, 1, 2, 3, 0, 3],
            1: [1, 3, 0, 2, 0, 1],
        },
    )


def _expected_gdp_in_rows(
    cfg: NemotronShortcutTextConfig, *, tp_size: int, tp_rank: int
) -> list[int]:
    """Compute expected global row indices for each segmented GDP in_proj section independently."""
    nh = cfg.gdp_num_heads // tp_size
    hv_l = nh * cfg.gdp_head_dim
    conv_sections = [width // tp_size for width in cfg.gdp_conv_section_widths]
    section_widths = [hv_l, *conv_sections, *([nh] * (cfg.gdp_num_householder + 1))]
    rows: list[int] = []
    offset = 0
    for width in section_widths:
        start = offset * tp_size + tp_rank * width
        rows.extend(range(start, start + width))
        offset += width
    return rows


def _fp8_pattern(shape: tuple[int, ...], offset: int = 0) -> torch.Tensor:
    vals = (torch.arange(math.prod(shape), dtype=torch.int64) + offset) % 113 + 1
    return vals.reshape(shape).to(torch.float8_e4m3fn)


def _u8_pattern(shape: tuple[int, ...], offset: int = 0) -> torch.Tensor:
    vals = (torch.arange(math.prod(shape), dtype=torch.int64) + offset) % 251 + 1
    return vals.reshape(shape).to(torch.uint8)


def _bf16_pattern(shape: tuple[int, ...], offset: int = 0) -> torch.Tensor:
    vals = ((torch.arange(math.prod(shape), dtype=torch.float32) + offset) % 97 - 48) * 0.0625
    return vals.reshape(shape).to(torch.bfloat16)


def _full_unquantized_shape(
    core: Any, name: str, entries: list[tuple[Any, ...]]
) -> tuple[int, ...]:
    target = core.w[name]
    if name.endswith("_gdp_conv"):
        return (target.shape[0] * core.tp_size, 1, target.shape[1])
    if len(entries) > 1:
        max_row = max(
            win[0].stop
            for _, win, _, _ in entries
            if win and isinstance(win[0], slice) and win[0].stop is not None
        )
        return (max_row, *target.shape[1:])
    _, win, _, _ = entries[0]
    if not win:
        return tuple(target.shape)
    if len(win) == 1:
        s0 = win[0]
        rows = target.shape[0] * core.tp_size if isinstance(s0, slice) else core.num_experts
        return (rows, *target.shape[1:])
    if len(win) == 2 and target.ndim == 2:
        rows = target.shape[0] if win[0] == slice(None) else target.shape[0] * core.tp_size
        cols = target.shape[1] if win[1] == slice(None) else target.shape[1] * core.tp_size
        return (rows, cols)
    raise AssertionError(f"Unexpected manifest window for {name}: {entries}")


@pytest.mark.parametrize("expert_bank", [False, True], ids=["segmented_rows", "eplb_slots"])
def test_mxfp8_sm90_load_projection_linear_scales(expert_bank: bool) -> None:
    """SM90 MXFP8 _load_projection copies linear E4M3 weights and UE8M0 scales without swizzle."""
    key = "projection.weight"
    if expert_bank:
        full_shape = (4, 7, 192)
        experts = [3, 0, 3]
        entries = [(key, (experts, slice(None), slice(32, 128)), None, None)]
        target = torch.empty((3, 7, 96), dtype=torch.float8_e4m3fn)
        scales = torch.empty((3, 7, 3), dtype=torch.uint8)
        expected_w = _fp8_pattern(full_shape, offset=5)
        expected_s = _u8_pattern((4, 7, 6), offset=17)
        want_w_u8 = expected_w.view(torch.uint8)[experts, :, 32:128]
        want_s = expected_s[experts, :, 1:4]
    else:
        full_shape = (16, 128)
        entries = [
            (key, (slice(2, 5), slice(32, 96)), (slice(0, 3),), None),
            (key, (slice(9, 13), slice(32, 96)), (slice(3, 7),), None),
        ]
        target = torch.empty((7, 64), dtype=torch.float8_e4m3fn)
        scales = torch.empty((7, 2), dtype=torch.uint8)
        expected_w = _fp8_pattern(full_shape, offset=3)
        expected_s = _u8_pattern((16, 4), offset=11)
        row_ids = [2, 3, 4, 9, 10, 11, 12]
        want_w_u8 = expected_w.view(torch.uint8)[row_ids, 32:96]
        want_s = expected_s[row_ids, 1:3]

    checkpoint = {key: expected_w, key + "_scale": expected_s}
    mxfp8_weights._load_projection(checkpoint, entries, target, scales, target.shape[-2:])
    assert torch.equal(target.view(torch.uint8), want_w_u8)
    assert torch.equal(scales, want_s)


@pytest.mark.parametrize(
    "case",
    ["nvfp4_segmented_rows", "nvfp4_eplb_slots", "fp8_segmented_rows", "bf16_eplb_bank"],
)
def test_nvfp4_sm90_load_projection_linear_scales(case: str) -> None:
    """SM90 NVFP4 _load_projection slices packed weights, linear block scales, and EPLB slots."""

    def make_param(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.nn.Parameter:
        return torch.nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)

    w: dict[str, torch.nn.Parameter] = {}
    if case == "nvfp4_segmented_rows":
        part = nvfp4_weights.Projection(
            name="proj",
            source="blk.proj.weight",
            algorithm="NVFP4",
            shape=(7, 64),
            windows=[
                ((slice(2, 5), slice(16, 80)), (slice(0, 3),)),
                ((slice(9, 13), slice(16, 80)), (slice(3, 7),)),
            ],
        )
        part.declare(w, make_param)
        full_w = _u8_pattern((16, 48), offset=7)
        full_s = _fp8_pattern((16, 6), offset=13)
        ckpt = {
            "blk.proj.weight": full_w,
            "blk.proj.weight_scale": full_s,
            "blk.proj.weight_scale_2": torch.tensor(0.375, dtype=torch.float32),
        }
        nvfp4_weights._load_projection(part, w, ckpt)
        row_ids = [2, 3, 4, 9, 10, 11, 12]
        assert torch.equal(w["proj"], full_w[row_ids, 8:40])
        assert torch.equal(
            w["proj_weight_scale"],
            full_s.view(torch.uint8)[row_ids, 1:5],
        )
        assert w["proj_weight_scale_2"].item() == pytest.approx(0.375)
        return

    if case == "nvfp4_eplb_slots":
        experts = [3, 0, 3]
        part = nvfp4_weights.Projection(
            name="experts_down",
            source="blk.experts.down_proj",
            algorithm="NVFP4",
            shape=(3, 7, 64),
            windows=[((experts, slice(None), slice(16, 80)), None)],
        )
        part.declare(w, make_param)
        ckpt: dict[str, torch.Tensor] = {}
        per_expert_w = {}
        per_expert_s = {}
        for e in range(4):
            per_expert_w[e] = _u8_pattern((7, 48), offset=20 * e + 1)
            per_expert_s[e] = _fp8_pattern((7, 6), offset=15 * e + 3)
            ckpt[f"blk.experts.{e}.down_proj.weight"] = per_expert_w[e]
            ckpt[f"blk.experts.{e}.down_proj.weight_scale"] = per_expert_s[e]
            ckpt[f"blk.experts.{e}.down_proj.weight_scale_2"] = torch.tensor(
                1.0 + 0.25 * e, dtype=torch.float32
            )
        nvfp4_weights._load_projection(part, w, ckpt)
        for slot, e in enumerate(experts):
            assert torch.equal(w["experts_down"][slot], per_expert_w[e][:, 8:40])
            assert torch.equal(
                w["experts_down_weight_scale"][slot],
                per_expert_s[e].view(torch.uint8)[:, 1:5],
            )
            assert w["experts_down_weight_scale_2"][slot].item() == pytest.approx(1.0 + 0.25 * e)
        return

    if case == "fp8_segmented_rows":
        part = nvfp4_weights.Projection(
            name="fp8_proj",
            source="blk.fp8.weight",
            algorithm="FP8",
            shape=(16, 32),
            windows=[
                ((slice(4, 12), slice(16, 48)), (slice(0, 8),)),
                ((slice(20, 28), slice(16, 48)), (slice(8, 16),)),
            ],
        )
        part.declare(w, make_param)
        full_w = _fp8_pattern((32, 64), offset=9)
        ckpt = {
            "blk.fp8.weight": full_w,
            "blk.fp8.input_scale": torch.tensor(0.5, dtype=torch.float32),
            "blk.fp8.weight_scale": torch.tensor(0.25, dtype=torch.float32),
        }
        nvfp4_weights._load_projection(part, w, ckpt)
        row_ids = [*range(4, 12), *range(20, 28)]
        assert torch.equal(
            w["fp8_proj"].view(torch.uint8), full_w.view(torch.uint8)[row_ids, 16:48]
        )
        assert w["fp8_proj_input_scale"].item() == pytest.approx(0.5)
        assert w["fp8_proj_weight_scale"].item() == pytest.approx(0.25)
        return

    experts = [2, 0, 2]
    part = nvfp4_weights.Projection(
        name="bf16_experts",
        source="blk.experts.up_proj",
        algorithm="BF16",
        shape=(3, 8, 16),
        windows=[((experts, slice(8, 16), slice(None)), None)],
    )
    part.declare(w, make_param)
    per_expert = {e: _bf16_pattern((16, 16), offset=30 * e) for e in range(4)}
    ckpt = {f"blk.experts.{e}.up_proj.weight": per_expert[e] for e in range(4)}
    nvfp4_weights._load_projection(part, w, ckpt)
    for slot, e in enumerate(experts):
        assert torch.equal(w["bf16_experts"][slot], per_expert[e][8:16])


def test_mxfp8_sm90_load_end_to_end_segmented_and_eplb(monkeypatch: pytest.MonkeyPatch) -> None:
    """mxfp8__sm_90__default.weights.load shards segmented rows, linear scales, and EPLB slots."""
    _patch_cpu_init(monkeypatch)
    cfg = _tiny_cfg()
    mapping = _tiny_mapping()
    lb = _tiny_eplb()

    # Probe manifest once to exclude multi-source projections (qkv/idx) and routers from MXFP8,
    # keeping segmented single-source l0_gdp_in, column-sharded projections, and routed experts MXFP8.
    probe_mc = ModelConfig(
        pretrained_config=cfg,
        mapping=mapping,
        moe_load_balancer=lb,
        quant_config=QuantConfig(quant_algo=QuantAlgo.MXFP8),
    )
    probe_layout = WeightLayout.from_config(probe_mc)
    probe_manifest = build_manifest(probe_layout)
    excluded: list[str] = []
    for name in probe_layout.matrix_shapes():
        sources = {key for key, *_ in probe_manifest[name]}
        if len(sources) != 1 or name.endswith("_router"):
            excluded.extend(key.removesuffix(".weight") for key in sources)

    mc = ModelConfig(
        pretrained_config=cfg,
        mapping=mapping,
        moe_load_balancer=lb,
        quant_config=QuantConfig(quant_algo=QuantAlgo.MXFP8, exclude_modules=excluded),
    )
    core = mxfp8_modeling.Mxfp8Sm90Decoder(mc)
    assert core.slices == {"tp_rank": 3, "moe_ep_rank": 1, "moe_tp_rank": 1}
    assert "l0_gdp_in" in core.mxfp8_shapes
    assert "l0_experts_up" in core.mxfp8_shapes and "l0_experts_down" in core.mxfp8_shapes
    assert "l1_experts_up" in core.mxfp8_shapes and "l1_experts_down" in core.mxfp8_shapes
    assert "l1_o" in core.mxfp8_shapes

    full_head = _bf16_pattern((cfg.vocab_size, cfg.hidden_size), offset=101)
    ckpt: dict[str, torch.Tensor] = {"lm_head.weight": full_head}
    for idx, (name, entries) in enumerate(core.weight_manifest.items()):
        if name in core.mxfp8_shapes:
            key = entries[0][0]
            rows, cols = core.mxfp8_shapes[name]
            if core.w[name].ndim == 3:
                full_rows = (
                    cfg.moe_intermediate_size
                    if name.endswith("experts_up")
                    else cfg.moe_latent_size
                )
                full_cols = (
                    cfg.moe_latent_size
                    if name.endswith("experts_up")
                    else cfg.moe_intermediate_size
                )
                full_shape = (cfg.n_routed_experts, full_rows, full_cols)
            elif len(entries) > 1:
                full_shape = (rows * core.tp_size, cols)
            else:
                _, win, _, _ = entries[0]
                if not win:
                    full_shape = (rows, cols)
                elif len(win) == 1:
                    full_shape = (rows * core.tp_size, cols)
                else:
                    full_shape = (rows, cols * core.tp_size)
            ckpt[key] = _fp8_pattern(full_shape, offset=idx * 17 + 1)
            ckpt[key + "_scale"] = _u8_pattern((*full_shape[:-1], full_shape[-1] // 32), offset=idx)
            continue
        for entry_idx, (key, _, _, _) in enumerate(entries):
            if key in ckpt:
                continue
            if name.endswith("_qkv"):
                if key.endswith("q_proj.weight"):
                    shape = (cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size)
                else:
                    shape = (cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size)
            elif name.endswith("_idx"):
                shape = (cfg.index_head_dim, cfg.hidden_size)
            else:
                shape = _full_unquantized_shape(core, name, entries)
            pat = _bf16_pattern(shape, offset=idx * 13 + entry_idx * 5 + 2)
            ckpt[key] = pat if name.endswith("_gdp_dt_bias") else pat.to(core.w[name].dtype)

    lm_head = SimpleNamespace(weight=torch.empty((16, cfg.hidden_size), dtype=torch.bfloat16))
    mxfp8_weights.load(SimpleNamespace(model=core, lm_head=lm_head), ckpt)

    # 1) Segmented rows + linear scale slicing on l0_gdp_in (computed independently of manifest).
    gdp_in_key = "model.language_model.layers.0.mixer.in_proj.weight"
    gdp_rows = _expected_gdp_in_rows(cfg, tp_size=4, tp_rank=3)
    assert torch.equal(
        core.w["l0_gdp_in"].view(torch.uint8),
        ckpt[gdp_in_key].view(torch.uint8)[gdp_rows],
    )
    assert torch.equal(core.w["l0_gdp_in_scale"], ckpt[gdp_in_key + "_scale"][gdp_rows])

    # 2) Column-sharded linear scale slicing on l1_o (tp_rank=3 -> cols 96:128, scale col 3:4).
    o_key = "model.language_model.layers.1.self_attn.o_proj.weight"
    assert torch.equal(
        core.w["l1_o"].view(torch.uint8),
        ckpt[o_key].view(torch.uint8)[:, 96:128],
    )
    assert torch.equal(core.w["l1_o_scale"], ckpt[o_key + "_scale"][:, 3:4])

    # 3) EPLB physical slots + moe_tp_rank=1 row/K-sharding across both layers' up & down banks.
    for layer_idx, local_slots in ((0, [3, 0, 3]), (1, [2, 0, 1])):
        up_name = f"l{layer_idx}_experts_up"
        down_name = f"l{layer_idx}_experts_down"
        up_key = f"model.language_model.layers.{layer_idx}.moe.experts.up_proj"
        down_key = f"model.language_model.layers.{layer_idx}.moe.experts.down_proj"
        for slot, expert in enumerate(local_slots):
            assert torch.equal(
                core.w[up_name][slot].view(torch.uint8),
                ckpt[up_key].view(torch.uint8)[expert, 32:64],
            )
            assert torch.equal(
                core.w[up_name + "_scale"][slot],
                ckpt[up_key + "_scale"][expert, 32:64],
            )
            assert torch.equal(
                core.w[down_name][slot].view(torch.uint8),
                ckpt[down_key].view(torch.uint8)[expert, :, 32:64],
            )
            assert torch.equal(
                core.w[down_name + "_scale"][slot],
                ckpt[down_key + "_scale"][expert, :, 1:2],
            )

    # 4) Unquantized path (dt_bias _fp32 transform), TP-sharded BF16 lm_head, and missing-key guard.
    dt_key = "model.language_model.layers.0.mixer.dt_bias"
    assert torch.equal(core.w["l0_gdp_dt_bias"], ckpt[dt_key][3:4].float())
    assert torch.equal(lm_head.weight, full_head[48:64])
    bad_ckpt = dict(ckpt)
    bad_ckpt.pop("model.language_model.layers.0.moe.experts.down_proj_scale")
    with pytest.raises(ValueError, match="Checkpoint manifest mismatch"):
        mxfp8_weights.load(SimpleNamespace(model=core, lm_head=lm_head), bad_ckpt)


def test_nvfp4_sm90_load_end_to_end_segmented_scales_and_eplb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """nvfp4__sm_90__default.weights.load shards mixed NVFP4/FP8/BF16, KV scales, and EPLB."""
    _patch_cpu_init(monkeypatch)
    cfg = _tiny_cfg()
    mapping = _tiny_mapping()
    lb = _tiny_eplb()

    probe_mc = ModelConfig(
        pretrained_config=cfg,
        mapping=mapping,
        moe_load_balancer=lb,
        quant_config=QuantConfig(
            quant_algo=QuantAlgo.MIXED_PRECISION,
            kv_cache_quant_algo=QuantAlgo.NVFP4,
        ),
    )
    probe_layout = WeightLayout.from_config(probe_mc)
    probe_manifest = build_manifest(probe_layout)
    excluded: list[str] = []
    recipe: dict[str, QuantConfig] = {"lm_head": QuantConfig(quant_algo="FP8")}
    for name in probe_layout.matrix_shapes():
        sources = {key for key, *_ in probe_manifest[name]}
        if name.endswith("_router"):
            excluded.extend(key.removesuffix(".weight") for key in sources)
            continue
        for key in sources:
            mod = key.rsplit(".", 1)[0]
            if name.endswith("_idx"):
                recipe[mod] = QuantConfig(quant_algo="FP8")
            else:
                recipe[mod] = QuantConfig(quant_algo="NVFP4", group_size=16)

    mc = ModelConfig(
        pretrained_config=cfg,
        mapping=mapping,
        moe_load_balancer=lb,
        quant_config=QuantConfig(
            quant_algo=QuantAlgo.MIXED_PRECISION,
            kv_cache_quant_algo=QuantAlgo.NVFP4,
            exclude_modules=excluded,
        ),
        quant_config_dict=recipe,
    )
    core = nvfp4_modeling.Nvfp4Sm90Decoder(mc)
    assert core.nvfp4_kv is True
    assert core.slices == {"tp_rank": 3, "moe_ep_rank": 1, "moe_tp_rank": 1}
    assert len(core.projections["l1_qkv"]) == 3
    assert len(core.projections["l1_idx"]) == 2

    full_head = _fp8_pattern((cfg.vocab_size, cfg.hidden_size), offset=201)
    ckpt: dict[str, torch.Tensor] = {
        "lm_head.weight": full_head,
        "lm_head.input_scale": torch.tensor(0.25, dtype=torch.float32),
        "lm_head.weight_scale": torch.tensor(0.5, dtype=torch.float32),
    }
    bank_scale2: dict[tuple[str, int], float] = {}
    for idx, (name, entries) in enumerate(core.weight_manifest.items()):
        if name.endswith("_qkv"):
            ckpt[entries[1][0].removesuffix(".weight") + ".k_scale"] = torch.tensor(
                2.0, dtype=torch.float32
            )
            ckpt[entries[2][0].removesuffix(".weight") + ".v_scale"] = torch.tensor(
                4.0, dtype=torch.float32
            )
        if name not in core.projections:
            for entry_idx, (key, *_) in enumerate(entries):
                if key in ckpt:
                    continue
                shape = _full_unquantized_shape(core, name, entries)
                pat = _bf16_pattern(shape, offset=idx * 11 + entry_idx * 3 + 5)
                ckpt[key] = pat if name.endswith("_gdp_dt_bias") else pat.to(core.w[name].dtype)
            continue

        for p_idx, part in enumerate(core.projections[name]):
            if part.is_bank:
                full_rows = (
                    cfg.moe_intermediate_size
                    if name.endswith("experts_up")
                    else cfg.moe_latent_size
                )
                full_cols = (
                    cfg.moe_latent_size
                    if name.endswith("experts_up")
                    else cfg.moe_intermediate_size
                )
                for e in range(cfg.n_routed_experts):
                    mod = part.module(e)
                    s2 = 0.25 + 0.0625 * (idx + 1) + 0.015625 * e
                    bank_scale2[(name, e)] = s2
                    ckpt[mod + ".weight"] = _u8_pattern(
                        (full_rows, full_cols // 2), offset=idx * 31 + e * 7 + 1
                    )
                    ckpt[mod + ".weight_scale"] = _fp8_pattern(
                        (full_rows, full_cols // 16), offset=idx * 19 + e * 5 + 2
                    )
                    ckpt[mod + ".input_scale"] = torch.tensor(1.0, dtype=torch.float32)
                    ckpt[mod + ".weight_scale_2"] = torch.tensor(s2, dtype=torch.float32)
                continue

            mod = part.module()
            rows, cols = part.shape
            if name.endswith("_qkv"):
                full_rows = (
                    cfg.num_attention_heads * cfg.head_dim
                    if p_idx == 0
                    else cfg.num_key_value_heads * cfg.head_dim
                )
                full_cols = cols
            elif len(part.windows) > 1:
                full_rows, full_cols = rows * core.tp_size, cols
            else:
                ((win, _),) = part.windows
                if not win:
                    full_rows, full_cols = rows, cols
                elif len(win) == 1:
                    full_rows, full_cols = rows * core.tp_size, cols
                else:
                    full_rows, full_cols = rows, cols * core.tp_size

            if part.algorithm == "NVFP4":
                ckpt[mod + ".weight"] = _u8_pattern(
                    (full_rows, full_cols // 2), offset=idx * 23 + p_idx * 11 + 1
                )
                ckpt[mod + ".weight_scale"] = _fp8_pattern(
                    (full_rows, full_cols // 16), offset=idx * 17 + p_idx * 9 + 3
                )
                ckpt[mod + ".input_scale"] = torch.tensor(1.0, dtype=torch.float32)
                ckpt[mod + ".weight_scale_2"] = torch.tensor(
                    0.25 + 0.0625 * (p_idx + 1), dtype=torch.float32
                )
            else:
                ckpt[mod + ".weight"] = _fp8_pattern(
                    (full_rows, full_cols), offset=idx * 29 + p_idx * 7 + 2
                )
                ckpt[mod + ".input_scale"] = torch.tensor(0.5 + 0.25 * p_idx, dtype=torch.float32)
                ckpt[mod + ".weight_scale"] = torch.tensor(
                    0.125 + 0.0625 * p_idx, dtype=torch.float32
                )

    lm_head = SimpleNamespace(
        weight=torch.empty((16, cfg.hidden_size), dtype=torch.float8_e4m3fn),
        input_scale=torch.full((), float("nan"), dtype=torch.float32),
        weight_scale=torch.full((), float("nan"), dtype=torch.float32),
        inv_input_scale=torch.full((), float("nan"), dtype=torch.float32),
        kv_scales=torch.full((3,), float("nan"), dtype=torch.float32),
        inv_kv_scales=torch.full((3,), float("nan"), dtype=torch.float32),
    )
    nvfp4_weights.load(SimpleNamespace(model=core, lm_head=lm_head), ckpt)

    # 1) Segmented NVFP4 rows + linear E4M3 block scales on l0_gdp_in (independent row index calc).
    gdp_mod = "model.language_model.layers.0.mixer.in_proj"
    gdp_rows = _expected_gdp_in_rows(cfg, tp_size=4, tp_rank=3)
    assert torch.equal(core.w["l0_gdp_in"], ckpt[gdp_mod + ".weight"][gdp_rows])
    assert torch.equal(
        core.w["l0_gdp_in_weight_scale"],
        ckpt[gdp_mod + ".weight_scale"].view(torch.uint8)[gdp_rows],
    )

    # 2) Column-sharded NVFP4 linear scale slicing on l1_o (tp_rank=3 -> cols 96:128).
    o_mod = "model.language_model.layers.1.self_attn.o_proj"
    assert torch.equal(core.w["l1_o"], ckpt[o_mod + ".weight"][:, 48:64])
    assert torch.equal(
        core.w["l1_o_weight_scale"],
        ckpt[o_mod + ".weight_scale"].view(torch.uint8)[:, 6:8],
    )

    # 3) Multi-source split Q/K/V (replicated KV head at tp_rank=3 -> rows 32:64) + FP8 idx + KV scales.
    q_mod = "model.language_model.layers.1.self_attn.q_proj"
    k_mod = "model.language_model.layers.1.self_attn.k_proj"
    v_mod = "model.language_model.layers.1.self_attn.v_proj"
    assert torch.equal(core.w["l1_qkv_0"], ckpt[q_mod + ".weight"][96:128])
    assert torch.equal(core.w["l1_qkv_1"], ckpt[k_mod + ".weight"][32:64])
    assert torch.equal(
        core.w["l1_qkv_1_weight_scale"],
        ckpt[k_mod + ".weight_scale"].view(torch.uint8)[32:64],
    )
    assert torch.equal(core.w["l1_qkv_2"], ckpt[v_mod + ".weight"][32:64])
    assert torch.equal(
        core.w["l1_qkv_2_weight_scale"],
        ckpt[v_mod + ".weight_scale"].view(torch.uint8)[32:64],
    )
    assert torch.allclose(core.w["l1_kv_scales"], torch.tensor([1.0, 2.0, 4.0]))
    assert torch.allclose(core.w["l1_inv_kv_scales"], torch.tensor([1.0, 0.5, 0.25]))
    for idx_slot, idx_suffix in ((0, "q_proj"), (1, "k_proj")):
        idx_mod = f"model.language_model.layers.1.self_attn.indexer.{idx_suffix}"
        assert torch.equal(
            core.w[f"l1_idx_{idx_slot}"].view(torch.uint8),
            ckpt[idx_mod + ".weight"].view(torch.uint8),
        )
        assert core.w[f"l1_idx_{idx_slot}_input_scale"].item() == pytest.approx(
            0.5 + 0.25 * idx_slot
        )
        assert core.w[f"l1_idx_{idx_slot}_weight_scale"].item() == pytest.approx(
            0.125 + 0.0625 * idx_slot
        )

    # 4) EPLB physical slots + moe_tp_rank=1 row/K-sharding across both layers' up & down banks.
    for layer_idx, local_slots in ((0, [3, 0, 3]), (1, [2, 0, 1])):
        up_name = f"l{layer_idx}_experts_up"
        down_name = f"l{layer_idx}_experts_down"
        for slot, expert in enumerate(local_slots):
            up_mod = f"model.language_model.layers.{layer_idx}.moe.experts.{expert}.up_proj"
            down_mod = f"model.language_model.layers.{layer_idx}.moe.experts.{expert}.down_proj"
            assert torch.equal(core.w[up_name][slot], ckpt[up_mod + ".weight"][32:64])
            assert torch.equal(
                core.w[up_name + "_weight_scale"][slot],
                ckpt[up_mod + ".weight_scale"].view(torch.uint8)[32:64],
            )
            assert core.w[up_name + "_weight_scale_2"][slot].item() == pytest.approx(
                bank_scale2[(up_name, expert)]
            )
            assert torch.equal(core.w[down_name][slot], ckpt[down_mod + ".weight"][:, 16:32])
            assert torch.equal(
                core.w[down_name + "_weight_scale"][slot],
                ckpt[down_mod + ".weight_scale"].view(torch.uint8)[:, 2:4],
            )
            assert core.w[down_name + "_weight_scale_2"][slot].item() == pytest.approx(
                bank_scale2[(down_name, expert)]
            )

    # 5) Unquantized path, TP-sharded FP8 lm_head 0-d scales, and negative manifest guards.
    dt_key = "model.language_model.layers.0.mixer.dt_bias"
    assert torch.equal(core.w["l0_gdp_dt_bias"], ckpt[dt_key][3:4].float())
    assert torch.equal(lm_head.weight.view(torch.uint8), full_head[48:64].view(torch.uint8))
    assert lm_head.input_scale.item() == pytest.approx(0.25)
    assert lm_head.weight_scale.item() == pytest.approx(0.5)
    assert lm_head.inv_input_scale.item() == pytest.approx(4.0)
    assert torch.equal(lm_head.kv_scales, torch.ones((3,), dtype=torch.float32))
    assert torch.equal(lm_head.inv_kv_scales, torch.ones((3,), dtype=torch.float32))

    # Missing both KV scales must still fail when nvfp4_kv=True.
    missing_kv = dict(ckpt)
    missing_kv.pop(k_mod + ".k_scale")
    missing_kv.pop(v_mod + ".v_scale")
    with pytest.raises(ValueError, match="Missing KV calibration"):
        nvfp4_weights.load(SimpleNamespace(model=core, lm_head=lm_head), missing_kv)

    # Missing a non-local logical expert (expert 1 on layer 0) must still fail manifest validation.
    missing_remote_expert = dict(ckpt)
    missing_remote_expert.pop("model.language_model.layers.0.moe.experts.1.down_proj.weight_scale")
    with pytest.raises(ValueError, match="Checkpoint manifest mismatch"):
        nvfp4_weights.load(SimpleNamespace(model=core, lm_head=lm_head), missing_remote_expert)
