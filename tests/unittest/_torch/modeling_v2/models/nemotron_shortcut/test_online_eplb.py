# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Nemotron Shortcut online EPLB registration, weight sharing, binding, and scope."""

from __future__ import annotations

import os
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

import tensorrt_llm.bindings.internal.runtime as _tbr
from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.catalog.moe import eplb as eplb_mod
from tensorrt_llm._torch.modeling_v2.catalog.moe.eplb import EplbLayer, EplbLayers, EplbSlots
from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import mxfp8_quantize
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.expert_placement import (
    create_placements,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.manifest import (
    WeightLayout,
    build_manifest,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mtp import DraftLayer
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.multimodal import ShortcutMedia
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_10x__default.modeling import (
    ShortcutMxfp8ForCausalLM,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_10x__default.weights import (
    _load_projection as mxfp8_load_projection,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_10x__default.weights import (
    _share_experts as mxfp8_share_experts,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default.modeling import (
    ShortcutNvfp4ForCausalLM,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default.ops import (
    Nvfp4Projection,
    grouped_quantized_experts,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default.weights import (
    Projection,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default.weights import (
    _load_projection as nvfp4_load_projection,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default.weights import (
    _share_experts as nvfp4_share_experts,
)
from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import (
    MoeLoadBalancer,
    MoeLoadBalancerIterContext,
)
from tensorrt_llm._torch.speculative.utils import update_spec_config_from_model_config
from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig, MTPDecodingConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

requires_host_accessible = pytest.mark.skipif(
    not torch.cuda.is_available() or not _tbr.is_host_accessible_device_memory_supported(),
    reason="online EPLB requires CUDA with host-accessible device memory",
)
requires_sm10x_host_accessible = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3))
    or not _tbr.is_host_accessible_device_memory_supported(),
    reason="requires Blackwell SM100/SM103 with host-accessible device memory",
)


class _RecordingSharer:
    def __init__(self) -> None:
        self.shared: dict[tuple[int, str], torch.Tensor] = {}
        self.preregistered: dict[tuple[int, str], tuple[torch.dtype, tuple[int, ...]]] = {}
        self.finalized = 0

    def share_host_tensor_with_shape(self, expert_id: int, name: str, tensor: torch.Tensor) -> None:
        assert tensor.device.type == "cpu" and tensor.is_contiguous()
        key = (expert_id, name)
        assert key not in self.shared
        self.shared[key] = tensor.clone()

    def pre_register_host_tensor_with_shape(
        self, expert_id: int, name: str, dtype: torch.dtype, shape: tuple[int, ...]
    ) -> None:
        self.preregistered[(expert_id, name)] = (dtype, tuple(shape))

    def finalize_layer_weights(self) -> None:
        self.finalized += 1


class _RecordingLayer:
    def __init__(
        self,
        online: bool,
        load_expert_ids: list[int],
        *,
        repeat_count: int = 1,
        log: list[tuple[str, str]] | None = None,
        name: str = "",
    ) -> None:
        self.online = online
        self.load_expert_ids = list(load_expert_ids)
        self.repeat_count = repeat_count
        self.host_tensor_sharer = _RecordingSharer()
        self.initial_assignments: list[int] | None = None
        self.registered_slots: dict[tuple[int, str], torch.Tensor] = {}
        self.migrated_ptrs: list[int] = []
        self.calls: list = []
        self._log = log
        self._name = name

    def _rec(self, entry) -> None:
        self.calls.append(entry)
        if self._log is not None:
            self._log.append((self._name, entry if isinstance(entry, str) else entry[0]))

    def is_dynamic_routing(self) -> bool:
        return self.online

    def get_load_expert_ids(self) -> list[int]:
        return list(self.load_expert_ids)

    def set_initial_weight_assignments(self, assignments: list[int]) -> None:
        self.initial_assignments = list(assignments)

    def make_tensor_host_accessible(self, tensor: torch.Tensor) -> None:
        tensor.set_(tensor.clone())
        self.migrated_ptrs.append(tensor.data_ptr())

    def register_weight_slot(self, local_slot: int, name: str, tensor: torch.Tensor) -> None:
        self.registered_slots[(local_slot, name)] = tensor

    def start_wait_gpu_stage(self) -> None:
        self._rec("wait")

    def done_wait_gpu_stage(self) -> None:
        self._rec("waited")

    def update_statistic_with_global_ids(
        self, ids: torch.Tensor, is_first_stage: bool, is_last_stage: bool
    ) -> None:
        self._rec(("count", ids.tolist(), is_first_stage, is_last_stage))

    def start_set_cpu_stage(self) -> None:
        self._rec("set")

    def done_set_cpu_stage(self) -> None:
        self._rec("done")


class _RecordingBalancer:
    def __init__(self, online: bool, load_expert_ids: list[int]) -> None:
        self.online = online
        self.load_expert_ids = list(load_expert_ids)
        self.layers: list[_RecordingLayer] = []
        self._next_repeat = 1

    def is_static_routing(self) -> bool:
        return not self.online

    def set_repeated_for_next_layer(self, count: int) -> None:
        self._next_repeat = count

    def add_layer(
        self, expert_count: int, top_k: int, local_slots: int, aux_stream=None
    ) -> _RecordingLayer:
        layer = _RecordingLayer(self.online, self.load_expert_ids, repeat_count=self._next_repeat)
        self._next_repeat = 1
        self.layers.append(layer)
        return layer


def _tiny_model_config(
    *,
    quant: QuantAlgo | None = None,
    rank: int = 0,
    world: int = 4,
    moe_tp: int = 2,
    moe_ep: int = 2,
    updates: int = 1,
    num_slots: int = 10,
    mtp_enabled: bool = True,
    mtp_bf16: bool = True,
    expert_inter: int = 192,
    latent: int = 128,
) -> ModelConfig:
    cfg = NemotronShortcutTextConfig(
        architectures=[NemotronShortcutTextConfig.causal_lm_architecture],
        dtype=torch.bfloat16,
        vocab_size=64,
        hidden_size=64,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=64,
        index_topk=None,
        gdp_num_heads=4,
        gdp_num_groups=4,
        gdp_head_dim=64,
        gdp_key_head_dim=128,
        gdp_conv_kernel=4,
        gdp_g_clamp_value=20.0,
        residual_in_fp32=True,
        moe_router_bias_space="logit",
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=expert_inter * moe_tp,
        moe_shared_expert_intermediate_size=256,
        moe_latent_size=latent,
        block_types=["shortcut_moe_attn", "shortcut_moe_gdp"],
        num_nextn_predict_layers=2,
        mtp_use_repeated_layer=True,
        moe_shortcut_disable_mtp=True,
    )
    spec = MTPDecodingConfig(max_draft_len=2) if mtp_enabled else None
    if spec is not None:
        update_spec_config_from_model_config(spec, cfg)
    placement = [7, 6, 5, 4, 0, 3, 2, 1, 0, 7][:num_slots]
    assignments = {0: placement, 1: list(reversed(placement))}
    if mtp_enabled:
        assignments[2] = placement[1:] + placement[:1]
    lb = MoeLoadBalancerConfig(
        num_slots=num_slots,
        layer_updates_per_iter=updates,
        initial_global_assignments=assignments,
    )
    mapping = Mapping(
        world_size=world,
        rank=rank,
        tp_size=world,
        moe_tp_size=moe_tp,
        moe_ep_size=moe_ep,
    )
    model_config = ModelConfig(
        pretrained_config=cfg,
        mapping=mapping,
        spec_config=spec,
        moe_load_balancer=lb,
        quant_config=QuantConfig(quant_algo=quant),
    )
    if quant in (QuantAlgo.MIXED_PRECISION, QuantAlgo.MXFP8):
        layout = WeightLayout.from_config(replace(model_config, moe_load_balancer=None))
        manifest = build_manifest(layout)
        excluded = []
        mixed_recipe = {"lm_head": QuantConfig(quant_algo="FP8")}
        for name, shape in layout.matrix_shapes().items():
            sources = {key for key, *_ in manifest[name]}
            is_mtp_bank = mtp_bf16 and name.startswith("mtp_experts_")
            if (
                name.endswith("_router")
                or is_mtp_bank
                or (quant == QuantAlgo.MXFP8 and len(shape) != 3)
            ):
                excluded.extend(key.removesuffix(".weight") for key in sources)
            else:
                for key in sources:
                    mixed_recipe[key.rsplit(".", 1)[0]] = QuantConfig(
                        quant_algo="NVFP4", group_size=16
                    )
        model_config.quant_config.exclude_modules = excluded
        if quant == QuantAlgo.MIXED_PRECISION:
            model_config.quant_config_dict = mixed_recipe
    return model_config


def _patch_cpu_decoder_init(monkeypatch, balancer: _RecordingBalancer) -> None:
    monkeypatch.setattr(dec_mod, "allreduce_group_args", lambda mapping, **kw: {})
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=1, major=10, minor=3),
    )
    monkeypatch.setattr(torch.cuda, "Stream", lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(eplb_mod, "get_moe_load_balancer", lambda: balancer)


@pytest.mark.cpu_only
def test_create_placements_registers_trunk_and_mtp_in_order(monkeypatch) -> None:
    balancer = _RecordingBalancer(online=True, load_expert_ids=[0, 1, 2, 3])
    monkeypatch.setattr(torch.cuda, "Stream", lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(eplb_mod, "get_moe_load_balancer", lambda: balancer)

    cfg = _tiny_model_config(mtp_enabled=True)
    layers, placements = create_placements(
        cfg,
        cfg.pretrained_config.block_types,
        ("shortcut_moe_attn", "shortcut_moe_gdp"),
        cfg.pretrained_config.n_routed_experts,
        cfg.pretrained_config.num_experts_per_tok,
        mtp_enabled=True,
        mtp_repeat_count=2,
    )
    assert list(placements) == ["l0_", "l1_", "mtp_"]
    assert list(layers) == [placements["l0_"], placements["l1_"], placements["mtp_"]]
    assert [layer.repeat_count for layer in balancer.layers] == [1, 1, 2]

    balancer_no_mtp = _RecordingBalancer(online=True, load_expert_ids=[0, 1, 2, 3])
    monkeypatch.setattr(eplb_mod, "get_moe_load_balancer", lambda: balancer_no_mtp)
    layers2, placements2 = create_placements(
        cfg,
        cfg.pretrained_config.block_types,
        ("shortcut_moe_attn", "shortcut_moe_gdp"),
        cfg.pretrained_config.n_routed_experts,
        cfg.pretrained_config.num_experts_per_tok,
        mtp_enabled=False,
    )
    assert list(placements2) == ["l0_", "l1_"]
    assert len(layers2) == 2


@pytest.mark.cpu_only
def test_mxfp8_online_share_experts_matches_slot_load_with_padding(monkeypatch) -> None:
    balancer = _RecordingBalancer(online=True, load_expert_ids=[0, 1, 2, 3])
    _patch_cpu_decoder_init(monkeypatch, balancer)
    monkeypatch.setattr(
        torch.ops.trtllm,
        "block_scale_interleave",
        lambda linear: mxfp8_quantize._swizzle(linear),
    )
    # expert_inter=160 (non-multiple of 128) exercises 128-row/col zero padding.
    mc = _tiny_model_config(
        quant=QuantAlgo.MXFP8, rank=2, updates=1, mtp_enabled=True, mtp_bf16=True, expert_inter=160
    )
    with patch("tensorrt_llm._torch.speculative.get_spec_worker", return_value=MagicMock()):
        model = ShortcutMxfp8ForCausalLM(mc)
    core = model.model
    with pytest.raises(RuntimeError, match="has no host expert copies"):
        core.bind_eplb_slots()

    cfg = mc.pretrained_config
    ne, ei, lat = cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.moe_latent_size
    ckpt: dict[str, torch.Tensor] = {}
    for prefix in ("l0_", "l1_", "mtp_"):
        for plane in ("up", "down"):
            param = f"{prefix}experts_{plane}"
            key = core.weight_manifest[param][0][0]
            shape = (ne, ei, lat) if plane == "up" else (ne, lat, ei)
            if param in core.mxfp8_shapes:
                raw = torch.arange(shape[0] * shape[1] * shape[2]).reshape(shape)
                ckpt[key] = (raw % 113).to(torch.float8_e4m3fn)
                ckpt[key + "_scale"] = (raw[..., ::32] % 251 + 1).to(torch.uint8)
            else:
                ckpt[key] = (
                    torch.arange(shape[0] * shape[1] * shape[2], dtype=torch.float32)
                    .reshape(shape)
                    .remainder(29)
                    .to(torch.bfloat16)
                )

    # Load quantized slots through _load_projection and share host copies through _share_experts.
    for prefix in ("l0_", "l1_"):
        for plane in ("up", "down"):
            param = f"{prefix}experts_{plane}"
            mxfp8_load_projection(
                ckpt,
                core.weight_manifest[param],
                core.w[param],
                core.w[param + "_scale"],
                core.mxfp8_shapes[param],
            )
    mxfp8_share_experts(core, core.weight_manifest, ckpt)

    # Every expert held by both a local slot and host_experts must match byte for byte.
    for prefix in ("l0_", "l1_"):
        eplb = core.expert_placements[prefix]
        sharer = eplb.balancer_layer.host_tensor_sharer
        assert sharer.finalized == 1
        for local, expert in enumerate(eplb.slots.slot_experts):
            if expert not in eplb.host_experts:
                continue
            for plane in ("up", "down"):
                param = f"{prefix}experts_{plane}"
                torch.testing.assert_close(
                    sharer.shared[(expert, plane)].view(torch.uint8),
                    core.w[param][local].view(torch.uint8),
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    sharer.shared[(expert, f"{plane}_scale")],
                    core.w[f"{param}_scale"][local],
                    rtol=0,
                    atol=0,
                )

    # BF16 MTP layer shares only up/down (no scale planes).
    mtp_eplb = core.expert_placements["mtp_"]
    assert set(core.slot_weights("mtp_")) == {"up", "down"}
    assert mtp_eplb.balancer_layer.host_tensor_sharer.finalized == 1
    assert (0, "up_scale") not in mtp_eplb.balancer_layer.host_tensor_sharer.shared

    model.cache_derived_state()
    with pytest.raises(NotImplementedError, match="Reloading weights under online EPLB"):
        model.load_weights(ckpt)


@pytest.mark.cpu_only
def test_nvfp4_online_share_experts_and_derived_scale_views(monkeypatch) -> None:
    balancer = _RecordingBalancer(online=True, load_expert_ids=[0, 1, 2, 3])
    _patch_cpu_decoder_init(monkeypatch, balancer)
    monkeypatch.setattr(
        torch.ops.trtllm,
        "block_scale_interleave",
        lambda linear: linear.flip(-1).contiguous(),
    )
    # expert_inter=192 (divisible by 64, not 128) exercises 128-row padding on up_proj.
    mc = _tiny_model_config(
        quant=QuantAlgo.MIXED_PRECISION,
        rank=2,
        updates=1,
        mtp_enabled=True,
        mtp_bf16=True,
        expert_inter=192,
        latent=128,
    )
    with patch("tensorrt_llm._torch.speculative.get_spec_worker", return_value=MagicMock()):
        model = ShortcutNvfp4ForCausalLM(mc)
    core = model.model

    cfg = mc.pretrained_config
    ne, ei, lat = cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.moe_latent_size
    ckpt: dict[str, torch.Tensor] = {}
    for prefix in ("l0_", "l1_", "mtp_"):
        for plane in ("up", "down"):
            param = f"{prefix}experts_{plane}"
            (part,) = core.projections[param]
            rows, cols = (ei, lat) if plane == "up" else (lat, ei)
            for expert in range(ne):
                mod = part.module(expert)
                if part.algorithm == "BF16":
                    ckpt[mod + ".weight"] = torch.full(
                        (rows, cols), float(expert + 1), dtype=torch.bfloat16
                    )
                    continue
                ckpt[mod + ".weight"] = (
                    (torch.arange(rows * (cols // 2)) + expert * 7).remainder(251).to(torch.uint8)
                ).reshape(rows, cols // 2)
                ckpt[mod + ".weight_scale"] = (
                    (0.5 + ((torch.arange(rows * (cols // 16)) + expert) % 4) * 0.25)
                    .to(torch.float8_e4m3fn)
                    .reshape(rows, cols // 16)
                )
                ckpt[mod + ".input_scale"] = torch.tensor(
                    0.0625 * (expert + 1), dtype=torch.float32
                )
                ckpt[mod + ".weight_scale_2"] = torch.tensor(
                    0.5 + 0.125 * expert, dtype=torch.float32
                )

    for prefix in ("l0_", "l1_", "mtp_"):
        for plane in ("up", "down"):
            (part,) = core.projections[f"{prefix}experts_{plane}"]
            nvfp4_load_projection(part, core.w, ckpt)
    nvfp4_share_experts(core, ckpt)

    for prefix in ("l0_", "l1_"):
        eplb = core.expert_placements[prefix]
        sharer = eplb.balancer_layer.host_tensor_sharer
        assert sharer.finalized == 1
        assert set(core.slot_weights(prefix)) == {
            "up",
            "up_weight_scale",
            "up_inv_input_scale",
            "up_alpha",
            "down",
            "down_weight_scale",
            "down_inv_input_scale",
            "down_alpha",
        }
        for local, expert in enumerate(eplb.slots.slot_experts):
            if expert not in eplb.host_experts:
                continue
            for plane in ("up", "down"):
                param = f"{prefix}experts_{plane}"
                torch.testing.assert_close(
                    sharer.shared[(expert, plane)], core.w[param][local], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    sharer.shared[(expert, f"{plane}_weight_scale")],
                    core.w[f"{param}_weight_scale"][local],
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    sharer.shared[(expert, f"{plane}_inv_input_scale")],
                    core.w[f"{param}_inv_input_scale"][local],
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    sharer.shared[(expert, f"{plane}_alpha")],
                    core.w[f"{param}_alpha"][local],
                    rtol=0,
                    atol=0,
                )

    # Bind slots before building views, then verify views track in-place migrations.
    model.cache_derived_state()
    up_view = core._layers[0]["experts_up"]
    assert isinstance(up_view, Nvfp4Projection)
    assert up_view.weight.data_ptr() == core.w["l0_experts_up"].data_ptr()
    assert up_view.block_scales.data_ptr() == core.w["l0_experts_up_weight_scale"].data_ptr()
    assert (
        up_view.inverse_input_scale.data_ptr() == core.w["l0_experts_up_inv_input_scale"].data_ptr()
    )
    assert up_view.alpha.data_ptr() == core.w["l0_experts_up_alpha"].data_ptr()
    # Mutating the registered slot tensor updates the view immediately.
    rec0 = core.expert_placements["l0_"].balancer_layer
    rec0.registered_slots[(0, "up_alpha")].fill_(42.5)
    assert up_view.alpha[0].item() == 42.5

    assert set(core.slot_weights("mtp_")) == {"up", "down"}
    with pytest.raises(NotImplementedError, match="Reloading weights under online EPLB"):
        model.load_weights(ckpt)


@pytest.mark.cpu_only
def test_forward_scope_releases_trunk_and_mtp_across_steps_and_errors(monkeypatch) -> None:
    log: list[tuple[str, str]] = []
    layers = EplbLayers()
    slots = EplbSlots.without_eplb(8, 2, 0)
    trunk = _RecordingLayer(online=True, load_expert_ids=[0, 1, 2, 3], log=log, name="l0")
    mtp = _RecordingLayer(
        online=True, load_expert_ids=[0, 1, 2, 3], repeat_count=2, log=log, name="mtp"
    )
    eplb_trunk = layers.add(EplbLayer(trunk, slots))
    eplb_mtp = layers.add(EplbLayer(mtp, slots))
    monkeypatch.setattr(eplb_mod, "eplb_route", lambda ids, layer, offset: ids)

    # Minimal stub core driving ShortcutDecoder.moe and DraftLayer.forward directly.
    core = SimpleNamespace(
        eplb=layers,
        attn_dp=False,
        topk=2,
        routed_scale=1.0,
        moe_ep_rank=0,
        clamp=16.0,
        eps=1e-5,
        num_layers=1,
        tp_reduce=lambda x: x,
        mm=lambda x, w, out_dtype=None: torch.zeros(
            (x.shape[0], w.shape[-1]), dtype=out_dtype or x.dtype
        ),
        _norm=lambda x, w: x,
        _mlp=lambda x, up, down, tp_reduce: torch.zeros_like(x),
        attention=lambda *args, **kwargs: torch.zeros((2, 4)),
    )
    core.moe = dec_mod.ShortcutDecoder.moe.__get__(core, dec_mod.ShortcutDecoder)

    def make_moe_p(placement):
        return {
            "placement": placement,
            "router": torch.zeros((4, 8)),
            "router_bias": torch.zeros(8),
            "fc1_latent": torch.zeros((4, 4)),
            "fc2_norm": torch.ones(4),
            "fc2_latent": torch.zeros((4, 4)),
            "shared_up": torch.zeros((4, 4)),
            "shared_down": torch.zeros((4, 4)),
            "experts_up": torch.zeros((4, 4, 4)),
            "experts_down": torch.zeros((4, 4, 4)),
            "expert_op": lambda latent,
            slot_ids,
            weights,
            up,
            down,
            ep_rank,
            clamp: torch.zeros_like(latent),
        }

    p_trunk = make_moe_p(eplb_trunk)
    core.mtp = {
        **make_moe_p(eplb_mtp),
        "enorm": torch.ones(4),
        "hnorm": torch.ones(4),
        "eh": torch.zeros((8, 4)),
        "norm_in": torch.ones(4),
        "pre_moe_norm": torch.ones(4),
        "final_norm": torch.ones(4),
    }
    draft = DraftLayer(core, None)
    x = torch.zeros((2, 4))
    embed = torch.zeros((8, 4))
    ids = torch.zeros((2,), dtype=torch.int32)

    # 1) Normal MTP2 step: trunk closes immediately; MTP counts twice and closes at scope exit.
    with layers.forward_scope():
        core.moe(p_trunk, x, x, None, core.tp_reduce)
        draft.forward(embed, ids, x, None, 0, {}, None, None, False)
        draft.forward(embed, ids, x, None, 0, {}, None, None, False)
    assert [c for c in trunk.calls if not isinstance(c, tuple)] == ["wait", "waited", "set", "done"]
    trunk_counts = [c for c in trunk.calls if isinstance(c, tuple)]
    assert len(trunk_counts) == 1 and trunk_counts[0][2:] == (True, True)
    mtp_counts = [c for c in mtp.calls if isinstance(c, tuple)]
    assert [c[2:] for c in mtp_counts] == [(True, False), (False, False), (False, True)]
    assert mtp_counts[-1][1] == []
    assert [c for c in mtp.calls if not isinstance(c, tuple)] == ["wait", "waited", "set", "done"]

    # 2) Zero-draft step (prefill): MTP never runs but scope still takes and releases it in order.
    log.clear()
    with layers.forward_scope():
        core.moe(p_trunk, x, x, None, core.tp_reduce)
    assert log == [
        ("l0", "wait"),
        ("l0", "waited"),
        ("l0", "count"),
        ("l0", "set"),
        ("mtp", "wait"),
        ("mtp", "waited"),
        ("mtp", "set"),
        ("l0", "done"),
        ("mtp", "done"),
    ]

    # 3) Exception before any MoE layer runs (e.g. multimodal admission failure in ShortcutMedia):
    # every registered layer is still handed back in registration order.
    log.clear()

    class _Base:
        def __init__(self) -> None:
            self.model = SimpleNamespace(eplb=layers)
            self.vision = None

        def forward(self, *args, **kwargs):
            raise AssertionError("should not be reached")

    class _Media(ShortcutMedia, _Base):
        def __init__(self) -> None:
            _Base.__init__(self)

    media_model = _Media()
    with pytest.raises(ValueError, match="disable_mm_encoder=True"):
        media_model.forward(SimpleNamespace(num_contexts=1), multimodal_params=[object()])
    assert log == [
        ("l0", "wait"),
        ("l0", "waited"),
        ("l0", "set"),
        ("mtp", "wait"),
        ("mtp", "waited"),
        ("mtp", "set"),
        ("l0", "done"),
        ("mtp", "done"),
    ]


@requires_sm10x_host_accessible
def test_nvfp4_real_online_balancer_migrates_weights_and_derived_scales() -> None:
    """Real online MoeLoadBalancer migrates NVFP4 weights, swizzled scales, and derived
    inv_input_scale/alpha into bound slots so Nvfp4Projection stays exact after migration."""
    device = torch.device("cuda")
    experts, ep_size, top_k = 8, 2, 2
    hidden = 128
    config = MoeLoadBalancerConfig(num_slots=12, layer_updates_per_iter=1)
    slots = EplbSlots.from_config(config, 0, experts, ep_size, 0)

    # Build a synthetic NVFP4 checkpoint with distinct weights and scales per expert.
    channel = torch.arange(hidden, device=device)
    ckpt: dict[str, torch.Tensor] = {}
    for proj in ("up_proj", "down_proj"):
        for expert in range(experts):
            mod = f"moe.experts.{expert}.{proj}"
            col = (channel + expert + (proj == "down_proj")) % hidden
            packed = torch.zeros((hidden, hidden // 2), device=device, dtype=torch.uint8)
            code = 2 + 2 * ((channel + expert) % 2)
            packed[channel, col // 2] = (code << (4 * (col % 2))).to(torch.uint8)
            scales = (
                0.5
                + ((channel[:, None] + torch.arange(hidden // 16, device=device) + expert) % 4) / 4
            ).to(torch.float8_e4m3fn)
            ckpt[mod + ".weight"] = packed.cpu()
            ckpt[mod + ".weight_scale"] = scales.cpu()
            ckpt[mod + ".input_scale"] = torch.tensor(
                0.0625 + expert * 0.03125, dtype=torch.float32
            )
            ckpt[mod + ".weight_scale_2"] = torch.tensor(0.5 + expert * 0.25, dtype=torch.float32)

    parts = {
        plane: Projection(
            f"l0_experts_{plane}",
            f"moe.experts.{plane}_proj",
            "NVFP4",
            (slots.local_slots, hidden, hidden),
            [((slots.slot_experts, slice(None)), None)],
        )
        for plane in ("up", "down")
    }
    w = torch.nn.ParameterDict()
    for part in parts.values():
        part.declare(
            w,
            lambda *shape, dtype=torch.bfloat16: torch.nn.Parameter(
                torch.empty(shape, dtype=dtype, device=device), requires_grad=False
            ),
        )
        nvfp4_load_projection(part, w, ckpt)

    # Build reference single-expert slot tensors for every logical expert.
    ref_parts = {}
    for plane, part in parts.items():
        ref_part = Projection(
            f"ref_{plane}",
            part.source,
            "NVFP4",
            (experts, hidden, hidden),
            [((tuple(range(experts)), slice(None)), None)],
        )
        ref_w: dict[str, torch.nn.Parameter] = {}
        ref_part.declare(
            ref_w,
            lambda *shape, dtype=torch.bfloat16: torch.nn.Parameter(
                torch.empty(shape, dtype=dtype, device=device), requires_grad=False
            ),
        )
        nvfp4_load_projection(ref_part, ref_w, ckpt)
        ref_parts[plane] = ref_w

    balancer = MoeLoadBalancer(
        0, ep_size, 1, shared_memory_base_name=f"shortcut_nvfp4_eplb_{os.getpid()}"
    )
    try:
        layers = EplbLayers()
        with balancer:
            eplb = layers.register(slots, top_k)
        slot_weights = {plane: w[f"l0_experts_{plane}"] for plane in ("up", "down")} | {
            f"{plane}_{suffix}": w[f"l0_experts_{plane}_{suffix}"]
            for plane in ("up", "down")
            for suffix in ("weight_scale", "inv_input_scale", "alpha")
        }
        core = SimpleNamespace(
            eplb_host_copies=set(),
            expert_placements={"l0_": eplb},
            projections={f"l0_experts_{plane}": [part] for plane, part in parts.items()},
            slot_weights=lambda prefix: slot_weights,
        )
        nvfp4_share_experts(core, ckpt)
        eplb.bind_slots(slot_weights)
        balancer.register_weight_slots_after_to_cuda()
        balancer.finalize_model()

        # Build views AFTER bind_slots, as ShortcutForCausalLM.cache_derived_state does.
        up_view = parts["up"].view(w)
        down_view = parts["down"].view(w)
        assert up_view.alpha.data_ptr() % 16 == 0
        assert down_view.alpha.data_ptr() % 16 == 0

        hot = torch.tensor([[6, 7]] * 40 + [[2, 3]] * 24, dtype=torch.int32, device=device)
        for updates in (True, False):
            balancer.set_iter_info(enable_statistic=True, enable_update_weights=updates)
            with MoeLoadBalancerIterContext(balancer):
                with layers.forward_scope():
                    eplb.prepare()
                    if updates:
                        with eplb.call(hot[:40], last=False):
                            pass
                        with eplb.call(hot[40:], last=False):
                            pass
                    else:
                        with eplb.call(hot, last=True) as (routed, _):
                            # Run the real NVFP4 grouped expert kernel on migrated slots.
                            x = torch.ones(
                                (hot.shape[0], hidden), dtype=torch.bfloat16, device=device
                            )
                            scores = torch.full(
                                (hot.shape[0], top_k), 0.5, dtype=torch.bfloat16, device=device
                            )
                            out = grouped_quantized_experts(
                                x, routed, scores, up_view, down_view, 0, 16.0
                            )
                    eplb.release()
        torch.cuda.synchronize()

        placement = eplb.balancer_layer.get_old_rank_expert_ids()
        mine = list(placement[0])
        assert {6, 7} & set(mine), placement
        for local, expert in enumerate(mine):
            for plane in ("up", "down"):
                ref_w = ref_parts[plane]
                assert torch.equal(w[f"l0_experts_{plane}"][local], ref_w[f"ref_{plane}"][expert])
                assert torch.equal(
                    w[f"l0_experts_{plane}_weight_scale"][local],
                    ref_w[f"ref_{plane}_weight_scale"][expert],
                )
                assert torch.equal(
                    w[f"l0_experts_{plane}_inv_input_scale"][local],
                    ref_w[f"ref_{plane}_inv_input_scale"][expert],
                )
                assert torch.equal(
                    w[f"l0_experts_{plane}_alpha"][local],
                    ref_w[f"ref_{plane}_alpha"][expert],
                )
        # Verify the kernel output on rank 0's migrated slots matches an unmigrated local-expert view.
        ref_up = Nvfp4Projection(
            ref_parts["up"]["ref_up"][mine],
            ref_parts["up"]["ref_up_weight_scale"][mine],
            ref_parts["up"]["ref_up_inv_input_scale"][mine],
            ref_parts["up"]["ref_up_alpha"][mine],
            hidden,
        )
        ref_down = Nvfp4Projection(
            ref_parts["down"]["ref_down"][mine],
            ref_parts["down"]["ref_down_weight_scale"][mine],
            ref_parts["down"]["ref_down_inv_input_scale"][mine],
            ref_parts["down"]["ref_down_alpha"][mine],
            hidden,
        )
        expected = grouped_quantized_experts(x, routed, scores, ref_up, ref_down, 0, 16.0)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
    finally:
        balancer.shutdown()
