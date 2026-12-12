# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Kimi K3.1 SM103 DEP NVFP4 A4W4 MegaMoE target, weight packing, and staging."""

import os
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization import QuantAlgo

_PKG = "tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep"
_MEGAMOE_MOD = import_module(f"{_PKG}.kernels.moe.dep_nvfp4_megamoe")
_OPS_MOD = import_module(f"{_PKG}.ops.moe.dep_nvfp4_megamoe")
_WEIGHTS_MOD = import_module(f"{_PKG}.weights")
_MODELING_MOD = import_module(f"{_PKG}.modeling")

select_tactic = _MEGAMOE_MOD.select_tactic
K31DepNvfp4MegaMoeExperts = _OPS_MOD.K31DepNvfp4MegaMoeExperts
load_mega_nvfp4_expert = _OPS_MOD.load_mega_nvfp4_expert
ModelingV2KimiK31ProNvfp4Sm103Dep = _MODELING_MOD.ModelingV2KimiK31ProNvfp4Sm103Dep


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("guarded", "aux", "capture", "small", "first", "expected"),
    [
        (True, False, False, False, True, ["native", "main", "route"]),
        (True, True, False, False, True, ["native", "aux", "route"]),
        (True, True, False, True, True, ["small", "aux", "route"]),
        (True, False, True, False, True, ["native", "route"]),
        (False, False, False, False, True, ["native", "route"]),
        (True, False, False, False, False, ["route"]),
    ],
)
def test_gpu_weight_updater_wait_precedes_routing(
    monkeypatch, guarded, aux, capture, small, first, expected
):
    calls = []
    x = torch.empty(1)
    balancer = SimpleNamespace(
        start_wait_gpu_stage=lambda: calls.append("native"),
        aux_stream=SimpleNamespace(synchronize=lambda: calls.append("aux")),
    )
    experts = SimpleNamespace(
        _workspace=object(),
        layer_load_balancer=balancer,
        _decode_eplb=SimpleNamespace(start=lambda: calls.append("small")) if small else None,
        _sync_eplb_wait=guarded,
        _context_weight_wait=None,
        _logical_ids=x,
        _bias=lambda: None,
        routed_scaling_factor=1,
        _padded_ep_size=0,
    )
    bucket = SimpleNamespace(max_tokens=1, _replace=lambda **kwargs: None)
    monkeypatch.setattr(_OPS_MOD, "select_bucket", lambda *args: bucket)
    monkeypatch.setattr(_OPS_MOD, "do_multi_stream", lambda: aux)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capture)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda device: SimpleNamespace(synchronize=lambda: calls.append("main")),
    )

    class ReachedRouting(Exception):
        pass

    def route(*args, **kwargs):
        calls.append("route")
        raise ReachedRouting

    monkeypatch.setattr(_OPS_MOD, "stage_route_and_nvfp4", route)
    with pytest.raises(ReachedRouting):
        K31DepNvfp4MegaMoeExperts._run_chunk(experts, x, x, 32 if small else 8192, first=first)
    assert calls == expected


def _make_experts(
    *,
    ep_size: int = 16,
    ep_rank: int = 0,
    num_experts: int = 896,
    top_k: int = 16,
    hidden_size: int = 3584,
    intermediate_size: int = 3072,
) -> K31DepNvfp4MegaMoeExperts:
    model_config = SimpleNamespace(extra_attrs={}, max_num_tokens=256)
    mapping = Mapping(
        world_size=ep_size,
        rank=ep_rank,
        tp_size=ep_size,
        moe_ep_size=ep_size,
        enable_attention_dp=True,
    )
    return K31DepNvfp4MegaMoeExperts(
        model_config,
        mapping,
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        gate_cap=4.0,
        linear_cap=25.0,
        layer_idx=1,
        e_score_correction_bias=lambda: torch.zeros(num_experts, dtype=torch.float32),
        routed_scaling_factor=1.0,
    )


def _make_nvfp4_expert_tensors(
    base: str,
    expert_idx: int,
    *,
    hidden: int = 256,
    inter: int = 128,
    w1_ws2: float = 0.25,
    w3_ws2: float = 0.25,
    w2_ws2: float = 0.5,
    input_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    prefix = f"{base}.{expert_idx}"
    w1 = torch.arange(inter * (hidden // 2), dtype=torch.int64).remainder(256).to(torch.uint8)
    w1 = w1.view(inter, hidden // 2)
    w3 = (w1 + 17).to(torch.uint8)
    w2 = torch.arange(hidden * (inter // 2), dtype=torch.int64).remainder(256).to(torch.uint8)
    w2 = w2.view(hidden, inter // 2)
    # Use raw valid finite E4M3FN byte patterns (0x08..0x7E) viewed as float8_e4m3fn.
    w1_sf_u8 = (
        torch.arange(inter * (hidden // 16), dtype=torch.int64)
        .remainder(110)
        .add(8)
        .to(torch.uint8)
    ).view(inter, hidden // 16)
    w3_sf_u8 = (
        torch.arange(inter * (hidden // 16), dtype=torch.int64)
        .add(31)
        .remainder(110)
        .add(8)
        .to(torch.uint8)
    ).view(inter, hidden // 16)
    w2_sf_u8 = (
        torch.arange(hidden * (inter // 16), dtype=torch.int64)
        .add(7)
        .remainder(110)
        .add(8)
        .to(torch.uint8)
    ).view(hidden, inter // 16)
    return {
        f"{prefix}.w1.weight": w1,
        f"{prefix}.w1.weight_scale": w1_sf_u8.view(torch.float8_e4m3fn),
        f"{prefix}.w1.weight_scale_2": torch.tensor(w1_ws2, dtype=torch.float32),
        f"{prefix}.w1.input_scale": torch.tensor(input_scale, dtype=torch.float32),
        f"{prefix}.w3.weight": w3,
        f"{prefix}.w3.weight_scale": w3_sf_u8.view(torch.float8_e4m3fn),
        f"{prefix}.w3.weight_scale_2": torch.tensor(w3_ws2, dtype=torch.float32),
        f"{prefix}.w3.input_scale": torch.tensor(input_scale, dtype=torch.float32),
        f"{prefix}.w2.weight": w2,
        f"{prefix}.w2.weight_scale": w2_sf_u8.view(torch.float8_e4m3fn),
        f"{prefix}.w2.weight_scale_2": torch.tensor(w2_ws2, dtype=torch.float32),
        f"{prefix}.w2.input_scale": torch.tensor(input_scale, dtype=torch.float32),
    }


def _dspark_step(
    real_gens,
    pads,
    *,
    rows_per_req=6,
    ctx_tokens=0,
    num_ctx=0,
    variant=0,
    adp_dummy=False,
    ragged=False,
    max_draft_len=5,
    extra_gen_tokens=0,
):
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import cuda_graph_dummy_request_id

    request_ids = list(range(100, 100 + num_ctx)) + list(range(1000, 1000 + real_gens))
    if adp_dummy:
        request_ids.append(0)
    request_ids += [
        cuda_graph_dummy_request_id(max_draft_len, variant=variant, max_draft_len=max_draft_len)
    ] * pads
    num_generations = real_gens + pads + int(adp_dummy)
    attn = SimpleNamespace(
        num_tokens=ctx_tokens + num_generations * rows_per_req + extra_gen_tokens,
        num_generations=num_generations,
        num_ctx_tokens=ctx_tokens,
    )
    spec = SimpleNamespace(
        request_ids=request_ids, max_draft_len=max_draft_len, is_ragged_verify=ragged
    )
    return attn, spec


@pytest.mark.cpu_only
@pytest.mark.parametrize(("explicit_ep", "pp_size"), [(False, 1), (True, 1), (True, 2)])
def test_dep24_persistent_moe_mix_resolves_implicit_and_explicit_ep24(
    monkeypatch, explicit_ep, pp_size
):
    import functools

    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    monkeypatch.setattr(_MODELING_MOD, "_persistent_x_available", lambda: True)
    extra = {"moe_ep_size": 24, "moe_tp_size": 1} if explicit_ep else {}
    mapping = Mapping(
        world_size=24 * pp_size,
        rank=0,
        tp_size=24,
        pp_size=pp_size,
        enable_attention_dp=True,
        **extra,
    )
    if not explicit_ep:
        assert not getattr(mapping, "moe_tp_ep_user_specified", False)
        assert mapping.moe_ep_size == 1
    _, resolved_ep = _MODELING_MOD.K31Nvfp4MoE._select_moe_tp_ep(mapping)
    assert resolved_ep == 24

    # Exercise K31Nvfp4DecoderLayer.__init__ directly with stubbed sublayers to confirm
    # _dep24_persistent_moe_mix and linear_attn._verify_op gate on pp_size == 1.
    class _FakeKda(_MODELING_MOD.K31Nvfp4DepKDALinearAttention):
        def __init__(self, *args, **kwargs):
            nn.Module.__init__(self)

    class _FakeMlp(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    monkeypatch.setattr(_MODELING_MOD, "K31Nvfp4DepKDALinearAttention", _FakeKda)
    monkeypatch.setattr(_MODELING_MOD, "K31SituMLP", _FakeMlp)
    monkeypatch.setattr(_MODELING_MOD.tray_weights, "enabled", lambda *a: False)
    cfg = SimpleNamespace(
        hidden_size=128,
        intermediate_size=256,
        num_experts=None,
        first_k_dense_replace=1,
        rms_norm_eps=1e-6,
        attn_res_block_size=12,
        linear_attn_config={"kda_layers": [1], "full_attn_layers": []},
    )
    mc = SimpleNamespace(
        mapping=mapping,
        moe_load_balancer=None,
        extra_attrs={},
        max_batch_size=32,
        max_num_tokens=192,
        spec_config=None,
        allreduce_strategy=None,
    )
    aux = {
        _MODELING_MOD.AuxStreamType.Attention: None,
        _MODELING_MOD.AuxStreamType.MoeShared: None,
        _MODELING_MOD.AuxStreamType.MoeChunkingOverlap: None,
    }
    layer = _MODELING_MOD.K31Nvfp4DecoderLayer(mc, cfg, 0, aux)
    assert layer._dep24_persistent_moe_mix is (pp_size == 1)
    assert layer.linear_attn._share_packed_conv is (pp_size == 1)
    if pp_size == 1:
        assert isinstance(layer.linear_attn._verify_op, functools.partial)
        assert layer.linear_attn._verify_op.func is _MODELING_MOD.kda_mtp_verify
        assert layer.linear_attn._verify_op.keywords == {
            "wide_k5": True,
            "stream_wide_state": True,
        }
    else:
        assert layer.linear_attn._verify_op is _MODELING_MOD.kda_mtp_verify


@pytest.mark.cpu_only
def test_build_mtp_conv_weights_share_packed_views_and_reload():
    """Sharing _packed_conv_weight must keep disjoint parameter views, shapes/strides, and refresh FP32 on reload."""
    dim, width = 8, 4
    attn = SimpleNamespace(
        q_conv1d=_MODELING_MOD._weight_holder(dim, 1, width, dtype=torch.bfloat16),
        k_conv1d=_MODELING_MOD._weight_holder(dim, 1, width, dtype=torch.bfloat16),
        v_conv1d=_MODELING_MOD._weight_holder(dim, 1, width, dtype=torch.bfloat16),
    )
    q0 = torch.arange(dim * width, dtype=torch.bfloat16).view(dim, 1, width)
    k0 = (torch.arange(dim * width, dtype=torch.bfloat16) + 100).view(dim, 1, width)
    v0 = (torch.arange(dim * width, dtype=torch.bfloat16) + 200).view(dim, 1, width)
    with torch.no_grad():
        attn.q_conv1d.weight.copy_(q0)
        attn.k_conv1d.weight.copy_(k0)
        attn.v_conv1d.weight.copy_(v0)
    attn.v_conv1d.weight.requires_grad_(False)
    orig_params = (attn.q_conv1d.weight, attn.k_conv1d.weight, attn.v_conv1d.weight)

    _MODELING_MOD.K31KDALinearAttention._build_mtp_conv_weights(attn, share_packed=True)

    packed = attn._packed_conv_weight
    assert packed.shape == (3 * dim, width)
    assert packed.dtype == torch.bfloat16
    assert packed.is_contiguous()
    for idx, (conv, orig_p, expected) in enumerate(
        zip((attn.q_conv1d, attn.k_conv1d, attn.v_conv1d), orig_params, (q0, k0, v0))
    ):
        assert conv.weight is orig_p
        assert conv.weight.shape == (dim, 1, width)
        assert conv.weight.stride() == (width, width, 1)
        assert conv.weight.is_contiguous()
        assert conv.weight.untyped_storage().data_ptr() == packed.untyped_storage().data_ptr()
        assert conv.weight.storage_offset() == idx * dim * width
        assert torch.equal(conv.weight, expected)
    assert attn.q_conv1d.weight.requires_grad is True
    assert attn.v_conv1d.weight.requires_grad is False
    for w_f32, expected in zip(attn._mtp_conv_weights, (q0, k0, v0)):
        assert w_f32.dtype == torch.float32
        assert torch.equal(w_f32, expected.squeeze(1).float())

    # Reloading into the shared parameters and rebuilding must refresh both packed and FP32 verify weights.
    q1 = q0 + 1
    k1 = k0 + 2
    v1 = v0 + 3
    with torch.no_grad():
        attn.q_conv1d.weight.copy_(q1)
        attn.k_conv1d.weight.copy_(k1)
        attn.v_conv1d.weight.copy_(v1)
    assert torch.equal(packed[:dim], q1.squeeze(1))
    assert torch.equal(packed[dim : 2 * dim], k1.squeeze(1))
    assert torch.equal(packed[2 * dim :], v1.squeeze(1))

    _MODELING_MOD.K31KDALinearAttention._build_mtp_conv_weights(attn, share_packed=True)
    for w_f32, expected in zip(attn._mtp_conv_weights, (q1, k1, v1)):
        assert torch.equal(w_f32, expected.squeeze(1).float())


@pytest.mark.cpu_only
@pytest.mark.parametrize("ep_size,expected_local", [(8, 112), (16, 56), (32, 28)])
def test_nvfp4_megamoe_experts_param_shapes(ep_size, expected_local):
    assert _OPS_MOD.Dep24ExpertWeightPanels.CELLS and _OPS_MOD.Dep24StagePart.CELLS
    experts = _make_experts(ep_size=ep_size, ep_rank=1)
    assert experts.expert_size_per_partition == expected_local
    assert experts.initial_local_expert_ids == list(range(expected_local, 2 * expected_local))
    assert tuple(experts.mega_fc1_weight.shape) == (expected_local, 6144, 1792)
    assert experts.mega_fc1_weight.dtype == torch.uint8
    assert tuple(experts.mega_fc1_weight_sf.shape) == (expected_local, 6144 * (3584 // 16))
    assert experts.mega_fc1_weight_sf.dtype == torch.uint8
    assert tuple(experts.mega_fc2_weight.shape) == (expected_local, 3584, 1536)
    assert experts.mega_fc2_weight.dtype == torch.uint8
    assert tuple(experts.mega_fc2_weight_sf.shape) == (expected_local, 3584 * (3072 // 16))
    assert experts.mega_fc2_weight_sf.dtype == torch.uint8
    assert tuple(experts.fc1_alpha.shape) == (expected_local,)
    assert tuple(experts.fc2_alpha.shape) == (expected_local,)
    assert tuple(experts.fc1_norm_const.shape) == (expected_local,)
    assert experts.fc1_alpha.dtype == torch.float32
    assert experts.fc2_alpha.dtype == torch.float32
    assert experts.fc1_norm_const.dtype == torch.float32
    assert torch.equal(experts.fc1_norm_const, torch.ones(expected_local, dtype=torch.float32))


@pytest.mark.cpu_only
def test_load_mega_nvfp4_expert_packs_weights_scales_and_alphas():
    hidden, inter = 256, 128
    experts = _make_experts(
        ep_size=2,
        ep_rank=0,
        num_experts=4,
        top_k=2,
        hidden_size=hidden,
        intermediate_size=inter,
    )
    # Simulate uninitialized post-meta-init storage to confirm loader writes fc1_norm_const=1.0.
    experts.fc1_norm_const.data.zero_()
    base = "model.layers.1.block_sparse_moe.experts"
    tensors = _make_nvfp4_expert_tensors(
        base, 1, hidden=hidden, inter=inter, w1_ws2=0.125, w3_ws2=0.125, w2_ws2=0.375
    )

    load_mega_nvfp4_expert(experts, base, 1, 1, 1, tensors.__getitem__)

    assert 1 in experts._mega_nvfp4_loaded_slots
    expected_fc1 = _OPS_MOD._interleave_gate_up_2d(
        tensors[f"{base}.1.w1.weight"], tensors[f"{base}.1.w3.weight"], inter
    )
    assert torch.equal(experts.mega_fc1_weight[1], expected_fc1)
    assert torch.equal(experts.mega_fc2_weight[1], tensors[f"{base}.1.w2.weight"])

    expected_fc1_sf = _OPS_MOD._blocked_sf_2d(
        _OPS_MOD._interleave_gate_up_2d(
            tensors[f"{base}.1.w1.weight_scale"].view(torch.uint8),
            tensors[f"{base}.1.w3.weight_scale"].view(torch.uint8),
            inter,
        ),
        experts.mega_fc1_weight_sf.shape[1],
    )
    expected_fc2_sf = _OPS_MOD._blocked_sf_2d(
        tensors[f"{base}.1.w2.weight_scale"].view(torch.uint8),
        experts.mega_fc2_weight_sf.shape[1],
    )
    assert torch.equal(experts.mega_fc1_weight_sf[1], expected_fc1_sf)
    assert torch.equal(experts.mega_fc2_weight_sf[1], expected_fc2_sf)
    assert experts.fc1_alpha[1].item() == pytest.approx(0.125)
    assert experts.fc2_alpha[1].item() == pytest.approx(0.375)
    assert experts.fc1_norm_const[1].item() == pytest.approx(1.0)

    with pytest.raises(ValueError, match="loaded twice"):
        load_mega_nvfp4_expert(experts, base, 1, 1, 1, tensors.__getitem__)


@pytest.mark.cpu_only
def test_load_mega_nvfp4_expert_rejects_non_unit_input_scale():
    hidden, inter = 256, 128
    experts = _make_experts(
        ep_size=2, ep_rank=0, num_experts=4, top_k=2, hidden_size=hidden, intermediate_size=inter
    )
    base = "model.layers.1.block_sparse_moe.experts"
    tensors = _make_nvfp4_expert_tensors(base, 0, hidden=hidden, inter=inter, input_scale=0.5)
    with pytest.raises(ValueError, match="unit input_scale"):
        load_mega_nvfp4_expert(experts, base, 0, 0, 0, tensors.__getitem__)


@pytest.mark.cpu_only
def test_load_mega_nvfp4_expert_rejects_mismatched_fc1_weight_scale_2():
    hidden, inter = 256, 128
    experts = _make_experts(
        ep_size=2, ep_rank=0, num_experts=4, top_k=2, hidden_size=hidden, intermediate_size=inter
    )
    base = "model.layers.1.block_sparse_moe.experts"
    tensors = _make_nvfp4_expert_tensors(
        base, 0, hidden=hidden, inter=inter, w1_ws2=0.25, w3_ws2=0.5
    )
    with pytest.raises(ValueError, match="weight_scale_2 differ"):
        load_mega_nvfp4_expert(experts, base, 0, 0, 0, tensors.__getitem__)


@pytest.mark.cpu_only
def test_weights_checkpoint_name_plan_and_key_validation():
    spec = _WEIGHTS_MOD.expert_ckpt_spec(QuantAlgo.NVFP4)
    assert spec.kinds == ("weight", "weight_scale", "weight_scale_2", "input_scale")
    assert spec.loader is load_mega_nvfp4_expert
    assert spec.loaded_slots_attr == "_mega_nvfp4_loaded_slots"

    with pytest.raises(NotImplementedError):
        _WEIGHTS_MOD.expert_ckpt_spec(QuantAlgo.W4A8_MXFP4_MXFP8)

    class _DummySharedMlp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = nn.Linear(64, 128, bias=False, dtype=torch.bfloat16)
            self.down_proj = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)

    class _DummyMoe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.expert_ckpt_spec = spec
            self.ckpt_expert_ids = (0, 1)
            self.routed_experts = _make_experts(
                ep_size=2, ep_rank=0, num_experts=4, top_k=2, hidden_size=256, intermediate_size=128
            )
            self.shared_experts = _DummySharedMlp()
            self.routed_expert_down_proj = nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)

    class _DummyLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.is_moe = True
            self.is_kda = True
            self.linear_attn = nn.Module()
            self.linear_attn.q_proj = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
            self.block_sparse_moe = _DummyMoe()

    class _DummyLlm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_DummyLayer()])
            self.lm_head = nn.Linear(64, 128, bias=False, dtype=torch.bfloat16)

    llm = _DummyLlm()
    name_map, expected_keys, expert_jobs = _WEIGHTS_MOD.checkpoint_name_plan(llm, "")

    assert not any(".routed_experts." in k for k in name_map)
    assert "model.layers.0.self_attn.q_proj.weight" in expected_keys
    assert "model.layers.0.block_sparse_moe.shared_experts.gate_proj.weight" in expected_keys
    assert "model.layers.0.block_sparse_moe.shared_experts.up_proj.weight" in expected_keys
    assert "model.layers.0.block_sparse_moe.shared_experts.down_proj.weight" in expected_keys
    assert len(expert_jobs) == 1

    for eid in (0, 1):
        for proj in ("w1", "w2", "w3"):
            for kind in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
                assert (
                    f"model.layers.0.block_sparse_moe.experts.{eid}.{proj}.{kind}" in expected_keys
                )

    # Include another rank's expert keys alongside all expected keys: validation must succeed.
    ckpt_weights = {k: torch.empty(1) for k in expected_keys}
    ckpt_weights["model.layers.0.block_sparse_moe.experts.2.w1.weight"] = torch.empty(1)
    ckpt_weights["model.layers.0.block_sparse_moe.experts.2.w1.weight_scale_2"] = torch.empty(())
    _WEIGHTS_MOD._validate_checkpoint_keys(llm, ckpt_weights, expected_keys, "")

    # Dropping one NVFP4 scale key must fail validation loudly.
    ckpt_weights.pop("model.layers.0.block_sparse_moe.experts.1.w2.weight_scale_2")
    with pytest.raises(KeyError, match="missing"):
        _WEIGHTS_MOD._validate_checkpoint_keys(llm, ckpt_weights, expected_keys, "")

    # Verify 0-D lazy slice wrapper materializes scalar slices via [()].
    class _FakeZeroDSlice:
        def get_shape(self):
            return []

        def __getitem__(self, idx):
            if idx != ():
                raise IndexError("0-D slice only supports [()]")
            return torch.tensor(1.0, dtype=torch.float32)

    wrapped = _WEIGHTS_MOD._ZeroDSafeWeights({"s": _FakeZeroDSlice()})
    assert torch.equal(wrapped["s"], torch.tensor(1.0, dtype=torch.float32))


@pytest.mark.parametrize(
    "m,cap,live",
    [(40, 40, 40), (84, 120, 60), (192, 192, 132), (360, 384, 300), (480, 512, 420)],
)
def test_stage_route_and_nvfp4_matches_fp4_quantize(m, cap, live):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    stage_route_and_nvfp4 = import_module(
        f"{_PKG}.kernels.moe.dep_nvfp4_stage"
    ).stage_route_and_nvfp4

    x = (torch.randn((m, 3584), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    logits = torch.randn((m, 896), device="cuda", dtype=torch.float32).contiguous()
    bias = torch.randn((896,), device="cuda", dtype=torch.float32).contiguous()
    scale_one = torch.ones(1, dtype=torch.float32, device="cuda")
    ref_q, ref_sf = torch.ops.trtllm.fp4_quantize(x[:live], scale_one, 16, False, False)
    ref_q = ref_q.view(torch.uint8)
    ref_sf = ref_sf.view(torch.uint8).view(live, 3584 // 16)
    bucket = SimpleNamespace(
        max_tokens=cap,
        activation=torch.zeros((cap, 3584 // 2), dtype=torch.uint8, device="cuda"),
        activation_sf=torch.zeros((cap, 3584 // 16), dtype=torch.uint8, device="cuda"),
        topk_idx=torch.zeros((cap, 16), dtype=torch.int64, device="cuda"),
        topk_weights=torch.ones((cap, 16), dtype=torch.float32, device="cuda"),
    )
    rr = torch.tensor([live], dtype=torch.int32, device="cuda") if live < m else None
    stage_route_and_nvfp4(logits, bias, 1.0, x, bucket, real_rows=rr)
    torch.cuda.synchronize()
    assert torch.equal(bucket.activation_sf[:live], ref_sf)
    assert torch.equal(bucket.activation[:live], ref_q)
    assert (bucket.topk_idx[:live] >= 0).all()
    if live < cap:
        assert (bucket.topk_idx[live:] == -1).all()
        assert (bucket.topk_weights[live:] == 0.0).all()


@pytest.mark.cpu_only
def test_dep_mxfp8_kda_and_shared_experts_construction_and_name_plan():
    """Stock ModelOpt NVFP4 builds 1-way MXFP8 KDA + TP1 MXFP8 shared experts on SM103 DEP and
    includes every MXFP8 .weight_scale key in checkpoint_name_plan."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.config import (
        _KDA_MXFP8,
        _SHARED_MXFP8,
        MODELOPT_NVFP4_GROUP_SIZE,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.mxfp8_linear import (
        K31Mxfp8SituMLP,
    )

    hidden, shared_inter = 7168, 6144
    cfg = SimpleNamespace(
        hidden_size=hidden,
        num_experts=896,
        num_experts_per_token=16,
        routed_expert_hidden_size=3584,
        latent_moe_use_norm=True,
        moe_intermediate_size=3072,
        num_shared_experts=2,
        first_k_dense_replace=1,
        intermediate_size=33792,
        rms_norm_eps=1e-6,
        attn_res_block_size=12,
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
        routed_scaling_factor=1.0,
        linear_attn_config={
            "num_heads": 96,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "use_full_rank_gate": True,
            "gate_lower_bound": -5.0,
            "kda_layers": [1, 2],
            "full_attn_layers": [],
        },
    )
    ql = {
        "language_model.model.layers.1.block_sparse_moe.experts": SimpleNamespace(
            quant_algo=QuantAlgo.NVFP4, group_size=MODELOPT_NVFP4_GROUP_SIZE
        ),
        **{
            f"language_model.model.layers.1.block_sparse_moe.shared_experts.{p}": SimpleNamespace(
                quant_algo=QuantAlgo.MXFP8, group_size=None
            )
            for p in _SHARED_MXFP8
        },
        **{
            f"language_model.model.layers.1.self_attn.{p}": SimpleNamespace(
                quant_algo=QuantAlgo.MXFP8, group_size=None
            )
            for p in _KDA_MXFP8
        },
    }
    mapping = Mapping(world_size=8, rank=0, gpus_per_node=4, tp_size=8, enable_attention_dp=True)
    model_config = SimpleNamespace(
        mapping=mapping,
        extra_attrs={},
        max_num_tokens=256,
        max_batch_size=32,
        spec_config=None,
        allreduce_strategy="AUTO",
        moe_load_balancer=None,
        quant_config=SimpleNamespace(
            quant_algo=QuantAlgo.MIXED_PRECISION,
            kv_cache_quant_algo=QuantAlgo.FP8,
            is_module_excluded_from_quantization=lambda _m: False,
        ),
        quant_config_dict=ql,
    )
    aux_streams = {
        _MODELING_MOD.AuxStreamType.Attention: None,
        _MODELING_MOD.AuxStreamType.MoeShared: None,
        _MODELING_MOD.AuxStreamType.MoeChunkingOverlap: None,
    }
    layer = _MODELING_MOD.K31Nvfp4DecoderLayer(model_config, cfg, 1, aux_streams)
    assert isinstance(layer.linear_attn, _MODELING_MOD.K31Nvfp4DepKDALinearAttention)
    assert layer.linear_attn._k31_projection_mapping is None
    assert layer.linear_attn.num_heads == 96
    assert layer.linear_attn.q_proj.weight.shape == (12288, hidden)
    assert layer.linear_attn.q_proj.weight_scale.shape == (12288, hidden // 32)
    assert layer.linear_attn.o_proj.weight.shape == (hidden, 12288)
    assert layer.linear_attn.o_proj.weight_scale.shape == (hidden, 12288 // 32)
    assert isinstance(layer.block_sparse_moe.shared_experts, K31Mxfp8SituMLP)
    assert layer.block_sparse_moe.shared_experts.gate_up_proj.weight.shape == (
        2 * shared_inter,
        hidden,
    )
    assert layer.block_sparse_moe.shared_experts.down_proj.weight.shape == (hidden, shared_inter)
    assert layer.block_sparse_moe.experts_per_rank == 112

    class _DummyLlm(nn.Module):
        def __init__(self, lyr: nn.Module) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([lyr])
            self.lm_head = nn.Linear(hidden, 128, bias=False, dtype=torch.bfloat16)

    _, expected_keys, expert_jobs = _WEIGHTS_MOD.checkpoint_name_plan(_DummyLlm(layer), "")
    assert len(expert_jobs) == 1
    for p in _KDA_MXFP8:
        assert f"model.layers.0.self_attn.{p}.weight" in expected_keys
        assert f"model.layers.0.self_attn.{p}.weight_scale" in expected_keys
    assert "model.layers.0.self_attn.f_b_proj.weight" in expected_keys
    assert "model.layers.0.self_attn.f_b_proj.weight_scale" not in expected_keys
    for p in _SHARED_MXFP8:
        assert f"model.layers.0.block_sparse_moe.shared_experts.{p}.weight" in expected_keys
        assert f"model.layers.0.block_sparse_moe.shared_experts.{p}.weight_scale" in expected_keys


def test_dep_mxfp8_1way_kda_and_shared_experts_gpu_parity_and_cudagraph():
    """SM103 GPU parity + CUDA graph replay for DEP 1-way MXFP8 KDA and TP1 MXFP8 shared experts."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.mxfp8_linear import (
        K31Mxfp8SituMLP,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.rubin_mxfp8_gemm import (
        dequantize_mxfp8,
        mxfp8_scales_to_r128c4,
        quantize_mxfp8_reference,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(20260)
    hidden, shared_inter = 7168, 6144
    mapping = Mapping(world_size=1, rank=0, tp_size=1, enable_attention_dp=True)

    shared = K31Mxfp8SituMLP(
        hidden,
        shared_inter,
        mapping=mapping,
        beta=4.0,
        linear_beta=25.0,
        tp_size=1,
        reduce_output=False,
    ).to(dev)
    gu_fp = (
        torch.randn((2 * shared_inter, hidden), device=dev, dtype=torch.bfloat16, generator=gen)
        * 0.05
    )
    dn_fp = (
        torch.randn((hidden, shared_inter), device=dev, dtype=torch.bfloat16, generator=gen) * 0.05
    )
    gu_q, gu_sf = quantize_mxfp8_reference(gu_fp)
    dn_q, dn_sf = quantize_mxfp8_reference(dn_fp)
    shared.gate_up_proj.weight.data.copy_(gu_q)
    shared.gate_up_proj.weight_scale.data.copy_(gu_sf)
    shared.down_proj.weight.data.copy_(dn_q)
    shared.down_proj.weight_scale.data.copy_(dn_sf)
    shared.finalize_weights()

    gu_dq = dequantize_mxfp8(gu_q, mxfp8_scales_to_r128c4(gu_sf))
    dn_dq = dequantize_mxfp8(dn_q, mxfp8_scales_to_r128c4(dn_sf))
    x = torch.randn((16, hidden), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
    out = shared.low_m_forward(x)
    xq, xsf = quantize_mxfp8_reference(x)
    xd = dequantize_mxfp8(xq, mxfp8_scales_to_r128c4(xsf))
    act_ref = shared.activation((xd @ gu_dq.t()).to(torch.bfloat16))
    aq, asf = quantize_mxfp8_reference(act_ref)
    ref = (dequantize_mxfp8(aq, mxfp8_scales_to_r128c4(asf)) @ dn_dq.t()).to(torch.bfloat16)
    rel_err = (out.float() - ref.float()).norm() / (ref.float().norm() + 1e-6)
    assert rel_err.item() < 0.02, f"DEP TP1 shared rel_err={rel_err.item()}"

    cfg = SimpleNamespace(
        hidden_size=hidden,
        rms_norm_eps=1e-6,
        linear_attn_config={
            "num_heads": 96,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "use_full_rank_gate": True,
            "gate_lower_bound": -5.0,
        },
    )
    kda = _MODELING_MOD.K31Nvfp4DepKDALinearAttention(
        cfg, layer_idx=1, mapping=mapping, aux_stream=torch.cuda.Stream()
    ).to(dev)
    for mod in (
        kda.q_proj,
        kda.k_proj,
        kda.v_proj,
        kda.g_proj,
        kda.f_a_proj,
        kda.b_proj,
        kda.o_proj,
    ):
        w_fp = torch.randn(mod.weight.shape, device=dev, dtype=torch.bfloat16, generator=gen) * 0.05
        wq, wsf = quantize_mxfp8_reference(w_fp)
        mod.weight.data.copy_(wq)
        mod.weight_scale.data.copy_(wsf)
    kda.f_b_proj.weight.data.copy_(
        torch.randn((12288, 128), device=dev, dtype=torch.bfloat16, generator=gen) * 0.05
    )
    kda.finalize_decode_weights()
    assert kda._bfa_proj_weight.shape == (224, hidden)

    x_ver = torch.randn((4, 4, hidden), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
    q, k, v, fg, beta, og = kda._project_verify_inputs(x_ver, 16)
    o_out = kda._project_output(q.view(16, 96, 128))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gq, gk, gv, gfg, gbeta, gog = kda._project_verify_inputs(x_ver, 16)
        go = kda._project_output(gq.view(16, 96, 128))
        gsh = shared.low_m_forward(x)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(gq, q)
    assert torch.equal(gbeta, beta)
    assert torch.equal(gfg, fg)
    assert torch.equal(go, o_out)
    assert torch.equal(gsh, out)


def test_dep_mxfp8_lowm_midm_ctx_and_real_layer1_parity(monkeypatch):
    """SM103 DEP GPU parity across M=16/64/128/256/512 (native low-M, mid-M, m_tiles=2,
    fused situ_and_mul_mxfp8->preq, and FlashInfer CTX mm_mxfp8) + real Layer-1 checkpoint."""
    import json
    from pathlib import Path

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    import torch.nn.functional as F

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import mxfp8_lowm_gemm as mxl
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.mxfp8_linear import (
        K31Mxfp8SituMLP,
        mxfp8_project,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.rubin_mxfp8_gemm import (
        dequantize_mxfp8,
        mxfp8_scales_to_r128c4,
        quantize_mxfp8_reference,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(20261)
    hidden, shared_inter = 7168, 6144
    mapping = Mapping(world_size=1, rank=0, tp_size=1, enable_attention_dp=True)

    # 1. Shared experts TP1 across M=16 (BF16 situ->low_sk2), M=64/128 (situ_mx->mid_sk2),
    #    M=256 (situ_mx->mid2t_sk1), M=512 (situ_mx->FlashInfer cute-dsl).
    shared = K31Mxfp8SituMLP(
        hidden,
        shared_inter,
        mapping=mapping,
        beta=4.0,
        linear_beta=25.0,
        tp_size=1,
        reduce_output=False,
    ).to(dev)
    for proj in (shared.gate_up_proj, shared.down_proj):
        w_fp = (torch.randn(proj.weight.shape, device=dev, generator=gen) * 0.05).to(torch.bfloat16)
        wq, wsf = quantize_mxfp8_reference(w_fp)
        proj.weight.data.copy_(wq)
        proj.weight_scale.data.copy_(wsf)
    shared.finalize_weights()

    for m in (16, 64, 128, 256, 512):
        x = (torch.randn((m, hidden), device=dev, generator=gen) * 0.4).to(torch.bfloat16)
        monkeypatch.setenv(mxl.ENV_MXFP8_LOWM, "1")
        y_fast = shared.low_m_forward(x)
        monkeypatch.setenv(mxl.ENV_MXFP8_LOWM, "0")
        y_cut = shared.low_m_forward(x)
        cos = F.cosine_similarity(
            y_fast.float().reshape(1, -1), y_cut.float().reshape(1, -1)
        ).item()
        assert cos > 0.998, f"DEP Shared M={m} fast vs cutlass cos={cos}"

    # 2. DEP o_proj (7168, 12288) at M=256 (mid2t_sk1) and M=512 (FlashInfer mm_mxfp8 cute-dsl).
    wo_fp = (torch.randn((7168, 12288), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
    wo_q, wo_sf2d = quantize_mxfp8_reference(wo_fp)
    wo_sf = mxfp8_scales_to_r128c4(wo_sf2d)
    wo_dq = dequantize_mxfp8(wo_q, wo_sf)
    for m in (16, 64, 256, 512):
        x = (torch.randn((m, 12288), device=dev, generator=gen) * 0.4).to(torch.bfloat16)
        monkeypatch.setenv(mxl.ENV_MXFP8_LOWM, "1")
        y_fast = mxfp8_project(x, wo_q, wo_sf)
        ref = (x.double() @ wo_dq.double().t()).to(torch.bfloat16)
        cos = F.cosine_similarity(y_fast.float().reshape(1, -1), ref.float().reshape(1, -1)).item()
        assert cos > 0.998, f"DEP o_proj M={m} cos={cos}"

    # 3. Real Layer-1 official Kimi-K3.1-Pro-NVFP4 DEP KDA + Shared Experts parity & CUDA graph.
    ckpt_dir = Path(os.path.join(os.environ.get("LLM_MODELS_ROOT", ""), "Kimi-K3.1-Pro-NVFP4"))
    index_path = ckpt_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        return

    from safetensors import safe_open

    tcfg = json.loads((ckpt_dir / "config.json").read_text())["text_config"]
    wm = json.loads(index_path.read_text())["weight_map"]
    prefix = "language_model.model.layers.1."
    kda_projs = ("q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj", "o_proj")
    needed = [
        *(f"{prefix}self_attn.{p}.weight" for p in kda_projs),
        *(f"{prefix}self_attn.{p}.weight_scale" for p in kda_projs),
        f"{prefix}self_attn.f_b_proj.weight",
        *(
            f"{prefix}block_sparse_moe.shared_experts.{p}.weight"
            for p in ("gate_proj", "up_proj", "down_proj")
        ),
        *(
            f"{prefix}block_sparse_moe.shared_experts.{p}.weight_scale"
            for p in ("gate_proj", "up_proj", "down_proj")
        ),
    ]
    by_shard: dict[str, list[str]] = {}
    for k in needed:
        by_shard.setdefault(wm[k], []).append(k)
    raw = {}
    for shard, keys in by_shard.items():
        with safe_open(str(ckpt_dir / shard), framework="pt", device="cpu") as f:
            for k in keys:
                raw[k] = f.get_tensor(k)

    cfg = SimpleNamespace(**tcfg)
    kda = _MODELING_MOD.K31Nvfp4DepKDALinearAttention(
        cfg, layer_idx=1, mapping=mapping, aux_stream=torch.cuda.Stream()
    ).to(dev)
    for p in ("q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj", "o_proj"):
        getattr(kda, p).weight.data.copy_(raw[f"{prefix}self_attn.{p}.weight"])
        getattr(kda, p).weight_scale.data.copy_(raw[f"{prefix}self_attn.{p}.weight_scale"])
    kda.f_b_proj.weight.data.copy_(raw[f"{prefix}self_attn.f_b_proj.weight"])
    kda.finalize_decode_weights()

    shared.gate_up_proj.weight.data[:shared_inter].copy_(
        raw[f"{prefix}block_sparse_moe.shared_experts.gate_proj.weight"]
    )
    shared.gate_up_proj.weight.data[shared_inter:].copy_(
        raw[f"{prefix}block_sparse_moe.shared_experts.up_proj.weight"]
    )
    shared.gate_up_proj.weight_scale.data[:shared_inter].copy_(
        raw[f"{prefix}block_sparse_moe.shared_experts.gate_proj.weight_scale"]
    )
    shared.gate_up_proj.weight_scale.data[shared_inter:].copy_(
        raw[f"{prefix}block_sparse_moe.shared_experts.up_proj.weight_scale"]
    )
    shared.down_proj.weight.data.copy_(
        raw[f"{prefix}block_sparse_moe.shared_experts.down_proj.weight"]
    )
    shared.down_proj.weight_scale.data.copy_(
        raw[f"{prefix}block_sparse_moe.shared_experts.down_proj.weight_scale"]
    )
    shared.finalize_weights()

    for m in (16, 64, 256):
        x_ver = (torch.randn((m // 4, 4, hidden), device=dev, generator=gen) * 0.4).to(
            torch.bfloat16
        )
        monkeypatch.setenv(mxl.ENV_MXFP8_LOWM, "1")
        q_f, _, _, fg_f, b_f, _ = kda._project_verify_inputs(x_ver, m)
        o_f = kda._project_output(q_f.view(m, 96, 128))
        sh_f = shared.low_m_forward(x_ver.view(m, hidden))

        monkeypatch.setenv(mxl.ENV_MXFP8_LOWM, "0")
        q_c, _, _, fg_c, b_c, _ = kda._project_verify_inputs(x_ver, m)
        o_c = kda._project_output(q_f.view(m, 96, 128))
        sh_c = shared.low_m_forward(x_ver.view(m, hidden))

        for tag, a, b in (
            ("q", q_f, q_c),
            ("fg", fg_f, fg_c),
            ("beta", b_f, b_c),
            ("o", o_f, o_c),
            ("shared", sh_f, sh_c),
        ):
            cos = F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item()
            assert cos > 0.998, f"DEP Real Layer-1 M={m} {tag} cos={cos}"

    # Bit-exact CUDA graph replay at M=64 on real Layer-1 DEP weights.
    monkeypatch.setenv(mxl.ENV_MXFP8_LOWM, "1")
    x64 = (torch.randn((16, 4, hidden), device=dev, generator=gen) * 0.4).to(torch.bfloat16)
    p_e = kda._project_verify_inputs(x64, 64)
    o_e = kda._project_output(p_e[0].view(64, 96, 128))
    sh_e = shared.low_m_forward(x64.view(64, hidden))
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gp = kda._project_verify_inputs(x64, 64)
        go = kda._project_output(gp[0].view(64, 96, 128))
        gsh = shared.low_m_forward(x64.view(64, hidden))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(gp[0], p_e[0])
    assert torch.equal(gp[3], p_e[3])
    assert torch.equal(gp[4], p_e[4])
    assert torch.equal(go, o_e)
    assert torch.equal(gsh, sh_e)
