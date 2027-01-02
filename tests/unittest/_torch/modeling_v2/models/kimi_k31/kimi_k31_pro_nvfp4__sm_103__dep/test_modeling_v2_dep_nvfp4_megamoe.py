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
    ("local_rows", "max_peer_rows", "mode", "expect_normalized"),
    [
        (8192, 8192, "eager", True),
        (8128, 8192, "eager", True),
        (8144, 8144, "eager", True),
        (8127, 8192, "eager", False),
        (0, 8192, "eager", False),
        (8192, 8192, "unprepared", False),
        (8192, 8192, "capture", False),
        (8192, 8192, "grad", False),
        (8192, 8192, "hook", False),
        (8144, 9000, "eager", False),
        (100, 100, "eager", False),
        (8144, 8192, "fp16", False),
    ],
)
def test_context_normalization_ownership(
    monkeypatch, local_rows, max_peer_rows, mode, expect_normalized
):
    """The normalized return owns its values after the symmetric bucket is overwritten."""
    calls = []
    symmetric_result = (
        torch.arange(local_rows * 4, dtype=torch.float32).to(torch.bfloat16).view(local_rows, 4)
    )
    dtype = torch.float16 if mode == "fp16" else torch.bfloat16
    inputs = torch.ones_like(symmetric_result, dtype=dtype)
    ready_event = object()

    def norm(result, weight, epsilon):
        return result.clone()

    monkeypatch.setattr(_MODELING_MOD, "flashinfer_rmsnorm", norm)
    monkeypatch.setattr(_OPS_MOD, "flashinfer_rmsnorm", norm)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: mode == "capture")
    monkeypatch.setattr(
        _MODELING_MOD,
        "maybe_execute_in_parallel",
        lambda first, second, *args, **kwargs: (first(), second()),
    )

    class Experts(nn.Module):
        ep_size = 10
        shared_overlap_min_rows = 8128
        layer_load_balancer = None
        run_normalized_context = _OPS_MOD.K31DepNvfp4MegaMoeExperts.run_normalized_context

        def __init__(self):
            super().__init__()
            self._context_consume_norm = mode != "unprepared"

        def forward(self, x, logits, **kwargs):
            calls.append(("raw", kwargs.get("expert_ready_event")))
            return symmetric_result.to(dtype=x.dtype, copy=True)

        def _run_chunk(self, x, logits, maximum, *, expert_ready_event):
            assert (
                x.is_contiguous()
                and logits.is_contiguous()
                and (maximum == max_peer_rows)
                and (expert_ready_event is ready_event)
            )
            calls.append(("borrowed", expert_ready_event))
            return symmetric_result

    class Shared(nn.Module):
        def low_m_forward(self, x):
            return x

        def accepts_context_mx(self, x):
            return False

    moe = _MODELING_MOD.K31Nvfp4MoE.__new__(_MODELING_MOD.K31Nvfp4MoE)
    nn.Module.__init__(moe)
    moe._pp_shared_overlap = True
    moe._fused_head = False
    moe._early_fp32_router = False
    moe._route_events = None
    moe._route_stream = None
    moe.moe_main_event = ready_event
    moe.moe_shared_event = object()
    moe.shared_expert_stream = object()
    moe.routed_expert_norm = SimpleNamespace(weight=None, variance_epsilon=1e-06)
    moe.routed_experts = Experts()
    moe.shared_experts = Shared()
    moe.routed_expert_down_proj = object()
    moe.routed_expert_up_proj = object()
    moe._router_logits = lambda x: torch.zeros((len(x), 4))
    moe._routed_projection = lambda x, projection: x
    if mode == "hook":
        moe.routed_experts.register_forward_hook(
            lambda mod, inputs, result: calls.append(("hook", result is symmetric_result))
        )
    with torch.set_grad_enabled(mode == "grad"):
        y, _ = moe(inputs, [local_rows, max_peer_rows], return_parts=True)
    assert (calls[0][0] == "borrowed") == expect_normalized and sum(
        (call[0] == "hook" for call in calls)
    ) == int(mode == "hook")
    assert y.dtype == dtype
    saved = y.clone()
    symmetric_result.fill_(float("nan"))
    assert torch.equal(saved.view(torch.int16), y.view(torch.int16)) and (
        not y.numel() or y.data_ptr() != symmetric_result.data_ptr()
    )


def _make_experts(
    *,
    ep_size: int = 16,
    ep_rank: int = 0,
    pp_size: int = 1,
    num_experts: int = 896,
    top_k: int = 16,
    hidden_size: int = 3584,
    intermediate_size: int = 3072,
    load_balancer: SimpleNamespace | None = None,
    layer_idx: int = 1,
    max_tokens: int = 256,
) -> K31DepNvfp4MegaMoeExperts:
    model_config = SimpleNamespace(
        extra_attrs={}, max_num_tokens=max_tokens, moe_load_balancer=load_balancer
    )
    mapping = Mapping(
        world_size=pp_size * ep_size,
        rank=ep_rank,
        tp_size=ep_size,
        pp_size=pp_size,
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
        layer_idx=layer_idx,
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
@pytest.mark.parametrize("updates,assignments", [(0, None), (1, [[0]])])
def test_nvfp4_experts_reject_static_placement(updates, assignments):
    config = SimpleNamespace(
        mode="standard",
        layer_updates_per_iter=updates,
        num_slots=900,
        initial_global_assignments=assignments,
    )
    with (
        torch.device("meta"),
        pytest.raises(ValueError, match="online updates and default initial slots"),
    ):
        _make_experts(ep_size=10, pp_size=4, load_balancer=config)


@pytest.mark.cpu_only
@pytest.mark.parametrize("ep_size", [2, *range(4, 13)])
def test_pp4_frozen_expert_ownership(ep_size, monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_prefill,
    )

    monkeypatch.setattr(pp_prefill, "disagg_role", lambda: "context")
    monkeypatch.setattr(pp_prefill, "mxfp8_lowm_enabled", lambda: True)
    monkeypatch.setattr(pp_prefill, "ctx_cublas_rows", lambda rows: True)
    monkeypatch.setenv(pp_prefill.ENV_PP_MOE_SHARED_OVERLAP, "1")
    monkeypatch.setenv(pp_prefill.ENV_PP_EP8_SHARED_OVERLAP, "1")
    monkeypatch.delenv(pp_prefill.ENV_KDA_FUSED_GNQ, raising=False)
    monkeypatch.delenv(pp_prefill._ENV_KDA_FUSED_GNQ_ALIAS, raising=False)

    mapping = _check_frozen_partition(ep_size, stage=2, layer_idx=1, max_tokens=256)
    cfg = SimpleNamespace(
        mapping=mapping, moe_load_balancer=None, max_num_tokens=8192, use_cuda_graph=False
    )
    assert pp_prefill.pp_moe_shared_overlap_enabled(cfg, mapping, True, object())
    assert (8192 in pp_prefill.kda_fused_gnq_rows(mapping)) is (ep_size >= 6)
    if ep_size == 9:
        _check_frozen_partition(ep_size, stage=0, layer_idx=55, max_tokens=8192)
        cfg.moe_load_balancer = SimpleNamespace(layer_updates_per_iter=0)
        assert not pp_prefill.pp_moe_shared_overlap_enabled(cfg, mapping, True, object())
        cfg.moe_load_balancer = None
    monkeypatch.setattr(pp_prefill, "disagg_role", lambda: "generation")
    assert not pp_prefill.pp_moe_shared_overlap_enabled(cfg, mapping, True, object())
    assert not pp_prefill.kda_fused_gnq_rows(mapping)


def _check_frozen_partition(ep_size, stage, layer_idx, max_tokens):
    owned = []
    minimum, long_ranks = divmod(896, ep_size)
    for rank in range(ep_size):
        with torch.device("meta"):
            experts = _make_experts(
                ep_size=ep_size,
                ep_rank=stage * ep_size + rank,
                pp_size=4,
                layer_idx=layer_idx,
                max_tokens=max_tokens,
            )
        assert experts.layer_load_balancer is None
        assert experts._padded_ep_size == (ep_size if long_ranks else 0)
        assert experts.expert_size_per_partition == minimum + (rank < long_ranks)
        assert experts.slots_per_rank == (896 + ep_size - 1) // ep_size
        assert experts.slot_start == rank * experts.slots_per_rank
        assert experts.mega_fc1_weight.shape[0] == experts.slots_per_rank
        owned.extend(experts.initial_local_expert_ids)
    assert owned == list(range(896))
    return experts.mapping


def _mock_megamoe_kernel(monkeypatch, ep):
    kernel = SimpleNamespace(get_workspace_sizes=lambda: (0, 0))
    monkeypatch.setattr(_MEGAMOE_MOD, "_build_kernel", lambda *args: kernel)
    monkeypatch.setattr(_MEGAMOE_MOD.symm_mem, "empty", torch.empty)
    monkeypatch.setattr(
        _MEGAMOE_MOD.symm_mem,
        "rendezvous",
        lambda *args, **kwargs: SimpleNamespace(buffer_ptrs=(0,) * ep),
    )


def _decode_workspace(monkeypatch, ep, capacity, *, wide_shared_verify=False):
    _mock_megamoe_kernel(monkeypatch, ep)

    return _MEGAMOE_MOD.build_nvfp4_megamoe_workspace(
        None,
        0,
        ep,
        (896 + ep - 1) // ep,
        3584,
        3072,
        16,
        capacity,
        torch.device("meta"),
        zero_eplb=True,
        allow_weight_panels=True,
        wide_shared_verify=wide_shared_verify,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("ep", "capacity", "live", "ceiling", "panels", "expected"),
    [
        (28, 192, 162, 160, True, (192, False, 14, 12, 16)),
        (28, 192, 180, 180, True, (192, False, 14, 12, 16)),
        (28, 192, 192, 160, True, (192, False, 14, 12, 12)),
        (28, 192, 162, 192, True, (192, True, 14, None, 8)),
        (28, 192, 192, 192, True, (192, True, 14, None, 8)),
        (24, 192, 180, 160, True, (192, False, 14, 12, 16)),
        (24, 192, 156, 160, True, (160, True, 14, None, 12)),
        (24, 174, 162, 160, True, (174, False, 8, None, 8)),
        (24, 174, 174, 180, True, (174, True, 8, None, 8)),
        (28, 126, 126, 160, True, (126, True, 8, None, 8)),
        (24, 204, 198, 192, True, (204, False, 8, None, 8)),
        (24, 216, 210, 192, False, (216, False, 8, None, 16)),
        (28, 204, 204, 192, False, (204, False, 8, None, 8)),
        (32, 30, 30, 192, True, (30, True, 14, None, 8)),
        (32, 36, 36, 192, True, (36, True, 14, None, 8)),
        (40, 30, 30, 192, True, (30, True, 14, None, 8)),
        (40, 36, 36, 192, True, (36, True, 14, None, 8)),
    ],
)
def test_compact_decode_dispatch_and_terminal_bucket(
    monkeypatch, ep, capacity, live, ceiling, panels, expected
):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import dsa_prefill_share

    monkeypatch.setattr(dsa_prefill_share, "disagg_role", lambda: "generation")
    monkeypatch.setenv("TRTLLM_K31_NV_ONE_ROUND_MAX_TOKENS", str(ceiling))
    monkeypatch.delenv("TRTLLM_K31_NV_TOKEN_IN_FLAG_BATCH", raising=False)
    monkeypatch.delenv("TRTLLM_K31_NV_EP24_MOE_N128", raising=False)
    ws = _decode_workspace(monkeypatch, ep, capacity)
    bucket = _MEGAMOE_MOD.select_bucket(ws, live)
    tactic = bucket.wsf_e4_tactic
    assert all(rung.wsf_e4_tactic.weight_panels is panels for rung in ws.buckets)
    assert tactic.schedule_policy[0] == "phase_interleave"
    assert (
        bucket.max_tokens,
        tactic.one_round,
        tactic.decode_scale_window,
        tactic.schedule_policy[1],
        tactic.pf_experts,
    ) == expected
    expected_shared = 2 if (ep == 28 and capacity == 192 and ceiling == 192) else 0
    assert tactic.shared_expert_clusters == expected_shared
    if expected_shared:
        assert tactic.epi_flag_batches == ((2, 2) if live == 192 else (1, 1))
        assert tactic.token_in_flag_batch == 1
        assert ws.buckets[-1].wsf_e4_tactic.epi_flag_batches == (1, 1)
        assert ws.full_decode_bucket is not None
        assert ws.full_decode_bucket.tmp_buffer is ws.buckets[-1].tmp_buffer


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

    def interleave(suffix: str) -> torch.Tensor:
        gate, up = (tensors[f"{base}.1.{proj}.{suffix}"].view(torch.uint8) for proj in ("w1", "w3"))
        return torch.cat(
            [part for pair in zip(gate.split(16), up.split(16), strict=True) for part in pair]
        )

    def blocked(scales: torch.Tensor) -> torch.Tensor:
        # Each 128 x 4 tile stores successive words of a column 32 rows apart.
        rows, cols = scales.shape
        r = torch.arange(rows)[:, None]
        c = torch.arange(cols)[None, :]
        offset = (
            ((r // 128) * (cols // 4) + c // 4) * 512 + (r % 32) * 16 + (r % 128 // 32) * 4 + c % 4
        )
        result = torch.empty(rows * cols, dtype=torch.uint8)
        result[offset] = scales
        return result

    assert torch.equal(experts.mega_fc1_weight[1].view(torch.uint8), interleave("weight"))
    assert torch.equal(experts.mega_fc2_weight[1], tensors[f"{base}.1.w2.weight"])
    expected_fc1_sf = blocked(interleave("weight_scale"))
    expected_fc2_sf = blocked(tensors[f"{base}.1.w2.weight_scale"].view(torch.uint8))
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
    scores = logits[:live].sigmoid()
    selected = (scores + bias).topk(16, dim=-1).indices
    expected_weights = scores.gather(1, selected)
    expected_weights /= expected_weights.sum(dim=-1, keepdim=True)
    sorted_ids, order = bucket.topk_idx[:live].sort(dim=-1)
    expected_ids, expected_order = selected.sort(dim=-1)
    assert torch.equal(sorted_ids, expected_ids)
    torch.testing.assert_close(
        bucket.topk_weights[:live].gather(1, order), expected_weights.gather(1, expected_order)
    )
    if live < cap:
        assert (bucket.topk_idx[live:] == -1).all()
        assert (bucket.topk_weights[live:] == 0.0).all()


@pytest.mark.parametrize("hidden", [256, 3584], ids=["fallback", "fused"])
@pytest.mark.parametrize(
    "rows,ep_sizes", [(57, (5, 6, 9, 10, 11, 12)), (64, (9,))], ids=["ragged", "tied"]
)
def test_pp4_frozen_expert_stage(hidden, rows, ep_sizes):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    stage = import_module(f"{_PKG}.kernels.moe.dep_nvfp4_stage").stage_route_and_nvfp4
    live = 56
    x = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
    hot = torch.arange(rows * 16, device="cuda").reshape(rows, 16) % 896
    if rows == 64:
        logits = torch.full((rows, 896), -20.0, device="cuda").scatter_(1, hot, 20.0)
    else:
        logits = torch.full((rows, 896), -8.0, device="cuda")
        logits.scatter_(1, hot, torch.linspace(0.5, 4, 16, device="cuda").expand(rows, -1))
    bias = torch.zeros(896, device="cuda")
    active = torch.tensor([live], dtype=torch.int32, device="cuda")
    bucket = SimpleNamespace(
        max_tokens=rows,
        topk_idx=torch.empty((rows, 16), dtype=torch.int64, device="cuda"),
        topk_weights=torch.empty((rows, 16), dtype=torch.float32, device="cuda"),
        activation=torch.empty((rows, hidden // 2), dtype=torch.uint8, device="cuda"),
        activation_sf=torch.empty((rows, hidden // 16), dtype=torch.uint8, device="cuda"),
    )
    stage(logits, bias, 1.0, x, bucket, real_rows=active)
    logical = bucket.topk_idx[:live].clone()
    scores = bucket.topk_weights.clone()
    assert logical.unique().numel() == 896

    for ep in ep_sizes:
        minimum, long_ranks = divmod(896, ep)
        stride = minimum + 1
        physical = torch.tensor(
            [rank * stride + i for rank in range(ep) for i in range(minimum + (rank < long_ranks))],
            device="cuda",
        )
        bucket.topk_idx.fill_(-2)
        bucket.topk_weights.fill_(float("nan"))
        stage(logits, bias, 1.0, x, bucket, real_rows=active, padded_ep_size=ep)
        assert torch.equal(bucket.topk_idx[:live], physical[logical])
        assert (bucket.topk_idx[live:] == -1).all()
        assert torch.equal(bucket.topk_weights.view(torch.int32), scores.view(torch.int32))


def test_dep_mxfp8_real_layer1_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare real KDA and shared expert projections before CUDA graph replay."""
    import json
    from pathlib import Path

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    import torch.nn.functional as F

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import mxfp8_lowm_gemm as mxl
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.mxfp8_linear import (
        K31Mxfp8SituMLP,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(20261)
    hidden, shared_inter = 7168, 6144
    mapping = Mapping(world_size=1, rank=0, tp_size=1, enable_attention_dp=True)

    # 3. Real Layer-1 official Kimi-K3.1-Pro-NVFP4 DEP KDA + Shared Experts parity & CUDA graph.
    ckpt_dir = Path(os.path.join(os.environ.get("LLM_MODELS_ROOT", ""), "Kimi-K3.1-Pro-NVFP4"))
    index_path = ckpt_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        pytest.skip("The Kimi-K3.1-Pro-NVFP4 checkpoint is unavailable")

    shared = K31Mxfp8SituMLP(
        hidden,
        shared_inter,
        mapping=mapping,
        beta=4.0,
        linear_beta=25.0,
        tp_size=1,
        reduce_output=False,
    ).to(dev)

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
        shared._mxfp8_lowm = kda._mxfp8_lowm = True
        q_f, _, _, fg_f, b_f, _ = kda._project_verify_inputs(x_ver, m)
        o_f = kda._project_output(q_f.view(m, 96, 128))
        sh_f = shared.low_m_forward(x_ver.view(m, hidden))

        monkeypatch.setenv(mxl.ENV_MXFP8_LOWM, "0")
        shared._mxfp8_lowm = kda._mxfp8_lowm = False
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
    shared._mxfp8_lowm = kda._mxfp8_lowm = True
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


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("cap", "ep", "enabled", "role", "expected"),
    [
        (204, 24, True, "generation", True),
        (216, 24, True, "generation", True),
        (216, 24, False, "generation", False),
        (192, 24, True, "generation", False),
        (210, 24, True, "generation", True),
        (210, 24, False, "generation", False),
        (216, 28, True, "generation", False),
        (216, 24, True, "context", False),
    ],
)
def test_wide_shared_verify_preserves_regular_workspace(
    monkeypatch, cap, ep, enabled, role, expected
):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import dsa_prefill_share

    monkeypatch.setattr(dsa_prefill_share, "disagg_role", lambda: role)
    monkeypatch.setenv("TRTLLM_K31_NV_ONE_ROUND_MAX_TOKENS", "192")
    monkeypatch.delenv("TRTLLM_K31_NV_TOKEN_IN_FLAG_BATCH", raising=False)
    ws = _decode_workspace(monkeypatch, ep, cap, wide_shared_verify=enabled)
    reserved = ws.wide_shared_bucket
    assert (reserved is not None) is expected
    assert all(bucket.wsf_e4_tactic.shared_expert_clusters == 0 for bucket in ws.buckets)
    if not expected:
        assert ws.wide_full_shared_bucket is None
        return
    full = ws.wide_full_shared_bucket
    if cap == 216:
        assert full is not None and full.wsf_e4_tactic.shared_expert_clusters == 3
        assert all(
            getattr(full, key) is getattr(reserved, key)
            for key in full._fields
            if key != "wsf_e4_tactic"
        )
    else:
        assert full is None
    terminal = ws.buckets[-1]
    assert all(
        getattr(reserved, field) is getattr(terminal, field)
        for field in terminal._fields
        if field != "wsf_e4_tactic"
    )
    assert terminal.wsf_e4_tactic.decode_scale_window == 8
    assert terminal.wsf_e4_tactic.pf_experts == (16 if cap == 216 else 8)
    tactic = reserved.wsf_e4_tactic
    assert (tactic.decode_scale_window, tactic.pf_experts, tactic.shared_expert_clusters) == (
        14,
        12,
        2,
    )
    assert tactic.weight_panels is (cap == 204) and not tactic.one_round
    assert _MEGAMOE_MOD.select_bucket(ws, 198) is terminal


@pytest.mark.parametrize("cell", _OPS_MOD.Dep24ExpertWeightPanels.CELLS, ids=lambda c: c.why)
def test_expert_weight_panels(cell):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    op = _OPS_MOD.dep24_expert_weight_panels
    weight = torch.randint(
        256, (cell.spec["rows"], cell.spec["k_bytes"]), dtype=torch.uint8, device="cuda"
    )
    expected = weight.clone()
    scratch = torch.empty_like(weight).flatten()
    op.is_valid(weight, scratch)
    op.reference(expected, scratch)
    op(weight, scratch)
    assert torch.equal(weight, expected)


@pytest.mark.parametrize("cell", _OPS_MOD.Dep24StagePart.CELLS, ids=lambda c: f"m{c.spec['rows']}")
def test_decode_stage_part_matches_fused_and_independent_results(cell):
    from collections import namedtuple

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    rows = cell.spec["rows"]
    cap = 192 if rows <= 192 else 216
    Bucket = namedtuple(
        "Bucket", ("max_tokens", "activation", "activation_sf", "topk_idx", "topk_weights")
    )
    bucket = Bucket(
        cap,
        torch.zeros((cap, 1792), device="cuda", dtype=torch.uint8),
        torch.zeros((cap, 224), device="cuda", dtype=torch.uint8),
        torch.zeros((cap, 16), device="cuda", dtype=torch.int64),
        torch.zeros((cap, 16), device="cuda", dtype=torch.float32),
    )
    ref = Bucket(cap, *(t.clone() for t in bucket[1:]))
    gen = torch.Generator(device="cuda").manual_seed(101 + rows)
    bias = torch.randn(896, device="cuda", generator=gen)
    live = rows - 6
    real = torch.tensor([live], device="cuda", dtype=torch.int32)
    logits = torch.randn((rows, 896), device="cuda", generator=gen)
    latent = torch.randn((rows, 3584), device="cuda", dtype=torch.bfloat16, generator=gen)
    op = _OPS_MOD.dep24_stage_part
    for route, operand in ((True, logits), (False, latent)):
        op(operand, bias, 1.0, bucket, real, 24, route=route)
        op.reference(operand, bias, 1.0, ref, real, 24, route=route)
        assert (bucket.topk_idx[live:] == -1).all()
        assert (bucket.topk_weights[live:] == 0).all()
        if route:
            assert not bucket.activation.any() and not bucket.activation_sf.any()
            scores = logits[:live].sigmoid()
            ids = (scores + bias).topk(16).indices
            weights = scores.gather(1, ids)
            weights /= weights.sum(dim=1, keepdim=True)
            # Eight ranks own 38 experts, the other sixteen own 37 plus a pad.
            slots = ids + (ids - 8 * 38).clamp_min(0) // 37
            expected, order = slots.sort(dim=1)
            actual, actual_order = bucket.topk_idx[:live].sort(dim=1)
            assert torch.equal(actual, expected)
            torch.testing.assert_close(
                bucket.topk_weights[:live].gather(1, actual_order), weights.gather(1, order)
            )
    scale = torch.ones(1, device="cuda")
    packed, scales = torch.ops.trtllm.fp4_quantize(latent[:live], scale, 16, False, False)
    assert torch.equal(bucket.activation[:live], packed.view(torch.uint8))
    assert torch.equal(bucket.activation_sf[:live], scales.view(torch.uint8).view(live, -1))
    for actual, expected in zip(bucket[1:], ref[1:], strict=True):
        assert torch.equal(actual, expected)


@pytest.mark.cpu_only
def test_flag_override_validates_inactive_buckets(monkeypatch: pytest.MonkeyPatch) -> None:
    name = "TRTLLM_K31_NV_TOKEN_IN_FLAG_BATCH"
    monkeypatch.setenv(name, "16:2,17:4")
    assert _MEGAMOE_MOD.token_in_flag_batch_override(16) == 2
    assert _MEGAMOE_MOD.token_in_flag_batch_override(18) is None
    monkeypatch.setenv(name, "16:2,17:0")
    with pytest.raises(ValueError, match="flag batch"):
        _MEGAMOE_MOD.token_in_flag_batch_override(16)


@pytest.mark.cpu_only
def test_ep_subgroup_cache_invalidates_when_default_world_recreated(
    monkeypatch: pytest.MonkeyPatch, fresh_nccl_backend: None
) -> None:
    import torch.distributed as dist

    monkeypatch.delenv("TLLM_DISABLE_MPI", raising=False)

    class _FakeWorld:
        bound_device_id = None

    worlds = [_FakeWorld(), _FakeWorld()]
    current_world = [worlds[0]]
    created: list[tuple[tuple[int, ...], int]] = []

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=current_world[0]))
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist.distributed_c10d, "_get_default_group", lambda: current_world[0])

    def _fake_new_group(ranks, backend=None, *, pg_options, device_id):
        assert backend == "nccl"
        assert getattr(pg_options, "lazy_init", False) is hasattr(
            dist.ProcessGroupNCCL.Options(), "lazy_init"
        )
        assert device_id == torch.device("cuda", 1)
        handle = (tuple(ranks), len(created))
        created.append(handle)
        return handle

    monkeypatch.setattr(dist, "new_group", _fake_new_group)
    monkeypatch.setattr(_OPS_MOD, "_EP_SUBGROUP_CACHE", {})
    monkeypatch.setattr(_OPS_MOD, "_EP_SUBGROUP_WORLD_REF", None)

    from tensorrt_llm._torch.distributed import initialization as dist_init

    monkeypatch.setattr(dist_init, "ensure_cutedsl_torch_distributed", lambda _ws: None)
    mapping = Mapping(world_size=8, rank=0, tp_size=4, moe_ep_size=4, moe_tp_size=1, pp_size=2)
    g1 = _OPS_MOD._megamoe_ep_group(mapping)
    assert _OPS_MOD._megamoe_ep_group(mapping) is g1
    assert len(created) == 2
    assert [handle[0] for handle in created] == [(0, 1, 2, 3), (4, 5, 6, 7)]

    # Simulate destroy_process_group() + init_process_group() even if Python reuses object id.
    current_world[0] = worlds[1]
    monkeypatch.setattr(dist.group, "WORLD", current_world[0])
    g2 = _OPS_MOD._megamoe_ep_group(mapping)
    assert g2 is not g1
    assert len(created) == 4
