# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU dispatch, reference equivalence, and SM107 GPU parity tests for SM107 TP4
`PrefillTarget` fused `allreduce_add_rmsnorm_nvfp4` + `allreduce_add2_rmsnorm`."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.cute_dsl_allreduce_add_rmsnorm import (  # noqa: E501
    ONE_SHOT_ROWS,
    allreduce_add2_rmsnorm,
    allreduce_add_rmsnorm_nvfp4,
    build_workspace,
    cute_dsl_allreduce_add_rmsnorm,
)
from tensorrt_llm._utils import get_sm_version

_HIDDEN = 64
_FULL_HIDDEN = 6144
_TOPK = 4
_NUM_EXPERTS = 128
_MOE_INTER = 1536


def _make_layer(index: int, *, is_moe: bool, hidden: int = _HIDDEN) -> SimpleNamespace:
    moe = None
    if is_moe:
        moe = SimpleNamespace(
            router=torch.zeros(hidden, _NUM_EXPERTS, dtype=torch.bfloat16),
            fc1_w=torch.empty(1, dtype=torch.uint8),
            fc1_s=torch.empty(1, dtype=torch.float8_e4m3fn),
            fc2_w=torch.empty(1, dtype=torch.uint8),
            fc2_s=torch.empty(1, dtype=torch.float8_e4m3fn),
            out1=torch.ones(_NUM_EXPERTS, dtype=torch.float32),
            out1_gate=torch.ones(_NUM_EXPERTS, dtype=torch.float32),
            out2=torch.ones(_NUM_EXPERTS, dtype=torch.float32),
            gscale=torch.tensor([134.4], dtype=torch.float32),
        )
    return SimpleNamespace(
        index=index,
        wo=f"wo_{index}",
        wo_s=f"wo_s_{index}",
        ffn_norm=torch.ones(hidden, dtype=torch.bfloat16),
        mlp_gu=f"mlp_gu_{index}",
        mlp_gu_s=f"mlp_gu_s_{index}",
        mlp_dn=f"mlp_dn_{index}",
        mlp_dn_s=f"mlp_dn_s_{index}",
        next_norm=torch.ones(hidden, dtype=torch.bfloat16),
        moe=moe,
    )


def _make_core(
    *,
    lamport=None,
    tp_rank: int = 0,
    tp_size: int = 4,
    hidden: int = _HIDDEN,
) -> SimpleNamespace:
    return SimpleNamespace(
        tp_rank=tp_rank,
        tp_size=tp_size,
        hidden=hidden,
        eps=1e-5,
        heads=16,
        v_dim=128,
        kv_lora=512,
        lat_dim=576,
        idx_topk=2048,
        num_experts=_NUM_EXPERTS,
        topk=_TOPK,
        moe_inter=_MOE_INTER,
        expert_offset=0,
        local_experts=_NUM_EXPERTS,
        max_num_tokens=16384,
        w={
            "embed": torch.empty(1, hidden, dtype=torch.bfloat16),
            "l0_attn_norm": torch.ones(hidden, dtype=torch.bfloat16),
        },
        _lamport=lamport,
    )


def _make_target(
    monkeypatch: pytest.MonkeyPatch,
    *,
    lamport=None,
    layers: list[SimpleNamespace] | None = None,
    tp_rank: int = 0,
    tp_size: int = 4,
) -> M.PrefillTarget:
    if layers is None:
        layers = [_make_layer(0, is_moe=False), _make_layer(1, is_moe=True)]
    monkeypatch.setattr(M, "_layer_views", lambda _core: layers)
    core = _make_core(lamport=lamport, tp_rank=tp_rank, tp_size=tp_size)
    return M.PrefillTarget(core)


def _install_prefill_mocks(
    monkeypatch: pytest.MonkeyPatch,
    target: M.PrefillTarget,
    *,
    hidden: int = _HIDDEN,
) -> dict:
    calls: dict = {
        "ar_basic": [],
        "ar_nvfp4": [],
        "ar_add2": [],
        "fp4_quantize": [],
        "moe_runner": [],
    }

    monkeypatch.setattr(target, "_check_step_contract", lambda _md: None)
    monkeypatch.setattr(
        target,
        "step_args",
        lambda md: {
            "num_tokens": md.num_tokens,
            "num_ctx_tokens": md.num_tokens,
            "skip_ctx": True,
            "skip_gen": True,
            "req_idx_per_token": torch.zeros(md.num_tokens, dtype=torch.int32),
            "topk_indices_buffer": torch.zeros(md.num_tokens, 2048, dtype=torch.int32),
        },
    )
    monkeypatch.setattr(target, "_topk_buf", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(target, "_ctx_workspace", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        target,
        "_attention",
        lambda _step, L, x, *_args, **_kwargs: torch.full(
            (x.shape[0], hidden), float(L.index + 1) * 0.125, dtype=x.dtype, device=x.device
        ),
    )
    monkeypatch.setattr(M, "flashinfer_rmsnorm", lambda x, _w, _eps: x.clone())

    def _fake_fp8_linear(x, w, _ws):
        if isinstance(w, str) and w.startswith("mlp_dn_"):
            return x * 0.5
        return x.clone()

    monkeypatch.setattr(M, "cute_dsl_fp8_block_scale_linear", _fake_fp8_linear)
    monkeypatch.setattr(M, "flashinfer_silu_and_mul", lambda x: x.clone())
    monkeypatch.setattr(
        M,
        "cublas_mm",
        lambda x, _w, *_args: torch.zeros(x.shape[0], _NUM_EXPERTS, dtype=torch.float32),
    )
    monkeypatch.setattr(
        M,
        "renorm_moe_routing_op",
        lambda logits, topk, dtype: (
            torch.zeros(logits.shape[0], topk, dtype=torch.int32),
            torch.full((logits.shape[0], topk), 1.0 / topk, dtype=dtype),
        ),
    )

    def _fake_ar_basic(partial, residual, weight, out, ws):
        calls["ar_basic"].append(
            (int(partial.shape[0]), tuple(partial.shape), partial.dtype, id(residual))
        )
        residual.add_(partial)
        out.copy_(residual * weight)
        return out

    def _fake_ar_nvfp4(partial, residual, weight, gscale, ws):
        rows, cols = int(partial.shape[0]), int(partial.shape[1])
        calls["ar_nvfp4"].append((rows, tuple(partial.shape), float(gscale.item()), id(residual)))
        residual.add_(partial)
        norm = residual * weight
        codes = torch.full((rows, cols // 2), 3, dtype=torch.uint8, device=partial.device)
        scales = torch.ones(
            (rows * (cols // 16),), dtype=torch.float8_e4m3fn, device=partial.device
        )
        return norm, codes, scales

    def _fake_ar_add2(partial, partial2, residual, weight, out, ws):
        calls["ar_add2"].append(
            (
                int(partial.shape[0]),
                tuple(partial.shape),
                tuple(partial2.shape),
                partial.dtype,
                partial2.dtype,
                id(residual),
            )
        )
        residual.add_(torch.add(partial, partial2))
        out.copy_(residual * weight)
        return out

    def _fake_fp4_quantize(x, gscale, sf_vec, use_ue8m0, is_swizzled):
        rows, cols = int(x.shape[0]), int(x.shape[1])
        calls["fp4_quantize"].append((rows, sf_vec, use_ue8m0, is_swizzled))
        codes = torch.full((rows, cols // 2), 3, dtype=torch.uint8, device=x.device)
        scales = torch.ones((rows * (cols // sf_vec),), dtype=torch.uint8, device=x.device)
        return codes, scales

    def _fake_moe_runner(*args, **kwargs):
        xq, xs = args[2], args[3]
        calls["moe_runner"].append(
            {
                "xq_shape": tuple(xq.shape),
                "xq_dtype": xq.dtype,
                "xq_contiguous": xq.is_contiguous(),
                "xs_shape": tuple(xs.shape),
                "xs_ndim": xs.ndim,
                "xs_dtype": xs.dtype,
                "xs_contiguous": xs.is_contiguous(),
                "topk_ids_shape": tuple(kwargs["topk_ids"].shape),
                "topk_weights_shape": tuple(kwargs["topk_weights"].shape),
            }
        )
        rows = int(xq.shape[0])
        return [torch.full((rows, hidden), 0.25, dtype=torch.bfloat16, device=xq.device)]

    monkeypatch.setattr(M, "cute_dsl_allreduce_add_rmsnorm", _fake_ar_basic)
    monkeypatch.setattr(M, "allreduce_add_rmsnorm_nvfp4", _fake_ar_nvfp4)
    monkeypatch.setattr(M, "allreduce_add2_rmsnorm", _fake_ar_add2)
    monkeypatch.setattr(M, "fp4_quantize", _fake_fp4_quantize)
    monkeypatch.setattr(M, "fp4_block_scale_moe_runner", _fake_moe_runner)
    return calls


@pytest.mark.cpu_only
def test_prefill_ar_fusion_workspace_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing workspace or missing `fused_quant` / `fused_add2` cleanly bypasses fusion."""
    ws_full = SimpleNamespace(fused_quant=object(), fused_add2=object())
    t_full = _make_target(monkeypatch, lamport=ws_full)
    assert t_full._use_fused_prefill_ar(1) is True
    assert t_full._use_fused_prefill_ar(ONE_SHOT_ROWS) is True
    assert t_full._use_fused_prefill_ar(ONE_SHOT_ROWS + 1) is False

    for lamport in (
        None,
        SimpleNamespace(fused_quant=None, fused_add2=object()),
        SimpleNamespace(fused_quant=object(), fused_add2=None),
        SimpleNamespace(fused_quant=None, fused_add2=None),
    ):
        t = _make_target(monkeypatch, lamport=lamport)
        assert t._use_fused_prefill_ar(1) is False
        assert t._use_fused_prefill_ar(ONE_SHOT_ROWS) is False


@pytest.mark.cpu_only
@pytest.mark.parametrize("rows", [1, 64, ONE_SHOT_ROWS, ONE_SHOT_ROWS + 1, 16384])
def test_prefill_ar_fusion_boundary_dispatch_dense_and_spec_capture(
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
) -> None:
    """Exercises rows across ONE_SHOT_ROWS, dense layer 0 bypass, and spec residual capture."""
    ws_unfused = SimpleNamespace(fused_quant=None, fused_add2=None)
    ws_fused = SimpleNamespace(fused_quant=object(), fused_add2=object())
    layers = [
        _make_layer(0, is_moe=False),
        _make_layer(1, is_moe=True),
        _make_layer(2, is_moe=True),
    ]

    results = {}
    captured_by_mode = {}
    calls_by_mode = {}
    for mode, ws in (("off", ws_unfused), ("on", ws_fused)):
        target = _make_target(monkeypatch, lamport=ws, layers=layers)
        calls = _install_prefill_mocks(monkeypatch, target)
        captured: list[tuple[int, torch.Tensor]] = []
        spec_md = SimpleNamespace(
            maybe_capture_hidden_states=lambda idx, res: captured.append((idx, res.clone()))
        )
        md = SimpleNamespace(num_tokens=rows)
        h = torch.linspace(-1.0, 1.0, rows * _HIDDEN, dtype=torch.bfloat16).reshape(rows, _HIDDEN)
        pos = torch.arange(rows, dtype=torch.int32)
        out = target.forward(md, position_ids=pos, inputs_embeds=h.clone(), spec_metadata=spec_md)
        results[mode] = out
        captured_by_mode[mode] = captured
        calls_by_mode[mode] = calls

    assert torch.equal(results["on"], results["off"])
    assert [idx for idx, _ in captured_by_mode["on"]] == [0, 1, 2]
    assert [idx for idx, _ in captured_by_mode["off"]] == [0, 1, 2]
    for (idx_on, res_on), (idx_off, res_off) in zip(
        captured_by_mode["on"], captured_by_mode["off"]
    ):
        assert idx_on == idx_off
        assert torch.equal(res_on, res_off)

    off_calls = calls_by_mode["off"]
    assert len(off_calls["ar_basic"]) == 6
    assert off_calls["ar_nvfp4"] == []
    assert off_calls["ar_add2"] == []
    assert len(off_calls["fp4_quantize"]) == 2

    on_calls = calls_by_mode["on"]
    if rows <= ONE_SHOT_ROWS:
        assert len(on_calls["ar_basic"]) == 2
        assert len(on_calls["ar_nvfp4"]) == 2
        assert len(on_calls["ar_add2"]) == 2
        assert on_calls["fp4_quantize"] == []
        for entry in on_calls["ar_add2"]:
            _, p1_shape, p2_shape, p1_dtype, p2_dtype, _ = entry
            assert p1_shape == (rows, _HIDDEN)
            assert p2_shape == (rows, _HIDDEN)
            assert p1_dtype == torch.bfloat16
            assert p2_dtype == torch.bfloat16
    else:
        assert len(on_calls["ar_basic"]) == 6
        assert on_calls["ar_nvfp4"] == []
        assert on_calls["ar_add2"] == []
        assert len(on_calls["fp4_quantize"]) == 2

    for mode in ("off", "on"):
        runner_calls = calls_by_mode[mode]["moe_runner"]
        assert len(runner_calls) == 2
        for rc in runner_calls:
            assert rc["xq_shape"] == (rows, _HIDDEN // 2)
            assert rc["xq_dtype"] == torch.uint8
            assert rc["xq_contiguous"] is True
            assert rc["xs_ndim"] == 1
            assert rc["xs_shape"] == (rows * (_HIDDEN // 16),)
            assert rc["xs_dtype"] == torch.float8_e4m3fn
            assert rc["xs_contiguous"] is True
            assert rc["topk_ids_shape"] == (rows, _TOPK)
            assert rc["topk_weights_shape"] == (rows, _TOPK)


@pytest.mark.cpu_only
@pytest.mark.parametrize("rows", [1, 17, 64])
def test_cpu_reference_equivalence_nvfp4_and_add2(rows: int) -> None:
    """CPU reference equivalence for fused post-attention NVFP4 and post-MoE add2 AR ops."""
    g = torch.Generator().manual_seed(2026 + rows)
    ws = SimpleNamespace(eps=1e-5, hidden=_HIDDEN, max_rows=ONE_SHOT_ROWS)
    partials = [
        (torch.randn(rows, _HIDDEN, generator=g) * 0.5).to(torch.bfloat16) for _ in range(4)
    ]
    residual = torch.randn(rows, _HIDDEN, generator=g).to(torch.bfloat16)
    weight = (1.0 + (torch.rand(_HIDDEN, generator=g) - 0.5) * 0.25).to(torch.bfloat16)
    gscale = torch.tensor([134.4], dtype=torch.float32)

    ref_norm_fused, ref_codes_fused, ref_scales_fused, ref_res_fused = (
        allreduce_add_rmsnorm_nvfp4.reference(partials, residual, weight, gscale, ws)
    )
    ref_norm_base, ref_res_base = cute_dsl_allreduce_add_rmsnorm.reference(
        partials, residual, weight, torch.empty_like(residual), ws
    )
    ref_codes_base, ref_scales_base = fp4_quantize.reference(
        ref_norm_base, gscale, 16, sf_use_ue8m0=False, is_sf_swizzled_layout=False
    )
    assert torch.equal(ref_res_fused, ref_res_base)
    assert torch.equal(ref_norm_fused, ref_norm_base)
    assert torch.equal(ref_codes_fused, ref_codes_base)
    assert ref_scales_fused.dtype == torch.float8_e4m3fn
    assert ref_scales_fused.ndim == 1
    assert torch.equal(
        ref_scales_fused.view(torch.uint8),
        ref_scales_base.view(torch.float8_e4m3fn).view(torch.uint8),
    )

    routed_parts = [
        (torch.randn(rows, _HIDDEN, generator=g) * 0.5).to(torch.bfloat16) for _ in range(4)
    ]
    shared_parts = [
        (torch.randn(rows, _HIDDEN, generator=g) * 0.5).to(torch.bfloat16) for _ in range(4)
    ]
    next_weight = (1.0 + (torch.rand(_HIDDEN, generator=g) - 0.5) * 0.25).to(torch.bfloat16)
    out_dummy = torch.empty_like(residual)
    ref_x_add2, ref_res2_add2 = allreduce_add2_rmsnorm.reference(
        routed_parts, shared_parts, ref_res_fused, next_weight, out_dummy, ws
    )
    summed_parts = [torch.add(r, s) for r, s in zip(routed_parts, shared_parts)]
    ref_x_base, ref_res2_base = cute_dsl_allreduce_add_rmsnorm.reference(
        summed_parts, ref_res_base, next_weight, out_dummy, ws
    )
    assert torch.equal(ref_res2_add2, ref_res2_base)
    assert torch.equal(ref_x_add2, ref_x_base)


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107,
    reason="requires VR200/SM107 GPU",
)
@pytest.mark.parametrize("rows", [1, 64, ONE_SHOT_ROWS, ONE_SHOT_ROWS + 1])
def test_sm107_distributed_nvfp4_and_add2_parity(rows: int) -> None:
    """SM107 GPU parity check for fused post-attention NVFP4 and post-MoE add2 AR ops."""
    import torch.distributed as dist

    if not dist.is_initialized():
        pytest.skip("requires initialized torch.distributed process group (e.g. 4-GPU TP4 launch)")
    world = dist.get_world_size()
    rank = dist.get_rank()
    ws = build_workspace(
        _FULL_HIDDEN,
        1e-5,
        max(rows, ONE_SHOT_ROWS + 1),
        rank,
        world,
        add_second_input=True,
    )
    dev = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=dev).manual_seed(10700 + rows)
    partials = [
        (torch.randn(rows, _FULL_HIDDEN, generator=g, device=dev) * (world**-0.5)).to(
            torch.bfloat16
        )
        for _ in range(world)
    ]
    residual_base = torch.randn(rows, _FULL_HIDDEN, generator=g, device=dev).to(torch.bfloat16)
    residual_fused = residual_base.clone()
    weight = (1.0 + (torch.rand(_FULL_HIDDEN, generator=g, device=dev) - 0.5) * 0.25).to(
        torch.bfloat16
    )
    gscale = torch.tensor([134.4], dtype=torch.float32, device=dev)

    o_base = cute_dsl_allreduce_add_rmsnorm(
        partials[rank], residual_base, weight, torch.empty_like(residual_base), ws
    )
    xq_base, xs_base = fp4_quantize(o_base, gscale, 16, False, False)
    xs_base_f8 = xs_base.view(torch.float8_e4m3fn)

    o_fused, xq_fused, xs_fused = allreduce_add_rmsnorm_nvfp4(
        partials[rank], residual_fused, weight, gscale, ws
    )
    assert torch.equal(residual_fused, residual_base)
    assert torch.allclose(o_fused.float(), o_base.float(), rtol=1e-2, atol=1e-2)
    assert xq_fused.shape == xq_base.shape and xq_fused.dtype == xq_base.dtype
    assert xs_fused.shape == xs_base_f8.shape and xs_fused.dtype == torch.float8_e4m3fn
    if rows <= ONE_SHOT_ROWS:
        _, xs_from_o_fused = fp4_quantize(o_fused, gscale, 16, False, False)
        assert torch.equal(
            xs_fused.view(torch.uint8),
            xs_from_o_fused.view(torch.float8_e4m3fn).view(torch.uint8),
        )
    else:
        assert torch.equal(xs_fused.view(torch.uint8), xs_base_f8.view(torch.uint8))

    routed = [
        (torch.randn(rows, _FULL_HIDDEN, generator=g, device=dev) * (world**-0.5)).to(
            torch.bfloat16
        )
        for _ in range(world)
    ]
    shared = [
        (torch.randn(rows, _FULL_HIDDEN, generator=g, device=dev) * (world**-0.5)).to(
            torch.bfloat16
        )
        for _ in range(world)
    ]
    next_weight = (1.0 + (torch.rand(_FULL_HIDDEN, generator=g, device=dev) - 0.5) * 0.25).to(
        torch.bfloat16
    )
    x_base = cute_dsl_allreduce_add_rmsnorm(
        torch.add(routed[rank], shared[rank]),
        residual_base,
        next_weight,
        torch.empty_like(residual_base),
        ws,
    )
    x_fused = allreduce_add2_rmsnorm(
        routed[rank],
        shared[rank],
        residual_fused,
        next_weight,
        torch.empty_like(residual_fused),
        ws,
    )
    assert torch.equal(residual_fused, residual_base)
    assert torch.allclose(x_fused.float(), x_base.float(), rtol=1e-2, atol=1e-2)
