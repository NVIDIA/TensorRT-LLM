# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Numerical and routing coverage for the fused NVFP4 expert path."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.autotuner import (
    AutoTuner,
    AutoTunerProfilingCache,
    AutoTunerStatistics,
    autotune,
)
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import ShortcutDecoder
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.moe import grouped_quantized_experts
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default import modeling
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default.modeling import (
    Nvfp4Decoder,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default.ops import (
    Nvfp4Projection,
    fused_nvfp4_experts,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.moe.nvfp4_fused_moe import (
    _ONES_CACHE,
    _ones_scales,
    nvfp4_fused_moe,
)
from tensorrt_llm._torch.utils import ActivationType

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

blackwell = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="fused NVFP4 MoE requires Blackwell SM100/SM103",
)


def _case(
    tokens=1,
    local_experts=4,
    hidden=256,
    inter=256,
    topk=2,
    ep_rank=0,
    num_slots=4,
    batch_invariant=False,
    device="cuda",
):
    token = torch.arange(tokens, device=device)
    channel = torch.arange(hidden, device=device)
    x = (
        ((((token[:, None] * 13 + channel * 3) % 37 - 18) + ((token[:, None] // 37) % 8)) / 16)
        .to(torch.bfloat16)
        .contiguous()
    )
    id_cycle = max(topk, min(num_slots, 3))
    if tokens > 128 and id_cycle > 1:
        slots = [torch.zeros_like(token)]
        slots.extend(1 + (token + slot - 1) % (id_cycle - 1) for slot in range(1, topk))
        ids = torch.stack(slots, dim=1)
    else:
        ids = torch.stack([(token + slot) % id_cycle for slot in range(topk)], dim=1)
    if ep_rank:
        ids[:, 0] += ep_rank * local_experts
    ids = ids.to(torch.int32).contiguous()
    slot = torch.arange(topk, device=device, dtype=torch.float32)
    scores = (0.25 + 0.15 * ((token[:, None] * 5 + slot[None, :] * 3) % 7)).contiguous()

    def weights(rows, cols):
        w = torch.zeros((local_experts, rows, cols // 2), dtype=torch.uint8, device=device)
        row = torch.arange(rows, device=device)
        for expert in range(local_experts):
            col = (row + expert) % cols
            w[expert, row, col // 2] = (2 << (4 * (col % 2))).to(torch.uint8)
        k_blocks = cols // 16
        e = torch.arange(local_experts, device=device)[:, None, None]
        c = torch.arange(k_blocks, device=device)[None, None, :]
        linear_sf = (
            (0.5 + ((e * 3 + row[None, :, None] + c * 5) % 4) / 4)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        sf = (
            linear_sf.view(local_experts, rows // 128, 4, 32, k_blocks // 4, 4)
            .permute(0, 1, 4, 3, 2, 5)
            .reshape(local_experts, rows * k_blocks)
            .contiguous()
        )
        inv = torch.ones(1, dtype=torch.float32, device=device)
        alpha = 1 + torch.arange(local_experts, device=device, dtype=torch.float32) / 4
        return w, sf, inv, alpha

    up = weights(inter, hidden)
    down = weights(hidden, inter)
    # Avoid FP4 midpoint ties between the fused and reference quantizers.
    down[2].fill_(1.25)
    return (x, ids, scores, *up, *down, hidden, num_slots, ep_rank, 16.0, batch_invariant)


def _unit_case(tokens, topk=2):
    args = list(_case(tokens=tokens, topk=topk))
    args[0].fill_(6)
    args[2].fill_(1)
    for i in (3, 7):
        args[i][:] = args[i][0].clone()
    for i in (4, 8):
        args[i].fill_(0x38)
    args[5].fill_(1)
    args[6].fill_(1 / 6)
    args[9].fill_(6)
    args[14] = 1e8
    return args


def _grouped(args):
    (x, ids, scores, uw, us, ui, ua, dw, ds, di, da, out_features, _, rank, clamp, _) = args
    up = Nvfp4Projection(uw, us, ui.expand(uw.shape[0]).contiguous(), ua, uw.shape[1])
    down = Nvfp4Projection(dw, ds, di.expand(dw.shape[0]).contiguous(), da, out_features)
    return grouped_quantized_experts(x, ids, scores, up, down, rank, clamp)


@pytest.mark.cpu_only
def test_invalid_inputs_are_rejected():
    args = list(_case(device="cpu"))
    nvfp4_fused_moe.is_valid(*args)
    for clamp in (float.fromhex("0x1p-126"), float.fromhex("0x1p126")):
        boundary = args.copy()
        boundary[14] = clamp
        nvfp4_fused_moe.is_valid(*boundary)
    for index, value in (
        (2, args[2].to(torch.bfloat16)),
        (5, torch.ones(4)),
        (9, torch.ones(4)),
        (3, args[3][:, :192].contiguous()),
        (12, 1025),
        (14, 0.0),
        (14, float("nan")),
        (14, 1e-38),
        (14, 1e38),
    ):
        bad = args.copy()
        bad[index] = value
        with pytest.raises(AssertionError):
            nvfp4_fused_moe.is_valid(*bad)
    bad = args.copy()
    bad[1] = bad[1].clone()
    bad[1][:, 1] = bad[1][:, 0]
    with pytest.raises(AssertionError):
        nvfp4_fused_moe.is_valid(*bad)
    bad = args.copy()
    bad[1] = torch.zeros((args[0].shape[0], 23), dtype=torch.int32)
    bad[2] = torch.zeros((args[0].shape[0], 23), dtype=torch.float32)
    bad[12] = 32
    with pytest.raises(AssertionError):
        nvfp4_fused_moe.is_valid(*bad)
    bad = args.copy()
    bad[0] = bad[0][:, :192].contiguous()
    bad[3] = bad[3][:, :, :96].contiguous()
    bad[4] = bad[4][:, : bad[3].shape[1] * 12].contiguous()
    with pytest.raises(AssertionError):
        nvfp4_fused_moe.is_valid(*bad)

    width = args[3].shape[2]
    tokens = args[1].shape[0]
    good_packed = torch.zeros((tokens, width), dtype=torch.uint8)
    good_sf = torch.zeros(tokens * (width // 8), dtype=torch.uint8)
    valid = args.copy()
    valid[0] = None
    nvfp4_fused_moe.is_valid(*valid, x_fp4=(good_packed, good_sf))
    with pytest.raises(AssertionError):
        nvfp4_fused_moe.is_valid(*valid)
    for packed, x_sf in (
        (torch.zeros((tokens, width // 2), dtype=torch.uint8), good_sf),
        (good_packed, torch.zeros(tokens * (width // 8) - 1, dtype=torch.uint8)),
    ):
        with pytest.raises(AssertionError):
            nvfp4_fused_moe.is_valid(*valid, x_fp4=(packed, x_sf))
    noncontig = torch.zeros((tokens, width * 2), dtype=torch.uint8)[:, ::2]
    with pytest.raises(AssertionError):
        nvfp4_fused_moe.is_valid(*valid, x_fp4=(noncontig, good_sf))


@pytest.mark.cpu_only
def test_case_varies_scores_by_token_and_slot():
    args = _case(tokens=4, topk=3, device="cpu")
    assert args[1][0, 0] == args[1][3, 0]
    assert args[2][0, 0] != args[2][3, 0]
    assert args[2][0, 0] != args[2][0, 1]
    assert args[5].item() != args[9].item()


@pytest.mark.cpu_only
@pytest.mark.parametrize("out_features", [256, 128])
def test_empty_batch(out_features):
    args = list(_case(tokens=0, device="cpu"))
    args[11] = out_features
    for op in (nvfp4_fused_moe, nvfp4_fused_moe.reference):
        out = op(*args)
        assert out.shape == (0, out_features)
        assert out.dtype == torch.float32


@pytest.mark.cpu_only
def test_uniform_scale_dispatch(monkeypatch):
    args = _case(device="cpu")
    up = Nvfp4Projection(args[3], args[4], torch.ones(4), args[6], 256)
    down = Nvfp4Projection(args[7], args[8], torch.ones(4), args[10], 256)
    views = {"experts_up": up, "experts_down": down, "expert_op": grouped_quantized_experts}
    monkeypatch.setattr(ShortcutDecoder, "_moe_views", lambda self, prefix: views.copy())
    monkeypatch.setattr(modeling, "IS_CUTLASS_DSL_AVAILABLE", True)
    monkeypatch.setattr(modeling, "is_blackwell_datacenter", lambda: True)
    monkeypatch.delenv("FORCE_DETERMINISTIC", raising=False)
    monkeypatch.delenv("FORCE_MOE_KERNEL_DETERMINISTIC", raising=False)
    decoder = Nvfp4Decoder.__new__(Nvfp4Decoder)
    torch.nn.Module.__init__(decoder)
    decoder.moe_ep_size = 2
    decoder.batch_invariant = False
    decoder.model_config = ModelConfig()
    decoder.topk = 2
    decoder.clamp = 16.0
    selected = decoder._moe_views("l0_")["expert_op"]
    assert isinstance(selected, partial) and selected.func is fused_nvfp4_experts
    assert selected.keywords["num_slots"] == 8
    assert selected.keywords["batch_invariant"] is False
    for clamp in (float.fromhex("0x1p-126"), float.fromhex("0x1p126")):
        decoder.clamp = clamp
        assert decoder._moe_views("l0_")["expert_op"].func is fused_nvfp4_experts
    decoder.clamp = 16.0
    monkeypatch.setenv("FORCE_MOE_KERNEL_DETERMINISTIC", "1")
    decoder.model_config = ModelConfig()
    assert decoder._moe_views("l0_")["expert_op"].keywords["batch_invariant"] is True
    monkeypatch.delenv("FORCE_MOE_KERNEL_DETERMINISTIC")
    decoder.model_config = ModelConfig()
    for attr, value in (
        ("topk", 23),
        ("moe_ep_size", 257),
        ("clamp", -1.0),
        ("clamp", float("inf")),
        ("clamp", 1e-38),
        ("clamp", 1e38),
    ):
        original = getattr(decoder, attr)
        setattr(decoder, attr, value)
        assert decoder._moe_views("l0_")["expert_op"] is grouped_quantized_experts
        setattr(decoder, attr, original)
    uniform = {"l0_experts_up": True, "l0_experts_down": True}
    views["placement"] = SimpleNamespace(online=True)
    decoder.uniform_expert_scales = dict(uniform)
    assert decoder._moe_views("l0_")["expert_op"].func is fused_nvfp4_experts
    for missing in ("l0_experts_up", "l0_experts_down"):
        decoder.uniform_expert_scales = dict(uniform)
        decoder.uniform_expert_scales[missing] = False
        assert decoder._moe_views("l0_")["expert_op"] is grouped_quantized_experts
    decoder.uniform_expert_scales = {}
    assert decoder._moe_views("l0_")["expert_op"] is grouped_quantized_experts
    views["placement"] = SimpleNamespace(online=False)
    assert decoder._moe_views("l0_")["expert_op"].func is fused_nvfp4_experts
    del decoder.uniform_expert_scales
    assert decoder._moe_views("l0_")["expert_op"].func is fused_nvfp4_experts
    del views["placement"]
    monkeypatch.setattr(modeling, "IS_CUTLASS_DSL_AVAILABLE", False)
    assert decoder._moe_views("l0_")["expert_op"] is grouped_quantized_experts
    monkeypatch.setattr(modeling, "IS_CUTLASS_DSL_AVAILABLE", True)
    monkeypatch.setattr(modeling, "is_blackwell_datacenter", lambda: False)
    assert decoder._moe_views("l0_")["expert_op"] is grouped_quantized_experts
    monkeypatch.setattr(modeling, "is_blackwell_datacenter", lambda: True)
    down.inverse_input_scale[1] = 2
    assert decoder._moe_views("l0_")["expert_op"] is grouped_quantized_experts
    down.inverse_input_scale[1] = 1
    up.inverse_input_scale[1] = 2
    assert decoder._moe_views("l0_")["expert_op"] is grouped_quantized_experts
    up.inverse_input_scale[1] = 1
    up.weight = up.weight[:, :, :96].contiguous()
    assert decoder._moe_views("l0_")["expert_op"] is grouped_quantized_experts
    up.weight = args[3]
    up.weight = up.weight[:, :192].contiguous()
    assert decoder._moe_views("l0_")["expert_op"] is grouped_quantized_experts


@pytest.mark.cpu_only
def test_gather_runner_unique_id_extends_only_for_nondefaults(monkeypatch):
    import tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops as cdo

    if not cdo.IS_CUTLASS_DSL_AVAILABLE:
        pytest.skip("CuTe DSL is unavailable")
    monkeypatch.setattr(cdo, "get_sm_version", lambda: 100)
    runner_class = cdo.Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner
    config = dict(
        num_experts=4,
        top_k=2,
        num_local_experts=4,
        local_expert_offset=0,
        tile_size=128,
        activation_type=ActivationType.Relu2,
    )
    base = runner_class(**config).unique_id()
    assert len(base) == 11
    assert base == (
        4,
        2,
        4,
        0,
        128,
        16,
        ActivationType.Relu2,
        float("inf"),
        False,
        None,
        None,
    )
    clamped = runner_class(**{**config, "relu2_clamp": 16.0}).unique_id()
    assert clamped == base + ("relu2_clamp", 16.0)
    scaled = runner_class(**{**config, "has_row_scales": True}).unique_id()
    assert scaled == base + ("has_row_scales",)
    both = runner_class(**{**config, "relu2_clamp": 16.0, "has_row_scales": True}).unique_id()
    assert both == base + ("relu2_clamp", 16.0, "has_row_scales")


@pytest.mark.cpu_only
def test_all_logical_input_scales_uniform():
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default.weights import (
        Projection,
        _all_logical_input_scales_uniform,
    )

    part = Projection("experts_up", "experts.up", "NVFP4", (4, 256, 128), [])
    scales = {f"experts.{i}.up.input_scale": torch.tensor(0.5) for i in range(4)}

    def weights(values):
        return {key: torch.tensor(value) for key, value in zip(scales, values)}

    assert _all_logical_input_scales_uniform(part, 0, {}) is True
    assert _all_logical_input_scales_uniform(part, 4, weights([0.5, 0.5, 0.5, 0.5])) is True
    # Local experts 0 and 1 match, but the remote logical expert 2 differs.
    assert _all_logical_input_scales_uniform(part, 4, weights([0.5, 0.5, 0.25, 0.5])) is False
    assert _all_logical_input_scales_uniform(part, 4, weights([0.5, 0.25, 0.5, 0.5])) is False
    assert _all_logical_input_scales_uniform(part, 4, weights([float("nan")] * 4)) is False


@pytest.mark.cpu_only
def test_finalize_tactics_reject_partial_clusters(monkeypatch):
    # MV2-EXCEPTION(unit-test): regression test; this shape computed wrong in #23857.
    import tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops as cdo

    if not cdo.IS_CUTLASS_DSL_AVAILABLE:
        pytest.skip("CuTe DSL is unavailable")
    monkeypatch.setattr(cdo, "get_sm_version", lambda: 100)
    monkeypatch.setattr(cdo, "_get_cutedsl_fc2_n_tile_size_override", lambda: None)
    monkeypatch.setattr(cdo, "_moe_weight_evict_first", lambda *args: False)
    monkeypatch.setattr(cdo, "make_ptr", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=0))
    runner_class = cdo.Sm100BlockScaledContiguousGroupedGemmFinalizeFusionRunner
    runner = runner_class(4, 2, 4, 0, 128, torch.float32)
    rounded = runner_class(4, 2, 4, 0, 128, torch.float32, round_to_bf16_before_reduce=True)
    assert rounded.unique_id() == runner.unique_id() + ("round_to_bf16_before_reduce",)
    with pytest.raises(ValueError, match="requires output_dtype=torch.float32"):
        runner_class(4, 2, 4, 0, 128, torch.bfloat16, round_to_bf16_before_reduce=True)

    def inputs(n, tokens=1):
        m, k, experts = 128, 256, 4
        meta = {"device": "meta"}
        return [
            torch.empty((m, k // 2), dtype=torch.float4_e2m1fn_x2, **meta),
            torch.empty((experts, n, k // 2), dtype=torch.float4_e2m1fn_x2, **meta),
            torch.empty(m * k // 16, dtype=torch.uint8, **meta),
            torch.empty((experts, n, k // 16), dtype=torch.uint8, **meta),
            torch.empty(experts, dtype=torch.float32, **meta),
            torch.empty((tokens, n), dtype=torch.float32, **meta),
            torch.empty(m // 128, dtype=torch.int32, **meta),
            torch.empty(m // 128, dtype=torch.int32, **meta),
            torch.empty(m, dtype=torch.int32, **meta),
            torch.empty(1, dtype=torch.int32, **meta),
            torch.empty((tokens, 2), dtype=torch.float32, **meta),
        ]

    stale = ((128, 256), (1, 2), False)
    valid_768 = runner.get_valid_tactics(inputs(768), None)
    assert stale not in valid_768
    assert ((128, 256), (1, 1), False) in valid_768
    assert ((128, 128), (1, 2), False) in valid_768
    assert stale in runner.get_valid_tactics(inputs(1536), None)

    class PermissiveKernel:
        @staticmethod
        def can_implement(**kwargs):
            return True

    class SubclassRunner(runner_class):
        kernel_class = PermissiveKernel

    subclass = SubclassRunner(4, 2, 4, 0, 128, torch.float32)
    assert stale not in subclass.get_valid_tactics(inputs(768), None)
    assert stale in subclass.get_valid_tactics(inputs(1536), None)

    fallback = ((128, 128), (1, 1), False)
    key = (16, 128, *fallback, False, 4, False, torch.float32)
    monkeypatch.setattr(runner_class, "kernel_cache", {key: object()})
    runner.forward(inputs(768), stale, launch=False)

    runner.fc2_n_tile_size_override = 256
    fallback = ((128, 256), (1, 1), False)
    key = (16, 128, *fallback, False, 4, False, torch.float32)
    runner_class.kernel_cache[key] = object()
    runner.forward(inputs(768), stale, launch=False)
    assert runner.get_valid_tactics(inputs(384), None) == []
    with pytest.raises(ValueError, match="Unsupported finalize tactic.*N=384"):
        runner.forward(inputs(384), None, launch=False)

    transposed = inputs(256, tokens=2)
    transposed[5] = torch.empty((256, 2), dtype=torch.float32, device="meta").t()
    assert transposed[5].shape == (2, 256)
    assert not transposed[5].is_contiguous()
    with pytest.raises(ValueError, match="contiguous"):
        runner.forward(transposed, None, launch=False)
    with pytest.raises(ValueError, match="contiguous"):
        torch.ops.trtllm.cute_dsl_nvfp4_grouped_gemm_finalize_inplace_blackwell(
            *transposed,
            num_experts=4,
            top_k=2,
            num_local_experts=4,
            local_expert_offset=0,
            tile_size=128,
            output_dtype=torch.float32,
        )


@blackwell
@pytest.mark.parametrize("cell", nvfp4_fused_moe.CELLS, ids=lambda cell: cell.why)
def test_certified_cells(cell, certifying):  # noqa: F811
    args = _case(**cell.spec)
    if cell.spec["tokens"] > 128:
        assert int((args[1] == 0).sum()) > 128
        assert int((args[1] == cell.spec["local_experts"] - 1).sum()) == 0
    certifying(nvfp4_fused_moe)
    with true_fp32_matmul():
        actual = nvfp4_fused_moe(*args)
        expected = nvfp4_fused_moe.reference(*args)
        grouped = _grouped(args)
    torch.testing.assert_close(actual, expected, rtol=0.04, atol=0.04)
    torch.testing.assert_close(actual, grouped, rtol=0.04, atol=0.04)


@blackwell
def test_clamp_and_pre_fc2_router_weight():
    args = list(_case(tokens=2, batch_invariant=True))
    args[9].fill_(1.0)
    args[0].fill_(24)
    args[0][:, :64] = -2
    args[2][:] = torch.tensor([0.1, 3.0], device="cuda")
    with true_fp32_matmul():
        actual = nvfp4_fused_moe(*args)
        expected = nvfp4_fused_moe.reference(*args)
        unclamped = args.copy()
        unclamped[14] = 1e6
        other = nvfp4_fused_moe(*unclamped)
    torch.testing.assert_close(actual, expected, rtol=0.04, atol=0.04)
    assert not torch.allclose(actual, other, rtol=0.05, atol=0.05)

    args[9].fill_(20.0)
    with true_fp32_matmul():
        actual = nvfp4_fused_moe(*args)
        expected = nvfp4_fused_moe.reference(*args)
        unweighted0 = args.copy()
        unweighted0[2] = torch.tensor([[1.0, 0.0]], device="cuda").expand(2, -1).contiguous()
        unweighted1 = args.copy()
        unweighted1[2] = torch.tensor([[0.0, 1.0]], device="cuda").expand(2, -1).contiguous()
        post_fc2 = 0.1 * nvfp4_fused_moe.reference(*unweighted0)
        post_fc2 += 3.0 * nvfp4_fused_moe.reference(*unweighted1)
    torch.testing.assert_close(actual, expected, rtol=0.04, atol=0.04)
    assert not torch.allclose(expected, post_fc2, rtol=0.01, atol=0.01)


@blackwell
def test_finalize_bf16_rounding_and_fp32_reduction():
    # MV2-EXCEPTION(unit-test): regression test; this reduction computed wrong in #23857.
    args = _unit_case(tokens=1)
    args[10][:] = torch.tensor([(1 + 2**-9) / 6, -1 / 6, (2**-9) / 6, 1 / 6], device="cuda")
    args[1][:] = torch.tensor([0, 1], device="cuda")
    with true_fp32_matmul():
        expected = nvfp4_fused_moe.reference(*args)
        actual = nvfp4_fused_moe(*args)
        deterministic = args.copy()
        deterministic[15] = True
        ordered = nvfp4_fused_moe(*deterministic)
    assert torch.equal(expected, torch.zeros_like(expected))
    assert torch.equal(actual, expected)
    assert torch.equal(ordered, expected)

    args[1][:] = torch.tensor([3, 2], device="cuda")
    with true_fp32_matmul():
        expected = nvfp4_fused_moe.reference(*args)
        actual = nvfp4_fused_moe(*args)
        ordered = nvfp4_fused_moe(*deterministic)
    assert torch.equal(expected, torch.full_like(expected, 1 + 2**-9))
    assert torch.equal(actual, expected)
    assert torch.equal(ordered, expected)

    args[2][:] = torch.tensor([1.0, 0.0], device="cuda")
    with true_fp32_matmul():
        expected = nvfp4_fused_moe.reference(*args)
        actual = nvfp4_fused_moe(*args)
    assert torch.equal(expected, torch.ones_like(expected))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@blackwell
def test_unclamped_relu2_row_scales_keep_fp32_intermediates():
    # MV2-EXCEPTION(unit-test): regression test; this epilogue computed wrong in #23857.
    args = _unit_case(tokens=1, topk=1)
    args[1].zero_()
    args[6].fill_(1.031 / 6)
    packed, x_sf = fp4_quantize(args[0], args[5], 16, False, False)
    groups, limits, expanded, permuted, _, tiles = torch.ops.trtllm.moe_sort(
        token_selected_experts=args[1],
        token_final_scales=args[2],
        num_experts=4,
        top_k=1,
        local_expert_offset=0,
        local_num_experts=4,
        tile_tokens_dim=128,
    )
    output, output_sf = torch.ops.trtllm.cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_blackwell(
        input=packed.view(torch.float4_e2m1fn_x2),
        weight=args[3].view(torch.float4_e2m1fn_x2),
        input_scale=x_sf.view(1, -1),
        weight_scale=args[4].view(4, 256, -1),
        alpha=args[6],
        tile_idx_to_group_idx=groups,
        tile_idx_to_mn_limit=limits,
        permuted_idx_to_expanded_idx=permuted,
        num_non_exiting_tiles=tiles,
        global_sf=args[9],
        num_experts=4,
        top_k=1,
        num_local_experts=4,
        local_expert_offset=0,
        tile_size=128,
        activation_type=int(ActivationType.Relu2),
        token_final_scales=args[2],
    )
    actual = nvfp4_gemm._dequantize(output.view(torch.uint8), output_sf)[expanded[0, 0]]
    ref_input = torch.full((1, 256), 1.031**2, dtype=torch.float32, device="cuda")
    ref_packed, ref_sf = fp4_quantize.reference(ref_input, args[9], 16)
    expected = nvfp4_gemm._dequantize(ref_packed, ref_sf)[0]
    assert torch.equal(expected, torch.full_like(expected, 6.75))
    assert torch.equal(actual, expected)


@blackwell
def test_fc1_epilogue_reciprocal_order_matches_fp4_quantize():
    # MV2-EXCEPTION(unit-test): regression test; this epilogue computed wrong in #23857.
    args = _unit_case(tokens=1, topk=1)
    args[1].zero_()
    args[9].fill_(3.5)
    args[3].zero_()
    for row in range(256):
        code = 6 if row % 16 == 15 else 5
        args[3][0, row, row // 2] = code << (4 * (row % 2))
    packed, x_sf = fp4_quantize(args[0], args[5], 16, False, False)
    groups, limits, expanded, permuted, _, tiles = torch.ops.trtllm.moe_sort(
        token_selected_experts=args[1],
        token_final_scales=args[2],
        num_experts=4,
        top_k=1,
        local_expert_offset=0,
        local_num_experts=4,
        tile_tokens_dim=128,
    )
    output, output_sf = torch.ops.trtllm.cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_blackwell(
        input=packed.view(torch.float4_e2m1fn_x2),
        weight=args[3].view(torch.float4_e2m1fn_x2),
        input_scale=x_sf.view(1, -1),
        weight_scale=args[4].view(4, 256, -1),
        alpha=args[6],
        tile_idx_to_group_idx=groups,
        tile_idx_to_mn_limit=limits,
        permuted_idx_to_expanded_idx=permuted,
        num_non_exiting_tiles=tiles,
        global_sf=args[9],
        num_experts=4,
        top_k=1,
        num_local_experts=4,
        local_expert_offset=0,
        tile_size=128,
        activation_type=int(ActivationType.Relu2),
        relu2_clamp=None,
        token_final_scales=args[2],
    )
    row = int(expanded[0, 0])
    ref_input = torch.full((1, 256), 9.0, dtype=torch.bfloat16, device="cuda")
    ref_input[:, 15::16] = 16.0
    ref_packed, ref_sf = fp4_quantize(ref_input, args[9], 16, False, True)
    assert torch.equal(output.view(torch.uint8)[row], ref_packed[0])

    def unswizzle(sf):
        k_blocks = 256 // 16
        rows = sf.numel() // k_blocks
        return (
            sf.reshape(rows // 128, k_blocks // 4, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .reshape(rows, k_blocks)
        )

    actual_sf_row = unswizzle(output_sf)[row]
    ref_sf_row = unswizzle(ref_sf)[0]
    assert torch.equal(actual_sf_row, ref_sf_row)
    actual = nvfp4_gemm._dequantize(output.view(torch.uint8), output_sf)[row]
    expected = nvfp4_gemm._dequantize(ref_packed, ref_sf)[0]
    assert torch.equal(actual, expected)


@blackwell
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_graph_replay_reroutes_across_tile_boundary(batch_invariant):
    args = list(_case(tokens=131, batch_invariant=batch_invariant))
    initial_ids = torch.empty_like(args[1])
    initial_ids[:31] = torch.tensor([0, 1], device="cuda")
    initial_ids[31:100] = torch.tensor([0, 2], device="cuda")
    initial_ids[100:] = torch.tensor([1, 2], device="cuda")
    args[1].copy_(initial_ids)
    original = nvfp4_fused_moe(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = nvfp4_fused_moe(*args)
    for ids in (torch.tensor([0, 1], device="cuda").expand_as(args[1]), initial_ids):
        args[1].copy_(ids)
        expected = nvfp4_fused_moe(*args)
        with true_fp32_matmul():
            reference = nvfp4_fused_moe.reference(*args)
        graph.replay()
        tol = 0 if batch_invariant else 1e-3
        torch.testing.assert_close(captured, expected, rtol=tol, atol=tol)
        torch.testing.assert_close(captured, reference, rtol=0.04, atol=0.04)
        torch.testing.assert_close(captured[128:], reference[128:], rtol=0.04, atol=0.04)
        if ids is not initial_ids:
            assert not torch.equal(original, expected)


@blackwell
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_ep_remap_and_duplicate_slots(batch_invariant):
    args = list(_case(tokens=16, batch_invariant=batch_invariant))
    with true_fp32_matmul():
        expected = nvfp4_fused_moe.reference(*args)
        placements = torch.tensor([3, 0, 2, 1, 2, 3, 0, 1], device="cuda")
        remap = torch.tensor([1, 3, 2, 0], device="cuda", dtype=torch.int32)
        ids = remap[args[1].long()]
        ids = (
            torch.where(
                (args[1] == 2) & (torch.arange(16, device="cuda")[:, None] % 2 == 0), 4, ids
            )
            .int()
            .contiguous()
        )
        ranks = []
        for rank in range(2):
            ix = placements[rank * 4 : (rank + 1) * 4]
            part = args.copy()
            part[1] = ids
            for i in (3, 4, 6, 7, 8, 10):
                part[i] = args[i][ix].contiguous()
            part[12], part[13] = 8, rank
            ranks.append(nvfp4_fused_moe(*part))
    torch.testing.assert_close(ranks[0] + ranks[1], expected, rtol=0.04, atol=0.04)


@blackwell
def test_batch_invariant_repeat_and_prefix(monkeypatch):
    args = _unit_case(tokens=37, topk=3)
    args[1][:] = torch.tensor([0, 1, 2], device="cuda")
    args[10][:] = torch.tensor([(2**20) / 6, -(2**20) / 6, (2**-5) / 6, 0], device="cuda")
    args[15] = True
    up = Nvfp4Projection(
        args[3], args[4], args[5].expand(4).contiguous(), args[6], args[3].shape[1]
    )
    down = Nvfp4Projection(args[7], args[8], args[9].expand(4).contiguous(), args[10], args[11])
    views = {"experts_up": up, "experts_down": down, "expert_op": grouped_quantized_experts}
    monkeypatch.setattr(ShortcutDecoder, "_moe_views", lambda self, prefix: views.copy())
    monkeypatch.setattr(modeling, "IS_CUTLASS_DSL_AVAILABLE", True)
    monkeypatch.setattr(modeling, "is_blackwell_datacenter", lambda: True)
    monkeypatch.delenv("FORCE_DETERMINISTIC", raising=False)
    monkeypatch.setenv("FORCE_MOE_KERNEL_DETERMINISTIC", "1")
    decoder = Nvfp4Decoder.__new__(Nvfp4Decoder)
    torch.nn.Module.__init__(decoder)
    decoder.moe_ep_size = 1
    decoder.batch_invariant = False
    decoder.model_config = ModelConfig()
    decoder.topk = 3
    decoder.clamp = args[14]
    selected = decoder._moe_views("l0_")["expert_op"]
    assert isinstance(selected, partial) and selected.func is fused_nvfp4_experts
    assert selected.keywords["batch_invariant"] is True
    contributions = []
    with true_fp32_matmul():
        reference = nvfp4_fused_moe.reference(*args)
        for slot in range(3):
            isolated = args.copy()
            isolated[2] = torch.zeros_like(args[2])
            isolated[2][:, slot] = 1
            contributions.append(nvfp4_fused_moe.reference(*isolated))
    assert torch.equal(contributions[0], torch.full_like(contributions[0], 2**20))
    assert torch.equal(contributions[1], torch.full_like(contributions[1], -(2**20)))
    assert torch.equal(contributions[2], torch.full_like(contributions[2], 2**-5))
    assert not torch.equal(
        (contributions[0] + contributions[1]) + contributions[2],
        contributions[0] + (contributions[1] + contributions[2]),
    )
    x, ids, scores = args[:3]
    full = selected(x, ids, scores, up, down, args[13], args[14])
    again = selected(x, ids, scores, up, down, args[13], args[14])
    prefix = selected(
        x[:11].contiguous(),
        ids[:11].contiguous(),
        scores[:11].contiguous(),
        up,
        down,
        args[13],
        args[14],
    )
    assert torch.equal(full, again)
    assert torch.equal(full[:11], prefix)
    assert torch.equal(full, reference)


@blackwell
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_zero_local_tokens_on_ep_rank(batch_invariant):
    args = list(
        _case(tokens=4, ep_rank=1, local_experts=4, num_slots=8, batch_invariant=batch_invariant)
    )
    args[1][:] = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    with true_fp32_matmul():
        actual = nvfp4_fused_moe(*args)
        expected = nvfp4_fused_moe.reference(*args)
    assert actual.shape == (4, 256) and actual.dtype == torch.float32
    assert torch.equal(actual, torch.zeros_like(actual))
    assert torch.equal(actual, expected)


@blackwell
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_padded_input_and_sliced_out_features(batch_invariant):
    args = list(_case(tokens=8, hidden=256, inter=256, batch_invariant=batch_invariant))
    args[0] = args[0][:, :192].contiguous()
    args[11] = 192
    with true_fp32_matmul():
        actual = nvfp4_fused_moe(*args)
        expected = nvfp4_fused_moe.reference(*args)
    assert actual.shape == (8, 192)
    torch.testing.assert_close(actual, expected, rtol=0.04, atol=0.04)


@blackwell
def test_prequantized_x_fp4_and_persistent_ones_buffer():
    args = list(_case(tokens=16, local_experts=4, hidden=256, inter=256, topk=2, num_slots=4))
    x = args[0]
    packed, x_sf = fp4_quantize(x.contiguous(), args[5], 16, False, False)
    packed = packed.contiguous()
    x_sf = x_sf.contiguous()
    with true_fp32_matmul():
        expected = nvfp4_fused_moe.reference(None, *args[1:], x_fp4=(packed, x_sf))
        direct = nvfp4_fused_moe(None, *args[1:], x_fp4=(packed, x_sf))
        ungathered = nvfp4_fused_moe(x[:2], *args[1:], x_fp4=(packed, x_sf))
    torch.testing.assert_close(direct, expected, rtol=0.04, atol=0.04)
    assert torch.equal(direct, ungathered)

    up = Nvfp4Projection(args[3], args[4], args[5].expand(4).contiguous(), args[6], 256)
    down = Nvfp4Projection(args[7], args[8], args[9].expand(4).contiguous(), args[10], 256)
    fused = fused_nvfp4_experts(
        None,
        args[1],
        args[2],
        up,
        down,
        args[13],
        args[14],
        num_slots=args[12],
        x_fp4=(packed, x_sf),
    )
    torch.testing.assert_close(fused, expected, rtol=0.04, atol=0.04)

    first = _ones_scales(args[2])
    again = _ones_scales(args[2])
    smaller = _ones_scales(args[2][:4].contiguous())
    assert first.data_ptr() == again.data_ptr() == smaller.data_ptr()
    assert torch.equal(first, torch.ones_like(args[2]))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        inside = _ones_scales(args[2])
    assert inside.data_ptr() == first.data_ptr()
    graph.replay()

    moe_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(moe_graph):
        replayed = nvfp4_fused_moe(*args)
    old_buf = _ONES_CACHE[args[2].device][-1]
    assert old_buf.data_ptr() == first.data_ptr()
    _ones_scales(torch.empty(old_buf.numel() + 1, dtype=torch.float32, device="cuda"))
    assert any(buf.data_ptr() == old_buf.data_ptr() for buf in _ONES_CACHE[args[2].device])
    stress = torch.empty(old_buf.numel(), dtype=torch.float32, device="cuda")
    stress.zero_()
    moe_graph.replay()
    torch.testing.assert_close(replayed, expected, rtol=0.04, atol=0.04)
    assert torch.equal(old_buf, torch.ones_like(old_buf))


@blackwell
def test_finalize_rejects_noncontiguous_output():
    output = torch.empty((256, 2), dtype=torch.float32, device="cuda").t()
    assert output.shape == (2, 256)
    assert not output.is_contiguous()
    with pytest.raises(ValueError, match="contiguous"):
        torch.ops.trtllm.cute_dsl_nvfp4_grouped_gemm_finalize_inplace_blackwell(
            torch.empty((128, 128), dtype=torch.float4_e2m1fn_x2, device="cuda"),
            torch.empty((4, 256, 128), dtype=torch.float4_e2m1fn_x2, device="cuda"),
            torch.empty(128 * 16, dtype=torch.uint8, device="cuda"),
            torch.empty((4, 256, 16), dtype=torch.uint8, device="cuda"),
            torch.empty(4, dtype=torch.float32, device="cuda"),
            output,
            torch.empty(1, dtype=torch.int32, device="cuda"),
            torch.empty(1, dtype=torch.int32, device="cuda"),
            torch.empty(128, dtype=torch.int32, device="cuda"),
            torch.empty(1, dtype=torch.int32, device="cuda"),
            torch.empty((2, 1), dtype=torch.float32, device="cuda"),
            num_experts=4,
            top_k=1,
            num_local_experts=4,
            local_expert_offset=0,
            tile_size=128,
            output_dtype=torch.float32,
        )


@blackwell
def test_autotuner_profiles_fc1_row_scales_and_fp32_finalize():
    args = _case(
        tokens=32,
        local_experts=4,
        hidden=512,
        inter=512,
        topk=2,
        num_slots=4,
        batch_invariant=False,
    )
    tuner = AutoTuner.get()
    settings = tuner.warmup, tuner.repeat, tuner.stream_delay_micro_secs
    state = (
        tuner.profiling_cache,
        tuner.stats,
        tuner._keys_profiled_in_process,
        tuner._pool_build_keys,
    )
    try:
        tuner.warmup, tuner.repeat, tuner.stream_delay_micro_secs = 0, 1, 10
        tuner.profiling_cache = AutoTunerProfilingCache()
        tuner.stats = AutoTunerStatistics()
        tuner._keys_profiled_in_process = set()
        tuner._pool_build_keys = set()
        with torch.inference_mode(), autotune():
            actual = nvfp4_fused_moe(*args)
        for op in (
            "trtllm::cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_blackwell",
            "trtllm::cute_dsl_nvfp4_grouped_gemm_finalize_inplace_blackwell",
        ):
            assert tuner.stats.tuned_op_profiled_configs[op] > 0
            assert not tuner.stats.failed_profiling_count.get(op, set())
        with true_fp32_matmul():
            expected = nvfp4_fused_moe.reference(*args)
        torch.testing.assert_close(actual, expected, rtol=0.04, atol=0.04)
    finally:
        tuner.warmup, tuner.repeat, tuner.stream_delay_micro_secs = settings
        (
            tuner.profiling_cache,
            tuner.stats,
            tuner._keys_profiled_in_process,
            tuner._pool_build_keys,
        ) = state


@blackwell
def test_runner_rejects_invalid_relu2_clamp():
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
        Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner,
    )

    for kwargs in (
        {"relu2_clamp": 0.0},
        {"relu2_clamp": float("nan")},
        {"relu2_clamp": float("inf")},
        {"relu2_clamp": 1e-38},
        {"relu2_clamp": 1e38},
        {"relu2_clamp": 16.0, "activation_type": ActivationType.Swiglu},
        {"relu2_clamp": 16.0, "swiglu_limit_scalar": 7.0},
    ):
        config = dict(
            num_experts=4,
            top_k=2,
            num_local_experts=4,
            local_expert_offset=0,
            tile_size=128,
            activation_type=ActivationType.Relu2,
        )
        config.update(kwargs)
        with pytest.raises(ValueError):
            Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner(**config)


@blackwell
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_nvfp4_fused_moe_sentinel_ids_and_duplicate_rejection(batch_invariant: bool) -> None:
    """Allow repeated -1 and num_slots sentinels with zero contribution while rejecting real duplicates."""
    args = list(_case(tokens=3, local_experts=4, hidden=256, inter=256, topk=2, num_slots=4))
    num_slots = 4
    args[1] = torch.tensor(
        [[-1, -1], [num_slots, num_slots], [0, -1]], device="cuda", dtype=torch.int32
    ).contiguous()
    args[-1] = batch_invariant
    nvfp4_fused_moe.is_valid(*args)
    with true_fp32_matmul():
        actual = nvfp4_fused_moe(*args)
        expected = nvfp4_fused_moe.reference(*args)
    torch.testing.assert_close(actual[:2], torch.zeros_like(actual[:2]), rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0.05, atol=0.05)

    dup_args = list(args)
    dup_args[1] = torch.tensor(
        [[0, 0], [1, 2], [0, -1]], device="cuda", dtype=torch.int32
    ).contiguous()
    with pytest.raises(AssertionError):
        nvfp4_fused_moe.is_valid(*dup_args)
