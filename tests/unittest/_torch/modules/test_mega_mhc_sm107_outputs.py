# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 TMEM Shifted mega mHC: pulled X, the MoE copies, tiled MXFP8 scales and the pre-only form."""

import pytest
import torch

HIDDEN = 5120
HC = 4


@pytest.fixture
def deep_gemm():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    if torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("The TMEM Shifted mega mHC runs on SM107")
    from tensorrt_llm import deep_gemm as module

    yield module
    module.use_deterministic_algorithms(False)


def _randn(generator, *shape, dtype=torch.float32):
    return torch.randn(*shape, dtype=dtype, device="cuda", generator=generator)


def _inputs(rows: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(4099 + rows)
    norm = (_randn(generator, HIDDEN).abs() + 0.5).bfloat16()
    comb = _randn(generator, rows, HC, HC).softmax(-1)
    for _ in range(20):
        comb = comb / comb.sum(-1, keepdim=True)
        comb = comb / comb.sum(-2, keepdim=True)
    return dict(
        x=(_randn(generator, rows, HIDDEN) * 0.5).bfloat16(),
        residual=(
            _randn(generator, rows, HC, HIDDEN) * (_randn(generator, rows, HC, 1).abs() + 0.3)
        ).bfloat16(),
        post_mix=_randn(generator, rows, HC, 1).sigmoid() * 2,
        comb_res_mix=comb.contiguous(),
        shifted_prev_mix=_randn(generator, rows, HC, 1).sigmoid() + 1e-6,
        fn=_randn(generator, 6 * HC, HC * HIDDEN) / HIDDEN**0.5,
        mix_scales=torch.tensor([0.5, 0.8, 0.4], device="cuda"),
        mix_bases=_randn(generator, 6 * HC) * 0.1,
        rmsnorm_weight=norm,
    )


def _outputs(rows: int, bf16: bool = True) -> dict[str, torch.Tensor]:
    out = dict(
        new_residual=torch.empty(rows, HC, HIDDEN, device="cuda", dtype=torch.bfloat16),
        new_prev_mix=torch.empty(rows, HC, 1, device="cuda"),
        new_post_mix=torch.empty(rows, HC, 1, device="cuda"),
        new_comb_res_mix=torch.empty(rows, HC, HC, device="cuda"),
    )
    if bf16:
        out["y_bf16"] = torch.empty(rows, HIDDEN, device="cuda", dtype=torch.bfloat16)
    return out


def _launch(deep_gemm, inputs, outputs, **extra):
    deep_gemm.mega_mhc(
        **inputs,
        **outputs,
        **extra,
        hc_mult=HC,
        hc_norm_eps=1e-6,
        hc_pre_eps=1e-6,
        hc_post_scale=2.0,
        sinkhorn_eps=1e-6,
        num_sinkhorn_iters=20,
        rmsnorm_eps=1e-6,
        rmsnorm_scale=1.0,
    )


def _assert_same_bytes(actual: dict, expected: dict, names=None):
    for name in names or expected:
        assert torch.equal(
            actual[name].contiguous().view(torch.uint8),
            expected[name].contiguous().view(torch.uint8),
        ), name


def _tiled_sf_offsets(rows: int, sf_cols: int) -> torch.Tensor:
    """Byte offsets of SF (row, col) in the block-scaled 128x4 layout (128-row x 4-column tiles of 512 bytes)."""
    r = torch.arange(rows, device="cuda")[:, None]
    c = torch.arange(sf_cols, device="cuda")[None, :]
    return (
        (r // 128) * (sf_cols // 4 * 512)
        + (c // 4) * 512
        + (r % 32) * 16
        + (r % 128) // 32 * 4
        + c % 4
    )


# 1,000 rows end in a partial 128-row block.
ROWS = [1000, 8192]


@pytest.mark.parametrize("rows", ROWS)
@torch.inference_mode()
def test_pulled_x_matches_the_formed_input(deep_gemm, rows):
    """x_own / x_peer pull the post update's input: the plain launch on bf16(bf16(own + peer) + x) bitwise."""
    inputs = _inputs(rows)
    generator = torch.Generator(device="cuda").manual_seed(77 + rows)
    own = (_randn(generator, rows, HIDDEN) * 0.3).bfloat16()
    peer = (_randn(generator, rows, HIDDEN) * 0.3).bfloat16()
    formed = ((own.float() + peer.float()).bfloat16().float() + inputs["x"].float()).bfloat16()
    plain, pulled = _outputs(rows), _outputs(rows)
    _launch(deep_gemm, dict(inputs, x=formed), plain)
    _launch(deep_gemm, inputs, pulled, x_own=own, x_peer=peer)
    torch.cuda.synchronize()
    _assert_same_bytes(pulled, plain)


@pytest.mark.parametrize("global_scale", [32.4, 2389.3])
@pytest.mark.parametrize("rows", ROWS)
@torch.inference_mode()
def test_moe_copies_match_the_separate_quantizers(deep_gemm, rows, global_scale):
    """The NVFP4 and FP8 1x128 copies equal fp4_quantize / fp8_quantize_1x128_packed_ue8m0 of the launch's own y."""
    inputs = _inputs(rows)
    out = _outputs(rows)
    scale = torch.tensor([global_scale], device="cuda")
    fp4 = torch.empty(rows, HIDDEN // 2, device="cuda", dtype=torch.uint8)
    fp4_sf = torch.empty(rows, HIDDEN // 16, device="cuda", dtype=torch.uint8)
    fp8 = torch.empty(rows, HIDDEN, device="cuda", dtype=torch.float8_e4m3fn)
    packed = torch.zeros(HIDDEN // 512, (rows + 3) // 4 * 4, device="cuda", dtype=torch.int32)
    fp8_sf = packed.t()[:rows]
    _launch(
        deep_gemm,
        inputs,
        out,
        y_nvfp4=fp4,
        y_nvfp4_sf=fp4_sf,
        nvfp4_global_scale=scale,
        y_fp8_1x128=fp8,
        y_fp8_1x128_sf=fp8_sf,
    )
    ref_fp4, ref_fp4_sf = torch.ops.trtllm.fp4_quantize(out["y_bf16"], scale, 16, False, False)
    ref_fp8, ref_fp8_sf = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(out["y_bf16"], False)
    torch.cuda.synchronize()
    assert torch.equal(fp4, ref_fp4.view(torch.uint8).reshape(rows, HIDDEN // 2))
    assert torch.equal(fp4_sf, ref_fp4_sf.view(torch.uint8).reshape(rows, -1)[:, : HIDDEN // 16])
    assert torch.equal(fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    assert torch.equal(fp8_sf, ref_fp8_sf)


@pytest.mark.parametrize("rows", ROWS)
@torch.inference_mode()
def test_tiled_sf_matches_mxfp8_quantize(deep_gemm, rows):
    """y_fp8 with y_tiled_sf equals TensorRT-LLM's swizzled mxfp8_quantize of the launch's own y (padding untouched)."""
    inputs = _inputs(rows)
    out = _outputs(rows)
    values = torch.empty(rows, HIDDEN, device="cuda", dtype=torch.float8_e4m3fn)
    sf_cols = HIDDEN // 32
    tiled = torch.full(
        ((rows + 127) // 128 * 128 * sf_cols,), 0xA5, device="cuda", dtype=torch.uint8
    )
    _launch(deep_gemm, inputs, out, y_fp8=values, y_tiled_sf=tiled)
    ref_values, ref_sf = torch.ops.trtllm.mxfp8_quantize(out["y_bf16"], True)
    torch.cuda.synchronize()
    assert torch.equal(values.view(torch.uint8), ref_values.view(torch.uint8))
    offsets = _tiled_sf_offsets(rows, sf_cols).flatten()
    assert torch.equal(tiled[offsets], ref_sf.view(torch.uint8).flatten()[offsets])
    padding = torch.ones_like(tiled, dtype=torch.bool)
    padding[offsets] = False
    assert bool((tiled[padding] == 0xA5).all()), "padding rows are left untouched"


@pytest.mark.parametrize("rows", ROWS)
@torch.inference_mode()
def test_pre_only_matches_an_identity_update(deep_gemm, rows):
    """Pre-only on an up-to-date residual equals the full launch whose update leaves that residual as it is."""
    inputs = _inputs(rows)
    identity = dict(
        inputs,
        x=torch.zeros_like(inputs["x"]),
        post_mix=torch.zeros_like(inputs["post_mix"]),
        comb_res_mix=torch.eye(HC, device="cuda").expand(rows, HC, HC).contiguous(),
    )
    full, pre_only = _outputs(rows), _outputs(rows)
    del pre_only["new_residual"]
    _launch(deep_gemm, identity, full)
    _launch(
        deep_gemm,
        dict(inputs, x=None, post_mix=None, comb_res_mix=None),
        pre_only,
        new_residual=None,
    )
    torch.cuda.synchronize()
    assert torch.equal(full["new_residual"], inputs["residual"])
    _assert_same_bytes(
        pre_only, full, names=["new_prev_mix", "new_post_mix", "new_comb_res_mix", "y_bf16"]
    )


def _reference(inputs):
    """float64, with the formula's bf16 storage of the updated residual and of the collapse."""
    residual = inputs["residual"].double()
    updated = (
        inputs["post_mix"].double() * inputs["x"].double()[:, None, :]
        + torch.einsum("tji,tjh->tih", inputs["comb_res_mix"].double(), residual)
    ).bfloat16()
    flat = updated.double().flatten(1)
    mixes = (flat @ inputs["fn"].double().T) * torch.rsqrt(
        flat.square().mean(-1, keepdim=True) + 1e-6
    )
    scales, bases = inputs["mix_scales"].double(), inputs["mix_bases"].double()
    pre = torch.sigmoid(mixes[:, :HC] * scales[0] + bases[:HC]) + 1e-6
    post = 2.0 * torch.sigmoid(mixes[:, HC : 2 * HC] * scales[1] + bases[HC : 2 * HC])
    comb = (mixes[:, 2 * HC :] * scales[2] + bases[2 * HC :]).reshape(-1, HC, HC).softmax(-1) + 1e-6
    comb = comb / (comb.sum(-2, keepdim=True) + 1e-6)
    for _ in range(19):
        comb = comb / (comb.sum(-1, keepdim=True) + 1e-6)
        comb = comb / (comb.sum(-2, keepdim=True) + 1e-6)
    collapsed = (updated.double() * inputs["shifted_prev_mix"].double()).sum(1).bfloat16().double()
    normalized = collapsed * torch.rsqrt(collapsed.square().mean(-1, keepdim=True) + 1e-6)
    return updated, pre, post, comb, (normalized * inputs["rmsnorm_weight"].double()).bfloat16()


# Row counts whose m-blocks fill several waves, where the TMEM Shifted split rule picks other split counts than the
# SM100 kernel's.
@pytest.mark.parametrize("rows", [8192, 20000])
@torch.inference_mode()
def test_shifted_split_rule_against_reference(deep_gemm, rows):
    inputs = _inputs(rows)
    out = _outputs(rows)
    _launch(deep_gemm, inputs, out)
    torch.cuda.synchronize()
    residual, pre, post, comb, normalized = _reference(inputs)
    torch.testing.assert_close(out["new_residual"].float(), residual.float(), rtol=8e-3, atol=1e-5)
    torch.testing.assert_close(out["new_prev_mix"].double().flatten(1), pre, rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(out["new_post_mix"].double().flatten(1), post, rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(out["new_comb_res_mix"].double(), comb, rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(out["y_bf16"].float(), normalized.float(), rtol=2e-2, atol=2e-2)
