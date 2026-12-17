# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the family's PDL attn_res kernel against the engine's C++ attn_res op.

The engine op is what the general target runs today. The kernel's claims against its fused add +
RMSNorm: the updated prefix sum is bit-identical, and the normalized output differs by at most one
BF16 rounding step in a small fraction of the elements (the statistics are summed in another order).
"""

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the attn_res kernel is a CuTe DSL kernel", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.norm import attn_res  # noqa: E402

__extra_import_path__ = ["../../ops/norm"]
from _k31_attn_res_inputs import (  # noqa: E402 — needs the path declared above
    OUT_EPS,
    RMS_EPS,
    assert_mix_close,
    mix_inputs,
)

assert torch.cuda.is_available(), "the attn_res kernel requires a CUDA device"
if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
    pytest.skip("the attn_res kernel runs on SM100 / SM103 / SM107", allow_module_level=True)

H = attn_res.HIDDEN_SIZE


def _inputs(m: int, n: int, seed: int):
    """(layer / prefix, addend, block, res_w, rms_w, out_w) of ``m`` rows and ``n`` candidates."""
    layer, addend, block, weights = mix_inputs(dict(rows=m, candidates=n), seed)
    return layer, addend, block, *weights


def _engine_add_rmsnorm(prefix, addend, block, res_w, rms_w, out_w):
    m, k = prefix.shape[0], block.shape[0]
    updated, out = torch.ops.trtllm.attn_res_add_rmsnorm_fwd(
        prefix.reshape(m, 1, H),
        addend.reshape(m, 1, H),
        block.reshape(k, m, 1, H),
        res_w,
        rms_w,
        out_w,
        RMS_EPS,
        OUT_EPS,
    )
    return updated.reshape(m, H), out.reshape(m, H)


# (rows, candidates): an 8-CTA cluster (<= 16 rows, >= 4 candidates) and the kernel's row limit
# (1024).
SHAPES = ((1, 12), (1024, 5))


@pytest.mark.parametrize("m,n", SHAPES)
def test_add_rmsnorm_vs_engine(m: int, n: int) -> None:
    prefix, addend, block, res_w, rms_w, out_w = _inputs(m, n, seed=m * 16 + n + 7)
    updated, out = attn_res.k31_attn_res_add_rmsnorm(
        prefix, addend, block, res_w, rms_w, out_w, RMS_EPS, OUT_EPS
    )
    ref_updated, ref_out = _engine_add_rmsnorm(prefix, addend, block, res_w, rms_w, out_w)
    assert torch.equal(updated.view(torch.int16), ref_updated.view(torch.int16)), (
        "the updated prefix sum must be bit-identical to the engine op's"
    )
    fraction = assert_mix_close(out, ref_out, out_w)
    print(
        f"add_rmsnorm m={m} n={n}: {fraction:.4%} of the outputs one BF16 step from the engine op"
    )


def test_moe_add_rmsnorm_mxfp8_partial_scale_tile() -> None:
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    prefix, routed, block, *weights = _inputs(9, 5, seed=945)
    codes = torch.empty_like(prefix, dtype=torch.float8_e4m3fn)
    scales = torch.zeros(H // 128 * 512, device=prefix.device, dtype=torch.uint8)
    _, out = attn_res.k31_attn_res_moe_add_rmsnorm(
        prefix,
        routed,
        routed.flip(0),
        block,
        *weights,
        RMS_EPS,
        OUT_EPS,
        mx_out=(codes, scales, 1),
    )
    values = out.float().reshape(9, H // 32, 32)
    exponent = torch.ceil(torch.log2(values.abs().amax(-1).clamp_min(1e-4) / 448.0)).int()
    expected = torch.ldexp(values, -exponent.unsqueeze(-1)).to(codes.dtype)
    assert torch.equal(codes.view(torch.uint8), expected.reshape_as(codes).view(torch.uint8))
    # Undo the GEMM scale layout [K/128, tiles, row%32, row//32, K-group].
    unpacked = scales.view(H // 128, 32, 4, 4).permute(2, 1, 0, 3).reshape(128, -1)
    assert torch.equal(unpacked[:9].int(), exponent + 127)
    assert (unpacked[9:] == 127).all()


def test_sm103_w16_m8_four_group_lamport_finish_bitwise_and_rearm(monkeypatch) -> None:
    """Exercise 4-group W=16 M=8 one-shot Lamport finish against 2-group on one SM103 GPU,
    checking bitwise identical outputs and dirty-buffer sentinel re-arm across workspace reuse."""
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    monkeypatch.setenv("TRTLLM_K31_ATTN_RES_LAMPORT_MULTIGROUP", "1")
    monkeypatch.setattr(attn_res, "_default_pdl", lambda: True)
    m, n, world, chunk = 8, 9, 16, 8
    dev = torch.device("cuda")
    prefix, _, block, res_w, rms_w, out_w = _inputs(m, n, seed=1608)
    gen = torch.Generator(device=dev).manual_seed(1609)

    # 3 rotating buffers x [m * world, H] BF16 (one-shot layout); Lamport sentinel is 0x80000000
    # per 32-bit BF16x2 word (`-2147483648` as int32). Sanitize any -0.0 BF16 lane to +0.0.
    slot_elems = m * world * H
    nbytes = slot_elems * 2
    sentinel_u32 = -2147483648  # 0x80000000

    def _sanitized_slots():
        t = (torch.randn((m * world, H), device=dev, generator=gen) * 0.25).to(torch.bfloat16)
        raw = t.view(torch.int16)
        raw[raw == -32768] = 0
        return t

    def _run_two_steps(force_two_group: bool):
        buf = torch.full((3, m * world, H // 2), sentinel_u32, dtype=torch.int32, device=dev).view(
            torch.bfloat16
        )
        # flags: [cur=0, dirty=2, nbytes, dirty_stages=1, c0=nbytes, c1=0, c2=0, c3=0, arrivals=0]
        flags = torch.tensor([0, 2, nbytes, 1, nbytes, 0, 0, 0, 0], dtype=torch.int32, device=dev)
        # Seed buffer 2 with non-sentinel values so step 0 must re-arm it back to 0x80000000.
        buf[2].view(torch.int32).fill_(1234)
        results = []
        with monkeypatch.context() as mp:
            if force_two_group:
                mp.setattr(attn_res, "_is_sm103", lambda _idx: False)
            else:
                mp.setattr(attn_res, "_is_sm103", lambda _idx: True)
            for step in range(2):
                cur = step
                prev_dirty = (cur + 2) % 3
                buf[cur].copy_(slot_data[step])
                upd, out = attn_res.k31_attn_res_lamport_add_rmsnorm(
                    prefix,
                    buf.data_ptr(),
                    flags.data_ptr(),
                    block,
                    res_w,
                    rms_w,
                    out_w,
                    RMS_EPS,
                    OUT_EPS,
                    finish_world=world,
                    finish_chunk=chunk,
                    finish_two_shot=False,
                    mc_base=buf.data_ptr(),
                    rank=0,
                    add_rn=True,
                )
                torch.cuda.synchronize(dev)
                # Dirty buffer must be completely re-armed to 0x80000000 sentinel and flags rotated.
                assert (buf[prev_dirty].view(torch.int32) == sentinel_u32).all(), (
                    f"step {step} dirty buffer {prev_dirty} was not re-armed to sentinel"
                )
                assert flags[:4].tolist() == [(cur + 1) % 3, cur, nbytes, 1]
                assert int(flags[8].item()) == 0
                results.append((upd, out))
        return results

    slot_data = [_sanitized_slots(), _sanitized_slots()]
    got_4g = _run_two_steps(force_two_group=False)
    ref_2g = _run_two_steps(force_two_group=True)
    for step, ((u4, o4), (u2, o2)) in enumerate(zip(got_4g, ref_2g)):
        assert torch.equal(u4.view(torch.int16), u2.view(torch.int16)), f"step {step} updated diff"
        assert torch.equal(o4.view(torch.int16), o2.view(torch.int16)), f"step {step} output diff"


@pytest.mark.parametrize(("rows", "n", "mode", "wide"), [(120, 4, 1, False), (180, 5, 1, True)])
def test_published_mix_coefficients_match_independent_warps(
    monkeypatch, rows, n, mode, wide
) -> None:
    """All readers observe the full set of weights when a graph changes its residual inputs."""
    device = torch.cuda.current_device()
    if not attn_res._supports_verify_register_cap(device):
        pytest.skip("requires a 152-SM SM103")
    monkeypatch.setattr(attn_res, "REG_CAP_MIN_TOKENS", None)
    assert attn_res._use_coefficient_warp(rows, n, 4, mode, device)
    assert not attn_res._use_coefficient_warp(192, n, 4, mode, device)
    assert not attn_res._use_coefficient_warp(rows, 3, 4, mode, device)
    assert not attn_res._use_coefficient_warp(rows, n, 4, attn_res.ADD_MOE, device)
    x, add, block, rw, nw, ow = _inputs(rows, n, seed=rows)
    addends = (add, x.clone())[:mode]
    out = torch.empty_like(x)
    updated = torch.empty_like(x)
    router = torch.empty_like(x, dtype=torch.float32) if wide else None
    buffers = (out, updated, router) if wide else (out, updated)

    def launch() -> None:
        attn_res.run_attn_res(
            x, addends, block, rw, nw, ow, RMS_EPS, OUT_EPS, out, updated, wide_out=router
        )

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    monkeypatch.setattr(attn_res, "_use_coefficient_warp", lambda *args: False)
    for _ in range(2):
        block.neg_()
        x.neg_()
        launch()
        expected = [value.clone() for value in buffers]
        for value in buffers:
            value.fill_(float("nan"))
        graph.replay()
        for actual, reference in zip(buffers, expected, strict=True):
            assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))
