# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the trtllm_gen_nvfp4_moe catalog entry."""

from __future__ import annotations

import zlib
from collections.abc import Iterator

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
    Fp4BlockScaleMoeRunner,
)
from tensorrt_llm._torch.modeling_v2.catalog.moe.trtllm_gen_nvfp4_moe import (
    trtllm_gen_nvfp4_moe as pilot_moe,
)
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.moe.core.trtllm_gen.nvfp4 import TrtllmGenNvfp4Weights

__extra_import_path__ = ["..", "~/tests/unittest/_torch/modeling_v2"]
from _cells import certified_cells  # noqa: E402
from _fp4_moe_test_utils import (  # noqa: E402
    DEV,
    SV,
    _build,
    _calibrate_g2,
    _call,
    _compare,
    _rand_activation,
    _ref_moe,
    _routing,
    _scalars,
)
from _precision import true_fp32_matmul  # noqa: E402
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "trtllm_gen_nvfp4_moe requires a CUDA device"

_DSR1 = None
_DSR1_SLICE: dict = {}
_DSR1_SLOTS = None


def _dsr1():
    global _DSR1
    if _DSR1 is None:
        _DSR1 = _build(256, 7168, 2048, seed=256)
    return _DSR1


def _dsr1_at(inter: int):
    if inter == 2048:
        return _dsr1()
    if inter not in _DSR1_SLICE:
        _DSR1_SLICE.clear()
        _DSR1_SLICE[inter] = _build(256, 7168, inter, seed=256 + inter)
    return _DSR1_SLICE[inter]


def _dsr1_slots():
    global _DSR1_SLOTS
    if _DSR1_SLOTS is None:
        args, ref = _dsr1()
        g = torch.Generator().manual_seed(288)
        held = torch.cat([torch.arange(256), torch.randperm(256, generator=g)[:32]]).to(DEV)
        slot_args = {
            k: (v[held].contiguous() if torch.is_tensor(v) else v) for k, v in args.items()
        }
        slot_ref = dict(ref, num_experts=288)
        for k in ("up", "gate", "down"):
            slot_ref[k] = (ref[k][0][held].contiguous(), ref[k][1][held].contiguous())
        _DSR1_SLOTS = (slot_args, slot_ref)
    return _DSR1_SLOTS


@pytest.fixture(scope="module", autouse=True)
def _release_reference_layers() -> Iterator[None]:
    global _DSR1, _DSR1_SLOTS
    try:
        yield
    finally:
        _DSR1 = _DSR1_SLOTS = None
        _DSR1_SLICE.clear()


def _cell_layer(spec: dict) -> tuple[dict, dict]:
    key = (spec["num_experts"], spec["hidden"], spec["intermediate"])
    if key == (256, 7168, 2048):
        return _dsr1()
    if key == (288, 7168, 2048):
        return _dsr1_slots()
    assert key[:2] == (256, 7168), f"no shared layer for cell geometry {key}"
    return _dsr1_at(key[2])


def _window_args(args, off: int, num_local: int):
    return dict(
        gemm1_weights=args["gemm1_weights"][off : off + num_local].contiguous(),
        gemm1_weights_scale=args["gemm1_weights_scale"][off : off + num_local].contiguous(),
        gemm2_weights=args["gemm2_weights"][off : off + num_local].contiguous(),
        gemm2_weights_scale=args["gemm2_weights_scale"][off : off + num_local].contiguous(),
        intermediate_size=args["intermediate_size"],
    )


def _window_ref(ref, off: int, num_local: int):
    sub = dict(ref)
    for k in ("up", "gate", "down"):
        sub[k] = (ref[k][0][off : off + num_local], ref[k][1][off : off + num_local])
    return sub


def _window_scalars(s1, sg, s2, off: int, num_local: int):
    return dict(
        output1_scale_scalar=s1[off : off + num_local].contiguous(),
        output1_scale_gate_scalar=sg[off : off + num_local].contiguous(),
        output2_scale_scalar=s2[off : off + num_local].contiguous(),
    )


def _pilot_weights(args, hidden, g1, s1, sg, s2):
    return TrtllmGenNvfp4Weights(
        fc1_weight=args["gemm1_weights"],
        fc1_weight_scale=args["gemm1_weights_scale"],
        fc2_weight=args["gemm2_weights"],
        fc2_weight_scale=args["gemm2_weights_scale"],
        fc1_quant_scale=torch.tensor([g1], dtype=torch.float32, device=DEV),
        fc1_scale_c=s1,
        fc1_gate_alpha=sg,
        fc2_alpha=s2,
        hidden_size=hidden,
        intermediate_size_per_partition=args["intermediate_size"],
    )


TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "deepseek_v3/r1_0528_nvfp4__sm_10x__default": (
        Cell(
            why="deepseek default at tp2: all 256 experts, intermediate split 2 ways (1024)",
            spec=dict(
                tokens=64,
                local_expert_offset=0,
                local_num_experts=256,
                **dict(Fp4BlockScaleMoeRunner.R1, intermediate=1024),
            ),
        ),
        Cell(
            why="deepseek default at tp4: all 256 experts, intermediate split 4 ways (512)",
            spec=dict(
                tokens=64,
                local_expert_offset=0,
                local_num_experts=256,
                **dict(Fp4BlockScaleMoeRunner.R1, intermediate=512),
            ),
        ),
        Cell(
            why="deepseek default at tp8: all 256 experts, intermediate split 8 ways (256)",
            spec=dict(
                tokens=64,
                local_expert_offset=0,
                local_num_experts=256,
                **dict(Fp4BlockScaleMoeRunner.R1, intermediate=256),
            ),
        ),
        Cell(
            why="deepseek default at ep8 (tp8 + ep8 and dep8): the last 32-wide window",
            spec=dict(
                tokens=64,
                local_expert_offset=224,
                local_num_experts=32,
                **Fp4BlockScaleMoeRunner.R1,
            ),
        ),
        Cell(
            why="deepseek default at dep16: a 16-wide window",
            spec=dict(
                tokens=64,
                local_expert_offset=112,
                local_num_experts=16,
                **Fp4BlockScaleMoeRunner.R1,
            ),
        ),
        Cell(
            why="deepseek default under static EPLB at dep4: the last 72 of 288 slots",
            spec=dict(
                tokens=64,
                local_expert_offset=216,
                local_num_experts=72,
                **dict(Fp4BlockScaleMoeRunner.R1, num_experts=288),
            ),
        ),
        Cell(
            why="deepseek default under static EPLB at dep8: a 36-slot window of 288",
            spec=dict(
                tokens=64,
                local_expert_offset=108,
                local_num_experts=36,
                **dict(Fp4BlockScaleMoeRunner.R1, num_experts=288),
            ),
        ),
    ),
}

CELLS = certified_cells(pilot_moe, TARGET_CELLS)


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811
    """Drive every configuration trtllm_gen_nvfp4_moe claims against its reference and old op."""
    certifying(pilot_moe)
    spec = cell.spec
    args, ref = _cell_layer(spec)
    off, n = spec["local_expert_offset"], spec["local_num_experts"]
    num_experts, hidden, top_k = spec["num_experts"], spec["hidden"], spec["top_k"]
    gen = torch.Generator(device=DEV).manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    g1 = 137.0

    data, sf, x = _rand_activation(spec["tokens"], hidden, g1, gen)
    ids, wts = _routing(spec["tokens"], num_experts, top_k, gen)
    g2 = _calibrate_g2(x, ids, ref)
    s1, sg, s2 = _scalars(num_experts, g1, g2)

    win_args = args if n == num_experts else _window_args(args, off, n)
    win_ref = ref if n == num_experts else _window_ref(ref, off, n)

    with true_fp32_matmul():
        entry_ref = pilot_moe.reference(
            x, ids, wts, win_ref["up"], win_ref["gate"], win_ref["down"], g2, off, n
        )
    local_ref = _ref_moe(x, ids, wts, win_ref, g2, offset=off, num_local=n)
    torch.testing.assert_close(entry_ref, local_ref, rtol=0.0, atol=0.0)

    bundle = _pilot_weights(
        win_args,
        hidden,
        g1,
        s1[off : off + n].contiguous(),
        sg[off : off + n].contiguous(),
        s2[off : off + n].contiguous(),
    )
    pilot_y = pilot_moe(
        data,
        sf.view(torch.float8_e4m3fn),
        bundle,
        num_global_slots=num_experts,
        local_slot_offset=off,
        top_k=top_k,
        act_type=0,
        routing_method_type=1,
        topk_slot_ids=ids,
        topk_weights=wts,
    )[0]
    assert pilot_y.shape == (spec["tokens"], hidden), pilot_y.shape
    _compare(pilot_y, entry_ref.to(torch.bfloat16))

    legacy_y = _call(
        data,
        sf,
        win_args,
        num_experts,
        top_k,
        local_expert_offset=off,
        local_num_experts=n,
        topk_ids=ids,
        topk_weights=wts,
        **_window_scalars(s1, sg, s2, off, n),
    )[0]
    torch.testing.assert_close(pilot_y, legacy_y, rtol=0.0, atol=0.0)


def test_pilot_moe_with_nonunit_checkpoint_input_scale():
    """A checkpoint scale of 0.25 is the gate alpha and quantizes with 4.0."""
    num_experts, hidden, inter, top_k, tokens = 8, 256, 128, 2, 4
    args, ref = _build(num_experts, hidden, inter, seed=18408)
    block = torch.tensor([0.125, 0.25, 0.375, 0.5, 0.75, 1.0, 1.5, 0.125], device=DEV)
    x = torch.cat((block, -block)).repeat(tokens, hidden // SV).to(torch.bfloat16)
    g1 = 4.0
    ids, wts = _routing(tokens, num_experts, top_k, ref["gen"])
    g2 = _calibrate_g2(x.float(), ids, ref)
    s1, sg, s2 = _scalars(num_experts, g1, g2)
    bundle = _pilot_weights(args, hidden, g1, s1, sg, s2)
    data, sf = fp4_quantize(x, bundle.fc1_quant_scale, SV, False, False)
    with true_fp32_matmul():
        expected_data, expected_sf = fp4_quantize.reference(
            x, bundle.fc1_quant_scale, SV, False, False
        )
    assert torch.equal(data, expected_data) and torch.equal(sf, expected_sf)
    torch.testing.assert_close(sg, torch.full_like(sg, 0.25), rtol=0.0, atol=0.0)

    old = _call(
        data,
        sf,
        args,
        num_experts,
        top_k,
        topk_ids=ids,
        topk_weights=wts,
        output1_scale_scalar=s1,
        output1_scale_gate_scalar=sg,
        output2_scale_scalar=s2,
    )[0]
    with validating(pilot_moe):
        new = pilot_moe(
            data,
            sf.view(torch.float8_e4m3fn),
            bundle,
            num_global_slots=num_experts,
            local_slot_offset=0,
            top_k=top_k,
            act_type=0,
            routing_method_type=1,
            topk_slot_ids=ids,
            topk_weights=wts,
        )[0]
    torch.testing.assert_close(new, old, rtol=0.0, atol=0.0)
    _compare(new, _ref_moe(x.float(), ids, wts, ref, g2).to(torch.bfloat16))
