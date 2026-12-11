# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""GPU test for the trtllm_gen_nvfp4_moe catalog entry."""

from __future__ import annotations

import zlib
from collections.abc import Callable, Iterator
from dataclasses import replace
from typing import cast

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
    Fp4BlockScaleMoeRunner,
)
from tensorrt_llm._torch.modeling_v2.catalog.moe.trtllm_gen_nvfp4_moe import (
    trtllm_gen_nvfp4_moe as nvfp4_moe,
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
    _prep_fc1,
    _prep_fc2,
    _rand_activation,
    _ref_moe,
    _routing,
    _scalars,
)
from _precision import true_fp32_matmul  # noqa: E402
from _validating import certifying, validating  # noqa: E402,F401


def _is_certified_arch() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return f"sm_{major}{minor}" in {arch.value for arch in nvfp4_moe.ARCHS}


pytestmark = pytest.mark.skipif(
    not _is_certified_arch(),
    reason="requires a CUDA device with an architecture certified by trtllm_gen_nvfp4_moe",
)

_DSR1 = None
_DSR1_SLICE: dict = {}
_DSR1_SLOTS = None


def _dsr1() -> tuple[dict, dict]:
    global _DSR1
    if _DSR1 is None:
        _DSR1 = _build(256, 7168, 2048, seed=256)
    return _DSR1


def _dsr1_at(inter: int) -> tuple[dict, dict]:
    if inter == 2048:
        return _dsr1()
    if inter not in _DSR1_SLICE:
        _DSR1_SLICE.clear()
        _DSR1_SLICE[inter] = _build(256, 7168, inter, seed=256 + inter)
    return _DSR1_SLICE[inter]


def _dsr1_slots() -> tuple[dict, dict]:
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


def _window_args(args: dict, off: int, num_local: int) -> dict:
    return dict(
        gemm1_weights=args["gemm1_weights"][off : off + num_local].contiguous(),
        gemm1_weights_scale=args["gemm1_weights_scale"][off : off + num_local].contiguous(),
        gemm2_weights=args["gemm2_weights"][off : off + num_local].contiguous(),
        gemm2_weights_scale=args["gemm2_weights_scale"][off : off + num_local].contiguous(),
        intermediate_size=args["intermediate_size"],
    )


def _window_ref(ref: dict, off: int, num_local: int) -> dict:
    sub = dict(ref)
    for k in ("up", "gate", "down"):
        sub[k] = (ref[k][0][off : off + num_local], ref[k][1][off : off + num_local])
    return sub


def _window_scalars(
    s1: torch.Tensor, sg: torch.Tensor, s2: torch.Tensor, off: int, num_local: int
) -> dict[str, torch.Tensor]:
    return dict(
        output1_scale_scalar=s1[off : off + num_local].contiguous(),
        output1_scale_gate_scalar=sg[off : off + num_local].contiguous(),
        output2_scale_scalar=s2[off : off + num_local].contiguous(),
    )


def _make_weights(
    args: dict, hidden: int, g1: float, s1: torch.Tensor, sg: torch.Tensor, s2: torch.Tensor
) -> TrtllmGenNvfp4Weights:
    return TrtllmGenNvfp4Weights(
        fc1_weight=args["gemm1_weights"],
        fc1_weight_scale=args["gemm1_weights_scale"],
        fc2_weight=args["gemm2_weights"],
        fc2_weight_scale=args["gemm2_weights_scale"],
        fc1_alpha=sg,
        fc1_scale_c=s1,
        fc2_alpha=s2,
        hidden_size=hidden,
        intermediate_size_per_partition=args["intermediate_size"],
        input_quant_scale=torch.tensor([g1], dtype=torch.float32, device=DEV),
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

CELLS = certified_cells(nvfp4_moe, TARGET_CELLS)


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell: Cell, certifying: Callable[[OpWrapper], None]) -> None:  # noqa: F811
    """Drive every configuration trtllm_gen_nvfp4_moe claims against its reference and old op."""
    certifying(nvfp4_moe)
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
        entry_ref = nvfp4_moe.reference(
            x, ids, wts, win_ref["up"], win_ref["gate"], win_ref["down"], g2, off, n
        )
    local_ref = _ref_moe(x, ids, wts, win_ref, g2, offset=off, num_local=n)
    torch.testing.assert_close(entry_ref, local_ref, rtol=0.0, atol=0.0)

    bundle = _make_weights(
        win_args,
        hidden,
        g1,
        s1[off : off + n].contiguous(),
        sg[off : off + n].contiguous(),
        s2[off : off + n].contiguous(),
    )
    actual_y = nvfp4_moe(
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
    assert actual_y.shape == (spec["tokens"], hidden), actual_y.shape
    _compare(actual_y, entry_ref.to(torch.bfloat16))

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
    torch.testing.assert_close(actual_y, legacy_y, rtol=0.0, atol=0.0)


def test_nvfp4_moe_with_nonunit_checkpoint_input_scale() -> None:
    """A checkpoint scale of 0.25 is the gate alpha and quantizes with 4.0."""
    num_experts, hidden, inter, top_k, tokens = 8, 256, 128, 2, 4
    args, ref = _build(num_experts, hidden, inter, seed=18408)
    block = torch.tensor([0.125, 0.25, 0.375, 0.5, 0.75, 1.0, 1.5, 0.125], device=DEV)
    x = torch.cat((block, -block)).repeat(tokens, hidden // SV).to(torch.bfloat16)
    g1 = 4.0
    ids, wts = _routing(tokens, num_experts, top_k, ref["gen"])
    g2 = _calibrate_g2(x.float(), ids, ref)
    s1, sg, s2 = _scalars(num_experts, g1, g2)
    bundle = _make_weights(args, hidden, g1, s1, sg, s2)
    assert bundle.input_quant_scale is not None
    data, sf = fp4_quantize(x, bundle.input_quant_scale, SV, False, False)
    with true_fp32_matmul():
        expected_data, expected_sf = fp4_quantize.reference(
            x, bundle.input_quant_scale, SV, False, False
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
    with validating(nvfp4_moe):
        new = nvfp4_moe(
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


@torch.inference_mode()
def test_r1_routed_fc1_uses_distinct_gate_and_up_scales() -> None:
    """Distinct gate (`fc1_alpha`) and up (`fc1_scale_c`) scales reach their respective FC1 halves."""
    num_experts, hidden, inter = 8, 256, 128
    fc1 = torch.zeros((num_experts, inter, hidden // 2), dtype=torch.uint8, device=DEV)
    fc2 = torch.zeros((num_experts, hidden, inter // 2), dtype=torch.uint8, device=DEV)
    fc1[..., 0] = fc2[..., 0] = 2  # E2M1 code 2 == +1.0 on column 0 of every output row
    s1 = torch.ones((num_experts, inter, hidden // SV), device=DEV, dtype=torch.float8_e4m3fn)
    s2 = torch.ones((num_experts, hidden, inter // SV), device=DEV, dtype=torch.float8_e4m3fn)
    w1, sc1 = _prep_fc1(fc1, fc1, s1, s1)
    w2, sc2 = _prep_fc2(fc2, s2)
    bundle = TrtllmGenNvfp4Weights(
        fc1_weight=w1,
        fc1_weight_scale=sc1,
        fc2_weight=w2,
        fc2_weight_scale=sc2,
        fc1_alpha=torch.full((num_experts,), 0.25 * 0.5, dtype=torch.float32, device=DEV),
        fc1_scale_c=torch.full((num_experts,), 0.25 * 1.25 / 0.5, dtype=torch.float32, device=DEV),
        fc2_alpha=torch.full((num_experts,), 0.5 * 0.75, dtype=torch.float32, device=DEV),
        hidden_size=hidden,
        intermediate_size_per_partition=inter,
        input_quant_scale=torch.tensor([4.0], dtype=torch.float32, device=DEV),
    )

    assert bundle.input_quant_scale is not None
    x = torch.zeros((1, hidden), dtype=torch.bfloat16, device=DEV)
    x[0, 0] = 1.5
    xq, xsf = fp4_quantize(x, bundle.input_quant_scale, SV, False, False)
    ids = torch.tensor([[0, 1]], dtype=torch.int32, device=DEV)
    route = torch.tensor([[0.5, 0.5]], dtype=torch.bfloat16, device=DEV)
    with validating(nvfp4_moe):
        (output,) = nvfp4_moe(
            xq, xsf.view(torch.float8_e4m3fn), bundle, num_experts, 0, 2, 0, 1, ids, route
        )

    # Both selected experts are identical. Every intermediate value in a block
    # rounds to E2M1 code 6 after storing its block scale in E4M3.
    gate = torch.tensor(1.5 * 0.5, dtype=torch.float32, device=DEV)
    scaled_up = 1.5 * 1.25 / 0.5
    block_scale = (torch.nn.functional.silu(gate) * scaled_up / 6).to(torch.float8_e4m3fn)
    expected = (block_scale.float() * (6 * 0.5 * 0.75)).to(torch.bfloat16).expand_as(output)
    torch.testing.assert_close(output, expected, rtol=0.0, atol=0.0)


@torch.inference_mode()
def test_nvfp4_moe_forwards_biases_output_buffer_and_unfinalized_mode() -> None:
    """`fc1_bias`, `fc2_bias`, `output=` and `do_finalize=False` match `fp4_block_scale_moe_runner`."""
    num_experts, hidden, inter, top_k, tokens = 8, 256, 128, 2, 16
    args, ref = _build(num_experts, hidden, inter, seed=5050)
    gen = ref["gen"]
    g1, g2 = 137.0, 1.0 / 32.0
    data, sf, _ = _rand_activation(tokens, hidden, g1, gen)
    ids, wts = _routing(tokens, num_experts, top_k, gen)
    s1, sg, s2 = _scalars(num_experts, g1, g2)
    kw = dict(
        topk_ids=ids,
        topk_weights=wts,
        output1_scale_scalar=s1,
        output1_scale_gate_scalar=sg,
        output2_scale_scalar=s2,
    )
    unbiased = _call(data, sf, args, num_experts, top_k, **kw)[0]

    fc1_bias = (
        torch.randn((num_experts, 2 * inter), dtype=torch.float32, device=DEV, generator=gen) * 1e3
    )
    fc2_bias = (
        torch.randn((num_experts, hidden), dtype=torch.float32, device=DEV, generator=gen) * 1e1
    )
    bundle = replace(
        _make_weights(args, hidden, g1, s1, sg, s2),
        fc1_bias=fc1_bias,
        fc2_bias=fc2_bias,
    )
    expected_biased = _call(
        data, sf, args, num_experts, top_k, **kw, gemm1_bias=fc1_bias, gemm2_bias=fc2_bias
    )[0]
    with validating(nvfp4_moe):
        (actual_biased,) = nvfp4_moe(
            data, sf.view(torch.float8_e4m3fn), bundle, num_experts, 0, top_k, 0, 1, ids, wts
        )
    assert not torch.equal(actual_biased, unbiased)
    torch.testing.assert_close(actual_biased, expected_biased, rtol=0.0, atol=0.0)

    buf = torch.full((tokens + 3, hidden), 7.0, dtype=torch.bfloat16, device=DEV)
    with validating(nvfp4_moe):
        ret = nvfp4_moe(
            data,
            sf.view(torch.float8_e4m3fn),
            bundle,
            num_experts,
            0,
            top_k,
            0,
            1,
            ids,
            wts,
            output=buf[:tokens],
        )
    assert len(ret) == 1 and ret[0].shape == (0,) and ret[0].dtype == torch.bfloat16
    assert torch.equal(buf[:tokens], actual_biased)
    assert bool((buf[tokens:] == 7.0).all())

    expected_rows, _, expected_perm = _call(
        data,
        sf,
        args,
        num_experts,
        top_k,
        **kw,
        gemm1_bias=fc1_bias,
        gemm2_bias=fc2_bias,
        do_finalize=False,
    )
    with validating(nvfp4_moe):
        actual_rows, actual_scales, actual_perm = nvfp4_moe(
            data,
            sf.view(torch.float8_e4m3fn),
            bundle,
            num_experts,
            0,
            top_k,
            0,
            1,
            ids,
            wts,
            do_finalize=False,
        )
    assert actual_scales.shape == (tokens, top_k) and actual_scales.dtype == torch.bfloat16
    assert torch.equal(actual_rows[actual_perm.long()], expected_rows[expected_perm.long()])


def _strided_view(tensor: torch.Tensor) -> torch.Tensor:
    strided = torch.stack((tensor, tensor), dim=-1)[..., 0]
    assert strided.shape == tensor.shape and not strided.is_contiguous()
    return strided


@pytest.mark.parametrize("width", [384, 640, 896])
def test_nvfp4_moe_rejects_unsupported_physical_fc1_width(width: int) -> None:
    """`is_valid` rejects physical FC1 widths that are not a multiple of 256."""
    num_experts, inter, top_k, tokens = 8, 128, 2, 4
    args, ref = _build(num_experts, width, inter, seed=1000 + width)
    data, sf, _ = _rand_activation(tokens, width, 71.0, ref["gen"])
    ids, wts = _routing(tokens, num_experts, top_k, ref["gen"])
    s1, sg, s2 = _scalars(num_experts, 71.0, 1.0 / 32.0)
    bundle = _make_weights(args, width, 71.0, s1, sg, s2)
    with pytest.raises(AssertionError, match="multiple of 256"):
        with validating(nvfp4_moe):
            nvfp4_moe(
                data, sf.view(torch.float8_e4m3fn), bundle, num_experts, 0, top_k, 0, 1, ids, wts
            )


def test_nvfp4_moe_rejects_noncontiguous_operands() -> None:
    """`is_valid` rejects non-contiguous weight, scale, bias, activation, routing and output views."""
    num_experts, hidden, inter, top_k, tokens = 8, 256, 128, 2, 4
    args, ref = _build(num_experts, hidden, inter, seed=9090)
    data, sf, _ = _rand_activation(tokens, hidden, 137.0, ref["gen"])
    sf_fp8 = sf.view(torch.float8_e4m3fn)
    ids, wts = _routing(tokens, num_experts, top_k, ref["gen"])
    s1, sg, s2 = _scalars(num_experts, 137.0, 1.0 / 32.0)
    bundle = replace(
        _make_weights(args, hidden, 137.0, s1, sg, s2),
        fc1_bias=torch.zeros((num_experts, 2 * inter), dtype=torch.float32, device=DEV),
        fc2_bias=torch.zeros((num_experts, hidden), dtype=torch.float32, device=DEV),
    )
    output_buf = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=DEV)

    for field in (
        "fc1_weight",
        "fc1_weight_scale",
        "fc2_weight",
        "fc2_weight_scale",
        "fc1_alpha",
        "fc1_scale_c",
        "fc2_alpha",
        "fc1_bias",
        "fc2_bias",
    ):
        value = getattr(bundle, field)
        assert isinstance(value, torch.Tensor)
        bad_bundle = replace(bundle, **{field: _strided_view(value)})
        with pytest.raises(AssertionError, match=f"{field} must be contiguous"):
            nvfp4_moe.is_valid(data, sf_fp8, bad_bundle, num_experts, 0, top_k, 0, 1, ids, wts)

    bad_qscale = replace(
        bundle, input_quant_scale=_strided_view(torch.ones(2, dtype=torch.float32, device=DEV))
    )
    with pytest.raises(AssertionError, match="input_quant_scale must be contiguous"):
        nvfp4_moe.is_valid(data, sf_fp8, bad_qscale, num_experts, 0, top_k, 0, 1, ids, wts)

    call_cases = (
        ("x_fp4", (_strided_view(data), sf_fp8, bundle, num_experts, 0, top_k, 0, 1, ids, wts), {}),
        ("x_sf", (data, _strided_view(sf_fp8), bundle, num_experts, 0, top_k, 0, 1, ids, wts), {}),
        (
            "topk_slot_ids",
            (data, sf_fp8, bundle, num_experts, 0, top_k, 0, 1, _strided_view(ids), wts),
            {},
        ),
        (
            "topk_weights",
            (data, sf_fp8, bundle, num_experts, 0, top_k, 0, 1, ids, _strided_view(wts)),
            {},
        ),
        (
            "output",
            (data, sf_fp8, bundle, num_experts, 0, top_k, 0, 1, ids, wts),
            {"output": _strided_view(output_buf)},
        ),
    )
    for name, call_args, call_kwargs in call_cases:
        with pytest.raises(AssertionError, match=f"{name} must be contiguous"):
            nvfp4_moe.is_valid(*call_args, **call_kwargs)


def test_nvfp4_moe_rejects_mismatched_bundle_shapes_and_dtypes() -> None:
    """`is_valid` checks `isinstance(weights, TrtllmGenNvfp4Weights)`, operand shapes/dtypes, and `weights.layout`."""
    from tensorrt_llm._torch.modeling_v2.weight_layout.moe.registry import build_moe_weight_layout
    from tensorrt_llm._torch.modeling_v2.weight_layout.moe.trtllm_gen import (
        build_trtllm_gen_nvfp4_launch_layout,
    )
    from tensorrt_llm._torch.utils import ActType_TrtllmGen

    num_experts, hidden, inter, top_k, tokens = 8, 256, 128, 2, 4
    args, ref = _build(num_experts, hidden, inter, seed=9191)
    data, sf, _ = _rand_activation(tokens, hidden, 137.0, ref["gen"])
    sf_fp8 = sf.view(torch.float8_e4m3fn)
    ids, wts = _routing(tokens, num_experts, top_k, ref["gen"])
    s1, sg, s2 = _scalars(num_experts, 137.0, 1.0 / 32.0)
    bundle = _make_weights(args, hidden, 137.0, s1, sg, s2)
    nvfp4_moe.is_valid(
        data,
        sf_fp8,
        replace(bundle, layout=build_trtllm_gen_nvfp4_launch_layout(hidden, inter)),
        num_experts,
        0,
        top_k,
        0,
        1,
        ids,
        wts,
    )

    with pytest.raises(AssertionError, match="weights must be TrtllmGenNvfp4Weights"):
        nvfp4_moe.is_valid(
            data,
            sf_fp8,
            cast(TrtllmGenNvfp4Weights, object()),
            num_experts,
            0,
            top_k,
            0,
            1,
            ids,
            wts,
        )

    # Gated weights passed with non-gated Relu2 act_type mismatch expected fc1_rows (128 vs 256).
    with pytest.raises(AssertionError, match="fc1_weight must be torch.uint8 with shape"):
        nvfp4_moe.is_valid(
            data, sf_fp8, bundle, num_experts, 0, top_k, ActType_TrtllmGen.Relu2.value, 1, ids, wts
        )

    bad_bundles = (
        (
            replace(bundle, fc1_weight_scale=bundle.fc1_weight_scale.view(torch.uint8)),
            "fc1_weight_scale must be torch.float8_e4m3fn",
        ),
        (
            replace(bundle, fc2_weight=bundle.fc2_weight[:, :-1].contiguous()),
            "fc2_weight must be torch.uint8 with shape",
        ),
        (
            replace(bundle, fc1_alpha=bundle.fc1_alpha.bfloat16()),
            "fc1_alpha must be torch.float32",
        ),
        (
            replace(bundle, fc1_scale_c=bundle.fc1_scale_c[:-1].contiguous()),
            "fc1_scale_c must be torch.float32 with shape",
        ),
        (
            replace(bundle, input_quant_scale=torch.ones(2, dtype=torch.float32, device=DEV)),
            "input_quant_scale must be a single-element float32 tensor",
        ),
        (
            replace(
                bundle, fc1_bias=torch.zeros((num_experts, inter), dtype=torch.float32, device=DEV)
            ),
            "fc1_bias must be torch.float32 with shape",
        ),
        (
            replace(
                bundle,
                fc2_bias=torch.zeros((num_experts, hidden), dtype=torch.bfloat16, device=DEV),
            ),
            "fc2_bias must be torch.float32",
        ),
        (
            replace(bundle, intermediate_size_per_partition=96),
            "128x4 block-scale swizzle tile",
        ),
        (
            replace(bundle, hidden_size=hidden + 256),
            "exceeds packed width",
        ),
        (
            replace(bundle, layout=object()),
            "weights.layout must be MoEWeightLayout",
        ),
        (
            replace(
                bundle,
                layout=build_moe_weight_layout(
                    "cutedsl_nvfp4", hidden_size=hidden, inter_part=inter
                ),
            ),
            "TRTLLM-Gen NVFP4 weight layout mismatch",
        ),
    )
    for bad, match in bad_bundles:
        with pytest.raises(AssertionError, match=match):
            nvfp4_moe.is_valid(data, sf_fp8, bad, num_experts, 0, top_k, 0, 1, ids, wts)
