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
"""GPU test for the ``trtllm_gen_mxfp4_moe`` catalog entry."""

from __future__ import annotations

import math
import zlib
from collections.abc import Iterator
from dataclasses import replace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.catalog.moe.mxe4m3_mxe2m1_block_scale_moe_runner import (
    ACT_TYPE_SWIGLU,
    ROUTING_METHOD_RENORMALIZE,
    glu_vectors,
)
from tensorrt_llm._torch.modeling_v2.catalog.moe.trtllm_gen_mxfp4_moe import TrtllmGenMxfp4MoeOp
from tensorrt_llm._torch.modeling_v2.catalog.moe.trtllm_gen_mxfp4_moe import (
    trtllm_gen_mxfp4_moe as moe,
)
from tensorrt_llm._torch.modeling_v2.catalog.weight_layout.moe.registry import (
    build_moe_weight_layout,
)
from tensorrt_llm._torch.modeling_v2.catalog.weight_layout.moe.spec import (
    prepare_logical_fc1,
    prepare_logical_fc2,
)
from tensorrt_llm._torch.modeling_v2.catalog.weight_layout.moe.trtllm_gen import (
    build_trtllm_gen_mxfp4_launch_layout,
)
from tensorrt_llm._torch.moe.core.trtllm_gen.mxfp4 import (
    TrtllmGenMxfp4Weights,
    pack_trtllm_gen_mxfp4_fc1_bias,
    pack_trtllm_gen_mxfp4_fc1_scale,
    pack_trtllm_gen_mxfp4_fc1_weight,
    pack_trtllm_gen_mxfp4_fc2_bias,
    pack_trtllm_gen_mxfp4_fc2_scale,
    pack_trtllm_gen_mxfp4_fc2_weight,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _cells import certified_cells  # noqa: E402
from _precision import true_fp32_matmul  # noqa: E402
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "trtllm_gen_mxfp4_moe requires a CUDA device"
_major, _minor = torch.cuda.get_device_capability()
pytestmark = pytest.mark.skipif(
    f"sm_{_major}{_minor}" not in {arch.value for arch in moe.ARCHS},
    reason="requires an architecture certified by trtllm_gen_mxfp4_moe",
)

DEV = "cuda"
SV = 32
E4M3_MAX = 448.0
WEIGHT_ALIGN = 128
HIDDEN_ALIGN = 512

_E2M1 = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
    device=DEV,
)


def _pad_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def _compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    assert out.dtype == ref.dtype == torch.bfloat16, (out.dtype, ref.dtype)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    ulp = 2.0**-8
    row = ref.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-9)
    torch.testing.assert_close(out.float() / row, ref.float() / row, rtol=0.0, atol=8 * ulp)
    rel_rms = (
        (out.float() - ref.float()).pow(2).mean().sqrt()
        / ref.float().pow(2).mean().sqrt().clamp_min(1e-9)
    ).item() / ulp
    assert rel_rms <= 4.0, f"relative RMS {rel_rms:.2f} ulp > 4 ulp"


def _exp_base(k: int) -> int:
    return 127 + round(0.5 * math.log2(0.01057 / k))


def _rand_mxfp4(e: int, n: int, k: int, gen: torch.Generator):
    base = _exp_base(k)
    codes = torch.randint(0, 16, (e, n, k), dtype=torch.uint8, device=DEV, generator=gen)
    exps = torch.randint(
        base, base + 6, (e, n, k // SV), dtype=torch.uint8, device=DEV, generator=gen
    )
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()
    return packed, exps, codes


def _rand_mxfp8(rows: int, valid_k: int, padded_k: int, gen: torch.Generator):
    data = torch.zeros(rows, padded_k, dtype=torch.float32, device=DEV)
    data[:, :valid_k] = torch.randn(rows, valid_k, device=DEV, generator=gen)
    data = data.to(torch.float8_e4m3fn)
    sf = torch.zeros(rows, padded_k // SV, dtype=torch.uint8, device=DEV)
    sf[:, : valid_k // SV] = torch.randint(
        125, 128, (rows, valid_k // SV), dtype=torch.uint8, device=DEV, generator=gen
    )
    x = data.float() * torch.exp2(sf.float() - 127.0).repeat_interleave(SV, dim=1)
    return data, sf.reshape(-1).contiguous(), x[:, :valid_k].contiguous()


def _build_bundle(
    num_experts: int,
    hidden: int,
    inter: int,
    seed: int,
    *,
    i_pad: int | None = None,
    attach_layout: bool = True,
) -> tuple[TrtllmGenMxfp4Weights, dict]:
    gen = torch.Generator(device=DEV).manual_seed(seed)
    i_pad = _pad_up(inter, WEIGHT_ALIGN) if i_pad is None else i_pad
    h1_pad = _pad_up(hidden, HIDDEN_ALIGN)

    up_p, up_s, up_c = _rand_mxfp4(num_experts, inter, hidden, gen)
    gt_p, gt_s, gt_c = _rand_mxfp4(num_experts, inter, hidden, gen)
    dn_p, dn_s, dn_c = _rand_mxfp4(num_experts, hidden, inter, gen)
    up_b = torch.randn(num_experts, inter, device=DEV, generator=gen)
    gt_b = torch.randn(num_experts, inter, device=DEV, generator=gen)
    dn_b = torch.randn(num_experts, hidden, device=DEV, generator=gen) * 0.05

    load_layout = build_moe_weight_layout(
        "trtllm_gen_mxfp4",
        hidden_size=hidden,
        inter_part=i_pad,
        num_experts=num_experts,
        with_bias=True,
    )
    align = load_layout.alignments
    fc1_w = pack_trtllm_gen_mxfp4_fc1_weight(
        prepare_logical_fc1(
            up_p, gt_p, half_order="up_gate", row_align=i_pad, col_align=align.fc1_k // 2
        )
    )
    fc1_s = pack_trtllm_gen_mxfp4_fc1_scale(
        prepare_logical_fc1(
            up_s, gt_s, half_order="up_gate", row_align=i_pad, col_align=align.fc1_k // SV
        )
    )
    fc1_b = pack_trtllm_gen_mxfp4_fc1_bias(
        prepare_logical_fc1(
            up_b.unsqueeze(-1), gt_b.unsqueeze(-1), half_order="up_gate", row_align=i_pad
        ).squeeze(-1)
    )
    fc2_w = pack_trtllm_gen_mxfp4_fc2_weight(
        prepare_logical_fc2(dn_p, row_align=align.fc2_n, col_align=i_pad // 2)
    )
    fc2_s = pack_trtllm_gen_mxfp4_fc2_scale(
        prepare_logical_fc2(dn_s, row_align=align.fc2_n, col_align=i_pad // SV)
    )
    pad_dn_b = (-dn_b.shape[-1]) % align.fc2_n
    dn_b_pad = torch.nn.functional.pad(dn_b, (0, pad_dn_b)) if pad_dn_b else dn_b
    fc2_b = pack_trtllm_gen_mxfp4_fc2_bias(dn_b_pad)

    alpha, beta, limit = glu_vectors(num_experts, 7.0, torch.device(DEV))
    launch_layout = build_trtllm_gen_mxfp4_launch_layout(hidden, i_pad)
    weights = TrtllmGenMxfp4Weights(
        fc1_weight=fc1_w,
        fc1_weight_scale=fc1_s,
        fc2_weight=fc2_w,
        fc2_weight_scale=fc2_s,
        fc1_bias=fc1_b,
        fc2_bias=fc2_b,
        fc1_alpha=alpha,
        fc1_beta=beta,
        fc1_clamp_limit=limit,
        hidden_size=hidden,
        intermediate_size_per_partition=i_pad,
        valid_intermediate_size_per_partition=inter,
        layout=launch_layout if attach_layout else None,
    )
    ref = dict(
        up=(up_c, up_s, up_b),
        gate=(gt_c, gt_s, gt_b),
        down=(dn_c, dn_s, dn_b),
        alpha=alpha,
        beta=beta,
        limit=limit,
        h1_pad=h1_pad,
    )
    return weights, ref


_GPT_OSS = None


def _gpt_oss() -> tuple[TrtllmGenMxfp4Weights, dict]:
    global _GPT_OSS
    if _GPT_OSS is None:
        _GPT_OSS = _build_bundle(128, 2880, 2880, seed=128)
    return _GPT_OSS


@pytest.fixture(scope="module", autouse=True)
def _release() -> Iterator[None]:
    global _GPT_OSS
    try:
        yield
    finally:
        _GPT_OSS = None


def _slice_bundle(weights: TrtllmGenMxfp4Weights, ref: dict, off: int, n: int):
    sliced_w = TrtllmGenMxfp4Weights(
        fc1_weight=weights.fc1_weight[off : off + n].contiguous(),
        fc1_weight_scale=weights.fc1_weight_scale[off : off + n].contiguous(),
        fc2_weight=weights.fc2_weight[off : off + n].contiguous(),
        fc2_weight_scale=weights.fc2_weight_scale[off : off + n].contiguous(),
        fc1_bias=weights.fc1_bias[off : off + n].contiguous(),
        fc2_bias=weights.fc2_bias[off : off + n].contiguous(),
        fc1_alpha=weights.fc1_alpha[off : off + n].contiguous(),
        fc1_beta=weights.fc1_beta[off : off + n].contiguous(),
        fc1_clamp_limit=weights.fc1_clamp_limit[off : off + n].contiguous(),
        hidden_size=weights.hidden_size,
        intermediate_size_per_partition=weights.intermediate_size_per_partition,
        valid_intermediate_size_per_partition=weights.valid_intermediate_size_per_partition,
        layout=weights.layout,
    )
    sliced_ref = dict(
        ref,
        alpha=ref["alpha"][off : off + n],
        beta=ref["beta"][off : off + n],
        limit=ref["limit"][off : off + n],
    )
    for k in ("up", "gate", "down"):
        sliced_ref[k] = tuple(t[off : off + n] for t in ref[k])
    return sliced_w, sliced_ref


TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "gpt_oss/gpt_oss_120b__sm_10x__default": (
        Cell(
            why="gpt-oss default tp1 prefill decode-to-chunked size through bound TrtllmGenMxfp4Weights",
            spec=dict(
                tokens=64,
                routed_by_kernel=True,
                local_expert_offset=0,
                local_num_experts=128,
                **TrtllmGenMxfp4MoeOp.GPT_OSS,
            ),
        ),
        Cell(
            why="gpt-oss default tp4 rank 3: 576 valid intermediate padded to 768",
            spec=dict(
                tokens=16,
                routed_by_kernel=True,
                local_expert_offset=0,
                local_num_experts=128,
                intermediate=576,
                intermediate_pad=768,
                hidden=2880,
                num_experts=128,
                top_k=4,
            ),
        ),
    )
}

CELLS = certified_cells(moe, TARGET_CELLS)


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell: Cell) -> None:
    spec = cell.spec
    if spec["intermediate"] == 2880 and "intermediate_pad" not in spec:
        weights, ref = _gpt_oss()
    else:
        weights, ref = _build_bundle(
            spec["num_experts"],
            spec["hidden"],
            spec["intermediate"],
            seed=201,
            i_pad=spec.get("intermediate_pad"),
        )
    off, n = spec["local_expert_offset"], spec["local_num_experts"]
    if n != spec["num_experts"]:
        weights, ref = _slice_bundle(weights, ref, off, n)

    num_experts, hidden, top_k = spec["num_experts"], spec["hidden"], spec["top_k"]
    gen = torch.Generator(device=DEV).manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    data, sf, xv = _rand_mxfp8(spec["tokens"], hidden, ref["h1_pad"], gen)

    if spec["routed_by_kernel"]:
        logits = torch.randn(
            spec["tokens"], num_experts, dtype=torch.bfloat16, device=DEV, generator=gen
        )
        top_v, top_i = torch.topk(logits.float(), top_k, dim=-1)
        ids, wts = top_i.to(torch.int32), torch.softmax(top_v, dim=-1)
        route_kw = dict(routing_logits=logits)
    else:
        scores = torch.rand(spec["tokens"], num_experts, device=DEV, generator=gen)
        ids = scores.topk(top_k, dim=-1).indices.to(torch.int32)
        wts = torch.softmax(
            torch.randn(spec["tokens"], top_k, device=DEV, generator=gen), dim=-1
        ).to(torch.bfloat16)
        route_kw = dict(topk_ids=ids, topk_weights=wts)

    with true_fp32_matmul():
        entry_ref = moe.reference(
            xv,
            ids,
            wts,
            ref["up"],
            ref["gate"],
            ref["down"],
            alpha=ref["alpha"],
            beta=ref["beta"],
            clamp_limit=ref["limit"],
            local_expert_offset=off,
            local_num_experts=n,
            act_type=ACT_TYPE_SWIGLU,
        )

    with validating(moe):
        out = moe(
            data,
            sf,
            weights,
            num_experts,
            off,
            top_k,
            ACT_TYPE_SWIGLU,
            ROUTING_METHOD_RENORMALIZE,
            **route_kw,
        )
    _compare(out, entry_ref.to(torch.bfloat16))


def test_is_valid_checks_weight_layout_and_optional_none(certifying) -> None:  # noqa: F811
    weights, ref = _build_bundle(4, 512, 256, seed=77)
    gen = torch.Generator(device=DEV).manual_seed(78)
    data, sf, xv = _rand_mxfp8(8, 512, ref["h1_pad"], gen)
    logits = torch.randn(8, 4, dtype=torch.bfloat16, device=DEV, generator=gen)
    top_v, top_i = torch.topk(logits.float(), 2, dim=-1)
    ids, wts = top_i.to(torch.int32), torch.softmax(top_v, dim=-1)

    certifying(moe)
    with true_fp32_matmul():
        ref_out = moe.reference(
            xv,
            ids,
            wts,
            ref["up"],
            ref["gate"],
            ref["down"],
            alpha=ref["alpha"],
            beta=ref["beta"],
            clamp_limit=ref["limit"],
        )

    # 1. Bound layout matches: passes validating(moe).
    out_with_layout = moe(
        data,
        sf,
        weights,
        4,
        0,
        2,
        ACT_TYPE_SWIGLU,
        ROUTING_METHOD_RENORMALIZE,
        routing_logits=logits,
    )
    _compare(out_with_layout, ref_out.to(torch.bfloat16))

    # 2. Compatible fallback when weights.layout is None: still validates shapes and runs cleanly.
    out_without_layout = moe(
        data,
        sf,
        replace(weights, layout=None),
        4,
        0,
        2,
        ACT_TYPE_SWIGLU,
        ROUTING_METHOD_RENORMALIZE,
        routing_logits=logits,
    )
    assert torch.equal(out_with_layout, out_without_layout)

    # 3. Wrong layout attached on weights is rejected loudly with diff summary.
    wrong_layout = build_trtllm_gen_mxfp4_launch_layout(512, 128)
    with pytest.raises(AssertionError, match="weight layout mismatch"):
        moe(
            data,
            sf,
            replace(weights, layout=wrong_layout),
            4,
            0,
            2,
            ACT_TYPE_SWIGLU,
            ROUTING_METHOD_RENORMALIZE,
            routing_logits=logits,
        )

    # 4. Strided activation tensor is rejected by is_valid.
    fat = torch.zeros(8, 520, dtype=torch.float8_e4m3fn, device=DEV)
    fat[:, :512] = data
    with pytest.raises(AssertionError, match="contiguous"):
        moe(
            fat[:, :512],
            sf,
            weights,
            4,
            0,
            2,
            ACT_TYPE_SWIGLU,
            ROUTING_METHOD_RENORMALIZE,
            routing_logits=logits,
        )
