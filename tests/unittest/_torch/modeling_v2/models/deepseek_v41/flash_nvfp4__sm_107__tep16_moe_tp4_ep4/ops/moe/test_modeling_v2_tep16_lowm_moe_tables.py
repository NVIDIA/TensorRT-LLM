# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tep16 SM107 CuTe pair on routing tables (`ops/moe/lowm_moe_tables.py`) against the runner's tile-8 cubins."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # _v41_util
sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "moe"))  # _fp4_moe_test_utils
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))  # _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import validating  # noqa: E402

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_107__tep16_moe_tp4_ep4.ops.moe.lowm_moe_tables import (  # noqa: E402,E501
    lowm_lamport_buffer,
    nvfp4_lowm_moe_tables,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.dsv4_route_tables import (  # noqa: E402
    dsv4_route_tables,
    routing_table_max_ctas,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="sm_107 (VR200)",
)
H, TOPK, EXPERTS, INTER, RSF = 5120, 6, 384, 576, 2.5
# The qualified SM107 FC2 cubin (`decode_moe._SM107_FC2_CUBIN`): the pair is its rows bit for bit.
_K128_FC2 = (
    "bmm_Bfloat16_E2m1E2m1_Fp32_Ab16_Bb16_t128x8x256_s9_et128x8_m128x8x128"
    "_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a"
)


@pytest.fixture(scope="module")
def layer():
    from _fp4_moe_test_utils import _build

    args, _ = _build(EXPERTS, H, INTER, seed=21)
    g = torch.Generator(device=DEV).manual_seed(5)
    s2 = args["gemm2_weights_scale"]
    full = torch.randint(0x00, 0x7F, s2.shape, generator=g, device=DEV, dtype=torch.uint8).view(
        s2.dtype
    )
    return (
        args["gemm1_weights"],
        args["gemm1_weights_scale"],
        args["gemm2_weights"],
        {"rand": s2, "full_sf": full},
    )


def _call_inputs(layer, cell, kind, n=None):
    w1, s1, w2, s2s = layer
    s = cell.spec
    n = s["n"] if n is None else n
    gen = gen_for(cell)
    x = (torch.randn(n, H, generator=gen, device=DEV) * 2).bfloat16()
    logits = torch.randn(n, EXPERTS, generator=gen, device=DEV) * 3
    bias = torch.randn(EXPERTS, generator=gen, device=DEV) * 0.5
    g = (448.0 * 6.0 / x.float().abs().max()).reshape(1)
    xq, xsf = torch.ops.trtllm.fp4_quantize(x, g, 16, False, False)
    dyn = s["dynamic"]
    if dyn is None:  # the static window of EP rank 1 of 4
        first, count = 96, 96
        ops = (w1[first : first + count], s1[first : first + count], w2[first : first + count])
        s2 = s2s[kind][first : first + count]
    else:
        first, count = 0, EXPERTS
        ops, s2 = (w1, s1, w2), s2s[kind]
    held = ops[0].shape[0]
    ids, w, tables = dsv4_route_tables(logits, bias, TOPK, RSF, H, first, count, [8], dyn)
    o1 = torch.full((held,), float(1.0 / g) / 32.0, device=DEV)
    o1g = torch.full((held,), float(1.0 / g), device=DEV)
    o2 = torch.rand(held, generator=gen, device=DEV) * 1e-3 + 1e-4
    clamp = torch.full((held,), 3.0e4, device=DEV)
    max_ctas = routing_table_max_ctas(n, TOPK, EXPERTS, dyn)
    call = (xq, xsf.reshape(-1).view(torch.float8_e4m3fn), ops[0], ops[1], clamp, ops[2], s2, o1, o1g, o2, TOPK,
            tables, max_ctas)  # fmt: skip
    return call, ids, w, held


def _runner_rows(call, ids, w, held, tactic):
    """The C++ runner's unfinalized rows on the same tables with an explicit tactic."""
    xq, xsf, w1, s1, clamp, w2, s2, o1, o1g, o2, top_k, tables, max_ctas = call
    runner = torch.classes.trtllm.FP4BlockScaleMoERunner(0)
    run_args = (None, None, xq, xsf, w1, s1, None, None, None, clamp, w2, s2, None, o1, o1g, o2, held, top_k, 1, 1,
                INTER, 0, held, RSF, 2, False, tactic, w, ids, None)  # fmt: skip
    if max_ctas > 0:
        return runner.run_moe_bounded(*run_args, tables, [8], max_ctas)
    return runner.run_moe_routing_tables(*run_args, tables, [8])


def _k128_tactics(n, held):
    runner = torch.classes.trtllm.FP4BlockScaleMoERunner(0)
    tactics = [
        [int(t[0]), int(t[1])]
        for t in runner.get_valid_configs(TOPK, H, INTER, held, n)
        if int(t[0]) == 8 and runner.get_gemm2_kernel_name(int(t[0]), int(t[1])) == _K128_FC2
    ]
    assert tactics, "no tile-8 tactic of the qualified K128 FC2 cubin: nothing to compare with"
    return tactics


def _rows(out, tables, n):
    """The FC2 row of every (token, k) pick this rank's tables hold (None: another rank's pick), as int16."""
    perm = tables[0, 0, : n * TOPK].tolist()
    rows = out[0].view(torch.int16)
    return [None if p < 0 else rows[p].clone() for p in perm]


def _same(a, b):
    return all(
        (x is None) == (y is None) and (x is None or torch.equal(x, y)) for x, y in zip(a, b)
    )


def _lamport_kw(cell, held):
    """A Lamport cell's FC2 buffer (every word 0xFFFFFFFF) and the SMs its FC2 leaves free; {} for the other cells."""
    if not cell.spec.get("lamport"):
        return {}
    return dict(
        lamport_out=lowm_lamport_buffer(TOPK, held, H, DEV), fc2_reserve_sms=cell.spec["reserve"]
    )


def _untouched_but_named(buf, tables, n):
    """Whether every word of `buf` outside the rows the picks name is still 0xFFFFFFFF."""
    perm = tables[0, 0, : n * TOPK]
    named = torch.zeros(buf.shape[0], dtype=torch.bool, device=buf.device)
    named[perm[perm >= 0].long()] = True
    return bool((buf.view(torch.int16)[~named] == -1).all())


@pytest.mark.parametrize("kind", ["rand", "full_sf"])
@pytest.mark.parametrize(
    "cell", nvfp4_lowm_moe_tables.CELLS, ids=[c.why[:40] for c in nvfp4_lowm_moe_tables.CELLS]
)
def test_cells_every_k128_tactic(cell, kind, layer):
    """The op's `reference` is this test's runner (the op says so): `validating` drives `is_valid` on every cell."""
    call, ids, w, held = _call_inputs(layer, cell, kind)
    n = call[0].shape[0]
    kw = _lamport_kw(cell, held)
    with validating(nvfp4_lowm_moe_tables):
        out = nvfp4_lowm_moe_tables(*call, **kw)
    got = _rows(out, call[11], n)
    if kw:
        assert out[0].data_ptr() == kw["lamport_out"].data_ptr()
        assert _untouched_but_named(kw["lamport_out"], call[11], n)
    assert any(r is not None for r in got) or cell.spec["dynamic"] is not None
    for tactic in _k128_tactics(n, held):
        ref = _rows(_runner_rows(call, ids, w, held, tactic), call[11], n)
        assert _same(got, ref), f"tactic {tactic}: FC2 rows differ from the runner's cubins"
