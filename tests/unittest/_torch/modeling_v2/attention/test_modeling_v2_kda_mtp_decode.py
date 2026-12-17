# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the kda_mtp_decode catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.attention.kda_mtp_decode import kda_mtp_decode as op

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import ULP, assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "kda_mtp_decode requires a CUDA device"

_D = 128
_W = 4


def _make_inputs(spec: dict, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    b, h, num_spec, state_dtype = (
        spec["batch"],
        spec["heads"],
        spec["num_spec"],
        spec["state_dtype"],
    )
    pool = b + 4
    steps = 1 + num_spec
    t_tot = b * steps
    dim = h * _D

    x_q = (torch.randn((1, t_tot, h, _D), generator=g, device="cuda") * 0.5).bfloat16()
    x_k = (torch.randn((1, t_tot, h, _D), generator=g, device="cuda") * 0.5).bfloat16()
    x_v = (torch.randn((1, t_tot, h, _D), generator=g, device="cuda") * 0.5).bfloat16()
    w_q = (torch.randn((dim, _W), generator=g, device="cuda") * 0.5).float()
    w_k = (torch.randn((dim, _W), generator=g, device="cuda") * 0.5).float()
    w_v = (torch.randn((dim, _W), generator=g, device="cuda") * 0.5).float()

    cs_cols = 3 + num_spec
    cs_q = (
        (torch.randn((pool, cs_cols, dim), generator=g, device="cuda") * 0.5)
        .bfloat16()
        .transpose(1, 2)
    )
    cs_k = (
        (torch.randn((pool, cs_cols, dim), generator=g, device="cuda") * 0.5)
        .bfloat16()
        .transpose(1, 2)
    )
    cs_v = (
        (torch.randn((pool, cs_cols, dim), generator=g, device="cuda") * 0.5)
        .bfloat16()
        .transpose(1, 2)
    )

    gate = (torch.randn((1, t_tot, h, _D), generator=g, device="cuda") * 0.5).bfloat16()
    beta = (torch.randn((1, t_tot, h), generator=g, device="cuda") * 0.5).bfloat16()
    A_log = torch.randn((h,), generator=g, device="cuda") * 0.2
    dt_bias = torch.randn((h * _D,), generator=g, device="cuda") * 0.1
    state = (torch.randn((pool, h, _D, _D), generator=g, device="cuda") * 0.1).to(state_dtype)

    k_raw = torch.randn((pool, max(1, num_spec), h, _D), generator=g, device="cuda")
    k_cache = (
        (k_raw / k_raw.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        .reshape(pool, max(1, num_spec), dim)
        .bfloat16()
    )
    g_cache = (-torch.rand((pool, max(1, num_spec), dim), generator=g, device="cuda") * 2.0).float()
    v_cache = (
        torch.randn((pool, max(1, num_spec), dim), generator=g, device="cuda") * 0.5
    ).bfloat16()
    beta_cache = torch.rand((pool, max(1, num_spec), h), generator=g, device="cuda").bfloat16()

    slots = torch.arange(b, dtype=torch.int32, device="cuda")
    accepted = torch.zeros((pool,), dtype=torch.int32, device="cuda")
    accepted[:b] = torch.tensor(spec["pending"], dtype=torch.int32, device="cuda")
    onorm_g = (torch.randn((1, t_tot, h, _D), generator=g, device="cuda") * 0.5).bfloat16()
    onorm_w = (1.0 + 0.1 * torch.randn((_D,), generator=g, device="cuda")).bfloat16()
    return (
        x_q,
        x_k,
        x_v,
        w_q,
        w_k,
        w_v,
        cs_q,
        cs_k,
        cs_v,
        gate,
        beta,
        A_log,
        dt_bias,
        state,
        k_cache,
        g_cache,
        v_cache,
        beta_cache,
        slots,
        accepted,
        num_spec,
        -5.0,
        _D**-0.5,
        onorm_g,
        onorm_w,
        1e-5,
    )


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args = _make_inputs(cell.spec, zlib.crc32(cell.why.encode()) % 2**31)
    ref_out, ref_state, *ref_rest = op.reference(*args)
    out = op(*args)
    state = args[13]
    assert out.shape == ref_out.shape and out.dtype == torch.bfloat16
    assert_within_ulp(
        out.reshape(-1, _D),
        ref_out.reshape(-1, _D),
        element_ulp=8.0,
        rms_ulp=4.0,
        ulp=ULP[torch.bfloat16],
    )
    torch.testing.assert_close(state.float(), ref_state.float(), rtol=2e-2, atol=2e-2)
    for got_c, ref_c in zip((*args[6:9], *args[14:18]), ref_rest):
        torch.testing.assert_close(got_c.float(), ref_c.float(), rtol=2e-2, atol=2e-2)


def test_guards_refuse_duplicate_slots_and_bad_accepted_count() -> None:
    args_dup = list(_make_inputs(op.CELLS[1].spec, 24))
    args_dup[18][1] = args_dup[18][0]
    with pytest.raises(AssertionError, match="unique slots"):
        with validating(op):
            op(*args_dup)
    args_bad_cnt = list(_make_inputs(op.CELLS[0].spec, 25))
    args_bad_cnt[19][0] = 99
    with pytest.raises(AssertionError, match="num_accepted_tokens"):
        with validating(op):
            op(*args_bad_cnt)
