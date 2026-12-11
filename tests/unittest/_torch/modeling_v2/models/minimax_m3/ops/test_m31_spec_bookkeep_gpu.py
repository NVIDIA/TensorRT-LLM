# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ops/spec_bookkeep (``csrc/m31/specBookkeepSm107.cu``) on SM107: every op over all of its CELLS against its
``reference`` (integer arithmetic: exact)."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import spec_bookkeep as sb

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="the spec bookkeeping ops run on sm_107 (Rubin)",
)


def _need(flag: str):
    if not getattr(sb.build(), flag):
        pytest.skip(f"this build has no minimax_m31_{flag}")


@pytest.mark.parametrize("cell", sb.M31ForceVec.CELLS, ids=lambda c: c.why[:40])
def test_force_vec_cells(cell):
    _need("force_vec")
    s = cell.spec
    gen = torch.Generator().manual_seed(s["batch"])
    pool = torch.rand(1 << 12, generator=gen).cuda()
    counter = torch.tensor([s["counter"]], dtype=torch.int64, device="cuda")
    out = torch.full((s["batch"] + 3,), -7, dtype=torch.int32, device="cuda")
    args = (
        pool,
        counter,
        out,
        s["batch"],
        s["base"],
        s["max_total"],
        s["frac"],
        977,
        131,
        (1 << 12) - 1,
        True,
    )
    want_counter, want = sb.m31_force_vec.reference(*args)
    sb.m31_force_vec(*args)
    torch.cuda.synchronize()
    assert torch.equal(counter.cpu(), want_counter)
    assert torch.equal(out[: s["batch"]].cpu(), want)
    assert (out[s["batch"] :] == -7).all()


@pytest.mark.parametrize("cell", sb.M31CtxLenRefresh.CELLS, ids=lambda c: c.why[:40])
def test_ctx_len_refresh_cells(cell):
    _need("ctx_len_refresh")
    s = cell.spec
    n = s["n"]
    gen = torch.Generator().manual_seed(n)
    num_slots = 512
    if s["dup"]:
        slots = torch.randint(-11, 11, (n,), generator=gen)
        slots[0] = num_slots + 5  # out of range: skipped
        slots[1] = -num_slots - 1  # out of range: skipped
    else:
        slots = torch.randperm(num_slots, generator=gen)[:n]
    slots = slots.to(s["slots"])
    stored = torch.rand(num_slots, generator=gen) < 0.7
    nctx, tpr, max_ctx = 3, 7, 1 << 19
    pos = torch.randint(0, 1 << 20, (nctx + tpr * n + 1,), generator=gen).to(s["pos"])
    ctx = torch.randint(0, 1 << 20, (num_slots,), generator=gen, dtype=torch.int64)
    args = (ctx.cuda(), stored.cuda(), slots.cuda(), pos.cuda(), n, nctx, tpr, max_ctx, True)
    want = sb.m31_ctx_len_refresh.reference(*args)
    got = sb.m31_ctx_len_refresh(*args)
    torch.cuda.synchronize()
    assert torch.equal(got.cpu(), want)


@pytest.mark.parametrize("cell", sb.M31KvRewindApply.CELLS, ids=lambda c: c.why[:40])
def test_kv_rewind_apply_cells(cell):
    _need("kv_rewind_apply")
    s = cell.spec
    gen = torch.Generator(device="cuda").manual_seed(s["n"])
    kv = torch.randint(-5, 100000, (s["n"],), generator=gen, device="cuda").to(s["kv"])
    amount = torch.randint(-8, 3, (s["n"],), generator=gen, device="cuda").to(s["amount"])
    if s["n"] > 1:
        kv[0] = torch.iinfo(s["kv"]).min + 1
        amount[-1] = torch.iinfo(s["amount"]).max if s["amount"] == s["kv"] else 5
    want = sb.m31_kv_rewind_apply.reference(kv, amount, True)
    got = sb.m31_kv_rewind_apply(kv, amount, True)
    torch.cuda.synchronize()
    assert torch.equal(got, want)
