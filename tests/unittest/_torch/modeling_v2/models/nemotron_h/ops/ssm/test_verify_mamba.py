# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MTP verification with separate state, replay and intermediate slots."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.verify_mamba import verify_mamba
from tensorrt_llm._torch.modules.mamba.replay_metadata import (
    REPLAY_WORK_ITEM_WIDTH,
    build_replay_work_items,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="Ultra SM100",
)


@pytest.mark.parametrize("cell", verify_mamba.CELLS, ids=lambda c: c.why)
def test_verify_candidate_windows(cell, certifying):  # noqa: F811
    certifying(verify_mamba)
    heads, width = cell.spec["heads"], cell.spec["width"]
    replay = cell.spec["replay"]
    groups, size, st = heads // 32, 64, 128
    conv = heads * size + 2 * groups * st
    gen = torch.Generator(device="cuda").manual_seed(345)

    def rand(*shape, dtype=torch.bfloat16):
        return (0.1 * torch.randn(shape, device="cuda", generator=gen)).to(dtype)

    def ids(values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    dims = SimpleNamespace(
        heads_r=heads,
        head_dim_ssm=size,
        groups_r=groups,
        ssm_state=st,
        conv_r=conv,
        d_inner_r=heads * size,
        gn_r=groups * st,
    )
    a = -torch.linspace(0.25, 1.25, heads, device="cuda")
    d = torch.ones_like(a)
    bias = torch.full_like(a, -2.0)
    layer = SimpleNamespace(
        conv_w=rand(conv, 4),
        conv_b=rand(conv),
        A=a,
        D=d,
        dt_bias=bias,
        A_hd=a[:, None, None].expand(heads, size, st),
        D_hd=d[:, None].expand(heads, size),
        dt_bias_hd=bias[:, None].expand(heads, size),
    )
    pool = rand(2, heads, size, st, dtype=torch.float16)
    before = pool.clone()
    cache = SimpleNamespace(
        intermediate_conv_window=torch.zeros(
            2, width, conv, 3, dtype=torch.bfloat16, device="cuda"
        ),
        intermediate_ssm=None if replay else pool.new_zeros(2, width, heads, size, st),
    )
    slots = ids([1])
    mm = SimpleNamespace()
    if replay:
        history = 16
        cache.prev_num_accepted_tokens = ids([1, 0])
        cache.cache_buf_idx = ids([1, 0])
        cache.old_x = rand(2, 2, history, heads, size)
        cache.old_B = rand(2, 2, history, groups, st)
        cache.old_dt = torch.full((2, 2, heads, history), 0.125, device="cuda")
        cache.old_dA_cumsum = (a[:, None] * cache.old_dt).cumsum(dim=-1)
        mm.replay_n_writes = ids([0])
        # The first sequence is context. Work items only pack generation rows.
        mm.replay_state_indices = ids([-1, 0])
        mm.replay_work_items = torch.empty(
            1, REPLAY_WORK_ITEM_WIDTH, device="cuda", dtype=torch.int32
        )
        meta = SimpleNamespace(
            prev_num_accepted_tokens=cache.prev_num_accepted_tokens,
            cache_buf_idx=cache.cache_buf_idx,
            replay_step_width=width,
            replay_history_size=history,
        )
        build_replay_work_items(
            meta, slots, mm.replay_state_indices[1:], mm.replay_work_items, mm.replay_n_writes
        )
    bound = SimpleNamespace(
        verify_states=[cache],
        conv=[rand(2, 3, conv).transpose(1, 2)],
        ssm=[pool],
        philox_rounds=5,
        cm=SimpleNamespace(intermediate_state_indices=ids([0])),
    )
    md = SimpleNamespace(num_contexts=int(replay), mamba_metadata=mm)
    seed = torch.tensor([44], device="cuda", dtype=torch.int64) if heads == 256 else None
    out = torch.empty(width, heads * size, device="cuda", dtype=torch.bfloat16)
    args = (rand(width, conv), rand(width, heads), layer, bound, 0, slots, md, out, dims, seed)
    expected, windows, states = verify_mamba.reference(*args)
    verify_mamba(*args)
    # The alternate SiLU and exponential round at different points near zero.
    torch.testing.assert_close(out, expected, atol=0.001, rtol=0.02)
    torch.testing.assert_close(cache.intermediate_conv_window[:1], windows, atol=0, rtol=0)
    # This replay window has room to append. No verify branch may commit a
    # candidate directly into the live recurrent state.
    torch.testing.assert_close(pool, before, atol=0, rtol=0)
    if replay:
        expected_dt = torch.nn.functional.softplus(args[1].float() + bias)
        torch.testing.assert_close(cache.old_dt[0, 1, :, 1 : 1 + width], expected_dt.T)
    else:
        torch.testing.assert_close(
            cache.intermediate_ssm[:1].float(), states, atol=2e-5, rtol=0.003
        )

    # The reference must never turn a padding sentinel into the final pool row.
    bound.conv[0][-1].fill_(float("nan"))
    pool[-1].fill_(float("nan"))
    if replay:
        mm.replay_state_indices[-1] = -1
        cache.cache_buf_idx[-1] = -1
    slots.fill_(-1)
    for result in verify_mamba.reference(*args):
        assert torch.count_nonzero(result) == 0
