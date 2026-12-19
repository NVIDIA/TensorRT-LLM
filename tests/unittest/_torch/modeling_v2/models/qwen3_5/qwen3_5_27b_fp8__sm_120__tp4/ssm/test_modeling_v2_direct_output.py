# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The verify and decode kernels write straight into the layer output rows, as the legacy build does.

The result must equal, bit for bit, what the kernel gives in its own buffer, and no other row may change.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.ssm.cached_replay import (  # noqa: E501
    cached_replay,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.ssm.gdn_decode import (  # noqa: E501
    gdn_decode,
)
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 120, reason="needs an sm_120 GPU"
)
DEV, SLOTS, HIST = "cuda", 8, 16
H, HV, K, V = 4, 12, 128, 128
SENTINEL = 7.0


def _rows(n_rows, prefix):
    """A layer output `[prefix + n_rows, HV, V]` and the rows after the prefix (the decode or verify rows)."""
    buf = torch.full((prefix + n_rows, HV, V), SENTINEL, dtype=torch.bfloat16, device=DEV)
    return buf, buf[prefix:]


def _replay_args(n, t, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)

    def rnd(*shape, dtype=torch.bfloat16, scale=1.0):
        return (torch.randn(*shape, generator=g, device=DEV) * scale).to(dtype)

    return dict(
        q=rnd(n, t, H, K),
        k=rnd(n, t, H, K),
        v=rnd(n, t, HV, V),
        g=-rnd(n, t, HV, dtype=torch.float32, scale=0.1).abs(),
        beta=torch.rand(n, t, HV, generator=g, device=DEV).to(torch.bfloat16),
        ssm_states=rnd(SLOTS, HV, V, K, dtype=torch.float32, scale=0.1),
        state_indices=torch.arange(n, dtype=torch.int32, device=DEV),
        old_u=rnd(SLOTS, 2, HIST, HV, V, scale=0.1),
        old_k=rnd(SLOTS, 2, HIST, H, K, scale=0.1),
        old_G=-rnd(SLOTS, 2, HV, HIST, dtype=torch.float32, scale=0.05).abs().cumsum(-1),
        cache_buf_idx=torch.randint(0, 2, (SLOTS,), generator=g, device=DEV, dtype=torch.int32),
        prev_num_accepted_tokens=torch.where(
            torch.arange(SLOTS, device=DEV) % 2 == 0,
            torch.full((SLOTS,), HIST, device=DEV),
            torch.full((SLOTS,), 5, device=DEV),
        ).to(torch.int32),
        history_size=HIST,
    )


def _clone(args):
    return {k: (x.clone() if isinstance(x, torch.Tensor) else x) for k, x in args.items()}


@pytest.mark.parametrize("prefix", [0, 3])
@pytest.mark.parametrize("n,t", [(1, 4), (4, 4), (8, 4), (2, 2)])
def test_replay_writes_into_the_output_rows_bitwise(n, t, prefix):
    base = _replay_args(n, t, seed=10 * n + t)
    kw = dict(replay_value_tile=32, use_qk_l2norm_in_kernel=True, launch_with_pdl=True)
    a = _clone(base)
    own = cached_replay(**a, **kw)  # the previous path: own buffer, then a copy into the rows
    buf_old, rows_old = _rows(n * t, prefix)
    rows_old.copy_(own.reshape(n * t, HV, V))
    b = _clone(base)
    buf_new, rows_new = _rows(n * t, prefix)
    got = cached_replay(**b, output=rows_new.view(n, t, HV, V), **kw)
    assert got.data_ptr() == rows_new.data_ptr()
    assert torch.equal(buf_old, buf_new)  # output rows bitwise, the other rows untouched
    for name in ("ssm_states", "old_u", "old_k", "old_G"):
        assert torch.equal(a[name], b[name]), name


@pytest.mark.parametrize("prefix", [0, 3])
@pytest.mark.parametrize("n", [1, 3, 8])
def test_decode_writes_into_the_output_rows_bitwise(n, prefix):
    g = torch.Generator(device=DEV).manual_seed(n)

    def rnd(*shape, dtype=torch.bfloat16, scale=1.0):
        return (torch.randn(*shape, generator=g, device=DEV) * scale).to(dtype)

    # q, k and v are column views of one packed row, as the model passes them
    packed = rnd(n, 2 * H * K + HV * V)
    q = packed[:, : H * K].reshape(n, 1, H, K)
    k = packed[:, H * K : 2 * H * K].reshape(n, 1, H, K)
    v = packed[:, 2 * H * K :].reshape(n, 1, HV, V)
    a, b = rnd(n, 1, HV), rnd(n, 1, HV)
    A_log, dt_bias = rnd(HV, dtype=torch.float32), rnd(HV, dtype=torch.float32, scale=0.5)
    pool = rnd(SLOTS, HV, V, K, dtype=torch.float32, scale=0.1)
    idx = torch.randperm(SLOTS, device=DEV)[:n].to(torch.int32)
    pool_old, pool_new = pool.clone(), pool.clone()
    own = gdn_decode(A_log, a, dt_bias, q, k, v, b, pool_old, idx)
    buf_old, rows_old = _rows(n, prefix)
    rows_old.copy_(own.reshape(n, HV, V))
    buf_new, rows_new = _rows(n, prefix)
    got = gdn_decode(A_log, a, dt_bias, q, k, v, b, pool_new, idx, output=rows_new)
    assert got.data_ptr() == rows_new.data_ptr()
    assert torch.equal(buf_old, buf_new)
    assert torch.equal(pool_old, pool_new)
