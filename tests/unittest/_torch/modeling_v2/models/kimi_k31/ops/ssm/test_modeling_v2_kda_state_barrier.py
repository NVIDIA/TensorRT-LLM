# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify the TMEM commit and normalization see the same rows on changed-input CUDA graphs."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_mtp_verify import kda_mtp_verify

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)


@pytest.mark.parametrize("batch", [20, 24, 30, 32])
@pytest.mark.parametrize(
    "weight_dtype,stream_state",
    [(torch.bfloat16, True), (torch.float32, True), (torch.float32, False)],
)
def test_pipelined_store_publishes_each_output_row(batch, weight_dtype, stream_state):
    heads, dim, drafts = 96, 128, 5
    rows = batch * (drafts + 1)
    width = heads * dim
    generator = torch.Generator(device="cuda").manual_seed(1931 + batch)

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, device="cuda", dtype=dtype, generator=generator)

    q, k, v, gate = rand(1, rows, 4 * width).split(width, dim=-1)
    args = dict(
        x_q=q.view(1, rows, heads, dim),
        x_k=k.view(1, rows, heads, dim),
        x_v=v.view(1, rows, heads, dim),
        onorm_g=gate.view(1, rows, heads, dim),
        w_q=rand(width, 4, dtype=weight_dtype),
        w_k=rand(width, 4, dtype=weight_dtype),
        w_v=rand(width, 4, dtype=weight_dtype),
        A_log=rand(heads, dtype=torch.float32),
        dt_bias=rand(width, dtype=torch.float32),
        g=rand(1, rows, heads, dim),
        beta=rand(1, rows, heads),
        ssm_state_indices=torch.arange(batch, dtype=torch.int32, device="cuda"),
        num_spec=drafts,
        num_accepted_tokens=torch.arange(batch + 1, dtype=torch.int32, device="cuda") % 6,
        lower_bound=-5.0,
        scale=dim**-0.5,
        onorm_weight=rand(dim),
        onorm_eps=1e-5,
        use_pdl=True,
    )
    state = dict(
        recurrent_state=rand(batch + 1, heads, dim, dim, dtype=torch.float32),
        k_cache=rand(batch + 1, drafts, width),
        v_cache=rand(batch + 1, drafts, width),
        g_cache=-rand(batch + 1, drafts, width, dtype=torch.float32).abs(),
        beta_cache=rand(batch + 1, drafts, heads),
    )
    for name in ("cs_q", "cs_k", "cs_v"):
        state[name] = rand(batch + 1, drafts + 3, width).transpose(1, 2)
    reference = {name: value.clone() for name, value in state.items()}

    def run():
        first = kda_mtp_verify(
            **args,
            **state,
            state_evict_last=True,
            wide_k5=stream_state,
            stream_wide_state=stream_state,
        )
        second = kda_mtp_verify(**args, **reference, state_evict_last=False, wide_k5=False)
        return first, second

    def compare(a, b):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
        for name in state:
            dtype = torch.int32 if state[name].dtype == torch.float32 else torch.int16
            assert torch.equal(
                state[name].contiguous().view(dtype), reference[name].contiguous().view(dtype)
            ), name

    compare(*run())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        first, second = run()
    for increment in (1, 2):
        args["w_v"].neg_()
        args["num_accepted_tokens"].add_(increment).remainder_(6)
        slots = args["ssm_state_indices"]
        slots.copy_((slots + increment) % (batch + 1))
        args["onorm_g"].neg_()
        graph.replay()
        compare(first, second)
