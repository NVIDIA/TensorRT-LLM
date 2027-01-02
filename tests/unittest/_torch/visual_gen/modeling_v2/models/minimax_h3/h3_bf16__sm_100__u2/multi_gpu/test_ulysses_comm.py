# SPDX-FileCopyrightText: Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from ..._multi_gpu_pool import run_sm100_ranks


def _check_u2_ulysses_qkv_all_to_all(rank: int, world_size: int) -> None:
    assert world_size == 2
    device = torch.device("cuda", rank)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.ops.ulysses_qkv import (
        ulysses_qkv_all_to_all,
    )

    group = dist.group.WORLD
    for cell in ulysses_qkv_all_to_all.CELLS:
        spec = cell.spec
        per_rank = []
        for src in range(2):
            gen = torch.Generator().manual_seed(10 + src)
            data = torch.randn(3, 1, 8, spec["heads"], spec["dim"], generator=gen)
            per_rank.append(data.to(device=device, dtype=spec["dtype"]).unbind(0))
        q, k, v = per_rank[rank]
        for hnd in (False, True):
            actual = ulysses_qkv_all_to_all(q, k, v, group, hnd)
            expected = ulysses_qkv_all_to_all.reference(per_rank, rank, hnd)
            for got, want in zip(actual, expected, strict=True):
                torch.testing.assert_close(got, want, rtol=0, atol=0)
    dist.barrier()


def _check_u2_ulysses_out_all_to_all(rank: int, world_size: int) -> None:
    assert world_size == 2
    device = torch.device("cuda", rank)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.ops.ulysses_qkv import (
        register_ulysses_group,
        ulysses_out_all_to_all,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.runtime_state import (
        U2RuntimeState,
        u2_runtime_state_context,
    )

    state = U2RuntimeState()
    try:
        with u2_runtime_state_context(state):
            group = dist.group.WORLD
            group_name = register_ulysses_group(group)
            for cell in ulysses_out_all_to_all.CELLS:
                spec = cell.spec
                mode = spec["mode"]
                per_rank_out = []
                for src in range(2):
                    gen = torch.Generator().manual_seed(20 + src)
                    t = torch.randn(1, 128, spec["heads"], spec["dim"], generator=gen).to(
                        device=device, dtype=spec["dtype"]
                    )
                    per_rank_out.append(t)
                out_in = per_rank_out[rank]
                assert ulysses_out_all_to_all.can_use(out=out_in, size=2, mode=mode) == (
                    mode == "ce_direct"
                )
                ulysses_out_all_to_all.is_valid(out_in, group, group_name, size=2, mode=mode)
                actual_out = ulysses_out_all_to_all(out_in, group, group_name, size=2, mode=mode)
                expected_out = ulysses_out_all_to_all.reference(per_rank_out, rank)
                torch.testing.assert_close(actual_out, expected_out, rtol=0, atol=0)
            torch.cuda.synchronize(device)
            dist.barrier()
    finally:
        state.cleanup()


@pytest.mark.no_xdist
def test_u2_ulysses_qkv_all_to_all() -> None:
    run_sm100_ranks(2, _check_u2_ulysses_qkv_all_to_all)


@pytest.mark.no_xdist
def test_u2_ulysses_out_all_to_all() -> None:
    run_sm100_ranks(2, _check_u2_ulysses_out_all_to_all)
