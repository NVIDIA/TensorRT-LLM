# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tensorrt_llm._utils import get_sm_version


def _is_sm100_multi_gpu(world_size: int) -> bool:
    return (
        torch.cuda.is_available()
        and torch.cuda.device_count() >= world_size
        and get_sm_version() == 100
    )


def _check_u2_multi_gpu_ops(rank: int, init_method: str) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.kernels import (
        qkv_qk_rope_cute as qkv_kernel,
    )

    HALF_HEADS, HEAD_DIM = qkv_kernel.HALF_HEADS, qkv_kernel.HEAD_DIM
    K_DIM, N_QKV, ROT = qkv_kernel.K_DIM, qkv_kernel.N_QKV, qkv_kernel.ROT
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.ops.qkv_qk_rope import (
        h3_qkv_qk_norm_rope_u2_ce,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.ops.ulysses_qkv import (
        register_ulysses_group,
        ulysses_out_all_to_all,
        ulysses_qkv_all_to_all,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.runtime_state import (
        U2RuntimeState,
        u2_runtime_state_context,
    )

    dist.init_process_group(
        "nccl", rank=rank, world_size=2, init_method=init_method, timeout=timedelta(seconds=120)
    )
    state = U2RuntimeState()
    try:
        with u2_runtime_state_context(state):
            group = dist.group.WORLD
            group_name = register_ulysses_group(group)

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

            gen_w = torch.Generator().manual_seed(30)
            weight = (torch.randn(N_QKV, K_DIM, generator=gen_w) * 0.02).to(
                device=device, dtype=torch.bfloat16
            )
            norm_q = (torch.randn(HEAD_DIM, generator=gen_w) * 0.5 + 1.0).to(
                device=device, dtype=torch.bfloat16
            )
            norm_k = (torch.randn(HEAD_DIM, generator=gen_w) * 0.5 + 1.0).to(
                device=device, dtype=torch.bfloat16
            )
            for cell in h3_qkv_qk_norm_rope_u2_ce.CELLS:
                tokens = cell.spec["tokens"]
                per_rank_inputs = []
                for src in range(2):
                    gen_i = torch.Generator().manual_seed(40 + src)
                    x_r = (torch.randn(tokens, K_DIM, generator=gen_i) * 0.2).to(
                        device=device, dtype=torch.bfloat16
                    )
                    angles = torch.randn(tokens, ROT, generator=gen_i).to(
                        device=device, dtype=torch.float32
                    )
                    per_rank_inputs.append((x_r, angles.cos(), angles.sin()))
                x, cos, sin = per_rank_inputs[rank]
                h3_qkv_qk_norm_rope_u2_ce.is_valid(x, weight, norm_q, norm_k, cos, sin, group_name)
                expected_q, expected_k, expected_v = h3_qkv_qk_norm_rope_u2_ce.reference(
                    per_rank_inputs, weight, norm_q, norm_k, rank
                )
                q_ce, k_ce, v_ce = h3_qkv_qk_norm_rope_u2_ce(
                    x, weight, norm_q, norm_k, cos, sin, group_name
                )
                for got, want in ((q_ce, expected_q), (k_ce, expected_k), (v_ce, expected_v)):
                    torch.testing.assert_close(got, want, rtol=3e-2, atol=3e-2)

                q_n, k_n, v_n, qk_max = h3_qkv_qk_norm_rope_u2_ce.forward_with_norm(
                    x, weight, norm_q, norm_k, cos, sin, group_name
                )
                for got, want in ((q_n, expected_q), (k_n, expected_k), (v_n, expected_v)):
                    torch.testing.assert_close(got, want, rtol=3e-2, atol=3e-2)
                assert qk_max.shape[:2] == (2, 2) and qk_max.shape[2] >= HALF_HEADS
                assert torch.isfinite(qk_max[:, :, :HALF_HEADS]).all()
            dist.barrier()
    finally:
        state.cleanup()
        dist.destroy_process_group()


@pytest.mark.no_xdist
def test_u2_multi_gpu_ops_match_reference(tmp_path, monkeypatch) -> None:
    if not _is_sm100_multi_gpu(2):
        pytest.skip("Requires 2 SM100 CUDA GPUs")
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    mp.spawn(_check_u2_multi_gpu_ops, args=((tmp_path / "u2_rendezvous").as_uri(),), nprocs=2)
