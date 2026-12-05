# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 block-scale low-M o_proj GEMM with the MNNVL all-reduce push epilogue (k31_fp8_ar_push_gemm):
push GEMM + the Lamport finish kernel gives the bits of the GEMM an FP8 block-scale linear runs on the same rows
followed by the C++ MNNVL all-reduce, at every token tile, on both transports and through
``push_fp8_projection``, with C++ all-reduces interleaved on the workspace."""

import pickle
import sys
import traceback
from types import SimpleNamespace

import cloudpickle
import pytest
import torch
from mpi4py import MPI

import tensorrt_llm
from tensorrt_llm._torch.distributed import AllReduce
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

pytestmark = pytest.mark.threadleak(enabled=False)

# The attention-TP8 o_proj shard of Kimi K3.1.
N = 7168
K = 1536
TOKEN_COUNTS = (1, 6, 7, 8, 9, 16, 17, 30, 32, 33, 48, 64)


def _fp8_weight(seed: int):
    """An FP8 E4M3 ``[N, K]`` weight with power-of-two 128x128 block scales and its DeepGEMM-packed scale."""
    from tensorrt_llm.quantization.utils.fp8_utils import transform_sf_into_required_layout

    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn((N, K), generator=g, device="cuda") * 0.02
    blocks = w.view(N // 128, 128, K // 128, 128)
    amax = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    w8 = (blocks / scale[:, None, :, None]).to(torch.float8_e4m3fn).view(N, K).contiguous()
    packed = transform_sf_into_required_layout(
        scale.float(), mn=N, k=K, recipe=(1, 128, 128), is_sfa=False
    )
    return w8, packed


@torch.inference_mode()
def _check(tp_size: int):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank % torch.cuda.device_count())
    from tensorrt_llm._torch.distributed import ops as dist_ops

    saved = dist_ops._K31_FP8_OPROJ_AR_PUSH
    try:
        from tensorrt_llm._torch.kernels.blackwell import k31_fp8_ar_push_gemm as pg
        from tensorrt_llm._torch.modules.linear import (
            Fp8BlockScaleLowMGemmRange,
            fp8_block_scale_ue8m0_gemm,
        )

        mapping = Mapping(world_size=tp_size, tp_size=tp_size, rank=rank)
        ar = AllReduce(mapping=mapping, strategy=AllReduceStrategy.MNNVL, dtype=torch.bfloat16)
        w, w_scale = _fp8_weight(10 + rank)
        low_m = Fp8BlockScaleLowMGemmRange.for_weight(N, K)
        linear = SimpleNamespace(weight=w, weight_scale=w_scale, bias=None, fp8_low_m_gemm=low_m)
        g = torch.Generator(device="cuda").manual_seed(100 + rank)
        ar(torch.zeros(max(TOKEN_COUNTS), N, dtype=torch.bfloat16, device="cuda"))
        assert pg.tactic_for(pg.MAX_M + 1, N, K) is None
        assert low_m.kernel_max_m >= max(TOKEN_COUNTS)
        dist_ops._K31_FP8_OPROJ_AR_PUSH = True
        for m in TOKEN_COUNTS:
            x = torch.randn(m, K, generator=g, device="cuda").to(torch.bfloat16)
            x[0, :8] = 0
            assert pg.can_push(x, w, w_scale)
            # What the linear's forward runs on these rows, then the C++ all-reduce.
            ref = ar(fp8_block_scale_ue8m0_gemm(x, w, w_scale, low_m))
            for one_shot in (True, False):
                for _ in range(2):
                    target = ar.mnnvl_allreduce.lamport_push_target(m, N, one_shot=one_shot)
                    pg.run_fp8_gemm_ar_push(x, w, w_scale, target.workspace, target.one_shot)
                    target.pushed = True
                    got = ar.finish_lamport_push(target)
                    ar(ref.clone())
                    torch.cuda.synchronize()
                    assert torch.equal(got.view(torch.int16), ref.view(torch.int16)), (m, one_shot)
            # The model's call: a deferred target, pushed by the projection.
            target = ar.lamport_push_target(m, N, force=True, deferred=True)
            assert dist_ops.push_fp8_projection(x, linear, target)
            assert target.pushed
            got = ar.finish_lamport_push(target)
            torch.cuda.synchronize()
            assert torch.equal(got.view(torch.int16), ref.view(torch.int16)), m
        # Rows above the low-M kernel's range keep the linear's GEMM: nothing is launched.
        x = torch.randn(low_m.kernel_max_m + 1, K, generator=g, device="cuda").to(torch.bfloat16)
        target = SimpleNamespace(deferred=True, pushed=False, output=x.new_empty(x.shape[0], N))
        assert not dist_ops.push_fp8_projection(x, linear, target)
        assert not target.pushed
    except Exception:
        traceback.print_exc()
        raise
    finally:
        dist_ops._K31_FP8_OPROJ_AR_PUSH = saved
    return True


@pytest.mark.skipif(
    torch.cuda.device_count() < 4 or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="needs 4 SM100/SM103 GPUs with NVLink multicast",
)
@pytest.mark.parametrize("mpi_pool_executor", [4, 8], indirect=True)
def test_k31_fp8_ar_push_gemm_matches_gemm_plus_allreduce(mpi_pool_executor):
    tp_size = mpi_pool_executor.num_workers
    if torch.cuda.device_count() < tp_size:
        pytest.skip(f"needs {tp_size} GPUs")
    results = mpi_pool_executor.map(_check, *zip(*[(tp_size,)] * tp_size))
    assert all(results)
