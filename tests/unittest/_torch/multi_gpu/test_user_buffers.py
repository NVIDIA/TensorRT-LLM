# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import pickle
import re
import sys
import traceback
from collections.abc import Callable

import cloudpickle
import pytest
import torch
import torch.nn as nn
from mpi4py import MPI
from utils.util import getSMVersion, skip_pre_blackwell_unittest

import tensorrt_llm
import tensorrt_llm.bindings.internal.userbuffers as ub
import tensorrt_llm.quantization.utils.fp4_utils as fp4_utils
from tensorrt_llm._torch.compilation.backend import Backend
from tensorrt_llm._torch.distributed import (AllReduce, AllReduceFusionOp,
                                             AllReduceParams, AllReduceStrategy,
                                             userbuffers_allreduce_finalize)
from tensorrt_llm._torch.modules.linear import Linear, TensorParallelMode
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm._torch.nccl_window_tensor_scope import \
    nccl_window_tensor_scope
from tensorrt_llm.executor.mpi_session import create_mpi_pool_executor
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization import QuantAlgo

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(
    cloudpickle.dumps,
    cloudpickle.loads,
    pickle.HIGHEST_PROTOCOL,
)

_UNITTEST_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# needed since we reuse the mpi executor pool, first test running will leak a thread
pytestmark = pytest.mark.threadleak(enabled=False)


def _assert_match_counts(backend, expected_match_count_by_pass):
    # Key format:
    # - "<pass_name>" for passes that are registered once
    # - "<pass_name>:<allreduce_variant>" for UB passes that are registered
    #   per allreduce backend, where <allreduce_variant> is "allreduce" or
    #   "tunable_allreduce" or "autotuned_allreduce"
    assert dict(backend.match_count_by_pass) == expected_match_count_by_pass


def create_tp_mapping(tp_size, rank):
    return Mapping(
        world_size=tp_size,
        tp_size=tp_size,
        rank=rank,
    )


def init_userbuffers_allocator(tp_size, rank, max_ub_size):
    ub.initialize_userbuffers_manager(tp_size, 1, 1, rank,
                                      torch.cuda.device_count(), max_ub_size)


def create_userbuffers_tensor(shape, dtype):
    # WAR pickle error
    def func(shape, dtype):
        return torch.ops.trtllm.create_userbuffers_tensor(shape, dtype)

    return func(shape, dtype)


def quant(input, scale):
    finfo = torch.finfo(torch.float8_e4m3fn)
    inv_scale = scale.reciprocal()
    qinput = (input.float() * inv_scale).clamp(min=finfo.min, max=finfo.max)
    return qinput.to(torch.float8_e4m3fn)


def dequant(input, scale, dtype):
    dqinput = input.to(torch.float32) * scale
    return dqinput.to(dtype)


# This rms_norm aligns with ub impl that calculate gamma * hidden in high
# precision
def rms_norm(input, gamma, eps):
    variance = input.pow(2).mean(-1, keepdim=True)
    hidden_states = input * torch.rsqrt(variance + eps)
    return gamma.to(torch.float32) * hidden_states


def run_single_rank(tensor_parallel_size, a, b, c):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        support = ub.ub_supported()
        if not support:
            return True

        a = a.cuda()
        b = b.cuda()
        c = c.cuda()
        ref = torch.matmul(a, b) + c

        ub_size = c.nelement() * c.element_size()
        init_userbuffers_allocator(tensor_parallel_size, rank, ub_size)

        def run_ub_impl(a, b, c):
            ub0_tensor = create_userbuffers_tensor(c.size(), a.dtype)
            ub1_tensor = create_userbuffers_tensor(c.size(), a.dtype)
            assert ub0_tensor is not None
            assert ub1_tensor is not None
            internal = torch.matmul(a, b, out=ub0_tensor)
            res = torch.add(internal, c, out=ub1_tensor)
            return res

        res = run_ub_impl(a, b, c)
        res = run_ub_impl(a, b, c)

        torch.cuda.synchronize()
        torch.testing.assert_close(ref, res)

    except Exception:
        traceback.print_exc()
        raise
    return True


def run_single_rank_ar_rms_norm(tensor_parallel_size, a, b, c, gamma):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        support = ub.ub_supported()
        if not support:
            return True
        eps = 1e-6

        a_partial = torch.chunk(a, tensor_parallel_size, 1)
        b_partial = torch.chunk(b, tensor_parallel_size, 0)

        a_local = a_partial[rank].cuda()
        b_local = b_partial[rank].cuda()
        c = c.cuda()
        gamma = gamma.cuda()

        ub_size = c.nelement() * c.element_size()
        init_userbuffers_allocator(tensor_parallel_size, rank, ub_size)

        ub0_tensor = create_userbuffers_tensor(c.size(), a.dtype)
        hidden = torch.matmul(a_local, b_local, out=ub0_tensor)
        mapping = create_tp_mapping(tensor_parallel_size, rank)
        ar = AllReduce(mapping=mapping, strategy=AllReduceStrategy.UB)
        ar_params = AllReduceParams(
            strategy=AllReduceStrategy.UB,
            fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM,
            residual=c,
            norm_weight=gamma,
            eps=eps)
        res_ub, residual = ar.forward(hidden, all_reduce_params=ar_params)
        res = res_ub.clone()
        residual = userbuffers_allreduce_finalize(residual, False)

        torch.cuda.synchronize()
        if rank == 0:
            # Fully simulate matmul + allreduce behavior
            ax = [a_partial[i].cuda() for i in range(0, tensor_parallel_size)]
            bx = [b_partial[i].cuda() for i in range(0, tensor_parallel_size)]
            h1 = [
                torch.matmul(ax[i], bx[i])
                for i in range(0, tensor_parallel_size)
            ]
            sum = h1[0]
            for i in range(1, tensor_parallel_size):
                sum = sum + h1[i]
            ref_residual = sum + c
            ref = rms_norm(ref_residual.to(torch.float32), gamma,
                           eps).to(res.dtype)
            torch.testing.assert_close(ref, res, atol=5e-1, rtol=1e-2)
            torch.testing.assert_close(ref_residual,
                                       residual,
                                       atol=5e-1,
                                       rtol=1e-2)

    except Exception:
        traceback.print_exc()
        raise
    return True


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason='needs 2 GPUs to run this test')
@pytest.mark.parametrize("mnk", [(256, 512, 256), (32, 16, 64)],
                         ids=lambda x: f"m{x[0]}_n{x[1]}_k{x[2]}")
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_user_buffers_ar_rms_norm(mnk, mpi_pool_executor):
    torch.manual_seed(42)
    tensor_parallel_size = 2
    dtype = torch.float16
    m = mnk[0]
    n = mnk[1]
    k = mnk[2]
    a = torch.randn((m, k), dtype=dtype)
    b = torch.randn((k, n), dtype=dtype)
    c = torch.randn((m, n), dtype=dtype)
    gamma = torch.randn((n), dtype=dtype)

    results = mpi_pool_executor.map(
        run_single_rank_ar_rms_norm,
        *zip(*[(tensor_parallel_size, a, b, c, gamma)] * tensor_parallel_size))
    for r in results:
        assert r is True


def run_single_rank_ar_rms_norm_fp8(tensor_parallel_size, a, b, c, gamma,
                                    scale):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        support = ub.ub_supported()
        if not support:
            return True
        eps = 1e-6

        a_partial = torch.chunk(a, tensor_parallel_size, 1)
        b_partial = torch.chunk(b, tensor_parallel_size, 0)

        a_local = a_partial[rank].cuda()
        b_local = b_partial[rank].cuda()
        c = c.cuda()
        gamma = gamma.cuda()
        scale = scale.cuda()

        ub_size = c.nelement() * c.element_size()
        init_userbuffers_allocator(tensor_parallel_size, rank, ub_size)

        ub0_tensor = create_userbuffers_tensor(c.size(), a.dtype)
        hidden = torch.matmul(a_local, b_local, out=ub0_tensor)
        mapping = create_tp_mapping(tensor_parallel_size, rank)

        ar = AllReduce(mapping=mapping, strategy=AllReduceStrategy.UB)
        late_copy = _import_late_copy()

        scale_buf = torch.full_like(scale, 1e6)
        late_copy(scale, scale_buf, 1000)
        ar_params = AllReduceParams(
            strategy=AllReduceStrategy.UB,
            fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_FP8,
            residual=c,
            norm_weight=gamma,
            scale=scale_buf,
            eps=eps)
        warmup_res = ar.forward(hidden, all_reduce_params=ar_params)
        torch.cuda.synchronize()
        del warmup_res
        scale_buf.fill_(1e6)
        torch.cuda.synchronize()
        MPI.COMM_WORLD.barrier()
        late_copy(scale, scale_buf, 2_000_000)
        res, residual = ar.forward(hidden, all_reduce_params=ar_params)
        res = dequant(res, scale, torch.float16)
        residual = userbuffers_allreduce_finalize(residual, False)

        torch.cuda.synchronize()
        # Fully simulate matmul + allreduce behavior on every rank.
        ax = [a_partial[i].cuda() for i in range(0, tensor_parallel_size)]
        bx = [b_partial[i].cuda() for i in range(0, tensor_parallel_size)]
        h1 = [
            torch.matmul(ax[i], bx[i]) for i in range(0, tensor_parallel_size)
        ]
        sum = h1[0]
        for i in range(1, tensor_parallel_size):
            sum = sum + h1[i]
        ref_residual = sum + c
        ref = dequant(
            quant(rms_norm(ref_residual.to(torch.float32), gamma, eps), scale),
            scale, torch.float16)
        torch.testing.assert_close(ref, res, atol=5e-1, rtol=1e-2)
        torch.testing.assert_close(ref_residual, residual, atol=5e-1, rtol=1e-2)

    except Exception:
        traceback.print_exc()
        raise
    return True


def run_single_rank_ledger(tensor_parallel_size, ub_size):
    """Registered userbuffers are in the native memory ledger at their size."""
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        if not ub.ub_supported():
            return True

        def recorded():
            labels, counts, nbytes, _ = torch.ops.trtllm.get_native_memory_usage(
                rank)
            usage = dict(zip(labels, zip(counts, nbytes)))
            return usage.get("userbuffers", (0, 0))

        before_count, before_bytes = recorded()
        init_userbuffers_allocator(tensor_parallel_size, rank, ub_size)
        init_count, init_bytes = recorded()
        # Initialization registers the communicator's own region.
        assert init_count == before_count + 1, (before_count, init_count)
        assert init_bytes > before_bytes

        tensor = create_userbuffers_tensor((ub_size // 4, ), torch.float32)
        assert tensor is not None
        count, nbytes = recorded()
        assert count == init_count + 1, (init_count, count)
        # The buffer is rounded up to the allocation and multicast granularity.
        assert nbytes - init_bytes >= ub_size, (init_bytes, nbytes)
    except Exception:
        traceback.print_exc()
        raise
    return True


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason='needs 2 GPUs to run this test')
@pytest.mark.parametrize("tensor_parallel_size", [2])
def test_user_buffers_are_in_the_native_memory_ledger(
        tensor_parallel_size: int) -> None:
    # The registration deltas require a fresh allocator on every rank.
    with create_mpi_pool_executor(tensor_parallel_size) as executor:
        results = executor.map(run_single_rank_ledger,
                               [tensor_parallel_size] * tensor_parallel_size,
                               [8 << 20] * tensor_parallel_size)
        for result in results:
            assert result is True


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason='needs 2 GPUs to run this test')
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_user_buffers_basic(mpi_pool_executor):
    torch.manual_seed(42)
    tensor_parallel_size = 2
    dtype = torch.float32
    m = 16
    n = 32
    k = 16
    a = torch.randn((m, k), dtype=dtype)
    b = torch.randn((k, n), dtype=dtype)
    c = torch.randn((m, n), dtype=dtype)
    results = mpi_pool_executor.map(
        run_single_rank,
        *zip(*[(tensor_parallel_size, a, b, c)] * tensor_parallel_size))
    for r in results:
        assert r is True


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason='needs 2 GPUs to run this test')
@pytest.mark.parametrize("mnk", [(256, 512, 256), (32, 16, 64)],
                         ids=lambda x: f"m{x[0]}_n{x[1]}_k{x[2]}")
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_user_buffers_ar_rms_norm_fp8(mnk, mpi_pool_executor):
    torch.manual_seed(42)
    tensor_parallel_size = 2
    dtype = torch.float16
    m = mnk[0]
    n = mnk[1]
    k = mnk[2]
    a = torch.randn((m, k), dtype=dtype)
    b = torch.randn((k, n), dtype=dtype)
    c = torch.randn((m, n), dtype=dtype)
    gamma = torch.randn((n), dtype=dtype)
    scale = torch.randn((1), dtype=torch.float32)

    results = mpi_pool_executor.map(
        run_single_rank_ar_rms_norm_fp8,
        *zip(*[(tensor_parallel_size, a, b, c, gamma, scale)] *
             tensor_parallel_size))
    for r in results:
        assert r is True


class UBTestModel(nn.Module):

    def __init__(self, tp_size, rank, hidden_size, dtype, eps, l0_weight,
                 l0_input_scale, l0_weight_scale, l1_weight, l1_input_scale,
                 l1_weight_scale, l2_weight, l2_input_scale, l2_weight_scale,
                 l3_weight, l3_input_scale, l3_weight_scale, l4_weight,
                 l4_input_scale, l4_weight_scale, norm0_gamma, norm1_gamma,
                 norm2_gamma):
        super().__init__()
        quant_config = QuantConfig()
        quant_config.quant_algo = QuantAlgo.FP8
        quant_config.layer_quant_mode
        self.rank = rank
        self.tp_size = tp_size
        mapping = create_tp_mapping(tp_size, rank)

        self.l0 = Linear(in_features=hidden_size,
                         out_features=hidden_size,
                         bias=False,
                         dtype=dtype,
                         mapping=mapping,
                         tensor_parallel_mode=TensorParallelMode.ROW,
                         quant_config=quant_config,
                         enable_gemm_allreduce_fusion=False).cuda()
        self.l1 = Linear(in_features=hidden_size,
                         out_features=hidden_size,
                         bias=False,
                         dtype=dtype,
                         mapping=mapping,
                         tensor_parallel_mode=TensorParallelMode.COLUMN,
                         quant_config=quant_config,
                         enable_gemm_allreduce_fusion=False).cuda()
        self.l2 = Linear(in_features=hidden_size,
                         out_features=hidden_size,
                         bias=False,
                         dtype=dtype,
                         mapping=mapping,
                         tensor_parallel_mode=TensorParallelMode.ROW,
                         quant_config=quant_config,
                         enable_gemm_allreduce_fusion=False).cuda()
        self.l3 = Linear(in_features=hidden_size,
                         out_features=hidden_size,
                         bias=False,
                         dtype=dtype,
                         mapping=mapping,
                         tensor_parallel_mode=TensorParallelMode.COLUMN,
                         quant_config=quant_config,
                         enable_gemm_allreduce_fusion=False).cuda()
        self.l4 = Linear(in_features=hidden_size,
                         out_features=hidden_size,
                         bias=False,
                         dtype=dtype,
                         mapping=mapping,
                         tensor_parallel_mode=TensorParallelMode.ROW,
                         quant_config=quant_config,
                         enable_gemm_allreduce_fusion=False).cuda()
        self.norm0 = RMSNorm(hidden_size=hidden_size, eps=eps,
                             dtype=dtype).cuda()
        self.norm1 = RMSNorm(hidden_size=hidden_size, eps=eps,
                             dtype=dtype).cuda()
        self.norm2 = RMSNorm(hidden_size=hidden_size, eps=eps,
                             dtype=dtype).cuda()

        self.l0.load_weights([
            dict(weight=l0_weight,
                 input_scale=l0_input_scale,
                 weight_scale=l0_weight_scale)
        ])
        self.l1.load_weights([
            dict(weight=l1_weight,
                 input_scale=l1_input_scale,
                 weight_scale=l1_weight_scale)
        ])
        self.l2.load_weights([
            dict(weight=l2_weight,
                 input_scale=l2_input_scale,
                 weight_scale=l2_weight_scale)
        ])
        self.l3.load_weights([
            dict(weight=l3_weight,
                 input_scale=l3_input_scale,
                 weight_scale=l3_weight_scale)
        ])
        self.l4.load_weights([
            dict(weight=l4_weight,
                 input_scale=l4_input_scale,
                 weight_scale=l4_weight_scale)
        ])
        self.norm0.weight.data.copy_(norm0_gamma)
        self.norm1.weight.data.copy_(norm1_gamma)
        self.norm2.weight.data.copy_(norm2_gamma)
        torch.cuda.current_stream().synchronize()

    def forward(self, input):
        local = torch.chunk(input, self.tp_size,
                            1)[self.rank].contiguous()  # [token, hidden/tp]
        hidden0 = self.l0(
            local
        )  # [token, hidden/tp] * [hidden/tp, hidden] -> [token, hidden], row parallel
        hidden1 = hidden0 + input  # [token, hidden]
        norm0 = self.norm0(hidden1)  # [token, hidden]
        hidden2 = self.l1(
            norm0
        )  # [token, hidden] * [hidden, hidden/tp] -> [token, hidden/tp], col parallel, no gather
        hidden3 = self.l2(
            hidden2
        )  # # [token, hidden/tp] * [hidden/tp, hidden] -> [token, hidden], row parallel
        hidden4 = hidden3 + hidden1
        norm1 = self.norm1(hidden4)
        hidden5 = self.l3(
            norm1
        )  # [token, hidden] * [hidden, hidden/tp] -> [token, hidden/tp], col parallel, no gather
        hidden6 = self.l4(
            hidden5
        )  # # [token, hidden/tp] * [hidden/tp, hidden] -> [token, hidden], row parallel
        hidden7 = hidden6 + hidden4
        res = self.norm2(hidden7)
        return res


def _make_ar_rmsnorm_inputs(dtype):
    torch.manual_seed(44)
    tensor_parallel_size = 2
    num_tokens = 16
    hidden_size = 32
    inner_dim = 16
    lhs_input = torch.randn((num_tokens, inner_dim), dtype=dtype)
    full_weight = torch.randn((inner_dim, hidden_size), dtype=dtype)
    residual_input = torch.randn((num_tokens, hidden_size), dtype=dtype)
    gamma = torch.randn((hidden_size, ), dtype=dtype)
    scale = torch.full((1, ), 0.1, dtype=torch.float32)
    return (tensor_parallel_size, lhs_input, full_weight, residual_input, gamma,
            scale)


def _create_ar_rmsnorm_model(mapping,
                             dtype,
                             tensor_parallel_size,
                             rank,
                             weight,
                             gamma,
                             eps,
                             fusion_op,
                             scale=None,
                             live_scale=False):

    class Model(nn.Module):

        def __init__(self):
            super().__init__()
            self.allreduce = AllReduce(mapping=mapping,
                                       strategy=AllReduceStrategy.AUTO,
                                       dtype=dtype)

        def forward(self, input_tensor, residual):
            local = torch.chunk(input_tensor, tensor_parallel_size,
                                1)[rank].contiguous()
            hidden = torch.matmul(local, weight)
            if fusion_op == AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_NVFP4:
                q_norm, q_scale, fused_residual = self.allreduce(
                    hidden,
                    all_reduce_params=AllReduceParams(
                        strategy=AllReduceStrategy.AUTO,
                        fusion_op=AllReduceFusionOp.
                        RESIDUAL_RMS_NORM_QUANT_NVFP4,
                        residual=residual,
                        norm_weight=gamma,
                        scale=scale,
                        eps=eps,
                    ))
                return q_norm, q_scale, fused_residual
            norm, fused_residual = self.allreduce(
                hidden,
                all_reduce_params=AllReduceParams(
                    strategy=AllReduceStrategy.AUTO,
                    fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM,
                    residual=residual,
                    norm_weight=gamma,
                    eps=eps,
                ))
            if fusion_op == AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_FP8:
                q_norm, q_scale = (
                    torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
                        norm, scale))
                if live_scale:
                    # static_quantize_e4m3_per_tensor leaves its 2nd output
                    # (scales_ in fp8Op.cpp) uninitialized. Keep q_scale live so
                    # the live-scale fusion pattern still matches, but override
                    # its value with the input scale (in input_tensor.dtype) so
                    # eager and fused outputs are comparable.
                    q_scale = (q_scale.to(input_tensor.dtype) * 0 +
                               scale.to(input_tensor.dtype))
                    dequantized = dequant(q_norm, q_scale, input_tensor.dtype)
                    return dequantized, fused_residual, q_scale
                dequantized = dequant(q_norm, scale.to(input_tensor.dtype),
                                      input_tensor.dtype)
                return dequantized, fused_residual
            return norm, fused_residual

    return Model()


def run_single_rank_ar_rms_norm_fp8_live_scale_compile(tensor_parallel_size, a,
                                                       b, c, gamma, scale):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        if not ub.ub_supported():
            return True
        eps = 1e-6
        dtype = a.dtype

        a = a.cuda()
        c = c.cuda()
        gamma = gamma.cuda()
        scale = scale.cuda()

        ub_size = c.nelement() * c.element_size()
        init_userbuffers_allocator(tensor_parallel_size, rank, ub_size)

        b_partial = torch.chunk(b, tensor_parallel_size, 0)
        weight = b_partial[rank].cuda()
        mapping = create_tp_mapping(tensor_parallel_size, rank)

        model = _create_ar_rmsnorm_model(
            mapping=mapping,
            dtype=dtype,
            tensor_parallel_size=tensor_parallel_size,
            rank=rank,
            weight=weight,
            gamma=gamma,
            eps=eps,
            fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_FP8,
            scale=scale,
            live_scale=True,
        )
        backend = Backend(enable_inductor=False,
                          enable_userbuffers=True,
                          mapping=mapping)
        model_opt = torch.compile(model, backend=backend, fullgraph=True)

        with torch.inference_mode(), nccl_window_tensor_scope((a, c)):
            # Snapshot outputs before releasing leases for rank-local checks.
            ref_dequantized, ref_residual, ref_scale = (
                output.clone() for output in model(a, c))
            fused_dequantized, fused_residual, fused_scale = (
                output.clone() for output in model_opt(a, c))

        _assert_match_counts(
            backend, {
                "ar_residual_norm": 0,
                "ar_residual_norm_quant": 1,
                "ub_convert_supported_ar_to_ub:allreduce": 0,
                "ub_prologue:allreduce": 0,
                "ub_finalize:allreduce": 0,
                "insert_copy_for_graph_output:allreduce": 0,
                "ub_convert_supported_ar_to_ub:tunable_allreduce": 0,
                "ub_prologue:tunable_allreduce": 0,
                "ub_finalize:tunable_allreduce": 0,
                "insert_copy_for_graph_output:tunable_allreduce": 0,
                "ub_convert_supported_ar_to_ub:autotuned_allreduce": 1,
                "ub_prologue:autotuned_allreduce": 1,
                "ub_finalize:autotuned_allreduce": 0,
                "insert_copy_for_graph_output:autotuned_allreduce": 0,
                "add_norm_fallback": 0,
            })

        torch.cuda.synchronize()
        if rank == 0:
            torch.testing.assert_close(fused_dequantized,
                                       ref_dequantized,
                                       atol=5e-1,
                                       rtol=1e-2)
            torch.testing.assert_close(fused_residual,
                                       ref_residual,
                                       atol=5e-1,
                                       rtol=1e-2)
            torch.testing.assert_close(fused_scale, ref_scale)
    except Exception:
        traceback.print_exc()
        raise
    return True


def run_single_rank_backend_passes_are_per_instance(tensor_parallel_size):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    support = ub.ub_supported()
    if not support:
        return True

    mapping = create_tp_mapping(tensor_parallel_size, rank)
    backend_no_ub = Backend(enable_inductor=False,
                            enable_userbuffers=False,
                            mapping=mapping)
    backend_ub = Backend(enable_inductor=False,
                         enable_userbuffers=True,
                         mapping=mapping)

    assert [
        custom_pass.pass_name for custom_pass in backend_no_ub.custom_passes
    ] == ["ar_residual_norm", "ar_residual_norm_quant", "add_norm_fallback"]
    assert [custom_pass.pass_name
            for custom_pass in backend_ub.custom_passes] == [
                "ar_residual_norm",
                "ar_residual_norm_quant",
                "ub_convert_supported_ar_to_ub:allreduce",
                "ub_prologue:allreduce",
                "ub_finalize:allreduce",
                "insert_copy_for_graph_output:allreduce",
                "ub_convert_supported_ar_to_ub:tunable_allreduce",
                "ub_prologue:tunable_allreduce",
                "ub_finalize:tunable_allreduce",
                "insert_copy_for_graph_output:tunable_allreduce",
                "ub_convert_supported_ar_to_ub:autotuned_allreduce",
                "ub_prologue:autotuned_allreduce",
                "ub_finalize:autotuned_allreduce",
                "insert_copy_for_graph_output:autotuned_allreduce",
                "add_norm_fallback",
            ]

    # A second Backend with the same config must build a distinct pass list —
    # guards against any future reintroduction of class-level pass caching.
    backend_ub2 = Backend(enable_inductor=False,
                          enable_userbuffers=True,
                          mapping=mapping)
    for p1, p2 in zip(backend_ub.custom_passes, backend_ub2.custom_passes):
        assert p1 is not p2
    for p_no_ub, p_ub in zip(backend_no_ub.custom_passes,
                             backend_ub.custom_passes):
        assert p_no_ub is not p_ub

    return True


def run_single_rank_ub_pass(
        tensor_parallel_size, input, l0_weight, l0_input_scale, l0_weight_scale,
        l1_weight, l1_input_scale, l1_weight_scale, l2_weight, l2_input_scale,
        l2_weight_scale, l3_weight, l3_input_scale, l3_weight_scale, l4_weight,
        l4_input_scale, l4_weight_scale, norm0_gamma, norm1_gamma, norm2_gamma):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        support = ub.ub_supported()
        if not support:
            return True

        eps = 1e-6
        hidden_size = input.size(-1)
        dtype = input.dtype
        input = input.cuda()
        ub_size = input.nelement() * input.element_size()
        init_userbuffers_allocator(tensor_parallel_size, rank, ub_size)
        model = UBTestModel(
            tensor_parallel_size, rank, hidden_size, dtype, eps,
            quant(l0_weight, l0_weight_scale), l0_input_scale, l0_weight_scale,
            quant(l1_weight, l1_weight_scale), l1_input_scale, l1_weight_scale,
            quant(l2_weight, l2_weight_scale), l2_input_scale, l2_weight_scale,
            quant(l3_weight, l3_weight_scale), l3_input_scale, l3_weight_scale,
            quant(l4_weight, l4_weight_scale), l4_input_scale, l4_weight_scale,
            norm0_gamma, norm1_gamma, norm2_gamma)
        backend = Backend(enable_inductor=False,
                          enable_userbuffers=True,
                          mapping=create_tp_mapping(tensor_parallel_size, rank))
        model_opt = torch.compile(model, backend=backend, fullgraph=True)
        with torch.inference_mode(), nccl_window_tensor_scope(input) as scope:
            output_fused = scope.escape(model_opt(input))
        # Assert the exact named pass totals rather than the raw fixed-point
        # trace in backend.match_count. This is still an intentional tripwire
        # for optimizer changes, but on semantic pass names instead of
        # pass-manager bookkeeping zeros.
        _assert_match_counts(
            backend, {
                "ar_residual_norm": 3,
                "ar_residual_norm_quant": 2,
                "ub_convert_supported_ar_to_ub:allreduce": 0,
                "ub_prologue:allreduce": 0,
                "ub_finalize:allreduce": 0,
                "insert_copy_for_graph_output:allreduce": 0,
                "ub_convert_supported_ar_to_ub:tunable_allreduce": 0,
                "ub_prologue:tunable_allreduce": 0,
                "ub_finalize:tunable_allreduce": 0,
                "insert_copy_for_graph_output:tunable_allreduce": 0,
                "ub_convert_supported_ar_to_ub:autotuned_allreduce": 3,
                "ub_prologue:autotuned_allreduce": 3,
                "ub_finalize:autotuned_allreduce": 2,
                "insert_copy_for_graph_output:autotuned_allreduce": 1,
                "add_norm_fallback": 0,
            })
        torch.cuda.synchronize()

        if rank == 0:

            def ref_scaled_mm_ar(xs, w, in_s, w_s):
                ws = torch.chunk(w, tensor_parallel_size, 1)
                ys = [
                    torch.ops.trtllm.cublas_scaled_mm(
                        torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
                            xs[i].contiguous(), in_s)[0],
                        ws[i].contiguous().t(),
                        in_s,
                        w_s,
                        bias=None,
                        out_dtype=dtype) for i in range(0, len(xs))
                ]
                y = ys[0]
                for i in range(1, tensor_parallel_size):
                    y = y + ys[i]
                return y

            def ref_scaled_mm_col(x, w, in_s, w_s):
                ws = torch.chunk(w, tensor_parallel_size, 0)
                ys = [
                    torch.ops.trtllm.cublas_scaled_mm(x,
                                                      ws[i].contiguous().t(),
                                                      in_s,
                                                      w_s,
                                                      bias=None,
                                                      out_dtype=dtype)
                    for i in range(0, len(ws))
                ]
                return ys

            mm0 = ref_scaled_mm_ar(
                torch.chunk(input, tensor_parallel_size, 1),
                quant(l0_weight.cuda(), l0_weight_scale.cuda()),
                l0_input_scale.cuda(), l0_weight_scale.cuda()) + input
            norm1 = quant(
                rms_norm(mm0.to(torch.float32), norm0_gamma.cuda(), eps),
                l1_input_scale.cuda())
            mm1 = ref_scaled_mm_col(
                norm1, quant(l1_weight.cuda(), l1_weight_scale.cuda()),
                l1_input_scale.cuda(), l1_weight_scale.cuda())
            mm2 = ref_scaled_mm_ar(
                mm1, quant(l2_weight.cuda(), l2_weight_scale.cuda()),
                l2_input_scale.cuda(), l2_weight_scale.cuda()) + mm0
            norm2 = quant(
                rms_norm(mm2.to(torch.float32), norm1_gamma.cuda(), eps),
                l3_input_scale.cuda())
            mm3 = ref_scaled_mm_col(
                norm2, quant(l3_weight.cuda(), l3_weight_scale.cuda()),
                l3_input_scale.cuda(), l3_weight_scale.cuda())
            mm4 = ref_scaled_mm_ar(
                mm3, quant(l4_weight.cuda(), l4_weight_scale.cuda()),
                l4_input_scale.cuda(), l4_weight_scale.cuda()) + mm2
            norm3 = rms_norm(mm4.to(torch.float32), norm2_gamma.cuda(),
                             eps).to(dtype)
            torch.testing.assert_close(output_fused,
                                       norm3,
                                       atol=5e-1,
                                       rtol=1e-2)
    except Exception:
        traceback.print_exc()
        raise
    return True


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason='needs 2 GPUs to run this test')
@pytest.mark.parametrize("hidden", [512, 32], ids=lambda x: f"_hidden{x}")
@pytest.mark.parametrize("tokens", [256, 16], ids=lambda x: f"_tokens{x}")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16],
                         ids=lambda x: "fp16" if x == torch.float16 else "bf16")
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_user_buffers_pass(hidden, tokens, dtype, mpi_pool_executor):
    torch.manual_seed(42)
    tensor_parallel_size = 2

    input = torch.randn((tokens, hidden), dtype=dtype)
    l0_weight = torch.randn((hidden, hidden), dtype=dtype)
    l1_weight = torch.randn((hidden, hidden), dtype=dtype)
    l2_weight = torch.randn((hidden, hidden), dtype=dtype)
    l3_weight = torch.randn((hidden, hidden), dtype=dtype)
    l4_weight = torch.randn((hidden, hidden), dtype=dtype)
    norm0_gamma = torch.randn((hidden, ), dtype=dtype)
    norm1_gamma = torch.randn((hidden, ), dtype=dtype)
    norm2_gamma = torch.randn((hidden, ), dtype=dtype)
    l0_input_scale = torch.full((1, ), 0.1, dtype=torch.float32)
    l0_weight_scale = torch.full((1, ), 0.1, dtype=torch.float32)
    l1_input_scale = torch.full((1, ), 0.1, dtype=torch.float32)
    l1_weight_scale = torch.full((1, ), 0.1, dtype=torch.float32)
    l2_input_scale = torch.full((1, ), 0.1, dtype=torch.float32)
    l2_weight_scale = torch.full((1, ), 0.1, dtype=torch.float32)
    l3_input_scale = torch.full((1, ), 0.1, dtype=torch.float32)
    l3_weight_scale = torch.full((1, ), 0.1, dtype=torch.float32)
    l4_input_scale = torch.full((1, ), 0.1, dtype=torch.float32)
    l4_weight_scale = torch.full((1, ), 0.1, dtype=torch.float32)

    results = mpi_pool_executor.map(
        run_single_rank_ub_pass,
        *zip(*[(tensor_parallel_size, input, l0_weight, l0_input_scale,
                l0_weight_scale, l1_weight, l1_input_scale, l1_weight_scale,
                l2_weight, l2_input_scale, l2_weight_scale, l3_weight,
                l3_input_scale, l3_weight_scale, l4_weight, l4_input_scale,
                l4_weight_scale, norm0_gamma, norm1_gamma, norm2_gamma)] *
             tensor_parallel_size))
    for r in results:
        assert r is True


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason='needs 2 GPUs to run this test')
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16],
                         ids=lambda x: "fp16" if x == torch.float16 else "bf16")
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_user_buffers_ar_rms_norm_fp8_live_scale_compile(
        dtype, mpi_pool_executor):
    tensor_parallel_size, a, b, c, gamma, scale = _make_ar_rmsnorm_inputs(dtype)

    results = mpi_pool_executor.map(
        run_single_rank_ar_rms_norm_fp8_live_scale_compile,
        *zip(*[(tensor_parallel_size, a, b, c, gamma, scale)] *
             tensor_parallel_size))
    for r in results:
        assert r is True


def _c_atoi(value: str) -> int:
    match = re.match(r"^[+-]?[0-9]+", value.lstrip())
    return int(match.group(0)) if match else 0


def _ub_multicast_mode_skip_reason(expected_mode: str,
                                   tensor_parallel_size: int, num_tokens: int,
                                   hidden_size: int) -> str | None:
    # Mirrors userbuffers-host.cpp (UB_SKIPMC / atoi parsing) and
    # use_oneshot_kernel (userbuffers.cu).
    if not ub.ub_supported():
        return "UserBuffer is not supported"
    if "UB_SKIPMC" in os.environ:
        return "UB_SKIPMC disables multicast UserBuffers"
    oneshot_env = os.environ.get("UB_ONESHOT")
    oneshot_mode = _c_atoi(oneshot_env) if oneshot_env is not None else 1
    if oneshot_mode == 1:
        actual_oneshot = (num_tokens * hidden_size * tensor_parallel_size
                          <= 131072)
    elif oneshot_mode == 2:
        threshold_env = os.environ.get("UB_ONESHOT_FORCE_ENABLE_THRESHOLD")
        threshold = _c_atoi(threshold_env) if threshold_env is not None else 8
        actual_oneshot = (num_tokens <= threshold)
    else:
        actual_oneshot = False
    if expected_mode == "oneshot" and not actual_oneshot:
        return (
            f"UB_ONESHOT={oneshot_mode} selects two-shot instead of oneshot "
            f"for ({num_tokens}, {hidden_size}, tp={tensor_parallel_size})")
    if expected_mode == "twoshot" and actual_oneshot:
        return (
            f"UB_ONESHOT={oneshot_mode} selects oneshot instead of two-shot "
            f"for ({num_tokens}, {hidden_size}, tp={tensor_parallel_size})")
    return None


def _allgather_skip_reason(local_reason: str | None) -> str | None:
    all_reasons = MPI.COMM_WORLD.allgather(local_reason)
    if any(all_reasons):
        return f"SKIP:{next(reason for reason in all_reasons if reason is not None)}"
    return None


def _collective_ub_skip_reason(expected_mode: str, tensor_parallel_size: int,
                               num_tokens: int, hidden_size: int) -> str | None:
    return _allgather_skip_reason(
        _ub_multicast_mode_skip_reason(expected_mode, tensor_parallel_size,
                                       num_tokens, hidden_size))


def _collective_ub_mc_ready_skip_reason() -> str | None:
    return _allgather_skip_reason(None if ub.ub_mc_supported(
    ) else "UserBuffer multicast is not active on the initialized communicator")


def _assert_mpi_results_or_skip(results: list[object]) -> None:
    for result in results:
        if isinstance(result, str) and result.startswith("SKIP:"):
            pytest.skip(result.removeprefix("SKIP:"))
        assert result is True


def _profiled_ub_kernels(prof: torch.profiler.profile) -> list[str]:
    return [e.key for e in prof.key_averages() if "userbuffers" in e.key]


def _import_late_copy() -> Callable[..., None]:
    # MPIPoolExecutor workers do not inherit pytest's sys.path entry for tests/unittest.
    added_unittest_dir = _UNITTEST_DIR not in sys.path
    if added_unittest_dir:
        sys.path.insert(0, _UNITTEST_DIR)
    try:
        from _torch.helpers import late_copy
    finally:
        if added_unittest_dir and _UNITTEST_DIR in sys.path:
            sys.path.remove(_UNITTEST_DIR)
    return late_copy


def run_single_rank_oneshot_finalize_reuse(tensor_parallel_size, lhs_input,
                                           full_weight, residual_input, gamma,
                                           scale, fusion_op):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        skip_tag = _collective_ub_skip_reason("oneshot", tensor_parallel_size,
                                              residual_input.shape[0],
                                              residual_input.shape[1])
        if skip_tag is not None:
            return skip_tag
        eps = 1e-6
        dtype = lhs_input.dtype

        lhs_input = lhs_input.cuda()
        residual_input = residual_input.cuda()
        gamma = gamma.cuda()
        scale = scale.cuda()

        ub_size = residual_input.nelement() * residual_input.element_size()
        init_userbuffers_allocator(tensor_parallel_size, rank, ub_size)
        skip_tag = _collective_ub_mc_ready_skip_reason()
        if skip_tag is not None:
            return skip_tag

        weight = torch.chunk(full_weight, tensor_parallel_size, 0)[rank].cuda()
        mapping = create_tp_mapping(tensor_parallel_size, rank)

        model = _create_ar_rmsnorm_model(
            mapping=mapping,
            dtype=dtype,
            tensor_parallel_size=tensor_parallel_size,
            rank=rank,
            weight=weight,
            gamma=gamma,
            eps=eps,
            fusion_op=fusion_op,
            scale=scale,
            live_scale=False,
        )
        backend = Backend(enable_inductor=False,
                          enable_userbuffers=True,
                          mapping=mapping)
        model_opt = torch.compile(model, backend=backend, fullgraph=True)

        main_stream = torch.cuda.Stream()
        bg_stream = torch.cuda.Stream()

        is_nvfp4 = (
            fusion_op == AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_NVFP4)
        with torch.cuda.stream(main_stream), torch.inference_mode(), (
                nccl_window_tensor_scope((lhs_input, residual_input))):
            ref_outputs = tuple(output.clone()
                                for output in model(lhs_input, residual_input))
            _ = tuple(output.clone()
                      for output in model_opt(lhs_input, residual_input))
        torch.cuda.synchronize()

        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
            with torch.cuda.stream(main_stream), torch.inference_mode(), (
                    nccl_window_tensor_scope((lhs_input, residual_input))):
                warm_outputs = model_opt(lhs_input, residual_input)
                warm_res_ptr = warm_outputs[-1].data_ptr()
                del warm_outputs
                probe_ub = create_userbuffers_tensor(residual_input.size(),
                                                     dtype)
                reused_ub0 = (warm_res_ptr == probe_ub.data_ptr())
                del probe_ub
            torch.cuda.synchronize()

        if fusion_op == AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_FP8:
            expected_kernel = (
                "userbuffers_fp16_sum_inplace_gpu_mc_rmsnorm_quant_oneshot")
        elif is_nvfp4:
            expected_kernel = (
                "userbuffers_fp16_sum_inplace_gpu_mc_rmsnorm_quant_fp4_oneshot")
        else:
            expected_kernel = "userbuffers_fp16_sum_gpu_mc_rmsnorm_oneshot"
        ub_kernels = _profiled_ub_kernels(profile)
        warmup_error = None
        if not any(expected_kernel in name for name in ub_kernels):
            warmup_error = (
                f"Rank {rank}: expected {expected_kernel}; saw {ub_kernels}")
        elif not reused_ub0:
            warmup_error = (
                f"Rank {rank}: expected userbuffers_allreduce_finalize to reuse ub0"
            )
        all_warmup_errors = MPI.COMM_WORLD.allgather(warmup_error)
        if any(all_warmup_errors):
            raise AssertionError("; ".join(err for err in all_warmup_errors
                                           if err))

        with torch.cuda.stream(main_stream), torch.inference_mode(), (
                nccl_window_tensor_scope((lhs_input, residual_input))):
            for _ in range(2):
                _ = tuple(output.clone()
                          for output in model_opt(lhs_input, residual_input))
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=main_stream), (
                torch.inference_mode()), nccl_window_tensor_scope(
                    (lhs_input, residual_input)):
            graph_outputs = model_opt(lhs_input, residual_input)
            captured_outputs = tuple(output.clone() for output in graph_outputs)
            del graph_outputs

        with torch.cuda.stream(bg_stream):
            bg_buf = (torch.ones(
                (64 * 1024 * 1024, ), dtype=torch.float32, device="cuda")
                      if rank == 0 else None)
        with torch.cuda.stream(main_stream):
            delay_lhs = (torch.randn(
                (4096, 4096), dtype=torch.float16, device="cuda")
                         if rank == 1 else None)
            delay_rhs = (torch.randn(
                (4096, 4096), dtype=torch.float16, device="cuda")
                         if rank == 1 else None)
        torch.cuda.synchronize()

        m_rows, n_cols = residual_input.shape
        sf_cols = n_cols // 16
        ref_sf = (_unswizzle_fp4_scale(ref_outputs[1], m_rows)
                  if is_nvfp4 else None)
        ref_nvfp4_decoded = (_dequant_nvfp4(ref_outputs[0], ref_outputs[1],
                                            scale) if is_nvfp4 else None)
        first_error = None
        for _ in range(150):
            if rank == 1:
                with torch.cuda.stream(main_stream):
                    for _ in range(3):
                        _ = torch.matmul(delay_lhs, delay_rhs)
            with torch.cuda.stream(main_stream):
                graph.replay()
            if rank == 0:
                with torch.cuda.stream(bg_stream):
                    for _ in range(4):
                        bg_buf.mul_(1.00001)
            torch.cuda.synchronize()
            if first_error is None:
                try:
                    torch.testing.assert_close(captured_outputs[-1],
                                               ref_outputs[-1],
                                               atol=5e-1,
                                               rtol=1e-2)
                    if is_nvfp4:
                        assert ref_sf is not None and ref_nvfp4_decoded is not None
                        cap_sf = _unswizzle_fp4_scale(captured_outputs[1],
                                                      m_rows)
                        sf_diff = (cap_sf[:, :sf_cols].to(torch.int16) -
                                   ref_sf[:, :sf_cols].to(torch.int16)).abs()
                        assert int(sf_diff.max()) <= 1, (
                            f"Rank {rank}: NVFP4 scale mismatch "
                            f"max_ulp_diff={int(sf_diff.max())}")
                        cap_nvfp4_decoded = _dequant_nvfp4(
                            captured_outputs[0], captured_outputs[1], scale)
                        torch.testing.assert_close(cap_nvfp4_decoded,
                                                   ref_nvfp4_decoded,
                                                   atol=1.5,
                                                   rtol=1e-2)
                    else:
                        torch.testing.assert_close(captured_outputs[0],
                                                   ref_outputs[0],
                                                   atol=5e-1,
                                                   rtol=1e-2)
                except AssertionError as exc:
                    first_error = exc
        if first_error is not None:
            raise first_error
    except Exception:
        traceback.print_exc()
        raise
    return True


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason='needs 2 GPUs to run this test')
@pytest.mark.parametrize(
    "dtype,fusion_op",
    [
        pytest.param(torch.float16,
                     AllReduceFusionOp.RESIDUAL_RMS_NORM,
                     id="fp16-rmsnorm"),
        pytest.param(torch.float16,
                     AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_FP8,
                     id="fp16-rmsnorm_quant_fp8"),
        pytest.param(torch.bfloat16,
                     AllReduceFusionOp.RESIDUAL_RMS_NORM,
                     id="bf16-rmsnorm"),
        pytest.param(torch.bfloat16,
                     AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_FP8,
                     id="bf16-rmsnorm_quant_fp8"),
        pytest.param(
            torch.float16,
            AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_NVFP4,
            marks=pytest.mark.skipif(
                getSMVersion() < 100,
                reason="This test is not supported in pre-Blackwell architecture"
            ),
            id="fp16-rmsnorm_quant_nvfp4"),
    ],
)
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_user_buffers_oneshot_finalize_reuse(dtype, fusion_op,
                                             mpi_pool_executor):
    (tensor_parallel_size, lhs_input, full_weight, residual_input, gamma,
     scale) = _make_ar_rmsnorm_inputs(dtype)
    if fusion_op == AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_NVFP4:
        scale = torch.full((1, ), 448.0, dtype=torch.float32)

    results = list(
        mpi_pool_executor.map(
            run_single_rank_oneshot_finalize_reuse,
            *zip(*[(tensor_parallel_size, lhs_input, full_weight,
                    residual_input, gamma, scale, fusion_op)] *
                 tensor_parallel_size)))
    _assert_mpi_results_or_skip(results)


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason='needs 2 GPUs to run this test')
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_backend_passes_are_per_instance(mpi_pool_executor):
    tensor_parallel_size = 2
    results = mpi_pool_executor.map(
        run_single_rank_backend_passes_are_per_instance,
        *zip(*[(tensor_parallel_size, )] * tensor_parallel_size))
    for r in results:
        assert r is True


def _unswizzle_fp4_scale(scale: torch.Tensor, rows: int) -> torch.Tensor:
    # Local import avoids cloudpickle.register_pickle_by_value attempting to pickle torch.ops._Ops.
    import torch as _torch

    padded_rows = fp4_utils.pad_up(rows, 128)
    return _torch.ops.trtllm.block_scale_interleave_reverse(scale.cpu().view(
        padded_rows, -1))[:rows]


def _dequant_nvfp4(e2m1_tensor: torch.Tensor, ufp8_scale_tensor: torch.Tensor,
                   global_scale_tensor: torch.Tensor) -> torch.Tensor:
    # Local import avoids cloudpickle.register_pickle_by_value attempting to pickle torch.ops._Ops.
    import torch as _torch

    return _torch.ops.tensorrt_llm.e2m1_and_ufp8sf_scale_to_float_v2(
        e2m1_tensor.cpu(), ufp8_scale_tensor.cpu(),
        1 / global_scale_tensor.cpu(), 16, 1, True)


def run_single_rank_ar_rms_norm_fp4(tensor_parallel_size,
                                    a,
                                    b,
                                    c,
                                    gamma,
                                    expected_mode=None):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        m_rows, n_cols = c.shape
        if expected_mode is None:
            rank_prereqs = MPI.COMM_WORLD.allgather(
                (bool(ub.ub_supported()), "UB_SKIPMC" in os.environ))
            support_flags = [supported for supported, _ in rank_prereqs]
            if len(set(support_flags)) > 1:
                raise AssertionError(
                    f"Inconsistent ub_supported across ranks: {support_flags}")
            if not support_flags[0]:
                return True
            skipmc_flags = [skipmc for _, skipmc in rank_prereqs]
            if len(set(skipmc_flags)) > 1:
                raise AssertionError(
                    f"Inconsistent UB_SKIPMC across ranks: {skipmc_flags}")
        else:
            skip_tag = _collective_ub_skip_reason(expected_mode,
                                                  tensor_parallel_size, m_rows,
                                                  n_cols)
            if skip_tag is not None:
                return skip_tag
        eps = 1e-5

        ref_residual = a @ b + c
        ref_internal = rms_norm(ref_residual.to(torch.float32), gamma,
                                eps).to(a.dtype)
        internal_global_sf = (448 * 6) / ref_internal.abs().max().float()

        a_partial = torch.chunk(a, tensor_parallel_size, 1)
        b_partial = torch.chunk(b, tensor_parallel_size, 0)

        a_local = a_partial[rank].cuda()
        b_local = b_partial[rank].cuda()
        c = c.cuda()
        gamma = gamma.cuda()
        internal_global_sf = internal_global_sf.cuda()

        ub_size = c.nelement() * c.element_size()
        init_userbuffers_allocator(tensor_parallel_size, rank, ub_size)
        if expected_mode is not None:
            skip_tag = _collective_ub_mc_ready_skip_reason()
            if skip_tag is not None:
                return skip_tag

        ub0_tensor = create_userbuffers_tensor(c.size(), a.dtype)
        hidden = torch.matmul(a_local, b_local, out=ub0_tensor)
        mapping = create_tp_mapping(tensor_parallel_size, rank)
        ar = AllReduce(mapping=mapping, strategy=AllReduceStrategy.UB)
        late_copy = _import_late_copy()
        scale_buf = torch.full_like(internal_global_sf, 1e6)
        late_copy(internal_global_sf, scale_buf, 1000)
        ar_params = AllReduceParams(
            strategy=AllReduceStrategy.UB,
            fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_NVFP4,
            residual=c,
            norm_weight=gamma,
            scale=scale_buf,
            eps=eps)
        warmup_q, warmup_sf, warmup_res = ar.forward(
            hidden, all_reduce_params=ar_params)
        warmup_res = userbuffers_allreduce_finalize(warmup_res, False)
        torch.cuda.synchronize()
        del warmup_q, warmup_sf, warmup_res
        hidden = torch.matmul(a_local, b_local, out=ub0_tensor)
        scale_buf.fill_(1e6)
        torch.cuda.synchronize()
        MPI.COMM_WORLD.barrier()
        ub_kernels = None
        if expected_mode is not None:
            with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                late_copy(internal_global_sf, scale_buf, 2_000_000)
                q_internal, scale_ub, residual = ar.forward(
                    hidden, all_reduce_params=ar_params)
                torch.cuda.synchronize()
            ub_kernels = _profiled_ub_kernels(prof)
            # Run collective residual finalize before any rank-local assertions so a single-rank
            # failure cannot strand peer ranks inside the two-shot res_allgather barrier.
            residual = userbuffers_allreduce_finalize(residual, False)
            torch.cuda.synchronize()
        else:
            # Capture late_copy and ar.forward together so PDL overlap is not
            # masked by eager host launch latency between the two kernels.
            graph = torch.cuda.CUDAGraph()
            capture_stream = torch.cuda.Stream()
            torch.cuda.synchronize()
            with torch.cuda.graph(graph, stream=capture_stream):
                late_copy(internal_global_sf, scale_buf, 2_000_000)
                q_internal, scale_ub, residual = ar.forward(
                    hidden, all_reduce_params=ar_params)
            scale_buf.fill_(1e6)
            torch.cuda.synchronize()
            MPI.COMM_WORLD.barrier()
            with torch.cuda.stream(capture_stream):
                graph.replay()
                residual = userbuffers_allreduce_finalize(residual, False)
            torch.cuda.synchronize()
        if expected_mode == "twoshot":
            assert any("rmsnorm_quant_fp4" in k and "oneshot" not in k
                       for k in ub_kernels), (
                           f"rank {rank} expected two-shot NVFP4 kernel, "
                           f"got {ub_kernels}")
        elif expected_mode == "oneshot":
            assert any("rmsnorm_quant_fp4_oneshot" in k for k in ub_kernels), (
                f"rank {rank} expected oneshot NVFP4 kernel, "
                f"got {ub_kernels}")

        def quant_fp4(x, sf):
            return torch.ops.trtllm.fp4_quantize(x, sf, 16, False)

        ref, ref_sf = quant_fp4(ref_internal.cuda(), internal_global_sf)
        sf_cols = n_cols // 16
        ub_sf = _unswizzle_fp4_scale(scale_ub, m_rows)
        ref_sf_unswizzled = _unswizzle_fp4_scale(ref_sf, m_rows)
        sf_diff = (ub_sf[:, :sf_cols].to(torch.int16) -
                   ref_sf_unswizzled[:, :sf_cols].to(torch.int16)).abs()
        assert int(sf_diff.max()) <= 1, (
            f"rank {rank} FP4 scale byte mismatch (n={n_cols}): "
            f"max_ulp_diff={int(sf_diff.max())}")
        if expected_mode == "twoshot" and ub_sf.shape[1] > sf_cols:
            assert torch.equal(ub_sf[:, sf_cols:],
                               torch.zeros_like(ub_sf[:, sf_cols:]))

        t1 = _dequant_nvfp4(q_internal, scale_ub, internal_global_sf)
        t2 = _dequant_nvfp4(ref, ref_sf, internal_global_sf)
        # FP4 is very sensitive to the value difference. On blackwell, the multimem.ld_reduce
        # instruction generates slight difference.
        torch.testing.assert_close(t1, t2, atol=1.5, rtol=1e-2)

        torch.testing.assert_close(ref_residual,
                                   residual.cpu(),
                                   atol=5e-1,
                                   rtol=1e-2)

    except Exception:
        traceback.print_exc()
        raise
    return True


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason='needs 2 GPUs to run this test')
@pytest.mark.parametrize("mnk_mode", [
    ((256, 512, 256), None),
    ((32, 64, 64), None),
    ((256, 272, 256), "twoshot"),
    ((16, 8208, 64), "twoshot"),
    ((16, 8224, 64), "twoshot"),
    ((6, 8208, 64), "oneshot"),
    ((16, 10240, 64), "twoshot"),
    ((6, 10240, 64), "oneshot"),
],
                         ids=lambda x: f"m{x[0][0]}_n{x[0][1]}_k{x[0][2]}")
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
@skip_pre_blackwell_unittest
def test_user_buffers_ar_rms_norm_fp4(mnk_mode, mpi_pool_executor):
    torch.manual_seed(42)
    tensor_parallel_size = 2
    dtype = torch.float16
    (m, n, k), expected_mode = mnk_mode
    a = torch.randn((m, k), dtype=dtype)
    b = torch.randn((k, n), dtype=dtype)
    c = torch.randn((m, n), dtype=dtype)
    gamma = torch.randn((n), dtype=dtype)

    results = list(
        mpi_pool_executor.map(
            run_single_rank_ar_rms_norm_fp4,
            *zip(*[(tensor_parallel_size, a, b, c, gamma, expected_mode)] *
                 tensor_parallel_size)))
    _assert_mpi_results_or_skip(results)


class UBMMAddModel(nn.Module):

    def __init__(self, tp_size, rank, hidden_size, dtype, eps, norm0_gamma,
                 norm1_gamma, norm2_gamma):
        super().__init__()
        self.tp_size = tp_size
        self.rank = rank
        self.hidden_size = hidden_size
        self.dtype = dtype
        mapping = create_tp_mapping(tp_size, rank)
        self.ar_0 = AllReduce(mapping=mapping).cuda()
        self.ar_1 = AllReduce(mapping=mapping).cuda()
        self.ar_2 = AllReduce(mapping=mapping).cuda()
        self.norm0 = RMSNorm(hidden_size=hidden_size, eps=eps,
                             dtype=dtype).cuda()
        self.norm1 = RMSNorm(hidden_size=hidden_size, eps=eps,
                             dtype=dtype).cuda()
        self.norm2 = RMSNorm(hidden_size=hidden_size, eps=eps,
                             dtype=dtype).cuda()
        self.norm0.weight.data.copy_(norm0_gamma)
        self.norm1.weight.data.copy_(norm1_gamma)
        self.norm2.weight.data.copy_(norm2_gamma)

    def forward(self, mm0_input_0, mm0_input_1, mm1_input_0, mm1_input_1,
                residual_0, residual_1):
        mm0_output = torch.matmul(mm0_input_0, mm0_input_1)
        ar0_output = self.ar_0(mm0_output)
        ar0_add = ar0_output + residual_0
        norm0_output = self.norm0(ar0_add)

        mm1_output = torch.matmul(mm1_input_0, mm1_input_1)
        ar1_output = self.ar_1(mm1_output)
        ar1_add = ar1_output + residual_1
        norm1_output = self.norm1(ar1_add)
        sum = norm0_output + norm1_output
        ar2_output = self.ar_2(sum)
        ar2_add = ar2_output + ar1_add
        return self.norm2(ar2_add)


def run_single_rank_ub_mm_add_pass(tensor_parallel_size, num_tokens,
                                   hidden_size, dtype, norm0_gamma, norm1_gamma,
                                   norm2_gamma):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        support = ub.ub_supported()
        if not support:
            return True

        eps = 1e-6

        mm0_input_0 = torch.randn((num_tokens, hidden_size), dtype=dtype).cuda()
        mm0_input_1 = torch.randn((hidden_size, hidden_size),
                                  dtype=dtype).cuda()
        mm1_input_0 = torch.randn((num_tokens, hidden_size), dtype=dtype).cuda()
        mm1_input_1 = torch.randn((hidden_size, hidden_size),
                                  dtype=dtype).cuda()
        residual_0 = torch.randn((num_tokens, hidden_size), dtype=dtype).cuda()
        residual_1 = torch.randn((num_tokens, hidden_size), dtype=dtype).cuda()

        ub_size = mm0_input_0.nelement() * mm0_input_0.element_size()
        init_userbuffers_allocator(tensor_parallel_size, rank, ub_size)
        model = UBMMAddModel(tensor_parallel_size, rank, hidden_size, dtype,
                             eps, norm0_gamma, norm1_gamma, norm2_gamma)
        backend = Backend(enable_inductor=False,
                          enable_userbuffers=True,
                          mapping=create_tp_mapping(tensor_parallel_size, rank))
        model_opt = torch.compile(model, backend=backend, fullgraph=True)
        with torch.inference_mode(), nccl_window_tensor_scope(
            (mm0_input_0, mm0_input_1, mm1_input_0, mm1_input_1, residual_0,
             residual_1)) as scope:
            output_fused = model_opt(mm0_input_0, mm0_input_1, mm1_input_0,
                                     mm1_input_1, residual_0, residual_1)
            torch.cuda.synchronize()
            del output_fused
            # Run twice
            output_fused = model_opt(mm0_input_0, mm0_input_1, mm1_input_0,
                                     mm1_input_1, residual_0, residual_1)
            torch.cuda.synchronize()
            output_ref = model(mm0_input_0, mm0_input_1, mm1_input_0,
                               mm1_input_1, residual_0, residual_1)
            scope.escape((output_fused, output_ref))
        # Assert the exact named pass totals rather than the raw fixed-point
        # trace in backend.match_count. This is still an intentional tripwire
        # for optimizer changes, but on semantic pass names instead of
        # pass-manager bookkeeping zeros.
        _assert_match_counts(
            backend, {
                "ar_residual_norm": 3,
                "ar_residual_norm_quant": 0,
                "ub_convert_supported_ar_to_ub:allreduce": 0,
                "ub_prologue:allreduce": 0,
                "ub_finalize:allreduce": 0,
                "insert_copy_for_graph_output:allreduce": 0,
                "ub_convert_supported_ar_to_ub:tunable_allreduce": 0,
                "ub_prologue:tunable_allreduce": 0,
                "ub_finalize:tunable_allreduce": 0,
                "insert_copy_for_graph_output:tunable_allreduce": 0,
                "ub_convert_supported_ar_to_ub:autotuned_allreduce": 3,
                "ub_prologue:autotuned_allreduce": 3,
                "ub_finalize:autotuned_allreduce": 1,
                "insert_copy_for_graph_output:autotuned_allreduce": 1,
                "add_norm_fallback": 0,
            })
        torch.cuda.synchronize()

        if rank == 0:
            torch.testing.assert_close(output_fused,
                                       output_ref,
                                       atol=6e-1,
                                       rtol=1e-2)
    except Exception:
        traceback.print_exc()

        return False
    return True


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason='needs 2 GPUs to run this test')
@pytest.mark.parametrize("hidden", [512, 32], ids=lambda x: f"_hidden{x}")
@pytest.mark.parametrize("tokens", [256, 16], ids=lambda x: f"_tokens{x}")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16],
                         ids=lambda x: "fp16" if x == torch.float16 else "bf16")
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_user_buffers_mm_add_prologue(hidden, tokens, dtype, mpi_pool_executor):
    torch.manual_seed(42)
    tensor_parallel_size = 2

    norm0_gamma = torch.randn((hidden, ), dtype=dtype)
    norm1_gamma = torch.randn((hidden, ), dtype=dtype)
    norm2_gamma = torch.randn((hidden, ), dtype=dtype)

    results = mpi_pool_executor.map(
        run_single_rank_ub_mm_add_pass,
        *zip(*[(tensor_parallel_size, tokens, hidden, dtype, norm0_gamma,
                norm1_gamma, norm2_gamma)] * tensor_parallel_size))
    for r in results:
        assert r is True


class UBFp4TestModel(nn.Module):

    def __init__(self, tp_size, rank, hidden_size, dtype, eps, l0_weight,
                 l0_input_scale, l0_weight_scale1, l0_weight_scale2, l1_weight,
                 l1_input_scale, l1_weight_scale1, l1_weight_scale2, l2_weight,
                 l2_input_scale, l2_weight_scale1, l2_weight_scale2, l3_weight,
                 l3_input_scale, l3_weight_scale1, l3_weight_scale2, l4_weight,
                 l4_input_scale, l4_weight_scale1, l4_weight_scale2,
                 norm0_gamma, norm1_gamma, norm2_gamma):
        super().__init__()
        quant_config = QuantConfig()
        quant_config.quant_algo = QuantAlgo.NVFP4
        quant_config.layer_quant_mode
        self.rank = rank
        self.tp_size = tp_size
        mapping = create_tp_mapping(tp_size, rank)
        self.l0 = Linear(in_features=hidden_size,
                         out_features=hidden_size,
                         bias=False,
                         dtype=dtype,
                         mapping=mapping,
                         tensor_parallel_mode=TensorParallelMode.ROW,
                         quant_config=quant_config,
                         enable_gemm_allreduce_fusion=False).cuda()
        self.l1 = Linear(in_features=hidden_size,
                         out_features=hidden_size,
                         bias=False,
                         dtype=dtype,
                         mapping=mapping,
                         tensor_parallel_mode=TensorParallelMode.COLUMN,
                         quant_config=quant_config,
                         enable_gemm_allreduce_fusion=False).cuda()
        self.l2 = Linear(in_features=hidden_size,
                         out_features=hidden_size,
                         bias=False,
                         dtype=dtype,
                         mapping=mapping,
                         tensor_parallel_mode=TensorParallelMode.ROW,
                         quant_config=quant_config,
                         enable_gemm_allreduce_fusion=False).cuda()
        self.l3 = Linear(in_features=hidden_size,
                         out_features=hidden_size,
                         bias=False,
                         dtype=dtype,
                         mapping=mapping,
                         tensor_parallel_mode=TensorParallelMode.COLUMN,
                         quant_config=quant_config,
                         enable_gemm_allreduce_fusion=False).cuda()
        self.l4 = Linear(in_features=hidden_size,
                         out_features=hidden_size,
                         bias=False,
                         dtype=dtype,
                         mapping=mapping,
                         tensor_parallel_mode=TensorParallelMode.ROW,
                         quant_config=quant_config,
                         enable_gemm_allreduce_fusion=False).cuda()
        self.norm0 = RMSNorm(hidden_size=hidden_size, eps=eps,
                             dtype=dtype).cuda()
        self.norm1 = RMSNorm(hidden_size=hidden_size, eps=eps,
                             dtype=dtype).cuda()
        self.norm2 = RMSNorm(hidden_size=hidden_size, eps=eps,
                             dtype=dtype).cuda()

        self.l0.load_weights([
            dict(weight=l0_weight,
                 input_scale=1.0 / l0_input_scale,
                 weight_scale=l0_weight_scale1,
                 weight_scale_2=1.0 / l0_weight_scale2)
        ])
        self.l1.load_weights([
            dict(weight=l1_weight,
                 input_scale=1.0 / l1_input_scale,
                 weight_scale=l1_weight_scale1,
                 weight_scale_2=1.0 / l1_weight_scale2)
        ])
        self.l2.load_weights([
            dict(weight=l2_weight,
                 input_scale=1.0 / l2_input_scale,
                 weight_scale=l2_weight_scale1,
                 weight_scale_2=1.0 / l2_weight_scale2)
        ])
        self.l3.load_weights([
            dict(weight=l3_weight,
                 input_scale=1.0 / l3_input_scale,
                 weight_scale=l3_weight_scale1,
                 weight_scale_2=1.0 / l3_weight_scale2)
        ])
        self.l4.load_weights([
            dict(weight=l4_weight,
                 input_scale=1.0 / l4_input_scale,
                 weight_scale=l4_weight_scale1,
                 weight_scale_2=1.0 / l4_weight_scale2)
        ])
        self.norm0.weight.data.copy_(norm0_gamma)
        self.norm1.weight.data.copy_(norm1_gamma)
        self.norm2.weight.data.copy_(norm2_gamma)
        torch.cuda.current_stream().synchronize()

    def forward(self, input):
        local = torch.chunk(input, self.tp_size,
                            1)[self.rank].contiguous()  # [token, hidden/tp]
        hidden0 = self.l0(
            local
        )  # [token, hidden/tp] * [hidden/tp, hidden] -> [token, hidden], row parallel
        hidden1 = hidden0 + input  # [token, hidden]
        norm0 = self.norm0(hidden1)  # [token, hidden]
        hidden2 = self.l1(
            norm0
        )  # [token, hidden] * [hidden, hidden/tp] -> [token, hidden/tp], col parallel, no gather
        hidden3 = self.l2(
            hidden2
        )  # # [token, hidden/tp] * [hidden/tp, hidden] -> [token, hidden], row parallel
        hidden4 = hidden3 + hidden1
        norm1 = self.norm1(hidden4)
        hidden5 = self.l3(
            norm1
        )  # [token, hidden] * [hidden, hidden/tp] -> [token, hidden/tp], col parallel, no gather
        hidden6 = self.l4(
            hidden5
        )  # # [token, hidden/tp] * [hidden/tp, hidden] -> [token, hidden], row parallel
        hidden7 = hidden6 + hidden4
        res = self.norm2(hidden7)
        return res


def run_single_rank_ub_pass_fp4(
        tensor_parallel_size, input, l0_weight, l0_input_scale, l0_weight_scale,
        l1_weight, l1_input_scale, l1_weight_scale, l2_weight, l2_input_scale,
        l2_weight_scale, l3_weight, l3_input_scale, l3_weight_scale, l4_weight,
        l4_input_scale, l4_weight_scale, norm0_gamma, norm1_gamma, norm2_gamma):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        support = ub.ub_supported()
        if not support:
            return True

        eps = 1e-5
        hidden_size = input.size(-1)
        dtype = input.dtype
        input = input.cuda()
        ub_size = input.nelement() * input.element_size()
        init_userbuffers_allocator(tensor_parallel_size, rank, ub_size)

        def quant_fp4(x, sf):
            return torch.ops.trtllm.fp4_quantize(x, sf, 16, False)

        l0_weight, l0_weight_scale1 = quant_fp4(l0_weight.cuda(),
                                                l0_weight_scale.cuda())
        l1_weight, l1_weight_scale1 = quant_fp4(l1_weight.cuda(),
                                                l1_weight_scale.cuda())
        l2_weight, l2_weight_scale1 = quant_fp4(l2_weight.cuda(),
                                                l2_weight_scale.cuda())
        l3_weight, l3_weight_scale1 = quant_fp4(l3_weight.cuda(),
                                                l3_weight_scale.cuda())
        l4_weight, l4_weight_scale1 = quant_fp4(l4_weight.cuda(),
                                                l4_weight_scale.cuda())

        l0_weight_scale_block_unswizzled = _unswizzle_fp4_scale(
            l0_weight_scale1, hidden_size)
        l1_weight_scale_block_unswizzled = _unswizzle_fp4_scale(
            l1_weight_scale1, hidden_size)
        l2_weight_scale_block_unswizzled = _unswizzle_fp4_scale(
            l2_weight_scale1, hidden_size)
        l3_weight_scale_block_unswizzled = _unswizzle_fp4_scale(
            l3_weight_scale1, hidden_size)
        l4_weight_scale_block_unswizzled = _unswizzle_fp4_scale(
            l4_weight_scale1, hidden_size)

        model = UBFp4TestModel(
            tensor_parallel_size, rank, hidden_size, dtype, eps, l0_weight,
            l0_input_scale,
            l0_weight_scale_block_unswizzled.view(torch.float8_e4m3fn),
            l0_weight_scale, l1_weight, l1_input_scale,
            l1_weight_scale_block_unswizzled.view(torch.float8_e4m3fn),
            l1_weight_scale, l2_weight, l2_input_scale,
            l2_weight_scale_block_unswizzled.view(torch.float8_e4m3fn),
            l2_weight_scale, l3_weight, l3_input_scale,
            l3_weight_scale_block_unswizzled.view(torch.float8_e4m3fn),
            l3_weight_scale, l4_weight, l4_input_scale,
            l4_weight_scale_block_unswizzled.view(torch.float8_e4m3fn),
            l4_weight_scale, norm0_gamma, norm1_gamma, norm2_gamma)

        backend = Backend(enable_inductor=False,
                          enable_userbuffers=True,
                          mapping=create_tp_mapping(tensor_parallel_size, rank))
        model_opt = torch.compile(model, backend=backend, fullgraph=True)
        with torch.inference_mode(), nccl_window_tensor_scope(input) as scope:
            output_ref = scope.escape(model(input))
            output_fused = scope.escape(model_opt(input))

        # Assert the exact named pass totals rather than the raw fixed-point
        # trace in backend.match_count. This is still an intentional tripwire
        # for optimizer changes, but on semantic pass names instead of
        # pass-manager bookkeeping zeros.
        _assert_match_counts(
            backend, {
                "ar_residual_norm": 3,
                "ar_residual_norm_quant": 2,
                "ub_convert_supported_ar_to_ub:allreduce": 0,
                "ub_prologue:allreduce": 0,
                "ub_finalize:allreduce": 0,
                "insert_copy_for_graph_output:allreduce": 0,
                "ub_convert_supported_ar_to_ub:tunable_allreduce": 0,
                "ub_prologue:tunable_allreduce": 0,
                "ub_finalize:tunable_allreduce": 0,
                "insert_copy_for_graph_output:tunable_allreduce": 0,
                "ub_convert_supported_ar_to_ub:autotuned_allreduce": 3,
                "ub_prologue:autotuned_allreduce": 3,
                "ub_finalize:autotuned_allreduce": 2,
                "insert_copy_for_graph_output:autotuned_allreduce": 1,
                "add_norm_fallback": 0,
            })
        torch.cuda.synchronize()
        torch.testing.assert_close(output_fused,
                                   output_ref,
                                   atol=1.6,
                                   rtol=1e-2)
    except Exception:
        traceback.print_exc()

        return False
    return True


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason='needs 2 GPUs to run this test')
@pytest.mark.parametrize("hidden", [512, 128], ids=lambda x: f"_hidden{x}")
@pytest.mark.parametrize("tokens", [256, 16], ids=lambda x: f"_tokens{x}")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16],
                         ids=lambda x: "fp16" if x == torch.float16 else "bf16")
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
@skip_pre_blackwell_unittest
def test_user_buffers_fp4_pass(hidden, tokens, dtype, mpi_pool_executor):
    torch.manual_seed(43)
    tensor_parallel_size = 2

    eps = 1e-5

    input = torch.randn((tokens, hidden), dtype=dtype) * 0.05
    l0_weight = torch.randn((hidden, hidden), dtype=dtype) * 0.05
    l1_weight = torch.randn((hidden, hidden), dtype=dtype) * 0.05
    l2_weight = torch.randn((hidden, hidden), dtype=dtype) * 0.05
    l3_weight = torch.randn((hidden, hidden), dtype=dtype) * 0.05
    l4_weight = torch.randn((hidden, hidden), dtype=dtype) * 0.05
    norm0_gamma = torch.randn((hidden, ), dtype=dtype)
    norm1_gamma = torch.randn((hidden, ), dtype=dtype)
    norm2_gamma = torch.randn((hidden, ), dtype=dtype)

    def fp4_scale(x):
        return (448 * 6) / x.abs().max().float()

    input_scale = fp4_scale(input)
    l0_weight_scale = fp4_scale(l0_weight)
    l1_weight_scale = fp4_scale(l1_weight)
    l2_weight_scale = fp4_scale(l2_weight)
    l3_weight_scale = fp4_scale(l3_weight)
    l4_weight_scale = fp4_scale(l4_weight)

    l1_residual = input @ l0_weight.t() + input
    l0_res = rms_norm(l1_residual, norm0_gamma, eps).to(dtype)
    l0_res_scale = fp4_scale(l0_res)

    l1_res = l0_res @ l1_weight.t()
    l1_res_scale = fp4_scale(l1_res)
    l2_residual = l1_res @ l2_weight.t() + l1_residual
    l2_res = rms_norm(l2_residual, norm1_gamma, eps).to(dtype)
    l2_res_scale = fp4_scale(l2_res)
    l3_res = l2_res @ l3_weight.t()
    l3_res_scale = fp4_scale(l3_res)

    results = mpi_pool_executor.map(
        run_single_rank_ub_pass_fp4,
        *zip(*[(tensor_parallel_size, input, l0_weight, input_scale,
                l0_weight_scale, l1_weight, l0_res_scale, l1_weight_scale,
                l2_weight, l1_res_scale, l2_weight_scale, l3_weight,
                l2_res_scale, l3_weight_scale, l4_weight, l3_res_scale,
                l4_weight_scale, norm0_gamma, norm1_gamma, norm2_gamma)] *
             tensor_parallel_size))
    for r in results:
        assert r is True
