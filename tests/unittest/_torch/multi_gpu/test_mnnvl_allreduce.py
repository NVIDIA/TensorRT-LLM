# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
import pickle
import sys
import traceback

import cloudpickle
import pytest
import torch
from mpi4py import MPI
from utils.util import skip_pre_blackwell

import tensorrt_llm
from tensorrt_llm._torch.distributed import (AllReduce, AllReduceFusionOp,
                                             AllReduceParams)
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(
    cloudpickle.dumps,
    cloudpickle.loads,
    pickle.HIGHEST_PROTOCOL,
)

# needed since we reuse the mpi executor pool, first test running will leak a thread
pytestmark = pytest.mark.threadleak(enabled=False)

SEQ_LEN_CASES = (
    (1, ),
    (4, ),
    (15, ),
    (32, ),
    (128, ),
    (31, 11, 27, 4),  # Switching one/two shot in MNNVL
    (12, 2048),  # reallocate workspace in MNNVL
)
HIDDEN_SIZES = (8, 2880, 7168, 7176, 8192, 16384)
DTYPES = (torch.bfloat16, )
FUSION_CASES = (True, False)
QUANT_DTYPES = (torch.float16, torch.bfloat16)
QUANT_HIDDEN_SIZE = 2880
# Quant fusion uses tp=2 and 2-byte inputs in this test. The first two shapes
# cover one-shot and two-shot at the same real hidden size; the wide hidden-size
# case also crosses the two-shot threshold while keeping the fused RMSNorm stage
# on the CGA grid-policy path.
QUANT_SHAPE_CASES = (
    pytest.param(16, 2880, id="oneshot_m16_n2880"),
    pytest.param(2048, 2880, id="twoshot_m2048_n2880"),
    pytest.param(32, 16384, id="twoshot_cga_m32_n16384"),
)
QUANT_FUSION_OPS = (
    pytest.param(AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_FP8,
                 id="residual_rms_norm_quant_fp8"),
    pytest.param(AllReduceFusionOp.RESIDUAL_RMS_NORM_OUT_QUANT_FP8,
                 id="residual_rms_norm_out_quant_fp8"),
    pytest.param(AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_NVFP4,
                 id="residual_rms_norm_quant_nvfp4",
                 marks=skip_pre_blackwell),
    pytest.param(AllReduceFusionOp.RESIDUAL_RMS_NORM_OUT_QUANT_NVFP4,
                 id="residual_rms_norm_out_quant_nvfp4",
                 marks=skip_pre_blackwell),
)


def _seq_len_id(seq_len: tuple[int, ...]):
    return f"seqlen:{list(seq_len)}"


def _dtype_id(dtype: torch.dtype):
    return f"dtype:{torch.finfo(dtype).dtype}"


def rms_norm(x: torch.Tensor, weight: torch.Tensor = None, eps: float = 1e-6):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight
    return y


def fp8_quant(input: torch.Tensor, scale: torch.Tensor):
    finfo = torch.finfo(torch.float8_e4m3fn)
    inv_scale = scale.reciprocal()
    qinput = (input.float() * inv_scale).clamp(min=finfo.min, max=finfo.max)
    return qinput.to(torch.float8_e4m3fn)


def dequant(input: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype):
    return (input.to(torch.float32) * scale).to(dtype)


def dequant_nvfp4(quant: torch.Tensor, scale_out: torch.Tensor,
                  global_scale: torch.Tensor):
    import torch
    return torch.ops.tensorrt_llm.e2m1_and_ufp8sf_scale_to_float_v2(
        quant.cpu(), scale_out.cpu(), 1 / global_scale.cpu(), 16, 1, True)


def check_quant_accuracy(a: torch.Tensor, b: torch.Tensor, atol: float,
                         rtol: float, percent: float):
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    a = a.to(torch.float32)
    b = b.to(torch.float32)
    left = torch.abs(a - b)
    right = atol + rtol * torch.abs(b)
    count = torch.sum(left > right)
    mismatch_percent = float(count / a.numel())
    if not mismatch_percent < 1 - percent:
        raise AssertionError(
            f"Mismatch percentage is {mismatch_percent:f} for rtol {rtol:f}")


def fp4_quantize(input: torch.Tensor, scale: torch.Tensor):
    import torch
    return torch.ops.trtllm.fp4_quantize(input, scale, 16, False)


def fp8_quantize_1x128_ue8m0(input: torch.Tensor):
    # The function-local import keeps `torch` out of this function's globals:
    # cloudpickle would otherwise try to pickle the `torch.ops` module instance
    # by value ("cannot pickle '_Ops' object"), same as in fp4_quantize above.
    import torch
    return torch.ops.trtllm.fp8_quantize_1x128_cutedsl_ue8m0(input)


def mnnvl_fusion_fake_signature(input: torch.Tensor,
                                norm_weight: torch.Tensor,
                                eps: float,
                                fusion_op: int,
                                residual: torch.Tensor = None,
                                quant_rows: int = 0):
    """(shape, dtype, stride) of each output of the registered fake (meta) kernel of trtllm::mnnvl_fusion_allreduce.

    The meta kernel must describe the real op's outputs exactly; it is what torch.compile and the fake-tensor
    propagation see. Function-local imports, as in fp8_quantize_1x128_ue8m0 above.
    """
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode() as mode:
        outputs = torch.ops.trtllm.mnnvl_fusion_allreduce(
            mode.from_tensor(input), mode.from_tensor(norm_weight),
            None if residual is None else mode.from_tensor(residual), eps,
            torch.empty((3, 1), dtype=input.dtype, device=input.device),
            torch.empty((12, ), dtype=torch.uint32,
                        device=input.device), True, None, int(fusion_op),
            int(quant_rows))
    return [(tuple(o.shape), o.dtype, o.stride()) for o in outputs]


def run_single_rank(
    tensor_parallel_size,
    single_rank_forward_func,
    input_list,
    residual_list,
    norm_weight,
    eps,
    hidden_size,
    dtype,
    fused_add_norm,
    reference_output_list,
    strategy,
):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        single_rank_forward_func(
            input_list,
            residual_list,
            norm_weight,
            eps,
            hidden_size,
            dtype,
            tensor_parallel_size,
            rank,
            fused_add_norm,
            reference_output_list,
            strategy,
        )
    except Exception:
        traceback.print_exc()
        raise
    return True


def run_quant_single_rank(
    tensor_parallel_size,
    single_rank_forward_func,
    input,
    residual,
    norm_weight,
    scale,
    eps,
    dtype,
    fusion_op,
    reference_norm,
    reference_residual,
):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        single_rank_forward_func(input, residual, norm_weight, scale, eps,
                                 dtype, tensor_parallel_size, rank, fusion_op,
                                 reference_norm, reference_residual)
    except Exception:
        traceback.print_exc()
        raise
    return True


def run_reject_single_rank(tensor_parallel_size, single_rank_forward_func,
                           input, residual, norm_weight, scale):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        single_rank_forward_func(input, residual, norm_weight, scale,
                                 tensor_parallel_size, rank)
    except Exception:
        traceback.print_exc()
        raise
    return True


@torch.inference_mode()
def mnnvl_quant_fusion_forward(
    input: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
    dtype: torch.dtype,
    tensor_parallel_size: int,
    tensor_parallel_rank: int,
    fusion_op: AllReduceFusionOp,
    reference_norm: torch.Tensor,
    reference_residual: torch.Tensor,
):
    input = input.cuda()
    residual = residual.cuda()
    norm_weight = norm_weight.cuda()
    scale = scale.cuda()
    reference_norm = reference_norm.cuda()
    reference_residual = reference_residual.cuda()

    os.environ["TLLM_TEST_MNNVL"] = "1"
    MPI.COMM_WORLD.barrier()

    allreduce = AllReduce(
        mapping=Mapping(
            world_size=tensor_parallel_size,
            tp_size=tensor_parallel_size,
            rank=tensor_parallel_rank,
        ),
        strategy=AllReduceStrategy.MNNVL,
        dtype=dtype,
    )

    output = allreduce(
        input,
        all_reduce_params=AllReduceParams(
            fusion_op=fusion_op,
            residual=residual,
            norm_weight=norm_weight,
            scale=scale,
            eps=eps,
        ),
    )

    if fusion_op == AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_FP8:
        quant_out, residual_out = output
        calc_output = dequant(quant_out, scale, dtype)
        ref_output = dequant(fp8_quant(reference_norm, scale), scale, dtype)
    elif fusion_op == AllReduceFusionOp.RESIDUAL_RMS_NORM_OUT_QUANT_FP8:
        norm_out, quant_out, residual_out = output
        torch.testing.assert_close(norm_out,
                                   reference_norm,
                                   rtol=0.05,
                                   atol=0.15)
        calc_output = dequant(quant_out, scale, dtype)
        ref_output = dequant(fp8_quant(reference_norm, scale), scale, dtype)
    elif fusion_op == AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_NVFP4:
        quant_out, scale_out, residual_out = output
        ref_quant, ref_scale_out = fp4_quantize(reference_norm.clone(), scale)
        calc_output = dequant_nvfp4(quant_out, scale_out, scale).cuda()
        ref_output = dequant_nvfp4(ref_quant, ref_scale_out, scale).cuda()
    else:
        norm_out, quant_out, scale_out, residual_out = output
        torch.testing.assert_close(norm_out,
                                   reference_norm,
                                   rtol=0.05,
                                   atol=0.15)
        ref_quant, ref_scale_out = fp4_quantize(reference_norm.clone(), scale)
        calc_output = dequant_nvfp4(quant_out, scale_out, scale).cuda()
        ref_output = dequant_nvfp4(ref_quant, ref_scale_out, scale).cuda()

    check_quant_accuracy(calc_output,
                         ref_output,
                         atol=0.05,
                         rtol=0.15,
                         percent=0.99)
    torch.testing.assert_close(residual_out,
                               reference_residual,
                               rtol=0.05,
                               atol=0.15)


@torch.inference_mode()
def mnnvl_nvfp4_reject_fp32_forward(
    input: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    scale: torch.Tensor,
    tensor_parallel_size: int,
    tensor_parallel_rank: int,
):
    input = input.cuda()
    residual = residual.cuda()
    norm_weight = norm_weight.cuda()
    scale = scale.cuda()

    os.environ["TLLM_TEST_MNNVL"] = "1"
    MPI.COMM_WORLD.barrier()

    allreduce = AllReduce(
        mapping=Mapping(
            world_size=tensor_parallel_size,
            tp_size=tensor_parallel_size,
            rank=tensor_parallel_rank,
        ),
        strategy=AllReduceStrategy.MNNVL,
        dtype=torch.float32,
    )

    with pytest.raises(RuntimeError,
                       match="NVFP4 quantization requires FP16 or BF16"):
        allreduce(
            input,
            all_reduce_params=AllReduceParams(
                fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_NVFP4,
                residual=residual,
                norm_weight=norm_weight,
                scale=scale,
                eps=1e-5,
            ),
        )


@torch.inference_mode()
def row_linear_residual_norm_fusion_forward(
    x_list: list[torch.Tensor],
    residual_list: list[torch.Tensor],
    norm_weight: torch.Tensor,
    eps: float,
    hidden_size: int,
    dtype: torch.dtype,
    tensor_parallel_size: int,
    tensor_parallel_rank: int,
    fusion: bool,
    reference_output_list: list[tuple[torch.Tensor, ...]],
    strategy: AllReduceStrategy,
):

    # Move all tensors to GPU
    x_list = [x.cuda() for x in x_list]
    residual_list = [residual.cuda() for residual in residual_list]
    norm_weight = norm_weight.cuda()
    reference_output_list = [
        tuple(t.cuda() for t in ref_output)
        for ref_output in reference_output_list
    ]

    if strategy == AllReduceStrategy.NCCL_SYMMETRIC:
        os.environ.pop("TLLM_TEST_MNNVL", None)
    elif strategy == AllReduceStrategy.MNNVL:
        os.environ["TLLM_TEST_MNNVL"] = "1"

    MPI.COMM_WORLD.barrier()

    # Create a single AllReduce instance to be reused for all sequence lengths
    allreduce = AllReduce(
        mapping=Mapping(
            world_size=tensor_parallel_size,
            tp_size=tensor_parallel_size,
            rank=tensor_parallel_rank,
        ),
        strategy=strategy,
        dtype=dtype,
    )

    # Since all the modules here are provided by TRT-LLM,
    # so it has to be fullgraph compatible
    def func(input, residual, norm_weight, eps, enable_fusion):
        if enable_fusion:
            output, residual = allreduce(
                input,
                all_reduce_params=AllReduceParams(
                    fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM,
                    residual=residual,
                    norm_weight=norm_weight,
                    eps=eps,
                ),
            )
            return (output, residual)
        else:
            output = allreduce(input)
            return (output, )

    try:
        # Process each sequence length using the same AllReduce instance
        for i, (x, residual, reference_output) in enumerate(
                zip(x_list, residual_list, reference_output_list)):
            output = func(x.clone(), residual.clone(), norm_weight, eps, fusion)

            torch.testing.assert_close(
                output[0],
                reference_output[0],
                rtol=0.05,
                atol=0.15,
            )

            if fusion:
                torch.testing.assert_close(
                    output[1],
                    reference_output[1],
                    rtol=0.05,
                    atol=0.15,
                )
    finally:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _run_row_linear_residual_norm_fusion(seq_len, hidden_size, dtype, strategy,
                                         fusion, mpi_pool_executor):
    torch.manual_seed(42)
    tensor_parallel_size = mpi_pool_executor.num_workers

    # Create norm_weight once (same for all sequence lengths)
    norm_weight = torch.randn((hidden_size, ), dtype=dtype)
    eps = 1e-5

    # Create lists of tensors for each sequence length
    x_list = []
    residual_list = []
    reference_output_list = []

    for seq_len_val in seq_len:
        x = torch.randn((tensor_parallel_size, seq_len_val, hidden_size),
                        dtype=dtype)
        residual = torch.randn((seq_len_val, hidden_size), dtype=dtype)
        reference_output = (torch.sum(x, dim=0), )
        if fusion:
            residual_out = reference_output[0] + residual
            reference_output = (rms_norm(residual_out.to(torch.float32),
                                         norm_weight,
                                         eps).to(dtype), residual_out)

        x_list.append(x)
        residual_list.append(residual)
        reference_output_list.append(reference_output)

    results = mpi_pool_executor.map(
        run_single_rank,
        *zip(*[
            (
                tensor_parallel_size,
                row_linear_residual_norm_fusion_forward,
                [x[i, :, :] for x in x_list
                 ],  # Extract the i-th rank's data from each sequence length
                residual_list,
                norm_weight,
                eps,
                hidden_size,
                dtype,
                fusion,
                reference_output_list,
                strategy,
            ) for i in range(tensor_parallel_size)
        ]),
    )
    for r in results:
        assert r is True


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason="needs 2 GPUs to run this test")
@pytest.mark.parametrize("seq_len", SEQ_LEN_CASES, ids=_seq_len_id)
@pytest.mark.parametrize("hidden_size",
                         HIDDEN_SIZES,
                         ids=lambda x: f"hidden:{x}")
@pytest.mark.parametrize("dtype", DTYPES, ids=_dtype_id)
@pytest.mark.parametrize("fusion", FUSION_CASES, ids=["fusion", "no_fusion"])
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_mnnvl_row_linear_residual_norm_fusion(seq_len, hidden_size, dtype,
                                               fusion, mpi_pool_executor):
    _run_row_linear_residual_norm_fusion(seq_len, hidden_size, dtype,
                                         AllReduceStrategy.MNNVL, fusion,
                                         mpi_pool_executor)


def _make_quant_scale(reference_norm: torch.Tensor,
                      fusion_op: AllReduceFusionOp) -> torch.Tensor:
    amax = reference_norm.abs().max().float().clamp_min(1e-6)
    if fusion_op in (AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_NVFP4,
                     AllReduceFusionOp.RESIDUAL_RMS_NORM_OUT_QUANT_NVFP4):
        return ((448 * 6) / amax).to(torch.float32)
    return (amax / 448).to(torch.float32)


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason="needs 2 GPUs to run this test")
@pytest.mark.parametrize("seq_len, hidden_size", QUANT_SHAPE_CASES)
@pytest.mark.parametrize("dtype", QUANT_DTYPES, ids=_dtype_id)
@pytest.mark.parametrize("fusion_op", QUANT_FUSION_OPS)
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_mnnvl_quant_fusion(seq_len, hidden_size, dtype, fusion_op,
                            mpi_pool_executor):
    torch.manual_seed(42)
    tensor_parallel_size = mpi_pool_executor.num_workers
    eps = 1e-5

    x = torch.randn((tensor_parallel_size, seq_len, hidden_size), dtype=dtype)
    residual = torch.randn((seq_len, hidden_size), dtype=dtype)
    norm_weight = torch.randn((hidden_size, ), dtype=dtype)
    reference_residual = torch.sum(x, dim=0) + residual
    reference_norm = rms_norm(reference_residual.to(torch.float32), norm_weight,
                              eps).to(dtype)
    scale = _make_quant_scale(reference_norm, fusion_op)

    results = mpi_pool_executor.map(
        run_quant_single_rank,
        *zip(*[(
            tensor_parallel_size,
            mnnvl_quant_fusion_forward,
            x[i, :, :],
            residual,
            norm_weight,
            scale,
            eps,
            dtype,
            fusion_op,
            reference_norm,
            reference_residual,
        ) for i in range(tensor_parallel_size)]),
    )
    for r in results:
        assert r is True


def run_r128c4_single_rank(tensor_parallel_size, single_rank_forward_func,
                           input, norm_weight, eps):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        single_rank_forward_func(input, norm_weight, eps, tensor_parallel_size,
                                 rank)
    except Exception:
        traceback.print_exc()
        raise
    return True


@torch.inference_mode()
def mnnvl_rmsnorm_fp8_blockscale_r128c4_forward(input: torch.Tensor,
                                                norm_weight: torch.Tensor,
                                                eps: float,
                                                tensor_parallel_size: int,
                                                tensor_parallel_rank: int):
    """The fused R128c4 quant equals fp8_quantize_1x128_cutedsl_ue8m0 of the fused norm, bit for bit."""
    input = input.cuda()
    norm_weight = norm_weight.cuda()
    os.environ["TLLM_TEST_MNNVL"] = "1"
    MPI.COMM_WORLD.barrier()
    allreduce = AllReduce(
        mapping=Mapping(
            world_size=tensor_parallel_size,
            tp_size=tensor_parallel_size,
            rank=tensor_parallel_rank,
        ),
        strategy=AllReduceStrategy.MNNVL,
        dtype=input.dtype,
    )
    norm_out = allreduce(input,
                         all_reduce_params=AllReduceParams(
                             fusion_op=AllReduceFusionOp.RMS_NORM,
                             norm_weight=norm_weight,
                             eps=eps))
    # The fused op allocates its FP8 and scale outputs uninitialized and must write every byte of them, the zero rows
    # that pad M to a multiple of 128 included. Run it once, fill both outputs with 0xFF and free them: the caching
    # allocator hands exactly those blocks (same sizes) to the second run, so a byte the kernel fails to write shows
    # up as 0xFF in the comparison below instead of passing on a recycled zero block.
    fused_params = AllReduceParams(
        fusion_op=AllReduceFusionOp.RMS_NORM_QUANT_FP8_BLOCKSCALE_R128C4,
        norm_weight=norm_weight,
        eps=eps)
    quant_out, scale_out = allreduce(input, all_reduce_params=fused_params)
    quant_out.view(torch.uint8).fill_(0xFF)
    scale_out.fill_(0xFF)
    del quant_out, scale_out
    quant_out, scale_out = allreduce(input, all_reduce_params=fused_params)
    ref_quant, ref_scale = fp8_quantize_1x128_ue8m0(norm_out)
    assert mnnvl_fusion_fake_signature(
        input, norm_weight, eps,
        AllReduceFusionOp.RMS_NORM_QUANT_FP8_BLOCKSCALE_R128C4) == [
            (tuple(o.shape), o.dtype, o.stride())
            for o in (quant_out, scale_out)
        ]
    assert quant_out.dtype == torch.float8_e4m3fn
    assert quant_out.shape == ref_quant.shape
    assert scale_out.dtype == torch.uint8
    assert scale_out.shape == ref_scale.shape
    assert torch.equal(quant_out.view(torch.uint8), ref_quant.view(torch.uint8))
    assert torch.equal(scale_out, ref_scale)


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason="needs 2 GPUs to run this test")
@skip_pre_blackwell
@pytest.mark.parametrize(
    "seq_len, hidden_size",
    (
        # tp=2 at the default 1 MiB threshold: one-shot up to M=73 at 3584,
        # then two-shot + rmsNormLamport (M=74 is the first; the cluster
        # width of each case depends on the SM count of the GPU).
        pytest.param(6, 3584, id="oneshot_m6_n3584"),
        pytest.param(12, 3584, id="oneshot_m12_n3584"),
        pytest.param(48, 3584, id="oneshot_m48_n3584"),
        pytest.param(74, 3584, id="twoshot_first_m74_n3584"),
        pytest.param(96, 3584, id="twoshot_m96_n3584"),
        pytest.param(150, 3584, id="twoshot_m150_n3584"),
        pytest.param(1340, 7168, id="twoshot_m1340_n7168"),
        # Hidden sizes whose default CTAs split a 16-thread quant group
        # (a 72-thread CTA at 2304, a 168-thread one at 10752): the grid must
        # widen the CTAs so a width-16 amax shuffle never straddles two of them.
        pytest.param(6, 2304, id="oneshot_m6_n2304_group16"),
        pytest.param(12, 10752, id="oneshot_m12_n10752_group16"),
    ),
)
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_mnnvl_rmsnorm_fp8_blockscale_r128c4(seq_len, hidden_size,
                                             mpi_pool_executor):
    torch.manual_seed(42)
    tensor_parallel_size = mpi_pool_executor.num_workers
    x = torch.randn((tensor_parallel_size, seq_len, hidden_size),
                    dtype=torch.bfloat16)
    norm_weight = torch.randn((hidden_size, ), dtype=torch.bfloat16)
    results = mpi_pool_executor.map(
        run_r128c4_single_rank,
        *zip(*[(tensor_parallel_size,
                mnnvl_rmsnorm_fp8_blockscale_r128c4_forward, x[i, :, :],
                norm_weight, 1e-6) for i in range(tensor_parallel_size)]),
    )
    for r in results:
        assert r is True


# The merged MoE all-reduce of Kimi K3 reduces [latent rows | shared rows] in one buffer, 3 * M rows of the latent
# width (3584), and quantizes only the first M. (rows, quant_rows) of each case; quant_rows=0 means all rows.
R128C4_ROWS_HIDDEN = 3584
R128C4_ROWS_WORLD = 8
R128C4_ROWS_CASES = tuple(
    pytest.param(3 * m, m, id=f"m{m}")
    for m in (1, 2, 4, 6, 18, 24, 48, 64, 112, 128, 129, 1024)
) + (
    # More than 128 quantized rows out of 3 * 130: the scale buffer spans two 128-row tiles.
    pytest.param(3 * 130, 130, id="quant_rows130_sf2tiles"),
    # quant_rows=0 quantizes every row.
    pytest.param(24, 0, id="quant_rows_default_all"),
)
# Input patterns, applied to the latent rows and to the shared rows alike.
R128C4_ROWS_PATTERNS = ("randn", "zero_blocks", "pow2_amax", "large", "tiny",
                        "latent_large_shared_tiny")
# TRTLLM_MNNVL_AR_ONESHOT_MAX_BYTES of the workers. 3 MiB is the cap of the published Kimi K3 TP8 runs: with 8 ranks
# of 3584 BF16 the merged buffer is one-shot up to M=18 and two-shot above. 0 forces two-shot, 1 GiB forces
# one-shot, for every M.
R128C4_ROWS_ONESHOT_CAPS = (
    pytest.param(3145728, id="cap3MiB"),
    pytest.param(0, id="forced_twoshot"),
    pytest.param(1 << 30, id="forced_oneshot"),
)


def mnnvl_topology_probe(_index):
    """(world size, ranks on this node, number of nodes, visible GPUs, host) of this worker."""
    import socket

    comm = MPI.COMM_WORLD
    local = comm.Split_type(MPI.COMM_TYPE_SHARED)
    local_size = local.Get_size()
    nodes = comm.allreduce(1 if local.Get_rank() == 0 else 0)
    return (comm.Get_size(), local_size, nodes, torch.cuda.device_count(),
            socket.gethostname())


@pytest.fixture(scope="module", params=R128C4_ROWS_ONESHOT_CAPS)
def mnnvl_cap_executor(request):
    """8 MPI workers whose MNNVL one-shot cap is ``request.param``.

    The cap is read once per process (Python import and a C++ static), so every value needs its own workers; the
    workers are spawned with it in their environment, and the rank function asserts that it arrived.
    The test is skipped, never run, unless the pool is exactly 8 ranks on 2 nodes x 4 GPUs or 1 node x 8 GPUs, one
    GPU per rank.
    """
    from mpi4py import MPI as _MPI
    from mpi4py.futures import MPIPoolExecutor

    universe = _MPI.COMM_WORLD.Get_attr(_MPI.UNIVERSE_SIZE)
    if universe is not None and universe < R128C4_ROWS_WORLD:
        pytest.skip(
            f"MPI universe size {universe} is below the {R128C4_ROWS_WORLD} ranks of this test"
        )
    env = {
        "TRTLLM_MNNVL_AR_ONESHOT_MAX_BYTES": str(request.param),
        "TLLM_TEST_MNNVL": "1",
    }
    with MPIPoolExecutor(R128C4_ROWS_WORLD, env=env) as executor:
        probes = set(
            executor.map(mnnvl_topology_probe, range(R128C4_ROWS_WORLD)))
        sizes = {p[:3] for p in probes}
        gpus = min(p[3] for p in probes)
        if len(sizes) != 1:
            pytest.skip(f"workers disagree on the MPI topology: {sizes}")
        world, local_size, nodes = next(iter(sizes))
        if (world, local_size, nodes) not in ((8, 4, 2), (8, 8, 1)):
            pytest.skip(
                f"needs 8 ranks as 2 nodes x 4 GPUs (or 1 x 8), got world={world}, "
                f"ranks per node={local_size}, nodes={nodes}")
        if gpus < local_size:
            pytest.skip(
                f"{local_size} ranks per node but only {gpus} visible GPUs")
        yield executor, request.param


def _r128c4_rows_input(pattern, rows, quant_rows, hidden, gen):
    """Per-rank BF16 [rows, hidden] input of one pattern (latent rows first, then the shared rows)."""
    import torch

    x = torch.randn((rows, hidden), generator=gen, device="cuda")
    q = quant_rows or rows
    if pattern == "zero_blocks":
        blocks = x.view(rows, hidden // 128, 128)
        # A zero 128-block in about a third of the blocks, and a few all-zero rows.
        drop = torch.rand(blocks.shape[:2], generator=gen, device="cuda") < 0.33
        blocks.mul_(~drop.unsqueeze(-1))
        x[::7] = 0
    elif pattern == "pow2_amax":
        # Every element a signed power of two: the amax of each block is exactly a power of two.
        x = torch.sign(x) * torch.exp2(
            torch.floor(torch.log2(x.abs().clamp_min(1e-3))))
    elif pattern == "large":
        x = x * 1e4
    elif pattern == "tiny":
        x = x * 1e-30
    elif pattern == "latent_large_shared_tiny":
        x[:q] *= 1e4
        x[q:] *= 1e-30
    else:
        assert pattern == "randn"
    return x.bfloat16()


@torch.inference_mode()
def mnnvl_residual_quant_r128c4_rows_forward(rows: int, quant_rows: int,
                                             hidden_size: int, eps: float,
                                             one_shot_cap: int,
                                             tensor_parallel_size: int,
                                             patterns: tuple):
    """RESIDUAL_RMS_NORM_QUANT_FP8_BLOCKSCALE_R128C4 equals the merged RESIDUAL_RMS_NORM followed by the standalone
    1x128 quantizer on its first quant_rows normed rows, bit for bit: the FP8 codes, the whole scale buffer (pad rows
    included) and the residual output of every row. Both standalone quantizers are references: the C++
    fp8_quantize_1x128_cutedsl_ue8m0 and the Triton fp8_quantize_1x128_r128c4 with every PDL trigger (the one the
    published TP8 runs use, TRTLLM_K3_QUANT_EARLY_TRIGGER=2)."""
    from tensorrt_llm._torch.distributed import ops as ar_ops
    from tensorrt_llm._torch.modules.kimi_k3_fp8_quant import \
        fp8_quantize_1x128_r128c4

    assert os.environ["TRTLLM_MNNVL_AR_ONESHOT_MAX_BYTES"] == str(one_shot_cap)
    assert ar_ops._MNNVL_ONE_SHOT_THRESHOLD_BYTES == one_shot_cap
    # The task of an executor.map index may run on any worker: the rank is the MPI rank, as in the other tests here.
    tensor_parallel_rank = tensorrt_llm.mpi_rank()
    local = MPI.COMM_WORLD.Split_type(MPI.COMM_TYPE_SHARED)
    local_size = local.Get_size()
    assert local_size <= torch.cuda.device_count()
    torch.cuda.set_device(local.Get_rank())
    os.environ["TLLM_TEST_MNNVL"] = "1"
    quantized_rows = quant_rows or rows
    sf_bytes = (quantized_rows + 127) // 128 * 128 * (
        (hidden_size // 32 + 3) // 4 * 4)
    gen = torch.Generator(device="cuda")
    gen.manual_seed(99)
    norm_weight = (torch.rand(hidden_size, generator=gen, device="cuda") +
                   0.5).bfloat16()
    zero_residual = torch.zeros((rows, hidden_size),
                                dtype=torch.bfloat16,
                                device="cuda")

    MPI.COMM_WORLD.barrier()
    allreduce = AllReduce(
        mapping=Mapping(
            world_size=tensor_parallel_size,
            tp_size=tensor_parallel_size,
            rank=tensor_parallel_rank,
            gpus_per_node=local_size,
        ),
        strategy=AllReduceStrategy.MNNVL,
        dtype=torch.bfloat16,
    )
    merged_params = AllReduceParams(
        fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM,
        residual=zero_residual,
        norm_weight=norm_weight,
        eps=eps)
    fused_params = AllReduceParams(
        fusion_op=AllReduceFusionOp.
        RESIDUAL_RMS_NORM_QUANT_FP8_BLOCKSCALE_R128C4,
        residual=zero_residual,
        norm_weight=norm_weight,
        eps=eps,
        quant_rows=quant_rows)

    for pattern in patterns:
        gen.manual_seed(1234 + tensor_parallel_rank)
        x = _r128c4_rows_input(pattern, rows, quant_rows, hidden_size, gen)
        # Two rounds per pattern (the Lamport buffer is reused).
        for repetition in range(2):
            where = f"{pattern}, repetition {repetition}"
            ref_norm, ref_residual = allreduce(x,
                                               all_reduce_params=merged_params)
            ref_norm = ref_norm[:quantized_rows]
            references = {"cutedsl_ue8m0": fp8_quantize_1x128_ue8m0(ref_norm)}
            for trigger in (0, 1, 2):
                references[f"r128c4_trigger{trigger}"] = \
                    fp8_quantize_1x128_r128c4(ref_norm, trigger=trigger)
            torch.cuda.synchronize()
            # Poison exactly the blocks the fused op allocates next: tensors of its three output sizes, filled with
            # 0xFF (NaN for the residual) and freed, with no allocation in between, so the caching allocator hands
            # these blocks to the op and a byte it never writes (the scale pad rows, the residual) stays visible.
            poison = (torch.empty(quantized_rows * hidden_size,
                                  dtype=torch.uint8,
                                  device="cuda"),
                      torch.empty(sf_bytes, dtype=torch.uint8,
                                  device="cuda"), torch.empty_like(x))
            poison[0].fill_(0xFF)
            poison[1].fill_(0xFF)
            poison[2].fill_(float("nan"))
            del poison
            quant_out, scale_out, residual_out = allreduce(
                x, all_reduce_params=fused_params)
            assert quant_out.dtype == torch.float8_e4m3fn
            assert tuple(quant_out.shape) == (quantized_rows, hidden_size)
            assert scale_out.dtype == torch.uint8
            assert scale_out.numel() == sf_bytes
            assert residual_out.shape == x.shape
            assert mnnvl_fusion_fake_signature(
                x, norm_weight, eps,
                AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_FP8_BLOCKSCALE_R128C4,
                zero_residual,
                quant_rows) == [(tuple(o.shape), o.dtype, o.stride())
                                for o in (quant_out, scale_out, residual_out)]
            assert torch.equal(residual_out,
                               ref_residual), (f"{where}: residual out differs")
            for name, (ref_quant, ref_scale) in references.items():
                assert scale_out.shape == ref_scale.shape
                assert torch.equal(quant_out.view(torch.uint8),
                                   ref_quant.view(torch.uint8)), (
                                       f"{where}: FP8 codes differ from {name}")
                assert torch.equal(
                    scale_out, ref_scale), f"{where}: scales differ from {name}"
            del quant_out, scale_out, residual_out, references
    torch.cuda.synchronize()
    return True


# Run under compute-sanitizer to catch a byte the kernel reads or leaves uninitialized, on rank 0 only, e.g.
#   mpirun ... compute-sanitizer --tool initcheck --target-processes all python -m pytest ... -k "m6 or m24 or quant_rows130"
# (and --tool racecheck for the cluster/CGA path); the exact-size 0xFF poison above makes unwritten outputs visible
# to the comparison even without it.
@pytest.mark.skipif(
    torch.cuda.device_count() < 4,
    reason="needs 4 GPUs on this node (8 ranks over 2 nodes x 4 GPUs)")
@skip_pre_blackwell
@pytest.mark.parametrize("rows, quant_rows", R128C4_ROWS_CASES)
def test_mnnvl_residual_rmsnorm_fp8_blockscale_r128c4_rows(
        rows, quant_rows, mnnvl_cap_executor):
    executor, one_shot_cap = mnnvl_cap_executor
    world = R128C4_ROWS_WORLD
    results = executor.map(
        mnnvl_residual_quant_r128c4_rows_forward,
        *zip(*[(rows, quant_rows, R128C4_ROWS_HIDDEN, 1e-6, one_shot_cap, world,
                R128C4_ROWS_PATTERNS)] * world),
    )
    for r in results:
        assert r is True


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason="needs 2 GPUs to run this test")
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_mnnvl_nvfp4_rejects_fp32_before_launch(mpi_pool_executor):
    torch.manual_seed(42)
    tensor_parallel_size = mpi_pool_executor.num_workers
    seq_len = 16
    hidden_size = QUANT_HIDDEN_SIZE
    dtype = torch.float32

    x = torch.randn((tensor_parallel_size, seq_len, hidden_size), dtype=dtype)
    residual = torch.randn((seq_len, hidden_size), dtype=dtype)
    norm_weight = torch.randn((hidden_size, ), dtype=dtype)
    scale = torch.tensor(1.0, dtype=torch.float32)

    results = mpi_pool_executor.map(
        run_reject_single_rank,
        *zip(*[(
            tensor_parallel_size,
            mnnvl_nvfp4_reject_fp32_forward,
            x[i, :, :],
            residual,
            norm_weight,
            scale,
        ) for i in range(tensor_parallel_size)]),
    )
    for r in results:
        assert r is True


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason="needs 2 GPUs to run this test")
@pytest.mark.parametrize("seq_len", SEQ_LEN_CASES, ids=_seq_len_id)
@pytest.mark.parametrize("hidden_size",
                         HIDDEN_SIZES,
                         ids=lambda x: f"hidden:{x}")
@pytest.mark.parametrize("dtype", DTYPES, ids=_dtype_id)
@pytest.mark.parametrize("fusion", FUSION_CASES, ids=["fusion", "no_fusion"])
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_nccl_symmetric_row_linear_residual_norm_fusion(seq_len, hidden_size,
                                                        dtype, fusion,
                                                        mpi_pool_executor):
    _run_row_linear_residual_norm_fusion(
        seq_len,
        hidden_size,
        dtype,
        AllReduceStrategy.NCCL_SYMMETRIC,
        fusion,
        mpi_pool_executor,
    )
