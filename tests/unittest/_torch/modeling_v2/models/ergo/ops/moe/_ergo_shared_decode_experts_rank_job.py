# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certify the cells of `ergo_shared_decode_experts` on four GB300 trays.

Run one MPI rank per GPU over four nodes, as the DEP16 generation worker runs. MASTER_ADDR and
MASTER_PORT name the first node for the process group of the op's reference:

    MASTER_ADDR=<first node> MASTER_PORT=<port> srun --nodes=4 --ntasks=16 --ntasks-per-node=4 \\
        --mpi=pmix --kill-on-bad-exit=1 python _ergo_shared_decode_experts_rank_job.py

Each cell runs the decode kernel without the shared expert (`ergo_mxfp4_experts`) and this rank's
shared expert half through `cublas_mm`, `ergo_relu2` and `cublas_mm` once, and the op twice. The
routed rows must be equal bit for bit. The shared rows, which cuBLAS can sum in another order, must
agree to BF16 rounding. Both outputs must be within the band of the op's reference. Not a pytest
module.
"""

import sys
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import mxfp8_quantize
from tensorrt_llm._torch.modeling_v2.models.ergo.ergo_mxfp4__sm_103__dep16 import native_ops
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.activation.ergo_relu2 import ergo_relu2
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.context_experts import DecodeExperts
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_mxfp4_experts import (
    ergo_mxfp4_experts,
    kernel_scales,
    kernel_weights,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_shared_decode_experts import (
    ergo_shared_decode_experts,
)
from tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard import set_moe_comm_warmup
from tensorrt_llm._utils import mpi_comm, mpi_rank, mpi_world_size
from tensorrt_llm.mapping import Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from _validating import validating  # noqa: E402

# Ergo's rms_norm_eps.
EPS = 1e-12
# The band of test_modeling_v2_ergo_mxfp4_experts.py: the kernel requantizes FC1's output to MXFP8.
ROUTED_MAX_REL_L2 = 0.05
ROUTED_MIN_COSINE = 0.998
# One BF16 ulp: the shared reference and cuBLAS round where the kernel rounds, so only the fp32
# summation order differs, which moves a rounded value by at most one ulp.
SHARED_MAX_REL_L2 = 2.0**-8
SHARED_MIN_COSINE = 0.9999
# UE8M0 exponents of the random weights that keep the intermediate values of order one.
FC1_EXPONENT = -8
FC2_EXPONENT = -9
# The experts of ranks 4 to 6 that win every route of a skewed cell.
HOT = slice(64, 104)


def _experts(seed: int):
    """This rank's 16 experts: checkpoint layout for `reference`, kernel layout for the op."""
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def mxfp4(rows: int, k: int, exponent: int) -> tuple[torch.Tensor, torch.Tensor]:
        packed = torch.randint(
            0, 256, (16, rows, k // 2), dtype=torch.uint8, device="cuda", generator=gen
        )
        scales = torch.randint(
            126 + exponent,
            129 + exponent,
            (16, rows, k // 32),
            dtype=torch.uint8,
            device="cuda",
            generator=gen,
        )
        return packed, scales

    up, up_s = mxfp4(4096, 8192, FC1_EXPONENT)
    down, down_s = mxfp4(8192, 4096, FC2_EXPONENT)
    norm = 1.0 + 0.2 * torch.randn(16, 8192, device="cuda", generator=gen)
    kernel = (kernel_weights(up), kernel_scales(up_s), kernel_weights(down), kernel_scales(down_s))
    return (up, up_s, down, down_s), kernel, norm


def _routes(gen: torch.Generator, rows: int, skewed: bool) -> torch.Tensor:
    """Distinct top-8 int64 expert IDs of 256 for each row, as the exchange's route slots hold."""
    hot = torch.ones(256, device="cuda")
    if skewed:
        hot[HOT] = 6.0
    scores = torch.rand(rows, 256, device="cuda", generator=gen) * hot
    return scores.topk(8, dim=-1).indices


def _band(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    """Relative L2 error and the lowest row cosine against the reference."""
    out, ref = out.double(), ref.double()
    rel = ((out - ref).norm() / ref.norm()).item()
    cos = torch.nn.functional.cosine_similarity(out, ref, dim=-1).min().item()
    return rel, cos


def main() -> None:
    rank = mpi_rank()
    assert mpi_world_size() == 16 and native_ops is not None
    device = torch.device("cuda", rank % 4)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl",
        init_method="env://",
        rank=rank,
        world_size=16,
        device_id=device,
        timeout=timedelta(minutes=10),
    )
    mapping = Mapping(
        world_size=16,
        rank=rank,
        tp_size=16,
        moe_ep_size=16,
        moe_tp_size=1,
        enable_attention_dp=True,
        gpus_per_node=4,
    )
    layout = native_ops.decode_expert_layout()
    assert native_ops.shared_decode_expert_layout() == layout
    set_moe_comm_warmup(True)
    plain = DecodeExperts.prepare(mapping, lambda: (layout, native_ops.decode_experts))
    fused = DecodeExperts.prepare(
        mapping,
        lambda: (native_ops.shared_decode_expert_layout(), native_ops.shared_decode_experts),
    )
    set_moe_comm_warmup(False)
    assert plain is not None and fused is not None
    checkpoint, kernel, norm = _experts(1000 + rank)
    # This rank's [out, in] half of its pair's shared expert.
    gen = torch.Generator(device="cuda").manual_seed(5 + rank)
    up = (torch.randn(4096, 8192, device="cuda", generator=gen) * 8192**-0.5).to(torch.bfloat16)
    down = (torch.randn(8192, 4096, device="cuda", generator=gen) * 4096**-0.5).to(torch.bfloat16)
    ones = torch.ones(16, dtype=torch.float32, device=device)
    tail = (ones, norm, 256, 8, 4096, 16 * rank, 16, EPS, torch.bfloat16, None, True)
    cells = ergo_shared_decode_experts.CELLS
    results = []
    for cell in cells:
        rows = 9 * cell.spec["requests"]
        gen = torch.Generator(device="cuda").manual_seed(cell.seed_base() + rank)
        x = torch.randn(rows, 8192, device="cuda", generator=gen).to(torch.bfloat16)
        data, scales = mxfp8_quantize.reference(x, False, 32)
        ids = _routes(gen, rows, cell.spec["routes"] == "skewed")
        weights = torch.rand(rows, 8, device="cuda", generator=gen) + 0.1
        for plan in (plain, fused):
            inputs = plan.inputs(rows)
            inputs[0].copy_(data)
            inputs[1].copy_(scales)
            plan.ids[:rows].copy_(ids)
            plan.weights[:rows].copy_(weights)
        # Both ranks' rows of the pair, where the generation worker gathers them.
        shared_x = fused.pair.rows[: 2 * rows]
        shared_x.copy_(torch.randn(2 * rows, 8192, device="cuda", generator=gen))
        with validating(ergo_mxfp4_experts):
            routed = ergo_mxfp4_experts(
                plain.inputs(rows),
                plain.ids[:rows],
                plain.weights[:rows],
                *kernel,
                *tail,
                dep16_verify=True,
                exchange=plain,
            )
        shared = cublas_mm(ergo_relu2(cublas_mm(shared_x, up.t())), down.t())
        outputs = []
        # The second run starts from the per-block counters that the first one reset.
        for _ in range(2):
            with validating(ergo_shared_decode_experts):
                outputs.append(
                    ergo_shared_decode_experts(
                        fused.inputs(rows),
                        fused.ids[:rows],
                        fused.weights[:rows],
                        *kernel,
                        norm,
                        EPS,
                        shared_x,
                        up,
                        down,
                        exchange=fused,
                    )
                )
        torch.cuda.synchronize()
        ref_routed, ref_shared = ergo_shared_decode_experts.reference(
            (data, scales),
            ids,
            weights,
            *checkpoint,
            norm,
            EPS,
            shared_x,
            up,
            down,
            exchange=fused,
        )
        equal = all(torch.equal(r.view(torch.int16), routed.view(torch.int16)) for r, _ in outputs)
        finite = all(bool(torch.isfinite(t).all()) for output in outputs for t in output)
        cublas = [_band(s, shared) for _, s in outputs]
        out_routed, out_shared = outputs[0]
        results.append(
            (
                equal and finite,
                *_band(out_routed, ref_routed),
                *_band(out_shared, ref_shared),
                max(rel for rel, _ in cublas),
                min(cos for _, cos in cublas),
            )
        )
    everyone = mpi_comm().allgather(results)
    dist.destroy_process_group()
    ok = True
    for i, cell in enumerate(cells):
        equal = all(ranks[i][0] for ranks in everyone)
        routed_rel = max(ranks[i][1] for ranks in everyone)
        routed_cos = min(ranks[i][2] for ranks in everyone)
        shared_rel = max(max(ranks[i][3], ranks[i][5]) for ranks in everyone)
        shared_cos = min(min(ranks[i][4], ranks[i][6]) for ranks in everyone)
        ok &= (
            equal
            and routed_rel < ROUTED_MAX_REL_L2
            and routed_cos > ROUTED_MIN_COSINE
            and shared_rel < SHARED_MAX_REL_L2
            and shared_cos > SHARED_MIN_COSINE
        )
        if rank == 0:
            print(
                f"[measure] {cell.why}: routed equal and finite {equal}, routed relative L2 "
                f"{routed_rel:.4f} lowest cosine {routed_cos:.5f}, shared relative L2 "
                f"{shared_rel:.6f} lowest cosine {shared_cos:.7f}",
                flush=True,
            )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    with torch.no_grad():
        main()
