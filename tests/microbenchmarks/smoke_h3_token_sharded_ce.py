# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Four-B300 smoke of H3 V2 FP8 projection collectives without a checkpoint."""

import os
from types import SimpleNamespace

os.environ["TLLM_DISABLE_MPI"] = "1"

import torch
import torch.distributed as dist

from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.comm.token_sharded_projection import (
    token_sharded_fp8_gather_gemm,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.linear import Linear
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.mlp import GatedMLP
from tensorrt_llm._torch.visual_gen.parallel.token_sharded_tp import TokenShardedTP
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo


def main():
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    if torch.cuda.get_device_capability(local_rank) != (10, 3):
        raise RuntimeError("This smoke requires B300/GB300 SM103 GPUs")
    dist.init_process_group("nccl")
    control = dist.new_group(backend="gloo")

    def check(condition, label):
        failures = [None] * dist.get_world_size()
        dist.all_gather_object(failures, None if bool(condition) else label, group=control)
        if any(failures):
            raise AssertionError(f"Projection checks failed by rank: {failures}")

    ce = None
    try:
        mapping = SimpleNamespace(tp_size=4, tp_rank=rank)
        quant = QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES)
        column = Linear(
            512,
            512,
            bias=False,
            dtype=torch.bfloat16,
            mapping=mapping,
            tensor_parallel_mode="column",
            quant_config=quant,
            reduce_output=False,
        ).cuda()
        row = Linear(
            512,
            512,
            bias=False,
            dtype=torch.bfloat16,
            mapping=mapping,
            tensor_parallel_mode="row",
            quant_config=quant,
            reduce_output=False,
        ).cuda()
        ce = TokenShardedTP(
            dist.group.WORLD,
            tp_rank=rank,
            row_align=64,
            gather_mode="copy_engine",
            reduce_scatter_mode="copy_engine",
            control_group=control,
        )
        column.set_token_tp(ce)
        row.set_token_tp(ce)
        torch.manual_seed(100 + rank)
        for module in (column, row):
            module.weight.data.copy_(
                (torch.randn(module.weight.shape, device="cuda") * 0.05).to(torch.float8_e4m3fn)
            )
            module.weight_scale.data.fill_(1.0)
            module.post_load_weights()
        torch.manual_seed(1)
        x = torch.randn((1, 256, 512), device="cuda", dtype=torch.bfloat16)
        local = x[:, rank * 64 : (rank + 1) * 64].contiguous()

        def forward(local_rows):
            return row(torch.nn.functional.silu(column(local_rows)))

        ce.begin(1, 256)
        eager = forward(local)
        ce.begin(1, 256)
        compiled = torch.compile(forward, fullgraph=False)(local)
        check(eager.shape == compiled.shape == (1, 64, 512), "eager")
        check(
            torch.isfinite(eager).all() and torch.isfinite(compiled).all(), "3D projection finite"
        )
        compiled_error = (compiled.float() - eager.float()).abs().max()
        ce.begin(1, 256)
        eager_flat = forward(local.view(64, 512))
        ce.begin(1, 256)
        compiled_flat = torch.compile(forward, fullgraph=False)(local.view(64, 512))
        check(eager_flat.shape == compiled_flat.shape == (64, 512), "eager_flat")
        check(
            torch.isfinite(eager_flat).all() and torch.isfinite(compiled_flat).all(),
            "2D projection finite",
        )
        compiled_error = torch.maximum(
            compiled_error, (compiled_flat.float() - eager_flat.float()).abs().max()
        )
        reference_error = torch.zeros((), device="cuda")
        for local_rows in (local, local.view(64, 512)):
            ce.begin(1, 256)
            reference = token_sharded_fp8_gather_gemm.reference(
                ce,
                local_rows,
                column.weight,
                column.weight_scale,
                column.bias,
            )
            check(reference.shape == (256, 128), "reference")
            check(torch.isfinite(reference).all(), "gather reference finite")
            projected = column(local_rows)
            reference_error = torch.maximum(
                reference_error,
                (projected.reshape_as(reference).float() - reference.float()).abs().max(),
            )

        nccl = TokenShardedTP(
            dist.group.WORLD,
            tp_rank=rank,
            row_align=64,
            gather_mode="nccl",
            reduce_scatter_mode="nccl",
            control_group=control,
        )
        column.set_token_tp(nccl)
        row.set_token_tp(nccl)
        nccl.begin(1, 256)
        native = forward(local)
        nccl.begin(1, 256)
        native_flat = forward(local.view(64, 512))
        check(torch.isfinite(native).all(), "NCCL projection finite")
        check(native_flat.shape == (64, 512) and torch.isfinite(native_flat).all(), "native_flat")
        transport_error = (eager.float() - native.float()).abs().max()
        transport_error = torch.maximum(
            transport_error, (eager_flat.float() - native_flat.float()).abs().max()
        )
        transport_error = torch.maximum(transport_error, reference_error)
        config = SimpleNamespace(
            mapping=mapping,
            get_quant_config=lambda: quant,
            force_dynamic_quantization=False,
            skip_create_weights_in_init=False,
            allreduce_strategy=AllReduceStrategy.AUTO,
        )
        mlp = GatedMLP(
            hidden_size=512,
            intermediate_size=512,
            bias=False,
            dtype=torch.bfloat16,
            config=config,
            reduce_output=False,
        ).cuda()
        for module in (mlp.gate_up_proj, mlp.down_proj):
            module.set_token_tp(ce)
            module.weight.data.copy_(
                (torch.randn(module.weight.shape, device="cuda") * 0.05).to(torch.float8_e4m3fn)
            )
            module.weight_scale.data.fill_(1.0)
            module.post_load_weights()
        ce.begin(1, 256)
        mlp_ce = mlp(local.view(64, 512))
        ce.begin(1, 256)
        mlp_3d = mlp(local)
        check(mlp_3d.shape == (1, 64, 512) and torch.allclose(mlp_3d[0], mlp_ce), "3D MLP")
        check(mlp_ce.shape == (64, 512) and torch.isfinite(mlp_ce).all(), "mlp_ce")
        mlp.gate_up_proj.set_token_tp(nccl)
        mlp.down_proj.set_token_tp(nccl)
        nccl.begin(1, 256)
        mlp_nccl = mlp(local.view(64, 512))
        check(mlp_nccl.shape == (64, 512) and torch.isfinite(mlp_nccl).all(), "mlp_nccl")
        transport_error = torch.maximum(
            transport_error, (mlp_ce.float() - mlp_nccl.float()).abs().max()
        )
        errors = torch.stack((compiled_error, transport_error))
        dist.all_reduce(errors, op=dist.ReduceOp.MAX)
        if errors[0] > 0.05 or errors[1] > 0.5:
            raise AssertionError(f"H3 V2 CE mismatch: compile={errors[0]}, NCCL={errors[1]}")
        check(
            ce._ce_state._counter > 0 and ce._rs_state._counter > 0, "both CE projections executed"
        )
        if rank == 0:
            print(
                f"H3 V2 CE smoke passed: compile max={errors[0]:.5f}, NCCL max={errors[1]:.5f}",
                flush=True,
            )
    finally:
        if ce is not None:
            ce.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
