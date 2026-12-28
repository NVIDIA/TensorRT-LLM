# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the DEP16 generation worker's online expert placement on four GB300 trays.

Run one MPI rank per GPU over four nodes, as the DEP16 generation worker runs:

    TRTLLM_ENABLE_PDL=1 srun --nodes=4 --ntasks=16 --ntasks-per-node=4 --mpi=pmix \\
        --kill-on-bad-exit=1 python _ergo_decode_placement_rank_job.py <Ergo checkpoint directory>

Every rank builds the DEP16 generation decoder on two checkpoint layers, steers the routers
towards the experts of three ranks, and runs each layer's feed-forward sublayer at 4 requests
per rank (exchange of local rows) and 12 (cooperative experts). The executor events then fold the
counted routes, rebalance twice and move expert weights between ranks. With the same inputs again,
the cooperative sublayer must match bit for bit and the other within BF16 partial-sum rounding,
and the busiest rank must receive fewer routes. Not a pytest module.
"""

import json
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
from safetensors import safe_open

from tensorrt_llm._torch.modeling_v2.models.ergo import core as m
from tensorrt_llm._torch.modeling_v2.models.ergo import dp_generation as dpg
from tensorrt_llm._torch.modeling_v2.models.ergo.ergo_mxfp4__sm_103__dep16 import modeling as dep
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.decode_placement import (
    _INTERVAL,
    _REBALANCE,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.residual.ergo_gated_residual import (
    ergo_gated_residual_for_experts,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.weights import MODEL_WEIGHTS
from tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard import set_moe_comm_warmup
from tensorrt_llm._utils import mpi_comm, mpi_rank, mpi_world_size
from tensorrt_llm.mapping import Mapping

LAYERS = (28, 31)
FIELDS = (
    "post_attn_norm",
    "post_attn_scale",
    "norm2",
    "post_ffn_norm",
    "post_ffn_scale",
    "router",
    "router_bias",
    "fc1_w",
    "fc1_s",
    "fc2_w",
    "fc2_s",
    "expert_norm",
    "shared_up",
    "shared_down",
    "shared_norm",
    "norm1",
    "qkv",
    "q_norm",
    "k_norm",
    "o",
)
# Experts of ranks 0-2 win their ties: a skew larger than any minimum gain.
HOT = 48
BIAS = 0.3
# The exchange of local rows sums each owner's routes in BF16 before the FP32 combine.
EXCHANGE_REL_L2 = 2e-2


def _decoder(model: Path, rank: int) -> tuple[dpg.GenerationDecoder, dep.DecodeTarget]:
    """The DEP16 generation decoder on two layers, its targets prepared as the worker does."""
    cfg = NS(**json.loads((model / "config.json").read_bytes()))
    mapping = Mapping(
        world_size=16,
        rank=rank,
        tp_size=16,
        moe_ep_size=16,
        moe_tp_size=1,
        enable_attention_dp=True,
        gpus_per_node=4,
    )
    meta = NS(
        pretrained_config=cfg,
        mapping=mapping,
        moe_load_balancer=None,
        max_num_tokens=8192,
        max_batch_size=16,
        max_seq_len=1048576,
        use_cuda_graph=True,
        # The decode target reserves the cooperative workspace for these captured batches.
        cuda_graph_batch_sizes=[4, 12],
        moe_tactic=None,
        use_low_precision_moe_combine=False,
        # Routing's metadata for a worker with the overlap scheduler and without chunked prefill.
        extra_attrs={"ergo_chunked_prefill": False, "ergo_overlap_scheduler": True},
        torch_dtype=torch.bfloat16,
    )
    core = dpg.GenerationDecoder.__new__(dpg.GenerationDecoder)
    torch.nn.Module.__init__(core)
    core.__dict__.update(
        model_config=meta,
        attention_dp=True,
        rank=rank,
        checkpoint=cfg,
        window=512,
        theta=1.0e6,
        dp_group=list(range(16)),
        dp_process_group=None,
        quant_mode=0,
        comm=None,
        _prefill=None,
        _decode=None,
        _decode_experts=None,
        _expert_placement=None,
        _decode_placement=None,
        _prepare_global_attention=None,
        _generation_only=True,
        _mixed_global=True,
        _share_heads=False,
        _targets=dep.ModelingV2ErgoPagedAttentionDP.step_targets,
    )
    core._shared_group = dpg._shared_expert_group(meta, 16)
    core.dp_reduce_scatter = partial(m.ergo_reduce_scatter, rank=rank)
    d = core.dims = MODEL_WEIGHTS.dims(core, core._shared_group)
    index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    manifest = MODEL_WEIGHTS.manifest(core)

    def read(name: str, layer: int) -> torch.Tensor:
        key, entry = manifest[f"l{layer}_{name}"]
        window = entry.window(d) if entry.window is not None else slice(None)
        with safe_open(model / index[key], framework="pt", device="cpu") as f:
            if name in ("qkv", "o", "shared_up", "shared_down"):
                value = f.get_tensor(key).cuda()[window]
            else:
                value = f.get_slice(key)[window].cuda()
        if entry.transform is not None:
            value = entry.transform(value, core)
        return value.contiguous()

    core.w = {f"l{j}_{k}": read(k, i) for j, i in enumerate(LAYERS) for k in FIELDS}
    core.w["final_norm"] = read("norm1", LAYERS[-1] + 1)
    core.is_local = [(i + 1) % 4 != 0 for i in LAYERS]
    d.num_layers, d.num_dense = len(LAYERS), 0
    core.prepare_targets()
    target = core._decode
    assert isinstance(target, dep.DecodeTarget)
    assert core.comm is not None and core._decode_experts is not None
    return core, target


def _sublayer(core, target, width: int, layer: int, seed: int) -> torch.Tensor:
    """The feed-forward sublayer of a uniform verification step, as the decode target runs it."""
    n = 9 * width
    gen = torch.Generator(device="cuda").manual_seed(seed)
    h = torch.randn(n, 8192, generator=gen, device="cuda")
    o = (0.125 * torch.randn(n, 8192, generator=gen, device="cuda")).bfloat16()
    weights = target._layers[layer]
    plan = core._decode_experts
    fused = n in plan.verify_rows
    h, x, data, scales = ergo_gated_residual_for_experts(
        o,
        h,
        weights.post_attn_norm,
        weights.attn_branch,
        weights.attn_residual,
        weights.norm2,
        core.checkpoint.rms_norm_eps,
        target._expert_join_sms(n, True, None),
        expert_output=plan.inputs(n) if fused else None,
    )
    next_norm = target._next_norm[layer]
    if fused:
        _, out = target._paired_feed_forward(
            plan, plan.inputs(n), None, weights, x, h, next_norm, layer
        )
    else:
        _, out = target._moe_feed_forward(
            weights, x, h, next_norm, n, None, True, (data, scales), layer=layer
        )
    torch.cuda.synchronize()
    return out.clone()


def _busiest(slot_of: list[torch.Tensor], routes: np.ndarray) -> float:
    """The busiest rank's routes over the mean rank under the slot tables, averaged over layers."""
    ratios = []
    for table, counts in zip(slot_of, routes):
        per = np.bincount(table.cpu().numpy() // 16, weights=counts, minlength=16)
        ratios.append(per.max() / per.mean())
    return float(np.mean(ratios))


@torch.no_grad()
def main() -> None:
    rank = mpi_rank()
    assert mpi_world_size() == 16
    torch.cuda.set_device(rank % 4)
    set_moe_comm_warmup(True)
    core, target = _decoder(Path(sys.argv[1]), rank)
    set_moe_comm_warmup(False)
    placement = core.decode_placement
    assert placement is not None, "the placement did not take"
    for weights in target._layers:
        weights.router_bias[:HOT] += BIAS
    layers = range(len(LAYERS))
    placement.after_warmup()
    cases = [(width, layer) for width in (4, 12) for layer in layers]
    before = {c: _sublayer(core, target, *c, seed=100 * c[0] + c[1] + rank) for c in cases}
    # Each rank counts the routes of its own rows.
    counts = np.stack([placement.rows(i)[1].cpu().numpy() for i in layers]).astype(np.float64)
    routes = sum(mpi_comm().allgather(counts))
    static = _busiest([placement.rows(i)[0].clone() for i in layers], routes)
    # Two rebalances, at the iterations the executor loop would reach them.
    for iteration in range(2 * _INTERVAL * _REBALANCE):
        placement.on_iteration(iteration)
    assert placement.moved > 0, "nothing moved"
    placed = _busiest([placement.rows(i)[0] for i in layers], routes)
    after = {c: _sublayer(core, target, *c, seed=100 * c[0] + c[1] + rank) for c in cases}
    failures = []
    for (width, layer), ref in before.items():
        out = after[(width, layer)]
        if 9 * width in core._decode_experts.verify_rows:
            if not torch.equal(out.view(torch.int16), ref.view(torch.int16)):
                failures.append(f"cooperative B{width} layer {layer}: outputs differ")
        else:
            rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
            if not rel < EXCHANGE_REL_L2:
                failures.append(f"exchange B{width} layer {layer}: rel L2 {rel:.3g}")
    if not placed < 0.85 * static:
        failures.append(f"busiest rank {static:.3f} -> {placed:.3f}x the mean")
    outcomes = mpi_comm().allgather(failures)
    if rank == 0:
        bad = [f"rank {r}: {f}" for r, fs in enumerate(outcomes) for f in fs]
        print(
            "\n".join(bad)
            if bad
            else f"PLACEMENT_OK busiest rank {static:.3f} -> {placed:.3f}x the mean routes, "
            f"{placement.moved} experts moved",
            flush=True,
        )
    assert not any(outcomes)


if __name__ == "__main__":
    main()
