# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fused Helix value exchange of Kimi K3 MLA generation steps on real peers: every rank's combined,
up-projected and gated value of its own heads, for a decode step's exchanges launched back to back.

On one GPU the ranks' kernels run in turn and every cell is complete when a merge first reads it. Only on real
peers does a merge poll while another rank's stores are still arriving, and does a rank push the next exchange
while a peer still merges the current one, which is where the cells' sentinels and the slots have to hold."""

import pickle
import sys
import traceback

import cloudpickle
import pytest
import torch
from mpi4py import MPI

import tensorrt_llm
from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

pytestmark = pytest.mark.threadleak(enabled=False)

HEADS, LATENT, VALUE = 32, 512, 128
LAYERS = 5  # an odd count: the step boundary repeats no slot either
STEPS = 4


def _inputs(rows, world, seed):
    """Every rank's attention outputs of one exchange, the same on every rank that derives them."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    partials, stats, zeros = [], [], []
    for _ in range(world):
        p = torch.randn(rows, HEADS * LATENT, device="cuda", generator=gen).to(torch.bfloat16)
        s = torch.empty(rows, HEADS, 2, device="cuda")
        s[..., 0] = torch.randn(rows, HEADS, device="cuda", generator=gen) * 4.0
        s[..., 1] = torch.rand(rows, HEADS, device="cuda", generator=gen) * 29.5 + 0.5
        z = torch.rand(rows, device="cuda", generator=gen) < 0.3
        if seed % 2:
            z[0] = True  # a row no rank holds a key for
        p[z] = float("nan")
        partials.append(p)
        stats.append(s)
        zeros.append(z)
    v_full = (torch.randn(HEADS, VALUE, LATENT, device="cuda", generator=gen) / LATENT**0.5).to(
        torch.bfloat16
    )
    gate = torch.empty(rows, HEADS // world * VALUE, device="cuda").uniform_(-6, 6)
    return partials, stats, zeros, v_full, gate.to(torch.bfloat16)


def _generic(partials, stats, zeros, v_full, owner):
    """The generic path's value of ``owner``'s heads in FP64: every rank's partial up-projected, then combined
    with the weights ``sum * exp(max - top) / total`` of the ranks that hold keys for the row."""
    world, rows = len(partials), partials[0].shape[0]
    owned = HEADS // world
    hs = slice(owner * owned, (owner + 1) * owned)
    mx = torch.stack([s[:, hs, 0] for s in stats]).double()
    sm = torch.stack([s[:, hs, 1] for s in stats]).double()
    valid = ~torch.stack(zeros)[:, :, None].expand_as(mx)
    top = mx.masked_fill(~valid, float("-inf")).max(0).values
    part = torch.where(valid, sm * torch.exp(torch.where(valid, mx - top, 0.0)), 0.0)
    scale = part / part.sum(0).clamp_min(1e-300)
    out = torch.zeros(rows, owned, VALUE, dtype=torch.float64, device="cuda")
    for w in range(world):
        latent = partials[w].view(rows, HEADS, LATENT)[:, hs].double()
        latent = torch.where(valid[w][:, :, None], latent, 0.0)
        out += scale[w][:, :, None] * torch.einsum("mhl,hvl->mhv", latent, v_full[hs].double())
    return out.view(rows, owned * VALUE)


@torch.inference_mode()
def _group_exchange(world: int, row_counts):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank % torch.cuda.device_count())
    try:
        from tensorrt_llm._torch.kernels.blackwell import k31_helix_value as hv
        from tensorrt_llm._torch.modules.kimi_k3_mla.helix_fused_value import get_helix_fused_value
        from tensorrt_llm._torch.modules.kimi_k3_mla.output_gate import sigmoid_gate_mul

        mapping = Mapping(
            world_size=world,
            rank=rank,
            cp_size=world,
            tp_size=1,
            cp_config={"cp_type": "HELIX", "use_nccl_for_alltoall": False},
        )
        workspace = get_helix_fused_value(mapping, max(row_counts), HEADS, LATENT, VALUE)
        assert workspace is not None, f"rank {rank}: no workspace"
        owned = HEADS // world
        for rows in row_counts:
            for use_gate in (False, True):
                cases = [
                    _inputs(rows, world, 1000 * rows + 10 * step + layer)
                    for step in range(STEPS)
                    for layer in range(LAYERS)
                ]
                outs = []
                # Whole steps back to back, with no synchronization between the exchanges.
                for i, (partials, stats, zeros, v_full, gate) in enumerate(cases):
                    outs.append(
                        workspace.run(
                            partials[rank],
                            stats[rank],
                            zeros[rank],
                            gate if use_gate else None,
                            v_full[rank * owned : (rank + 1) * owned],
                            hv.layer_slot(i % LAYERS),
                        )
                    )
                torch.cuda.synchronize()
                for i, (partials, stats, zeros, v_full, gate) in enumerate(cases):
                    where = f"rank {rank} rows {rows} exchange {i}"
                    expect = _generic(partials, stats, zeros, v_full, rank)
                    if use_gate:
                        expect = expect * torch.sigmoid(gate.double())
                    got = outs[i].double()
                    assert torch.isfinite(got).all(), where
                    # One BF16 rounding of the merged latent instead of one per rank's projection (and the
                    # gate's BF16 arithmetic): the same value up to BF16 rounding noise.
                    assert (got - expect).norm() <= 0.02 * expect.norm() + 1e-6, where
                if not use_gate:
                    plain = outs
                else:
                    # The epilogue is sigmoid_gate_mul's arithmetic on the rounded projection.
                    for i, case in enumerate(cases):
                        want = sigmoid_gate_mul(plain[i], case[4], min_tokens=1)
                        torch.testing.assert_close(outs[i], want, rtol=0, atol=0)
            # Every cell this rank received is back to "not received".
            assert workspace.armed(), f"rank {rank} rows {rows}"
    except Exception:
        traceback.print_exc()
        raise
    return True


@pytest.mark.skipif(
    torch.cuda.device_count() < 4
    or not MnnvlMemory.supports_mnnvl()
    or torch.cuda.get_device_capability(0) not in ((10, 0), (10, 3), (10, 7)),
    reason="needs 4 SM100 / SM103 / SM107 GPUs with an MNNVL workspace",
)
@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
def test_fused_value_exchange_on_real_peers(mpi_pool_executor):
    world = mpi_pool_executor.num_workers
    # A decode step's rows at one request, one 16-row tile exactly, and a second tile.
    row_counts = (6, 16, 17)
    results = mpi_pool_executor.map(_group_exchange, *zip(*[(world, row_counts)] * world))
    assert all(results)
