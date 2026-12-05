# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fused Helix value exchange of Kimi K3 MLA generation steps on real peers: every rank's combined,
up-projected and gated value of its own heads, for a decode step's exchanges launched back to back.

On one GPU the ranks' kernels run in turn and every cell is complete when a merge first reads it. Only on real
peers does a merge poll while another rank's stores are still arriving, and does a rank push the next exchange
while a peer still merges the current one, which is where the cells' sentinels and the slots have to hold.

The second test runs the Kimi K3.1 route itself on the ranks (``KimiK3MLAAttention._helix_fused_value_override``:
a model's workspace of the group, the slots, the gate): eager steps, a step captured in a CUDA graph and
replayed, and eager steps and replays in turn."""

import os
import pickle
import sys
import traceback
from types import SimpleNamespace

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
ROUTE_LAYERS = (3, 7, 11)  # the layer indices of a model's layers that exchange
ROUTE_ROWS = 6
ROUTE_LIMIT = 24  # the switch: rows up to which a step takes the fused exchange
DEDICATED_PUSHERS = "TRTLLM_K31_HELIX_FUSED_VALUE_DEDICATED_PUSHERS"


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
def _group_exchange(world: int, row_counts, dedicated_pushers: bool):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank % torch.cuda.device_count())
    # The pool's workers outlive the test: the switch goes back to what it was.
    before = os.environ.get(DEDICATED_PUSHERS)
    os.environ[DEDICATED_PUSHERS] = "1" if dedicated_pushers else "0"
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
        assert workspace.dedicated_pushers is dedicated_pushers, f"rank {rank}: the switch"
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
    finally:
        if before is None:
            os.environ.pop(DEDICATED_PUSHERS, None)
        else:
            os.environ[DEDICATED_PUSHERS] = before
    return True


@torch.inference_mode()
def _group_route(world: int):
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank % torch.cuda.device_count())
    try:
        from tensorrt_llm._torch.modules.kimi_k3_mla.kimi_k3_mla_attention import KimiK3MLAAttention

        route = KimiK3MLAAttention._helix_fused_value_override
        rows, owned = ROUTE_ROWS, HEADS // world
        # A model's layers share its Helix mapping, and with it the group's workspace.
        mapping = Mapping(
            world_size=world,
            rank=rank,
            cp_size=world,
            tp_size=1,
            cp_config={"cp_type": "HELIX", "use_nccl_for_alltoall": False},
        )
        # Every layer's inputs lie where a CUDA graph finds them again: a step refills them in place.
        held = [_inputs(rows, world, 7000 + i) for i in range(len(ROUTE_LAYERS))]
        hidden = torch.zeros(rows, 64, dtype=torch.bfloat16, device="cuda")
        layers = [
            SimpleNamespace(
                _k31_helix_fused_rows=ROUTE_LIMIT,
                _helix_fused_value=None,
                _helix_fused_v_weight=None,
                _helix_fused_v_source=None,
                helix_v_b_proj_full=held[i][3],
                mapping=mapping,
                layer_idx=layer_idx,
                use_output_gate=True,
                dsa_packed_gate_out=None,
                num_heads_tp=HEADS,
                num_heads_tp_cp=owned,
                kv_lora_rank=LATENT,
                v_head_dim=VALUE,
            )
            for i, layer_idx in enumerate(ROUTE_LAYERS)
        ]

        def refill(step):
            for i, (partials, stats, zeros, _, gate) in enumerate(held):
                fresh = _inputs(rows, world, 7000 + 10 * step + i)
                for dst, src in zip(partials + stats + zeros, fresh[0] + fresh[1] + fresh[2]):
                    dst.copy_(src)
                gate.copy_(fresh[4])

        def step():
            outs = []
            for layer, (partials, stats, zeros, _, gate) in zip(layers, held):
                # The layer's packed projection produced the gate logits of this step.
                layer.dsa_packed_gate_out = (hidden, gate)
                out = route(layer, partials[rank], stats[rank], zeros[rank], None)
                assert out is not None, (
                    f"rank {rank}: layer {layer.layer_idx} kept the generic path"
                )
                # The kernel took the gate; _apply_output_gate then passes its output through.
                assert layer.dsa_packed_gate_out is None and layer._output_gate_fused
                layer._output_gate_fused = False
                outs.append(out)
            return outs

        def check(outs, what):
            torch.cuda.synchronize()
            for layer, out, (partials, stats, zeros, v_full, gate) in zip(layers, outs, held):
                where = f"rank {rank} {what} layer {layer.layer_idx}"
                expect = _generic(partials, stats, zeros, v_full, rank) * torch.sigmoid(
                    gate.double()
                )
                got = out.double()
                assert torch.isfinite(got).all(), where
                assert (got - expect).norm() <= 0.02 * expect.norm() + 1e-6, where

        # The first step sets the group's workspace up (collective, outside graph capture): one for the model.
        check(step(), "first step")
        workspace = layers[0]._helix_fused_value
        assert workspace is not None
        assert all(layer._helix_fused_value is workspace for layer in layers)
        # A step's slots: 2, then 1 and 0 in turn.
        assert (workspace.last_slot, workspace.last_position) == (0, ROUTE_LAYERS[-1])
        refill(1)
        check(step(), "eager step")

        # A captured step keeps its slots; its replays do not come through the route.
        refill(2)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = step()
        for it in range(3):
            refill(3 + it)
            graph.replay()
            check(captured, f"replay {it}")
        # Eager steps and replays in turn: every step starts with the slot no step ends with.
        for it in range(2):
            refill(6 + 2 * it)
            check(step(), f"eager step after replay {it}")
            refill(7 + 2 * it)
            graph.replay()
            check(captured, f"replay after eager step {it}")
        assert (workspace.last_slot, workspace.last_position) == (0, ROUTE_LAYERS[-1])
        # Every cell this rank received is back to "not received".
        assert workspace.armed(), f"rank {rank}"
    except Exception:
        traceback.print_exc()
        raise
    return True


needs_group = pytest.mark.skipif(
    torch.cuda.device_count() < 4
    or not MnnvlMemory.supports_mnnvl()
    or torch.cuda.get_device_capability(0) not in ((10, 0), (10, 3), (10, 7)),
    reason="needs 4 SM100 / SM103 / SM107 GPUs with an MNNVL workspace",
)


@needs_group
@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
@pytest.mark.parametrize("dedicated_pushers", [False, True])
def test_fused_value_exchange_on_real_peers(mpi_pool_executor, dedicated_pushers):
    world = mpi_pool_executor.num_workers
    # A decode step's rows at one request, one 16-row tile exactly, and a second tile.
    row_counts = (6, 16, 17)
    results = mpi_pool_executor.map(
        _group_exchange, *zip(*[(world, row_counts, dedicated_pushers)] * world)
    )
    assert all(results)


@needs_group
@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
def test_k31_route_on_real_peers(mpi_pool_executor):
    world = mpi_pool_executor.num_workers
    results = mpi_pool_executor.map(_group_route, [world] * world)
    assert all(results)
