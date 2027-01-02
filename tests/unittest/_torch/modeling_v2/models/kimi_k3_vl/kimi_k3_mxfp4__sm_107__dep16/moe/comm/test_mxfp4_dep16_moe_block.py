# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""EP16 GPU test of the decode MoE block (``K3MoE``) with FGS on against FGS off: 16 ranks on the 4 GPUs of one tray.

Three MoE layers with random weights are built twice, once per FGS switch (``fgs.install``), with the same values.
With FGS on the edges run in their windows: ``moe.mix_latent`` (the test writes each layer's input into the layer's
mix slot and re-arms the previous slot, as the pre-MoE mix does), ``moe.fc1_fc2`` and ``moe.recv_norm``. Three layers
give the odd count, so the third slot of each edge is used too, and two forwards per step make the first layer re-arm
the slots of the previous forward's last layer. The output of every layer must be equal with FGS on and off (equal
values: the inbox push stores -0 as +0), on one stream and on the multi-stream schedule. The pool hangs under srun:
run under ``mpirun -n 1`` without the Slurm environment.
"""

import pickle
import sys

import cloudpickle
import pytest
import torch
from mpi4py import MPI

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

#: The deployment EP group (56 local experts each: FC2 serves at most 128), on the GPUs of one tray.
WORLD = 16
GPUS = 4
LAYERS = 3
HIDDEN = 7168
#: Per-rank token counts of the decode steps: the mix_latent window's ends, the decode maximum, ragged counts, an
#: idle rank, and a step where only some ranks pass the fused router's row limit (64), so they route unfused.
COUNTS = tuple(
    c * (WORLD // 4)
    for c in (
        (1, 1, 1, 1),
        (16, 16, 16, 16),
        (64, 64, 64, 64),
        (65, 65, 65, 65),
        (128, 128, 128, 128),
        (37, 5, 64, 1),
        (3, 0, 2, 1),
        (65, 1, 1, 1),
    )
)
_PKG = "tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16"

pytestmark = [
    pytest.mark.threadleak(enabled=False),
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (10, 7)
        or torch.cuda.device_count() < GPUS,
        reason=f"needs {GPUS} sm_107 GPUs on one MNNVL domain",
    ),
]


def _cfg():
    from types import SimpleNamespace

    return SimpleNamespace(
        hidden_size=HIDDEN,
        num_experts=896,
        num_experts_per_token=16,
        routed_expert_hidden_size=3584,
        moe_intermediate_size=3072,
        num_shared_experts=2,
        latent_moe_use_norm=True,
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
        routed_scaling_factor=2.5,
        rms_norm_eps=1e-5,
    )


def _fill(layer, layer_idx: int, rank: int) -> None:
    """Random weights: the replicated ones alike on every rank, the routed experts per rank. MXFP4 and UE8M0 bytes
    take any value; the scale exponents stay in 2^-9..2^-4 so the outputs are finite."""
    import zlib

    for name, p in layer.named_parameters():
        routed = name.startswith("routed_experts.")
        seed = zlib.crc32(f"{layer_idx}.{name}.{rank if routed else 0}".encode())
        g = torch.Generator(device="cuda").manual_seed(seed)
        if p.dtype == torch.uint8:
            low, high = (118, 124) if name.endswith("_scale") else (0, 256)
            p.data.copy_(
                torch.randint(low, high, p.shape, generator=g, device="cuda", dtype=torch.uint8)
            )
        elif name.endswith("norm.weight"):
            p.data.copy_(torch.randn(p.shape, generator=g, device="cuda") * 0.1 + 1)
        elif name.endswith("e_score_correction_bias"):
            p.data.copy_(torch.randn(p.shape, generator=g, device="cuda") * 0.01)
        else:
            p.data.copy_(torch.randn(p.shape, generator=g, device="cuda") * 0.02)
    layer.post_load_weights()


def _mix(moe_mod, layer, x: torch.Tensor) -> torch.Tensor:
    """What the pre-MoE mix does with ``x``: with ``moe.mix_latent`` at these rows it writes ``x`` into the layer's
    slot, stores its rows into the slot's rows word and re-arms the previous slot (its own rows, or, for the first
    MoE layer, the rows the previous slot's word holds)."""
    rows = x.shape[0]
    slot = moe_mod.mix_out(layer, rows)
    if slot is None:
        return x
    prev, mine_rows, prev_rows = slot.rearm_prev
    slot.tensor.copy_(x)
    n = rows if prev_rows is None else int(prev_rows.item())
    prev[:n].view(torch.int16).fill_(-0x8000)
    mine_rows.fill_(rows)
    return slot.tensor


@torch.no_grad()
def _rank_block() -> dict:
    import importlib
    import zlib

    import tensorrt_llm
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream
    from tensorrt_llm._torch.utils import AuxStreamType
    from tensorrt_llm.mapping import Mapping

    fgs = importlib.import_module(f"{_PKG}.fgs")
    moe_mod = importlib.import_module(f"{_PKG}.moe")

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank % GPUS)
    mapping = Mapping(
        world_size=WORLD,
        rank=rank,
        tp_size=WORLD,
        moe_ep_size=WORLD,
        moe_tp_size=1,
        enable_attention_dp=True,
        gpus_per_node=WORLD,
    )
    layers = {}
    for on in (False, True):
        fgs.install(on)
        model_config = ModelConfig(mapping=mapping, max_num_tokens=512)
        aux = {AuxStreamType.MoeShared: torch.cuda.Stream()}
        with torch.device("cuda"):
            layers[on] = [moe_mod.K3MoE(model_config, _cfg(), i, aux) for i in range(LAYERS)]
        for i, layer in enumerate(layers[on]):
            _fill(layer, i, rank)
    fails = []
    if layers[True][0].a2a.cute.side is None or layers[False][0].a2a.cute.side is not None:
        fails.append("the Lamport inbox follows the FGS switch")
    for multi_stream in (False, True):
        for counts in COUNTS:
            m = counts[rank]
            for step in range(2):
                g = torch.Generator(device="cuda").manual_seed(
                    zlib.crc32(repr((counts, step, rank)).encode())
                )
                inputs = [
                    torch.randn(m, HIDDEN, generator=g, device="cuda").to(torch.bfloat16)
                    for _ in range(LAYERS)
                ]
                outs = {}
                for on in (False, True):
                    fgs.install(on)
                    with with_multi_stream(multi_stream):
                        outs[on] = [
                            layer(_mix(moe_mod, layer, x), list(counts)).clone()
                            for layer, x in zip(layers[on], inputs)
                        ]
                torch.cuda.synchronize()
                for i, (off_out, on_out) in enumerate(zip(outs[False], outs[True])):
                    if not torch.equal(off_out, on_out):
                        fails.append((counts, step, multi_stream, "layer", i))
    for on in (False, True):
        layers[on][0].a2a.close()
    return dict(rank=rank, fails=fails)


# A rank stuck in a sync kernel hangs the MPI pool; the thread method ends the session with a failure.
@pytest.mark.timeout(900, method="thread")
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
def test_moe_block_fgs_on_equals_off(mpi_pool_executor) -> None:
    results = list(mpi_pool_executor.starmap(_rank_block, [()] * WORLD))
    assert sorted(r["rank"] for r in results) == list(range(WORLD)), (
        "the pool did not run one task per rank"
    )
    for r in results:
        assert not r["fails"], r
