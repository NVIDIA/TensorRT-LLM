# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Kimi K3.1 latent_moe_tail entries on one GB300 tray (TP 4).

Each cell (a sample of the entry's, ``sample_cells``) runs on four MPI ranks: every rank builds the
process-wide fused tail of the group, regenerates every rank's routed and shared partials from the
cell's seed, calls the entry on its own partials and gates the result against the entry's reference
over all of them. Folded cells hand over the routed experts' output before the top-k sum; pushed
cells store the shared rows ahead (latent_moe_tail_push_shared on a side stream). The mailbox cells
run latent_moe_tail_to_mailbox and consume the mailbox with latent_moe_tail_copy_out.

MPI-spawning: under srun the pool hangs, so run it under ``mpirun -n 1`` without the Slurm/PMIx
environment.
"""

import sys
import types
import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.moe.latent_moe_tail import (  # noqa: E501
    HIDDEN,
    LATENT,
    KimiK3LatentMoETail,
    UnfinalizedRoutedOutput,
    k31_latent_moe_tail,
    k31_latent_moe_tail_copy_out,
    k31_latent_moe_tail_push_shared,
    k31_latent_moe_tail_to_mailbox,
)

__extra_import_path__ = ["../../../..", "../.."]
from _k31_utils import (  # noqa: E402 — needs the path declared above
    bf16_deviation,
    on_ranks,
    pickle_by_value,
    run_per_rank,
    sample_cells,
    tray_allreduce,
)

pickle_by_value(__name__)

WORLD = 4
pytestmark = on_ranks(WORLD, 103, cutedsl=True)

# Gate in bf16 ulps against the row's largest magnitude (element) and the relative RMS. Against
# the reference the kernels differ in the latent norm's rsqrt / reduction order (one BF16 step in
# ~0.7% of the latent elements) and in the split-K up projection's FP32 accumulation order; each of
# the two output roundings (up projection, sum with the shared shard) can then land one step away:
# measured on GB300 up to 2.12 ulp element / 0.4 ulp RMS, ~10% of the elements differing.
ELEMENT_ULP, RMS_ULP = 3.0, 0.5


def _inputs(spec: dict, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rows, world = spec["rows"], spec["world"]

    def r(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen, device="cuda") * scale).to(torch.bfloat16)

    routed = [r(rows, LATENT) for _ in range(world)]
    shared = [r(rows, HIDDEN, scale=0.25) for _ in range(world)]
    rms_weight = (1 + 0.1 * torch.randn(LATENT, generator=gen, device="cuda")).to(torch.bfloat16)
    up_weight = r(HIDDEN, LATENT, scale=LATENT**-0.5)
    return routed, shared, rms_weight, up_weight


def _unfinalized(rows: int, gen: torch.Generator) -> UnfinalizedRoutedOutput:
    """A rank's routed experts before the top-k sum: 1..8 of each token's 16 slots on this rank, their FC2 rows in a
    random permuted order (with spare rows), BF16 routing weights."""
    local = torch.randint(1, 9, (rows,), generator=gen, device="cuda")
    perm_rows = int(local.sum())
    y = torch.randn(perm_rows + 16, LATENT, generator=gen, device="cuda").to(torch.bfloat16)
    order = torch.randperm(perm_rows, generator=gen, device="cuda").to(torch.int32)
    slots = torch.full((rows, 16), -1, dtype=torch.int32, device="cuda")
    start = 0
    for t, n in enumerate(local.tolist()):
        owned = torch.randperm(16, generator=gen, device="cuda")[:n]
        slots[t, owned] = order[start : start + n]
        start += n
    weights = (torch.rand(rows, 16, generator=gen, device="cuda") * 0.25).to(torch.bfloat16)
    return UnfinalizedRoutedOutput(y, weights, slots)


def _partials(spec: dict, seed: int):
    """Every rank's routed and shared partials and the weights, the same on every rank; with ``fold`` the routed
    partials are the routed experts' unfinalized outputs."""
    if not spec.get("fold"):
        return _inputs(spec, seed)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    routed = [_unfinalized(spec["rows"], gen) for _ in range(spec["world"])]
    _, shared, rms_weight, up_weight = _inputs(spec, seed + 1)
    return routed, shared, rms_weight, up_weight


def _tail(spec: dict, rank: int):
    """The group's process-wide tail of the cell, kept across cells."""
    from tensorrt_llm.mapping import Mapping

    mapping = Mapping(world_size=spec["world"], tp_size=spec["world"], rank=rank)
    tails = vars(sys.modules.setdefault("_k31_tails", types.ModuleType("_k31_tails"))).setdefault(
        "by_world", {}
    )
    if spec["world"] not in tails:
        tails[spec["world"]] = KimiK3LatentMoETail.get(
            mapping,
            hidden_size=HIDDEN,
            latent_size=LATENT,
            rms_eps=spec["eps"],
        )
    return tails[spec["world"]]


def _push_ahead(shared: torch.Tensor, tail, side: torch.cuda.Stream) -> None:
    """``k31_latent_moe_tail_push_shared`` on a side stream forked from and joined back into the caller's, as the
    target's shared-expert stream does."""
    fork = torch.cuda.Event()
    fork.record()
    side.wait_event(fork)
    with torch.cuda.stream(side):
        k31_latent_moe_tail_push_shared(shared, tail)
    torch.cuda.current_stream().wait_stream(side)


def _rank_cell(spec: dict, seed: int, mailbox: bool) -> dict:
    """One rank of a ``k31_latent_moe_tail`` cell or, with ``mailbox``, of a
    ``k31_latent_moe_tail_to_mailbox`` cell, its mailbox consumed by
    ``k31_latent_moe_tail_copy_out``."""
    import tensorrt_llm

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    tail = _tail(spec, rank)
    routed, shared, rms_weight, up_weight = _partials(spec, seed)
    pushed = bool(spec.get("shared_pushed"))
    entry = k31_latent_moe_tail_to_mailbox if mailbox else k31_latent_moe_tail
    with torch.inference_mode():
        if pushed:
            _push_ahead(shared[rank], tail, torch.cuda.Stream())
        result = entry(
            routed[rank], shared[rank], rms_weight, up_weight, tail, shared_pushed=pushed
        )
        out = k31_latent_moe_tail_copy_out(result, spec["rows"], tail) if mailbox else result
        ref = entry.reference(routed, shared, rms_weight, up_weight, spec["eps"])
        element, rms = bf16_deviation(out, ref)
    return dict(rank=rank, shape=tuple(out.shape), element_ulp=element, rms_ulp=rms)


CELLS = sample_cells(
    [c for c in k31_latent_moe_tail.CELLS if c.spec["world"] == WORLD], size_key="rows"
)[:2]


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:48] for c in CELLS])
def test_certified_cells(cell, mpi_pool_executor) -> None:
    spec = cell.spec
    seed = zlib.crc32(cell.why.encode()) % 2**31
    for r in run_per_rank(mpi_pool_executor, _rank_cell, spec, seed, False, world=WORLD):
        assert r["shape"] == (spec["rows"], HIDDEN), r
        assert r["element_ulp"] <= ELEMENT_ULP and r["rms_ulp"] <= RMS_ULP, r


MAILBOX_CELLS = sample_cells(
    [c for c in k31_latent_moe_tail_to_mailbox.CELLS if c.spec["world"] == WORLD], size_key="rows"
)[:2]


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
@pytest.mark.parametrize(
    "cell",
    MAILBOX_CELLS,
    ids=[c.why[:48] for c in MAILBOX_CELLS],
)
def test_mailbox_cells(cell, mpi_pool_executor) -> None:
    """The mailbox entry, its rows consumed by the copy-out entry (whose cells are these)."""
    spec = cell.spec
    seed = zlib.crc32(cell.why.encode()) % 2**31
    for r in run_per_rank(mpi_pool_executor, _rank_cell, spec, seed, True, world=WORLD):
        assert r["shape"] == (spec["rows"], HIDDEN), r
        assert r["element_ulp"] <= ELEMENT_ULP and r["rms_ulp"] <= RMS_ULP, r


def _rank_wide_tail() -> dict:
    from unittest.mock import patch

    import tensorrt_llm
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import (  # noqa: E501
        moe_tail_latent,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm.allreduce_module import (
        FUSION_NONE,
        FUSION_RMS_NORM,
        allreduce_module,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.fused_a_gemm import (
        k31_fused_a_gemm,
    )

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    mapping, ar = tray_allreduce(rank, WORLD, gpus_per_node=WORLD)
    # Four peers each publish the TP32 up-projection's 224 columns.
    width = WORLD * (HIDDEN // 32)
    bounds = moe_tail_latent.fused_tail_twoshot_only_rows(32)
    with patch.dict(moe_tail_latent._TWOSHOT_ONLY_ROWS, {WORLD: bounds}):
        tail = KimiK3LatentMoETail.get(
            mapping,
            hidden_size=width,
            latent_size=LATENT,
            rms_eps=1e-5,
            max_num_tokens=bounds[1],
            twoshot_only=True,
        )
    gen = torch.Generator(device="cuda").manual_seed(545)
    up = torch.randn(HIDDEN, LATENT, device="cuda", dtype=torch.bfloat16, generator=gen)
    gamma = torch.randn(LATENT, device="cuda", dtype=torch.bfloat16, generator=gen)
    gen.manual_seed(833 + rank)
    for m in (193, 384, 177, 228):
        routed = torch.randn(m, LATENT, device="cuda", dtype=torch.bfloat16, generator=gen)
        shared = torch.randn(m, width, device="cuda", dtype=torch.bfloat16, generator=gen)
        shared_sum = allreduce_module(shared, ar, FUSION_NONE, None, None)
        norm = allreduce_module(routed, ar, FUSION_RMS_NORM, gamma, 1e-5)
        expected = k31_fused_a_gemm(norm, up.T)[:, :width] + shared_sum
        actual = k31_latent_moe_tail(routed, shared, gamma, up[:width], tail)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), (rank, m)
    return dict(rank=rank)


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
def test_tp32_wide_tail_rotation(mpi_pool_executor) -> None:
    run_per_rank(mpi_pool_executor, _rank_wide_tail, world=WORLD)


@pytest.mark.gpu4
def test_reduce_shared_ahead_eligibility_and_precompile_contract(monkeypatch) -> None:
    """Verify:
    1. K31LatentMoeTailPushShared routes to reduce_shared_ahead when can_reduce_shared_ahead(M)
       and rejects ineligible row counts before touching the shared collective;
    2. CollectiveKernel.__init__ precompiles _SHARED_ONLY (plain) and _ROUTED_ONLY (plain + topk)
       at tp_size=16 so CUDA-graph capture never hits a compile miss;
    3. compile_kernel raises loudly if a cache miss ever occurs during stream capture."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import (
        moe_tail_collective as mtc,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import moe_tail_latent as mtl

    # 1. Eligibility check inside reduce_shared_ahead & OpWrapper routing.
    called: list[str] = []
    tail = object.__new__(mtl.KimiK3LatentMoETail)
    tail.tp_size = 16
    tail.min_num_tokens = 1
    tail._oneshot_max = 16
    tail._collective = SimpleNamespace(
        reduce_shared=lambda t: called.append(f"reduce:{t.shape[0]}")
    )
    tail._twoshot_collective = SimpleNamespace(
        push_shared=lambda t: called.append(f"push:{t.shape[0]}")
    )
    assert tail.can_reduce_shared_ahead(8) is True
    assert tail.can_reduce_shared_ahead(7) is False
    with pytest.raises(ValueError, match="ineligible"):
        tail.reduce_shared_ahead(torch.empty((7, HIDDEN), dtype=torch.bfloat16))
    k31_latent_moe_tail_push_shared(torch.empty((8, HIDDEN), dtype=torch.bfloat16), tail)
    assert called == ["reduce:8"]

    # 2. compile_kernel refuses to compile during CUDA-graph capture.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="precompiled before CUDA-graph capture"):
        mtc.compile_kernel(
            rank=0,
            tp_size=16,
            latent_dim=LATENT,
            hidden_dim=HIDDEN,
            max_m=8,
            latent_output=torch.empty(1),
            routed_workspace=torch.empty(1),
            routed_flags=torch.empty(1),
            routed_multicast_ptr=0,
            shared_output=torch.empty(1),
            shared_workspace=torch.empty(1),
            shared_flags=torch.empty(1),
            shared_peer_ptrs=torch.empty(1),
            rms_eps=1e-5,
            role_mode=mtc._SHARED_ONLY,
        )

    # 3. CollectiveKernel.__init__ precompiles split roles for tp_size=16 (plain + topk).
    compiled_roles: list[tuple[int, int, int]] = []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 3))
    monkeypatch.setattr(
        mtc,
        "compile_kernel",
        lambda **kw: compiled_roles.append((kw["top_k"], kw["max_m"], kw["role_mode"])),
    )
    buf = torch.empty((16, HIDDEN), dtype=torch.bfloat16)
    for top_k in (0, 16):
        mtc.CollectiveKernel(
            rank=0,
            tp_size=16,
            latent_dim=LATENT,
            hidden_dim=HIDDEN,
            max_m=16,
            rms_eps=1e-5,
            routed_workspace=buf,
            routed_flags=buf,
            routed_multicast_ptr=0,
            shared_workspace=buf,
            shared_flags=buf,
            shared_peer_ptrs=buf,
            top_k=top_k,
        )
    assert (0, 16, mtc._SHARED_ONLY) in compiled_roles
    assert (0, 16, mtc._ROUTED_ONLY) in compiled_roles
    assert (16, 16, mtc._ROUTED_ONLY) in compiled_roles
    assert (16, 16, mtc._SHARED_ONLY) not in compiled_roles
