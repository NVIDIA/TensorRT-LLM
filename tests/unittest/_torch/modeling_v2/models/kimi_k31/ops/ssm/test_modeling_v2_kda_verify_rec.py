# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the kda_verify_rec entry of the Kimi K3.1 family: a sample of its cells (``sample_cells``), over two
chained rounds (nothing pending, then random accepted drafts), against the entry's FP64 reference, through the entry's
guard."""

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_verify_rec import (  # noqa: E501
    k31_kda_verify_rec as op,
)

__extra_import_path__ = ["../../../..", "../..", "../../kernels/ssm"]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _k31_utils import sample_cells  # noqa: E402 — needs the path declared above
from _kda_rec_layer import RecLayer, check_against_reference, metadata  # noqa: E402
from _validating import validating  # noqa: E402 — needs the path declared above

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("kda_verify_rec runs a CuTe DSL kernel", allow_module_level=True)
assert torch.cuda.is_available(), "kda_verify_rec requires a CUDA device"

# The target's TEP generation-server verify is the only caller; its shapes are the entry's own cells.
TARGET_CELLS: dict = {}
CELLS = certified_cells(op, TARGET_CELLS)
SAMPLE = sample_cells(CELLS, size_key="requests")[:2]


@torch.no_grad()
@pytest.mark.parametrize("cell", SAMPLE, ids=[c.why[:44] for c in SAMPLE])
def test_certified_cells(cell) -> None:
    H, num_spec, B = cell.spec["heads"], cell.spec["num_spec"], cell.spec["requests"]
    slots = B + 4
    layer = RecLayer(H, B, num_spec, slots, seed=H * 1000 + num_spec * 100 + B)
    for rnd in range(2):
        slot_idx, num_acc = metadata(B, slots, num_spec, rnd, seed=B + rnd)
        layer.new_tokens(seed=10 * rnd + B)
        args = layer.args(slot_idx, num_acc)
        ref = op.reference(**args)
        with validating(op):
            got = op(**args)
        torch.cuda.synchronize()
        assert got.data_ptr() == layer.out.data_ptr(), "the op must return the caller's out"
        check_against_reference(layer, slot_idx, ref)


@torch.no_grad()
@pytest.mark.parametrize("requests", [2, 4])
def test_tp8_verify_cluster_keeps_norm_and_replay_bits(monkeypatch, requests: int) -> None:
    num_spec, slots = 5, 5
    baseline, candidate = (RecLayer(12, requests, num_spec, slots, seed=410) for _ in range(2))
    for rnd in range(3):
        slot_idx, accepted = metadata(requests, slots, num_spec, rnd, seed=17 + rnd)
        for layer, choice in ((baseline, "16"), (candidate, "")):
            monkeypatch.setenv("TRTLLM_K31_KDA_VERIFY_WIDE_SPLIT", choice)
            layer.new_tokens(seed=31 + rnd)
            op(**layer.args(slot_idx, accepted))
        for name in ("out", "state_buf", "k_cache", "g_cache", "v_cache", "beta_buf"):
            lhs = getattr(baseline, name).contiguous().view(torch.uint8)
            rhs = getattr(candidate, name).contiguous().view(torch.uint8)
            assert torch.equal(lhs, rhs), name
        for lhs, rhs in zip(baseline.cs, candidate.cs, strict=True):
            assert torch.equal(
                lhs.contiguous().view(torch.uint8), rhs.contiguous().view(torch.uint8)
            )


@torch.no_grad()
@pytest.mark.skipif(torch.cuda.get_device_capability() != (10, 3), reason="requires SM103")
@pytest.mark.parametrize(("requests", "rotate_slots"), [(1, False), (1, True), (2, True)])
def test_tp16_replay_warps_match_four_cta_verify(
    monkeypatch, requests: int, rotate_slots: bool
) -> None:
    """Vary the accepted count in one graph and check every state and cache bit."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm.kda_verify_rec import (
        kda_verify_rec,
    )

    monkeypatch.setenv("TRTLLM_K31_KDA_VERIFY_WIDE_SPLIT", "4")
    monkeypatch.setenv("TRTLLM_K31_KDA_VERIFY_8W", "1")
    regular, split = (RecLayer(6, requests, 7, 4, seed=113) for _ in range(2))
    slot = torch.arange(2, 2 + requests, device="cuda", dtype=torch.int32)
    accepted = torch.zeros(4, device="cuda", dtype=torch.int32)
    for layer in (regular, split):
        layer.new_tokens(seed=19)
    args = split.args(slot, accepted)
    kda_verify_rec(**regular.args(slot, accepted), cluster=4)
    op(**args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(**args)
    # Leave slot 0 untouched. Reuse each live slot after other requests
    # have advanced, with a different number of previous drafts to replay.
    # Consecutive fully accepted prefixes exercise the decay handoff
    # with a busy replay warp before switching back to a short prefix.
    for step, count in enumerate((7, 0, 1, 6, 2, 5, 3, 4, 7, 7, 7, 0, 7, 1)):
        active = 1 + step % 3 if rotate_slots else 2
        slot[0] = active
        accepted[active] = count
        if requests == 2:
            other = 1 + active % 3
            slot[1] = other
            accepted[other] = 7 - count
        regular.new_tokens(seed=77 + step)
        split.qkvg.copy_(regular.qkvg)
        split.bfa.copy_(regular.bfa)
        split.g.copy_(regular.g)
        kda_verify_rec(**regular.args(slot, accepted), cluster=4)
        graph.replay()
        for lhs, rhs in zip(
            (regular.out, *regular.pools()), (split.out, *split.pools()), strict=True
        ):
            assert torch.equal(
                lhs.contiguous().view(torch.uint8), rhs.contiguous().view(torch.uint8)
            )
