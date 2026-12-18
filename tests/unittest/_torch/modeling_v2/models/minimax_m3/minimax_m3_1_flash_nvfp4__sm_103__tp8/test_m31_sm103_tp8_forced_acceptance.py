# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1-Flash sm_103 tp8 ModelCore's one-launch post-verify bookkeeping (`ops/m3_verify_bookkeep`, with
the arguments `M3DSparkWorker._vbk_force_args` builds) against the engine's forced acceptance
(`SpecWorkerBase._apply_force_accepted_tokens`) followed by the draft-forward KV rewind, on one GPU: rows outside
the engine's real-draft mask keep their natural counts, the RNG counter advances as the engine's does, and with
forced acceptance off the launch leaves the counts alone."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the launch needs a GPU")

_K = 3
_ROWS = 8


@pytest.fixture(scope="module")
def mods():
    from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

    try:
        from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp8 import (  # noqa: E501
            dspark,
        )
        from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp8.ops import (  # noqa: E501
            m3_verify_bookkeep as vbk,
        )
    except NoTarget as exc:
        pytest.skip(str(exc))
    from tensorrt_llm._torch.speculative import interface

    vbk.warm_up(torch.device("cuda"))
    return dspark, vbk, interface


def _workers(mods, force: float):
    """An engine worker and this ModelCore's, reduced to the forced-acceptance state both read."""
    dspark, _, interface = mods
    base = interface.SpecWorkerBase

    class _Stock:
        _force_accept_rng_pool = None
        _force_accept_rng_counter = None
        _ensure_force_accept_rng_state = base._ensure_force_accept_rng_state
        _apply_force_accepted_tokens = base._apply_force_accepted_tokens

        def __init__(self):
            self.force_num_accepted_tokens = force

    class _Fused(_Stock):
        _vbk_force_args = dspark.M3DSparkWorker._vbk_force_args

    return _Stock(), _Fused()


def _fused_step(mods, worker, natural, kv_lens, spec):
    _, vbk, interface = mods
    num_accepted = natural.clone()
    rewind_buf = torch.empty(vbk.MAX_ROWS, dtype=torch.int32, device="cuda")
    real = interface._real_draft_rows(spec, _ROWS)
    assert vbk.supports(num_accepted, kv_lens, rewind_buf, 0, _ROWS, real_rows=real)
    force = worker._vbk_force_args(_K, spec, num_accepted.device)
    rewind = vbk.verify_bookkeep(
        num_accepted, kv_lens, rewind_buf, 0, _ROWS, force=force, real_rows=real
    )
    return num_accepted, rewind.clone()


@pytest.mark.parametrize("force", [1.6, 2.0, 7.5])
@pytest.mark.parametrize("masked", [False, True])
def test_forced_acceptance_follows_draft_availability(mods, force, masked):
    stock, fused = _workers(mods, force)
    gen = torch.Generator(device="cuda").manual_seed(3)
    mask = (torch.arange(_ROWS, device="cuda") % 3 != 0) if masked else None
    spec = SimpleNamespace(is_cuda_graph=False, real_draft_rows=mask)
    for step in range(64):
        natural = torch.randint(
            1, _K + 2, (_ROWS,), dtype=torch.int32, device="cuda", generator=gen
        )
        kv_lens = torch.randint(5, 50, (_ROWS,), dtype=torch.int32, device="cuda", generator=gen)
        expected = stock._apply_force_accepted_tokens(natural.clone(), 0, _K, spec_metadata=spec)
        expected_kv = kv_lens + 1
        got, rewind = _fused_step(mods, fused, natural, kv_lens, spec)
        assert torch.equal(got, expected), step
        assert torch.equal(rewind, 1 - expected), step
        assert torch.equal(kv_lens, expected_kv), step
        if mask is not None:
            assert torch.equal(got[~mask], natural[~mask]), step
        if stock._force_accept_rng_counter is not None:
            assert torch.equal(stock._force_accept_rng_counter, fused._force_accept_rng_counter), (
                step
            )


def test_without_forced_acceptance_the_counts_are_natural(mods):
    _, vbk, _ = mods
    stock, fused = _workers(mods, 0.0)
    spec = SimpleNamespace(
        is_cuda_graph=False, real_draft_rows=torch.zeros(_ROWS, dtype=torch.bool, device="cuda")
    )
    assert fused._vbk_force_args(_K, spec, torch.device("cuda")) is None
    natural = torch.tensor([1, 4, 2, 3, 1, 4, 4, 2], dtype=torch.int32, device="cuda")
    assert torch.equal(stock._apply_force_accepted_tokens(natural.clone(), 0, _K, spec), natural)
    num_accepted, kv_lens = natural.clone(), torch.zeros(_ROWS, dtype=torch.int32, device="cuda")
    rewind = vbk.verify_bookkeep(
        num_accepted,
        kv_lens,
        torch.empty(vbk.MAX_ROWS, dtype=torch.int32, device="cuda"),
        0,
        _ROWS,
        force=None,
        real_rows=spec.real_draft_rows,
    )
    assert torch.equal(num_accepted, natural)
    assert torch.equal(rewind, 1 - natural)
    assert stock._force_accept_rng_counter is None and fused._force_accept_rng_counter is None


def test_a_captured_launch_reads_the_mask_at_replay(mods):
    _, vbk, interface = mods
    stock, fused = _workers(mods, 1.6)
    mask = torch.arange(_ROWS, device="cuda") % 2 == 0
    spec = SimpleNamespace(is_cuda_graph=True, real_draft_rows=mask)
    natural = torch.tensor([1, 2, 1, 3, 1, 2, 1, 1], dtype=torch.int32, device="cuda")
    num_accepted = natural.clone()
    kv_lens = torch.zeros(_ROWS, dtype=torch.int32, device="cuda")
    rewind_buf = torch.empty(vbk.MAX_ROWS, dtype=torch.int32, device="cuda")
    real = interface._real_draft_rows(spec, _ROWS)
    fused._ensure_force_accept_rng_state(num_accepted.device)
    stock._ensure_force_accept_rng_state(num_accepted.device)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side), torch.cuda.graph(graph, stream=side):
        force = fused._vbk_force_args(_K, spec, num_accepted.device)
        assert force is not None and force[0] == vbk.FORCE_FRAC
        vbk.verify_bookkeep(
            num_accepted, kv_lens, rewind_buf, 0, _ROWS, force=force, real_rows=real
        )
    torch.cuda.current_stream().wait_stream(side)
    eager = SimpleNamespace(is_cuda_graph=False, real_draft_rows=mask)
    for step in range(32):
        mask.logical_not_()
        num_accepted.copy_(natural)
        graph.replay()
        torch.cuda.synchronize()
        expected = stock._apply_force_accepted_tokens(natural.clone(), 0, _K, spec_metadata=eager)
        assert torch.equal(num_accepted, expected), step
        assert torch.equal(rewind_buf[:_ROWS], 1 - expected), step
        assert torch.equal(num_accepted[~mask], natural[~mask]), step
        assert torch.equal(stock._force_accept_rng_counter, fused._force_accept_rng_counter), step
