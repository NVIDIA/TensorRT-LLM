# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SM107 family step-gather fold (``minimax_m3.ops.step_hooks.M3DSparkStepFold``) writes the engine's step-input
gathers bit for bit (fresh, previous-batch and attention-DP dummy rows, in a replayed CUDA graph) and declines other
operands without writing. The kernels behind the other step hooks are certified by their op tests."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import step_hooks

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
    pytest.skip("the step-hook ops run on SM107", allow_module_level=True)


@pytest.fixture(autouse=True)
def _ops_built():
    assert step_hooks.ops_available(), "this build lacks the step-hook ops"


K = 7
T = K + 1
D = T - 1
SLOTS = 64
CTX_TOKENS = 5


def _ri(lo, hi, shape, g):
    return torch.randint(lo, hi, shape, generator=g, device="cuda", dtype=torch.int32)


def _gather_case(gens, dummies, fresh, seed):
    """``fresh`` generation rows without a previous batch, then the ``gens`` rows of the previous batch, then
    ``dummies`` attention-DP dummy rows; every engine buffer starts with junk."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    src = dict(
        new_tok=_ri(0, 200_000, (T, SLOTS, 1), g),
        next_draft=_ri(0, 200_000, (SLOTS, K), g),
        lens=_ri(1, T + 1, (SLOTS,), g),
    )
    slots = torch.randperm(SLOTS, generator=g, device="cuda")[:gens].to(torch.int32)
    ppi = torch.zeros(SLOTS * T, dtype=torch.int32, device="cuda")
    ppi[: gens * T] = slots.repeat_interleave(T)
    cap = (fresh + gens + dummies + 4) * T + CTX_TOKENS
    dst = dict(
        ids=_ri(-9, -1, (cap,), g),
        draft=_ri(-9, -1, (cap,), g),
        pos_off=_ri(-9, -1, (cap,), g),
        kv_off=_ri(-9, -1, (SLOTS,), g),
    )
    geo = (gens, CTX_TOKENS + fresh * T, fresh * D, fresh)
    return src, slots, ppi, dst, geo


def _engine_gather(src, slots, ppi, dst, geo):
    """decoder runner.py, a step whose fold declined: zero the offsets, then the segment copies."""
    P, ids0, d0, b0 = geo
    dst["pos_off"] *= 0
    dst["kv_off"] *= 0
    dst["ids"][ids0 : ids0 + P * T].copy_(src["new_tok"].transpose(0, 1)[slots, :T].flatten())
    dst["draft"][d0 : d0 + P * D].copy_(src["next_draft"][slots, :D].flatten())
    dst["pos_off"][b0 * T : (b0 + P) * T].copy_(src["lens"][ppi[0 : P * T]])
    dst["kv_off"][b0 : b0 + P].copy_((src["lens"] - T)[slots])


def _fold_gather(fold, src, slots, ppi, geo):
    P, ids0, d0, b0 = geo
    return fold.gather(
        src["new_tok"], src["next_draft"], src["lens"], slots, ppi, P, T, D, ids0, d0, b0
    )


def _assert_equal(got, ref, what):
    for name, t in ref.items():
        assert torch.equal(got[name], t), f"{what}: {name}"


def test_step_gather_writes_the_engine_gathers():
    """Fresh, previous-batch and dummy rows, replayed in a CUDA graph on new values; other operands decline."""
    src, slots, ppi, dst, geo = _gather_case(16, 3, 1, 7)
    fold = step_hooks.M3DSparkStepFold()
    fold.bind_engine_buffers(dst["ids"], dst["draft"], dst["pos_off"], dst["kv_off"], SLOTS)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        assert _fold_gather(fold, src, slots, ppi, geo) is True
    for step in range(2):
        nxt, nslots, nppi, _, _ = _gather_case(16, 3, 1, 100 + step)
        for name in src:
            src[name].copy_(nxt[name])
        slots.copy_(nslots)
        ppi.copy_(nppi)
        ref = {k: v.fill_(-3 - step).clone() for k, v in dst.items()}
        _engine_gather(src, slots, ppi, ref, geo)
        graph.replay()
        torch.cuda.synchronize()
        _assert_equal(dst, ref, f"replay {step}")
    # Operands the fold does not take (int64 slots, beam width 2) are declined without writing.
    before = {k: v.clone() for k, v in dst.items()}
    assert _fold_gather(fold, src, slots.long(), ppi, geo) is False
    wide = dict(src, new_tok=torch.zeros((T, SLOTS, 2), dtype=torch.int32, device="cuda"))
    assert _fold_gather(fold, wide, slots, ppi, geo) is False
    torch.cuda.synchronize()
    _assert_equal(dst, before, "declined")
