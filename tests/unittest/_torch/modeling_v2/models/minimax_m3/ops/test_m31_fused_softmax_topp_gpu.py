# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The family's fused softmax + top-p op (`ops/m31_fused_softmax_topp`, `minimax_m31_fused_softmax_topp`) against
the two native ops it reproduces, bit for bit, on one sm_103 GPU: `minimax_m31_softmax_mc` followed by
`minimax_m31_topp_renorm_det_v3` with its plain radix passes and the keep-all rule for rows with top_p >= 1.

The vocab width has a partial tail: it is not a multiple of the kernel's 1024-element run, of a CTA's 64-element
chunk of a run, or of the softmax's 8192-element slice. The rows select the kernel's three paths: a row whose
pass-0 threshold bucket fits the candidate list, a row whose every probability shares one pass-0 bucket (larger than
the list, so the radix passes run on the full histograms), and a keep-all row. The op is called eagerly, then
captured once in a CUDA graph (a cooperative launch with programmatic dependent launch) and replayed with new
logits, temperatures and top_p copied into the captured inputs, with each row moved to a different path, so the
shared workspace must carry no state from one launch into the next.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import m31_fused_softmax_topp as fused

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the fused softmax + top-p op runs on sm_103",
)

# 25 full runs of 1024 plus a 100-element tail: CTA 0 holds 64 tail elements, CTA 1 holds 36, the others none.
_VOCAB = 25 * 1024 + 100
# The fused kernel's candidate-list capacity and the first radix pass's bucket shift (11 bits per pass on fp32).
_CAND_MAX = 18432
_PASS0_SHIFT = 21
# CTAs per row of the reference ops: the fused op's own count.
_CTAS = 16
_SLICE = 8192

_CAND, _FULL, _KEEP = "candidate", "full_histogram", "keep_all"


@pytest.fixture(scope="module")
def env():
    try:
        ops = family_ops()
    except NoTarget as exc:
        pytest.skip(str(exc))
    if (
        fused.fused_softmax_topp_op() is None
        or getattr(ops, "minimax_m31_softmax_mc", None) is None
        or getattr(ops, "minimax_m31_topp_renorm_det_v3", None) is None
    ):
        pytest.skip("the family library does not carry the sampling ops")
    rows = 3
    assert fused.prebuild() is not None
    partials = torch.empty(2 * rows * -(-_VOCAB // _SLICE), dtype=torch.float32, device="cuda")
    topp_ws = torch.zeros(
        rows * int(ops.minimax_m31_topp_renorm_det_v3_ws_bytes()), dtype=torch.uint8, device="cuda"
    )
    return ops, partials, topp_ws


def _reference(env, logits, temps, top_p):
    """The native softmax, then the native deterministic top-p renorm (rows with top_p >= 1 keep every element)."""
    ops, partials, topp_ws = env
    probs = torch.empty_like(logits)
    ops.minimax_m31_softmax_mc(logits, temps, 0.0, partials, probs, _CTAS)
    out = torch.empty_like(probs)
    ops.minimax_m31_topp_renorm_det_v3(
        probs,
        top_p,
        topp_ws,
        out,
        _CTAS,
        pdl=False,
        candidate_list=False,
        keep_all_ge1=True,
    )
    return probs, out


def _row(path, gen):
    """One row's logits, temperature and top_p for a kernel path."""
    z = torch.randn(_VOCAB, device="cuda", generator=gen)
    if path == _CAND:
        return z * 3.0, 1.0, 0.9
    if path == _FULL:
        # Nearly equal logits: every probability falls in one pass-0 bucket holding the whole row.
        return z * 1e-4, 0.7, 0.5
    return z * 3.0, 1.3, 1.0


def _inputs(paths, seed):
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    rows = [_row(path, gen) for path in paths]
    logits = torch.stack([r[0] for r in rows]).contiguous()
    temps = torch.tensor([r[1] for r in rows], dtype=torch.float32, device="cuda")
    top_p = torch.tensor([r[2] for r in rows], dtype=torch.float32, device="cuda")
    return logits, temps, top_p


def _check_paths(probs, out, paths):
    """The inputs select the intended path on each row (judged from the probs the kernel renormalizes)."""
    for r, path in enumerate(paths):
        buckets = torch.unique(probs[r].view(torch.int32) >> _PASS0_SHIFT, return_counts=True)[1]
        if path == _CAND:
            assert int(buckets.max()) <= _CAND_MAX
            assert bool((out[r] == 0).any()), "top-p dropped nothing on a candidate-list row"
        elif path == _FULL:
            assert buckets.numel() == 1 and int(buckets[0]) > _CAND_MAX
            assert bool((out[r] == 0).any()), "top-p dropped nothing on a full-histogram row"
        else:
            assert bool((out[r] > 0).all()), "a keep-all row dropped an element"


def _same(a, b):
    return a.shape == b.shape and torch.equal(a.view(torch.int32), b.view(torch.int32))


_PATHS = (_CAND, _FULL, _KEEP)
# Each replay moves every row to another path.
_REPLAYS = (((_FULL, _KEEP, _CAND), 21), ((_KEEP, _CAND, _FULL), 22))


def test_matches_native_softmax_then_topp(env):
    logits, temps, top_p = _inputs(_PATHS, 20)
    assert fused.takes(logits, temps, top_p)
    probs, ref = _reference(env, logits, temps, top_p)
    _check_paths(probs, ref, _PATHS)
    got = fused.fused_softmax_topp(logits, temps, top_p)
    assert got is not None
    assert _same(got, ref)
    # A second launch on the same workspace.
    assert _same(fused.fused_softmax_topp(logits, temps, top_p), ref)


def test_cuda_graph_replay_with_new_inputs(env):
    logits, temps, top_p = _inputs(_PATHS, 20)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fused.fused_softmax_topp(logits, temps, top_p)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fused.fused_softmax_topp(logits, temps, top_p)
    assert out is not None
    for paths, seed in _REPLAYS:
        new_logits, new_temps, new_top_p = _inputs(paths, seed)
        logits.copy_(new_logits)
        temps.copy_(new_temps)
        top_p.copy_(new_top_p)
        graph.replay()
        probs, ref = _reference(env, logits, temps, top_p)
        torch.cuda.synchronize()
        _check_paths(probs, ref, paths)
        assert _same(out, ref)
