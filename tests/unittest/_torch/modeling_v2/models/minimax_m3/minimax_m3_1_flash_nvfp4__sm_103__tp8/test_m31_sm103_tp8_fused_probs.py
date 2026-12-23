# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1-Flash sm_103 tp8 ModelCore's compute-probs override (`ops/sampling/m31_fused_probs`, the family's
`minimax_m31_fused_softmax_topp`) against the stock `compute_probs_from_logits_op` with this target's softmax and
top-p renorm overrides installed, bit for bit, on one sm_103 GPU: at the draft's 7 rows and the verify's 8 rows of one
request (draft length 7), with the full vocab and one rank's share, at the spec sampler's temperature / top-p mixes;
inside a CUDA graph; and declining the calls it must leave to the steps (top-k, several requests' verify rows).
The rows with top_p < 1 are also checked against FlashInfer's deterministic top-p renorm of the softmax override's
probs.
"""

import importlib
from types import SimpleNamespace

import pytest
import torch

_TP8 = "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp8"

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the override runs on sm_103",
)

_VOCAB = 200064


@pytest.fixture(scope="module")
def env():
    from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
    from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as sampler

    fused_probs = importlib.import_module(f"{_TP8}.ops.sampling.m31_fused_probs")
    softmax_mc = importlib.import_module(f"{_TP8}.ops.sampling.m31_softmax_mc")
    topp_det = importlib.import_module(f"{_TP8}.ops.sampling.m31_topp_det")
    try:
        built = (
            softmax_mc.softmax_mc_op() is not None
            and topp_det.topp_det_op() is not None
            and fused_probs._fused.fused_softmax_topp_op() is not None
        )
    except NoTarget as exc:
        pytest.skip(str(exc))
    if not built:
        pytest.skip("the family library does not carry the sampling ops")
    try:
        sampler.set_softmax_override(softmax_mc.softmax_mc)
        sampler.set_top_p_renorm_override(topp_det.top_p_renorm_det)
        softmax_mc.prebuild()
        topp_det.prebuild()
        fused_probs.prebuild()
        yield SimpleNamespace(sampler=sampler, fused_probs=fused_probs, softmax_mc=softmax_mc)
    finally:
        sampler.set_compute_probs_override(None)
        sampler.set_softmax_override(None)
        sampler.set_top_p_renorm_override(None)


def _logits(rows, d, kind, gen):
    x = torch.randn(rows, d, device="cuda", generator=gen)
    if kind in ("lm", "bf16"):
        x = x * 3.0
        idx = torch.randint(0, d, (rows, 64), device="cuda", generator=gen)
        x.scatter_add_(1, idx, 4 + 14 * torch.rand(rows, 64, device="cuda", generator=gen) ** 3)
        if kind == "bf16":
            x = x.bfloat16().float()
    elif kind == "peaked":
        x = x * 6.0
    elif kind == "ties":
        x = torch.randint(-2, 3, (rows, d), device="cuda", generator=gen).float()
    elif kind == "flat":
        x = x * 1e-3
    elif kind == "const":
        x = torch.zeros_like(x)
    elif kind == "extreme":
        x = x * 3.0
        x[:, :8] += 120.0
    return x.contiguous()


def _settings(rows, mix):
    if mix == "mixed":
        temps = torch.tensor([1.0, 1.0, 0.7, 1.3], device="cuda").repeat(2)[:rows]
        top_p = torch.tensor([1.0, 0.95, 1.0, 0.5], device="cuda").repeat(2)[:rows]
    else:
        temps = torch.full((rows,), mix[0], device="cuda")
        top_p = torch.full((rows,), mix[1], device="cuda")
    return temps.contiguous(), top_p.contiguous()


def _stock(env, logits, temps, top_p, top_k=None):
    env.sampler.set_compute_probs_override(None)
    return env.sampler.compute_probs_from_logits_op(logits, temps, top_k, top_p)


def _same(a, b):
    return a.shape == b.shape and torch.equal(a.view(torch.int32), b.view(torch.int32))


# Row counts: the verify (8), the draft (7), one row and one rank's vocabulary share; input kinds at the verify.
_CASES = [
    (rows, d, "lm", "mixed")
    for rows, d in ((8, _VOCAB), (7, _VOCAB), (1, _VOCAB), (8, _VOCAB // 8))
] + [
    (8, _VOCAB, kind, mix)
    for kind, mix in (
        ("lm", (1.0, 1.0)),
        ("bf16", (0.7, 0.8)),
        ("peaked", (1.0, 0.95)),
        ("ties", (1.0, 0.95)),
        ("const", (1.0, 0.95)),
        ("extreme", (1.0, 0.95)),
    )
]


@pytest.mark.parametrize("rows,d,kind,mix", _CASES)
def test_fused_probs_matches_stock(env, rows, d, kind, mix):
    import flashinfer.sampling

    gen = torch.Generator(device="cuda")
    gen.manual_seed(130 + rows + d % 97)
    logits = _logits(rows, d, kind, gen)
    temps, top_p = _settings(rows, mix)
    ref = _stock(env, logits, temps, top_p)
    got = env.fused_probs.compute_probs(logits, temps, None, top_p)
    assert got is not None, "the override declined a call it takes"
    assert _same(got, ref)
    # Through the sampler with the override installed.
    env.sampler.set_compute_probs_override(env.fused_probs.compute_probs)
    via = env.sampler.compute_probs_from_logits_op(logits, temps, None, top_p)
    env.sampler.set_compute_probs_override(None)
    assert _same(via, ref)
    # Rows with top_p < 1: FlashInfer's deterministic renorm of the softmax override's probs.
    cut = top_p < 1.0
    if bool(cut.any()):
        fi = flashinfer.sampling.top_p_renorm_probs(
            env.softmax_mc.softmax_mc(logits, temps), top_p, is_deterministic=True
        )
        assert _same(got[cut], fi[cut])


def test_fused_probs_in_cuda_graph(env):
    gen = torch.Generator(device="cuda")
    gen.manual_seed(7)
    logits = _logits(8, _VOCAB, "lm", gen)
    temps, top_p = _settings(8, "mixed")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        env.fused_probs.compute_probs(logits, temps, None, top_p)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = env.fused_probs.compute_probs(logits, temps, None, top_p)
    assert out is not None
    for seed in (11, 12):
        gen.manual_seed(seed)
        logits.copy_(_logits(8, _VOCAB, "lm", gen))
        graph.replay()
        torch.cuda.synchronize()
        assert _same(out, _stock(env, logits, temps, top_p))


def test_fused_probs_declines(env):
    gen = torch.Generator(device="cuda")
    gen.manual_seed(3)
    compute_probs = env.fused_probs.compute_probs
    for rows in (
        16,
        24,
    ):  # the verify rows of two and three requests: past the top-p renorm override
        logits = _logits(rows, _VOCAB, "lm", gen)
        temps, top_p = _settings(rows, (1.0, 0.95))
        assert compute_probs(logits, temps, None, top_p) is None
    logits = _logits(8, _VOCAB, "lm", gen)
    temps, top_p = _settings(8, (1.0, 0.95))
    top_k = torch.full((8,), 50, dtype=torch.int32, device="cuda")
    assert compute_probs(logits, temps, top_k, top_p) is None
    assert compute_probs(logits, temps, None, None) is None
    assert compute_probs(logits.bfloat16(), temps, None, top_p) is None
    assert compute_probs(logits, temps.double(), None, top_p) is None
    assert compute_probs(logits[:, : _VOCAB - 4], temps, None, top_p) is None
