# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The fused form of block verification returns the eager form's tensors bit for bit."""

import pytest
import torch

from tensorrt_llm._torch.speculative import block_verification as bv

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

_KERNELS = (
    "_bv_uniforms_kernel",
    "_bv_gather_kernel",
    "_bv_log_weights_kernel",
    "_bv_decide_kernel",
    "_bv_assemble_kernel",
)


class _LaunchRecorder:
    """Wraps a Triton kernel; records per launch whether all its tensors are 16-byte aligned."""

    def __init__(self, kernel):
        self.kernel, self.aligned = kernel, []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.aligned.append(
                all(a.data_ptr() % 16 == 0 for a in args if isinstance(a, torch.Tensor))
            )
            return self.kernel[grid](*args, **kwargs)

        return launch


def _record_launches(monkeypatch):
    recorders = {name: _LaunchRecorder(getattr(bv, name)) for name in _KERNELS}
    for name, recorder in recorders.items():
        monkeypatch.setattr(bv, name, recorder)
    return recorders


def _all_aligned(recorders):
    return all(all(r.aligned) for r in recorders.values())


def _count_calls(monkeypatch, name):
    calls = []
    original = getattr(bv, name)

    def counting(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(bv, name, counting)
    return calls


def _unaligned_copy(t):
    """A contiguous copy of ``t`` whose start is one element past an aligned allocation."""
    pool = torch.zeros(t.numel() + 1, dtype=t.dtype, device=t.device)
    pool[1:] = t.reshape(-1)
    return pool[1:].view(t.shape)


def _case(batch, num_drafts, vocab, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(batch, num_drafts + 1, vocab, device="cuda", generator=gen) * 2
    target = torch.softmax(logits, -1)
    noise = torch.randn(batch, num_drafts, vocab, device="cuda", generator=gen) * 0.5
    draft = torch.softmax(logits[:, :num_drafts] * 0.8 + noise, -1)
    tokens = torch.multinomial(draft.reshape(-1, vocab), 1, generator=gen)
    tokens = tokens.reshape(batch, num_drafts).int()
    if batch >= 8:
        draft[0, 0, tokens[0, 0]] = 0.0  # a draft its proposal gives no mass
        target[1, num_drafts // 2] = float("nan")  # a non-finite target row
        draft[2] = target[2, :num_drafts]  # identical rows: h = 1
        tokens[3, 0] = vocab + 3  # an out-of-range draft token
        target[4, 0, :7] = 1e-40  # subnormal probabilities
        draft[4, 0, 7:14] = 0.0
        if num_drafts > 1:  # look-ahead rows that are not distributions
            draft[5, 1, 3] = 1.5
            draft[6, num_drafts - 1, 5] = float("nan")
            draft[7, 1, 0] = -0.25
    seeds = torch.randint(-(2**62), 2**62, (batch,), device="cuda", generator=gen)
    offsets = torch.randint(0, 2**40, (batch,), device="cuda", generator=gen)
    uniform = torch.rand(batch, vocab, device="cuda", generator=gen).clamp_(1e-12, 1 - 1e-7)
    gumbel = -torch.log(-torch.log(uniform))
    return tokens, draft, target, seeds, offsets, gumbel


def _verify(fused, tokens, draft, target, seeds, offsets, gumbel, monkeypatch, resample=False):
    monkeypatch.setattr(bv, "_FUSED", fused)
    seen = []

    def sample(weights):
        seen.append(weights.clone())
        return (weights.log() + gumbel).argmax(-1).int()

    uniforms = bv.counter_uniforms(seeds, offsets, tokens.shape[1])
    if resample:
        resample_uniforms = bv.counter_uniforms(seeds + 1, offsets, 1)[:, 0]
        accepted, counts = bv.block_verify(tokens, draft, target, uniforms, resample_uniforms)
    else:
        accepted, counts = bv.block_verify(tokens, draft, target, uniforms, sample_emitted=sample)
    return uniforms, accepted, counts, seen[0] if seen else None


def _bits_equal(a, b):
    """Same dtype, shape and bits (+0.0 and -0.0 differ); two NaNs count as equal."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    as_int = {2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    same = a.contiguous().view(as_int) == b.contiguous().view(as_int)
    return bool((same | (torch.isnan(a) & torch.isnan(b))).all())


def _assert_same(ref, got):
    assert torch.equal(ref[0].view(torch.int64), got[0].view(torch.int64))  # uniforms, bitwise
    assert ref[1].dtype == got[1].dtype == torch.int32 and torch.equal(ref[1], got[1])
    assert ref[2].dtype == got[2].dtype == torch.int32 and torch.equal(ref[2], got[2])
    assert (ref[3] is None) == (got[3] is None)
    if ref[3] is not None:
        assert _bits_equal(ref[3], got[3])  # the sampler's input, bitwise


@pytest.mark.parametrize("resample", [False, True])
@pytest.mark.parametrize(
    "batch,num_drafts,vocab", [(1, 1, 7), (8, 7, 2049), (33, 3, 4099), (16, 7, 200064)]
)
def test_fused_matches_eager(batch, num_drafts, vocab, resample, monkeypatch):
    case = _case(batch, num_drafts, vocab, seed=batch * 131 + num_drafts)
    fused_calls = _count_calls(monkeypatch, "_block_verify_fused")
    ref = _verify(False, *case, monkeypatch, resample=resample)
    assert not fused_calls
    got = _verify(True, *case, monkeypatch, resample=resample)
    assert len(fused_calls) == 1
    _assert_same(ref, got)


def test_fused_takes_cuda_float32_only(monkeypatch):
    tokens, draft, target, seeds, offsets, gumbel = _case(8, 7, 2049, seed=3)
    fused_calls = _count_calls(monkeypatch, "_block_verify_fused")
    uniform_calls = _count_calls(monkeypatch, "_counter_uniforms_fused")
    cpu = [t.cpu() for t in (tokens, draft, target, seeds, offsets, gumbel)]
    _verify(True, *cpu, monkeypatch)
    _verify(True, tokens, draft.bfloat16(), target.bfloat16(), seeds, offsets, gumbel, monkeypatch)
    assert not fused_calls and len(uniform_calls) == 1  # only the CUDA uniforms
    _verify(True, tokens, draft, target, seeds, offsets, gumbel, monkeypatch)
    assert len(fused_calls) == 1 and len(uniform_calls) == 2


def test_fused_cuda_graph(monkeypatch):
    case = _case(8, 7, 2049, seed=5)
    ref = _verify(False, *case, monkeypatch)
    _verify(True, *case, monkeypatch)  # compile outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _verify(True, *case, monkeypatch)
    graph.replay()
    torch.cuda.synchronize()
    _assert_same(ref, out)


def test_fused_uniforms_extremes(monkeypatch):
    seeds = torch.tensor([0, -1, 1, 2**63 - 1, -(2**63), 2**32], device="cuda")
    offsets = torch.tensor([0, 2**32 - 1, 2**32, 2**62, 1, 7], device="cuda")
    for num_draws in (1, 7, 64):
        monkeypatch.setattr(bv, "_FUSED", False)
        ref = bv.counter_uniforms(seeds, offsets, num_draws)
        monkeypatch.setattr(bv, "_FUSED", True)
        got = bv.counter_uniforms(seeds, offsets, num_draws)
        assert torch.equal(ref.view(torch.int64), got.view(torch.int64))


@pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("layout", ["strided", "unaligned"])
def test_fused_uniforms_strided_or_unaligned(dtype, layout, monkeypatch):
    """Seeds / offsets with gaps or an odd start: same values; the kernel sees aligned rows."""
    gen = torch.Generator(device="cuda").manual_seed(41)
    high = 2**62 if dtype == torch.int64 else 2**30
    base_seeds = torch.randint(-high, high, (80,), device="cuda", generator=gen).to(dtype)
    base_offsets = torch.randint(0, high, (80,), device="cuda", generator=gen).to(dtype)
    if layout == "strided":
        seeds, offsets = base_seeds[::2][:37], base_offsets[1::2][:37]
        assert seeds.stride(0) == 2
    else:
        seeds, offsets = base_seeds[1:38], base_offsets[3:40]
        assert seeds.data_ptr() % 16 != 0
    monkeypatch.setattr(bv, "_FUSED", False)
    ref = bv.counter_uniforms(seeds, offsets, 7)
    recorders = _record_launches(monkeypatch)
    monkeypatch.setattr(bv, "_FUSED", True)
    got = bv.counter_uniforms(seeds, offsets, 7)
    assert torch.equal(ref.view(torch.int64), got.view(torch.int64))
    assert recorders["_bv_uniforms_kernel"].aligned and _all_aligned(recorders)


def test_fused_unaligned_seeds_in_cuda_graph(monkeypatch):
    """An odd-start seed slice seen first inside a capture compiles nothing new."""
    tokens, draft, target, seeds, offsets, gumbel = _case(8, 7, 2049, seed=9)
    ref = _verify(False, tokens, draft, target, seeds, offsets, gumbel, monkeypatch)
    _verify(True, tokens, draft, target, seeds, offsets, gumbel, monkeypatch)  # aligned only
    odd_seeds = _unaligned_copy(seeds)
    assert odd_seeds.data_ptr() % 16 != 0
    recorders = _record_launches(monkeypatch)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _verify(True, tokens, draft, target, odd_seeds, offsets, gumbel, monkeypatch)
    graph.replay()
    torch.cuda.synchronize()
    _assert_same(ref, out)
    assert recorders["_bv_uniforms_kernel"].aligned and _all_aligned(recorders)


def test_fused_unaligned_block_inputs(monkeypatch):
    """Odd-start draft tokens are copied; odd-start probabilities run the eager form."""
    tokens, draft, target, seeds, offsets, gumbel = _case(8, 7, 2049, seed=21)
    ref = _verify(False, tokens, draft, target, seeds, offsets, gumbel, monkeypatch)
    recorders = _record_launches(monkeypatch)
    fused_calls = _count_calls(monkeypatch, "_block_verify_fused")
    odd_tokens = _unaligned_copy(tokens)
    _assert_same(ref, _verify(True, odd_tokens, draft, target, seeds, offsets, gumbel, monkeypatch))
    assert len(fused_calls) == 1
    odd_target = _unaligned_copy(target)
    _assert_same(ref, _verify(True, tokens, draft, odd_target, seeds, offsets, gumbel, monkeypatch))
    odd_draft = _unaligned_copy(draft)
    _assert_same(ref, _verify(True, tokens, odd_draft, target, seeds, offsets, gumbel, monkeypatch))
    assert len(fused_calls) == 1  # both probability cases took the eager form
    assert recorders["_bv_gather_kernel"].aligned and _all_aligned(recorders)
