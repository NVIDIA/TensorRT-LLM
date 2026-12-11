# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_LOAD_COPY_SLICES: lazy checkpoint slices are copied into owned buffers (byte-identical), off by default."""

from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tensorrt_llm._torch.models.checkpoints.hf import musespark_open_weight_mapper as M

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def lazy(tmp_path):
    w13 = torch.arange(8 * 6 * 4, dtype=torch.int32).reshape(8, 6, 4).to(torch.uint8)
    norm = torch.linspace(0, 1, 64, dtype=torch.bfloat16)
    path = tmp_path / "shard.safetensors"
    save_file({"l.experts.w13_weight": w13, "l.norm.weight": norm}, str(path))
    h = safe_open(str(path), framework="pt", device="cpu")
    weights = {k: h.get_slice(k) for k in h.keys()}
    return weights, w13, norm, h


def _acct():
    return SimpleNamespace(consumed=set())


def test_off_by_default_returns_the_slice_as_before(lazy, monkeypatch):
    monkeypatch.delenv(M._COPY_SLICES_ENV, raising=False)
    weights, w13, norm, _ = lazy
    assert torch.equal(M._materialize(weights, "l.norm.weight", _acct()), norm)
    assert torch.equal(M._slice_experts(weights, "l.experts.w13_weight", 2, 5, _acct()), w13[2:5])


def test_copies_are_byte_identical_and_owned(lazy, monkeypatch):
    monkeypatch.setenv(M._COPY_SLICES_ENV, "1")
    weights, w13, norm, _ = lazy
    a = M._materialize(weights, "l.norm.weight", _acct())
    b = M._slice_experts(weights, "l.experts.w13_weight", 2, 5, _acct())
    c = M._slice_experts(weights, "l.experts.w13_weight", 0, 0, _acct(), expert_ids=[6, 1, 3])
    assert torch.equal(a, norm) and a.dtype == norm.dtype
    assert torch.equal(b, w13[2:5]) and b.is_contiguous()
    assert torch.equal(c, w13[[6, 1, 3]])
    # owned: writing the copy never reaches the checkpoint bytes
    b.fill_(0)
    again = M._slice_experts(weights, "l.experts.w13_weight", 2, 5, _acct())
    assert torch.equal(again, w13[2:5])


def test_non_cpu_and_non_lazy_values_pass_through(monkeypatch):
    monkeypatch.setenv(M._COPY_SLICES_ENV, "1")
    t = torch.ones(3)
    assert M._materialize({"k": t}, "k", _acct()) is t  # not a lazy slice: unchanged object
    assert M._owned("not a tensor") == "not a tensor"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned mode needs CUDA")
def test_pinned_mode_is_byte_identical_and_page_locked(lazy, monkeypatch):
    monkeypatch.setenv(M._COPY_SLICES_ENV, "pinned")
    weights, w13, _, _ = lazy
    b = M._slice_experts(weights, "l.experts.w13_weight", 2, 5, _acct())
    assert torch.equal(b, w13[2:5]) and b.is_pinned()


def test_pinned_mode_without_cuda_falls_back_to_a_clone(lazy, monkeypatch):
    monkeypatch.setenv(M._COPY_SLICES_ENV, "pinned")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    weights, w13, _, _ = lazy
    b = M._slice_experts(weights, "l.experts.w13_weight", 2, 5, _acct())
    assert torch.equal(b, w13[2:5]) and not b.is_pinned()
