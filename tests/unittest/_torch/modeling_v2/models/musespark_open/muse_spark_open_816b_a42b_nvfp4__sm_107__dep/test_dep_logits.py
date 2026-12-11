# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``dep_logits_bf16`` (the DEP target's ``logits.py``).

Host part (``logits.py`` loaded from its file; no built package): the installer re-classes only
the built-in target processor, refuses beside the T path's split sampler and changes nothing
then, and is idempotent; the re-classed ``forward`` selects the same rows as
``LogitsProcessor.forward`` (last token per sequence without context logits, every row with
them) and hands the soft cap the LM head's logits unwidened.

Device part (sm107 with the built package; skipped elsewhere): the re-classed built-in
``MuseSparkOpenLogitsProcessor`` is bitwise the built-in one on BF16 logits of a decode step's
rows (FP32 result, values over several decades), with and without context logits.
"""

from __future__ import annotations

import importlib.util
import types
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[7]
_DEP_DIR = (
    _ROOT / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open"
    "/muse_spark_open_816b_a42b_nvfp4__sm_107__dep"
)


def _load():
    spec = importlib.util.spec_from_file_location("_dep_logits_under_test", _DEP_DIR / "logits.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LOGITS = _load()
M, CAP = 0.5, 30.0


def _reference_soft_cap(logits, multiplier, soft_cap):
    return soft_cap * torch.tanh(logits.float() * multiplier / soft_cap)


class MuseSparkOpenLogitsProcessor(torch.nn.Module):
    """A host stand-in with the built-in processor's name and its forward (widen, then cap)."""

    def __init__(self):
        super().__init__()
        self.logit_multiplier, self.soft_cap = M, CAP

    def forward(self, hidden_states, lm_head, attn_metadata, return_context_logits=False):
        if not return_context_logits:
            if attn_metadata is not None:
                last = torch.cumsum(attn_metadata.seq_lens_cuda, dim=0, dtype=torch.long) - 1
                hidden_states = hidden_states[last]
            else:
                hidden_states = hidden_states[-1]
        logits = lm_head(hidden_states).float()
        return _reference_soft_cap(logits, self.logit_multiplier, self.soft_cap)


def _llm():
    return types.SimpleNamespace(logits_processor=MuseSparkOpenLogitsProcessor())


def test_the_installer_reclasses_the_builtin_processor_once():
    llm = _llm()
    processor = llm.logits_processor
    LOGITS.install(llm, False, _reference_soft_cap)
    assert isinstance(processor, LOGITS.DepLogitsBf16)
    assert isinstance(processor, MuseSparkOpenLogitsProcessor)
    cls = type(processor)
    LOGITS.install(llm, False, _reference_soft_cap)
    assert type(processor) is cls and llm.logits_processor is processor


@pytest.mark.parametrize("split", [True, False])
def test_the_installer_refuses_and_changes_nothing(split):
    llm = _llm() if split else types.SimpleNamespace(logits_processor=torch.nn.Identity())
    before = type(llm.logits_processor)
    match = "split sampler" if split else "Identity"
    with pytest.raises(ValueError, match=match):
        LOGITS.install(llm, split, _reference_soft_cap)
    assert type(llm.logits_processor) is before


@pytest.mark.parametrize("context", [True, False])
def test_the_forward_selects_the_same_rows_and_caps_the_unwidened_logits(context):
    torch.manual_seed(0)
    head = torch.nn.Linear(16, 40, bias=False).to(torch.bfloat16)
    hidden = torch.randn(12, 16).to(torch.bfloat16)
    metadata = types.SimpleNamespace(seq_lens_cuda=torch.tensor([3, 4, 5]))
    builtin = MuseSparkOpenLogitsProcessor()
    want = builtin.forward(hidden, head, metadata, return_context_logits=context)
    seen = []

    def capture(logits, multiplier, soft_cap):
        seen.append(logits.dtype)
        return _reference_soft_cap(logits, multiplier, soft_cap)

    llm = types.SimpleNamespace(logits_processor=MuseSparkOpenLogitsProcessor())
    LOGITS.install(llm, False, capture)
    got = llm.logits_processor.forward(hidden, head, metadata, return_context_logits=context)
    assert seen == [torch.bfloat16]
    assert got.dtype == torch.float32 and torch.equal(got, want)
    assert got.shape[0] == (12 if context else 3)
    last = llm.logits_processor.forward(hidden, head, None, return_context_logits=False)
    assert torch.equal(last, builtin.forward(hidden, head, None, return_context_logits=False))


def _sm107() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


@pytest.mark.skipif(not _sm107(), reason="needs an sm_107 device")
@pytest.mark.parametrize("context", [True, False])
@pytest.mark.parametrize("rows", [8, 192, 256])
def test_device_the_reclassed_processor_is_bitwise_the_builtin(context, rows):
    from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenLogitsProcessor
    from tensorrt_llm._torch.modules.logit_soft_cap import soft_capped_logits

    gen = torch.Generator().manual_seed(rows)
    vocab, hidden_size = 4096 * 3 + 17, 256
    head = torch.nn.Linear(hidden_size, vocab, bias=False, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        head.weight.copy_(torch.randn(vocab, hidden_size, generator=gen).to(torch.bfloat16))
    scale = 10.0 ** torch.randint(-3, 2, (rows, 1), generator=gen).float()
    hidden = (torch.randn(rows, hidden_size, generator=gen) * scale).to(torch.bfloat16).cuda()
    metadata = types.SimpleNamespace(
        seq_lens_cuda=torch.full((rows // 8,), 8, dtype=torch.int32, device="cuda")
    )
    builtin = MuseSparkOpenLogitsProcessor(logit_multiplier=0.8, soft_cap=30.0)
    want = builtin.forward(hidden, head, metadata, return_context_logits=context)
    llm = types.SimpleNamespace(
        logits_processor=MuseSparkOpenLogitsProcessor(logit_multiplier=0.8, soft_cap=30.0)
    )
    LOGITS.install(llm, False, soft_capped_logits)
    got = llm.logits_processor.forward(hidden, head, metadata, return_context_logits=context)
    torch.cuda.synchronize()
    assert got.dtype == torch.float32
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))
