# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Mistral 5 Flash accuracy/sanity helpers."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType

import pytest
import torch


def _find_defs_root() -> Path:
    """Walk ancestor directories until ``tests/integration/defs`` is located."""
    rel = Path("tests/integration/defs/accuracy/modeling_v2/mistral_5_flash/sanity_check.py")
    for parent in Path(__file__).resolve().parents:
        if (parent / rel).is_file():
            return parent / "tests/integration/defs"
    raise FileNotFoundError(f"Could not locate {rel} from {__file__}")


def _load_sanity_check_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Import ``accuracy.modeling_v2.mistral_5_flash.sanity_check`` via normal module import."""
    monkeypatch.syspath_prepend(str(_find_defs_root()))
    return importlib.import_module("accuracy.modeling_v2.mistral_5_flash.sanity_check")


@pytest.mark.cpu_only
def test_compare_logits_exact_and_perturbed(monkeypatch: pytest.MonkeyPatch) -> None:
    sc = _load_sanity_check_module(monkeypatch)
    gen = torch.Generator().manual_seed(77)
    ref = torch.randn((8, 64), generator=gen)

    exact = sc.compare_logits(ref, ref)
    assert exact.num_positions == 8
    assert exact.vocab_size == 64
    assert exact.top1_agreement == 1.0
    assert exact.top5_overlap == 1.0
    assert exact.cosine_similarity == pytest.approx(1.0, abs=1e-6)
    assert exact.max_abs_diff == 0.0
    assert exact.kl_div_ref_to_cand == pytest.approx(0.0, abs=1e-6)

    perturbed = ref + 1e-3 * torch.randn((8, 64), generator=gen)
    near = sc.compare_logits(perturbed, ref)
    assert near.top1_agreement == 1.0
    assert near.cosine_similarity > 0.9999
    assert near.kl_div_ref_to_cand < 1e-4

    with pytest.raises(ValueError, match="shapes do not match"):
        sc.compare_logits(ref, ref[:, :32])


@pytest.mark.cpu_only
def test_check_sparse_topk_activation_uses_shared_extra_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sc = _load_sanity_check_module(monkeypatch)
    # Requests strictly <= 2048 fail sparse_topk_exceeded.
    with pytest.raises(AssertionError, match="no request outgrew the TopK budget 2048"):
        sc.check_sparse_topk_activation([512, 2000], [16, 48], index_topk=2048)

    # A request whose attended length (prompt + gen - 1) > 2048 passes and reports evidence.
    evidence = sc.check_sparse_topk_activation([512, 2400], [16, 12], index_topk=2048)
    assert "2411" in evidence
    assert "TopK 2048" in evidence
