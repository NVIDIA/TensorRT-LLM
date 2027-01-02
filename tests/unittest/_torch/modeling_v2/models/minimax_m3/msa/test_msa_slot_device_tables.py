# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The family MSA metadata builds the slot mapping's device tables only when no H2D cache is active, unless the
metadata subclass sets `msa_slot_device_tables` (CPU only).
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa import msa_backend
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.copy_plan import msa_copy_plan

pytestmark = pytest.mark.cpu_only

Meta = msa_backend.MiniMaxM31MsaSparseAttentionMetadata


class _NoTables(Meta):
    msa_slot_device_tables = False


class _Stop(Exception):
    """Raised by the stand-in slot mapping once it has seen its arguments."""


def _device_tables(monkeypatch, cls, copier) -> bool:
    seen = {}

    def mapping(**kwargs):
        seen.update(kwargs)
        raise _Stop

    monkeypatch.setattr(msa_backend, "build_paged_kv_slot_mapping", mapping)
    monkeypatch.setattr(msa_backend.device_copy, "current", lambda: copier)
    md = cls.__new__(cls)
    md._msa_buffers_ready = True
    md._msa_cache_device = None
    md.request_ids = [0]
    md._msa_qo_lens_cpu = torch.tensor([4], dtype=torch.int32)
    md._msa_kv_lens_cpu = torch.tensor([4], dtype=torch.int32)
    md._msa_qo_offset_cpu = torch.tensor([0], dtype=torch.int32)
    md.kv_cache_manager = SimpleNamespace(
        tokens_per_block=128, get_buffers=lambda layer_idx: torch.empty(1)
    )
    with pytest.raises(_Stop):
        md._build_msa_fields()
    return seen["device_tables"]


@pytest.mark.parametrize(
    "cls, merge, cache, expected",
    [
        (Meta, False, False, True),
        (Meta, True, False, True),
        (Meta, False, True, False),
        (Meta, True, True, False),
        (_NoTables, False, False, False),
    ],
)
def test_slot_mapping_device_tables(monkeypatch, cls, merge, cache, expected) -> None:
    plan = msa_copy_plan(enabled=merge, cache_metadata=cache)
    assert bool(plan.merge) == merge
    assert plan.private_metadata_buffers == cache
    assert bool(plan) == (merge or cache)
    assert not msa_copy_plan(enabled=False)
    copier = SimpleNamespace(metadata_copies={} if cache else None) if plan else None
    assert _device_tables(monkeypatch, cls, copier) is expected
