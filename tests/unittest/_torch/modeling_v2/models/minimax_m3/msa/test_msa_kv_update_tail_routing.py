# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MSA metadata fills its out_cache_loc tail itself whenever the kv_update_tail launch does not (CPU, no
model); the op's values are certified by ops/attention/test_m3_msa_kv_update_tail.py."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.minimax_m3 import msa_backend
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.pyexecutor.runtime_hooks import MsaRuntimePolicy

pytestmark = pytest.mark.cpu_only

Meta = msa_backend.MiniMaxM3MsaSparseAttentionMetadata
STALE = 7


def _meta(monkeypatch, tail, start, total_q=4, length=10):
    calls = []

    def kv_update(*args):
        calls.append(("kv_update", args[11].clone()))
        return True

    def kv_update_tail(*args):
        calls.append(("tail", args[-1], args[11].clone()))
        return tail == "takes"

    monkeypatch.setattr(
        TrtllmAttentionMetadata, "on_update_kv_lens", lambda self: calls.append(("super",))
    )
    monkeypatch.setattr(Meta, "num_seqs", property(lambda self: 2))
    monkeypatch.setattr(Meta, "num_tokens", property(lambda self: total_q))
    md = Meta.__new__(Meta)
    md.msa_policy = MsaRuntimePolicy(
        kv_update=kv_update, kv_update_tail=kv_update_tail if tail != "none" else None
    )
    md._msa_subpage_expanded = True
    md._msa_tail_start = start
    md.msa_out_cache_loc = torch.full((length,), STALE, dtype=torch.int32)
    md._msa_fields_ready = True
    md._msa_kv_lens_dynamic = True
    md.kv_cache_manager = SimpleNamespace(tokens_per_block=128)
    md._msa_prefill_n_valid_blocks = None
    md.msa_n_valid_blocks = torch.zeros(length, dtype=torch.int32)
    md.msa_cu_kv_lens = None
    for name in ("kv_lens_cuda", "msa_kv_lens_staged", "seq_lens_cuda", "msa_seq_lens_cuda"):
        # a read-only property (seq_lens_cuda on the attention interface) is fed through its backing field
        attr = getattr(Meta, name, None)
        if isinstance(attr, property) and attr.fset is None:
            name = "_" + name
        setattr(md, name, torch.zeros(4, dtype=torch.int32))
    for name in ("msa_q_batch_row", "msa_q_intra"):
        setattr(md, name, torch.zeros(length, dtype=torch.int32))
    md.msa_block_table = torch.zeros(2, 3, dtype=torch.int32)
    return md, calls


# A declined tail launch fills, then runs the stock update; with no tail op, or a tail over the live rows, the
# metadata fills the tail before the stock update.
@pytest.mark.parametrize(
    "tail, start, expected",
    [
        ("declines", 6, ["super", "tail", "kv_update"]),
        ("none", 6, ["super", "kv_update"]),
        ("takes", 3, ["super", "kv_update"]),
    ],
)
def test_the_metadata_fills_the_tail_otherwise(monkeypatch, tail, start, expected):
    md, calls = _meta(monkeypatch, tail, start)
    md.on_update_kv_lens()
    loc = calls[-1][-1]
    assert [c[0] for c in calls] == expected
    assert bool((loc[start:] == -1).all()) and bool((loc[:start] == STALE).all())
    if tail == "declines":
        assert bool((calls[1][2] == STALE).all())
