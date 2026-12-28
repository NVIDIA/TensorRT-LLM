# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The k2q CSR worklist of `msa_ctx/k2q.py` equals the packaged plain build plus its LPT reorder.

For a random top-16 selection, `k2q.build` and each builder entry that takes the call must match the plain build's
row_ptr, split_counts, work count, per-head q_indices and qsplit_indices, and work list. Three step shapes cover the
fused entry, the persistent entry (work list compared in LPT order) and the plain-build fallback (emission order kept).
"""

import importlib.util

import pytest
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
    pytest.skip("the dep4ctx k2q builder runs on sm_103", allow_module_level=True)
if importlib.util.find_spec("fmha_sm100") is None:
    pytest.skip("the packaged MSA kernels (fmha_sm100) are not installed", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep4ctx.msa_ctx import (  # noqa: E402, E501
    k2q,
)

HEADS = 4  # One index head per KV head.
TOPK = 16
PAGE = 128
QHEAD_PER_KV = 16


class _Metadata:
    _msa_csr_workspace = None


class _RecordingExtension:
    """The k2q extension, keeping a copy of the work list each plain build writes."""

    def __init__(self, ext):
        self._ext = ext
        self.plain_work_lists = []

    def __getattr__(self, name):
        return getattr(self._ext, name)

    def run_build_k2q_csr_with_schedule(self, *args):
        self._ext.run_build_k2q_csr_with_schedule(*args)
        self.plain_work_lists.append(args[5].clone())


def _selection(qo_lens, kv_lens, seed):
    """A causal top-16 selection [heads, tokens, 16]: the own page and up to 15 earlier pages, -1 padded."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    n_valid = torch.cat(
        [
            (kv - qo + torch.arange(qo, device="cuda")) // PAGE + 1
            for qo, kv in zip(qo_lens, kv_lens)
        ]
    )
    tokens = int(n_valid.shape[0])
    max_valid = int(n_valid.max())
    scores = torch.rand((HEADS, tokens, max_valid), device="cuda", generator=gen)
    pages = torch.arange(max_valid, device="cuda")
    scores = scores.masked_fill(pages >= (n_valid - 1)[None, :, None], -1.0)
    picked = scores.topk(min(TOPK - 1, max_valid), dim=-1)
    others = torch.where(picked.values >= 0, picked.indices, -1)
    local = (n_valid - 1).expand(HEADS, tokens)[..., None]
    table = torch.full((HEADS, tokens, TOPK), -1, dtype=torch.int64, device="cuda")
    table[..., : others.shape[-1]] = others
    table[..., -1:] = local
    big = torch.iinfo(torch.int64).max
    table = torch.where(table < 0, big, table).sort(dim=-1).values
    return torch.where(table == big, -1, table).to(torch.int32).contiguous()


def _cumsum(lens):
    return torch.tensor(
        [0] + list(torch.tensor(lens).cumsum(0).tolist()), dtype=torch.int32, device="cuda"
    )


def _like(buffers):
    return [torch.full_like(t, -7) for t in buffers]


def _check_items(mine, ref, work, lpt_order=True):
    """The same first `work` work items, `mine` in LPT order unless `lpt_order` is False."""
    mine_items = [tuple(row) for row in mine[:work].tolist()]
    assert sorted(mine_items) == sorted(tuple(row) for row in ref[:work].tolist())
    if lpt_order:
        keys = [(-m[3], m[0], m[1], m[2]) for m in mine_items]
        assert keys == sorted(keys)


@pytest.mark.parametrize(
    "qo_lens, kv_lens, fused, persistent",
    [
        ((512, 300, 77), (900, 300, 2000), True, True),
        ((1024,), (600_000,), False, True),
        ((256,), (1_000_000,), False, False),
    ],
    ids=["fused", "past_reorder_budget", "both_decline"],
)
def test_k2q_matches_plain_build_and_lpt_reorder(monkeypatch, qo_lens, kv_lens, fused, persistent):
    ext = k2q.extension()
    recorder = _RecordingExtension(ext)
    monkeypatch.setattr(k2q, "extension", lambda: recorder)
    q2k = _selection(qo_lens, kv_lens, seed=0)
    cu_q, cu_kv = _cumsum(qo_lens), _cumsum(kv_lens)
    total_q = sum(qo_lens)
    total_rows = sum(-(-kv // PAGE) for kv in kv_lens)
    max_q, max_kv = max(qo_lens), max(kv_lens)
    metadata = _Metadata()
    row_ptr, q_indices, schedule = k2q.build(
        q2k,
        cu_q,
        cu_kv,
        page_size=PAGE,
        max_seqlen_k=max_kv,
        max_seqlen_q=max_q,
        total_rows=total_rows,
        qhead_per_kv=QHEAD_PER_KV,
        metadata=metadata,
    )
    built = [
        row_ptr,
        q_indices,
        schedule.scheduler_metadata,
        schedule.work_count,
        schedule.qsplit_indices,
        schedule.split_counts,
    ]
    target = int(schedule.target_q_per_cta)
    capacity = int(schedule.scheduler_metadata.shape[0])

    def args(buffers):
        mkv = (max(max_kv, PAGE) + PAGE - 1) // PAGE
        return (q2k, cu_q, cu_kv, *buffers, TOPK, PAGE, total_rows, mkv, target, capacity, max_q)

    ref = _like(built)
    ext.run_build_k2q_csr_with_schedule(*args(ref))
    fits, block, key = k2q._lpt_key(capacity, target, total_q * TOPK, total_rows, HEADS)
    reordered = bool(fits and ext.run_lpt_reorder(ref[2], ref[3], *key))
    fused_out, persistent_out = _like(built), _like(built)
    assert bool(fits and ext.run_build_k2q_csr_lpt_fused(*args(fused_out), *key)) == fused
    assert bool(ext.run_build_k2q_csr_lpt_persist(*args(persistent_out))) == persistent
    torch.cuda.synchronize()
    work = int(ref[3].item())
    candidates = [built] + ([fused_out] if fused else []) + ([persistent_out] if persistent else [])
    lists = ref[0][
        :, -1
    ].tolist()  # each KV head's k2q list length (the slots past it are never read)
    for outs in candidates:
        for index in (0, 3, 5):  # row_ptr, work_count, split_counts
            assert torch.equal(outs[index], ref[index])
        for index in (1, 4):  # q_indices, qsplit_indices
            for head, length in enumerate(lists):
                assert torch.equal(outs[index][head, :length], ref[index][head, :length])
        if reordered:
            assert torch.equal(outs[2][:work], ref[2][:work])
        elif outs is built and not persistent:
            # Both entries declined: the plain build ran inside k2q.build and its emission order is kept.
            assert len(recorder.plain_work_lists) == 1
            assert torch.equal(outs[2][:work], recorder.plain_work_lists[0][:work])
            _check_items(outs[2], ref[2], work, lpt_order=False)
        else:
            _check_items(outs[2], ref[2], work)
