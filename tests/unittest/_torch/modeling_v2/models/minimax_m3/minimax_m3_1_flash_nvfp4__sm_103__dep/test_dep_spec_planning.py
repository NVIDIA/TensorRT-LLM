# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The host-side planning of the MiniMax-M3.1 sm_103 DEP ModelCore's LM heads and speculative decoding: the wide head
group's vocab-slice layout, the top-p renorm's launch plan, the DSpark worker's preconditions, its per-call drafter
PDL and the drafter merge hooks' operand checks. CPU only."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.spec import (  # noqa: E501
        decode_merge,
        glue,
        later_key_merge,
        lmhead_tp,
        sampler,
        worker,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.cpu_only


def test_wide_group_holds_each_vocab_slice_once():
    node_groups = [list(range(n * lmhead_tp.TP, (n + 1) * lmhead_tp.TP)) for n in range(4)]
    group = list(range(16))
    lay = lmhead_tp._wide_layout(group, node_groups, 16)
    assert sorted(q for _, _, q in lay) == list(range(16))
    # Rank p of node n holds slice p * 4 + n, so the 4 ranks with index p hold node-local shard p.
    assert all(q == p * 4 + n for n, p, q in lay)
    assert lmhead_tp._wide_pull_order(lay, 16) == [
        0,
        4,
        8,
        12,
        1,
        5,
        9,
        13,
        2,
        6,
        10,
        14,
        3,
        7,
        11,
        15,
    ]


def test_dspark_worker_preconditions():
    class _Worker:
        pass

    drafter = SimpleNamespace(has_markov_head=True, logit_multiplier=1.0, logit_softcap=None)
    assert "not the in-tree DSparkWorker" in worker.declines(_Worker(), drafter)
    assert "logit transform" in worker.declines(
        worker.DSparkWorker.__new__(worker.DSparkWorker),
        SimpleNamespace(has_markov_head=True, logit_multiplier=2.0, logit_softcap=None),
    )
    assert "Markov head" in worker.declines(
        worker.DSparkWorker.__new__(worker.DSparkWorker),
        SimpleNamespace(has_markov_head=False),
    )
    assert worker.declines(worker.DSparkWorker.__new__(worker.DSparkWorker), drafter) == ""


@pytest.mark.parametrize(
    "world_size, requests, pdl", [(16, 1, False), (32, 7, True), (32, 8, False)]
)
def test_drafter_forward_pdl_follows_its_request_count(world_size, requests, pdl):
    calls = []

    class _Drafter:
        def dflash_forward(self, **kwargs):
            calls.append(kwargs)

    dep_worker = worker.DepDSparkWorker.__new__(worker.DepDSparkWorker)
    dep_worker.draft_pdl_max_requests = glue.DRAFT_PDL_MAX_REQUESTS[world_size]
    noise = SimpleNamespace(shape=(requests, 8, 16))
    dep_worker._draft_block_forward(_Drafter(), None, noise_embedding=noise, query_positions=None)
    assert calls == [{"noise_embedding": noise, "query_positions": None, "enable_pdl": pdl}]


@pytest.mark.parametrize("rows", [1, 80, 1100])
def test_renorm_launches_cover_every_row_once(rows):
    sms = 148
    launches = sampler.renorm_launches(rows, sms)
    # Consecutive, non-overlapping launches covering rows [0, rows), each within the workspace's rows and with a CTA
    # count that the device holds at once.
    assert launches[0][0] == 0 and launches[-1][1] == rows
    for (start, end, ctas), nxt in zip(launches, launches[1:] + [(rows, None, None)]):
        assert start < end == nxt[0]
        assert end - start <= sampler.TOPP_MAX_ROWS
        assert 1 <= ctas <= sampler.TOPP_MAX_CTAS_PER_ROW
        assert ctas == 1 or ctas * (end - start) <= sms


def _merge_operands(batch):
    query = torch.zeros(batch, 8, 64, 128, dtype=torch.bfloat16)
    key = torch.zeros(batch, 8, 4, 128, dtype=torch.bfloat16)
    value = torch.zeros(batch, 8, 4, 128, dtype=torch.bfloat16)
    cache = torch.zeros(2 * batch, 2, 4, 32, 128, dtype=torch.bfloat16)
    tables = torch.arange(2 * batch, dtype=torch.int32).view(batch, 2)
    seq_lens = torch.full((batch,), 40, dtype=torch.int32)
    out = torch.full((batch * 8, 64, 128), 7.0, dtype=torch.bfloat16)
    return query, key, value, cache, tables, seq_lens, out


@pytest.mark.parametrize("batch", [24, 25])
def test_merge_hooks_take_at_most_24_requests(batch):
    query, key, value, cache, tables, seq_lens, out = _merge_operands(batch)
    eligible = batch <= later_key_merge.MAX_BATCH
    assert later_key_merge.takes(out, query, key, value) is eligible
    assert (
        decode_merge.takes(query, key, value, cache, tables, seq_lens, (4095, 4095), out)
        is eligible
    )
    if eligible:
        return
    sentinel = out.clone()
    lse = torch.zeros(batch * 8 * 64, dtype=torch.float32)
    assert not decode_merge.decode_merge(
        query, key, value, cache, tables, seq_lens, 64, (4095, 4095), out,
        draft_model=None, pdl_max_requests=7,
    )  # fmt: skip
    assert not later_key_merge.merge_later_keys(
        out, lse, query, key, value, 128**-0.5, 4095, pdl_max_requests=7
    )
    assert torch.equal(out, sentinel)


def test_decode_merge_declines_strided_metadata():
    query, key, value, cache, tables, seq_lens, out = _merge_operands(2)
    window = (4095, 4095)
    assert decode_merge.takes(query, key, value, cache, tables, seq_lens, window, out)
    strided_lens = torch.full((4,), 40, dtype=torch.int32)[::2]
    assert not decode_merge.takes(query, key, value, cache, tables, strided_lens, window, out)
    strided_tables = torch.zeros(2, 4, dtype=torch.int32)[:, ::2]
    assert not decode_merge.takes(query, key, value, cache, strided_tables, seq_lens, window, out)
