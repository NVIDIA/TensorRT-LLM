# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The die-aware indexer logits' gate and per-die split lengths (CPU).

Split s of request b (``split_kv`` keys) is placed on die (s + home[b]) % 2. Die d walks its
die-local 128-key tiles t < die_split_lens(...)[b] / 128 as plain tiles
(2 (t // k) + p) k + t % k, with k = split_kv / 128 and p = (d + home[b]) % 2 (p = 0 on both dies
for a one-split request). Together the two dies must score every split of a request once, a
one-split request twice, and nothing past its last split.

A step takes the die-aware launch through ``die_logits_schedule_of_step``: an eager step on its keys
and the SM -> die table, a CUDA graph's step on the ``die_logits`` variant value of its graph.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import (
    rubin_die_logits_schedule as schedule_mod,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_die_logits_schedule import (  # noqa: E501
    DIE_LOGITS_MAX_NEXT_N,
    DIE_LOGITS_MIN_KEYS,
    DIE_LOGITS_VARIANT,
    SPLIT_KV,
    die_logits_graph_variant,
    die_logits_schedule_of_step,
    die_split_lens,
    use_die_logits,
)

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "num_domains, next_n, keys, expected",
    [
        (2, 1, DIE_LOGITS_MIN_KEYS, True),
        (2, DIE_LOGITS_MAX_NEXT_N, 64 * DIE_LOGITS_MIN_KEYS, True),
        (2, DIE_LOGITS_MAX_NEXT_N + 1, 64 * DIE_LOGITS_MIN_KEYS, False),
        (2, 1, DIE_LOGITS_MIN_KEYS - 1, False),
        (2, 1, None, False),
        (1, 1, 64 * DIE_LOGITS_MIN_KEYS, False),
        (4, 1, 64 * DIE_LOGITS_MIN_KEYS, False),
    ],
)
def test_gate(num_domains, next_n, keys, expected):
    assert use_die_logits(num_domains, next_n, keys) is expected


def _plain_tiles(die_keys: int, parity: int, split_kv: int) -> list[int]:
    k = split_kv // 128
    return [(2 * (t // k) + parity) * k + t % k for t in range(die_keys // 128)]


@pytest.mark.parametrize("split_kv", [SPLIT_KV, 2 * SPLIT_KV])
@pytest.mark.parametrize("seed", range(4))
def test_split_lens_cover_every_split(seed, split_kv):
    gen = torch.Generator().manual_seed(seed)
    edges = [0, 1, 255, 256, 257, 511, 512, 513, 767, 768, 769, 1023, 1024, 1025]
    lens = torch.tensor(
        edges + torch.randint(1, 300000, (32,), generator=gen).tolist(), dtype=torch.int32
    )
    home = torch.randint(0, 2, lens.shape, generator=gen, dtype=torch.int32)
    per_die = [die_split_lens(lens, home, d, split_kv) for d in (0, 1)]
    for d in (0, 1):
        assert per_die[d].dtype == torch.int32
        assert bool((per_die[d] % split_kv == 0).all())
    tiles_per_split = split_kv // 128
    for b, length in enumerate(lens.tolist()):
        splits = -(-length // split_kv)
        tiles = []
        for d in (0, 1):
            parity = 0 if splits <= 1 else (d + int(home[b])) % 2
            assert int(per_die[d][b]) == len(range(parity, splits, 2)) * split_kv
            tiles += _plain_tiles(int(per_die[d][b]), parity, split_kv)
        expected = list(range(tiles_per_split * splits)) * (2 if splits == 1 else 1)
        assert sorted(tiles) == sorted(expected), (length, int(home[b]))


def test_split_lens_ignore_home_high_bits():
    lens = torch.tensor([1000, 1000], dtype=torch.int32)
    assert torch.equal(
        die_split_lens(lens, torch.tensor([0, 2], dtype=torch.int32), 0),
        die_split_lens(lens, torch.tensor([0, 0], dtype=torch.int32), 0),
    )


_LONG = 1 << 18  # four requests of this many keys reach DIE_LOGITS_MIN_KEYS


def _measured(monkeypatch, measured: bool = True) -> None:
    monkeypatch.setattr(schedule_mod, "sm_die_table", lambda device: (0, 1) if measured else None)


def test_variant_needs_two_domains():
    assert die_logits_graph_variant(1, _LONG) is None
    assert die_logits_graph_variant(4, _LONG) is None
    assert die_logits_graph_variant(2, _LONG) is not None


def test_variant_does_not_depend_on_the_rank_calibration(monkeypatch):
    """Every rank must capture the same passes, so a rank without an SM -> die table declares the
    same variant and values; its value-1 graphs run the plain kernel."""
    shapes = [(b, d) for b in (1, 3, 4, 64) for d in (0, DIE_LOGITS_MAX_NEXT_N)]
    declared = []
    for measured in (True, False):
        _measured(monkeypatch, measured)
        variant = die_logits_graph_variant(2, _LONG)
        declared.append([variant.values(b, d) for b, d in shapes])
    assert declared[0] == declared[1]


def test_variant_values_and_step_value():
    variant = die_logits_graph_variant(2, _LONG)
    assert variant.name == DIE_LOGITS_VARIANT
    draft = DIE_LOGITS_MAX_NEXT_N - 1
    assert variant.values(4, draft) == (0, 1)
    assert variant.values(3, draft) == (0,), "a shape that cannot reach the keys stays plain"
    assert variant.values(64, draft + 1) == (0,), "a verify window past the gate stays plain"
    assert variant.of_step(4, draft, [_LONG] * 4) == 1
    assert variant.of_step(4, draft, [_LONG] * 3 + [_LONG - 1]) == 0
    assert variant.of_step(64, draft + 1, [_LONG] * 64) == 0


@pytest.mark.parametrize(
    "value, captured, replayed",
    [(1, [0, 1], 1), (0, [0, 1], 0), (1, [0], 0), (1, [], 1)],
)
def test_variant_replays_the_captured_value(value, captured, replayed):
    assert die_logits_graph_variant(2, _LONG).replayable(value, captured) == replayed


class _Calls:
    """Records the schedule allocation and build of ``die_logits_schedule_of_step``."""

    def __init__(self, monkeypatch) -> None:
        self.allocated, self.built = 0, []
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(schedule_mod, "allocate_die_logits_schedule", self._allocate)
        monkeypatch.setattr(schedule_mod, "build_rubin_die_logits_schedule", self._build)

    def _allocate(self, requests, device_index):
        self.allocated += 1
        return schedule_mod.RubinDieLogitsSchedule(
            home=torch.zeros(requests, dtype=torch.int32),
            schedule_meta=torch.zeros(2, 3, 2, dtype=torch.int32),
            die_state=torch.zeros(2, 8, dtype=torch.int32),
            die_sms=(2, 2),
            die_sm_words=(0b1100,),
        )

    def _build(self, context_lens, schedule):
        self.built.append((context_lens, schedule))
        return schedule


class _Manager:
    def __init__(self, homes: dict[int, int]) -> None:
        self.homes = homes

    def get_locality_domains(self, request_ids):
        return [self.homes[r] for r in request_ids]


def _pools():
    return SimpleNamespace(num_domains=2, die_logits=None, gen_requests=8)


def _graph_md(value, skip: bool = False) -> SimpleNamespace:
    """A CUDA graph's metadata: no host KV lengths, so reading them fails the test."""
    return SimpleNamespace(
        is_cuda_graph=True,
        skip_indexer_for_gen_reqs=skip,
        decode_graph_variant=lambda name: value if name == DIE_LOGITS_VARIANT else None,
        gen_indexer_kv_lens_cuda_runtime=torch.full((4,), _LONG, dtype=torch.int32),
        die_home=torch.zeros(8, dtype=torch.int32),
    )


def _eager_md(lens: list[int], homes: dict[int, int], num_contexts: int = 0) -> SimpleNamespace:
    """An eager step's metadata; ``lens`` and ``homes`` cover its context and generation rows."""
    ids = list(homes)
    gen_lens = torch.tensor(lens[num_contexts:], dtype=torch.int32)
    return SimpleNamespace(
        is_cuda_graph=False,
        skip_indexer_for_gen_reqs=False,
        decode_graph_variant=lambda name: None,
        kv_lens=torch.tensor(lens, dtype=torch.int32),
        get_indexer_kv_lens=lambda kv_lens: kv_lens,
        gen_indexer_kv_lens_cuda_runtime=gen_lens,
        kv_cache_manager=_Manager(homes),
        request_ids=ids,
        num_contexts=num_contexts,
        num_seqs=len(ids),
        max_num_requests=8,
        kv_lens_cuda=torch.zeros(1),
        die_home=None,
    )


def test_graph_step_skipping_the_indexer_selects_no_schedule(monkeypatch):
    """A die-aware graph whose step skips the generation indexer builds nothing."""
    calls, pools = _Calls(monkeypatch), _pools()
    _measured(monkeypatch)
    assert die_logits_schedule_of_step(_graph_md(1, skip=True), pools, 0, 4, 1) is None
    assert (calls.allocated, calls.built, pools.die_logits) == (0, [], None)


@pytest.mark.parametrize("value", [0, None])
def test_plain_graph_selects_no_schedule(monkeypatch, value):
    calls, pools = _Calls(monkeypatch), _pools()
    _measured(monkeypatch)
    assert die_logits_schedule_of_step(_graph_md(value), pools, 0, 4, 1) is None
    assert (calls.allocated, calls.built) == (0, [])


def test_die_graph_builds_on_the_metadata_homes_without_host_lengths(monkeypatch):
    calls, pools = _Calls(monkeypatch), _pools()
    _measured(monkeypatch)
    md = _graph_md(1)
    schedule = die_logits_schedule_of_step(md, pools, 0, 4, 1)
    assert calls.allocated == 1 and len(calls.built) == 1
    lens, built = calls.built[0]
    assert schedule is built and lens is md.gen_indexer_kv_lens_cuda_runtime
    assert built.home is md.die_home and built.die_state is pools.die_logits.die_state
    die_logits_schedule_of_step(md, pools, 0, 4, 1)
    assert calls.allocated == 1, "the schedule is allocated once"


def test_eager_step_without_an_sm_die_table_runs_plain(monkeypatch):
    """Two locality domains and an eligible step, but no measured SM -> die table."""
    calls, pools = _Calls(monkeypatch), _pools()
    _measured(monkeypatch, measured=False)
    md = _eager_md([_LONG] * 4, {r: r & 1 for r in range(4)})
    assert die_logits_schedule_of_step(md, pools, 0, 4, 1) is None
    assert (calls.allocated, calls.built, md.die_home) == (0, [], None)


def test_die_graph_without_an_sm_die_table_runs_plain(monkeypatch):
    calls, pools = _Calls(monkeypatch), _pools()
    _measured(monkeypatch, measured=False)
    assert die_logits_schedule_of_step(_graph_md(1), pools, 0, 4, 1) is None
    assert (calls.allocated, calls.built, pools.die_logits) == (0, [], None)


def test_eager_step_below_the_keys_runs_plain(monkeypatch):
    calls, pools = _Calls(monkeypatch), _pools()
    _measured(monkeypatch)
    md = _eager_md([_LONG] * 3 + [_LONG - 1], {r: 1 for r in range(4)})
    assert die_logits_schedule_of_step(md, pools, 0, 4, 1) is None
    assert (calls.allocated, calls.built, md.die_home) == (0, [], None)


def test_eager_step_reads_the_homes_from_the_kv_cache(monkeypatch):
    """A context row first, then generation rows homed on domains 1, 0, 1, 1: the homes are the
    cache manager's in block-table row order, and the schedule built from them puts split 0 of a
    request homed on domain 1 on die 1."""
    calls, pools = _Calls(monkeypatch), _pools()
    _measured(monkeypatch)
    homes = {70: 0, 11: 1, 12: 0, 13: 1, 14: 1}
    lens = [9000, _LONG, _LONG, 2 * _LONG, 700]
    md = _eager_md(lens, homes, num_contexts=1)
    schedule = die_logits_schedule_of_step(md, pools, 1, 4, 1)
    assert (calls.allocated, len(calls.built)) == (1, 1)
    assert schedule.home is md.die_home
    assert md.die_home.tolist() == [1, 0, 1, 1, 0, 0, 0, 0]
    gen_lens = md.gen_indexer_kv_lens_cuda_runtime
    per_die = [die_split_lens(gen_lens, schedule.home[:4], d).tolist() for d in (0, 1)]
    # 700 keys = splits 0, 1, 2 of a request homed on domain 1: die 1 holds 0 and 2, die 0 holds 1.
    assert (per_die[0][3], per_die[1][3]) == (SPLIT_KV, 2 * SPLIT_KV)
