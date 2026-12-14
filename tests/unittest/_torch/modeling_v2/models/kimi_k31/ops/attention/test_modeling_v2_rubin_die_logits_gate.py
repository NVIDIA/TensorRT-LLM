# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The die-aware indexer logits' gate and per-die split lengths (CPU).

Split s of request b (``split_kv`` keys) is placed on die (s + home[b]) % 2. Die d walks its
die-local 128-key tiles t < die_split_lens(...)[b] / 128 as plain tiles
(2 (t // k) + p) k + t % k, with k = split_kv / 128 and p = (d + home[b]) % 2 (p = 0 on both dies
for a one-split request). Together the two dies must score every split of a request once, a
one-split request twice, and nothing past its last split.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_die_logits_schedule import (  # noqa: E501
    DIE_LOGITS_MAX_NEXT_N,
    DIE_LOGITS_MIN_KEYS,
    SPLIT_KV,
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
