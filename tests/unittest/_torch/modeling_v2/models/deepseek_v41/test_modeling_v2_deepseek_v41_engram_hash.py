# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The family's Engram look-back hash (`engram_hash.EngramHash`, every target's) over context chunks longer than the
history ring equals the token-by-token look-back."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.engram_hash import ENGRAM_RING as _RING
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.engram_hash import EngramHash

pytestmark = pytest.mark.cpu_only

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SLOTS, MAX_N, HEADS, LAYERS, VOCAB = 4, 3, 8, 2, 1000


def _hash():
    h = EngramHash.__new__(EngramHash)
    h.max_n, h.pad_id = MAX_N, 7
    h.token_map = torch.arange(VOCAB, device=DEV) % 613
    rng = np.random.default_rng(0)
    h.mults = torch.tensor(rng.integers(0, 1 << 40, size=(LAYERS, MAX_N)) * 2 + 1, device=DEV)
    h.primes = torch.tensor(rng.integers(500, 1000, size=(LAYERS, MAX_N - 1, HEADS)), device=DEV)
    return h


def _run(h, steps):
    """steps: [(slot, first position, tokens)] per step -> hashes per (slot, position)."""
    hist = torch.full((SLOTS + 1, _RING), h.pad_id, dtype=torch.int32, device=DEV)
    out = {}
    for step in steps:
        ids = torch.tensor([t for _, _, toks in step for t in toks], device=DEV)
        pos = torch.tensor([p + i for _, p, toks in step for i in range(len(toks))], device=DEV)
        slot = torch.tensor([s for s, _, toks in step for _ in toks], device=DEV)
        got = h.lookback(ids, pos, slot, hist)
        for r in range(len(ids)):
            out[(int(slot[r]), int(pos[r]))] = got[r]
    return out


@pytest.mark.parametrize("chunk", [5, _RING + 1, 2100])
def test_chunked_equals_token_by_token(chunk):
    h = _hash()
    gen = torch.Generator().manual_seed(chunk)
    seqs = {
        s: torch.randint(0, VOCAB, (n,), generator=gen).tolist()
        for s, n in ((0, 2 * chunk + 3), (2, chunk + 1))
    }
    ref = _run(h, [[(s, p, [toks[p]])] for s, toks in seqs.items() for p in range(len(toks))])
    # context chunks of `chunk` tokens of both requests in the same steps, then one decode token each
    steps, starts = [], {s: 0 for s in seqs}
    while any(starts[s] < len(seqs[s]) - 1 for s in seqs):
        step = []
        for s, toks in seqs.items():
            end = min(starts[s] + chunk, len(toks) - 1)
            if end > starts[s]:
                step.append((s, starts[s], toks[starts[s] : end]))
                starts[s] = end
        steps.append(step)
    steps.append([(s, len(toks) - 1, [toks[-1]]) for s, toks in seqs.items()])
    got = _run(h, steps)
    assert got.keys() == ref.keys()
    for k in ref:
        assert torch.equal(got[k], ref[k]), k


def test_ids_past_the_tokenizer_map_as_clamped_reads(tmp_path):
    """With config.vocab_size above the tokenizer's size, the look-back seeds' unclamped map reads of every admitted id
    give the compressed id a clamped read gives."""
    words = ["<pad>", "a", "A", "b", "c"]  # "a" and "A" share a compressed id
    Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="<pad>")).save(
        str(tmp_path / "tokenizer.json")
    )
    cfg = SimpleNamespace(
        vocab_size=len(words) + 3,
        engram_max_ngram_size=3,
        engram_n_heads=2,
        engram_layer_ids=[1],
        engram_vocab_size=11,
        engram_num_embeddings=[11 + 13 + 17 + 19],  # the two prime buckets of each n-gram size
        engram_compressed_vocab_size=4,
        engram_pad_token_id=0,
    )
    h = EngramHash(cfg, str(tmp_path), DEV)
    ids = torch.arange(cfg.vocab_size, device=DEV)
    assert torch.equal(h.token_map[ids], h.token_map[ids.clamp(max=len(words) - 1)])
