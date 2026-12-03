# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""PrefixTokenCache array splice and TokenIdList int32 ids: exact versus the list path."""

import importlib
import random
import re
from array import array

import numpy as np
import pytest

import tensorrt_llm.inputs.prefix_token_cache as ptc

pytestmark = pytest.mark.cpu_only


class _Tok:
    """Word / space tokenizer with offsets; ids are a stable function of the piece."""

    def __call__(self, text, add_special_tokens, return_offsets_mapping):
        ids, offs = [], []
        for m in re.finditer(r"\S+|\s+", text):
            ids.append(sum(map(ord, m.group())) * 7919 % 200000)
            offs.append((m.start(), m.end()))
        return {"input_ids": ids, "offset_mapping": offs}


def _cache(mod):
    return mod.PrefixTokenCache(mod.PrefixTokenCacheConfig(min_chars=64, overlap=8, resync=4))


@pytest.fixture
def modes():
    # A dedicated monkeypatch context restores the original environment before the module is
    # reloaded, so the module ends with the settings of the environment later tests see.
    with pytest.MonkeyPatch.context() as mp:

        def load(splice, int32):
            mp.setenv("TRTLLM_PREFIX_TOKEN_CACHE_DISABLE_ARRAY_SPLICE", "0" if splice else "1")
            mp.setenv("TRTLLM_PREFIX_TOKEN_CACHE_DISABLE_INT32_IDS", "0" if int32 else "1")
            return importlib.reload(ptc)

        yield load
    importlib.reload(ptc)


def _run(mod, seed, turns=40):
    random.seed(seed)
    words = ["alpha", "be", "gam", "delta", "e", "zeta-x", "eta.", "th"]
    convs = [" ".join(random.choice(words) for _ in range(200)) for _ in range(4)]
    cache, tok, out = _cache(mod), _Tok(), []
    for _ in range(turns):
        i = random.randrange(4)
        convs[i] += " " + " ".join(random.choice(words) for _ in range(random.randrange(1, 60)))
        out.append(cache.encode(tok, convs[i]))
    state = sorted(
        (e.text, e.ids.tolist(), e.split_token, e.split_char) for e in cache._entries.values()
    )
    return out, state, cache


def test_splice_and_int32_match_list_path(modes):
    old_ids, old_state, _ = _run(modes(False, False), 0)
    new_ids, new_state, cache = _run(modes(True, True), 0)
    assert [list(x) for x in new_ids] == old_ids
    assert new_state == old_state
    assert cache.hits > 0
    tl = [x for x in new_ids if isinstance(x, ptc.TokenIdList)]
    assert len(tl) == cache.hits
    for ids in new_ids:
        assert ptc.int32_bytes(ids) == np.asarray(list(ids), dtype=np.int32).tobytes()


@pytest.mark.parametrize(
    "edit",
    [
        lambda ids: ids.__setitem__(500, 7),  # mid-sequence edit, length and both ends unchanged
        lambda ids: ids.append(9),
        lambda ids: ids.__init__(list(range(1000, 0, -1))),  # same length, new contents
    ],
)
def test_any_mutation_drops_the_int32_array(modes, edit):
    mod = modes(True, True)
    ids = mod.TokenIdList(list(range(1000)))
    ids.int32 = array("i", ids)
    assert mod.int32_bytes(ids) == ids.int32.tobytes()
    edit(ids)
    assert ids.int32 is None
    assert mod.int32_bytes(ids) == np.asarray(list(ids), dtype=np.int32).tobytes()
