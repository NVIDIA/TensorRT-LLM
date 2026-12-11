# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mooncake store hash chain: the packed-token path (TRTLLM_MOONCAKE_STORE_PACKED_BLOCK_HASH) and the int32-array path
(TRTLLM_MOONCAKE_STORE_HASH_FROM_ARRAY) give byte-identical chains (so identical store keys) to the default path."""

import random
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import keys as K
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as S


def _prompt(rnd, n, hi=200_000):
    return [rnd.randrange(0, hi) for _ in range(n)]


def _chain(
    tokens, tpb, *, packed=False, memo=None, array=False, steps=(), scope=None, monkeypatch=None
):
    monkeypatch.setattr(K, "_PACK_TOKENS", packed)
    monkeypatch.setattr(K, "_CHAIN_MEMO", memo)
    chain = K.BlockHashChain(tpb, scope=scope)
    cuts = list(steps) + [len(tokens)]
    for cut in cuts:
        part = tokens[:cut]
        if array:
            chain.extend_array(np.asarray(part, dtype=np.int32))
        else:
            chain.extend(part)
    return list(chain.hashes)


LENGTHS = [0, 1, 31, 32, 33, 64 * 32 - 1, 64 * 32, 64 * 32 + 5, 5_003, 70_001]


@pytest.mark.parametrize("tpb", [32, 16, 7])
@pytest.mark.parametrize("n", LENGTHS)
def test_packed_block_hash_identical_to_default(monkeypatch, tpb, n):
    rnd = random.Random(n * 31 + tpb)
    tokens = _prompt(rnd, n)
    ref = _chain(tokens, tpb, monkeypatch=monkeypatch)
    assert _chain(tokens, tpb, packed=True, monkeypatch=monkeypatch) == ref
    steps = sorted({rnd.randrange(0, n + 1) for _ in range(3)}) if n else []
    assert _chain(tokens, tpb, packed=True, steps=steps, monkeypatch=monkeypatch) == ref
    assert len(ref) == n // tpb


@pytest.mark.parametrize("tpb", [32, 16, 7])
@pytest.mark.parametrize("n", LENGTHS)
def test_hash_from_array_identical_to_default(monkeypatch, tpb, n):
    rnd = random.Random(n * 17 + tpb)
    tokens = _prompt(rnd, n)
    ref = _chain(tokens, tpb, monkeypatch=monkeypatch)
    assert _chain(tokens, tpb, array=True, monkeypatch=monkeypatch) == ref
    steps = sorted({rnd.randrange(0, n + 1) for _ in range(3)}) if n else []
    assert _chain(tokens, tpb, array=True, steps=steps, monkeypatch=monkeypatch) == ref


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("array", [False, True])
def test_memo_paths_identical_with_prefix_reuse(monkeypatch, packed, array):
    """A session's turns share growing prefixes: the memo reuses them, and every path yields the from-scratch chain."""
    rnd = random.Random(7)
    tpb = 32
    scope = K.ReuseScope(cache_salt="s")
    turns, prompt = [], _prompt(rnd, 64 * tpb + 11)
    for _ in range(4):
        turns.append(list(prompt))
        prompt = prompt + _prompt(rnd, rnd.randrange(1, 3_000))
    memo = K._ChainMemo(64 << 20)
    for t in turns:
        ref = _chain(t, tpb, scope=scope, monkeypatch=monkeypatch)
        got = _chain(
            t, tpb, packed=packed, memo=memo, array=array, scope=scope, monkeypatch=monkeypatch
        )
        assert got == ref
    assert memo.hits >= len(turns) - 1 and memo.reused > 0


def test_array_widening_is_exact_for_large_ids(monkeypatch):
    tokens = [0, 1, 2**31 - 1, 2**20, 123_456_789] * 13  # odd length, ids near the int32 limit
    ref = _chain(tokens, 8, monkeypatch=monkeypatch)
    assert _chain(tokens, 8, array=True, monkeypatch=monkeypatch) == ref


def test_array_shrink_raises(monkeypatch):
    monkeypatch.setattr(K, "_CHAIN_MEMO", None)
    chain = K.BlockHashChain(4)
    chain.extend_array(np.arange(20, dtype=np.int32))
    with pytest.raises(ValueError, match="shrank"):
        chain.extend_array(np.arange(8, dtype=np.int32))


def _req(prompt=None, num_tokens=None):
    r = SimpleNamespace()
    if prompt is not None:
        r.py_prompt_tokens_i32 = prompt
    r.get_num_tokens = Mock(
        return_value=len(prompt) if num_tokens is None and prompt is not None else (num_tokens or 0)
    )
    return r


def test_prompt_array_used_only_while_it_covers_every_token(monkeypatch):
    monkeypatch.setattr(S, "_hash_from_array_logged", True)
    arr = np.arange(100, dtype=np.int32)
    assert S._prompt_array(_req(arr)) is arr
    assert S._prompt_array(_req(arr, num_tokens=101)) is None  # a token was appended: list path
    assert S._prompt_array(_req(None, num_tokens=5)) is None  # no array kept: list path


def test_prompt_array_warns_once_when_missing(monkeypatch):
    monkeypatch.setattr(S, "_hash_from_array_logged", False)
    warn = Mock()
    monkeypatch.setattr(S.logger, "warning", warn)
    S._prompt_array(_req(None, num_tokens=5))
    S._prompt_array(_req(None, num_tokens=5))
    assert warn.call_count == 1


def test_lookup_takes_array_path_only_with_knob():
    import inspect

    src = inspect.getsource(S.MooncakeStoreConnectorScheduler._lookup)
    assert "prompt = _prompt_array(request) if _HASH_FROM_ARRAY else None" in src
    assert "tokens = request.get_tokens(0)" in src  # fallback kept


def test_llm_request_keeps_prompt_array_only_with_knob(monkeypatch):
    from tensorrt_llm._torch.pyexecutor import llm_request as lr
    from tensorrt_llm.bindings import executor as tllm_executor

    if not hasattr(lr.ExecutorRequest, "input_token_ids_np"):
        pytest.skip("needs the int32 accessor")
    toks = list(range(5, 3_005))
    req = tllm_executor.Request(
        input_token_ids=toks, max_tokens=4, type=tllm_executor.RequestType.REQUEST_TYPE_CONTEXT_ONLY
    )
    monkeypatch.setattr(lr, "_CTX_TOKEN_ARRAY", True)
    monkeypatch.setattr(lr, "_HASH_FROM_ARRAY", True)
    a = lr.executor_request_to_llm_request(1, req, [], False)
    assert a.py_prompt_tokens_i32.tolist() == toks and a.get_tokens(0) == toks
    monkeypatch.setattr(lr, "_HASH_FROM_ARRAY", False)
    b = lr.executor_request_to_llm_request(2, req, [], False)
    assert getattr(b, "py_prompt_tokens_i32", None) is None
    monkeypatch.setattr(lr, "_HASH_FROM_ARRAY", True)
    monkeypatch.setattr(lr, "_CTX_TOKEN_ARRAY", False)  # list path built it: nothing kept
    c = lr.executor_request_to_llm_request(3, req, [], False)
    assert getattr(c, "py_prompt_tokens_i32", None) is None
