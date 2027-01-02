# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Bound tokenizer input and bucket candidate work on successful local splices."""

from __future__ import annotations

from array import array
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Literal

import pytest

from tensorrt_llm.inputs.prefix_token_cache import (
    PROBE_CHARS,
    PrefixTokenCache,
    PrefixTokenCacheConfig,
    _Entry,
    _Match,
    create_prefix_token_cache,
)

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.function_guard(
        card="prefix-token-cache-warm-splice",
        revision=1,
    ),
]


class _Tokenizer:
    """Finite greedy merge vocabulary or character expansion, with character offsets."""

    is_fast = True
    merges = ("ab", "cd", "th", "he", "in", "er")

    def __init__(self, kind: Literal["merge", "expand"]) -> None:
        self.kind = kind
        self.width = 2 if kind == "merge" else 1
        self.expansion = 2 if kind == "expand" else 1

    def scan(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        ids, offsets = [], []
        index = 0
        while index < len(text):
            pair = text[index : index + 2]
            if self.kind == "merge" and pair in self.merges:
                # Disjoint from every Unicode code point, within signed int32.
                ids.append(0x110000 + self.merges.index(pair))
                offsets.append((index, index + 2))
                index += 2
            else:
                repeats = self.expansion if text[index] == "ﬀ" else 1
                ids.extend([ord(text[index])] * repeats)
                offsets.extend([(index, index + 1)] * repeats)
                index += 1
        return ids, offsets

    def __call__(
        self, text: str, *, add_special_tokens: bool, return_offsets_mapping: bool
    ) -> Mapping[str, Sequence]:
        assert not add_special_tokens and return_offsets_mapping
        ids, offsets = self.scan(text)
        return {"input_ids": ids, "offset_mapping": offsets}


class _Recorder:
    is_fast = True

    def __init__(self, tokenizer: _Tokenizer) -> None:
        self.tokenizer = tokenizer
        self.lengths: list[int] = []

    def __call__(
        self, text: str, *, add_special_tokens: bool, return_offsets_mapping: bool
    ) -> Mapping[str, Sequence]:
        result = self.tokenizer(
            text,
            add_special_tokens=add_special_tokens,
            return_offsets_mapping=return_offsets_mapping,
        )
        self.lengths.append(len(text))
        return result


@dataclass
class _Work:
    active: bool = False
    phase: str = "extension"
    extension: set[int] = field(default_factory=set)
    divergent: set[int] = field(default_factory=set)
    selected_extension: bool | None = None


class _ObservedEntry:
    """Read-only forwarding view; only reads during real lookup count as candidate work."""

    def __init__(self, entry: _Entry, eid: int, work: _Work) -> None:
        self.original = entry
        self.eid = eid
        self.work = work

    def _read(self) -> None:
        if self.work.active:
            target = self.work.extension if self.work.phase == "extension" else self.work.divergent
            target.add(self.eid)

    @property
    def text(self) -> str:
        self._read()
        return self.original.text

    @property
    def ids(self) -> array:
        self._read()
        return self.original.ids

    @property
    def split_token(self) -> int:
        self._read()
        return self.original.split_token

    @property
    def split_char(self) -> int:
        self._read()
        return self.original.split_char

    @property
    def probe(self) -> str:
        self._read()
        return self.original.probe

    @property
    def checkpoint_token_indices(self) -> array:
        self._read()
        return self.original.checkpoint_token_indices

    @property
    def checkpoint_chars(self) -> array:
        self._read()
        return self.original.checkpoint_chars


def _state(cache: PrefixTokenCache) -> tuple:
    entries = tuple(
        (
            eid,
            entry.text,
            tuple(entry.ids),
            entry.split_token,
            entry.split_char,
            entry.probe,
            tuple(entry.checkpoint_token_indices),
            tuple(entry.checkpoint_chars),
        )
        for eid, entry in cache._entries.items()
    )
    buckets = {key: tuple(bucket) for key, bucket in cache._buckets.items()}
    return (
        entries,
        buckets,
        cache._total_chars,
        cache._next_id,
        cache.hits,
        cache.misses,
        cache.divergent_hits,
        cache.resync_failures,
        cache.disabled,
        cache.requests,
        cache.routed,
        cache.route_failures,
    )


@contextmanager
def _observe(cache: PrefixTokenCache) -> Iterator[_Work]:
    work = _Work()
    before = _state(cache)
    proxies = {eid: _ObservedEntry(entry, eid, work) for eid, entry in cache._entries.items()}
    for eid, proxy in proxies.items():
        cache._entries[eid] = proxy
    for bucket in cache._buckets.values():
        for eid in bucket:
            bucket[eid] = proxies[eid]
    assert _state(cache) == before
    lookup = cache._lookup
    divergent = cache._divergent_match

    def observe_lookup(text: str) -> _Match | None:
        work.active = True
        try:
            result = lookup(text)
            work.selected_extension = None if result is None else result.extends
            return result
        finally:
            work.active = False

    def observe_divergent(eid: int, entry: _Entry, text: str) -> _Match | None:
        work.phase = "divergent"
        try:
            return divergent(eid, entry, text)
        finally:
            work.phase = "extension"

    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(cache, "_lookup", observe_lookup)
            patch.setattr(cache, "_divergent_match", observe_divergent)
            yield work
    finally:
        for eid, entry in cache._entries.items():
            if isinstance(entry, _ObservedEntry):
                cache._entries[eid] = entry.original
        for bucket in cache._buckets.values():
            for eid, entry in bucket.items():
                if isinstance(entry, _ObservedEntry):
                    bucket[eid] = entry.original


def _assert_character_bound(lengths: list[int], bound: int) -> None:
    assert sum(lengths) <= bound, f"tokenizer-work: lengths={lengths}, bound={bound}"


def _assert_bucket_bound(work: _Work, relevant: set[int]) -> None:
    inspected = work.extension | work.divergent
    assert inspected <= relevant, (
        f"bucket-work: extension={work.extension}, divergent={work.divergent}, relevant={relevant}"
    )


class _Run:
    def __init__(self, kind: Literal["merge", "expand"]) -> None:
        self.reference = _Tokenizer(kind)
        self.recorder = _Recorder(_Tokenizer(kind))
        self.cache = create_prefix_token_cache(self.recorder)
        self.plain = create_prefix_token_cache(_Tokenizer(kind))
        assert self.cache is not None and self.plain is not None
        assert not self.cache.disabled and not self.plain.disabled
        self.config = self.cache._config
        assert self.config.checkpoint_tokens > self.reference.expansion
        if kind == "merge":
            assert self.reference.scan("ab")[1] == [(0, 2)]
        else:
            assert self.reference.scan("ﬀ")[1] == [(0, 1), (0, 1)]

    def encode(self, text: str, bound: int | None = None, divergent: bool = False) -> _Work:
        assert _state(self.cache) == _state(self.plain)
        relevant = set(self.cache._buckets.get(self.cache._bucket_key(text), {}))
        hits, divergent_hits = self.cache.hits, self.cache.divergent_hits
        failures = self.cache.resync_failures
        self.recorder.lengths.clear()
        with _observe(self.cache) as work:
            actual = self.cache.encode(self.recorder, text)
        expected, _ = self.reference.scan(text)
        assert actual == expected
        assert self.plain.encode(self.reference, text) == expected
        assert _state(self.cache) == _state(self.plain)
        assert not self.cache.disabled
        assert self.cache._total_chars == sum(len(e.text) for e in self.cache._entries.values())
        for entry in self.cache._entries.values():
            reference_ids, offsets = self.reference.scan(entry.text)
            assert list(entry.ids) == reference_ids
            assert offsets[entry.split_token][0] == entry.split_char
            first_at_char = {}
            for token, (start, _) in enumerate(offsets):
                first_at_char.setdefault(start, token)
            checkpoint_tokens = [
                first_at_char[offsets[token][0]]
                for token in range(0, len(offsets), self.config.checkpoint_tokens)
            ]
            assert list(entry.checkpoint_token_indices) == checkpoint_tokens
            assert list(entry.checkpoint_chars) == [
                offsets[token][0] for token in checkpoint_tokens
            ]
        if bound is not None:
            assert bound < len(text)
            assert self.cache.hits == hits + 1
            assert self.cache.resync_failures == failures
            assert work.extension
            if divergent:
                assert self.cache.divergent_hits == divergent_hits + 1
                assert work.selected_extension is False and work.divergent
            _assert_character_bound(self.recorder.lengths, bound)
            _assert_bucket_bound(work, relevant)
        return work


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in PrefixTokenCacheConfig.ENV_VARS.values():
        monkeypatch.delenv(name, raising=False)


def _sizing(monkeypatch: pytest.MonkeyPatch, **values: int) -> None:
    for name, value in values.items():
        assert value > 0
        monkeypatch.setenv(PrefixTokenCacheConfig.ENV_VARS[name], str(value))


def _history(config: PrefixTokenCacheConfig, tokenizer: _Tokenizer) -> str:
    backoff = tokenizer.width * (2 * config.checkpoint_tokens + tokenizer.expansion + 1)
    # Leave several checkpoints beyond the bucket prefix and before the overlap seam.
    size = max(config.min_chars, backoff, PROBE_CHARS) + 4 * backoff
    atom = "ab 雪🙂 | " if tokenizer.kind == "merge" else "ﬀ 雪🙂 | "
    return (atom * (size // len(atom) + 1))[:size]


def _extension_bound(
    tokenizer: _Tokenizer, config: PrefixTokenCacheConfig, previous: str, query: str
) -> int:
    ids, offsets = tokenizer.scan(previous)
    assert query.startswith(previous) and len(ids) > config.overlap
    return len(query) - offsets[len(ids) - config.overlap][0]


def _divergence(
    tokenizer: _Tokenizer, config: PrefixTokenCacheConfig, history: str, phase: int
) -> tuple[str, int]:
    _, offsets = tokenizer.scan(history)
    backoff = tokenizer.width * (2 * config.checkpoint_tokens + tokenizer.expansion + 1)
    checkpoints = [offsets[i][0] for i in range(0, len(offsets), config.checkpoint_tokens)]
    # Choose a checkpoint in ordinary content, with room on both sides.
    point = next(
        char
        for char in checkpoints
        if char > max(config.min_chars, backoff) + backoff
        and char + backoff < len(history) - config.overlap * tokenizer.width
    )
    split = point + phase
    query = history[:split] + "!" + "z" * config.checkpoint_tokens
    common = next(i for i, (left, right) in enumerate(zip(history, query)) if left != right)
    assert common == split and common > backoff
    usable = [char for char in checkpoints if 0 < char < common]
    assert len(usable) >= 2
    return query, len(query) - common + backoff


@pytest.mark.parametrize("kind,large", [("merge", False), ("merge", True), ("expand", False)])
def test_warm_extension_work(kind: Literal["merge", "expand"], large: bool) -> None:
    run = _Run(kind)
    history = _history(run.config, run.reference)
    ids, offsets = run.reference.scan(history)
    index = len(ids) - run.config.overlap
    start = offsets[index][0]
    while index and offsets[index - 1][0] == start:
        index -= 1
    ratio = start / index
    threshold = 2 * run.config.checkpoint_tokens * ratio
    delta = int(threshold) + 1 if large else 1
    query = history + "z" * delta
    assert ((len(query) - start) / ratio > 2 * run.config.checkpoint_tokens) == large
    run.encode(history)
    work = run.encode(query, _extension_bound(run.reference, run.config, history, query))
    assert work.selected_extension is True
    assert bool(work.divergent) is large


@pytest.mark.parametrize("phase", [-1, 0, 1], ids=["before", "at", "after"])
def test_divergence_checkpoint_work(phase: int, monkeypatch: pytest.MonkeyPatch) -> None:
    defaults = PrefixTokenCacheConfig()
    _sizing(monkeypatch, min_chars=defaults.checkpoint_tokens)
    run = _Run("merge")
    # Ordinary one-character tokens isolate checkpoint phase from merge behavior.
    history = "x" * len(_history(run.config, run.reference))
    query, bound = _divergence(run.reference, run.config, history, phase)
    run.encode(history)
    run.encode(query, bound, divergent=True)


@pytest.mark.parametrize("expanded_seam", [False, True], ids=["ordinary", "expanded"])
def test_unicode_seam_work(expanded_seam: bool) -> None:
    run = _Run("expand")
    config = run.config
    base = _history(config, run.reference)
    # N-overlap is the second token of the ligature iff the suffix has overlap-1 tokens.
    suffix = "z" * (config.overlap - 1)
    history = base + ("ﬀ" if expanded_seam else "雪") + suffix
    ids, offsets = run.reference.scan(history)
    split = len(ids) - config.overlap
    assert (offsets[split][0] == offsets[split - 1][0]) == expanded_seam
    run.encode(history)
    query = history + "🙂!"
    run.encode(query, _extension_bound(run.reference, config, history, query))


def _distinct_histories(cache: PrefixTokenCache, history: str, count: int) -> list[str]:
    histories, keys = [], {cache._bucket_key(history)}
    # Finite Unicode alphabet supplies deterministic alternatives; collisions are checked.
    for code in range(ord("A"), ord("A") + 128):
        candidate = chr(code) + history[1:]
        key = cache._bucket_key(candidate)
        if key not in keys:
            histories.append(candidate)
            keys.add(key)
        if len(histories) == count:
            return histories
    raise AssertionError("fixture could not construct distinct hash buckets")


@pytest.mark.parametrize("divergent", [False, True], ids=["extension", "divergent"])
def test_bucket_isolation(divergent: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    _sizing(monkeypatch, min_chars=PrefixTokenCacheConfig().checkpoint_tokens)
    # Occupancy is a relation: identical relevant history/query with zero, one, two distractors.
    for occupancy in range(3):
        run = _Run("merge")
        history = _history(run.config, run.reference)
        run.encode(history)
        for distractor in _distinct_histories(run.cache, history, occupancy) if occupancy else []:
            run.encode(distractor)
        assert len(run.cache._entries) == occupancy + 1
        if divergent:
            query, bound = _divergence(run.reference, run.config, history, 0)
        else:
            query = history + "!"
            bound = _extension_bound(run.reference, run.config, history, query)
        run.encode(query, bound, divergent=divergent)


def test_same_bucket_branches_are_legal(monkeypatch: pytest.MonkeyPatch) -> None:
    _sizing(monkeypatch, min_chars=PrefixTokenCacheConfig().checkpoint_tokens)
    run = _Run("merge")
    history = _history(run.config, run.reference)
    branch, bound = _divergence(run.reference, run.config, history, 0)
    run.encode(history)
    run.encode(branch, bound, divergent=True)
    key = run.cache._bucket_key(history)
    assert len(run.cache._buckets[key]) == 2
    query = history + "!"
    work = run.encode(query, _extension_bound(run.reference, run.config, history, query))
    assert len(work.extension) == 2


@pytest.mark.parametrize("budget", ["entries", "characters"])
def test_eviction_preserves_hot_splice(budget: str, monkeypatch: pytest.MonkeyPatch) -> None:
    defaults = PrefixTokenCacheConfig()
    config = PrefixTokenCacheConfig(min_chars=defaults.checkpoint_tokens)
    history = _history(config, _Tokenizer("merge"))
    # Two equal-sized live histories fit; a third must evict the least recent one.
    entries = 2 if budget == "entries" else 3
    chars = 3 * len(history) if budget == "entries" else 2 * len(history)
    _sizing(monkeypatch, min_chars=config.min_chars, max_entries=entries, max_total_chars=chars)
    run = _Run("merge")
    victim, incoming = _distinct_histories(run.cache, history, 2)
    run.encode(victim)
    run.encode(history)
    run.encode(history, _extension_bound(run.reference, run.config, history, history))
    run.encode(incoming)
    retained = {entry.text for entry in run.cache._entries.values()}
    assert history in retained and victim not in retained and incoming in retained
    query = history + "!"
    run.encode(query, _extension_bound(run.reference, run.config, history, query))
    misses = run.cache.misses
    run.encode(victim)
    assert run.cache.misses == misses + 1
    assert run.recorder.lengths == [len(victim)]
    short = "z" * (run.config.min_chars - 1)
    run.encode(short)
    assert run.recorder.lengths == [len(short)]


def test_unicode_checkpoint_work(monkeypatch: pytest.MonkeyPatch) -> None:
    _sizing(monkeypatch, min_chars=PrefixTokenCacheConfig().checkpoint_tokens)
    run = _Run("expand")
    config = run.config
    step = config.checkpoint_tokens
    backoff = run.reference.width * (2 * step + run.reference.expansion + 1)
    checkpoint = (max(config.min_chars, backoff) + backoff) // step + 1
    # Token checkpoint*step is the second token of this character.
    history = "x" * (checkpoint * step - 1) + "ﬀ" + "雪" * (4 * step)
    _, offsets = run.reference.scan(history)
    index = checkpoint * step
    assert offsets[index - 1][0] == offsets[index][0]
    common = offsets[(checkpoint + 2) * step][0]
    query = history[:common] + "!" + "z" * step
    assert common > max(config.min_chars, backoff)
    run.encode(history)
    run.encode(query, len(query) - common + backoff, divergent=True)
