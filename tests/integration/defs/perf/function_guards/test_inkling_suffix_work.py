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
"""Vocabulary-bounded Inkling holdback work, independently of ordinary leading text."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from tensorrt_llm.llmapi.reasoning import inkling
from tensorrt_llm.serve.parsers.tool import inkling_tool_parser

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.function_guard(card="inkling_control_suffix_bounded", revision=1),
]

TOKENS = tuple(sorted(inkling.INKLING_CONTROL_TOKENS))
BOUND = max(len(token) - 1 for token in TOKENS)
LEADS = ("ordinary ", "é漢🙂e\u0301 ")


@dataclass
class _Work:
    searches: list[int] = field(default_factory=list)
    slices: list[int] = field(default_factory=list)
    indices: list[int] = field(default_factory=list)
    members: list[int] = field(default_factory=list)


class _ObservedText(str):
    """Delegate string operations while recording their submitted character domains."""

    work: _Work

    def __new__(cls, text: str, work: _Work) -> "_ObservedText":
        value = super().__new__(cls, text)
        value.work = work
        return value

    def rfind(self, sub: str, start: int = 0, end: int | None = None) -> int:
        lo, hi, _ = slice(start, end).indices(len(self))
        self.work.searches.append(max(0, hi - lo))
        return super().rfind(sub, start, end)

    def find(self, sub: str, start: int = 0, end: int | None = None) -> int:
        lo, hi, _ = slice(start, end).indices(len(self))
        self.work.searches.append(max(0, hi - lo))
        return super().find(sub, start, end)

    def __getitem__(self, key: int | slice) -> "_ObservedText":
        result = super().__getitem__(key)
        if isinstance(key, slice):
            self.work.slices.append(len(range(*key.indices(len(self)))))
        else:
            self.work.indices.append(1)
        return _ObservedText(result, self.work)


class _ObservedPrefixes:
    def __init__(self, original: frozenset[str], work: _Work) -> None:
        self.original = original
        self.work = work

    def __contains__(self, candidate: str) -> bool:
        self.work.members.append(len(candidate))
        return candidate in self.original


def _reference(text: str) -> int:
    return max(
        (
            split
            for token in TOKENS
            for split in range(1, len(token))
            if text.endswith(token[:split])
        ),
        default=0,
    )


def _assert_holdback(actual: int, expected: int) -> None:
    assert actual == expected, f"holdback: actual={actual}, expected={expected}"


def _assert_bounded_work(work: _Work) -> None:
    for kind, widths in (
        ("search", work.searches),
        ("slice", work.slices),
        ("index", work.indices),
        ("membership", work.members),
    ):
        assert all(width <= BOUND for width in widths), (
            f"suffix-work: {kind} domains={widths}, bound={BOUND}"
        )
    total = sum(work.searches + work.slices + work.indices + work.members)
    # Tail extraction, search, suffix extraction, and membership may each charge B.
    assert total <= 4 * BOUND, f"suffix-work: total={total}, bound={4 * BOUND}"


def _assert_observed(work: _Work, text: str, expected: int) -> None:
    if text:
        assert work.searches, "observer: no submitted search observed"
    if expected:
        assert work.members, "observer: no proper-prefix membership observed"


@pytest.fixture
def checked_call(
    monkeypatch: pytest.MonkeyPatch, record_property: Callable[[str, object], None]
) -> Iterator[Callable[[str], int]]:
    assert TOKENS and all(len(token) > 1 for token in TOKENS)
    assert all(token.startswith("<") and "<" not in token[1:] for token in TOKENS)
    assert all(not right.startswith(left) for left in TOKENS for right in TOKENS if left != right)
    assert inkling._LONGEST_PREFIX == BOUND
    real = inkling.inkling_partial_control_length
    assert inkling_tool_parser.inkling_partial_control_length is real
    assert Path(real.__code__.co_filename).resolve() == Path(inkling.__file__).resolve()
    record_property("helper_source", real.__code__.co_filename)
    record_property("helper_symbol", real.__qualname__)
    record_property("parser_source", inkling_tool_parser.__file__)
    original = inkling._CONTROL_TOKEN_PREFIXES
    maxima = {"search": 0, "slice": 0, "membership": 0, "total": 0}
    invocations = 0

    def check(text: str) -> int:
        nonlocal invocations
        expected = _reference(text)
        plain = real(text)
        _assert_holdback(plain, expected)
        work = _Work()
        with monkeypatch.context() as patch:
            patch.setattr(inkling, "_CONTROL_TOKEN_PREFIXES", _ObservedPrefixes(original, work))
            observed = real(_ObservedText(text, work))
        _assert_holdback(observed, expected)
        _assert_bounded_work(work)
        _assert_observed(work, text, expected)
        invocations += 1
        for kind, widths in (
            ("search", work.searches),
            ("slice", work.slices),
            ("membership", work.members),
        ):
            maxima[kind] = max(maxima[kind], max(widths, default=0))
        maxima["total"] = max(
            maxima["total"], sum(work.searches + work.slices + work.indices + work.members)
        )
        return plain

    yield check
    record_property("checked_helper_invocations", invocations)
    record_property("vocabulary_bound", BOUND)
    for kind, width in maxima.items():
        record_property(f"maximum_{kind}_characters", width)


@pytest.mark.parametrize("lead", LEADS, ids=("ascii", "unicode"))
@pytest.mark.parametrize("token", TOKENS)
def test_all_token_splits(checked_call: Callable[[str], int], token: str, lead: str) -> None:
    for split in range(len(token) + 1):
        checked_call(lead + token[:split])


def _ordinary(length: int, alphabet: str) -> str:
    return (alphabet * ((length + len(alphabet) - 1) // len(alphabet)))[:length]


def _invalid_suffix() -> str:
    alphabet = set("".join(TOKENS))
    outsider = next(chr(code) for code in range(1, 0x110000) if chr(code) not in alphabet)
    suffix = max(TOKENS, key=len)[:-1] + outsider
    assert _reference(suffix) == 0
    return suffix


@pytest.mark.parametrize("alphabet", LEADS, ids=("ascii", "unicode"))
def test_leading_extension_is_bounded(checked_call: Callable[[str], int], alphabet: str) -> None:
    lengths = sorted({0, BOUND - 1, BOUND, BOUND + 1, BOUND**2, BOUND**3})
    for suffix in ("", max(TOKENS, key=len)[:-1], _invalid_suffix()):
        for length in lengths:
            text = _ordinary(length, alphabet) + suffix
            actual = checked_call(text)
            _assert_holdback(actual, _reference(suffix))
            if len(text) >= BOUND:
                # Leading extension preserves exactly the same final B characters.
                extended = _ordinary(BOUND, alphabet) + text
                _assert_holdback(checked_call(extended), actual)


def test_tail_delimiter_locations(checked_call: Callable[[str], int]) -> None:
    longest = max(TOKENS, key=len)[:-1]
    cases = (
        "",
        "x" * BOUND,
        "<" + "x" * BOUND,
        "<" + "x" * (BOUND - 1),
        longest,
        "<<<" + longest,
        _invalid_suffix(),
    )
    for text in cases:
        checked_call(text)
    for token in TOKENS:
        checked_call(token)


def _partitions(text: str, onset: int, mode: str) -> Iterator[str]:
    if mode == "whole":
        yield text
    elif mode == "characters":
        yield from text
    else:
        middle = onset + (len(text) - onset) // 2
        edges = sorted({0, onset, middle, len(text)})
        for begin, end in zip(edges, edges[1:]):
            yield text[begin:end]


def _check_parser(
    text: str,
    onset: int,
    mode: str,
    checked_call: Callable[[str], int],
    monkeypatch: pytest.MonkeyPatch,
) -> list[str]:
    observed_fragments: list[str] = []

    def observed_alias(fragment: str) -> int:
        result = checked_call(fragment)
        observed_fragments.append(fragment)
        return result

    parser = inkling_tool_parser.InklingToolParser()
    normal: list[str] = []
    with monkeypatch.context() as patch:
        patch.setattr(inkling_tool_parser, "inkling_partial_control_length", observed_alias)
        for chunk in _partitions(text, onset, mode):
            result = parser.parse_streaming_increment(chunk, tools=[])
            normal.append(result.normal_text)
            assert not result.calls, "parser: ordinary text produced a tool call"
        result = parser.finish(tools=[])
        normal.append(result.normal_text)
        assert not result.calls, "parser: finish produced a tool call"
    assert observed_fragments, "observer: parser did not invoke the real holdback helper"
    assert "".join(normal) == text, "parser: chunk partition changed literal content"
    return observed_fragments


@pytest.mark.parametrize("mode", ("whole", "characters", "prefix_boundary"))
@pytest.mark.parametrize("token", TOKENS)
def test_parser_prefix_partitions(
    checked_call: Callable[[str], int],
    monkeypatch: pytest.MonkeyPatch,
    token: str,
    mode: str,
) -> None:
    lead = LEADS[0]
    for split in range(1, len(token)):
        _check_parser(lead + token[:split], len(lead), mode, checked_call, monkeypatch)


@pytest.mark.parametrize("offset", (-1, 0, 1))
def test_parser_step_boundaries(
    checked_call: Callable[[str], int], monkeypatch: pytest.MonkeyPatch, offset: int
) -> None:
    step = inkling_tool_parser._STEP_CHARS
    partial = max(TOKENS, key=len)[:-1]
    lead = _ordinary(step + offset, LEADS[1])
    text = lead + partial
    whole_fragments = _check_parser(text, len(lead), "whole", checked_call, monkeypatch)
    carry = text[step - 1 : step] if offset < 0 else ""
    expected_fragments = [text[:step], carry + text[step:]]
    assert whole_fragments == expected_fragments, (
        f"step boundary offset={offset}: unexpected helper fragments"
    )
    _check_parser(text, len(lead), "prefix_boundary", checked_call, monkeypatch)
