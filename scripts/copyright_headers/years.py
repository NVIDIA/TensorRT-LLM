# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The grammar of copyright notices, and the rules for the years of NVIDIA notices."""

from __future__ import annotations

import re
from dataclasses import dataclass

NVIDIA = "nvidia"
THIRD_PARTY = "third-party"

_YEAR = r"(?:19|20)\d\d(?!\d)"
_YEARS = re.compile(_YEAR)
_ITEM = rf"{_YEAR}(?:\s*[-–]\s*{_YEAR})?"
_EXPRESSION = re.compile(rf"{_ITEM}(?:\s*,\s*{_ITEM})*")
_SYMBOL = r"(?:\([cC]\)|©)"
# When one of these words comes after `Copyright`, the text is a sentence and not a notice.
_SENTENCE_WORD = (
    r"(?:and|are|for|headers?|holders?|in|information|is|laws?|licen[cs]\w*|lines?|notices?|of|on"
    r"|or|owners?|sections?|statements?|text|to|years?)\b"
)
_NOTICE = re.compile(
    rf"""
    (?: \b(?P<tag>SPDX-FileCopyrightText:)[ \t]*
      | \b(?=Copyright\b(?!-|[ \t]+{_SENTENCE_WORD}))
      | \b(?=(?i:copyright)[ \t]*(?:{_SYMBOL}|{_YEAR}))
    )
    (?P<text>(?:(?i:copyright)\b)?[ \t:]*(?P<symbol>{_SYMBOL})?)
    """,
    re.VERBOSE,
)
# Text that can be in the position of the years. This includes the placeholders of templates, and
# an incorrect copyright symbol before NVIDIA, such as `(out)`.
_YEAR_POSITION = re.compile(
    r"(?:[\d\s,–-]|<[^<>\n]*>|\[[^][\n]*\]|\{+[^{}\n]*\}+|\([a-z]+\)(?=[\d\s,–-]*NVIDIA\b)"
    r"|\b(?:current|now|present|year|yyyy|20xx)\b)*",
    re.IGNORECASE,
)
# An owner with a different word is a different owner, or NVIDIA together with a different owner.
_NVIDIA_OWNER = re.compile(
    r"(?=.*\bNVIDIA\b)(?:[\W\d_]|\b(?:affiliates|and|by|corp|corporation|inc|its|licensors"
    r"|nvidia|team|the)\b)*",
    re.IGNORECASE | re.DOTALL,
)
_END_OF_NOTICE = re.compile(r"SPDX-|\blicensed\s+under\b", re.IGNORECASE)
_END_OF_OWNER = re.compile(r"\ball\s+rights\s+reserved\b", re.IGNORECASE)
_NEW_STATEMENT = re.compile(
    r"\s*(?:$|SPDX-|Copyright\b|Licensed\b|All rights reserved)", re.IGNORECASE
)
_OPEN_END = re.compile(r"(?:&|,|\band)\s*\Z")


@dataclass(frozen=True)
class YearExpression:
    """The years of an NVIDIA notice."""

    # One year gives one value. A range gives two values.
    items: tuple[tuple[int, ...], ...]
    # The character offsets of each year in the header text.
    spans: tuple[tuple[int, int], ...]

    @property
    def first(self) -> int:
        return min(item[0] for item in self.items)

    @property
    def last(self) -> int:
        return max(item[-1] for item in self.items)

    @property
    def is_list(self) -> bool:
        return len(self.items) > 1

    @property
    def has_duplicate_range(self) -> bool:
        """Tell if a range has two equal years."""
        return any(len(item) == 2 and item[0] == item[1] for item in self.items)


@dataclass(frozen=True)
class Notice:
    """One copyright notice of a header."""

    # The notice with one space for each group of white space, and with no SPDX prefix.
    text: str
    owner_class: str
    # The character offset in the header text.
    start: int
    # A notice in the middle of a line is usually a quotation of the notice of a different file.
    starts_line: bool
    # None for a third-party notice, and for an NVIDIA notice with no valid year expression.
    years: YearExpression | None


def line_end(text: str, position: int) -> int:
    """Return the offset after the line terminator."""
    end = text.find("\n", position)
    return len(text) if end < 0 else end + 1


def _continued_end(text: str, end: int) -> int:
    """Return the end of the next line, if that line does not start a different statement."""
    next_end = line_end(text, end)
    return end if _NEW_STATEMENT.match(text[end:next_end]) else next_end


def _parse_years(text: str, start: int, owner_start: int, end: int) -> YearExpression | None:
    """Read the years of an NVIDIA notice. All its years must be in one valid expression."""
    before_owner = text[start:owner_start].strip(" \t\r\n,")
    if before_owner:
        match = _EXPRESSION.fullmatch(before_owner)
    else:
        # Some older notices have the years after the owner.
        match = _EXPRESSION.search(text, owner_start, end)
    if match is None:
        return None
    items = tuple(
        tuple(int(year) for year in _YEARS.findall(item)) for item in match.group().split(",")
    )
    spans = tuple(year.span() for year in _YEARS.finditer(text, start, end))
    return YearExpression(items, spans) if len(spans) == sum(map(len, items)) else None


def _read_notice(text: str, match: re.Match[str]) -> Notice | None:
    position = match.end()
    end = line_end(text, position)
    years = _YEAR_POSITION.match(text, position, end)
    if years.end() == end:
        if not (match["tag"] or match["symbol"] or years.group().strip()):
            return None
        end = _continued_end(text, end)
        years = _YEAR_POSITION.match(text, position, end)
    if _OPEN_END.search(text[years.end() : end]):
        end = _continued_end(text, end)
    # A formatter can put the next statement on the same line.
    next_statement = _END_OF_NOTICE.search(text, years.end(), end)
    if next_statement:
        end = next_statement.start()
    rights = _END_OF_OWNER.search(text, years.end(), end)
    owner_end = rights.start() if rights else end
    owner = text[years.end() : owner_end]
    if not re.search(r"[^\W\d_]", owner):
        return None
    is_nvidia = _NVIDIA_OWNER.fullmatch(owner) is not None
    line_start = text.rfind("\n", 0, match.start()) + 1
    return Notice(
        text=" ".join(text[match.start("text") : end].split()),
        owner_class=NVIDIA if is_nvidia else THIRD_PARTY,
        start=match.start("text"),
        starts_line=not text[line_start : match.start()].strip(),
        years=_parse_years(text, *years.span(), owner_end) if is_nvidia else None,
    )


def find_notices(text: str) -> tuple[Notice, ...]:
    """Find the notices in a header text that has no comment marks."""
    notices = (_read_notice(text, match) for match in _NOTICE.finditer(text))
    return tuple(notice for notice in notices if notice is not None)


def year_problem(notice: Notice, latest_year: int) -> str | None:
    """Return the problem with the years of an NVIDIA notice, or None."""
    if notice.years is None:
        return "has no valid year, or has incorrect text before the year"
    for item in notice.years.items:
        if item[0] > item[-1]:
            return f"has a start year after the end year ({item[0]}-{item[-1]})"
        if item[-1] > latest_year:
            return f"has a future year ({item[-1]})"
    return None
