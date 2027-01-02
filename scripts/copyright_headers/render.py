# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The byte changes of the three fixes. A fix never changes other bytes of the file."""

from __future__ import annotations

import os
import shutil
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path

from . import apache, header, policy, years

FIXED = "fixed"
UNCHANGED = "unchanged"
REFUSED = "refused"

_NOTICE = (
    "SPDX-FileCopyrightText: Copyright (c) {} NVIDIA CORPORATION & AFFILIATES. All rights reserved."
)
_REVIEW = "Get a review, and change the header manually"
_LIST_REASON = "the notice has a list of years. Change the list manually"
_CLASS_REASONS = {
    header.NONE: "the file has no header. For original NVIDIA work, use --new-nvidia",
    header.NVIDIA_APACHE: "the file has an NVIDIA header. For a later end year, "
    "use --meaningful-edit",
    header.NVIDIA_OTHER: f"the NVIDIA header has a different license or no license. {_REVIEW}",
    header.THIRD_PARTY: f"the header is the header of a different owner. {_REVIEW}",
    header.NO_NOTICE: f"the header has a license, but no copyright notice. {_REVIEW}",
    header.MIXED: f"the header has more than one owner or more than one license. {_REVIEW}",
}


@dataclass(frozen=True)
class Outcome:
    """The result of a fix for one file. The data is the new content of a file to write."""

    status: str
    message: str
    data: bytes | None = None


def refuse(message: str) -> Outcome:
    return Outcome(REFUSED, message)


def header_text(path: str, file_format: str, year_text: str) -> str:
    """Return the header of a new NVIDIA file."""
    lines = [_NOTICE.format(year_text), f"SPDX-License-Identifier: {apache.LICENSE_ID}"]
    if policy.is_below(path, policy.FULL_TEXT_DIRECTORIES):
        lines += ["", *apache.LICENSE_TEXT.split("\n")]
    if file_format == policy.CMAKE:
        # The hook `cmake-format` gives each comment paragraph a width of 80 characters. With the
        # same width, the hook does not change the new header.
        lines = [
            line
            for paragraph in apache.paragraphs("\n".join(lines))
            for line in [
                *textwrap.wrap(paragraph, 78, break_long_words=False, break_on_hyphens=False),
                "",
            ]
        ][:-1]
    if file_format == policy.C:
        return "/*\n" + "".join(f" * {line}".rstrip() + "\n" for line in lines) + " */\n"
    # The command interpreter does not print a line that starts with `@`.
    mark = "@REM" if file_format == policy.BATCH else "#"
    return "".join(f"{mark} {line}".rstrip() + "\n" for line in lines)


def add_header(
    data: bytes, path: str, parsed: header.Header, first_year: int, last_year: int
) -> Outcome:
    """Add the NVIDIA header to a file that has no header."""
    year_text = f"{first_year}" if first_year == last_year else f"{first_year}-{last_year}"
    if parsed.header_class != header.NONE:
        found = [notice.years for notice in parsed.nvidia_notices if notice.years]
        is_same = any((item.first, item.last) == (first_year, last_year) for item in found)
        if parsed.header_class == header.NVIDIA_APACHE and parsed.has_license and is_same:
            return Outcome(UNCHANGED, f"the NVIDIA notice has {year_text}")
        return refuse(_CLASS_REASONS[parsed.header_class])
    if parsed.names_source:
        return refuse(
            "the file names the source of its code. Add the copyright notices and the license of "
            "that source, and get a review"
        )
    if parsed.has_misplaced_notice:
        return refuse(
            "the file has a notice or a license that is not in comments at the top. Get a review"
        )
    if policy.is_below(path, policy.UNCONFIRMED_LICENSE_DIRECTORIES):
        return refuse(
            "the OSS compliance team must confirm the license and the history of the file. Then "
            "add the header manually"
        )
    before, after = data[: parsed.insert_at], data[parsed.insert_at :]
    text = header_text(path, policy.find_format(path, data), year_text)
    first_line, _, _ = after.partition(b"\n")
    if first_line.strip():
        text += "\n"
    terminator = b"\r\n" if data[: data.find(b"\n") + 1].endswith(b"\r\n") else b"\n"
    # The last line of the prefix can be the last line of the file.
    if before and not before.endswith((b"\n", b"\xef\xbb\xbf")):
        before += terminator
    added = text.encode().replace(b"\n", terminator)
    return Outcome(FIXED, f"added the NVIDIA header with {year_text}", before + added + after)


def _refuse_year_change(parsed: header.Header) -> Outcome | None:
    """Refuse a header of a different owner, and a header that has a different problem."""
    if parsed.header_class not in (header.NVIDIA_APACHE, header.NVIDIA_OTHER):
        return refuse(_CLASS_REASONS[parsed.header_class])
    if parsed.license_problem:
        return refuse(f"{parsed.license_problem}. {_REVIEW}")
    if not parsed.has_license:
        return refuse("the header has no complete license statement. Correct the license first")
    return None


def _own_notice(parsed: header.Header) -> years.Notice | None:
    """Return the NVIDIA notice of the file, if there is no doubt which notice that is."""
    notices = parsed.nvidia_notices
    if len(notices) > 1:
        notices = tuple(notice for notice in notices if notice.starts_line)
    return notices[0] if len(notices) == 1 else None


def change_end_year(data: bytes, parsed: header.Header, year: int, latest_year: int) -> Outcome:
    """Change the end year of the NVIDIA notice."""
    refusal = _refuse_year_change(parsed)
    if refusal:
        return refusal
    notice = _own_notice(parsed)
    if notice is None:
        return refuse(f"the header has more than one NVIDIA notice. {_REVIEW}")
    problem = years.year_problem(notice, latest_year)
    if problem:
        return refuse(f"the notice {problem}. Correct it manually")
    end_year = notice.years.last
    if year == end_year:
        return Outcome(UNCHANGED, f"the end year is {end_year}")
    if notice.years.is_list:
        return refuse(_LIST_REASON)
    if year < end_year:
        return refuse(f"the year {year} is before the end year {end_year}")
    start, end = (parsed.byte_offset(position) for position in notice.years.spans[-1])
    is_range = len(notice.years.spans) == 2
    new = data[:start] + str(year).encode() if is_range else data[:end] + f"-{year}".encode()
    return Outcome(FIXED, f"changed the end year {end_year} to {year}", new + data[end:])


def use_single_year(data: bytes, parsed: header.Header, latest_year: int) -> Outcome:
    """Change each range of one year to one year."""
    refusal = _refuse_year_change(parsed)
    if refusal:
        return refusal
    notices = [n for n in parsed.nvidia_notices if n.years and n.years.has_duplicate_range]
    if not notices:
        return Outcome(UNCHANGED, "no NVIDIA notice has a range of one year")
    for notice in notices:
        problem = years.year_problem(notice, latest_year)
        if problem:
            return refuse(f"the notice {problem}. Correct it manually")
        if notice.years.is_list:
            return refuse(_LIST_REASON)
    # Start with the last range. Then the offsets of the other ranges stay correct.
    for notice in reversed(notices):
        (_, first_end), (_, last_end) = notice.years.spans
        data = data[: parsed.byte_offset(first_end)] + data[parsed.byte_offset(last_end) :]
    year_text = ", ".join(str(notice.years.first) for notice in notices)
    return Outcome(FIXED, f"changed the range to the year {year_text}", data)


def write_file(path: Path, data: bytes) -> None:
    """Replace the content of a file and keep its mode.

    A new file replaces the old file in one step. Thus an error cannot leave a part of the content.
    """
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    temporary = Path(name)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        shutil.copymode(path, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
