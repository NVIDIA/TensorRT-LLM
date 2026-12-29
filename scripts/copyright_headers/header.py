# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parse of the header at the top of a source file."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from . import apache, policy, years

READ_LIMIT = 16 * 1024
_BYTE_ORDER_MARK = "\ufeff"
# The lines, other than a shebang line, that must stay before a header.
_FIRST_LINES = {
    policy.BATCH: re.compile(r"(?:\s*@echo[ \t]+off[ \t\r]*(?:\n|\Z))?", re.IGNORECASE),
    # Docker reads a parser directive only if no other comment is before it.
    policy.DOCKERFILE: re.compile(
        r"(?:#[ \t]*(?:check|escape|syntax)[ \t]*=.*(?:\n|\Z))*", re.IGNORECASE
    ),
}
# PEP 263 gives these patterns. Python reads the declaration from line 1 or line 2.
_ENCODING = re.compile(r"[ \t\f]*#.*?coding[:=][ \t]*[-\w.]+")
_BLANK_OR_COMMENT = re.compile(r"[ \t\f]*(?:[#\r\n]|\Z)")
_WHITE_SPACE = re.compile(r"\s*")
_CMAKE_BRACKET = re.compile(r"#\[(=*)\[")
# The start of a comment that ends at the end of its line. The other formats use `#`.
_LINE_COMMENTS = {
    policy.BATCH: re.compile(r"@?rem\b|::", re.IGNORECASE),
    policy.C: re.compile("//"),
}
_HASH_COMMENT = re.compile("#")
_COMMENT_MARKS = {
    policy.BATCH: re.compile(r"^[ \t]*(?:@?rem\b|::+)", re.IGNORECASE | re.MULTILINE),
    policy.C: re.compile(
        r"/\*+!?|\*+/|^[ \t]*//+[!<]?|^[ \t]*\*+/?|[ \t]\*+(?=[ \t\r]*$)", re.MULTILINE
    ),
    policy.POWERSHELL: re.compile(r"<#|^[ \t]*#+>?|#>", re.MULTILINE),
}
_HASH_MARKS = re.compile(r"^[ \t\f]*#+|[ \t]#+(?=[ \t\r]*$)", re.MULTILINE)
# The decoder gives these characters for bytes that are not UTF-8.
_NOT_UTF_8 = re.compile("[\udc80-\udcff]")

# The forms of a license statement.
APACHE_TEXT = "apache-text"
SPDX_IDENTIFIER = "spdx-identifier"
OTHER_TEXT = "other-text"
NOT_KNOWN = "not known"
# A formatter can put the tag in the middle of a line, the identifier on the next line, and more text
# after the identifier.
_IDENTIFIER = re.compile(r"\bSPDX-License-Identifier:\s*(\S)")
# A formatter can also wrap an expression. At the start of a line, only an operator in capital
# letters continues the expression, because a sentence can start there.
_SPDX_EXPRESSION = re.compile(
    r"\(*[\w.+-]+\)*(?:(?:[ \t]+(?i:AND|OR|WITH)|\s+(?:AND|OR|WITH))\s+\(*[\w.+-]+\)*)*"
)
# Before one of these signs, the expression is only the first part of a list.
_LIST_SIGN = re.compile(r"[ \t]*(?:[,;|&+]|/(?!/))")
_OPERATOR = re.compile(r"\s+(?:AND|OR|WITH)\s+", re.IGNORECASE)
_APACHE_SENTENCE = re.compile(r"\blicensed\s+under\s+the\s+apache\s+license\b", re.IGNORECASE)
_APACHE_NAME = re.compile(r"\bapache\b(?:[^.\n]|\.\d){0,20}\blicen[cs]e\b", re.IGNORECASE)
_OTHER_LICENSE = re.compile(
    r"\blicensed\s+under(?!\s+the\s+apache\b)\s+"
    # The Apache Software Foundation uses this sentence, and gives no copyright notice.
    r"|\blicenses\s+this\s+file\s+to\s+you\s+under\b"
    r"|\blicen[cs]e\s+agreement\b"
    r"|\b(?:modified\s+mit|public)\s+licen[cs]e\b"
    r"|\bpermission\s+is\s+hereby\s+granted\b"
    r"|\bredistribution\s+and\s+use\b"
    r"|\bproprietary\s+rights\b",
    re.IGNORECASE,
)
_OTHER_LICENSE_NAME = re.compile(
    r"\b(?:BSD|Boost|Commons|ISC|MIT|Mozilla|Public|zlib)\b[^.\n]{0,40}\blicen[cs]e\b",
    re.IGNORECASE,
)
# The start of an approved license text, of the name of an approved license, or of a sentence
# with such a name.
_APPROVED_TEXT = re.compile(
    r"redistribution\s+and\s+use\b[^.]*\bare\s+permitted\b"
    r"|permission\s+is\s+hereby\s+granted,\s+free\s+of\s+charge\b"
    r"|(?:(?:licensed|licenses\s+this\s+file\s+to\s+you)\s+under\s+"
    r"(?:(?:an?|the|terms\s+of|[23]-clause)\s+)*)?(?:apache|bsd|mit)\b",
    re.IGNORECASE,
)
# A paragraph with one of these terms is a part of a license text.
_LEGAL_TERM = re.compile(
    r"\b(?:copyright\s+(?:notices?|holders?|owners?)|liab(?:le|ility)|licen[cs]ed?|permission"
    r"|proprietary|redistributions?|warrant(?:y|ies))\b",
    re.IGNORECASE,
)
_SOURCE = re.compile(
    r"\b(?:adapt(?:ed)?|adopt(?:ed)?|borrow(?:ed)?|cop(?:ied|y)|derived?|fork(?:ed)?|modified"
    r"|port(?:ed)?|taken?|vendored)\s+from\b",
    re.IGNORECASE,
)
_SOURCE_WITH_ADDRESS = re.compile(
    _SOURCE.pattern + r"[^.]{0,80}://|\bsource:\s*https?://", re.IGNORECASE
)
# Many C++ files have these lines. Such a line does not show that two files have the same code.
_USUAL_LINE = re.compile(
    rb"[{}]|(?:using )?namespace\b|TRTLLM_NAMESPACE_|#(?:endif|include|pragma once)"
)
_DOCSTRING = re.compile(r"\s*[rRuU]?(\"\"\"|''')")
_PRAGMA_ONCE = re.compile(r"\s*#[ \t]*pragma[ \t]+once\b[^\n]*")

# The header classes.
NONE = "none"
NVIDIA_APACHE = "nvidia-apache"
NVIDIA_OTHER = "nvidia-other"
THIRD_PARTY = "third-party"
NO_NOTICE = "no-notice"
MIXED = "mixed"


class HeaderError(ValueError):
    """The header is not readable."""


def _quote(text: str) -> str:
    """Return the start of a text in quotation marks, with one space between the words."""
    line = " ".join(text.split())
    return f'"{line if len(line) < 60 else line[:57] + "..."}"'


def _license_parts(expression: str) -> frozenset[str]:
    return frozenset(part.strip("() ").casefold() for part in _OPERATOR.split(expression))


_APPROVED = _license_parts(" OR ".join(policy.APPROVED_LICENSES))


@dataclass(frozen=True)
class LicenseStatement:
    """One license identifier or license text of a header."""

    form: str
    license: str
    # The character offset in the header text.
    start: int

    @property
    def is_incomplete(self) -> bool:
        """Tell if the statement is only a part of the Apache 2.0 text."""
        return self.form == OTHER_TEXT and self.license == apache.LICENSE_ID

    @property
    def parts(self) -> frozenset[str]:
        """Return each license of a compound expression."""
        return _license_parts(self.license)


@dataclass(frozen=True)
class Header:
    """The group of comment blocks after the prefix."""

    byte_range: tuple[int, int]
    # The byte offset at which a fix can add a header.
    insert_at: int
    # The text with a space for each comment mark. Thus each offset stays the same.
    text: str
    notices: tuple[years.Notice, ...]
    license_statements: tuple[LicenseStatement, ...]
    header_class: str
    # The file has no header, but a docstring or a later comment has a notice or a license.
    has_misplaced_notice: bool
    # The file has no header, but a comment or a docstring says that the code has a source.
    names_source: bool

    def byte_offset(self, position: int) -> int:
        """Return the offset in the file of a character of the header text."""
        return self.byte_range[0] + len(self.text[:position].encode())

    @property
    def nvidia_notices(self) -> tuple[years.Notice, ...]:
        return tuple(notice for notice in self.notices if notice.owner_class == years.NVIDIA)

    @property
    def license_names(self) -> tuple[str, ...]:
        """Return each different license of the header."""
        return _license_names(self.license_statements)

    @property
    def has_license(self) -> bool:
        """Tell if the header has an accepted license statement."""
        if any(not statement.is_incomplete for statement in self.license_statements):
            return True
        # NVIDIA can correct the header of its own files. The text of other owners must stay.
        return len(self.nvidia_notices) < len(self.notices) and bool(
            self.license_statements or _APACHE_NAME.search(self.text)
        )

    @property
    def license_problem(self) -> str | None:
        """Tell why a license next to an NVIDIA notice needs a review, or return None.

        This rule also applies to the license of a different owner in the header.
        """
        if not self.nvidia_notices:
            return None
        for statement in self.license_statements:
            if statement.form == SPDX_IDENTIFIER:
                if not statement.parts <= _APPROVED:
                    return f'"{statement.license}" is not the identifier of an approved license'
            elif not _APPROVED_TEXT.match(self.text, statement.start):
                start = _quote(self.text[statement.start :])
                return f"{start} is not the text of an approved license"
        return None

    def conflicting_licenses(self) -> tuple[str, str] | None:
        """Return two different licenses for the same notice, or None.

        Each different license needs its own notice, directly before it or directly after it.
        """
        statements = [s for s in self.license_statements if s.license != NOT_KNOWN]
        previous = conflict = None
        # The notices of the current license, and the notices that the next license can also use.
        own = spare = 0
        for item in sorted([*self.notices, *statements], key=lambda item: item.start):
            if isinstance(item, years.Notice):
                spare += 1
                continue
            if previous is None or previous.parts & item.parts:
                own, spare = own + spare, 0
            else:
                conflict = (previous.license, item.license)
                if own == 0:
                    if spare == 0:
                        return conflict
                    spare -= 1
                own, spare = spare, 0
            previous = item
        return conflict if own + spare == 0 else None


def _parse_prefix(text: str, file_format: str) -> tuple[int, int]:
    """Return the end of the lines that must stay first, and the position for a new header.

    A byte order mark and a shebang line can start each format. Some formats have more such lines.
    """
    start = end = insert_at = len(_BYTE_ORDER_MARK) if text.startswith(_BYTE_ORDER_MARK) else 0
    if text.startswith("#!", start):
        end = insert_at = years.line_end(text, start)
    if file_format in _FIRST_LINES:
        end = insert_at = _FIRST_LINES[file_format].match(text, end).end()
    if file_format == policy.PYTHON:
        position = start
        for _ in range(2):
            line = text[position : years.line_end(text, position)]
            if _ENCODING.match(line):
                insert_at = position + len(line)
                if position == end:
                    end = insert_at
                break
            if not _BLANK_OR_COMMENT.match(line):
                break
            position += len(line)
    return end, insert_at


def _block_comment_close(text: str, position: int, file_format: str) -> str | None:
    """Return the end mark of the block comment at a position, or None."""
    if file_format == policy.C and text.startswith("/*", position):
        return "*/"
    if file_format == policy.POWERSHELL and text.startswith("<#", position):
        return "#>"
    bracket = _CMAKE_BRACKET.match(text, position) if file_format == policy.CMAKE else None
    return f"]{bracket[1]}]" if bracket else None


def _comment_end(text: str, position: int, file_format: str) -> int | None:
    """Return the end of the comment at a position, or None if the position has no comment."""
    close = _block_comment_close(text, position, file_format)
    if close is None:
        line_comment = _LINE_COMMENTS.get(file_format, _HASH_COMMENT)
        return years.line_end(text, position) if line_comment.match(text, position) else None
    end = text.find(close, position + 2)
    if end < 0:
        raise HeaderError("a block comment has no end that the check can read")
    return end + len(close)


def _comment_region(text: str, position: int, file_format: str, truncated: bool) -> tuple[int, int]:
    """Return the start and the end of the comment blocks that only blank lines separate."""
    start = end = position
    while True:
        position = _WHITE_SPACE.match(text, position).end()
        if position == len(text) and truncated:
            raise HeaderError(f"the header does not end in the first {READ_LIMIT} bytes")
        comment_end = _comment_end(text, position, file_format)
        if comment_end is None:
            return start, end
        if start == end:
            start = position
        position = end = comment_end


def _plain_text(text: str, file_format: str) -> str:
    """Replace each comment mark with the same number of spaces."""
    marks = _COMMENT_MARKS.get(file_format, _HASH_MARKS)
    return marks.sub(lambda mark: " " * len(mark.group()), text)


def _following_text(text: str, position: int, file_format: str) -> tuple[str, str]:
    """Return the module docstring, and the comments after it or after `#pragma once`.

    Some projects put their notices there. A new header before such a notice is not correct.
    """
    docstring = ""
    if file_format == policy.PYTHON:
        opening = _DOCSTRING.match(text, position)
        if opening is None:
            return "", ""
        close = text.find(opening[1], opening.end())
        docstring = text[opening.end() : close if close >= 0 else len(text)]
        position = close + 3 if close >= 0 else len(text)
    elif file_format == policy.C:
        pragma = _PRAGMA_ONCE.match(text, position)
        if pragma is None:
            return "", ""
        position = pragma.end()
    else:
        return "", ""
    try:
        start, end = _comment_region(text, position, file_format, truncated=False)
    except HeaderError:
        return docstring, ""
    return docstring, _plain_text(text[start:end], file_format)


def _identifier_text(text: str, start: int) -> str:
    """Return the license expression. If it is not approved, also return the rest of its line."""
    expression = _SPDX_EXPRESSION.match(text, start)
    end = expression.end() if expression else start
    if _LIST_SIGN.match(text, end) or not _license_parts(text[start:end]) <= _APPROVED:
        end = years.line_end(text, end)
    return " ".join(text[start:end].split())


def _find_license_statements(
    text: str, notices: tuple[years.Notice, ...]
) -> tuple[LicenseStatement, ...]:
    statements = [
        LicenseStatement(SPDX_IDENTIFIER, _identifier_text(text, match.start(1)), match.start())
        for match in _IDENTIFIER.finditer(text)
    ]
    for match in _APACHE_SENTENCE.finditer(text):
        is_complete = apache.starts_with_license_text(text[match.start() :])
        form = APACHE_TEXT if is_complete else OTHER_TEXT
        statements.append(LicenseStatement(form, apache.LICENSE_ID, match.start()))
    others = list(_OTHER_LICENSE.finditer(text))
    # In a header with only NVIDIA notices, such a name is the license of a different work.
    if not notices or any(notice.owner_class == years.THIRD_PARTY for notice in notices):
        others += _OTHER_LICENSE_NAME.finditer(text)
    statements += [LicenseStatement(OTHER_TEXT, NOT_KNOWN, match.start()) for match in others]
    return tuple(sorted(statements, key=lambda statement: statement.start))


def _license_names(statements: tuple[LicenseStatement, ...]) -> tuple[str, ...]:
    names = {statement.license for statement in statements}
    # An unknown text is the text of the license that an identifier gives. The Apache 2.0 text is
    # always known. Thus an unknown text next to only that license is a second license.
    if names - {NOT_KNOWN, apache.LICENSE_ID}:
        names.discard(NOT_KNOWN)
    return tuple(sorted(names))


def _classify(notices: tuple[years.Notice, ...], statements: tuple[LicenseStatement, ...]) -> str:
    if not notices:
        return NO_NOTICE if statements else NONE
    licenses = {part for name in _license_names(statements) for part in _license_parts(name)}
    owners = {notice.owner_class for notice in notices}
    if len(owners) > 1 or len(licenses) > 1:
        return MIXED
    if owners == {years.THIRD_PARTY}:
        return THIRD_PARTY
    return NVIDIA_APACHE if licenses == {apache.LICENSE_ID.casefold()} else NVIDIA_OTHER


def parse(data: bytes, path: str) -> Header:
    """Parse the header of a file. The data after the read limit has no effect."""
    file_format = policy.find_format(path, data)
    if file_format is None:
        raise HeaderError("the format is not supported")
    text = data[:READ_LIMIT].decode("utf-8", "surrogateescape")
    prefix_end, insert_at = _parse_prefix(text, file_format)
    start, end = _comment_region(text, prefix_end, file_format, len(data) > READ_LIMIT)
    if _NOT_UTF_8.search(text, start, end):
        raise HeaderError("the header has bytes that are not UTF-8 text")
    plain = _plain_text(text[start:end], file_format)
    notices = years.find_notices(plain)
    statements = _find_license_statements(plain, notices)
    header_class = _classify(notices, statements)
    has_misplaced_notice = names_source = False
    if header_class == NONE:
        docstring, comments = _following_text(text, end, file_format)
        following = f"{docstring}\n{comments}"
        has_misplaced_notice = bool(
            years.find_notices(following)
            or _IDENTIFIER.search(following)
            or _APACHE_SENTENCE.search(following)
            or _OTHER_LICENSE.search(following)
        )
        # In a docstring, only an address shows that the text is about the source of the code.
        names_source = bool(
            _SOURCE.search(plain) or _SOURCE_WITH_ADDRESS.search(f"{plain}\n{docstring}")
        )

    def byte_offset(position: int) -> int:
        return len(text[:position].encode("utf-8", "surrogateescape"))

    return Header(
        byte_range=(byte_offset(start), byte_offset(end)),
        insert_at=byte_offset(insert_at),
        text=plain,
        notices=notices,
        license_statements=statements,
        header_class=header_class,
        has_misplaced_notice=has_misplaced_notice,
        names_source=names_source,
    )


def _body(data: bytes, path: str) -> bytes:
    try:
        return data[parse(data, path).byte_range[1] :]
    except HeaderError:
        return data


def _lines(body: bytes) -> Counter[bytes]:
    return Counter(line.strip() for line in body.splitlines() if line.strip())


def is_same_work(data: bytes, path: str, other_data: bytes, other_path: str) -> bool:
    """Tell if all words or half of the lines after the headers of two files are the same.

    Two small files with the same license text are similar for Git, also when their code is not.
    """
    body, other_body = _body(data, path), _body(other_data, other_path)
    words = re.findall(rb"\w+", body)
    # A format change can change most lines, but it usually keeps the words.
    if words and words == re.findall(rb"\w+", other_body):
        return True
    lines, other_lines = _lines(body), _lines(other_body)
    common = lines & other_lines
    if all(_USUAL_LINE.match(line) for line in common):
        return False
    return 2 * sum(common.values()) >= max(sum(lines.values()), sum(other_lines.values()))


def lost_parts(earlier: Header, current: Header, latest_year: int) -> list[str]:
    """Name each notice and license of an earlier header that the current header does not have."""
    current_text = " ".join(current.text.split())
    lost = []
    for notice in earlier.notices:
        if notice.owner_class == years.NVIDIA and years.year_problem(notice, latest_year):
            # The check tells the author to correct this notice.
            is_kept = bool(current.nvidia_notices)
        elif notice.years is None:
            is_kept = notice.text in current_text
        else:
            is_kept = any(
                other.years is not None
                and other.years.first <= notice.years.first
                and other.years.last >= notice.years.last
                for other in current.notices
            )
        if not is_kept:
            lost.append(f'"{notice.text}"')
    # Only NVIDIA can replace a license text with an identifier, and only for its own files.
    needs_text = len(earlier.nvidia_notices) < len(earlier.notices)
    licenses = {part for s in current.license_statements for part in s.parts}
    has_text = any(s.form == APACHE_TEXT for s in current.license_statements)
    for statement in earlier.license_statements:
        if statement.license == NOT_KNOWN:
            continue
        if statement.form == APACHE_TEXT and needs_text:
            if not has_text:
                lost.append("the complete Apache 2.0 text")
        elif not statement.parts <= licenses:
            lost.append(f"the license {statement.license}")
    if any(statement.license == NOT_KNOWN for statement in earlier.license_statements):
        for paragraph in apache.paragraphs(earlier.text):
            is_text = _LEGAL_TERM.search(paragraph) and not _has_statement(paragraph)
            if is_text and paragraph not in current_text:
                lost.append(_quote(paragraph))
    return list(dict.fromkeys(lost))


def _has_statement(paragraph: str) -> bool:
    """Tell if other rules compare the paragraph."""
    return (
        "SPDX-" in paragraph
        or paragraph in apache.LICENSE_PARAGRAPHS
        or _APACHE_SENTENCE.search(paragraph) is not None
        or bool(years.find_notices(paragraph))
    )
