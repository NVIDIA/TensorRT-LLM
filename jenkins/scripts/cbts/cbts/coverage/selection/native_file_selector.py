# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pre-merge (`Build`-before) mechanical native file selector (`file-v2`)."""

from __future__ import annotations

import posixpath
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import NamedTuple, Optional

from cbts.coverage.selection.touch_db import TouchDB, canon, is_harmless_native_drift_path
from cbts.rules._helpers import _FULL_HUNK_HEADER_RE

NATIVE_MODES: tuple[str, ...] = ("off", "enabled")
DEFAULT_NATIVE_MODE = "off"
_TU_EXTS = (".c", ".cc", ".cpp", ".cxx", ".cu")
_NATIVE_EXTS = _TU_EXTS + (
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
    ".cuh",
    ".inl",
    ".inc",
    ".tpp",
    ".ipp",
)
NATIVE_NEEDS_DIFF_FOR: tuple[str, ...] = tuple(f"**/*{ext}" for ext in _NATIVE_EXTS)


_MV2_CSRC_RE = re.compile(
    r"^tensorrt_llm/_torch/(?:_experimental/)?modeling_v2/models/([^/]+)/csrc/"
)
_RAW_STR_PREFIX_RE = re.compile(r"(?:u8|u|U|L)?R\"([^\s()\\]{0,16})\(")
_UNSAFE_PRAGMA_RE = re.compile(
    r"\b(?:pack|visibility|weak|init_seg|section|push_macro|pop_macro)\b"
)
_COND_DIRECTIVES = frozenset(
    {"if", "ifdef", "ifndef", "elif", "elifdef", "elifndef", "else", "endif"}
)
_CLOSED_TYPE_KINDS = ("type", "typedef_type", "enum", "typedef_enum")
_REGISTRATION_OR_CTOR_RE = re.compile(
    r"\b(?:TORCH_LIBRARY(?:_FRAGMENT|_IMPL|_init_\w+)?|TRTLLM_MV2_LIBRARY(?:_FRAGMENT|_IMPL)?|"
    r"NB_MODULE|PYBIND11_MODULE|PYBIND11_EMBEDDED_MODULE|RegisterOperators|initBindings|"
    r"__attribute__|__declspec|_Pragma)\b"
    r"|(?:(?:\.\s*|->\s*)(?:def|impl|def_\w+)\s*\()"
    r"|\[\[\s*(?:(?:__)?(?:gnu|clang)(?:__)?\s*::\s*)?"
    r"(?:__)?(?:constructor|destructor|weak|alias|ifunc|section|init_priority)(?:__)?\b"
)
_ASM_ELF_DIRECTIVE_RE = re.compile(
    r"\b(?:__)?asm(?:__)?\b[^\n]*(?:"
    r"(?<![A-Za-z0-9_.])\.(?:section|pushsection|init_array|ctors|weak|globl|symver)\b"
    r"|(?<![A-Za-z0-9_.])\.global\s+[A-Za-z_])"
)
_FUNC_QUAL_TAIL_RE = re.compile(
    r"^(?:const\b|volatile\b|noexcept\b|\([^)]*\)|override\b|final\b|mutable\b|"
    r"constexpr\b|consteval\b|__host__\b|__device__\b|__global__\b|__forceinline__\b|"
    r"->\s*[^;{]+|requires\b[^;{]+|\s)*$"
)
_NAMESPACE_OR_EXTERN_RE = re.compile(
    r"(?:^|[;{}])\s*(?:(?:inline\s+)?namespace(?:\s+(?:inline\s+)?[A-Za-z_][A-Za-z0-9_]*"
    r'(?:\s*::\s*(?:inline\s+)?[A-Za-z_][A-Za-z0-9_]*)*)?|extern\s+"[ C+]*")\s*$'
)
_EXTERN_BLOCK_RE = re.compile(r'(?:^|[;{}])\s*extern\s+"[ C+]*"\s*$')
_ENUM_HEADER_RE = re.compile(
    r"(?:^|[;{}])\s*(?:typedef\s+)?enum(?:\s+(?:class|struct))?"
    r"(?:\s+[A-Za-z_][A-Za-z0-9_]*)?(?:\s*:[^;{}()]*)?$"
)
_TYPE_BODY_HEADER_RE = re.compile(r"^\s*(?:typedef\s+)?(?:class|struct|union)\b([^;{}()]*)$")
_TRTLLM_NS_MACRO_RE = re.compile(r"\bTRTLLM_(?:[A-Z0-9]+_)?NAMESPACE_(?:BEGIN|END)\b")
_SPEC_PAREN_KW_RE = re.compile(
    r"\b(?:__launch_bounds__|__cluster_dims__|__maxnreg__|alignas|decltype)\s*\("
)
_ALIGNAS_KW_RE = re.compile(r"\balignas\s*\(")
_DEFINE_HEAD_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(\(?)(.*)$")
_IDENT_TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_OPERATOR_EQ_RE = re.compile(r"\boperator\s*=(?!=)")
_OPERATOR_CALL_RE = re.compile(r"\boperator\s*\(\s*\)")
_OPERATOR_ANGLE_RE = re.compile(r"\boperator\s*(?:<<=|>>=|<=>|<<|>>|<=|>=|<|>)")
_ARRAY_RET_DECL_RE = re.compile(
    r"\(\s*[*&]+\s*([A-Za-z_][A-Za-z0-9_:]*\s*\([^()]*\))\s*\)\s*(?:\[[^\]]*\]\s*)+"
)
_ACCESS_PREFIX_RE = re.compile(r"^\s*(?:(?:public|private|protected)\s*:\s*)+")
_CTOR_SPEC_RE = re.compile(
    r"\b(?:explicit|inline|constexpr|consteval|virtual|friend|__host__|__device__|__forceinline__)\b"
)
_SPECIAL_MEMBER_EQ_RE = re.compile(r"=\s*(?:default|delete|0)\s*$")
_CONSTEXPR_HEAD_RE = re.compile(r"\b(?:constexpr|consteval)\b")
_SAFE_NS_STMT_RE = re.compile(
    r"^\s*(?:static_assert\b|using\b|typedef\b|friend\b|"
    r"(?:template\s*<[^;{}]*>\s*)?(?:class|struct|union|enum)\s+[A-Za-z_][A-Za-z0-9_:<>]*\s*$)"
)
_CPP_LEX_TOKEN_RE = re.compile(
    r"(?:u8|u|U|L)?R\"([^\s()\\]{0,16})\(.*?\)\1\"|(?:u8|u|U|L)?\"(?:\\.|[^\"\\\n])*\""
    r"|(?:u8|u|U|L)?'(?:\\.|[^'\\\n])*'|[0-9][0-9A-Za-z_'.]*|[A-Za-z_][A-Za-z0-9_]*"
    r"|::|<<=|>>=|<=>|->\*|->|==|!=|<=|>=|&&|\|\||<<|>>|\+\+|--|[^\s]"
)


def _has_non_lf_line_break(text: str) -> bool:
    return any(
        ch in text
        for ch in ("\r", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029")
    )


def _split_lf_lines(text: str) -> list[str]:
    if not text:
        return []
    return text[:-1].split("\n") if text.endswith("\n") else text.split("\n")


def extract_raw_diff_changed_lines(
    post_source: str, diff: str
) -> tuple[str, set[int], set[int], bool] | None:
    """Verify unified diff coordinates against `post_source` and recover raw changed line sets."""
    if _has_non_lf_line_break(post_source) or _has_non_lf_line_break(diff):
        return None
    hunks: list[tuple[int, int, int, int, list[str], list[str], set[int], set[int]]] = []
    cur: tuple[int, int, int, int, list[str], list[str], set[int], set[int]] | None = None
    null_old = null_new = False
    last_prefix = ""
    no_nl_old = no_nl_new = False
    for line in (*_split_lf_lines(diff), "@@END@@"):
        if cur is not None and line.startswith("\\ No newline at end of file"):
            if last_prefix == "-":
                no_nl_old = True
            elif last_prefix == "+":
                no_nl_new = True
            else:
                no_nl_old = no_nl_new = True
            continue
        if cur is not None and line != "@@END@@" and line and line[0] in (" ", "+", "-"):
            last_prefix = line[0]
            if line[0] in ("-", " "):
                if line[0] == "-":
                    cur[6].add(len(cur[4]))
                cur[4].append(line[1:])
            if line[0] in ("+", " "):
                if line[0] == "+":
                    cur[7].add(len(cur[5]))
                cur[5].append(line[1:])
            continue
        if cur is not None:
            if len(cur[4]) != cur[1] or len(cur[5]) != cur[3]:
                return None
            hunks.append(cur)
            cur = None
        if line == "@@END@@":
            break
        if line.startswith("@@"):
            if (m := _FULL_HUNK_HEADER_RE.match(line)) is None:
                return None
            os_, oc = int(m.group(1)), int(m.group(2) or 1)
            ns, nc = int(m.group(3)), int(m.group(4) or 1)
            if (oc > 0 and os_ < 1) or (nc > 0 and ns < 1):
                return None
            cur = (os_, oc, ns, nc, [], [], set(), set())
            last_prefix = ""
        elif line.startswith("--- /dev/null"):
            null_old = True
        elif line.startswith("+++ /dev/null"):
            null_new = True
        elif line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
            return None

    if not hunks or null_new:
        return None
    if post_source and (not post_source.endswith("\n")) != no_nl_new:
        diff_touches_end = (hunks[-1][2] - 1 + hunks[-1][3]) == len(_split_lf_lines(post_source))
        if no_nl_new or diff_touches_end:
            return None
    post_lines = _split_lf_lines(post_source)
    pre_lines: list[str] = []
    pre_del: set[int] = set()
    post_add: set[int] = set()
    cursor = 0
    need_nonempty = False
    for os_, oc, ns, nc, h_pre, h_post, del_off, add_off in hunks:
        start = ns if nc == 0 else ns - 1
        if (
            start < cursor
            or start + nc > len(post_lines)
            or post_lines[start : start + nc] != h_post
        ):
            return None
        pre_lines.extend(post_lines[cursor:start])
        if oc == 0:
            if start == 0 and os_ in (0, 1):
                need_nonempty = need_nonempty or (os_ == 1)
            elif os_ != len(pre_lines):
                return None
        elif os_ != len(pre_lines) + 1:
            return None
        pre_del.update(len(pre_lines) + 1 + off for off in del_off)
        post_add.update(start + 1 + off for off in add_off)
        pre_lines.extend(h_pre)
        cursor = start + nc

    pre_lines.extend(post_lines[cursor:])
    if (need_nonempty and not pre_lines) or (null_old and pre_lines):
        return None
    if not pre_lines and bool(post_lines) and not null_old:
        return None
    has_old_nl = not no_nl_old and (
        post_source.endswith("\n") if cursor < len(post_lines) else not no_nl_old
    )
    nl = "\n" if pre_lines and has_old_nl else ""
    pre_empty = null_old and not pre_lines
    return "\n".join(pre_lines) + nl, pre_del, post_add, pre_empty


def mv2_family_for_native_path(path: str) -> Optional[str]:
    m = _MV2_CSRC_RE.match(canon(path))
    return m.group(1) if m else None


def is_supported_native_source_path(path: str) -> bool:
    return canon(path).endswith(_NATIVE_EXTS)


def check_native_file_auditable(
    path: str, raw_diff: str, read_source: Callable[[str], str | None] | None = None
) -> Optional[str]:
    cf = canon(path)
    if not is_supported_native_source_path(cf):
        return f"native_untracked_or_build_file: {path}"
    if not (raw_diff or "").strip():
        return f"native_no_diff: {path}"
    is_mv2 = mv2_family_for_native_path(cf) is not None
    n_hunks = 0
    fh = (0, 0, 0, 0)
    for line in raw_diff.splitlines():
        if line.startswith(("+++ /dev/null", "deleted file mode")):
            return f"native_no_diff: {path}"
        if not is_mv2 and line.startswith(("--- /dev/null", "new file mode")):
            return f"native_untracked_or_build_file: {path}"
        if line.startswith("@@"):
            if (m := _FULL_HUNK_HEADER_RE.match(line)) is None:
                return f"native_no_diff: {path}"
            if n_hunks == 0:
                os_, oc = int(m.group(1)), int(m.group(2) or 1)
                fh = (os_, oc, int(m.group(3)), int(m.group(4) or 1))
            n_hunks += 1
    if n_hunks == 0 or (n_hunks == 1 and fh[2:] == (0, 0)):
        return f"native_no_diff: {path}"
    if not is_mv2 and n_hunks == 1 and fh[1] == 0:
        return f"native_untracked_or_build_file: {path}"
    if read_source is not None:
        src = read_source(path)
        parsed = extract_raw_diff_changed_lines(src, raw_diff) if src is not None else None
        if parsed is None:
            return f"native_no_diff: {path}"
        if not is_mv2 and parsed[3]:
            return f"native_untracked_or_build_file: {path}"
    return None


class _DirectiveInfo(NamedTuple):
    kw: str
    norm_body: str
    cond_sig: tuple[tuple[int, int], ...]
    cid: int
    start_raw: int
    end_raw: int
    start_line: int
    end_line: int


class _SourceAnalysis(NamedTuple):
    masked_code: str
    lit_preserved_code: str
    last_include_end_raw: int
    directives: tuple[_DirectiveInfo, ...]


def _is_digit_separator(text: str, q: int) -> bool:
    if q <= 0 or q + 1 >= len(text) or not (text[q - 1].isalnum() and text[q + 1].isalnum()):
        return False
    k = q - 1
    while k >= 0 and (text[k].isalnum() or text[k] in "_'."):
        k -= 1
    return text[k + 1].isdigit() or (text[k + 1] == "." and k + 2 <= q and text[k + 2].isdigit())


def _scan_cpp_literal(
    spliced: str, i: int, *, ident_floor: int = 0, allow_raw_nl: bool = True
) -> tuple[int, str] | None:
    ch, m = spliced[i], len(spliced)
    if ch in "RuUL" and (rm := _RAW_STR_PREFIX_RE.match(spliced, i)):
        if i <= ident_floor or not (spliced[i - 1].isalnum() or spliced[i - 1] == "_"):
            end_seq = f'){rm.group(1)}"'
            end_idx = spliced.find(end_seq, rm.end())
            end_sp = end_idx + len(end_seq)
            bad = end_idx < 0 or (not allow_raw_nl and "\n" in spliced[i:end_sp])
            return (-1, "err") if bad else (end_sp, "raw")
    if ch in ('"', "'"):
        if ch == "'" and _is_digit_separator(spliced, i):
            return i + 1, "sep"
        k = i + 1
        while k < m and spliced[k] != "\n":
            if spliced[k] == "\\":
                if k + 1 >= m or spliced[k + 1] == "\n":
                    return -1, "err"
                k += 2
            elif spliced[k] == ch:
                return k + 1, "quote"
            else:
                k += 1
        return -1, "err"
    return None


def _skip_comment(spliced: str, i: int) -> tuple[int, bool] | None:
    m = len(spliced)
    if i + 1 >= m or spliced[i] != "/" or spliced[i + 1] not in "/*":
        return None
    if spliced[i + 1] == "/":
        nl = spliced.find("\n", i + 2)
        return (m if nl < 0 else nl), False
    end_c = spliced.find("*/", i + 2)
    return (-1, False) if end_c < 0 else (end_c + 2, "\n" in spliced[i + 2 : end_c])


def _scan_directive_tokens(
    spliced: str, hash_sp: int, hdr_len: int = 1
) -> tuple[str, str, int] | None:
    m, j = len(spliced), hash_sp + hdr_len
    parts: list[tuple[bool, str]] = []
    kw: Optional[str] = None
    seen_after_kw = False
    while j < m and spliced[j] != "\n":
        c = spliced[j]
        if c in " \t\r\f\v":
            parts.append((False, " "))
            j += 1
        elif (cmt := _skip_comment(spliced, j)) is not None:
            if cmt[0] < 0:
                return None
            if spliced[j + 1] == "/":
                j = cmt[0]
                break
            parts.append((False, " "))
            j = cmt[0]
        elif kw is None:
            id_m = re.match(r"[A-Za-z_][A-Za-z0-9_]*", spliced[j:])
            kw = id_m.group(0) if id_m else "<non_ident>"
            j += len(kw) if id_m else 0
        else:
            seen_after_kw = True
            if (
                kw in ("include", "include_next")
                and c == "<"
                and not "".join(v for _, v in parts).strip()
            ):
                end_ang, nl_pos = spliced.find(">", j + 1), spliced.find("\n", j + 1)
                if end_ang < 0 or (0 <= nl_pos < end_ang):
                    return None
                parts.append((True, spliced[j : end_ang + 1]))
                j = end_ang + 1
            elif (
                lit := _scan_cpp_literal(
                    spliced, j, ident_floor=hash_sp + hdr_len, allow_raw_nl=False
                )
            ) is not None:
                if lit[1] == "err":
                    return None
                parts.append((True, spliced[j : lit[0]]))
                j = lit[0]
            else:
                parts.append((False, c))
                j += 1
    if kw is None:
        kw = "" if not seen_after_kw else "<non_ident>"
    merged_parts: list[tuple[bool, str]] = []
    for is_l, v in parts:
        if merged_parts and not merged_parts[-1][0] and not is_l:
            merged_parts[-1] = (False, merged_parts[-1][1] + v)
        else:
            merged_parts.append((is_l, v))
    norm_b = "".join(v if is_l else re.sub(r"\s+", " ", v) for is_l, v in merged_parts).strip()
    return kw, norm_b, j


_RAW_STR_START_RE = re.compile(r'(?:u8|u|U|L)?R"([^()\\\s]{0,16})\(')


def _find_raw_string_spans(source: str) -> list[tuple[int, int]]:
    r"""Find Phase-3 `R"delim(...)delim"` spans where `\\\n` line splices are NOT active."""
    spans: list[tuple[int, int]] = []
    i, n = 0, len(source)
    while i < n:
        c = source[i]
        if c == "/" and i + 1 < n and source[i + 1] in "/*":
            if source[i + 1] == "/":
                nl = source.find("\n", i + 2)
                i = n if nl < 0 else nl + 1
            else:
                ec = source.find("*/", i + 2)
                i = n if ec < 0 else ec + 2
        elif c in ('"', "'"):
            j = i + 1
            while j < n:
                if source[j] == "\\":
                    j += 2
                elif source[j] == c:
                    j += 1
                    break
                else:
                    j += 1
            i = j
        elif (rm := _RAW_STR_START_RE.match(source, i)) is not None:
            closer = f'){rm.group(1)}"'
            end_r = source.find(closer, rm.end())
            if end_r < 0:
                break
            spans.append((i, end_r + len(closer)))
            i = end_r + len(closer)
        else:
            i += 1
    return spans


def _analyze_cpp_source(source: str) -> Optional[_SourceAnalysis]:
    if source.endswith("\\") or re.search(r"\\[ \t]+(?=\r?\n|$)", source):
        return None
    n_raw = len(source)
    raw_spans = _find_raw_string_spans(source)
    masked_raw, lit_raw = list(source), list(source)
    sp_parts: list[str] = []
    sp_raw: list[int] = []
    last = 0
    for sm in re.finditer(r"\\\r?\n", source):
        s, e = sm.span()
        if any(rlo <= s < rhi for rlo, rhi in raw_spans):
            continue
        sp_parts.append(source[last:s])
        sp_raw.extend(range(last, s))
        masked_raw[s] = lit_raw[s] = " "
        last = e
    sp_parts.append(source[last:])
    sp_raw.extend(range(last, n_raw))
    spliced = "".join(sp_parts)
    m = len(spliced)

    def _blank(lo: int, hi: int, *, blank_lit: bool) -> None:
        if lo < hi and lo < m:
            for p in range(sp_raw[lo], sp_raw[min(hi, m) - 1] + 1):
                if masked_raw[p] != "\n":
                    masked_raw[p] = " "
                    if blank_lit:
                        lit_raw[p] = " "

    directives: list[_DirectiveInfo] = []
    last_inc_end = 0
    cond_stack: list[tuple[int, int]] = []
    next_cid = 1
    bstack: list[tuple[str, tuple[tuple[int, int], ...]]] = []
    matching = {"}": "{", ")": "(", "]": "["}
    at_bol = True
    ml_cmt = False
    bol_sp = i = 0

    while i < m:
        ch = spliced[i]
        if ch == "\n":
            at_bol, ml_cmt, bol_sp, i = True, False, i + 1, i + 1
        elif ch in " \t\r\f\v":
            i += 1
        elif (cmt := _skip_comment(spliced, i)) is not None:
            if cmt[0] < 0:
                return None
            ml_cmt = ml_cmt or (cmt[1] and at_bol)
            _blank(i, cmt[0], blank_lit=True)
            i = cmt[0]
        elif at_bol and (ch == "#" or spliced[i : i + 2] == "%:"):
            hdr_len = 2 if ch == "%" else 1
            if ml_cmt or (pd := _scan_directive_tokens(spliced, i, hdr_len)) is None:
                return None
            kw, body, j = pd
            if kw in ("if", "ifdef", "ifndef"):
                csig = tuple(cond_stack)
                my_cid = next_cid
                cond_stack.append((my_cid, 0))
                next_cid += 1
            elif kw in ("elif", "elifdef", "elifndef"):
                if not cond_stack or cond_stack[-1][1] < 0:
                    return None
                my_cid = cond_stack[-1][0]
                cond_stack[-1] = (my_cid, cond_stack[-1][1] + 1)
                csig = tuple(cond_stack[:-1])
            elif kw == "else":
                if not cond_stack or cond_stack[-1][1] < 0 or body:
                    return None
                my_cid = cond_stack[-1][0]
                cond_stack[-1] = (my_cid, -1)
                csig = tuple(cond_stack[:-1])
            elif kw == "endif":
                if not cond_stack or body:
                    return None
                my_cid = cond_stack.pop()[0]
                csig = tuple(cond_stack)
            else:
                my_cid = 0
                csig = tuple(cond_stack)
            end_raw = (sp_raw[j] + 1) if (j < m and spliced[j] == "\n") else n_raw
            _blank(i, j, blank_lit=True)
            s_ln = source.count("\n", 0, sp_raw[i]) + 1
            e_ln = source.count("\n", 0, sp_raw[max(i, j - 1)]) + 1
            directives.append(
                _DirectiveInfo(kw, body, csig, my_cid, sp_raw[bol_sp], end_raw, s_ln, e_ln)
            )
            if kw in ("include", "include_next"):
                if not body:
                    return None
                last_inc_end = end_raw
            nxt = (j + 1) if (j < m and spliced[j] == "\n") else j
            at_bol, ml_cmt, bol_sp, i = True, False, nxt, nxt
        else:
            at_bol = False
            if (lit := _scan_cpp_literal(spliced, i)) is not None:
                end_l, kind = lit
                if kind == "err":
                    return None
                if kind == "raw":
                    _blank(i, end_l, blank_lit=False)
                    masked_raw[sp_raw[i]] = masked_raw[sp_raw[end_l - 1]] = '"'
                elif kind == "quote" and end_l - i > 2:
                    _blank(i + 1, end_l - 1, blank_lit=False)
                i = end_l
            else:
                if ch in "{([":
                    bstack.append((ch, tuple(cond_stack)))
                elif ch in "})]":
                    if not bstack or bstack[-1] != (matching[ch], tuple(cond_stack)):
                        return None
                    bstack.pop()
                i += 1

    if bstack or cond_stack:
        return None
    return _SourceAnalysis(
        "".join(masked_raw),
        "".join(lit_raw),
        last_inc_end,
        tuple(directives),
    )


def _stmt_shape_key(s: _ScannedStmt) -> tuple:
    return (*s[2:6], s.lit_tokens)


def _check_preprocessor_gates(
    pre_raw: str,
    pre_ana: _SourceAnalysis,
    post_raw: str,
    post_ana: _SourceAnalysis,
    pre_del: set[int],
    post_add: set[int],
    *,
    pre_scan: _StructureResult,
    post_scan: _StructureResult,
) -> Optional[str]:
    inc_kw = ("include", "include_next")
    pre_c = [d for d in pre_ana.directives if d.kw in _COND_DIRECTIVES]
    post_c = [d for d in post_ana.directives if d.kw in _COND_DIRECTIVES]

    def _remap_cond_seq(
        dirs: list[_DirectiveInfo],
    ) -> list[tuple[str, str, tuple[tuple[int, int], ...], int]]:
        cmap: dict[int, int] = {}

        def _mc(c: int) -> int:
            if c <= 0:
                return 0
            if c not in cmap:
                cmap[c] = len(cmap) + 1
            return cmap[c]

        return [
            (d.kw, d.norm_body, tuple((_mc(c), br) for c, br in d.cond_sig), _mc(d.cid))
            for d in dirs
        ]

    if _remap_cond_seq([d for d in pre_ana.directives if d.kw in inc_kw]) != _remap_cond_seq(
        [d for d in post_ana.directives if d.kw in inc_kw]
    ):
        return "native_include_topology_changed"
    if (pre_ana.last_include_end_raw or post_ana.last_include_end_raw) and (
        pre_raw[: pre_ana.last_include_end_raw] != post_raw[: post_ana.last_include_end_raw]
    ):
        return "native_include_topology_changed"

    if (
        _remap_cond_seq(pre_c) != _remap_cond_seq(post_c)
        or any(any(d.start_line <= ln <= d.end_line for ln in pre_del) for d in pre_c)
        or any(any(d.start_line <= ln <= d.end_line for ln in post_add) for d in post_c)
    ):
        return "native_preprocessor_changed"
    if (pre_c or post_c) and pre_scan is not None and post_scan is not None:

        def _line_csigs(
            cdirs: list[_DirectiveInfo], n_ln: int
        ) -> list[tuple[tuple[int, int], ...]]:
            out: list[tuple[tuple[int, int], ...]] = [()] * (n_ln + 1)
            stk: list[tuple[int, int]] = []
            cur, nid = 1, 0
            for d in cdirs:
                cs = tuple(stk)
                for k in range(cur, min(d.start_line, n_ln + 1)):
                    out[k] = cs
                if d.kw in ("if", "ifdef", "ifndef"):
                    nid += 1
                    stk.append((nid, 0))
                elif d.kw in ("elif", "elifdef", "elifndef") and stk:
                    stk[-1] = (stk[-1][0], stk[-1][1] + 1)
                elif d.kw == "else" and stk:
                    stk[-1] = (stk[-1][0], -1)
                elif d.kw == "endif" and stk:
                    stk.pop()
                cur = d.end_line + 1
            cs = tuple(stk)
            for k in range(cur, n_ln + 1):
                out[k] = cs
            return out

        pre_m_lns = pre_ana.masked_code.splitlines()
        post_m_lns = post_ana.masked_code.splitlines()
        pre_cs = _line_csigs(pre_c, len(pre_m_lns))
        post_cs = _line_csigs(post_c, len(post_m_lns))
        cfh = {h for *_, h in pre_scan.func_spans} & {h for *_, h in post_scan.func_spans}
        csk = {_stmt_shape_key(s) for s in pre_scan.stmts} & {
            _stmt_shape_key(s) for s in post_scan.stmts
        }
        if Counter((pre_cs[f], h) for f, *_, h in pre_scan.func_spans if h in cfh) != Counter(
            (post_cs[f], h) for f, *_, h in post_scan.func_spans if h in cfh
        ) or Counter(
            (pre_cs[s.start_line], sk) for s in pre_scan.stmts if (sk := _stmt_shape_key(s)) in csk
        ) != Counter(
            (post_cs[s.start_line], sk)
            for s in post_scan.stmts
            if (sk := _stmt_shape_key(s)) in csk
        ):
            return "native_preprocessor_changed"
        del_cs: dict[str, set[tuple[tuple[int, int], ...]]] = {}
        for dln in pre_del:
            if (
                1 <= dln <= len(pre_m_lns)
                and (dt := pre_m_lns[dln - 1].strip())
                and dt not in ("{", "}")
            ):
                del_cs.setdefault(dt, set()).add(pre_cs[dln])
        if any(
            1 <= aln <= len(post_m_lns)
            and (at := post_m_lns[aln - 1].strip()) in del_cs
            and post_cs[aln] not in del_cs[at]
            for aln in post_add
        ):
            return "native_preprocessor_changed"

    def _ordered_macro_and_abi_seq(ana: _SourceAnalysis) -> list[str]:
        seq: list[str] = []
        rm_map = {
            orig.start_raw: rm[2]
            for orig, rm in zip(ana.directives, _remap_cond_seq(list(ana.directives)))
        }
        for d in ana.directives:
            if d.kw in inc_kw or d.kw in _COND_DIRECTIVES:
                continue
            cs_tag = f"{rm_map.get(d.start_raw, ())!r}:span={d.end_line - d.start_line}"
            if d.kw in ("line", "error", "warning", "<non_ident>"):
                seq.append(f"{cs_tag}:{d.kw}:{d.norm_body}")
            elif d.kw == "pragma":
                if _UNSAFE_PRAGMA_RE.search(d.norm_body):
                    seq.append(f"{cs_tag}:pragma:{d.norm_body}")
            elif d.kw == "undef":
                seq.append(f"{cs_tag}:undef:{d.norm_body}")
            elif d.kw == "define":
                fn_like = bool(re.match(r"^[A-Za-z_]\w*\(", d.norm_body))
                seq.append(f"{cs_tag}:define:{int(fn_like)}:{d.norm_body}")
            elif d.kw:
                seq.append(f"{cs_tag}:other:{d.kw}:{d.norm_body}")
        return seq

    if _ordered_macro_and_abi_seq(pre_ana) != _ordered_macro_and_abi_seq(post_ana):
        return "native_preprocessor_changed"

    # Any `__LINE__` reference requires line numbers at every retained line to stay identical.
    if ("__LINE__" in pre_raw or "__LINE__" in post_raw) and pre_del != post_add:
        return "native_preprocessor_changed"

    # Guard against functions or declarations moving across `#define` / `#undef` / region `#pragma` boundaries.
    def _is_macro_boundary_dir(d: _DirectiveInfo) -> bool:
        return d.kw in ("define", "undef") or (
            d.kw == "pragma" and bool(_UNSAFE_PRAGMA_RE.search(d.norm_body))
        )

    pre_m_dirs = [d for d in pre_ana.directives if _is_macro_boundary_dir(d)]
    post_m_dirs = [d for d in post_ana.directives if _is_macro_boundary_dir(d)]
    if (pre_m_dirs or post_m_dirs) and pre_scan is not None and post_scan is not None:

        def _line_macro_epochs(mdirs: list[_DirectiveInfo], n_ln: int) -> list[int]:
            out = [0] * (n_ln + 2)
            cur, ep = 1, 0
            for md in mdirs:
                for k in range(cur, min(md.start_line, n_ln + 2)):
                    out[k] = ep
                ep += 1
                for k in range(md.start_line, min(md.end_line + 1, n_ln + 2)):
                    out[k] = ep
                cur = md.end_line + 1
            for k in range(cur, n_ln + 2):
                out[k] = ep
            return out

        pre_n_ln = len(pre_ana.masked_code.splitlines()) + 1
        post_n_ln = len(post_ana.masked_code.splitlines()) + 1
        pre_ep = _line_macro_epochs(pre_m_dirs, pre_n_ln)
        post_ep = _line_macro_epochs(post_m_dirs, post_n_ln)
        common_fh = {h for *_, h in pre_scan.func_spans} & {h for *_, h in post_scan.func_spans}
        common_sk = {_stmt_shape_key(s) for s in pre_scan.stmts} & {
            _stmt_shape_key(s) for s in post_scan.stmts
        }
        if Counter(
            (pre_ep[min(f, len(pre_ep) - 1)], h)
            for f, *_, h in pre_scan.func_spans
            if h in common_fh
        ) != Counter(
            (post_ep[min(f, len(post_ep) - 1)], h)
            for f, *_, h in post_scan.func_spans
            if h in common_fh
        ) or Counter(
            (pre_ep[min(s.start_line, len(pre_ep) - 1)], sk)
            for s in pre_scan.stmts
            if (sk := _stmt_shape_key(s)) in common_sk
        ) != Counter(
            (post_ep[min(s.start_line, len(post_ep) - 1)], sk)
            for s in post_scan.stmts
            if (sk := _stmt_shape_key(s)) in common_sk
        ):
            return "native_preprocessor_changed"
    return None


def _find_balanced(
    text: str, pos: int, open_c: str, close_c: str, *, guard_parens: bool = False
) -> int:
    depth = in_paren = 0
    for k in range(pos, len(text)):
        c = text[k]
        if guard_parens and c in "()":
            in_paren = max(0, in_paren + (1 if c == "(" else -1))
        elif not in_paren and c == open_c:
            depth += 1
        elif not in_paren and c == close_c:
            depth -= 1
            if depth == 0:
                return k + 1
    return -1


def _iter_depth0(text: str) -> Iterator[tuple[int, str]]:
    p = b = k = a = 0
    for i, ch in enumerate(text):
        if b == 0 and p == 0 and k == 0 and a == 0 and ch not in "({[<":
            yield i, ch
        if ch in "{}":
            b = max(0, b + (1 if ch == "{" else -1))
        elif b == 0:
            if ch in "()":
                p = max(0, p + (1 if ch == "(" else -1))
            elif ch in "[]":
                k = max(0, k + (1 if ch == "[" else -1))
            elif p == 0 and k == 0 and ch in "<>":
                a = max(0, a + (1 if ch == "<" else -1))


def _strip_paren_keywords(text: str, pattern: re.Pattern[str]) -> str:
    cur = text
    while m := pattern.search(cur):
        end_p = _find_balanced(cur, m.end() - 1, "(", ")")
        if end_p < 0:
            break
        repl = "decltype_t" if cur[m.start() :].startswith("decltype") else " "
        cur = cur[: m.start()] + repl + cur[end_p:]
    return cur


def _strip_leading_templates(text: str) -> str:
    cur = text.lstrip()
    while m := re.match(r"^template\s*<", cur):
        end_idx = _find_balanced(cur, m.end() - 1, "<", ">", guard_parens=True)
        if end_idx < 0:
            break
        cur = cur[end_idx:].lstrip()
    return cur


def _find_top_level_assign(text: str) -> int:
    norm = _OPERATOR_EQ_RE.sub(lambda m: "x" * len(m.group(0)), text)
    for i, ch in _iter_depth0(norm):
        if ch == "=" and not (
            (i > 0 and norm[i - 1] in "=!<>"[:4]) or (i + 1 < len(norm) and norm[i + 1] == "=")
        ):
            return i
    return -1


def _is_ce(stmt: str) -> bool:
    return bool(_CONSTEXPR_HEAD_RE.search(re.split(r"[=({]", stmt, maxsplit=1)[0]))


def _mask_braced_inits(text: str) -> str:
    out = list(text)
    paren = brace = 0
    seen_rparen = after_colon = False
    for i, ch in enumerate(text):
        if brace > 0:
            if ch in "{}":
                brace += 1 if ch == "{" else -1
                out[i] = "(" if ch == "{" else ")"
        elif ch == "(":
            paren += 1
        elif ch == ")" and paren > 0:
            paren -= 1
            seen_rparen = seen_rparen or (paren == 0)
        elif ch == ":" and paren == 0 and seen_rparen:
            if (i == 0 or text[i - 1] != ":") and (i + 1 >= len(text) or text[i + 1] != ":"):
                after_colon = True
        elif ch == "{" and (paren > 0 or after_colon):
            brace, out[i] = 1, "("
    return "".join(out)


def _match_type_header(header: str) -> Optional[tuple[str, bool]]:
    s = _strip_paren_keywords(
        _strip_leading_templates(_ACCESS_PREFIX_RE.sub("", header.strip())),
        _ALIGNAS_KW_RE,
    )
    if (m := _TYPE_BODY_HEADER_RE.match(s)) is None:
        return None
    head = re.sub(r"\bfinal\b", " ", re.split(r"(?<!:):(?!:)", m.group(1), maxsplit=1)[0])
    while (nxt := re.sub(r"<[^<>]*>", "", head)) != head:
        head = nxt
    if "<" in head or ">" in head:
        return None
    ids = _IDENT_TOKEN_RE.findall(head)
    return (ids[0] if ids else "", bool(re.match(r"^typedef\b", s))) if len(ids) <= 1 else None


def _split_top_level_paren(text: str) -> Optional[tuple[str, str, str]]:
    angle = 0
    for i, ch in enumerate(text):
        if ch in "<>":
            angle = max(0, angle + (1 if ch == "<" else -1))
        elif ch == "(" and angle == 0:
            end_p = _find_balanced(text, i, "(", ")")
            if end_p < 0:
                return None
            return (
                text[:i].strip(),
                text[i + 1 : end_p - 1].strip(),
                text[end_p:].strip(),
            )
    return None


def _split_top_level_commas(text: str) -> list[str]:
    cuts = [-1, *(i for i, ch in _iter_depth0(text) if ch == ","), len(text)]
    return [text[cuts[k] + 1 : cuts[k + 1]].strip() for k in range(len(cuts) - 1)]


def _is_strict_function_signature(
    raw_decl: str, scope_kind: str, enclosing_type: str, is_definition: bool
) -> tuple[bool, bool]:
    if _REGISTRATION_OR_CTOR_RE.search(raw_decl):
        return False, False
    decl = _ACCESS_PREFIX_RE.sub("", _mask_braced_inits(raw_decl).strip())
    if re.search(r'\bextern\s*"', decl):
        if not is_definition:
            return False, False
        decl = re.sub(r'^\s*extern\s*"[^"]*"\s*', "", decl).strip()
    if not is_definition and scope_kind == "type":
        decl = _SPECIAL_MEMBER_EQ_RE.sub("", decl).rstrip()
    is_explicit_inst = bool(re.match(r"^template\s+(?!<)", decl))
    if is_explicit_inst and not _CUDA_DEVICE_SPEC_RE.search(decl):
        return False, False
    is_inst = is_explicit_inst or bool(re.match(r"^extern\s+template\s+(?!<)", decl))
    decl = (
        re.sub(r"^(?:extern\s+)?template\s+", "", decl, count=1).strip()
        if is_inst
        else _strip_leading_templates(decl)
    )
    if "{" in decl or "}" in decl or _find_top_level_assign(decl) >= 0:
        return False, False
    decl = _strip_paren_keywords(decl, _SPEC_PAREN_KW_RE)
    decl = _ARRAY_RET_DECL_RE.sub(
        r"\1", _OPERATOR_ANGLE_RE.sub("op_c", _OPERATOR_CALL_RE.sub("op_f", decl))
    )
    if (parts := _split_top_level_paren(decl)) is None:
        return False, False
    pre_p, inner_p, post_p = parts
    if not pre_p or "(" in pre_p or ")" in pre_p or post_p.startswith("("):
        return False, False

    bare = _CTOR_SPEC_RE.sub(" ", pre_p).strip()
    is_cdtor = bool(
        scope_kind == "type" and enclosing_type and bare in (enclosing_type, f"~{enclosing_type}")
    )
    if not is_cdtor and "::" in bare:
        stripped_b: list[str] = []
        ang_d = 0
        for ch_b in bare:
            if ch_b == "<":
                ang_d += 1
            elif ch_b == ">" and ang_d > 0:
                ang_d -= 1
            elif ang_d == 0:
                stripped_b.append(ch_b)
        segs = [s.strip() for s in "".join(stripped_b).split("::") if s.strip()]
        cls_b = (
            _IDENT_TOKEN_RE.findall(segs[-2])[-1]
            if (len(segs) >= 2 and _IDENT_TOKEN_RE.findall(segs[-2]))
            else ""
        )
        is_cdtor = bool(cls_b and segs[-1] in (cls_b, f"~{cls_b}"))

    if is_definition and is_cdtor and ":" in post_p:
        qp, ip = post_p.split(":", 1)
        if (qp.strip() and not _FUNC_QUAL_TAIL_RE.match(qp.strip())) or not ip.rstrip().endswith(
            ")"
        ):
            return False, False
    elif not _FUNC_QUAL_TAIL_RE.match(post_p):
        return False, False

    if not is_cdtor and "::" not in bare and not re.search(r"\boperator\b", bare):
        toks = _IDENT_TOKEN_RE.findall(bare)
        if len(toks) < 2 and not (toks and ("*" in bare or "&" in bare)):
            return False, False

    if not is_definition:
        if scope_kind == "ns" and re.match(r"^\s*(?:static|inline)\b", decl):
            return False, False
        for rp in _split_top_level_commas(inner_p) if (inner_p and inner_p != "void") else ():
            if rp != "...":
                lhs = rp.split("=", 1)[0].strip()
                nt = re.sub(r"<[^<>]*>", "", lhs)
                if (
                    not lhs
                    or "=" in rp
                    or re.match(r"^[0-9\"'+\-*&!~\[\{]", lhs)
                    or re.search(r"\b(?:sizeof|alignof|new|delete)\b", lhs)
                    or any(c in nt for c in ("(", ".", "->", "["))
                    or re.search(r"[+\-/%?!~|]", nt)
                    or (not is_inst and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_:]*", lhs))
                ):
                    return False, False
    return True, is_cdtor


def _classify_nonstatic_data_member(
    clean_member: str, *, after_inline_type: bool = False
) -> Optional[bool]:
    body = _ACCESS_PREFIX_RE.sub("", clean_member).strip()
    if not body or (
        re.search(r"\b(?:class|struct|union|enum)\b", body)
        and ("{" in body or "}" in body or after_inline_type)
    ):
        return None
    no_spec = _strip_paren_keywords(body, _SPEC_PAREN_KW_RE)
    if ";" in no_spec:
        return None
    decls = _split_top_level_commas(no_spec)
    if not decls or any(not d for d in decls):
        return None
    has_def = False
    for idx_d, item in enumerate(decls):
        eq_pos = _find_top_level_assign(item)
        has_brace = "{" in item
        has_def = has_def or (eq_pos >= 0) or has_brace
        if eq_pos >= 0:
            head = item[:eq_pos].strip()
        elif has_brace:
            if "}" not in item or item[item.rfind("}") + 1 :].strip():
                return None
            head = item[: item.find("{")].strip()
        else:
            head = item
        no_bit = re.split(r"(?<!:):(?!:)", head, maxsplit=1)[0].strip()
        hnorm = re.sub(r"\(\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*\([^()]*\)", r"\1", no_bit)
        ids = _IDENT_TOKEN_RE.findall(hnorm)
        need2 = idx_d == 0 and not after_inline_type and ":" not in item
        if any(c in hnorm for c in "(){}") or len(ids) < (2 if need2 else 1):
            return None
    return has_def


def _classify_stmt(
    scope_kind: str, enclosing_type: str, stmt: str
) -> tuple[Optional[str], Optional[bool]]:
    if stmt.startswith("__unrecognized_block__ "):
        return "unrecognized_or_registration_block", None
    if _REGISTRATION_OR_CTOR_RE.search(stmt):
        return "registration_or_attribute", None
    if re.search(r"\bthread_local\b", stmt):
        return "thread_local_state", None
    if stmt.startswith("__empty_type__ "):
        return None, None
    if stmt.startswith("__enum_body__ "):
        return "top_level_enum_changed", None
    if stmt.startswith(("__type_instance__ ", "__constexpr_type_instance__ ")):
        is_ce_tag = stmt.startswith("__constexpr_type_instance__ ")
        tail = stmt.split(" ", 1)[1]
        ok_ce = (
            (is_ce_tag or _is_ce(tail)) and '"' not in tail and not re.search(r"\bextern\b", tail)
        )
        if scope_kind == "ns":
            return (None if ok_ce else "top_level_variable_definition"), None
        if re.search(r"\bstatic\b", tail):
            return (None if ok_ce else "in_class_static_initializer"), None
        res = _classify_nonstatic_data_member(tail, after_inline_type=True)
        return (None if res is not None else "in_class_macro_or_ambiguous_decl"), res

    cm = _ACCESS_PREFIX_RE.sub("", stmt).strip() if scope_kind == "type" else stmt
    if not cm:
        return None, None
    has_eq_or_brace = _find_top_level_assign(cm) >= 0 or "{" in cm
    if re.match(r"^friend\b", cm):
        return ("in_class_macro_or_ambiguous_decl" if has_eq_or_brace else None), None
    if scope_kind == "ns" and re.search(r'\bextern\s*"', cm):
        return "extern_linkage_changed", None
    is_fn, _ = _is_strict_function_signature(cm, scope_kind, enclosing_type, False)
    if (
        (_SAFE_NS_STMT_RE.match(cm) and "{" not in cm)
        or (
            scope_kind == "ns"
            and re.match(r"^\s*extern\b", cm)
            and not has_eq_or_brace
            and "(" not in cm
            and not _is_ce(cm)
        )
        or is_fn
    ):
        return None, None
    if _is_ce(cm):
        bad = (
            '"' in cm
            or bool(re.search(r"\bextern\b", cm))
            or ("(" in cm and scope_kind != "func")
            or bool(re.search(r"\b(?:class|struct|union|enum)\b", cm) and "{" in cm)
        )
        return ("unclassified_nested_type" if bad else None), None
    if scope_kind == "type":
        if re.search(r"\bstatic\b", cm):
            bad = has_eq_or_brace or "(" in cm or bool(re.search(r"\binline\b", cm))
            return ("in_class_static_initializer" if bad else None), None
        res = _classify_nonstatic_data_member(cm)
        return (None if res is not None else "in_class_macro_or_ambiguous_decl"), res
    return (
        "top_level_dynamic_initializer" if has_eq_or_brace else "top_level_variable_or_macro"
    ), None


class _ScannedStmt(NamedTuple):
    start_line: int
    end_line: int
    scope_kind: str
    enclosing_type: str
    scope_path: tuple[str, ...]
    stmt: str
    lit_tokens: tuple[str, ...]
    unsafe_reason: Optional[str]


class _StructureResult(NamedTuple):
    in_func_body: list[bool]
    unsafe_block_lines: set[int]
    extern_lines: set[int]
    extern_func_sigs: list[tuple[str, ...]]
    stmts: list[_ScannedStmt]
    func_spans: list[tuple[int, int, int, str]]
    type_members: dict[tuple[str, ...], list[tuple[tuple[str, ...], bool]]]
    type_cdtors: dict[tuple[str, ...], list[tuple[str, ...]]]
    uncertain_types: set[tuple[str, ...]]


def _scan_cpp_structure(masked_source: str, lit_src: str) -> _StructureResult:
    """Single-pass structural scanner over masked source with raw-aligned literal spans."""
    lines = masked_source.splitlines(keepends=True)
    in_func = [False] * (len(lines) + 2)
    unsafe_lns: set[int] = set()
    ext_lns: set[int] = set()
    ext_fsigs: list[tuple[str, ...]] = []
    stmts: list[_ScannedStmt] = []
    fspans: list[tuple[int, int, int, str]] = []
    tmembers: dict[tuple[str, ...], list[tuple[tuple[str, ...], bool]]] = {}
    tcdtors: dict[tuple[str, ...], list[tuple[str, ...]]] = {}
    uncertain_t: set[tuple[str, ...]] = set()
    loc = [ln_i for ln_i, txt in enumerate(lines, start=1) for _ in txt]
    if not loc:
        return _StructureResult(
            in_func,
            unsafe_lns,
            ext_lns,
            ext_fsigs,
            stmts,
            fspans,
            tmembers,
            tcdtors,
            uncertain_t,
        )

    clean = _TRTLLM_NS_MACRO_RE.sub(lambda m: " " * len(m.group(0)), masked_source)
    n_clean = len(clean)
    stack: list[tuple[str, str, int, str, int]] = []
    anon_n = ns_n = st = pdepth = 0
    ck = ""
    cce = False
    ctk: Optional[tuple[str, ...]] = None

    def _nonws(lo: int, hi: int) -> int:
        k, lim = lo, min(hi, n_clean)
        while k < lim and clean[k].isspace():
            k += 1
        return k

    def _ends_in_named_scope_header(end: int) -> bool:
        k = end - 1
        while k >= st and clean[k] not in ";{}()":
            k -= 1
        if k < st or clean[k] not in ";{}":
            return False
        tail = clean[k:end].rstrip()
        return bool(_NAMESPACE_OR_EXTERN_RE.search(tail) or _ENUM_HEADER_RE.search(tail))

    def _scope() -> tuple[str, str]:
        return (stack[-1][0], stack[-1][1]) if stack else ("ns", "")

    def _spath() -> tuple[str, ...]:
        return tuple(e[3] for e in stack if e[3])

    def _mark_uncertain(sp: tuple[str, ...]) -> None:
        for k in range(1, len(sp) + 1):
            if sp[k - 1].startswith("type:"):
                uncertain_t.add(sp[:k])

    def _strip_access_toks(toks: tuple[str, ...]) -> tuple[str, ...]:
        while toks[1:2] == (":",) and toks[0] in ("public", "private", "protected"):
            toks = toks[2:]
        return toks

    def _reset(pos: int) -> None:
        nonlocal st, ck, cce, ctk
        st, ck, cce, ctk = pos, "", False, None

    def _emit(
        lo: int, hi: int, sk: str, stn: str, txt: str, sln: Optional[int] = None
    ) -> tuple[tuple[str, ...], Optional[bool]]:
        nw = _nonws(lo, hi + 1)
        s_l = sln if sln is not None else loc[min(nw, n_clean - 1)]
        span = re.sub(r"\\\r?\n", "", lit_src[nw : hi + 1])
        toks = tuple(m.group(0) for m in _CPP_LEX_TOKEN_RE.finditer(span))
        u_tag, m_def = _classify_stmt(sk, stn, txt)
        e_l = loc[min(hi, n_clean - 1)]
        sp = _spath()
        if sk == "type" and u_tag is not None:
            _mark_uncertain(sp)
        stmts.append(_ScannedStmt(s_l, e_l, sk, stn, sp, txt, toks, u_tag))
        return toks, m_def

    for idx, ch in enumerate(clean):
        if ch == "(":
            pdepth += 1
        elif ch == ")":
            pdepth = max(0, pdepth - 1)
            if pdepth == 0 and _scope()[0] in ("ns", "type"):
                cand, pk = clean[st : idx + 1].strip(), _nonws(idx + 1, n_clean)
                if (
                    re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*\s*\([^;{}]*\)", cand)
                    and "\n" in clean[idx + 1 : pk]
                    and (pk >= n_clean or clean[pk] not in "{;(,:.")
                ):
                    _emit(st, idx, *_scope(), cand)
                    _reset(idx + 1)
        elif pdepth > 0:
            continue
        elif ch == "{":
            ln = loc[idx]
            pk, ptn = _scope()
            if pk in ("func", "enum", "expr_brace", "inner"):
                stack.append(("func" if pk == "func" else "inner", "", ln, "", 0))
                continue
            hdr_nw = _nonws(st, idx + 1)
            hdr_ln = loc[min(hdr_nw, n_clean - 1)]
            if hdr_nw < idx and clean[hdr_nw] == "{" and not _ends_in_named_scope_header(idx):
                stack.append(("expr_brace", "", hdr_ln, "", 0))
                continue
            hdr = clean[st:idx].strip()
            if pk == "ns" and _NAMESPACE_OR_EXTERN_RE.search(hdr):
                is_ext = bool(_EXTERN_BLOCK_RE.search(hdr))
                if is_ext:
                    ext_lns.update(range(hdr_ln, ln + 1))
                    lbl = 'extern:"C"'
                else:
                    nids = [
                        t for t in _IDENT_TOKEN_RE.findall(hdr) if t not in ("inline", "namespace")
                    ]
                    ns_n += 0 if nids else 1
                    lbl = f"ns:{'::'.join(nids)}" if nids else f"ns:<anon#{ns_n}>"
                stack.append(("ns", "", ln, lbl, int(is_ext)))
                _reset(idx + 1)
            elif _ENUM_HEADER_RE.search(hdr):
                ek = "typedef_enum" if re.search(r"\btypedef\b", hdr) else "enum"
                stack.append((ek, hdr, ln, str(idx + 1), int(_is_ce(hdr))))
                _reset(idx + 1)
            elif (th := _match_type_header(hdr)) is not None:
                tn, has_td = th
                anon_n += 0 if tn else 1
                lbl = f"type:{tn}" if tn else f"type:<anon#{anon_n}>"
                tk_new = (*_spath(), lbl)
                thdr_toks = tuple(
                    m.group(0)
                    for m in _CPP_LEX_TOKEN_RE.finditer(
                        re.sub(r"\\\r?\n", "", lit_src[_nonws(st, idx) : idx])
                    )
                )
                tmembers.setdefault(tk_new, [])
                tcdtors.setdefault(tk_new, []).append(("__type_header__", *thdr_toks))
                stack.append(("type", tn, ln, lbl, int(has_td or _is_ce(hdr))))
                _reset(idx + 1)
            elif (fn_chk := _is_strict_function_signature(hdr, pk, ptn, True))[0]:
                nw_h = _nonws(st, idx)
                htoks = tuple(
                    m.group(0)
                    for m in _CPP_LEX_TOKEN_RE.finditer(re.sub(r"\\\r?\n", "", lit_src[nw_h:idx]))
                )
                if re.search(r'\bextern\s*"', hdr):
                    ext_fsigs.append((*_spath(), *_strip_access_toks(htoks)))
                if pk == "type" and fn_chk[1]:
                    # Record constructor signature before `:` member-init list
                    sig_toks = _strip_access_toks(htoks)
                    p_d = 0
                    cut_i = len(sig_toks)
                    for ti, tk_s in enumerate(sig_toks):
                        if tk_s == "(":
                            p_d += 1
                        elif tk_s == ")" and p_d > 0:
                            p_d -= 1
                        elif tk_s == ":" and p_d == 0:
                            cut_i = ti
                            break
                    tcdtors.setdefault(_spath(), []).append(sig_toks[:cut_i])
                sp_pfx = "::".join(s for s in _spath() if not s.startswith("ns:<anon#"))
                ws_hdr = re.sub(r"\s+", " ", hdr).strip()
                norm_hdr = f"{ws_hdr} || {sp_pfx}::{' '.join(htoks)}"
                if any("<anon#" in s for s in _spath()):
                    norm_hdr = f"__anon_ns__ {norm_hdr}"
                elif sp_pfx:
                    norm_hdr = f"__scoped__ {sp_pfx} {norm_hdr}"
                if fn_chk[1]:
                    norm_hdr = f"__cdtor_def__ {norm_hdr}"
                if pk == "type" and "__anon_ns__ " not in norm_hdr:
                    norm_hdr = f"__in_class_method__ {norm_hdr}"
                stack.append(("func", norm_hdr, ln, "", hdr_ln))
                _reset(idx + 1)
            else:
                stack.append(("expr_brace", "", hdr_ln, "", 0))
        elif ch == "}":
            end_ln = loc[idx]
            sk, stn = _scope()
            if sk in ("ns", "type") and ck not in _CLOSED_TYPE_KINDS:
                rem = clean[st:idx].strip()
                if rem and not _ACCESS_PREFIX_RE.fullmatch(rem + " "):
                    _emit(st, idx - 1, sk, stn, rem)
            c_k, c_hdr, o_ln, c_lbl, c_flg = stack.pop() if stack else ("ns", "", end_ln, "", 0)
            ok, otn = _scope()
            if ok not in ("ns", "type"):
                continue
            if c_k == "func":
                for fln in range(o_ln + 1, end_ln):
                    in_func[fln] = True
                fspans.append((c_flg or o_ln, o_ln, end_ln, c_hdr))
                _reset(idx + 1)
            elif c_k == "ns":
                if c_flg:
                    ext_lns.add(end_ln)
                _reset(idx + 1)
            elif c_k in ("type", "enum", "typedef_enum"):
                if c_k in ("enum", "typedef_enum") and c_lbl.isdigit():
                    eb_lo = int(c_lbl)
                    _emit(
                        eb_lo,
                        max(eb_lo, idx - 1),
                        ok,
                        otn,
                        f"__enum_body__ {c_hdr} {clean[eb_lo:idx]}",
                        o_ln,
                    )
                ctk = (*_spath(), c_lbl) if c_k == "type" else None
                ck = ("typedef_type" if c_flg else "type") if c_k == "type" else c_k
                cce, st = bool(c_flg), idx + 1
            elif c_k == "expr_brace":
                pk = _nonws(idx + 1, n_clean)
                if pk < n_clean and clean[pk] in ";(,.{":
                    if ck not in _CLOSED_TYPE_KINDS:
                        ck = "expr_brace"
                else:
                    unsafe_lns.update(range(o_ln, end_ln + 1))
                    blk = f"__unrecognized_block__ {clean[st : idx + 1].strip()}"
                    _emit(st, idx, ok, otn, blk, o_ln)
                    _reset(idx + 1)
        elif ch == ";":
            sk, stn = _scope()
            if sk not in ("ns", "type"):
                continue
            raw = clean[st:idx].strip()
            if ck in _CLOSED_TYPE_KINDS:
                pure_td = (
                    ck in ("typedef_type", "typedef_enum")
                    and _find_top_level_assign(raw) < 0
                    and "{" not in raw
                )
                if raw and not pure_td:
                    tag = "__constexpr_type_instance__ " if cce else "__type_instance__ "
                    dtoks, mdef = _emit(st, idx - 1, sk, stn, f"{tag}{raw}")
                    if ctk in uncertain_t and sk == "type":
                        _mark_uncertain(_spath())
                    if mdef is not None:
                        pm = tmembers.get(ctk or (), ())
                        nt = tuple(t for mt, _ in pm for t in (*mt, ";"))
                        has_d = mdef or any(hd for _, hd in pm)
                        tmembers.setdefault(_spath(), []).append(
                            (("__inline_type__", *nt, *dtoks), has_d)
                        )
                elif ctk is not None and not tmembers.get(ctk):
                    _emit(idx, idx, sk, stn, f"__empty_type__ {'::'.join(ctk)}")
            elif raw:
                mtoks, mdef = _emit(st, idx - 1, sk, stn, raw)
                if sk == "type":
                    cm_raw = _ACCESS_PREFIX_RE.sub("", raw).strip()
                    fn_d, is_cd = _is_strict_function_signature(cm_raw, "type", stn, False)
                    if fn_d and is_cd:
                        tcdtors.setdefault(_spath(), []).append(_strip_access_toks(mtoks))
                if mdef is not None:
                    tmembers.setdefault(_spath(), []).append((_strip_access_toks(mtoks), mdef))
            _reset(idx + 1)

    sk, stn = _scope()
    if sk in ("ns", "type") and st < n_clean:
        rem = clean[st:].strip()
        if rem and not _ACCESS_PREFIX_RE.fullmatch(rem + " "):
            _emit(st, n_clean - 1, sk, stn, rem)

    return _StructureResult(
        in_func,
        unsafe_lns,
        ext_lns,
        ext_fsigs,
        stmts,
        fspans,
        tmembers,
        tcdtors,
        uncertain_t,
    )


_TU_HOST_INLINE_RE = re.compile(
    r"\b(?:inline|constexpr|consteval|__in_class_method__)\b|^\s*template\s*<\s*>"
)
_CUDA_DEVICE_SPEC_RE = re.compile(r"\b__(?:device|global)__\b")


def _has_unsafe_top_level_or_binding_change(
    pre_scan: _StructureResult,
    post_scan: _StructureResult,
    raw_diff: str,
    pre_del: set[int],
    post_add: set[int],
    *,
    weak_hooks: frozenset[str],
    is_tu_file: bool = False,
    pre_masked: str = "",
    post_masked: str = "",
    pre_raw: str = "",
    post_raw: str = "",
    defined_macros: frozenset[str] = frozenset(),
) -> Optional[str]:
    for line in raw_diff.splitlines():
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
            body = line[1:]
            if _REGISTRATION_OR_CTOR_RE.search(body) or _ASM_ELF_DIRECTIVE_RE.search(body):
                return "registration_or_attribute"
            for tok in _IDENT_TOKEN_RE.findall(body) if weak_hooks else ():
                if tok in weak_hooks:
                    return f"weak_symbol_override:{tok}"

    pre_fhdrs = [fhdr for _, _, _, fhdr in pre_scan.func_spans]
    post_fhdrs = [fhdr for _, _, _, fhdr in post_scan.func_spans]
    if not is_tu_file:
        if pre_fhdrs != post_fhdrs or [_stmt_shape_key(s) for s in pre_scan.stmts] != [
            _stmt_shape_key(s) for s in post_scan.stmts
        ]:
            return "header_non_body_or_signature_changed"
        if (
            pre_scan.type_members != post_scan.type_members
            or pre_scan.type_cdtors != post_scan.type_cdtors
            or pre_scan.uncertain_types
            or post_scan.uncertain_types
        ):
            return "non_static_member_or_default_changed"
    elif Counter(pre_fhdrs) != Counter(post_fhdrs):
        pre_r_lns = pre_raw.splitlines()
        post_r_lns = post_raw.splitlines()
        if any(
            1 <= ln <= len(pre_r_lns) and ("/*" in pre_r_lns[ln - 1] or "*/" in pre_r_lns[ln - 1])
            for ln in pre_del
        ) or any(
            1 <= ln <= len(post_r_lns)
            and ("/*" in post_r_lns[ln - 1] or "*/" in post_r_lns[ln - 1])
            for ln in post_add
        ):
            return "comment_delimiter_changed_scope"
        diff_hdrs = set((Counter(pre_fhdrs) - Counter(post_fhdrs)).elements()) | set(
            (Counter(post_fhdrs) - Counter(pre_fhdrs)).elements()
        )
        for dh in diff_hdrs:
            dm = dh.split(" || ", 1)[0]
            if not (
                "__anon_ns__ " in dm
                or re.search(r"\bstatic\b", dm)
                or _CUDA_DEVICE_SPEC_RE.search(dm)
            ):
                return "top_level_function_signature_changed"

    reg_blk_calls: set[str] = set()
    if is_tu_file and (pre_scan.unsafe_block_lines or post_scan.unsafe_block_lines):
        for r_txt, u_lns in (
            (pre_masked, pre_scan.unsafe_block_lines),
            (post_masked, post_scan.unsafe_block_lines),
        ):
            r_lines = r_txt.splitlines()
            for uln in u_lns:
                if 1 <= uln <= len(r_lines):
                    reg_blk_calls.update(
                        re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", r_lines[uln - 1])
                    )

    for scan, lns, m_src in (
        (pre_scan, pre_del, pre_masked),
        (post_scan, post_add, post_masked),
    ):
        m_lines = m_src.splitlines() if m_src else []
        if not is_tu_file and m_lines:
            for ln in lns:
                if 1 <= ln <= len(m_lines) and m_lines[ln - 1].strip():
                    if not any(fbo <= ln <= fhi for _flo, fbo, fhi, _ in scan.func_spans):
                        return "header_outside_function_body"
        for flo, fbo, fhi, fhdr in scan.func_spans:
            if any(flo <= ln <= fhi for ln in lns):
                hdr_mask = fhdr.split(" || ", 1)[0]
                if "__cdtor_def__ " in hdr_mask or re.search(r"\boperator\b", hdr_mask):
                    return "ctor_or_dtor_changed"
                if not is_tu_file and re.search(r"\b(?:constexpr|consteval)\b", hdr_mask):
                    return "header_constexpr_function_changed"
                hdr_pre = hdr_mask.split("(", 1)[0]
                hdr_bare = re.sub(
                    r"^(?:__scoped__\s+\S+\s+|__(?:anon_ns|cdtor_def|in_class_method)__\s+)+",
                    "",
                    hdr_pre,
                )
                no_ang, ad = [], 0
                for ch_a in hdr_bare:
                    if ch_a == "<":
                        ad += 1
                    elif ch_a == ">" and ad > 0:
                        ad -= 1
                    elif ad == 0:
                        no_ang.append(ch_a)
                hdr_no_ang = "".join(no_ang)
                is_free_tmpl = bool(
                    re.search(r"\btemplate\s*<", hdr_bare)
                    and (
                        re.search(r"^\s*template\s*<\s*>", hdr_bare)
                        or not re.search(r"::\s*[A-Za-z_~][A-Za-z0-9_]*\s*$", hdr_no_ang)
                    )
                )
                if (
                    is_tu_file
                    and (_TU_HOST_INLINE_RE.search(hdr_mask) or is_free_tmpl)
                    and "__anon_ns__ " not in hdr_mask
                    and not re.search(r"\bstatic\b", hdr_bare)
                    and (not _CUDA_DEVICE_SPEC_RE.search(hdr_bare) or "__host__" in hdr_bare)
                ):
                    return "tu_host_inline_function"
                fn_toks = _IDENT_TOKEN_RE.findall(hdr_bare)
                fn_leaf = fn_toks[-1] if fn_toks else ""
                if fn_leaf and fn_leaf in reg_blk_calls:
                    return "registration_helper_changed"
                if not is_tu_file:
                    if fn_leaf and any(
                        fn_leaf in s.lit_tokens
                        for sc in (pre_scan, post_scan)
                        for s in sc.stmts
                        if "=" in s.stmt or "{" in s.stmt
                    ):
                        return "header_nsdmi_callee_changed"
                    if m_lines and re.search(
                        r"\b(?:class|struct|union)\b\s*[A-Za-z0-9_:]*\s*\{",
                        "\n".join(m_lines[max(0, fbo - 1) : fhi]),
                    ):
                        return "header_local_type_changed"
                elif defined_macros and fn_leaf in defined_macros:
                    return "macro_spelled_function"
                for tok in _IDENT_TOKEN_RE.findall(hdr_mask) if weak_hooks else ():
                    if tok in weak_hooks:
                        return f"weak_symbol_override:{tok}"

    if (
        (pre_scan.extern_lines & pre_del)
        or (post_scan.extern_lines & post_add)
        or Counter(pre_scan.extern_func_sigs) != Counter(post_scan.extern_func_sigs)
    ):
        return "extern_linkage_changed"
    if (
        (pre_scan.unsafe_block_lines & pre_del)
        or (post_scan.unsafe_block_lines & post_add)
        or len(pre_scan.unsafe_block_lines) != len(post_scan.unsafe_block_lines)
    ):
        return "registration_block"

    pre_cnt = Counter(s[2:7] for s in pre_scan.stmts)
    post_cnt = Counter(s[2:7] for s in post_scan.stmts)
    pre_out_lns = {
        ln
        for ln in pre_del
        if 0 < ln < len(pre_scan.in_func_body) and not pre_scan.in_func_body[ln]
    }
    post_out_lns = {
        ln
        for ln in post_add
        if 0 < ln < len(post_scan.in_func_body) and not post_scan.in_func_body[ln]
    }
    has_non_func_change = (pre_cnt != post_cnt) or bool(pre_out_lns or post_out_lns)
    for scan, out_lns, own_c, other_c, is_pre in (
        (pre_scan, pre_out_lns, pre_cnt, post_cnt, True),
        (post_scan, post_out_lns, post_cnt, pre_cnt, False),
    ):
        for s in scan.stmts:
            delta = own_c[s[2:7]] > other_c[s[2:7]]
            if delta or any(s.start_line <= ln <= s.end_line for ln in out_lns):
                for tok in s.lit_tokens if weak_hooks else ():
                    if tok in weak_hooks:
                        return f"weak_symbol_override:{tok}"
                if (
                    is_tu_file
                    and defined_macros
                    and re.search(r"\b(?:extern|inline)\b", s.stmt)
                    and (set(_IDENT_TOKEN_RE.findall(s.stmt)) & defined_macros)
                ):
                    return "macro_spelled_extern_decl"
                if s.unsafe_reason is not None:
                    is_del = is_pre and (not post_add or delta)
                    return (
                        "deleted_top_level_initializer_or_registration"
                        if is_del
                        else s.unsafe_reason
                    )
            elif has_non_func_change and s.unsafe_reason is not None:
                return s.unsafe_reason

    for tk in sorted(set(pre_scan.type_cdtors) | set(post_scan.type_cdtors)):
        if tk in pre_scan.type_cdtors and tk in post_scan.type_cdtors:
            if pre_scan.type_cdtors[tk] != post_scan.type_cdtors[tk]:
                return "ctor_or_dtor_changed"

    if is_tu_file:

        def _slot_sig(mtoks: tuple[str, ...]) -> tuple[str, ...]:
            out_t, bd = [], 0
            for t in mtoks:
                if t == "[":
                    bd += 1
                elif t == "]" and bd > 0:
                    bd -= 1
                elif bd == 0:
                    out_t.append(t)
            return tuple(out_t)

        for tk in sorted(set(pre_scan.type_members) | set(post_scan.type_members)):
            in_pre, in_post = tk in pre_scan.type_members, tk in post_scan.type_members
            uncertain = tk in pre_scan.uncertain_types or tk in post_scan.uncertain_types
            if in_pre and in_post:
                if pre_scan.type_cdtors.get(tk) != post_scan.type_cdtors.get(tk):
                    return "ctor_or_dtor_changed"
                pre_m, post_m = pre_scan.type_members[tk], post_scan.type_members[tk]
                if pre_m != post_m and (
                    uncertain
                    or any(hd for _, hd in pre_m)
                    or any(hd for _, hd in post_m)
                    or [_slot_sig(m) for m, _ in pre_m] != [_slot_sig(m) for m, _ in post_m]
                ):
                    return "non_static_member_or_default_changed"
            elif uncertain or any(
                hd for _, hd in (post_scan if in_post else pre_scan).type_members[tk]
            ):
                return "non_static_member_default_changed"
    return None


def select_native_files_with_meta(
    native_files: list[str],
    diffs: dict[str, str],
    *,
    db: TouchDB,
    read_source: Callable[[str], str | None],
    drift_files: Optional[Iterable[str]] = None,
) -> tuple[set[str], set[str], Optional[str]]:
    """Audit changed native files and return `(impacted_stage_tests, matched_files, decline_reason)`."""
    if not db.has_native_file_v1():
        return (
            set(),
            set(),
            "native_db_unavailable: TouchDB has no file-v2 native records",
        )
    if drift_files is None or isinstance(drift_files, (str, bytes, bytearray, Mapping)):
        return set(), set(), "native_db_drift_conflict: unverified drift"
    for raw_g in drift_files:
        if not isinstance(raw_g, str) or not raw_g.strip():
            return set(), set(), "native_db_drift_conflict: malformed drift path"
        if not is_harmless_native_drift_path(raw_g):
            return set(), set(), f"native_db_drift_conflict: {raw_g}"

    known_files = db.known_native_files()
    dlopen_files = db.native_dlopen_initializer_files()
    weak_hooks = db.native_weak_hook_symbols()
    impacted: set[str] = set()
    matched_files: set[str] = set()

    for path in native_files:
        cf = canon(path)
        if cf in dlopen_files:
            return set(), set(), f"native_dlopen_initializer: {path}"
        if (mv2_family := mv2_family_for_native_path(cf)) is not None:
            raw_mv2_d = diffs.get(path) or ""
            if (err := check_native_file_auditable(path, raw_mv2_d, read_source)) is not None:
                return set(), set(), err
            mv2_post = read_source(path)
            if mv2_post is None:
                return set(), set(), f"native_no_diff: {path}"
            mv2_parsed = extract_raw_diff_changed_lines(mv2_post, raw_mv2_d)
            if mv2_parsed is None:
                return set(), set(), f"native_no_diff: {path}"
            mv2_pre, mv2_del, mv2_add, mv2_pre_empty = mv2_parsed
            if not mv2_pre_empty:
                m_pre_a, m_post_a = _analyze_cpp_source(mv2_pre), _analyze_cpp_source(mv2_post)
                if m_pre_a is None or m_post_a is None:
                    return set(), set(), f"native_unparsable: {path}"
                m_pre_s = _scan_cpp_structure(m_pre_a.masked_code, m_pre_a.lit_preserved_code)
                m_post_s = _scan_cpp_structure(m_post_a.masked_code, m_post_a.lit_preserved_code)
                if (
                    m_pp := _check_preprocessor_gates(
                        mv2_pre,
                        m_pre_a,
                        mv2_post,
                        m_post_a,
                        mv2_del,
                        mv2_add,
                        pre_scan=m_pre_s,
                        post_scan=m_post_s,
                    )
                ) is not None:
                    return set(), set(), f"{m_pp}: {path}"
            if ftests := db.tests_touching_mv2_family(mv2_family):
                matched_files |= {cf, *map(canon, db.mv2_family_files(mv2_family))}
                impacted |= ftests
                continue
            if cf not in known_files:
                return (
                    set(),
                    set(),
                    f"native_zero_recorded_tests: modeling_v2/{mv2_family}",
                )

        if cf not in known_files:
            return set(), set(), f"native_untracked_or_build_file: {path}"

        raw_diff = diffs.get(path) or ""
        if (audit_err := check_native_file_auditable(path, raw_diff, read_source)) is not None:
            return set(), set(), audit_err
        post_src = read_source(path)
        if post_src is None:
            return set(), set(), f"native_no_diff: {path}"
        parsed = extract_raw_diff_changed_lines(post_src, raw_diff)
        if parsed is None:
            return set(), set(), f"native_no_diff: {path}"
        pre_src, pre_del, post_add, pre_empty = parsed
        if pre_empty:
            return set(), set(), f"native_untracked_or_build_file: {path}"

        pre_ana, post_ana = _analyze_cpp_source(pre_src), _analyze_cpp_source(post_src)
        if pre_ana is None or post_ana is None:
            return set(), set(), f"native_unparsable: {path}"

        pre_s = _scan_cpp_structure(pre_ana.masked_code, pre_ana.lit_preserved_code)
        post_s = _scan_cpp_structure(post_ana.masked_code, post_ana.lit_preserved_code)
        pp_err = _check_preprocessor_gates(
            pre_src,
            pre_ana,
            post_src,
            post_ana,
            pre_del,
            post_add,
            pre_scan=pre_s,
            post_scan=post_s,
        )
        if pp_err is not None:
            return set(), set(), f"{pp_err}: {path}"
        hdr_macros: set[str] = set()
        if weak_hooks:
            fdir = posixpath.dirname(cf)
            for d_inc in post_ana.directives:
                if d_inc.kw in ("include", "include_next") and d_inc.norm_body.startswith('"'):
                    inc_rel = d_inc.norm_body.strip('"')
                    for hc in (
                        posixpath.normpath(f"{fdir}/{inc_rel}"),
                        posixpath.normpath(f"cpp/include/{inc_rel}"),
                        posixpath.normpath(f"cpp/{inc_rel}"),
                    ):
                        if (htxt := read_source(hc)) is not None:
                            for hm in re.finditer(
                                r"(?m)^\s*(?:#|%:)\s*define\s+([A-Za-z_][A-Za-z0-9_]*)", htxt
                            ):
                                hdr_macros.add(hm.group(1))
        def_macros = frozenset(
            dm.group(1)
            for d in (*pre_ana.directives, *post_ana.directives)
            if d.kw == "define" and (dm := _DEFINE_HEAD_RE.match(d.norm_body))
        ) | frozenset(hdr_macros)
        unsafe = _has_unsafe_top_level_or_binding_change(
            pre_s,
            post_s,
            raw_diff,
            pre_del,
            post_add,
            weak_hooks=weak_hooks,
            is_tu_file=cf.endswith(_TU_EXTS),
            pre_masked=pre_ana.masked_code,
            post_masked=post_ana.masked_code,
            pre_raw=pre_src,
            post_raw=post_src,
            defined_macros=def_macros,
        )
        if unsafe is not None:
            return set(), set(), f"native_binding_or_ctor_changed: {path} ({unsafe})"
        if not (ftests := db.native_tests_touching_file(cf)):
            return set(), set(), f"native_zero_recorded_tests: {path}"
        matched_files.add(cf)
        impacted |= ftests

    return impacted, matched_files, None


def select_native_files(
    native_files: list[str],
    diffs: dict[str, str],
    *,
    db: TouchDB,
    read_source: Callable[[str], str | None],
    drift_files: Optional[Iterable[str]] = None,
) -> tuple[set[str], Optional[str]]:
    impacted, _matched, decline_reason = select_native_files_with_meta(
        native_files, diffs, db=db, read_source=read_source, drift_files=drift_files
    )
    return impacted, decline_reason
