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
"""Pre-merge (`Build`-before) mechanical native file selector (`file-v1`).

Operates without C++/Python semantic call-graph or type-alias inference by
combining Post-Merge compiler/runtime `file-v1` TouchDB records with five
fail-closed mechanical gates and isolated `modeling_v2` `.so` box degradation:
1. Controlled-file gate: unknown files, new/deleted files, CMake scripts, and
   precompiled archives decline;
2. Preprocessor topology gate: adding, removing, or editing `#include` or ABI
   pragmas declines;
3. Registration & `dlopen` initializer gate: touching files with Post-Merge
   `.init_array` user constructors, cross-language binding blocks, constructor
   attributes, or non-`constexpr` top-level dynamic initializers declines;
4. Target-cone drift gate: `db_commit..merge_base` changes intersecting the
   file's CMake target dependency cone decline;
5. Non-empty recorded-test gate: empty `db.tests_touching_file(path)` declines.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Callable, Iterable
from typing import Optional

from cbts.coverage.selection.touch_db import TouchDB, canon
from cbts.rules._helpers import (
    iter_diff_deleted_post_lines,
    iter_diff_post_line_numbers,
    reconstruct_diff_pre_image,
)

NATIVE_MODES: tuple[str, ...] = ("off", "enabled")
DEFAULT_NATIVE_MODE = "off"

NATIVE_NEEDS_DIFF_FOR: tuple[str, ...] = (
    "**/*.c",
    "**/*.cc",
    "**/*.cpp",
    "**/*.cxx",
    "**/*.cu",
    "**/*.h",
    "**/*.hh",
    "**/*.hpp",
    "**/*.hxx",
    "**/*.cuh",
    "**/*.inl",
    "**/*.inc",
    "**/*.tpp",
    "**/*.ipp",
)

_MV2_CSRC_RE = re.compile(
    r"^tensorrt_llm/_torch/(?:_experimental/)?modeling_v2/models/([^/]+)/csrc/"
)
_RAW_STR_PREFIX_RE = re.compile(r"(?:u8|u|U|L)?R\"([^\s()\\]{0,16})\(")
_DIRECTIVE_RE = re.compile(r"^\s*#\s*([A-Za-z_][A-Za-z0-9_]*)(.*)$")
_UNSAFE_PRAGMA_RE = re.compile(r"\b(?:pack|visibility|weak|init_seg|section)\b")
_INCLUDE_SPEC_RE = re.compile(r'^include\s+([<"])([^>"]+)[>"]$')
_TU_FILE_RE = re.compile(r"\.(?:c|cc|cpp|cxx|cu)$")

# Registration macros and global-constructor attributes whose modification can
# alter `dlopen`-time side effects or Python-to-C++ symbol routing across tests.
_REGISTRATION_OR_CTOR_RE = re.compile(
    r"\b(?:"
    r"TORCH_LIBRARY(?:_FRAGMENT|_IMPL)?|"
    r"TRTLLM_MV2_LIBRARY(?:_FRAGMENT|_IMPL)?|"
    r"NB_MODULE|PYBIND11_MODULE|PYBIND11_EMBEDDED_MODULE|"
    r"RegisterOperators|"
    r"initBindings|"
    r"__attribute__|__declspec|_Pragma"
    r")\b"
    r"|\[\[\s*(?:(?:__)?(?:gnu|clang)(?:__)?\s*::\s*)?"
    r"(?:__)?(?:constructor|destructor|weak|alias|ifunc|section|init_priority)(?:__)?\b"
)
_ASM_ELF_DIRECTIVE_RE = re.compile(
    r"\b(?:__)?asm(?:__)?\b[^\n]*(?:"
    r"(?<![A-Za-z0-9_.])\.(?:section|pushsection|init_array|ctors|weak|globl|symver)\b"
    r"|(?<![A-Za-z0-9_.])\.global\s+[A-Za-z_]"
    r")"
)

_FUNC_QUAL_TAIL_RE = re.compile(
    r"^(?:const\b|volatile\b|noexcept\b|\([^)]*\)|override\b|final\b|mutable\b|"
    r"constexpr\b|consteval\b|__host__\b|__device__\b|__global__\b|__forceinline__\b|"
    r"->\s*[^;{]+|requires\b[^;{]+|\s)*$"
)
_NAMESPACE_OR_EXTERN_RE = re.compile(
    r"(?:^|[;{}])\s*(?:"
    r"(?:inline\s+)?namespace(?:\s+(?:inline\s+)?[A-Za-z_][A-Za-z0-9_]*(?:\s*::\s*(?:inline\s+)?[A-Za-z_][A-Za-z0-9_]*)*)?"
    r'|extern\s+"[ C+]*"'
    r")\s*$"
)
_ENUM_HEADER_RE = re.compile(
    r"(?:^|[;{}])\s*enum(?:\s+(?:class|struct))?(?:\s+[A-Za-z_][A-Za-z0-9_]*)?(?:\s*:[^;{}()]*)?$"
)
_TYPE_BODY_HEADER_RE = re.compile(r"^\s*(?:typedef\s+)?(?:class|struct|union)\b([^;{}()]*)$")
_TRTLLM_NS_MACRO_RE = re.compile(r"\bTRTLLM_(?:[A-Z0-9]+_)?NAMESPACE_(?:BEGIN|END)\b")
_SPEC_PAREN_KW_RE = re.compile(
    r"\b(?:__launch_bounds__|__cluster_dims__|__maxnreg__|alignas|decltype)\s*\("
)
_LAST_IDENT_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^:]|$)")
_HAS_COND_DIRECTIVE_RE = re.compile(r"(?m)^\s*#\s*(?:if|ifdef|ifndef|elif)\b")
_DEFINE_HEAD_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(\(?)(.*)$")
_IDENT_TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_OPERATOR_EQ_RE = re.compile(r"\boperator\s*=(?!=)")
_OPERATOR_CALL_RE = re.compile(r"\boperator\s*\(\s*\)")
_OPERATOR_ANGLE_RE = re.compile(r"\boperator\s*(?:<<=|>>=|<=>|<<|>>|<=|>=|<|>)")
_ARRAY_RET_DECL_RE = re.compile(
    r"\(\s*[*&]+\s*([A-Za-z_][A-Za-z0-9_:]*\s*\([^()]*\))\s*\)\s*(?:\[[^\]]*\]\s*)+"
)
_ACCESS_PREFIX_RE = re.compile(r"^\s*(?:public|private|protected)\s*:\s*")
_CTOR_SPEC_RE = re.compile(
    r"\b(?:explicit|inline|constexpr|consteval|virtual|__host__|__device__|__forceinline__)\b"
)


def mv2_family_for_native_path(path: str) -> Optional[str]:
    """Return `<family>` if `path` lies inside an isolated `modeling_v2` `csrc/` tree."""
    m = _MV2_CSRC_RE.match(canon(path))
    return m.group(1) if m else None


def mask_cpp_lexical(source: str) -> Optional[str]:
    """Replace comments and string/char/raw-string contents with spaces, preserving newlines.

    Returns `None` on unterminated comments/strings or unbalanced `{}`, `()`, `[]`
    (such as `#if/#else` asymmetric braces).
    """
    n = len(source)
    out = list(source)
    i = 0
    stack: list[str] = []
    matching = {"}": "{", ")": "(", "]": "["}

    while i < n:
        ch = source[i]
        # Line comment `//` (respecting `\` line continuation)
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            while i < n:
                if source[i] == "\n":
                    prev = i - 1
                    while prev >= 0 and source[prev] in (" ", "\t", "\r"):
                        prev -= 1
                    if prev >= 0 and source[prev] == "\\":
                        i += 1
                        continue
                    break
                out[i] = " "
                i += 1
            continue

        # Block comment `/* ... */`
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            closed = False
            while i < n:
                if source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                    closed = True
                    break
                if source[i] != "\n":
                    out[i] = " "
                i += 1
            if not closed:
                return None
            continue

        # Raw string literal `(u8|u|U|L)?R"delim(...)delim"`
        if ch in ("R", "u", "U", "L"):
            rm = _RAW_STR_PREFIX_RE.match(source, i)
            if rm is not None and (i == 0 or not (source[i - 1].isalnum() or source[i - 1] == "_")):
                delim = rm.group(1)
                end_seq = f'){delim}"'
                end_idx = source.find(end_seq, rm.end())
                if end_idx < 0:
                    return None
                for k in range(i, end_idx + len(end_seq)):
                    if source[k] != "\n":
                        out[k] = " "
                out[i] = '"'
                out[end_idx + len(end_seq) - 1] = '"'
                i = end_idx + len(end_seq)
                continue

        # Standard string or character literal (`"..."` / `'...'`, watching C++14 digit sep `1'000`)
        if ch in ('"', "'"):
            if ch == "'" and i > 0 and source[i - 1].isalnum():
                i += 1
                continue
            quote = ch
            i += 1
            closed = False
            while i < n:
                c = source[i]
                if c == "\\":
                    if i + 1 < n:
                        out[i] = " "
                        if source[i + 1] != "\n":
                            out[i + 1] = " "
                        i += 2
                        continue
                    return None
                if c == quote:
                    i += 1
                    closed = True
                    break
                if c == "\n":
                    return None
                out[i] = " "
                i += 1
            if not closed:
                return None
            continue

        if ch in ("{", "(", "["):
            stack.append(ch)
        elif ch in ("}", ")", "]"):
            if not stack or stack[-1] != matching[ch]:
                return None
            stack.pop()
        i += 1

    if stack:
        return None
    return "".join(out)


def _extract_directives(
    raw_source: str, masked_source: str, *, is_tu_file: bool = False
) -> tuple[list[str], list[str]]:
    """Return `(includes, abi_directives)` after joining backslash-continued lines."""
    raw_lines = raw_source.splitlines()
    masked_lines = masked_source.splitlines()
    includes: list[str] = []
    abi_directives: list[str] = []
    defined_macro_names: set[str] = set()
    tu_has_conditionals = bool(_HAS_COND_DIRECTIVE_RE.search(masked_source)) if is_tu_file else True

    idx = 0
    total = len(raw_lines)
    while idx < total:
        acc_raw = raw_lines[idx]
        acc_mask = masked_lines[idx] if idx < len(masked_lines) else ""
        while acc_mask.rstrip().endswith("\\") and idx + 1 < total:
            acc_raw = acc_raw.rstrip()[:-1] + " " + raw_lines[idx + 1].lstrip()
            acc_mask = acc_mask.rstrip()[:-1] + " " + masked_lines[idx + 1].lstrip()
            idx += 1
        idx += 1

        dm = _DIRECTIVE_RE.match(acc_mask)
        if not dm:
            continue
        kw = dm.group(1)
        rm = _DIRECTIVE_RE.match(acc_raw)
        raw_rest = (rm.group(2) if rm else dm.group(2)).strip()
        raw_rest = re.sub(r"//.*$", "", raw_rest)
        raw_rest = re.sub(r"/\*.*?\*/", "", raw_rest).strip()
        norm = re.sub(r"\s+", " ", raw_rest)
        if kw in ("include", "include_next"):
            includes.append(f"{kw} {norm}")
        elif kw == "line" or (kw == "undef" and (not is_tu_file or tu_has_conditionals)):
            abi_directives.append(f"{kw} {norm}")
        elif kw == "define" and (not is_tu_file or tu_has_conditionals):
            def_m = _DEFINE_HEAD_RE.match(raw_rest)
            if def_m:
                m_name, lparen, m_body = def_m.groups()
                defined_macro_names.add(m_name)
                body_str = m_body.strip()
                # Object-like macros (`#define FLAG 1`), constant-valued function-like macros, or
                # header macros carrying declaration/initializer tokens (`static`, `=`, etc.) can
                # alter `#if` branches or inject `dlopen` initializers into unedited TUs.
                has_decl_or_init = bool(
                    re.search(
                        r"\b(?:static|inline|extern|thread_local|constinit|struct|class|namespace)\b|(?<![=!<>])=(?!=)",
                        body_str,
                    )
                )
                if (
                    lparen != "("
                    or (not is_tu_file and has_decl_or_init)
                    or not re.search(r"[;{]|::|[A-Za-z_][A-Za-z0-9_]*\s*\(", body_str)
                ):
                    abi_directives.append(f"defval:{m_name}={norm}")
            else:
                abi_directives.append(f"define {norm}")
        elif kw == "pragma" and _UNSAFE_PRAGMA_RE.search(norm):
            abi_directives.append(f"pragma {norm}")

    if defined_macro_names:
        abi_directives.append("defnames:" + ",".join(sorted(defined_macro_names)))
    return includes, abi_directives


def _resolve_changed_includes(
    cf: str,
    pre_inc: list[str],
    post_inc: list[str],
    known_files: frozenset[str],
    dlopen_files: frozenset[str],
) -> tuple[set[str], bool]:
    """Degrade `#include` edits to `TU ∪ Header` box iff every matching include is known & dlopen-clean."""
    if pre_inc == post_inc:
        return set(), True
    changed_directives = set(pre_inc) ^ set(post_inc)
    cur_dir = posixpath.dirname(cf)
    extra_headers: set[str] = set()
    for directive in changed_directives:
        m = _INCLUDE_SPEC_RE.match(directive)
        if m is None:
            # Computed `#include MACRO` or `#include_next` -> fail-closed decline
            return set(), False
        delim, hdr = m.groups()
        norm_hdr = posixpath.normpath(hdr)
        matched: set[str] = set()
        for cand in (
            posixpath.normpath(f"{cur_dir}/{hdr}"),
            posixpath.normpath(f"cpp/include/{hdr}"),
            posixpath.normpath(f"cpp/{hdr}"),
            norm_hdr,
        ):
            if cand in known_files:
                matched.add(cand)
        # Always union all homonymous/suffix matches across `known_files` so private target `-I`
        # search paths (with either `"..."` or `<...>`) can never shadow a `dlopen`-initializer twin.
        if "/" not in norm_hdr:
            base = posixpath.basename(norm_hdr)
            matched.update(k for k in known_files if posixpath.basename(k) == base)
        else:
            rel_tail = norm_hdr
            while rel_tail.startswith("../"):
                rel_tail = rel_tail[3:]
            if rel_tail and not rel_tail.startswith(".."):
                if "/" in rel_tail:
                    suffix = f"/{rel_tail}"
                    matched.update(k for k in known_files if k.endswith(suffix))
                elif matched:
                    matched.update(k for k in known_files if posixpath.basename(k) == rel_tail)
        if not matched or any(h in dlopen_files for h in matched):
            return set(), False
        extra_headers.update(matched)
    return extra_headers, True


def _strip_leading_templates(text: str) -> str:
    """Strip one or more leading `template <...>` (and optional `requires ...`) prefixes with nested `<>`."""
    cur = text.lstrip()
    while True:
        m = re.match(r"^template\s*<", cur)
        if not m:
            break
        depth = 0
        pos = m.end() - 1
        end_idx = -1
        in_paren = 0
        for k in range(pos, len(cur)):
            c = cur[k]
            if c == "(":
                in_paren += 1
            elif c == ")" and in_paren > 0:
                in_paren -= 1
            elif c == "<" and in_paren == 0:
                depth += 1
            elif c == ">" and in_paren == 0:
                depth -= 1
                if depth == 0:
                    end_idx = k + 1
                    break
        if end_idx < 0:
            break
        cur = cur[end_idx:].lstrip()
    return cur


def _has_unparenthesized_equals(header: str) -> bool:
    """Return True if `=` appears outside `(...)` and `<...>` (ignoring `==`/`!=`/`<=`/`>=`/`operator=`)."""
    norm = _OPERATOR_EQ_RE.sub("operator_eq", header)
    paren_depth = 0
    angle_depth = 0
    n = len(norm)
    for i, ch in enumerate(norm):
        if ch == "(":
            paren_depth += 1
        elif ch == ")" and paren_depth > 0:
            paren_depth -= 1
        elif ch == "<" and paren_depth == 0:
            angle_depth += 1
        elif ch == ">" and paren_depth == 0 and angle_depth > 0:
            angle_depth -= 1
        elif ch == "=" and paren_depth == 0 and angle_depth == 0:
            prev_c = norm[i - 1] if i > 0 else ""
            next_c = norm[i + 1] if i + 1 < n else ""
            if prev_c in ("=", "!", "<", ">") or next_c == "=":
                continue
            return True
    return False


_CONSTEXPR_HEAD_RE = re.compile(r"\b(?:constexpr|consteval)\b")


def _is_constexpr_decl(stmt: str) -> bool:
    """True iff `constexpr` / `consteval` appears in the declaration specifiers before `=`, `{`, or `(`."""
    head = re.split(r"[=({]", stmt, maxsplit=1)[0]
    return bool(_CONSTEXPR_HEAD_RE.search(head))


_SAFE_NS_STMT_RE = re.compile(
    r"^\s*(?:"
    r"static_assert\b|"
    r"using\b|"
    r"typedef\b|"
    r"(?:template\s*<[^;{}]*>\s*)?(?:class|struct|union|enum)\s+[A-Za-z_][A-Za-z0-9_:<>]*\s*$|"
    r"friend\b"
    r")"
)


def _mask_braced_inits_in_parens_or_ctor(text: str) -> str:
    """Replace `{...}` inside `(...)` or after `):` ctor member-init lists with `(...)`."""
    out = list(text)
    paren = 0
    seen_top_rparen = False
    after_ctor_colon = False
    brace = 0
    for i, ch in enumerate(text):
        if brace > 0:
            if ch == "{":
                brace += 1
                out[i] = "("
            elif ch == "}":
                brace -= 1
                out[i] = ")"
            continue
        if ch == "(":
            paren += 1
        elif ch == ")" and paren > 0:
            paren -= 1
            if paren == 0:
                seen_top_rparen = True
        elif ch == ":" and paren == 0 and seen_top_rparen:
            prev_c = text[i - 1] if i > 0 else ""
            next_c = text[i + 1] if i + 1 < len(text) else ""
            if prev_c != ":" and next_c != ":":
                after_ctor_colon = True
        elif ch == "{" and (paren > 0 or after_ctor_colon):
            brace = 1
            out[i] = "("
    return "".join(out)


def _match_type_header(header: str) -> Optional[str]:
    """If `header` opens a `class`/`struct`/`union` body, return its type name (or `''` if anonymous)."""
    stripped = _ACCESS_PREFIX_RE.sub("", header.strip())
    stripped = _strip_leading_templates(stripped)
    m = _TYPE_BODY_HEADER_RE.match(stripped)
    if not m:
        return None
    # Strip single `:` inheritance suffix (preserving `::` qualified names) and `final` keyword
    head_part = re.split(r"(?<!:):(?!:)", m.group(1), maxsplit=1)[0]
    head_part = re.sub(r"\bfinal\b", " ", head_part)
    idents = _IDENT_TOKEN_RE.findall(head_part)
    return idents[-1] if idents else ""


def _split_top_level_paren(text: str) -> Optional[tuple[str, str, str]]:
    """Find the first top-level `(...)` outside `<...>` angle brackets -> `(pre, inner, post)`."""
    angle = 0
    lparen = -1
    for i, ch in enumerate(text):
        if ch == "<":
            angle += 1
        elif ch == ">" and angle > 0:
            angle -= 1
        elif ch == "(" and angle == 0:
            lparen = i
            break
    if lparen < 0:
        return None
    depth = 0
    for j in range(lparen, len(text)):
        if text[j] == "(":
            depth += 1
        elif text[j] == ")":
            depth -= 1
            if depth == 0:
                return text[:lparen].strip(), text[lparen + 1 : j].strip(), text[j + 1 :].strip()
    return None


def _split_top_level_commas(text: str) -> list[str]:
    """Split `text` on commas at depth 0 outside `<...>`, `(...)`, `[...]`, `{...}`."""
    out: list[str] = []
    angle = paren = bracket = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch == "<":
            angle += 1
        elif ch == ">" and angle > 0:
            angle -= 1
        elif ch == "(":
            paren += 1
        elif ch == ")" and paren > 0:
            paren -= 1
        elif ch == "[":
            bracket += 1
        elif ch == "]" and bracket > 0:
            bracket -= 1
        elif ch == "," and angle == 0 and paren == 0 and bracket == 0:
            out.append(text[start:idx].strip())
            start = idx + 1
    out.append(text[start:].strip())
    return out


def _strip_specifier_parens(text: str) -> str:
    """Replace balanced `__launch_bounds__(...)` / `alignas(...)` / `decltype(...)` with safe tokens."""
    cur = text
    while True:
        m = _SPEC_PAREN_KW_RE.search(cur)
        if not m:
            break
        is_decltype = cur[m.start() :].startswith("decltype")
        lparen = m.end() - 1
        depth = 0
        end_p = -1
        for k in range(lparen, len(cur)):
            if cur[k] == "(":
                depth += 1
            elif cur[k] == ")":
                depth -= 1
                if depth == 0:
                    end_p = k + 1
                    break
        if end_p < 0:
            break
        repl = "decltype_t" if is_decltype else " "
        cur = cur[: m.start()] + repl + cur[end_p:]
    return cur


def _is_strict_function_signature(
    raw_decl: str,
    *,
    scope_kind: str,
    enclosing_type: str,
    is_definition: bool,
) -> bool:
    """Closed-world check for a C++/CUDA function/method/constructor signature (vs macro or init)."""
    if _REGISTRATION_OR_CTOR_RE.search(raw_decl):
        return False
    norm_decl = _mask_braced_inits_in_parens_or_ctor(raw_decl)
    decl = _ACCESS_PREFIX_RE.sub("", norm_decl.strip())
    # ISO C++ `[temp.explicit]/1`: explicit function template instantiation `(extern)? template Ret fn<...>(...);`
    # (with no `<` immediately after `template`) cannot carry a variable initializer `(expr)`.
    is_explicit_func_inst = bool(re.match(r"^(?:extern\s+)?template\s+(?!<)", decl))
    if is_explicit_func_inst:
        decl = re.sub(r"^(?:extern\s+)?template\s+", "", decl, count=1).strip()
    else:
        decl = _strip_leading_templates(decl)
    if "{" in decl or "}" in decl or _has_unparenthesized_equals(decl):
        return False
    decl = _strip_specifier_parens(decl)
    decl = _OPERATOR_CALL_RE.sub("operator_call", decl)
    decl = _OPERATOR_ANGLE_RE.sub("operator_cmp", decl)
    decl = _ARRAY_RET_DECL_RE.sub(r"\1", decl)
    parts = _split_top_level_paren(decl)
    if parts is None:
        return False
    pre_p, inner_p, post_p = parts
    if not pre_p or "(" in pre_p or ")" in pre_p:
        return False
    # Chained `MACRO(a)(b)` has `post_p` starting with `(` -> reject!
    if post_p.startswith("("):
        return False

    is_ctor_or_dtor = False
    bare_pre = _CTOR_SPEC_RE.sub(" ", pre_p).strip()
    if (
        scope_kind == "type"
        and enclosing_type
        and bare_pre in (enclosing_type, f"~{enclosing_type}")
    ):
        is_ctor_or_dtor = True
    elif "::" in bare_pre:
        segs = [s.strip() for s in bare_pre.split("::") if s.strip()]
        if len(segs) >= 2:
            cls_base = segs[-2].split("<", 1)[0].strip()
            fn_leaf = segs[-1].strip()
            if cls_base and fn_leaf in (cls_base, f"~{cls_base}"):
                is_ctor_or_dtor = True

    if is_definition and is_ctor_or_dtor and ":" in post_p:
        # Allow constructor member-initializer list `: m_a(a), m_b{b}` before `{`, only once
        # every member initializer's `(...)` / `{...}` has closed (ending in `)`).
        qual_part, init_part = post_p.split(":", 1)
        if qual_part.strip() and not _FUNC_QUAL_TAIL_RE.match(qual_part.strip()):
            return False
        if not init_part.rstrip().endswith(")"):
            return False
    elif not _FUNC_QUAL_TAIL_RE.match(post_p):
        return False

    # Check declarator head before `(`: must NOT be a single bare macro identifier `MACRO_NAME(...)`
    if not is_ctor_or_dtor and "::" not in bare_pre and not re.search(r"\boperator\b", bare_pre):
        tokens = _IDENT_TOKEN_RE.findall(bare_pre)
        has_ptr_ref = "*" in bare_pre or "&" in bare_pre
        if len(tokens) < 2 and not (len(tokens) >= 1 and has_ptr_ref):
            return False

    # For `;`-terminated declarations (prototypes), close C++ `[dcl.ambig.res]` & direct-init ambiguity:
    # `static T g(x);`, `T g(kSeed);`, `T g(*ptr);`, `T g(a + b);`, or `T g(sizeof(int));` are runtime
    # direct-initialized variable definitions rather than function prototypes!
    if not is_definition:
        if scope_kind == "ns" and re.match(r"^\s*(?:static|inline)\b", decl):
            return False
        if inner_p and inner_p != "void":
            for raw_param in _split_top_level_commas(inner_p):
                if raw_param == "...":
                    continue
                param_lhs = raw_param.split("=", 1)[0].strip()
                if not param_lhs:
                    return False
                if re.match(r"^[0-9\"'+\-*&!~\[\{]", param_lhs):
                    return False
                if re.search(r"\b(?:sizeof|alignof|new|delete)\b", param_lhs):
                    return False
                no_tmpl = re.sub(r"<[^<>]*>", "", param_lhs)
                if "(" in no_tmpl or re.search(r"[+\-/%?!~|]", no_tmpl):
                    return False
                if not is_explicit_func_inst and re.fullmatch(
                    r"[A-Za-z_][A-Za-z0-9_:]*", param_lhs
                ):
                    return False
    return True


def _scan_cpp_structure(
    masked_source: str,
) -> tuple[list[bool], set[int], list[tuple[int, int, str, str, str]]]:
    """Single-pass structural scanner returning `(in_func_body, unsafe_block_lines, nonfunc_stmts)`."""
    lines = masked_source.splitlines(keepends=True)
    total_lines = len(lines)
    in_func_body = [False] * (total_lines + 2)
    unsafe_block_lines: set[int] = set()
    stmts: list[tuple[int, int, str, str, str]] = []

    line_of_char: list[int] = []
    for ln_idx, text in enumerate(lines, start=1):
        line_of_char.extend([ln_idx] * len(text))
    if not line_of_char:
        return in_func_body, unsafe_block_lines, stmts

    # Blank out preprocessor directive lines (including `\` continuations) while keeping newlines
    clean_chars = list(masked_source)
    pos = 0
    idx_line = 0
    while idx_line < len(lines):
        text = lines[idx_line]
        start_p = pos
        end_p = pos + len(text)
        idx_line += 1
        if text.lstrip().startswith("#"):
            while masked_source[pos:end_p].rstrip(" \t\r\n").endswith("\\") and idx_line < len(
                lines
            ):
                pos = end_p
                end_p += len(lines[idx_line])
                idx_line += 1
            for k in range(start_p, min(end_p, len(clean_chars))):
                if clean_chars[k] != "\n":
                    clean_chars[k] = " "
        pos = end_p
    clean = _TRTLLM_NS_MACRO_RE.sub(lambda m: " " * len(m.group(0)), "".join(clean_chars))
    n_clean = len(clean)

    # Stack entries: `(kind, type_name, open_line)` where `kind` in
    # `("ns", "type", "enum", "func", "expr_brace", "inner")`
    stack: list[tuple[str, str, int]] = []
    stmt_start = 0
    last_closed_kind = ""
    paren_depth = 0

    def _cur_scope() -> tuple[str, str]:
        return (stack[-1][0], stack[-1][1]) if stack else ("ns", "")

    for idx, ch in enumerate(clean):
        if ch == "(":
            paren_depth += 1
            continue
        if ch == ")":
            if paren_depth > 0:
                paren_depth -= 1
            if paren_depth == 0:
                cur_kind, cur_tname = _cur_scope()
                if cur_kind in ("ns", "type"):
                    cand_macro = clean[stmt_start : idx + 1].strip()
                    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*\s*\([^;{}]*\)", cand_macro):
                        peek = idx + 1
                        nl_seen = False
                        while peek < n_clean and clean[peek].isspace():
                            if clean[peek] == "\n":
                                nl_seen = True
                            peek += 1
                        if nl_seen and (
                            peek >= n_clean or clean[peek] not in ("{", ";", "(", ",", ":", ".")
                        ):
                            s_ln = line_of_char[min(stmt_start, n_clean - 1)]
                            e_ln = line_of_char[idx]
                            stmts.append((s_ln, e_ln, cur_kind, cur_tname, cand_macro))
                            stmt_start = idx + 1
                            last_closed_kind = ""
            continue
        if paren_depth > 0:
            continue
        if ch == "{":
            ln = line_of_char[idx]
            parent_kind, parent_tname = _cur_scope()
            if parent_kind in ("func", "enum", "expr_brace", "inner"):
                stack.append(("inner" if parent_kind != "func" else "func", "", ln))
                continue
            header = clean[stmt_start:idx].strip()
            if parent_kind == "ns" and _NAMESPACE_OR_EXTERN_RE.search(header):
                stack.append(("ns", "", ln))
                stmt_start = idx + 1
                last_closed_kind = ""
            elif _ENUM_HEADER_RE.search(header):
                stack.append(("enum", "", ln))
                stmt_start = idx + 1
                last_closed_kind = ""
            elif (matched_tname := _match_type_header(header)) is not None:
                stack.append(("type", matched_tname, ln))
                stmt_start = idx + 1
                last_closed_kind = ""
            elif _is_strict_function_signature(
                header, scope_kind=parent_kind, enclosing_type=parent_tname, is_definition=True
            ):
                stack.append(("func", "", ln))
                stmt_start = idx + 1
                last_closed_kind = ""
            else:
                # Non-function `{...}` in `ns` or `type` scope (e.g. `TORCH_LIBRARY(...) {...}`,
                # `PASTE2(...)(...) {...}`, `static int g{init()};`, or IIFE lambda `= []{...}();`).
                # Keep `stmt_start` intact so the entire outer construct is audited!
                stack.append(("expr_brace", "", line_of_char[min(stmt_start, n_clean - 1)]))
        elif ch == "}":
            end_ln = line_of_char[idx]
            cur_kind, cur_tname = _cur_scope()
            if cur_kind in ("ns", "type") and last_closed_kind not in ("type", "enum"):
                rem = clean[stmt_start:idx].strip()
                if rem:
                    s_ln = line_of_char[min(stmt_start, n_clean - 1)]
                    stmts.append((s_ln, end_ln, cur_kind, cur_tname, rem))
            closed_kind, _ct, open_ln = stack.pop() if stack else ("ns", "", end_ln)
            outer_kind, outer_tname = _cur_scope()
            if closed_kind == "func" and outer_kind in ("ns", "type"):
                if end_ln > open_ln + 1:
                    for fln in range(open_ln + 1, end_ln):
                        in_func_body[fln] = True
                stmt_start = idx + 1
                last_closed_kind = ""
            elif closed_kind == "ns" and outer_kind in ("ns", "type"):
                stmt_start = idx + 1
                last_closed_kind = ""
            elif closed_kind in ("type", "enum") and outer_kind in ("ns", "type"):
                last_closed_kind = closed_kind
            elif closed_kind == "expr_brace" and outer_kind in ("ns", "type"):
                # Peek ahead: if followed by `;`, `(`, `.`, `,`, or `{` (e.g. `int g{1};`, `= []{}();`,
                # or ctor member init `: mA{a} { ... }`), keep accumulating into the outer statement!
                peek = idx + 1
                while peek < n_clean and clean[peek].isspace():
                    peek += 1
                if peek < n_clean and clean[peek] in (";", "(", ",", ".", "{"):
                    last_closed_kind = "expr_brace"
                else:
                    for rln in range(open_ln, end_ln + 1):
                        unsafe_block_lines.add(rln)
                    stmts.append(
                        (
                            open_ln,
                            end_ln,
                            outer_kind,
                            outer_tname,
                            f"__unrecognized_block__ {clean[stmt_start : idx + 1].strip()}",
                        )
                    )
                    stmt_start = idx + 1
                    last_closed_kind = ""
        elif ch == ";":
            cur_kind, cur_tname = _cur_scope()
            if cur_kind in ("ns", "type"):
                s_ln = line_of_char[min(stmt_start, n_clean - 1)]
                e_ln = line_of_char[idx]
                raw_stmt = clean[stmt_start:idx].strip()
                if last_closed_kind in ("type", "enum"):
                    rbrace = raw_stmt.rfind("}")
                    trailing = raw_stmt[rbrace + 1 :].strip() if rbrace >= 0 else raw_stmt
                    if trailing:
                        stmts.append(
                            (s_ln, e_ln, cur_kind, cur_tname, f"__type_instance__ {trailing}")
                        )
                elif raw_stmt:
                    stmts.append((s_ln, e_ln, cur_kind, cur_tname, raw_stmt))
                stmt_start = idx + 1
                last_closed_kind = ""

    cur_kind, cur_tname = _cur_scope()
    if cur_kind in ("ns", "type") and stmt_start < n_clean:
        rem_eof = clean[stmt_start:].strip()
        if rem_eof:
            s_ln = line_of_char[min(stmt_start, n_clean - 1)]
            stmts.append((s_ln, line_of_char[-1], cur_kind, cur_tname, rem_eof))
    return in_func_body, unsafe_block_lines, stmts


def _is_unsafe_nonfunc_statement(scope_kind: str, enclosing_type: str, stmt: str) -> Optional[str]:
    """Closed-world positive whitelist for non-function statements in `ns` and `type` scopes."""
    if stmt.startswith("__unrecognized_block__ "):
        return "unrecognized_or_registration_block"
    if _REGISTRATION_OR_CTOR_RE.search(stmt):
        return "registration_or_attribute"
    if re.search(r"\bthread_local\b", stmt):
        return "thread_local_state"

    if scope_kind == "type":
        if stmt.startswith("__type_instance__ "):
            tail = stmt[len("__type_instance__ ") :]
            if re.search(r"\bstatic\b", tail) and not _is_constexpr_decl(tail):
                return "in_class_static_initializer"
            return None
        clean_member = _ACCESS_PREFIX_RE.sub("", stmt).strip()
        if (
            not clean_member
            or _is_constexpr_decl(clean_member)
            or _SAFE_NS_STMT_RE.match(clean_member)
        ):
            return None
        if re.search(r"\bstatic\b", clean_member):
            if _is_strict_function_signature(
                clean_member, scope_kind="type", enclosing_type=enclosing_type, is_definition=False
            ):
                return None
            if (
                _has_unparenthesized_equals(clean_member)
                or "{" in clean_member
                or "(" in clean_member
                or re.search(r"\binline\b", clean_member)
            ):
                return "in_class_static_initializer"
            return None
        member_no_spec = _strip_specifier_parens(clean_member)
        if (
            "(" in member_no_spec
            and "{" not in member_no_spec
            and not _has_unparenthesized_equals(member_no_spec)
        ):
            if _is_strict_function_signature(
                clean_member, scope_kind="type", enclosing_type=enclosing_type, is_definition=False
            ):
                return None
            return "in_class_macro_or_ambiguous_decl"
        # Non-static class data member (`int pad = 0;`, `int buf{0};`) never executes at `dlopen` time.
        return None

    # `scope_kind == "ns"` (top-level / namespace / `extern "C"`): strict closed whitelist!
    if stmt.startswith("__type_instance__ "):
        tail = stmt[len("__type_instance__ ") :]
        if _is_constexpr_decl(tail):
            return None
        return "top_level_variable_definition"
    if _is_constexpr_decl(stmt) or _SAFE_NS_STMT_RE.match(stmt):
        return None
    if (
        re.match(r"^\s*extern\b", stmt)
        and not _has_unparenthesized_equals(stmt)
        and "{" not in stmt
    ):
        return None
    if _is_strict_function_signature(stmt, scope_kind="ns", enclosing_type="", is_definition=False):
        return None
    if _has_unparenthesized_equals(stmt) or "{" in stmt:
        return "top_level_dynamic_initializer"
    return "top_level_variable_or_macro"


def _has_unsafe_top_level_or_binding_change(
    pre_raw: str,
    pre_masked: str,
    post_raw: str,
    post_masked: str,
    raw_diff: str,
    *,
    weak_hooks: frozenset[str] = frozenset(),
) -> Optional[str]:
    """Return decline tag if `raw_diff` touches registration blocks, weak hooks, or dynamic state."""
    post_changed = set(iter_diff_post_line_numbers(raw_diff))
    deleted_anchors = set(iter_diff_deleted_post_lines(raw_diff))

    for line in raw_diff.splitlines():
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith(("+", "-")):
            body = line[1:]
            if _REGISTRATION_OR_CTOR_RE.search(body) or _ASM_ELF_DIRECTIVE_RE.search(body):
                return "registration_or_attribute"
            if weak_hooks and line.startswith("+"):
                for tok in _IDENT_TOKEN_RE.findall(body):
                    if tok in weak_hooks:
                        return f"weak_symbol_override:{tok}"

    _pre_func, pre_unsafe_blocks, pre_stmts = _scan_cpp_structure(pre_masked)
    post_func, post_unsafe_blocks, post_stmts = _scan_cpp_structure(post_masked)

    all_post_anchors = post_changed | deleted_anchors
    if any(ln in post_unsafe_blocks for ln in all_post_anchors):
        return "registration_block"
    if pre_unsafe_blocks and len(pre_unsafe_blocks) != len(post_unsafe_blocks):
        return "registration_block"

    # Also detect pure-deletion diffs that removed an unsafe top-level statement in `pre_masked`
    if deleted_anchors and not post_changed:
        pre_unsafe_count = sum(
            1
            for _s, _e, sk, tn, st in pre_stmts
            if _is_unsafe_nonfunc_statement(sk, tn, st) is not None
        )
        post_unsafe_count = sum(
            1
            for _s, _e, sk, tn, st in post_stmts
            if _is_unsafe_nonfunc_statement(sk, tn, st) is not None
        )
        if pre_unsafe_count != post_unsafe_count:
            return "deleted_top_level_initializer_or_registration"

    outside_func_lines = {
        ln for ln in post_changed if 0 < ln < len(post_func) and not post_func[ln]
    }
    if outside_func_lines:
        for s_ln, e_ln, scope_kind, tname, stmt in post_stmts:
            if any(s_ln <= ln <= e_ln for ln in outside_func_lines):
                reason = _is_unsafe_nonfunc_statement(scope_kind, tname, stmt)
                if reason is not None:
                    return reason

    return None


def select_native_files(
    native_files: list[str],
    diffs: dict[str, str],
    *,
    db: TouchDB,
    read_source: Callable[[str], str | None],
    drift_files: Iterable[str] = (),
) -> tuple[set[str], Optional[str]]:
    """Audit changed native files and return `(impacted_stage_tests, decline_reason)`."""
    if not db.has_native_file_v1():
        return set(), "native_db_unavailable: TouchDB has no file-v1 native records"

    known_files = db.known_native_files()
    dlopen_files = db.native_dlopen_initializer_files()
    weak_hooks = db.native_weak_hook_symbols()
    drift_set = set(drift_files)
    impacted: set[str] = set()

    for path in native_files:
        cf = canon(path)

        # Physical Box 3: isolated `modeling_v2/models/<family>/csrc/` shared library
        mv2_family = mv2_family_for_native_path(cf)
        if mv2_family is not None:
            for raw_g in drift_set:
                g = canon(raw_g)
                if g.startswith(("docs/", "docker/", "enroot/", "cpp/micro_benchmarks/")):
                    continue
                if g == "scripts/build_wheel.py":
                    return set(), f"native_db_drift_conflict: {path}"
                if g.endswith("CMakeLists.txt"):
                    cm_dir = posixpath.dirname(g)
                    if (
                        cm_dir in ("", ".", "cpp")
                        or cf.startswith(f"{cm_dir}/")
                        or "modeling_v2" in g
                    ):
                        return set(), f"native_db_drift_conflict: {path}"
                elif g.endswith((".cmake", "Makefile")) and (
                    "modeling_v2" in g or g.startswith("cpp/cmake/")
                ):
                    return set(), f"native_db_drift_conflict: {path}"
                elif mv2_family_for_native_path(g) == mv2_family:
                    return set(), f"native_db_drift_conflict: {path}"
            if cf in known_files and drift_set and db.has_target_cone_drift_conflict(cf, drift_set):
                return set(), f"native_db_drift_conflict: {path}"
            family_tests = db.tests_touching_mv2_family(mv2_family)
            if not family_tests:
                return set(), f"native_zero_recorded_tests: modeling_v2/{mv2_family}"
            impacted |= family_tests
            continue

        # Gate 1: controlled native file membership
        if cf not in known_files:
            return set(), f"native_untracked_or_build_file: {path}"

        # Gate 1b: Post-Merge ELF `.init_array` non-registration `dlopen` constructor check
        if cf in dlopen_files:
            return set(), f"native_dlopen_initializer: {path}"

        raw_diff = diffs.get(path) or ""
        post_source = read_source(path)
        if not raw_diff.strip() or post_source is None:
            return set(), f"native_no_diff: {path}"

        pre_source = reconstruct_diff_pre_image(post_source, raw_diff)
        if pre_source is None:
            return set(), f"native_no_diff: {path}"

        pre_masked = mask_cpp_lexical(pre_source)
        post_masked = mask_cpp_lexical(post_source)
        if pre_masked is None or post_masked is None:
            return set(), f"native_unparsable: {path}"

        # Gate 2: `#include` and ABI pragma check (known `dlopen`-clean repo headers degrade to
        #         `TU ∪ Header` box; external/unknown/computed/`dlopen` `#include`s decline)
        is_tu = bool(_TU_FILE_RE.search(cf))
        pre_inc, pre_abi = _extract_directives(pre_source, pre_masked, is_tu_file=is_tu)
        post_inc, post_abi = _extract_directives(post_source, post_masked, is_tu_file=is_tu)
        extra_inc_headers, inc_ok = _resolve_changed_includes(
            cf, pre_inc, post_inc, known_files, dlopen_files
        )
        if not inc_ok:
            return set(), f"native_include_topology_changed: {path}"
        if pre_abi != post_abi:
            return set(), f"native_preprocessor_changed: {path}"

        # Gate 3: cross-language registration, weak hooks & top-level/in-class dynamic initializer check
        unsafe = _has_unsafe_top_level_or_binding_change(
            pre_source,
            pre_masked,
            post_source,
            post_masked,
            raw_diff,
            weak_hooks=weak_hooks,
        )
        if unsafe is not None:
            return set(), f"native_binding_or_ctor_changed: {path} ({unsafe})"

        # Gate 4: `db_commit..merge_base` directed CMake target-cone drift check
        if drift_set and db.has_target_cone_drift_conflict(cf, drift_set):
            return set(), f"native_db_drift_conflict: {path}"

        # Gate 5: non-empty recorded test set in TouchDB (`file-v1`) + included-header box union
        file_tests = db.tests_touching_file(cf)
        if not file_tests:
            return set(), f"native_zero_recorded_tests: {path}"
        impacted |= file_tests
        for inc_hdr in extra_inc_headers:
            impacted |= db.tests_touching_file(inc_hdr)

    return impacted, None
