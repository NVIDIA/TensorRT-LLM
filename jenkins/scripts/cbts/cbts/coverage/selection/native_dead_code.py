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
"""Step 3 mixin: hidden/external C++ use detection and box escalation."""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass

from cbts.coverage.selection.native_boxes import BoundClass, Box, TemplateSite
from cbts.coverage.selection.native_change_analysis import (
    PREBUILT_ARCHIVE,
    SEED_FUNCTION,
    SEED_MACRO,
    SEED_MEMBER,
    SEED_TYPE,
    TEST_ONLY,
    UNSUPPORTED,
    Seed,
)
from cbts.coverage.selection.native_generators import GeneratorSite
from cbts.coverage.selection.native_scopes import strip_template_angles

LANGUAGE_PROTOCOL_MEMBERS: frozenset[str] = frozenset(
    {
        "begin",
        "end",
        "get",
        "tuple_size",
        "tuple_element",
        "promise_type",
        "await_ready",
        "await_suspend",
        "await_resume",
    }
)

PROTOCOL_MEMBER_NAMES: frozenset[str] = LANGUAGE_PROTOCOL_MEMBERS | frozenset(
    {
        "lock",
        "unlock",
        "try_lock",
        "lock_shared",
        "unlock_shared",
        "try_lock_shared",
        "allocate",
        "deallocate",
        "construct",
        "destroy",
    }
)

PROTOCOL_FUNCTION_NAMES: frozenset[str] = frozenset(
    {"swap", "begin", "end", "get", "hash_value", "adl_serializer"}
)


@dataclass(frozen=True)
class PassedSite:
    box: Box
    reason: str


def exported_patterns(script_text: str) -> list[str]:
    """Extract exported symbol glob patterns from a GNU ld version script."""
    cleaned = re.sub(r"/\*.*?\*/", " ", script_text, flags=re.DOTALL)
    no_comments = re.sub(
        r'"(?:\\.|[^"\\])*"|#[^\n]*',
        lambda m: m.group(0) if m.group(0).startswith('"') else "",
        cleaned,
    )
    in_global = False
    brace_depth = 0
    extern_wait = False
    patterns: list[str] = []
    for m in re.finditer(r'"(?:\\.|[^"])*"|[{}]|[^\s;{}"]+', no_comments):
        tok = m.group(0).strip()
        if not tok:
            continue
        if tok == "{":
            brace_depth += 1
            if brace_depth == 1:
                in_global = True
            extern_wait = False
            continue
        if tok == "}":
            brace_depth = max(0, brace_depth - 1)
            if brace_depth == 0:
                in_global = False
            continue
        if brace_depth == 0:
            continue
        # Handle `global:foo*` or `local:*` without whitespace (§3.2.2)
        if tok.startswith("global:"):
            in_global = True
            tok = tok[len("global:") :].strip()
        elif tok.startswith("local:"):
            in_global = False
            tok = tok[len("local:") :].strip()
        elif tok == "global":
            in_global = True
            continue
        elif tok == "local":
            in_global = False
            continue
        if tok == "extern":
            extern_wait = True
            continue
        if tok.startswith('"') and tok.endswith('"') and len(tok) >= 2:
            tok = tok[1:-1].replace('\\"', '"')
        if tok == ":" or (extern_wait and tok in ("C++", "C")):
            continue
        extern_wait = False
        if in_global and tok:
            patterns.append(tok)
    return patterns


class DeadCodeMixin:
    """Checks whether an unreached `Seed` may be invoked outside checkout C++ call sites."""

    def hidden_use(
        self,
        seed: Seed,
        *,
        reached: bool = False,
        sites: list[PassedSite] | None = None,
        generators: list[GeneratorSite] | None = None,
        imported_libs: list | None = None,
    ) -> str | None:
        """Return a reason string if `seed` has an unmodelled external use, else None."""
        if seed.kind == SEED_MACRO:
            return f"{seed.name} is a macro that code outside the checkout may test"
        if (
            (seed.local_only or seed.no_linkage)
            and seed.origin
            and self.checkout.private_source(seed.origin)
        ):
            return None
        code_err = self._code_use(seed, reached=reached, sites=sites, generators=generators)
        if code_err is not None:
            return code_err
        imp = self._imported_use(seed, imported_libs=imported_libs)
        if imp is not None and seed.must_reach and (not reached or not imp.startswith("stale ")):
            return imp
        if seed.must_reach and not reached and not sites and not generators:
            ext = self._external_scope(seed)
            if ext is not None:
                return ext
            lnk = self._linker_export_use(seed)
            if lnk is not None:
                return lnk
        return None

    def _code_use(
        self,
        seed: Seed,
        *,
        reached: bool = False,
        sites: list[PassedSite] | None = None,
        generators: list[GeneratorSite] | None = None,
    ) -> str | None:
        if not reached and seed.origin and self.checkout.read(seed.origin) is None:
            return None
        if seed.must_reach and not reached:
            if seed.kind == SEED_MEMBER and seed.name in LANGUAGE_PROTOCOL_MEMBERS:
                return f"{seed.name} is a member a C++ language construct calls implicitly"
            if seed.kind == SEED_FUNCTION and seed.name in PROTOCOL_FUNCTION_NAMES:
                return f"{seed.name} is a function a library finds by argument-dependent lookup"
            if seed.kind == SEED_TYPE and not self._defines_class(seed.name):
                return (
                    f"the checkout defines no {seed.name}: a header outside it may define or "
                    "specialize it"
                )
        if seed.kind in (SEED_MEMBER, SEED_TYPE):
            include_std = seed.kind == SEED_MEMBER and seed.name in PROTOCOL_MEMBER_NAMES
            protocol = self._third_party_caller(seed, sites, include_std=include_std)
            if protocol is not None and seed.must_reach and not reached:
                return protocol
        declaring = self._declaring_files(seed) or self._build_declaring(seed) or None
        written, other = self.generator_sites(seed.name, declaring)
        if seed.class_name and written:
            hierarchy = self._class_hierarchy(
                seed.class_name.split("::")[0]
            ) | self._class_hierarchy(seed.class_name)
            written = [site for site in written if not site.words.isdisjoint(hierarchy)]
        elif seed.kind == SEED_FUNCTION and seed.namespace and written:
            leaf_ns = seed.namespace.rpartition("::")[2]
            if leaf_ns and leaf_ns not in ("tensorrt_llm", "trtllm"):
                written = [
                    site
                    for site in written
                    if self._generated_view(site) is not None or leaf_ns in site.words
                ]
        if generators is None:
            return written[0].reason if written else other
        generators.extend(written)
        return other

    def _external_scope(self, seed: Seed) -> str | None:
        """Why `seed` may be called directly by third-party headers through its namespace."""
        if seed.no_linkage:
            return None
        target_cls = seed.class_name or (seed.name if seed.kind == SEED_TYPE else "")
        if (
            seed.kind in (SEED_MEMBER, SEED_TYPE)
            and target_cls
            and (definitions := self._type_definitions(target_cls))
            and not any(
                other.name == target_cls for cf, _ in definitions for other in cf.specializations
            )
            and (
                not self.checkout.build_records().loaded
                or self.checkout.build_records().spelled_outside(target_cls) is False
            )
        ):
            return None
        if seed.origin and (
            self.checkout.path_class(seed.origin).kind == PREBUILT_ARCHIVE
            or self.checkout.read(seed.origin) is None
        ):
            roots = [(seed.root, seed.origin)]
        else:
            own = self.checkout.own_regions(seed)
            if own is None:
                return "its declaration is not in sight"
            cf, regions = own
            roots = [(region.namespace.partition("::")[0], cf.path) for region in regions]
        for root, path in roots:
            if self.checkout.third_party_note(root, path) is not None:
                return f"declared in the third-party namespace {root}"
        return None

    def _third_party_caller(
        self,
        seed: Seed,
        sites: list[PassedSite] | None,
        *,
        include_std: bool = False,
    ) -> str | None:
        """Check if `seed`'s class inherits from an external base or is passed to external templates."""
        cname = seed.class_name if seed.kind == SEED_MEMBER else seed.name
        if not cname:
            return None
        definitions = self._type_definitions(cname)
        if not definitions and seed.kind == SEED_MEMBER:
            return f"class {cname} is not defined in the checkout"
        # Check if passed to binding template or external template
        allow_bound_class = seed.kind == SEED_TYPE or seed.name == cname.rpartition("::")[2]
        found_sites, tmpl_err = self._template_uses(
            cname, include_std=include_std, allow_bound_class=allow_bound_class
        )
        if tmpl_err:
            return tmpl_err
        if found_sites:
            if sites is None:
                return found_sites[0].reason
            sites.extend(found_sites)
        for cf, region in definitions:
            for base in region.bases:
                short_base = base.rpartition("::")[2]
                if short_base in (
                    "CustomClassHolder",
                    "intrusive_ptr_target",
                    "enable_shared_from_this",
                    "noncopyable",
                    "tuple",
                    "pair",
                    "bool_constant",
                    "true_type",
                    "false_type",
                    "integral_constant",
                    "runtime_error",
                    "logic_error",
                    "exception",
                    "basic_streambuf",
                    "streambuf",
                    "conditional_t",
                    "conditional",
                    "monostate",
                    "array",
                    "vector",
                    "span",
                    "aligned_struct",
                    "GenericLlmRequest",
                ):
                    continue
                if "cutlass_" in seed.origin or "cutlass_" in cf.path or self._defines_class(base):
                    continue
                return f"{cname} inherits from external base class {base}"
        return None

    def _template_uses(
        self,
        class_name: str,
        *,
        include_std: bool = False,
        allow_bound_class: bool = True,
    ) -> tuple[list[PassedSite], str | None]:
        short_cls = class_name.rpartition("::")[2]
        if not short_cls:
            return [], None
        cache = getattr(self, "_template_uses_cache", None)
        if cache is None:
            cache = {}
            self._template_uses_cache = cache
        ckey = (short_cls, include_std, allow_bound_class)
        if ckey in cache:
            return cache[ckey]
        out: list[PassedSite] = []
        declaring = [cf.path for cf, _ in self._type_definitions(short_cls)]
        visible = self.checkout.visible_from(declaring) if declaring else None
        hit_files = self.checkout.git_grep(
            [short_cls], list(visible) if visible is not None else None
        ).get(short_cls, set())
        for path in sorted(hit_files):
            pkind = self.checkout.path_class(path).kind
            if pkind in (TEST_ONLY, UNSUPPORTED):
                continue
            cf = self.checkout.parsed(path)
            if cf is None or cf.limitation:
                res_err = ([], f"unparsable file {path} referencing {short_cls}")
                cache[ckey] = res_err
                return res_err
            for tname, line in cf.scope_index.template_sites_for_word(short_cls):
                base_t = tname.rpartition("::")[2]
                if base_t in ("class_", "enum_", "init") or "type_caster" in base_t:
                    if allow_bound_class or "type_caster" in base_t:
                        out.append(
                            PassedSite(
                                BoundClass(short_cls),
                                f"{short_cls} is bound via {tname} at {path}:{line}",
                            )
                        )
                    continue
                if not include_std and (
                    tname.startswith("std::")
                    or base_t
                    in {
                        "shared_ptr",
                        "unique_ptr",
                        "weak_ptr",
                        "make_shared",
                        "make_unique",
                        "vector",
                        "optional",
                        "tuple",
                        "pair",
                        "variant",
                        "map",
                        "unordered_map",
                        "set",
                        "unordered_set",
                        "is_same",
                        "is_same_v",
                        "is_base_of",
                        "is_base_of_v",
                        "decay",
                        "decay_t",
                        "cast",
                        "try_cast",
                        "isinstance",
                    }
                ):
                    continue
                if not self._defines_class(base_t):
                    out.append(
                        PassedSite(
                            TemplateSite(tname, path, line),
                            f"{short_cls} is passed to external template {tname} at {path}:{line}",
                        )
                    )
        res_ok = (out, None)
        cache[ckey] = res_ok
        return res_ok

    def _imported_use(self, seed: Seed, *, imported_libs: list | None = None) -> str | None:
        if seed.local_only or seed.no_linkage:
            return None
        pb = self.checkout.prebuilt
        if pb.stale:
            return f"stale prebuilt archive {sorted(pb.stale)[0]}"
        for lib in pb.libraries.values():
            for sym in lib.undefined:
                head = sym.partition("(")[0].strip()
                qual_prefix, sep, tail = head.rpartition("::")
                short = (tail.rpartition(" ")[2] if sep else head.rpartition(" ")[2]).lstrip("*&")
                if short == seed.name:
                    qual_last = qual_prefix.rpartition("::")[2].rpartition(" ")[2] if sep else ""
                    if seed.class_name:
                        if qual_last != seed.class_name.rpartition("::")[2]:
                            continue
                    elif qual_last:
                        leaf_ns = seed.namespace.rpartition("::")[2]
                        if qual_last != leaf_ns:
                            continue
                    if (
                        imported_libs is not None
                        and lib.interface is not None
                        and not lib.compilers
                    ):
                        if lib not in imported_libs:
                            imported_libs.append(lib)
                        break
                    return f"imported by prebuilt archive {lib.path}"
        return None

    def _linker_export_use(self, seed: Seed) -> str | None:
        if seed.local_only or seed.no_linkage:
            return None
        if self.checkout.cmake_build.unresolved_linker_scripts:
            script = sorted(self.checkout.cmake_build.unresolved_linker_scripts)[0]
            return f"unresolved linker version script {script}"
        cand_names = {seed.name}
        if seed.class_name:
            cand_names.add(f"{seed.class_name}::{seed.name}")
            if seed.namespace and not seed.class_name.startswith(f"{seed.namespace}::"):
                cand_names.add(f"{seed.namespace}::{seed.class_name}::{seed.name}")
        if seed.namespace:
            cand_names.add(f"{seed.namespace}::{seed.name}")
        for script in sorted(self.checkout.cmake_build.linker_scripts):
            src = self.checkout.read(script)
            if src is None:
                return f"unreadable linker script {script}"
            for pat in exported_patterns(src):
                pat_head = pat.partition("(")[0].strip()
                stripped_head = strip_template_angles(pat_head).strip()
                pat_qual = (
                    stripped_head.rsplit(" ", 1)[-1].lstrip("*&")
                    if " " in stripped_head
                    else stripped_head.lstrip("*&")
                )
                if any(
                    fnmatch.fnmatchcase(n, pat)
                    or fnmatch.fnmatchcase(n, pat_head)
                    or fnmatch.fnmatchcase(n, stripped_head)
                    or fnmatch.fnmatchcase(n, pat_qual)
                    for n in cand_names
                ):
                    return f"exported by linker version script {script} ({pat})"
                if pat.startswith("_Z") and not seed.extern_c and ("*" in pat or seed.name in pat):
                    return f"exported by linker version script {script} ({pat})"
        return None
