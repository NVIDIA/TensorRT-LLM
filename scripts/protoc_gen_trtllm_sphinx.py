#!/usr/bin/env python3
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
"""Envoy-style `protoc` plugin generating Sphinx reStructuredText for `contracts/engine/`.

Operates in two modes:
  1. Standard `protoc` plugin (`CodeGeneratorRequest` on stdin -> `CodeGeneratorResponse` on stdout)
     when invoked by `protoc --plugin=protoc-gen-trtllm_sphinx=... --trtllm_sphinx_out=...`.
  2. Standalone CLI driver (`--generate` or `--build-html`) to invoke `protoc` and optionally run
     `sphinx-build` with TensorRT-LLM's Sphinx configuration (`nvidia_sphinx_theme`).
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from google.protobuf import descriptor_pb2
from google.protobuf.compiler import plugin_pb2

_SCALAR_TYPE_NAMES: dict[int, str] = {
    descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE: "double",
    descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT: "float",
    descriptor_pb2.FieldDescriptorProto.TYPE_INT64: "int64",
    descriptor_pb2.FieldDescriptorProto.TYPE_UINT64: "uint64",
    descriptor_pb2.FieldDescriptorProto.TYPE_INT32: "int32",
    descriptor_pb2.FieldDescriptorProto.TYPE_FIXED64: "fixed64",
    descriptor_pb2.FieldDescriptorProto.TYPE_FIXED32: "fixed32",
    descriptor_pb2.FieldDescriptorProto.TYPE_BOOL: "bool",
    descriptor_pb2.FieldDescriptorProto.TYPE_STRING: "string",
    descriptor_pb2.FieldDescriptorProto.TYPE_BYTES: "bytes",
    descriptor_pb2.FieldDescriptorProto.TYPE_UINT32: "uint32",
    descriptor_pb2.FieldDescriptorProto.TYPE_SFIXED32: "sfixed32",
    descriptor_pb2.FieldDescriptorProto.TYPE_SFIXED64: "sfixed64",
    descriptor_pb2.FieldDescriptorProto.TYPE_SINT32: "sint32",
    descriptor_pb2.FieldDescriptorProto.TYPE_SINT64: "sint64",
}

_WELL_KNOWN_TYPE_URLS: dict[str, str] = {
    "google.protobuf.Any": "https://protobuf.dev/reference/protobuf/google.protobuf/#any",
    "google.protobuf.Duration": "https://protobuf.dev/reference/protobuf/google.protobuf/#duration",
    "google.protobuf.Empty": "https://protobuf.dev/reference/protobuf/google.protobuf/#empty",
    "google.protobuf.Struct": "https://protobuf.dev/reference/protobuf/google.protobuf/#struct",
    "google.protobuf.Timestamp": (
        "https://protobuf.dev/reference/protobuf/google.protobuf/#timestamp"
    ),
    "google.protobuf.Value": "https://protobuf.dev/reference/protobuf/google.protobuf/#value",
}

_WELL_KNOWN_JSON_EXAMPLES: dict[str, object] = {
    "google.protobuf.Any": {"@type": "type.googleapis.com/..."},
    "google.protobuf.Duration": "{...}",
    "google.protobuf.Empty": {},
    "google.protobuf.Struct": {"...": "..."},
    "google.protobuf.Timestamp": "{...}",
    "google.protobuf.Value": "...",
}

# Top-level sidebar chapters in exact navigation order.
# Entries of kind `"category"` render `engine/<key>/index.rst`; entries of kind `"singleton"` link
# directly to a single `.proto` file; `"extension_registry"` links to `extension_categories.rst`.
_ROOT_CHAPTERS: tuple[tuple[str, str, str, str], ...] = (
    (
        "category",
        "service",
        "gRPC Services",
        "Session streaming, control-plane discovery/health, out-of-band blob transfer, and "
        "operational admin RPCs.",
    ),
    (
        "singleton",
        "capability",
        "Capabilities",
        "Root engine capability snapshot and optional domain capability extensions.",
    ),
    (
        "extension_registry",
        "extension_categories",
        "Extension Registry",
        "All typed extension categories, host fields, and built-in schemas.",
    ),
    (
        "category",
        "inference",
        "Inference",
        "Session negotiation, per-request generation inputs, submission acknowledgments, and "
        "columnar output frames.",
    ),
    (
        "category",
        "config",
        "Request Configs",
        "Per-request feature parameters attached to ``InferenceRequest`` (each paired with its "
        "optional domain capability schema).",
    ),
    (
        "singleton",
        "parallelism",
        "Parallelism",
        "Activation-axis sharding and forward pipeline parallelism.",
    ),
    (
        "category",
        "disagg",
        "Disaggregated Serving",
        "Prefill/decode KV handoffs, rendezvous tickets, transfer backends, and disaggregation "
        "capabilities.",
    ),
    (
        "category",
        "telemetry",
        "Telemetry",
        "Engine load snapshots, per-iteration statistics, prefix KV cache events, tracing, and "
        "telemetry capabilities.",
    ),
    (
        "category",
        "admin",
        "Administration",
        "Profiling, online weight updates, prefix cache truncation, GPU memory parking/reports, "
        "and admin capabilities.",
    ),
    (
        "category",
        "core",
        "Protocol Primitives",
        "Execution phases, cancellation reasons, structured errors, endpoint addresses, build "
        "information, and typed extension envelopes.",
    ),
    (
        "category",
        "type",
        "Foundational Types",
        "Versions, tokens, token usage, dense tensor storage, parameter domains, numeric lists, "
        "and hash algorithms.",
    ),
    (
        "category",
        "extensions",
        "Provider Extensions",
        "Provider- and library-specific ``google.protobuf.Any`` extension schemas (see also the "
        ":ref:`Extension Registry <trtllm_engine_extension_categories>`).",
    ),
)

# Explicit per-category file ordering (relative to `engine/<category>/`); unlisted files append
# alphabetically after curated entries.
_CATEGORY_FILE_ORDER: dict[str, tuple[str, ...]] = {
    "service": (
        "session/v2/session_service.proto",
        "control/v2/control_service.proto",
        "blob/v2/blob_service.proto",
        "admin/v2/admin_service.proto",
    ),
    "inference": (
        "v2/session.proto",
        "v2/request.proto",
        "v2/output.proto",
    ),
    "disagg": (
        "v2/handoff.proto",
        "v2/capability.proto",
    ),
    "telemetry": (
        "v2/load.proto",
        "v2/iteration_stats.proto",
        "v2/kv_events.proto",
        "v2/tracing.proto",
        "v2/capability.proto",
    ),
    "admin": (
        "v2/profiling.proto",
        "v2/weights.proto",
        "v2/prefix_cache.proto",
        "v2/memory_status.proto",
        "v2/memory_report.proto",
        "v2/capability.proto",
    ),
    "core": (
        "v2/execution.proto",
        "v2/error.proto",
        "v2/address.proto",
        "v2/build.proto",
        "v2/extension.proto",
    ),
    "type": (
        "v2/version.proto",
        "v2/token.proto",
        "v2/usage.proto",
        "v2/tensor.proto",
        "v2/domain.proto",
        "v2/list.proto",
        "v2/hash.proto",
    ),
}

# Ordered entries for `config/index.rst`: either `("subindex", sub_key, title, desc, rel_files)`
# creating `engine/config/<sub_key>/index.rst` or `("file", rel_path)` linking directly.
_CONFIG_ENTRIES: tuple[tuple, ...] = (
    (
        "subindex",
        "decoding",
        "Decoding",
        "Token sampling, stopping criteria, beam search, and speculative decoding.",
        (
            "decoding/v2/sampling.proto",
            "decoding/v2/stop.proto",
            "decoding/v2/beam.proto",
            "decoding/v2/speculative.proto",
        ),
    ),
    ("file", "output/v2/output.proto"),
    ("file", "kv_cache/v2/kv_cache.proto"),
    ("file", "scheduling/v2/scheduling.proto"),
    (
        "subindex",
        "multimodal",
        "Multimodal",
        "Raw media mode, preprocessed tensor mode, media I/O options, and multimodal capabilities.",
        (
            "multimodal/v2/multimodal.proto",
            "multimodal/v2/media_io.proto",
            "multimodal/v2/capability.proto",
        ),
    ),
    ("file", "guided_decoding/v2/guided_decoding.proto"),
    ("file", "logits_processor/v2/logits_processor.proto"),
    ("file", "lora/v2/lora.proto"),
)

# Short menu labels where the page H1 carries the disambiguated form (e.g., menu `Capabilities`
# under `Telemetry` -> H1 `Telemetry Capabilities`). Every other page uses its exact H1 title.
_MENU_LABEL_OVERRIDES: dict[str, str] = {
    "engine/config/multimodal/v2/multimodal.proto": "Payloads",
    "engine/config/multimodal/v2/media_io.proto": "Media I/O",
    "engine/config/multimodal/v2/capability.proto": "Capabilities",
    "engine/disagg/v2/handoff.proto": "KV Handoffs",
    "engine/disagg/v2/capability.proto": "Capabilities",
    "engine/telemetry/v2/capability.proto": "Capabilities",
    "engine/admin/v2/capability.proto": "Capabilities",
}

# Messages with packed little-endian binary columns where a JSON skeleton is misleading.
_SKIP_JSON_SKELETON: frozenset[str] = frozenset(
    {
        "trtllm.engine.inference.v2.Frame",
        "trtllm.engine.inference.v2.PromptLogprobs",
    }
)

_LICENSE_LINE_RE = re.compile(
    r"^\s*(?:SPDX-FileCopyrightText:|SPDX-License-Identifier:|Licensed under|you may not use|"
    r"You may obtain|http://www\.apache\.org|Unless required|distributed under|WITHOUT WARRANTIES|"
    r"See the License|limitations under)",
    re.IGNORECASE,
)
_PROTODOC_TITLE_RE = re.compile(r"^\s*\[#protodoc-title:\s*(.+?)\s*\]\s*$")
_EXT_RE = re.compile(r"^\s*\[#extension:\s*([a-z0-9._-]+)\s*\]\s*$")
_EXT_CATEGORY_RE = re.compile(r"^\s*\[#extension-category:\s*([a-z0-9._-]+)\s*\]\s*$")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_LIST_ITEM_RE = re.compile(r"^([*-]|\d+\.)\s+(.*)$")


@dataclasses.dataclass(frozen=True)
class ParsedComment:
    """Cleaned comment text and extracted `[#...]` protodoc directives."""

    text: str
    title: str | None = None
    extension: str | None = None
    extension_category: str | None = None


@dataclasses.dataclass(frozen=True)
class RefTarget:
    """Sphinx `:ref:` target metadata for a protobuf symbol."""

    fqn: str
    display_name: str
    label: str
    kind: str
    proto_file: str


def _make_label(prefix: str, fqn: str) -> str:
    sanitized = re.sub(r"[^a-z0-9]+", "_", fqn.lower()).strip("_")
    return f"trtllm_proto_{prefix}_{sanitized}"


def _parse_comment(raw: str, *, strip_license: bool = False) -> ParsedComment:
    lines: list[str] = []
    title: str | None = None
    ext: str | None = None
    ext_category: str | None = None

    for raw_line in raw.splitlines():
        line = raw_line[1:] if raw_line.startswith(" ") else raw_line
        if strip_license and _LICENSE_LINE_RE.match(line):
            continue
        if re.fullmatch(r"\s*=+\s*", line):
            continue
        m_title = _PROTODOC_TITLE_RE.match(line)
        if m_title is not None:
            title = m_title.group(1)
            continue
        m_ext = _EXT_RE.match(line)
        if m_ext is not None:
            ext = m_ext.group(1)
            continue
        m_cat = _EXT_CATEGORY_RE.match(line)
        if m_cat is not None:
            ext_category = m_cat.group(1)
            continue
        lines.append(line.rstrip())

    return ParsedComment(
        text="\n".join(lines).strip(),
        title=title,
        extension=ext,
        extension_category=ext_category,
    )


def _extract_file_header(fd: descriptor_pb2.FileDescriptorProto) -> ParsedComment:
    raw_chunks: list[str] = []
    for loc in fd.source_code_info.location:
        if tuple(loc.path) in ((12,), (2,)):
            raw_chunks.extend(loc.leading_detached_comments)
            if loc.leading_comments:
                raw_chunks.append(loc.leading_comments)
    return _parse_comment("\n\n".join(raw_chunks), strip_license=True)


def _location_comments(
    fd: descriptor_pb2.FileDescriptorProto,
) -> dict[tuple[int, ...], ParsedComment]:
    out: dict[tuple[int, ...], ParsedComment] = {}
    for loc in fd.source_code_info.location:
        raw = loc.leading_comments or loc.trailing_comments
        if raw:
            out[tuple(loc.path)] = _parse_comment(raw)
    return out


class SymbolIndex:
    """Global symbol & extension-category index across all compiled `.proto` files."""

    def __init__(self, files: list[descriptor_pb2.FileDescriptorProto]) -> None:
        self.by_fqn: dict[str, RefTarget] = {}
        self.by_unique_name: dict[str, RefTarget | None] = {}
        self.extensions_by_point: dict[str, list[RefTarget]] = {}
        self.extension_hosts_by_category: dict[str, list[RefTarget]] = {}
        self.summary_by_fqn: dict[str, str] = {}

        for fd in files:
            locs = _location_comments(fd)
            pkg = fd.package
            for m_idx, msg in enumerate(fd.message_type):
                self._index_message(fd.name, pkg, (), msg, (4, m_idx), locs)
            for e_idx, en in enumerate(fd.enum_type):
                self._index_enum(fd.name, pkg, (), en)
            for s_idx, svc in enumerate(fd.service):
                svc_fqn = f"{pkg}.{svc.name}"
                svc_target = RefTarget(
                    fqn=svc_fqn,
                    display_name=svc.name,
                    label=_make_label("svc", svc_fqn),
                    kind="service",
                    proto_file=fd.name,
                )
                self._register(svc_target, svc.name)
                for mth in svc.method:
                    rpc_fqn = f"{svc_fqn}.{mth.name}"
                    rpc_short = f"{svc.name}.{mth.name}"
                    self._register(
                        RefTarget(
                            fqn=rpc_fqn,
                            display_name=rpc_short,
                            label=_make_label("rpc", rpc_fqn),
                            kind="rpc",
                            proto_file=fd.name,
                        ),
                        rpc_short,
                    )

    def _index_message(
        self,
        proto_file: str,
        pkg: str,
        parents: tuple[str, ...],
        msg: descriptor_pb2.DescriptorProto,
        path: tuple[int, ...],
        locs: dict[tuple[int, ...], ParsedComment],
    ) -> None:
        if msg.options.map_entry:
            return
        chain = (*parents, msg.name)
        qual = ".".join(chain)
        fqn = f"{pkg}.{qual}"
        target = RefTarget(
            fqn=fqn,
            display_name=qual,
            label=_make_label("msg", fqn),
            kind="message",
            proto_file=proto_file,
        )
        self._register(target, qual)
        if len(chain) > 1:
            self._register_alias(msg.name, target)

        meta = locs.get(path)
        if meta is not None and meta.text:
            first_para = meta.text.split("\n\n", 1)[0].replace("\n", " ").strip()
            self.summary_by_fqn[fqn] = first_para
        if meta is not None and meta.extension is not None:
            self.extensions_by_point.setdefault(meta.extension, []).append(target)

        synthetic_oneofs = {fld.oneof_index for fld in msg.field if fld.proto3_optional}
        for o_idx, oneof in enumerate(msg.oneof_decl):
            if o_idx in synthetic_oneofs:
                continue
            oo_fqn = f"{fqn}.{oneof.name}"
            oo_short = f"{qual}.{oneof.name}"
            self._register(
                RefTarget(
                    fqn=oo_fqn,
                    display_name=oo_short,
                    label=_make_label("oneof", oo_fqn),
                    kind="oneof",
                    proto_file=proto_file,
                ),
                oo_short,
            )

        for f_idx, fld in enumerate(msg.field):
            fld_fqn = f"{fqn}.{fld.name}"
            fld_short = f"{qual}.{fld.name}"
            fld_target = RefTarget(
                fqn=fld_fqn,
                display_name=fld_short,
                label=_make_label("fld", fld_fqn),
                kind="field",
                proto_file=proto_file,
            )
            self._register(fld_target, fld_short)
            f_meta = locs.get((*path, 2, f_idx))
            if f_meta is not None and f_meta.extension_category is not None:
                cat = f_meta.extension_category
                self.extension_hosts_by_category.setdefault(cat, []).append(fld_target)
                cat_target = RefTarget(
                    fqn=cat,
                    display_name=cat,
                    label=_make_label("extcat", cat),
                    kind="extension_category",
                    proto_file="engine/extension_categories.rst",
                )
                self._register(cat_target, cat)

        for n_idx, nested in enumerate(msg.nested_type):
            self._index_message(proto_file, pkg, chain, nested, (*path, 3, n_idx), locs)
        for e_idx, en in enumerate(msg.enum_type):
            self._index_enum(proto_file, pkg, chain, en)

    def _index_enum(
        self,
        proto_file: str,
        pkg: str,
        parents: tuple[str, ...],
        en: descriptor_pb2.EnumDescriptorProto,
    ) -> None:
        chain = (*parents, en.name)
        qual = ".".join(chain)
        fqn = f"{pkg}.{qual}"
        self._register(
            RefTarget(
                fqn=fqn,
                display_name=qual,
                label=_make_label("enum", fqn),
                kind="enum",
                proto_file=proto_file,
            ),
            qual,
        )
        for val in en.value:
            val_fqn = f"{fqn}.{val.name}"
            disp = f"{'.'.join(parents)}.{val.name}" if parents else val.name
            val_target = RefTarget(
                fqn=val_fqn,
                display_name=disp,
                label=_make_label("ev", val_fqn),
                kind="enum_value",
                proto_file=proto_file,
            )
            self._register(val_target, val.name)
            self._register_alias(f"{qual}.{val.name}", val_target)
            if parents:
                self._register_alias(f"{'.'.join(parents)}.{val.name}", val_target)

    def _register(self, target: RefTarget, short_key: str) -> None:
        self.by_fqn[target.fqn] = target
        self._register_alias(short_key, target)

    def _register_alias(self, alias: str, target: RefTarget) -> None:
        if alias in self.by_unique_name:
            if self.by_unique_name[alias] != target:
                self.by_unique_name[alias] = None
        else:
            self.by_unique_name[alias] = target

    def resolve_token(self, token: str) -> RefTarget | None:
        clean = token.strip().lstrip(".")
        if clean in self.by_fqn:
            return self.by_fqn[clean]
        cand = self.by_unique_name.get(clean)
        if cand is not None:
            return cand
        parts = clean.split(".")
        if len(parts) == 2:
            parent = self.by_unique_name.get(parts[0])
            if parent is not None:
                member = self.by_fqn.get(f"{parent.fqn}.{parts[1]}")
                if member is not None:
                    return member
        return None


def _escape_plain_rst(text: str) -> str:
    """Escape rST-sensitive inline characters outside backtick spans while keeping `**bold**`."""
    text = text.replace("\\", "\\\\")
    tokens = re.split(r"(\*\*[^*]+\*\*)", text)
    out: list[str] = []
    for i, chunk in enumerate(tokens):
        if i % 2 == 1:
            out.append(chunk)
        else:
            escaped = chunk.replace("*", "\\*").replace("|", "\\|")
            escaped = re.sub(r"_(\s|$)", r"\_\1", escaped)
            out.append(escaped)
    return "".join(out)


def _render_inline_rst(text: str, index: SymbolIndex) -> str:
    parts: list[str] = []
    pos = 0
    for match in _INLINE_CODE_RE.finditer(text):
        parts.append(_escape_plain_rst(text[pos : match.start()]))
        code_token = match.group(1)
        clean = code_token.strip()
        if clean in _WELL_KNOWN_TYPE_URLS:
            url = _WELL_KNOWN_TYPE_URLS[clean]
            parts.append(f"`{clean} <{url}>`__")
        else:
            target = index.resolve_token(clean)
            if target is not None:
                parts.append(f":ref:`{clean} <{target.label}>`")
            else:
                parts.append(f"``{code_token}``")
        pos = match.end()
    parts.append(_escape_plain_rst(text[pos:]))
    return "".join(parts)


def _render_prose_rst(text: str, index: SymbolIndex, indent: str = "") -> str:
    if not text:
        return ""
    blocks: list[str] = []
    para_lines: list[str] = []
    list_items: list[tuple[str, str]] = []

    def flush_para() -> None:
        if not para_lines:
            return
        joined = " ".join(para_lines)
        para_lines.clear()
        for prefix, directive in (("Note:", "note"), ("Warning:", "warning")):
            if joined.startswith(prefix):
                body = _render_inline_rst(joined[len(prefix) :].strip(), index)
                blocks.append(f"{indent}.. {directive}::\n\n{indent}   {body}")
                return
        blocks.append(f"{indent}{_render_inline_rst(joined, index)}")

    def flush_list() -> None:
        if not list_items:
            return
        rendered_items: list[str] = []
        for marker, item_text in list_items:
            bullet = "*" if marker in ("*", "-") else marker
            rendered_items.append(f"{indent}{bullet} {_render_inline_rst(item_text, index)}")
        blocks.append("\n".join(rendered_items))
        list_items.clear()

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            flush_para()
            flush_list()
            continue
        m_list = _LIST_ITEM_RE.match(stripped)
        if m_list is not None:
            flush_para()
            list_items.append((m_list.group(1), m_list.group(2)))
        elif list_items and raw_line.startswith(("  ", "\t")):
            marker, prev = list_items[-1]
            list_items[-1] = (marker, f"{prev} {stripped}")
        else:
            flush_list()
            para_lines.append(stripped)

    flush_para()
    flush_list()
    return "\n\n".join(blocks)


def _format_type_rst(
    type_name: str,
    scalar_type: int,
    index: SymbolIndex,
    current_pkg: str,
) -> str:
    if scalar_type in _SCALAR_TYPE_NAMES:
        return f"``{_SCALAR_TYPE_NAMES[scalar_type]}``"
    fqn = type_name.lstrip(".")
    if fqn in _WELL_KNOWN_TYPE_URLS:
        short = fqn.removeprefix("google.protobuf.")
        return f"`google.protobuf.{short} <{_WELL_KNOWN_TYPE_URLS[fqn]}>`__"
    target = index.by_fqn.get(fqn)
    if target is not None:
        short = target.display_name
        display = (
            short
            if index.by_unique_name.get(short) == target
            else (fqn.removeprefix(f"{current_pkg}.") if fqn.startswith(f"{current_pkg}.") else fqn)
        )
        return f":ref:`{display} <{target.label}>`"
    display = fqn.removeprefix(f"{current_pkg}.") if fqn.startswith(f"{current_pkg}.") else fqn
    return f"``{display}``"


def _json_skeleton_for_message(
    msg: descriptor_pb2.DescriptorProto,
    pkg: str,
    qual: str,
) -> tuple[str, list[tuple[str, list[str]]]]:
    """Return `(json_text, oneof_notes)` selecting only the first branch of each real `oneof`."""
    map_entries = {f".{pkg}.{qual}.{nt.name}": nt for nt in msg.nested_type if nt.options.map_entry}
    synthetic_oneofs = {fld.oneof_index for fld in msg.field if fld.proto3_optional}
    seen_oneofs: set[int] = set()
    oneof_notes: list[tuple[str, list[str]]] = []
    for o_idx, oneof in enumerate(msg.oneof_decl):
        if o_idx in synthetic_oneofs:
            continue
        branches = [
            fld.name
            for fld in msg.field
            if fld.HasField("oneof_index") and fld.oneof_index == o_idx
        ]
        if len(branches) > 1:
            oneof_notes.append((oneof.name, branches))

    skeleton: dict[str, object] = {}
    for fld in msg.field:
        if fld.HasField("oneof_index") and fld.oneof_index not in synthetic_oneofs:
            if fld.oneof_index in seen_oneofs:
                continue
            seen_oneofs.add(fld.oneof_index)
        if fld.type_name in map_entries:
            skeleton[fld.name] = {"...": "..."}
            continue
        is_rep = fld.label == descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED
        if is_rep:
            skeleton[fld.name] = []
            continue
        if (
            fld.type in _SCALAR_TYPE_NAMES
            or fld.type == descriptor_pb2.FieldDescriptorProto.TYPE_ENUM
        ):
            skeleton[fld.name] = "..."
        else:
            fqn = fld.type_name.lstrip(".")
            skeleton[fld.name] = _WELL_KNOWN_JSON_EXAMPLES.get(fqn, {"...": "..."})
    return json.dumps(skeleton, indent=2), oneof_notes


def _underline(title: str, char: str) -> str:
    return f"{title}\n{char * max(len(title), 3)}"


def _render_proto_rst(
    fd: descriptor_pb2.FileDescriptorProto,
    index: SymbolIndex,
) -> tuple[str, str]:
    """Return `(page_title, rst_content)` for one `.proto` file."""
    header = _extract_file_header(fd)
    locs = _location_comments(fd)
    page_title = header.title or fd.name.removeprefix("engine/")

    out: list[str] = [
        f".. _trtllm_proto_file_{re.sub(r'[^a-z0-9]+', '_', fd.name.lower())}:",
        "",
        _underline(page_title, "="),
        "",
        f"Proto source: ``contracts/{fd.name}`` | Package: ``{fd.package}``",
        "",
    ]
    if header.text:
        out.append(_render_prose_rst(header.text, index))
        out.append("")

    if fd.name == "engine/capability/v2/capability.proto":
        cap_targets = sorted(
            index.extensions_by_point.get("trtllm.engine.capability", ()),
            key=lambda t: t.display_name,
        )
        if cap_targets:
            out.extend(
                [
                    ".. list-table:: Optional Domain Capabilities (``trtllm.engine.capability``)",
                    "   :header-rows: 1",
                    "   :widths: 26 24 50",
                    "",
                    "   * - Capability",
                    "     - Owning Proto",
                    "     - Summary",
                ]
            )
            for ct in cap_targets:
                summary = _render_inline_rst(index.summary_by_fqn.get(ct.fqn, ""), index)
                out.extend(
                    [
                        f"   * - :ref:`{ct.display_name} <{ct.label}>`",
                        f"     - ``{ct.proto_file.removeprefix('engine/')}``",
                        f"     - {summary}",
                    ]
                )
            out.append("")

    top_services = list(fd.service)
    top_messages_summary = [m for m in fd.message_type if not m.options.map_entry]
    top_enums_summary = list(fd.enum_type)
    if len(top_services) + len(top_messages_summary) + len(top_enums_summary) >= 4:
        out.append(".. admonition:: On This Page")
        out.append("   :class: note")
        out.append("")
        if top_services:
            links = ", ".join(
                f":ref:`{s.name} <{_make_label('svc', f'{fd.package}.{s.name}')}>`"
                for s in top_services
            )
            out.append(f"   * **Services**: {links}")
        if top_messages_summary:
            links = ", ".join(
                f":ref:`{m.name} <{_make_label('msg', f'{fd.package}.{m.name}')}>`"
                for m in top_messages_summary
            )
            out.append(f"   * **Messages**: {links}")
        if top_enums_summary:
            links = ", ".join(
                f":ref:`{e.name} <{_make_label('enum', f'{fd.package}.{e.name}')}>`"
                for e in top_enums_summary
            )
            out.append(f"   * **Enums**: {links}")
        out.append("")

    if fd.service:
        out.append(_underline("gRPC Services", "-"))
        out.append("")
        for s_idx, svc in enumerate(fd.service):
            svc_fqn = f"{fd.package}.{svc.name}"
            svc_label = _make_label("svc", svc_fqn)
            out.append(f".. _{svc_label}:")
            out.append("")
            out.append(_underline(svc.name, "~"))
            out.append("")
            s_meta = locs.get((6, s_idx))
            if s_meta and s_meta.text:
                out.append(_render_prose_rst(s_meta.text, index))
                out.append("")

            for m_idx, mth in enumerate(svc.method):
                rpc_fqn = f"{svc_fqn}.{mth.name}"
                rpc_label = _make_label("rpc", rpc_fqn)
                in_t = _format_type_rst(mth.input_type, 0, index, fd.package)
                out_t = _format_type_rst(mth.output_type, 0, index, fd.package)
                in_stream = "stream " if mth.client_streaming else ""
                out_stream = "stream " if mth.server_streaming else ""
                out.append(f".. _{rpc_label}:")
                out.append("")
                out.append(f"**{mth.name}** ({in_stream}{in_t}) returns ({out_stream}{out_t})")
                m_meta = locs.get((6, s_idx, 2, m_idx))
                if m_meta and m_meta.text:
                    out.append("")
                    out.append(_render_prose_rst(m_meta.text, index, indent="  "))
                out.append("")

    def emit_message(
        msg: descriptor_pb2.DescriptorProto,
        path: tuple[int, ...],
        parents: tuple[str, ...],
    ) -> None:
        if msg.options.map_entry:
            return
        chain = (*parents, msg.name)
        qual = ".".join(chain)
        fqn = f"{fd.package}.{qual}"
        msg_label = _make_label("msg", fqn)
        m_meta = locs.get(path)

        out.append(f".. _{msg_label}:")
        out.append("")
        out.append(_underline(qual, "~"))
        out.append("")

        if m_meta and m_meta.extension:
            cat_target = index.resolve_token(m_meta.extension)
            cat_ref = (
                f":ref:`{m_meta.extension} <{cat_target.label}>`"
                if cat_target is not None
                else f"``{m_meta.extension}``"
            )
            out.append(".. admonition:: Typed Extension Schema")
            out.append("   :class: note")
            out.append("")
            out.append(f"   * **Extension Category**: {cat_ref}")
            out.append(f"   * **Type URL**: ``type.googleapis.com/{fqn}``")
            out.append("")

        if m_meta and m_meta.text:
            out.append(_render_prose_rst(m_meta.text, index))
            out.append("")

        if msg.field and fqn not in _SKIP_JSON_SKELETON:
            skeleton, oneof_notes = _json_skeleton_for_message(msg, fd.package, qual)
            out.append(".. admonition:: Wire JSON Skeleton")
            out.append("   :class: dropdown")
            out.append("")
            out.append("   .. code-block:: json")
            out.append("")
            for sline in skeleton.splitlines():
                out.append(f"      {sline}")
            if oneof_notes:
                out.append("")
                for oo_name, oo_branches in oneof_notes:
                    alts = ", ".join(f"``{b}``" for b in oo_branches)
                    out.append(
                        f"   *Oneof* ``{oo_name}`` *shows one representative branch; "
                        f"mutually exclusive alternatives*: {alts}."
                    )
            out.append("")

        synthetic_oneofs = {fld.oneof_index for fld in msg.field if fld.proto3_optional}
        for o_idx, oneof in enumerate(msg.oneof_decl):
            if o_idx in synthetic_oneofs:
                continue
            branches = [
                f":ref:`{fld.name} <{_make_label('fld', f'{fqn}.{fld.name}')}>`"
                for fld in msg.field
                if fld.HasField("oneof_index") and fld.oneof_index == o_idx
            ]
            o_meta = locs.get((*path, 8, o_idx))
            oo_label = _make_label("oneof", f"{fqn}.{oneof.name}")
            out.append(f".. _{oo_label}:")
            out.append("")
            out.append(f".. admonition:: Oneof: ``{oneof.name}``")
            out.append("   :class: tip")
            out.append("")
            if o_meta and o_meta.text:
                out.append(_render_prose_rst(o_meta.text, index, indent="   "))
                out.append("")
            out.append(f"   Mutually exclusive branches: {', '.join(branches)}.")
            out.append("")

        map_entries = {
            f".{fd.package}.{qual}.{nt.name}": nt for nt in msg.nested_type if nt.options.map_entry
        }
        for f_idx, fld in enumerate(msg.field):
            fld_fqn = f"{fqn}.{fld.name}"
            fld_label = _make_label("fld", fld_fqn)
            f_meta = locs.get((*path, 2, f_idx))

            if fld.type_name in map_entries:
                me = map_entries[fld.type_name]
                k_rst = _format_type_rst(me.field[0].type_name, me.field[0].type, index, fd.package)
                v_rst = _format_type_rst(me.field[1].type_name, me.field[1].type, index, fd.package)
                type_desc = f"map<{k_rst}, {v_rst}>"
            else:
                type_desc = _format_type_rst(fld.type_name, fld.type, index, fd.package)

            qualifiers: list[str] = []
            if fld.proto3_optional:
                qualifiers.append("*optional*")
            elif (
                fld.label == descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED
                and fld.type_name not in map_entries
            ):
                qualifiers.append("*repeated*")
            if fld.HasField("oneof_index") and fld.oneof_index not in synthetic_oneofs:
                qualifiers.append(f"*oneof* ``{msg.oneof_decl[fld.oneof_index].name}``")

            qual_suffix = f", {', '.join(qualifiers)}" if qualifiers else ""
            out.append(f".. _{fld_label}:")
            out.append("")
            out.append(f"**{fld.name}** *(field #{fld.number})*")
            f_prose = _render_prose_rst(f_meta.text, index, indent="  ") if f_meta else ""
            if f_prose:
                first_line, *rest_lines = f_prose.splitlines()
                out.append(f"  ({type_desc}{qual_suffix}) {first_line.lstrip()}")
                out.extend(rest_lines)
            else:
                out.append(f"  ({type_desc}{qual_suffix})")

            if f_meta and f_meta.extension_category:
                cat = f_meta.extension_category
                cat_label = _make_label("extcat", cat)
                ext_targets = sorted(
                    index.extensions_by_point.get(cat, ()),
                    key=lambda t: t.fqn,
                )
                out.append("")
                if ext_targets:
                    out.append(
                        f"  Extension category :ref:`{cat} <{cat_label}>` (built-in schemas):"
                    )
                    out.append("")
                    for et in ext_targets:
                        out.append(
                            f"  * :ref:`{et.display_name} <{et.label}>` "
                            f"(``type.googleapis.com/{et.fqn}``)"
                        )
                else:
                    out.append(f"  Extension category: :ref:`{cat} <{cat_label}>`.")
            out.append("")

        if msg.reserved_range:
            ranges = ", ".join(
                f"``{r.start}``" if r.end == r.start + 1 else f"``{r.start}..{r.end - 1}``"
                for r in msg.reserved_range
            )
            out.append(f"*Reserved hot-path field numbers*: {ranges}")
            out.append("")

        for n_idx, nested in enumerate(msg.nested_type):
            emit_message(nested, (*path, 3, n_idx), chain)

    def emit_enum(
        en: descriptor_pb2.EnumDescriptorProto,
        path: tuple[int, ...],
        parents: tuple[str, ...],
    ) -> None:
        chain = (*parents, en.name)
        qual = ".".join(chain)
        fqn = f"{fd.package}.{qual}"
        en_label = _make_label("enum", fqn)
        e_meta = locs.get(path)

        out.append(f".. _{en_label}:")
        out.append("")
        out.append(_underline(f"Enum {qual}", "~"))
        out.append("")
        if e_meta and e_meta.text:
            out.append(_render_prose_rst(e_meta.text, index))
            out.append("")

        for v_idx, val in enumerate(en.value):
            val_fqn = f"{fqn}.{val.name}"
            val_label = _make_label("ev", val_fqn)
            v_meta = locs.get((*path, 2, v_idx))
            out.append(f".. _{val_label}:")
            out.append("")
            out.append(f"**{val.name}** ``= {val.number}``")
            if v_meta and v_meta.text:
                out.append(_render_prose_rst(v_meta.text, index, indent="  "))
            out.append("")

    top_messages = [m for m in fd.message_type if not m.options.map_entry]
    if top_messages:
        out.append(_underline("Messages", "-"))
        out.append("")
        for m_idx, msg in enumerate(fd.message_type):
            emit_message(msg, (4, m_idx), ())

    nested_enums: list[
        tuple[descriptor_pb2.EnumDescriptorProto, tuple[int, ...], tuple[str, ...]]
    ] = []

    def collect_nested_enums(
        msg: descriptor_pb2.DescriptorProto,
        path: tuple[int, ...],
        parents: tuple[str, ...],
    ) -> None:
        if msg.options.map_entry:
            return
        chain = (*parents, msg.name)
        for e_idx, en in enumerate(msg.enum_type):
            nested_enums.append((en, (*path, 4, e_idx), chain))
        for n_idx, nested in enumerate(msg.nested_type):
            collect_nested_enums(nested, (*path, 3, n_idx), chain)

    for m_idx, msg in enumerate(fd.message_type):
        collect_nested_enums(msg, (4, m_idx), ())

    if fd.enum_type or nested_enums:
        out.append(_underline("Enumerations", "-"))
        out.append("")
        for e_idx, en in enumerate(fd.enum_type):
            emit_enum(en, (5, e_idx), ())
        for en, e_path, e_parents in nested_enums:
            emit_enum(en, e_path, e_parents)

    return page_title, "\n".join(out).rstrip() + "\n"


def _category_of(proto_name: str) -> str:
    parts = Path(proto_name).parts
    return parts[1] if len(parts) >= 2 and parts[0] == "engine" else parts[0]


def _sort_category_files(cat_key: str, files: list[str]) -> list[str]:
    order = _CATEGORY_FILE_ORDER.get(cat_key, ())
    rank = {rel: idx for idx, rel in enumerate(order)}
    prefix = f"engine/{cat_key}/"
    return sorted(
        files,
        key=lambda f: (rank.get(f.removeprefix(prefix), len(rank)), f),
    )


def _render_extension_registry_page(index: SymbolIndex) -> str:
    all_cats = sorted(
        set(index.extension_hosts_by_category) | set(index.extensions_by_point)
    )
    out: list[str] = [
        ".. _trtllm_engine_extension_categories:",
        "",
        _underline("Extension Registry", "="),
        "",
        "Complete registry of all ``TypedExtensionConfig`` extension categories across "
        "``contracts/engine/``. Every schema tagged ``[#extension: <category>]`` is valid in any "
        "host field tagged ``[#extension-category: <category>]``.",
        "",
    ]
    for cat in all_cats:
        cat_label = _make_label("extcat", cat)
        hosts = sorted(
            index.extension_hosts_by_category.get(cat, ()),
            key=lambda t: t.fqn,
        )
        payloads = sorted(
            index.extensions_by_point.get(cat, ()),
            key=lambda t: t.fqn,
        )
        out.append(f".. _{cat_label}:")
        out.append("")
        out.append(_underline(cat, "-"))
        out.append("")
        if hosts:
            host_links = ", ".join(f":ref:`{h.display_name} <{h.label}>`" for h in hosts)
            out.append(f"* **Host fields**: {host_links}")
        if payloads:
            out.append("* **Built-in schemas**:")
            out.append("")
            for pt in payloads:
                out.append(
                    f"  * :ref:`{pt.display_name} <{pt.label}>` "
                    f"(``type.googleapis.com/{pt.fqn}``)"
                )
        else:
            out.append(
                "* **Built-in schemas**: *Open category (for runtime-registered or out-of-tree "
                "extensions).* "
            )
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def _menu_label(fname: str, titles_by_file: dict[str, str]) -> str:
    return _MENU_LABEL_OVERRIDES.get(fname, titles_by_file[fname])


def _build_index_pages(
    files: list[descriptor_pb2.FileDescriptorProto],
    titles_by_file: dict[str, str],
    index: SymbolIndex,
) -> dict[str, str]:
    grouped: dict[str, list[str]] = {}
    for fd in files:
        grouped.setdefault(_category_of(fd.name), []).append(fd.name)

    known_cats = {k for kind, k, _, _ in _ROOT_CHAPTERS if kind in ("category", "singleton")}
    unknown = sorted(set(grouped) - known_cats)
    if unknown:
        raise ValueError(
            f"Unmapped top-level proto directories under contracts/engine/: {unknown}. "
            "Add them to _ROOT_CHAPTERS in scripts/protoc_gen_trtllm_sphinx.py."
        )

    pages: dict[str, str] = {}
    pages["engine/extension_categories.rst"] = _render_extension_registry_page(index)

    def _quick_ref(symbol: str) -> str:
        t = index.resolve_token(symbol)
        return f":ref:`{symbol} <{t.label}>`" if t is not None else f"``{symbol}``"

    root_lines: list[str] = [
        ".. _trtllm_engine_proto_reference:",
        "",
        _underline("Engine Protocol Reference (Protobuf)", "="),
        "",
        "Formal Protobuf wire and service specification for the TensorRT-LLM serving engine "
        "contract (``contracts/engine/``).",
        "",
        ".. list-table:: Key Entry Points",
        "   :header-rows: 1",
        "   :widths: 28 72",
        "",
        "   * - Entry Point",
        "     - Role",
        f"   * - {_quick_ref('SessionService')}",
        "     - Bidirectional multiplexed inference session stream (submit, cancel, frames, notices).",
        f"   * - {_quick_ref('ControlService')}",
        "     - Capability discovery, health checks, load snapshots, LoRA/KV queries, handoff release.",
        f"   * - {_quick_ref('BlobService')}",
        "     - Out-of-band large tensor, media, and memory-report blob upload/fetch/release.",
        f"   * - {_quick_ref('AdminService')}",
        "     - Profiling, GPU memory sleep/wakeup, online RL weight updates, and memory reports.",
        f"   * - {_quick_ref('InferenceRequest')} / {_quick_ref('Frame')}",
        "     - Per-request submission inputs and packed columnar output frames.",
        f"   * - {_quick_ref('EngineCapabilities')}",
        "     - Core engine limits plus optional domain capability extensions.",
        "   * - :ref:`Extension Registry <trtllm_engine_extension_categories>`",
        "     - All ``TypedExtensionConfig`` extension categories, host fields, and built-in schemas.",
        "",
        ".. toctree::",
        "   :maxdepth: 3",
        "   :titlesonly:",
        "",
    ]

    for ch_kind, cat_key, cat_title, cat_desc in _ROOT_CHAPTERS:
        if ch_kind == "extension_registry":
            root_lines.append(f"   {cat_title} <extension_categories>")
            continue

        cat_files = _sort_category_files(cat_key, grouped.get(cat_key, []))
        if not cat_files:
            continue

        if ch_kind == "singleton" and len(cat_files) == 1:
            only = cat_files[0].removeprefix("engine/")
            label = _menu_label(cat_files[0], titles_by_file)
            root_lines.append(f"   {label} <{only}>")
            continue

        root_lines.append(f"   {cat_key}/index")
        cat_lines: list[str] = [
            f".. _trtllm_engine_proto_cat_{cat_key}:",
            "",
            _underline(cat_title, "="),
            "",
            cat_desc,
            "",
        ]
        if cat_key == "config":
            rel_to_fname = {f.removeprefix("engine/config/"): f for f in cat_files}
            assigned: set[str] = set()
            cat_lines.extend([".. toctree::", "   :maxdepth: 2", "   :titlesonly:", ""])
            for entry in _CONFIG_ENTRIES:
                if entry[0] == "file":
                    rel = entry[1]
                    if rel in rel_to_fname:
                        assigned.add(rel)
                        label = _menu_label(rel_to_fname[rel], titles_by_file)
                        cat_lines.append(f"   {label} <{rel}>")
                elif entry[0] == "subindex":
                    _, sub_key, sub_title, sub_desc, sub_rels = entry
                    present = [r for r in sub_rels if r in rel_to_fname]
                    if not present:
                        continue
                    cat_lines.append(f"   {sub_key}/index")
                    sub_lines: list[str] = [
                        f".. _trtllm_engine_proto_cat_config_{sub_key}:",
                        "",
                        _underline(sub_title, "="),
                        "",
                        sub_desc,
                        "",
                        ".. toctree::",
                        "   :maxdepth: 1",
                        "   :titlesonly:",
                        "",
                    ]
                    for rel in present:
                        assigned.add(rel)
                        label = _menu_label(rel_to_fname[rel], titles_by_file)
                        rel_from_sub = rel.removeprefix(f"{sub_key}/")
                        sub_lines.append(f"   {label} <{rel_from_sub}>")
                    sub_lines.append("")
                    pages[f"engine/config/{sub_key}/index.rst"] = "\n".join(sub_lines)
            for rel in sorted(set(rel_to_fname) - assigned):
                label = _menu_label(rel_to_fname[rel], titles_by_file)
                cat_lines.append(f"   {label} <{rel}>")
            cat_lines.append("")
        else:
            cat_lines.extend([".. toctree::", "   :maxdepth: 1", "   :titlesonly:", ""])
            for fname in cat_files:
                rel_without_prefix = fname.removeprefix(f"engine/{cat_key}/")
                label = _menu_label(fname, titles_by_file)
                cat_lines.append(f"   {label} <{rel_without_prefix}>")
            cat_lines.append("")
        pages[f"engine/{cat_key}/index.rst"] = "\n".join(cat_lines)

    root_lines.append("")
    pages["engine/index.rst"] = "\n".join(root_lines)
    return pages


def run_protoc_plugin() -> int:
    """Execute standard `CodeGeneratorRequest` -> `CodeGeneratorResponse` over stdio."""
    req = plugin_pb2.CodeGeneratorRequest()
    req.ParseFromString(sys.stdin.buffer.read())

    resp = plugin_pb2.CodeGeneratorResponse()
    resp.supported_features = plugin_pb2.CodeGeneratorResponse.FEATURE_PROTO3_OPTIONAL

    target_set = set(req.file_to_generate)
    own_files = sorted(
        (f for f in req.proto_file if f.name in target_set and f.name.startswith("engine/")),
        key=lambda f: f.name,
    )
    index = SymbolIndex(own_files)
    titles_by_file: dict[str, str] = {}

    for fd in own_files:
        title, rst_body = _render_proto_rst(fd, index)
        titles_by_file[fd.name] = title
        out_file = resp.file.add()
        out_file.name = f"{fd.name}.rst"
        out_file.content = rst_body

    for idx_rel_path, idx_content in sorted(
        _build_index_pages(own_files, titles_by_file, index).items()
    ):
        out_file = resp.file.add()
        out_file.name = idx_rel_path
        out_file.content = idx_content

    sys.stdout.buffer.write(resp.SerializeToString())
    return 0


def _discover_protoc(explicit_protoc: Path | None) -> tuple[list[str], Path | None]:
    builtin_inc: Path | None = None
    spec = importlib.util.find_spec("grpc_tools")
    if spec is not None and spec.origin is not None:
        cand = Path(spec.origin).parent / "_proto"
        if cand.is_dir():
            builtin_inc = cand

    if explicit_protoc is not None:
        if not explicit_protoc.is_file():
            raise FileNotFoundError(f"protoc binary not found: {explicit_protoc}")
        return [str(explicit_protoc.resolve())], builtin_inc

    if spec is not None:
        return [sys.executable, "-m", "grpc_tools.protoc"], builtin_inc

    found = shutil.which("protoc")
    if found is not None:
        return [found], builtin_inc

    raise RuntimeError("No protoc compiler found; install grpcio-tools or pass --protoc <path>.")


def generate_proto_rst(
    proto_root: Path,
    rst_root: Path,
    *,
    explicit_protoc: Path | None = None,
) -> list[Path]:
    """Invoke `protoc` with this script registered as `protoc-gen-trtllm_sphinx`."""
    engine_root = proto_root / "engine"
    proto_files = sorted(
        p for p in engine_root.rglob("*.proto") if p.relative_to(engine_root).parts[0] != "v1"
    )
    if not proto_files:
        raise FileNotFoundError(f"No v2 .proto files found under {engine_root}")

    engine_rst_dir = rst_root / "engine"
    cmd_prefix, builtin_inc = _discover_protoc(explicit_protoc)
    plugin_script = Path(__file__).resolve()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        staged_out = tmp_path / "staged"
        staged_out.mkdir()
        launcher = tmp_path / "protoc-gen-trtllm_sphinx"
        launcher.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" "{plugin_script}" --plugin-mode\n',
            encoding="utf-8",
        )
        launcher.chmod(0o755)

        cmd = [
            *cmd_prefix,
            f"-I{proto_root}",
            *([f"-I{builtin_inc}"] if builtin_inc is not None else []),
            f"--plugin=protoc-gen-trtllm_sphinx={launcher}",
            f"--trtllm_sphinx_out={staged_out}",
            *[str(p) for p in proto_files],
        ]
        subprocess.run(cmd, check=True)

        # Incrementally sync into `rst_root/engine` so unchanged `.rst` mtimes stay intact.
        staged_engine = staged_out / "engine"
        new_files: dict[Path, bytes] = {
            p.relative_to(staged_engine): p.read_bytes()
            for p in staged_engine.rglob("*.rst")
        }
        engine_rst_dir.mkdir(parents=True, exist_ok=True)
        for existing in list(engine_rst_dir.rglob("*.rst")):
            rel = existing.relative_to(engine_rst_dir)
            if rel not in new_files:
                existing.unlink()
        for rel, content in new_files.items():
            dest = engine_rst_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists() or dest.read_bytes() != content:
                dest.write_bytes(content)
        # Prune empty directories left behind by removed protos.
        for d in sorted(engine_rst_dir.rglob("*"), reverse=True):
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()

    return sorted(engine_rst_dir.rglob("*.rst"))


def build_proto_sphinx_html(
    repo_root: Path,
    html_out_dir: Path,
    *,
    explicit_protoc: Path | None = None,
    full_docs: bool = False,
) -> None:
    """Build HTML documentation using TensorRT-LLM's Sphinx theme and configuration."""
    docs_source = repo_root / "docs" / "source"
    generate_proto_rst(
        repo_root / "contracts",
        docs_source / "contracts",
        explicit_protoc=explicit_protoc,
    )

    if full_docs:
        cmd = [
            sys.executable,
            "-m",
            "sphinx",
            "-b",
            "html",
            str(docs_source),
            str(html_out_dir),
        ]
        subprocess.run(cmd, check=True)
        return

    # Standalone fast build scoped to `contracts/engine/` while reusing TRT-LLM's
    # `nvidia_sphinx_theme`, `_static` assets, and formatting settings from `docs/source/conf.py`.
    with tempfile.TemporaryDirectory() as tmp:
        conf_dir = Path(tmp)
        version_py = repo_root / "tensorrt_llm" / "version.py"
        ns: dict[str, object] = {}
        exec(version_py.read_text(encoding="utf-8"), {}, ns)
        trtllm_ver = str(ns.get("__version__", "0.0.0"))
        static_dir = docs_source / "_static"

        (conf_dir / "conf.py").write_text(
            f"""\
project = "TensorRT LLM"
copyright = "2026, NVIDIA"
author = "NVIDIA"
version = {trtllm_ver!r}
html_show_sphinx = False
root_doc = "engine/index"
extensions = [
    "sphinx.ext.autosectionlabel",
    "sphinx_copybutton",
    "sphinx_togglebutton",
]
autosectionlabel_prefix_document = True
autosectionlabel_maxdepth = 2
html_theme = "nvidia_sphinx_theme"
html_static_path = [{str(static_dir)!r}]
html_css_files = ["custom.css"]
""",
            encoding="utf-8",
        )
        cmd = [
            sys.executable,
            "-m",
            "sphinx",
            "-W",
            "--keep-going",
            "-b",
            "html",
            "-c",
            str(conf_dir),
            str(docs_source / "contracts"),
            str(html_out_dir),
        ]
        env = dict(os.environ)
        subprocess.run(cmd, check=True, env=env)


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else argv
    if "--plugin-mode" in raw_argv or (not raw_argv and not sys.stdin.isatty()):
        return run_protoc_plugin()

    parser = argparse.ArgumentParser(
        description="Generate Sphinx reStructuredText and HTML docs from contracts/engine/**/*.proto."
    )
    parser.add_argument(
        "--proto-root",
        type=Path,
        default=None,
        help="Root directory containing engine/**/*.proto (defaults to <repo>/contracts).",
    )
    parser.add_argument(
        "--rst-out",
        type=Path,
        default=None,
        help="Output directory for generated .rst files (defaults to <repo>/docs/source/contracts).",
    )
    parser.add_argument(
        "--build-html",
        type=Path,
        nargs="?",
        const=Path("docs/build/contracts_html"),
        default=None,
        help="Also run sphinx-build (nvidia_sphinx_theme) into the given HTML directory.",
    )
    parser.add_argument(
        "--full-docs",
        action="store_true",
        help="When used with --build-html, build the entire TensorRT-LLM docs tree instead of contracts only.",
    )
    parser.add_argument(
        "--protoc",
        type=Path,
        default=None,
        help="Optional explicit path to a protoc executable.",
    )
    args = parser.parse_args(raw_argv)

    repo_root = Path(__file__).resolve().parents[1]
    proto_root = (args.proto_root or (repo_root / "contracts")).resolve()
    rst_out = (args.rst_out or (repo_root / "docs" / "source" / "contracts")).resolve()

    if args.build_html is not None:
        html_out = (
            args.build_html if args.build_html.is_absolute() else (repo_root / args.build_html)
        ).resolve()
        build_proto_sphinx_html(
            repo_root,
            html_out,
            explicit_protoc=args.protoc,
            full_docs=args.full_docs,
        )
        entry = html_out / (
            "contracts/engine/index.html" if args.full_docs else "engine/index.html"
        )
        print(f"Built Sphinx HTML documentation at {entry}")
        return 0

    generated = generate_proto_rst(proto_root, rst_out, explicit_protoc=args.protoc)
    print(f"Generated {len(generated)} Sphinx .rst files under {rst_out / 'engine'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
