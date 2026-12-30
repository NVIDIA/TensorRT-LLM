#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate or verify TRT-LLM's Python bindings for contracts/engine/v1/*.proto.

Bindings are generated at build time into ``tensorrt_llm/contracts/engine/v1/_generated/``
and are not checked into git. The generator accepts ``--protoc <path>`` (such as
the ``protoc`` binary built by CMake), or auto-discovers a protobuf 6.x-compatible
compiler (``grpc_tools.protoc`` or a version-checked ``protoc`` on PATH).
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple, Protocol, TypeVar

if TYPE_CHECKING:
    from google.protobuf import descriptor_pb2

_PROTO_NAMES = (
    "common",
    "disagg",
    "stats",
    "request",
    "output",
    "capabilities",
    "session",
    "control",
)
_GRPC_PROTO_NAMES = ("session", "control")
_CONTRACT_NAME = "trtllm.engine.v1"
_PROTO_REL_DIR = "engine/v1"
_BINDINGS_PACKAGE = "tensorrt_llm.contracts.engine.v1._generated"
_RUNTIME_PROTOBUF_FLOOR = "6.33.6"
# Minimum protoc minor/edition version that emits Protobuf 6.x gencode (libprotoc >= 30.0
# emits 6.30+; older Debian/Ubuntu libprotoc 3.21.x emits legacy 4.x gencode).
_MIN_STANDALONE_PROTOC_VERSION = (30, 0)
_COPYRIGHT_HEADER = (
    "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. "
    "All rights reserved.\n"
    "# SPDX-License-Identifier: Apache-2.0\n\n"
)
_MARKER_NAME = ".contracts-generated"
_MARKER_HEADER = "Owned by scripts/generate_contract_protos.py; safe to replace."
_INIT_CONTENT = (
    _COPYRIGHT_HEADER + '"""Generated Python bindings for trtllm.engine.v1 (protocol v1.5)."""\n'
)
_PROTOBUF_GENCODE_RE = re.compile(
    r"^# Protobuf Python Version: ([0-9]+(?:\.[0-9]+)*)$", re.MULTILINE
)
_PROTOC_VERSION_RE = re.compile(r"libprotoc\s+([0-9]+)\.([0-9]+)")


def _version_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def _sha256_tree(proto_root: Path) -> tuple[dict[str, str], str]:
    per_file: dict[str, str] = {}
    h = hashlib.sha256()
    for name in sorted(_PROTO_NAMES):
        rel = f"{_PROTO_REL_DIR}/{name}.proto"
        data = (proto_root / rel).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        per_file[rel] = digest
        h.update(f"{rel}\0{digest}\n".encode("utf-8"))
    return per_file, f"sha256-tree-v1:{h.hexdigest()}"


def _rewrite_generated(path: Path, bindings_pkg: str) -> None:
    text = path.read_text(encoding="utf-8")
    text = re.sub(
        r"^from engine\.v1 import ([A-Za-z0-9_]+)( as |$)",
        r"from . import \1\2",
        text,
        flags=re.MULTILINE,
    )
    for name in _PROTO_NAMES:
        for quote in ("'", '"'):
            text = text.replace(
                f"{quote}engine.v1.{name}_pb2{quote}",
                f"{quote}{bindings_pkg}.{name}_pb2{quote}",
            )
    if re.search(
        r"^(?:from\s+engine\.v1|import\s+engine\.v1)",
        text,
        flags=re.MULTILINE,
    ):
        raise RuntimeError(f"Retained top-level engine.v1 import in {path}")
    if text.startswith("# -*- coding: utf-8 -*-\n"):
        text = text.replace(
            "# -*- coding: utf-8 -*-\n",
            f"# -*- coding: utf-8 -*-\n{_COPYRIGHT_HEADER}",
            1,
        )
    else:
        text = _COPYRIGHT_HEADER + text
    path.write_text(text, encoding="utf-8", newline="\n")


def _has_grpc_tools() -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec("grpc_tools.protoc") is not None
    except ImportError:
        return False


def _probe_protoc_version(protoc_path: str | Path) -> tuple[int, int] | None:
    try:
        done = subprocess.run(
            [str(protoc_path), "--version"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = _PROTOC_VERSION_RE.search(done.stdout + done.stderr)
    if match is None:
        return None
    return (int(match.group(1)), int(match.group(2)))


def _max_standalone_protoc_version(runtime_floor: str) -> tuple[int, int] | None:
    """Return the maximum libprotoc (major, minor) compatible with ``runtime_floor``.

    Under Protobuf unified versioning, Python runtime ``M.X.Y`` (e.g. ``6.33.6``)
    corresponds to ``libprotoc X.Y`` (``33.6``). Returns ``None`` when ``runtime_floor``
    has fewer than two numeric components.
    """
    parts = _version_tuple(runtime_floor)
    if len(parts) < 2:
        return None
    return (parts[1], parts[2] if len(parts) >= 3 else 0)


def _resolve_protoc_cmd(
    protoc: str | Path | None,
    include_grpc: bool,
    *,
    runtime_protobuf_floor: str | None = None,
) -> list[str]:
    if protoc is not None:
        if include_grpc:
            raise RuntimeError(
                "--with-grpc requires grpc_tools.protoc rather than standalone protoc"
            )
        protoc_path = Path(protoc)
        if not protoc_path.is_file():
            raise FileNotFoundError(f"protoc binary not found: {protoc_path}")
        return [str(protoc_path.resolve())]
    if include_grpc:
        if not _has_grpc_tools():
            raise RuntimeError(
                "grpc_tools.protoc is required when --with-grpc is set "
                "(install grpcio-tools or omit --with-grpc)."
            )
        return [sys.executable, "-m", "grpc_tools.protoc"]
    # Prefer a standalone protoc on PATH only when its libprotoc version falls within
    # the compatible window [_MIN_STANDALONE_PROTOC_VERSION, max_ver] for the runtime
    # floor (avoiding both legacy distro /usr/bin/protoc 3.21.x and newer compilers such
    # as libprotoc 34.0 emitting 7.x gencode). Otherwise fall back to grpc_tools.protoc.
    effective_floor = runtime_protobuf_floor or _RUNTIME_PROTOBUF_FLOOR
    max_ver = _max_standalone_protoc_version(effective_floor)
    found = shutil.which("protoc")
    ver = _probe_protoc_version(found) if found else None
    if (
        found
        and ver is not None
        and ver >= _MIN_STANDALONE_PROTOC_VERSION
        and (max_ver is None or ver <= max_ver)
    ):
        return [found]
    if _has_grpc_tools():
        return [sys.executable, "-m", "grpc_tools.protoc"]
    if found:
        if ver is not None and max_ver is not None and ver > max_ver:
            raise RuntimeError(
                f"Found protoc at {found} (libprotoc {ver[0]}.{ver[1]}), which exceeds the "
                f"maximum compatible libprotoc {max_ver[0]}.{max_ver[1]} for Protobuf runtime "
                f"floor {effective_floor}, and grpc_tools.protoc is not installed. "
                "Pass --protoc <path> (e.g. CMake-built protobuf::protoc) or install a "
                "compatible grpcio-tools."
            )
        raise RuntimeError(
            f"Found protoc at {found} (version {ver}), which is older than the required "
            f"libprotoc >= {_MIN_STANDALONE_PROTOC_VERSION[0]}.{_MIN_STANDALONE_PROTOC_VERSION[1]} "
            "for Protobuf 6.x gencode, and grpc_tools.protoc is not installed. "
            "Pass --protoc <path> (e.g. CMake-built protobuf::protoc) or install grpcio-tools."
        )
    if max_ver is not None:
        raise RuntimeError(
            "No compatible protoc compiler found. Pass --protoc <path>, put protoc "
            f">= {_MIN_STANDALONE_PROTOC_VERSION[0]}.{_MIN_STANDALONE_PROTOC_VERSION[1]} "
            f"(<= {max_ver[0]}.{max_ver[1]} for runtime floor {effective_floor}) on PATH, "
            "or install grpcio-tools."
        )
    raise RuntimeError(
        "No compatible protoc compiler found. Pass --protoc <path>, put protoc >= 30.0 on PATH, "
        "or install grpcio-tools."
    )


def _validate_gencode_floor(artifacts: dict[str, bytes], runtime_floor: str) -> None:
    """Reject generated bindings whose gencode version exceeds the declared runtime floor."""
    floor_tuple = _version_tuple(runtime_floor)
    for name, content in artifacts.items():
        if not name.endswith("_pb2.py"):
            continue
        match = _PROTOBUF_GENCODE_RE.search(content.decode("utf-8"))
        if match is None:
            continue
        gencode_str = match.group(1)
        gencode_tuple = _version_tuple(gencode_str)
        if gencode_tuple > floor_tuple:
            raise RuntimeError(
                f"Generated {name} targets Protobuf Python gencode {gencode_str}, which is "
                f"newer than the declared runtime floor {runtime_floor} in manifest.json "
                "and requirements.txt."
            )
        if floor_tuple[0] not in {gencode_tuple[0], gencode_tuple[0] + 1}:
            raise RuntimeError(
                f"Generated {name} targets Protobuf Python gencode {gencode_str}, whose major "
                f"version is incompatible with runtime floor {runtime_floor}."
            )


def validate_generated_dir_floor(gen_dir: Path, runtime_floor: str) -> None:
    """Validate all ``*_pb2.py`` files in ``gen_dir`` against ``runtime_floor``."""
    pb2_artifacts = {
        p.name: p.read_bytes()
        for p in sorted(gen_dir.iterdir())
        if p.is_file() and p.name.endswith("_pb2.py")
    }
    _validate_gencode_floor(pb2_artifacts, runtime_floor)


def _marker_content(tree_digest: str) -> bytes:
    return f"{_MARKER_HEADER}\ntree_digest={tree_digest}\n".encode("utf-8")


def _expected_artifact_names(include_grpc: bool = False) -> set[str]:
    names = {
        "__init__.py",
        _MARKER_NAME,
        *(f"{name}_pb2.py" for name in _PROTO_NAMES),
        *(f"{name}_pb2.pyi" for name in _PROTO_NAMES),
    }
    if include_grpc:
        names.update(f"{name}_pb2_grpc.py" for name in _GRPC_PROTO_NAMES)
    return names


def _run_protoc_and_collect(
    cmd_prefix: list[str],
    proto_root: Path,
    bindings_pkg: str,
    tree_digest: str,
    *,
    include_grpc: bool,
) -> dict[str, bytes]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        proto_files = [str(proto_root / f"{_PROTO_REL_DIR}/{name}.proto") for name in _PROTO_NAMES]
        cmd = [
            *cmd_prefix,
            f"-I{proto_root}",
            f"--python_out={tmp_path}",
            f"--pyi_out={tmp_path}",
        ]
        if include_grpc:
            cmd.append(f"--grpc_python_out={tmp_path}")
        cmd.extend(proto_files)
        subprocess.run(cmd, check=True)
        pkg_dir = tmp_path / _PROTO_REL_DIR
        artifacts: dict[str, bytes] = {}
        for name in _PROTO_NAMES:
            for suffix in ("_pb2.py", "_pb2.pyi"):
                p = pkg_dir / f"{name}{suffix}"
                _rewrite_generated(p, bindings_pkg)
                artifacts[p.name] = p.read_bytes()
        if include_grpc:
            for name in _GRPC_PROTO_NAMES:
                p = pkg_dir / f"{name}_pb2_grpc.py"
                _rewrite_generated(p, bindings_pkg)
                artifacts[p.name] = p.read_bytes()
        artifacts["__init__.py"] = _INIT_CONTENT.encode("utf-8")
        artifacts[_MARKER_NAME] = _marker_content(tree_digest)
    return artifacts


def generate_artifacts(
    proto_root: Path,
    bindings_pkg: str = _BINDINGS_PACKAGE,
    *,
    protoc: str | Path | None = None,
    include_grpc: bool = False,
    runtime_protobuf_floor: str | None = None,
) -> dict[str, bytes]:
    _, tree_digest = _sha256_tree(proto_root)
    cmd_prefix = _resolve_protoc_cmd(
        protoc,
        include_grpc=include_grpc,
        runtime_protobuf_floor=runtime_protobuf_floor,
    )
    artifacts = _run_protoc_and_collect(
        cmd_prefix,
        proto_root,
        bindings_pkg,
        tree_digest,
        include_grpc=include_grpc,
    )
    if runtime_protobuf_floor is not None:
        try:
            _validate_gencode_floor(artifacts, runtime_protobuf_floor)
        except RuntimeError:
            grpc_cmd = [sys.executable, "-m", "grpc_tools.protoc"]
            if protoc is not None or cmd_prefix == grpc_cmd or not _has_grpc_tools():
                raise
            artifacts = _run_protoc_and_collect(
                grpc_cmd,
                proto_root,
                bindings_pkg,
                tree_digest,
                include_grpc=include_grpc,
            )
            _validate_gencode_floor(artifacts, runtime_protobuf_floor)
    return artifacts


def write_artifacts(out_dir: Path, artifacts: dict[str, bytes]) -> None:
    """Atomically publish generated artifacts to ``out_dir``, preserving ownership safety."""
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    # Validate ownership before staging so we fail fast on an unowned directory.
    if not out_dir.is_symlink() and out_dir.exists():
        if not out_dir.is_dir():
            raise RuntimeError(f"Refusing to replace non-directory output path: {out_dir}")
        marker = out_dir / _MARKER_NAME
        owned = marker.is_file() and not marker.is_symlink()
        if not owned:
            existing = [p.name for p in out_dir.iterdir() if p.name != "__pycache__"]
            if existing:
                raise RuntimeError(
                    f"Refusing to overwrite {out_dir}: missing {_MARKER_NAME} ownership marker."
                )

    with tempfile.TemporaryDirectory(prefix=".contracts-staging-", dir=out_dir.parent) as tmp:
        staged = Path(tmp) / "generated"
        staged.mkdir()
        for name, content in artifacts.items():
            (staged / name).write_bytes(content)

        if out_dir.is_symlink():
            # Replace the symlink itself without modifying its target (e.g. CMake build dir).
            out_dir.unlink()
            staged.rename(out_dir)
            return

        if out_dir.exists():
            previous = Path(tmp) / "previous"
            out_dir.rename(previous)
            try:
                staged.rename(out_dir)
            except OSError:
                previous.rename(out_dir)
                raise
            return

        staged.rename(out_dir)


def generate_to_dir(
    proto_root: Path,
    out_dir: Path,
    bindings_pkg: str = _BINDINGS_PACKAGE,
    *,
    protoc: str | Path | None = None,
    include_grpc: bool = False,
    runtime_protobuf_floor: str | None = None,
) -> dict[str, bytes]:
    artifacts = generate_artifacts(
        proto_root,
        bindings_pkg,
        protoc=protoc,
        include_grpc=include_grpc,
        runtime_protobuf_floor=runtime_protobuf_floor,
    )
    write_artifacts(out_dir, artifacts)
    return artifacts


_DISAGG_SURFACE_REL_PATH = f"{_PROTO_REL_DIR}/disagg_surface_golden.json"
_DISAGG_SURFACE_SCHEMA_VERSION = 1


_EMPTY_MSG_SUBSETS: Mapping[str, _MessageFieldSubset] = MappingProxyType({})
_EMPTY_ENUM_SUBSETS: Mapping[str, _EnumValueSubset] = MappingProxyType({})
_EMPTY_SVC_SUBSETS: Mapping[str, tuple[str, ...]] = MappingProxyType({})


class _MessageFieldSubset(NamedTuple):
    fields: tuple[str, ...]
    reserved_ranges: tuple[tuple[int, int], ...] | None = None


class _EnumValueSubset(NamedTuple):
    values: tuple[str, ...]
    reserved_ranges: tuple[tuple[int, int], ...] | None = None


class _FileSurfaceSpec(NamedTuple):
    all_symbols: bool = False
    messages: tuple[str, ...] = ()
    message_field_subsets: Mapping[str, _MessageFieldSubset] = _EMPTY_MSG_SUBSETS
    enums: tuple[str, ...] = ()
    enum_value_subsets: Mapping[str, _EnumValueSubset] = _EMPTY_ENUM_SUBSETS
    service_method_subsets: Mapping[str, tuple[str, ...]] = _EMPTY_SVC_SUBSETS


# Explicit Protobuf symbol allowlist defining the disaggregated-serving contract surface.
# Any change to these symbols alters contracts/engine/v1/disagg_surface_golden.json,
# enforced by tests/unittest/contracts/test_engine_v1_contract.py.
DISAGG_SURFACE_ALLOWLIST: Mapping[str, _FileSurfaceSpec] = {
    "engine/v1/disagg.proto": _FileSurfaceSpec(all_symbols=True),
    "engine/v1/common.proto": _FileSurfaceSpec(
        messages=(
            "BlobLocation",
            "CudaIpcTensorHandle",
            "ExtensionEntry",
            "ExternalTensorHandle",
            "F64List",
            "I64List",
            "InlineTensor",
            "LocalTensorHandle",
            "ModelInputProperties",
            "ModelInputValue",
            "ModelInputValueList",
            "NixlTensorHandle",
            "PrefillUsage",
            "TokenSeq",
            "TorchShmTensorHandle",
            "TypedExtension",
            "TypedValue",
            "U32List",
        ),
        enums=("DType", "Phase", "ScheduleStyle", "TypedValueKind"),
        enum_value_subsets={
            "CancelReason": _EnumValueSubset(values=("CANCEL_REASON_HANDOFF_RELEASED",)),
            "ErrorCode": _EnumValueSubset(
                values=(
                    "ERROR_CODE_DISAGG_UNAVAILABLE",
                    "ERROR_CODE_PHASE_NOT_SUPPORTED",
                    "ERROR_CODE_HANDOFF_INVALID",
                    "ERROR_CODE_UNSUPPORTED_IN_DISAGG",
                    "ERROR_CODE_ALREADY_EXISTS",
                    "ERROR_CODE_PEER_INCOMPATIBLE",
                    "ERROR_CODE_HANDOFF_NOT_FOUND",
                    "ERROR_CODE_PEER_UNREACHABLE",
                    "ERROR_CODE_KV_TRANSFER_FAILED",
                    "ERROR_CODE_KV_TRANSFER_TIMEOUT",
                ),
                reserved_ranges=((150, 199),),
            ),
            "FinishReason": _EnumValueSubset(
                values=(
                    "FINISH_REASON_CONTEXT_DONE",
                    "FINISH_REASON_ENCODER_DONE",
                )
            ),
            "RetryScope": _EnumValueSubset(
                values=(
                    "RETRY_SCOPE_NEW_DISAGG_ID",
                    "RETRY_SCOPE_FROM_PREFILL",
                )
            ),
            "RowFlag": _EnumValueSubset(values=("ROW_FLAG_OMIT_FIRST_LOGPROB",)),
        },
    ),
    "engine/v1/request.proto": _FileSurfaceSpec(
        messages=("DisaggParams", "PromptEmbedsInput"),
        message_field_subsets={
            "MultimodalInput": _MessageFieldSubset(
                fields=(
                    "mrope_position_ids",
                    "mrope_position_deltas",
                    "multimodal_input_layout",
                    "multimodal_hashes",
                    "disagg_embedding_handles",
                    "disagg_prompt_offsets",
                    "disagg_token_lengths",
                    "has_empty_disagg_embedding_handles",
                    "has_empty_multimodal_hashes",
                )
            ),
            "Request": _MessageFieldSubset(
                fields=("phase", "disagg", "prompt_embeds", "encoder_handoff"),
                reserved_ranges=((75, 79),),
            ),
        },
    ),
    "engine/v1/capabilities.proto": _FileSurfaceSpec(
        messages=(
            "DisaggCapabilities",
            "ExtensionCapabilities",
            "ExtensionKeySpec",
            "ExtensionNamespaceSpec",
            "IntegrityCapability",
            "KvLayoutFingerprint",
        ),
        enums=("IntegrityScheme",),
        message_field_subsets={
            "Capabilities": _MessageFieldSubset(
                fields=("disagg", "ext"),
                reserved_ranges=((22, 29),),
            ),
            "ModelCapabilities": _MessageFieldSubset(
                fields=("prompt_embeds",),
            ),
        },
    ),
    "engine/v1/output.proto": _FileSurfaceSpec(
        message_field_subsets={
            "FinalInfo": _MessageFieldSubset(fields=("prefill_usage",)),
            "PromptInfo": _MessageFieldSubset(fields=("prefill_usage",)),
            "RequestTiming": _MessageFieldSubset(
                fields=(
                    "kv_transfer_start_us",
                    "kv_transfer_end_us",
                    "kv_transfer_bytes",
                    "kv_transfer_local_bytes",
                    "kv_transfer_local_duration_s",
                    "extra",
                ),
                reserved_ranges=((90, 98),),
            ),
            "RowExtra": _MessageFieldSubset(
                fields=(
                    "handoff",
                    "mm_embedding_handles",
                    "mrope_position_ids_handle",
                    "mrope_position_deltas_handle",
                    "has_empty_mm_embedding_handles",
                    "encoder_handoff",
                )
            ),
        },
    ),
    "engine/v1/control.proto": _FileSurfaceSpec(
        messages=(
            "DisaggLoadInfo",
            "GetTransceiverStateRequest",
            "GetTransceiverStateResponse",
            "ReleaseHandoffResult",
            "ReleaseHandoffsRequest",
            "ReleaseHandoffsResponse",
        ),
        enums=("ReleaseHandoffStatus",),
        enum_value_subsets={
            "RuntimeMetadataKind": _EnumValueSubset(
                values=("RUNTIME_METADATA_KIND_DISAGGREGATED_PARAMS",)
            ),
        },
        message_field_subsets={
            "HealthResponse": _MessageFieldSubset(fields=("active_handoffs",)),
            "LoadInfo": _MessageFieldSubset(fields=("disagg",)),
        },
        service_method_subsets={
            "ControlService": ("ReleaseHandoffs", "GetTransceiverState"),
        },
    ),
    "engine/v1/stats.proto": _FileSurfaceSpec(
        messages=("DisServingRequestStats",),
        message_field_subsets={
            "InflightBatchingStats": _MessageFieldSubset(
                fields=("num_queued_gen_requests", "num_queued_gen_kv_tokens")
            ),
            "RequestIterationStats": _MessageFieldSubset(fields=("dis_serving",)),
        },
        enum_value_subsets={
            "RequestStage": _EnumValueSubset(values=("REQUEST_STAGE_ENCODER_IN_PROGRESS",)),
        },
    ),
}

_FIELD_LABEL_NAMES = {
    1: "OPTIONAL",
    2: "REQUIRED",
    3: "REPEATED",
}
_FIELD_TYPE_NAMES = {
    1: "DOUBLE",
    2: "FLOAT",
    3: "INT64",
    4: "UINT64",
    5: "INT32",
    6: "FIXED64",
    7: "FIXED32",
    8: "BOOL",
    9: "STRING",
    10: "GROUP",
    11: "MESSAGE",
    12: "BYTES",
    13: "UINT32",
    14: "ENUM",
    15: "SFIXED32",
    16: "SFIXED64",
    17: "SINT32",
    18: "SINT64",
}


class _NamedProto(Protocol):
    @property
    def name(self) -> str: ...


_NamedT = TypeVar("_NamedT", bound=_NamedProto)


def _select_named_subset(
    items: Sequence[_NamedT],
    subset: Sequence[str] | None,
    *,
    kind: str,
    owner: str,
) -> list[_NamedT]:
    if subset is None:
        return list(items)
    wanted = set(subset)
    found = {item.name for item in items}
    missing = sorted(wanted - found)
    if missing:
        raise KeyError(f"Missing allowlisted {kind} on {owner}: {missing}")
    return [item for item in items if item.name in wanted]


def _default_json_name(field_name: str) -> str:
    out: list[str] = []
    capitalize_next = False
    for ch in field_name:
        if ch == "_":
            capitalize_next = True
        elif capitalize_next:
            out.append(ch.upper())
            capitalize_next = False
        else:
            out.append(ch)
    return "".join(out)


def _serialize_field_proto(
    field_proto: descriptor_pb2.FieldDescriptorProto,
    oneof_names: Sequence[str],
) -> dict[str, object]:
    out: dict[str, object] = {
        "label": _FIELD_LABEL_NAMES.get(field_proto.label, str(field_proto.label)),
        "name": field_proto.name,
        "number": field_proto.number,
        "proto3_optional": field_proto.proto3_optional,
        "type": _FIELD_TYPE_NAMES.get(field_proto.type, str(field_proto.type)),
    }
    if field_proto.type_name:
        out["type_name"] = field_proto.type_name
    if field_proto.HasField("oneof_index") and not field_proto.proto3_optional:
        idx = field_proto.oneof_index
        if 0 <= idx < len(oneof_names):
            out["oneof"] = oneof_names[idx]
    if field_proto.HasField("options") and field_proto.options.HasField("packed"):
        out["packed"] = field_proto.options.packed
    if field_proto.json_name and field_proto.json_name != _default_json_name(field_proto.name):
        out["json_name"] = field_proto.json_name
    return out


def _serialize_reserved_ranges(
    ranges: Sequence[
        descriptor_pb2.DescriptorProto.ReservedRange
        | descriptor_pb2.EnumDescriptorProto.EnumReservedRange
        | descriptor_pb2.DescriptorProto.ExtensionRange
    ],
    *,
    end_exclusive: bool,
    intersect_with: Sequence[tuple[int, int]] | None = None,
) -> list[list[int]]:
    out: list[list[int]] = []
    for r in ranges:
        end_inc = r.end - 1 if end_exclusive else r.end
        if intersect_with is not None and not any(
            r.start <= hi and end_inc >= lo for lo, hi in intersect_with
        ):
            continue
        out.append([r.start, end_inc])
    out.sort()
    return out


def _serialize_message_proto(
    msg_proto: descriptor_pb2.DescriptorProto,
    *,
    field_subset: Sequence[str] | None = None,
    reserved_filter: Sequence[tuple[int, int]] | None = None,
) -> dict[str, object]:
    oneof_names = [o.name for o in msg_proto.oneof_decl]
    raw_fields = _select_named_subset(
        msg_proto.field, field_subset, kind="field(s)", owner=msg_proto.name
    )
    raw_fields.sort(key=lambda f: f.number)
    entry: dict[str, object] = {
        "fields": [_serialize_field_proto(f, oneof_names) for f in raw_fields]
    }
    if msg_proto.HasField("options") and msg_proto.options.map_entry:
        entry["map_entry"] = True
    if field_subset is None:
        nested_msgs = sorted(msg_proto.nested_type, key=lambda m: m.name)
        nested_enums = sorted(msg_proto.enum_type, key=lambda e: e.name)
    else:
        referenced_type_names = {f.type_name for f in raw_fields if f.type_name}
        nested_msgs = sorted(
            (
                m
                for m in msg_proto.nested_type
                if any(tn.endswith(f".{msg_proto.name}.{m.name}") for tn in referenced_type_names)
            ),
            key=lambda m: m.name,
        )
        nested_enums = sorted(
            (
                e
                for e in msg_proto.enum_type
                if any(tn.endswith(f".{msg_proto.name}.{e.name}") for tn in referenced_type_names)
            ),
            key=lambda e: e.name,
        )
    if nested_msgs:
        entry["nested_types"] = {m.name: _serialize_message_proto(m) for m in nested_msgs}
    if nested_enums:
        entry["nested_enums"] = {e.name: _serialize_enum_proto(e) for e in nested_enums}
    if field_subset is None or reserved_filter is not None:
        entry["reserved_ranges"] = _serialize_reserved_ranges(
            msg_proto.reserved_range,
            end_exclusive=True,
            intersect_with=reserved_filter,
        )
    if field_subset is None:
        entry["reserved_names"] = sorted(msg_proto.reserved_name)
        if msg_proto.extension_range:
            entry["extension_ranges"] = _serialize_reserved_ranges(
                msg_proto.extension_range,
                end_exclusive=True,
            )
    return entry


def _serialize_enum_proto(
    enum_proto: descriptor_pb2.EnumDescriptorProto,
    *,
    value_subset: Sequence[str] | None = None,
    reserved_filter: Sequence[tuple[int, int]] | None = None,
) -> dict[str, object]:
    raw_values = _select_named_subset(
        enum_proto.value, value_subset, kind="enum value(s)", owner=enum_proto.name
    )
    raw_values.sort(key=lambda v: v.number)
    entry: dict[str, object] = {
        "values": [{"name": v.name, "number": v.number} for v in raw_values],
    }
    if value_subset is None or reserved_filter is not None:
        entry["reserved_ranges"] = _serialize_reserved_ranges(
            enum_proto.reserved_range,
            end_exclusive=False,
            intersect_with=reserved_filter,
        )
    if value_subset is None:
        entry["reserved_names"] = sorted(enum_proto.reserved_name)
    return entry


def _serialize_service_proto(
    svc_proto: descriptor_pb2.ServiceDescriptorProto,
    method_subset: Sequence[str] | None = None,
) -> dict[str, object]:
    raw_methods = _select_named_subset(
        svc_proto.method, method_subset, kind="RPC method(s)", owner=svc_proto.name
    )
    raw_methods.sort(key=lambda m: m.name)
    return {
        "methods": [
            {
                "client_streaming": m.client_streaming,
                "input_type": m.input_type,
                "name": m.name,
                "output_type": m.output_type,
                "server_streaming": m.server_streaming,
            }
            for m in raw_methods
        ]
    }


def _build_file_surface_entry(
    fd: descriptor_pb2.FileDescriptorProto,
    spec: _FileSurfaceSpec,
) -> dict[str, object]:
    msgs_by_name = {m.name: m for m in fd.message_type}
    enums_by_name = {e.name: e for e in fd.enum_type}
    svcs_by_name = {s.name: s for s in fd.service}

    file_entry: dict[str, object] = {}
    if spec.all_symbols:
        file_entry["messages"] = {
            name: _serialize_message_proto(msgs_by_name[name]) for name in sorted(msgs_by_name)
        }
        if enums_by_name:
            file_entry["enums"] = {
                name: _serialize_enum_proto(enums_by_name[name]) for name in sorted(enums_by_name)
            }
        if svcs_by_name:
            file_entry["services"] = {
                name: _serialize_service_proto(svcs_by_name[name]) for name in sorted(svcs_by_name)
            }
        return file_entry

    messages_out: dict[str, object] = {
        name: _serialize_message_proto(msgs_by_name[name]) for name in sorted(spec.messages)
    }
    for name in sorted(spec.message_field_subsets):
        cfg = spec.message_field_subsets[name]
        messages_out[name] = _serialize_message_proto(
            msgs_by_name[name],
            field_subset=cfg.fields,
            reserved_filter=cfg.reserved_ranges,
        )
    if messages_out:
        file_entry["messages"] = messages_out

    enums_out: dict[str, object] = {
        name: _serialize_enum_proto(enums_by_name[name]) for name in sorted(spec.enums)
    }
    for name in sorted(spec.enum_value_subsets):
        ecfg = spec.enum_value_subsets[name]
        enums_out[name] = _serialize_enum_proto(
            enums_by_name[name],
            value_subset=ecfg.values,
            reserved_filter=ecfg.reserved_ranges,
        )
    if enums_out:
        file_entry["enums"] = enums_out

    svcs_out: dict[str, object] = {
        name: _serialize_service_proto(svcs_by_name[name], spec.service_method_subsets[name])
        for name in sorted(spec.service_method_subsets)
    }
    if svcs_out:
        file_entry["services"] = svcs_out
    return file_entry


def build_disagg_surface_snapshot(
    file_descriptor_protos: Mapping[str, descriptor_pb2.FileDescriptorProto],
) -> dict[str, object]:
    """Extract canonical disagg contract surface from FileDescriptorProto objects."""
    files_out: dict[str, object] = {}
    for rel_path in sorted(DISAGG_SURFACE_ALLOWLIST):
        if rel_path not in file_descriptor_protos:
            raise KeyError(f"Missing FileDescriptorProto for {rel_path}")
        files_out[rel_path] = _build_file_surface_entry(
            file_descriptor_protos[rel_path],
            DISAGG_SURFACE_ALLOWLIST[rel_path],
        )

    return {
        "contract": _CONTRACT_NAME,
        "files": files_out,
        "governance_note": (
            "Disaggregated serving contract surface allowlist. "
            "Changes require regenerating via "
            "`python3 scripts/generate_contract_protos.py --update-disagg-surface`."
        ),
        "schema_version": _DISAGG_SURFACE_SCHEMA_VERSION,
    }


def render_disagg_surface_json(
    file_descriptor_protos: Mapping[str, descriptor_pb2.FileDescriptorProto],
) -> str:
    """Render deterministic canonical JSON for the disagg contract surface snapshot."""
    return (
        json.dumps(build_disagg_surface_snapshot(file_descriptor_protos), indent=2, sort_keys=True)
        + "\n"
    )


def diff_disagg_surface_golden(
    golden_path: Path,
    file_descriptor_protos: Mapping[str, descriptor_pb2.FileDescriptorProto],
) -> str | None:
    """Return None if golden matches descriptors, else a missing-file or unified diff message."""
    expected = render_disagg_surface_json(file_descriptor_protos)
    if not golden_path.is_file():
        return f"Missing disagg surface golden: {golden_path}"
    actual = golden_path.read_text(encoding="utf-8")
    if actual == expected:
        return None
    return "".join(
        difflib.unified_diff(
            actual.splitlines(keepends=True),
            expected.splitlines(keepends=True),
            fromfile=str(golden_path),
            tofile="expected",
        )
    )


def _compile_file_descriptor_protos(
    proto_root: Path,
    *,
    protoc: str | Path | None = None,
    runtime_protobuf_floor: str | None = None,
) -> dict[str, descriptor_pb2.FileDescriptorProto]:
    from google.protobuf import descriptor_pb2

    cmd_prefix = _resolve_protoc_cmd(
        protoc,
        include_grpc=False,
        runtime_protobuf_floor=runtime_protobuf_floor,
    )
    proto_files = [f"{_PROTO_REL_DIR}/{name}.proto" for name in _PROTO_NAMES]
    with tempfile.TemporaryDirectory(prefix="trtllm_engine_v1_fds_") as tmp:
        fds_path = Path(tmp) / "fds.pb"
        cmd = [
            *cmd_prefix,
            f"-I{proto_root}",
            "--include_imports",
            f"--descriptor_set_out={fds_path}",
            *proto_files,
        ]
        subprocess.run(cmd, check=True)
        fds = descriptor_pb2.FileDescriptorSet()
        fds.ParseFromString(fds_path.read_bytes())
        return {str(fd.name): fd for fd in fds.file}


def _check_disagg_surface_cli(
    proto_root: Path,
    golden_path: Path,
    *,
    protoc: str | Path | None = None,
    runtime_protobuf_floor: str | None = None,
) -> int:
    if not golden_path.is_file():
        print(f"Missing disagg surface golden: {golden_path}", file=sys.stderr)
        return 1
    fds = _compile_file_descriptor_protos(
        proto_root, protoc=protoc, runtime_protobuf_floor=runtime_protobuf_floor
    )
    diff = diff_disagg_surface_golden(golden_path, fds)
    if diff is not None:
        print(
            "Disagg contract surface drift detected. Regenerate with:\n"
            "  python3 scripts/generate_contract_protos.py --update-disagg-surface\n"
            f"{diff}",
            file=sys.stderr,
        )
        return 1
    print(f"OK: disagg surface golden matches ({golden_path})")
    return 0


def _update_disagg_surface_cli(
    proto_root: Path,
    golden_path: Path,
    *,
    protoc: str | Path | None = None,
    runtime_protobuf_floor: str | None = None,
) -> int:
    fds = _compile_file_descriptor_protos(
        proto_root, protoc=protoc, runtime_protobuf_floor=runtime_protobuf_floor
    )
    rendered = render_disagg_surface_json(fds)
    golden_path.write_text(rendered, encoding="utf-8", newline="\n")
    print(f"Updated disagg surface golden: {golden_path}")
    return 0


def _read_requirements_protobuf_floor(requirements_path: Path) -> str | None:
    if not requirements_path.is_file():
        return None
    pattern = re.compile(r"^protobuf>=(?P<floor>[0-9]+(?:\.[0-9]+)*)(?:,|;|\s|$)")
    for raw_line in requirements_path.read_text(encoding="utf-8").splitlines():
        match = pattern.match(raw_line.strip())
        if match is not None:
            return match.group("floor")
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify Python bindings for contracts/engine/v1/*.proto."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify manifest.json matches contracts/engine/v1/*.proto (and _generated if present).",
    )
    parser.add_argument(
        "--update-manifest",
        action="store_true",
        help="Rewrite tensorrt_llm/contracts/engine/v1/manifest.json from contracts/engine/v1/*.proto.",
    )
    parser.add_argument(
        "--update-disagg-surface",
        action="store_true",
        help="Rewrite contracts/engine/v1/disagg_surface_golden.json from compiled proto descriptors.",
    )
    parser.add_argument(
        "--check-disagg-surface",
        action="store_true",
        help="Verify contracts/engine/v1/disagg_surface_golden.json matches compiled proto descriptors.",
    )
    parser.add_argument(
        "--proto-root",
        type=Path,
        default=None,
        help="Override proto root directory (contains engine/v1/*.proto).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Override generated Python output directory.",
    )
    parser.add_argument(
        "--bindings-package",
        type=str,
        default=_BINDINGS_PACKAGE,
    )
    parser.add_argument(
        "--protoc",
        type=Path,
        default=None,
        help="Explicit path to a protoc executable (e.g. CMake-built protobuf::protoc).",
    )
    parser.add_argument(
        "--with-grpc",
        action="store_true",
        help="Also emit *_pb2_grpc.py stubs (requires grpcio-tools).",
    )
    args = parser.parse_args(argv)

    project_root = Path(__file__).resolve().parents[1]
    proto_root = args.proto_root or (project_root / "contracts")
    out_dir = args.out_dir or (project_root / "tensorrt_llm/contracts/engine/v1/_generated")
    manifest_path = project_root / "tensorrt_llm/contracts/engine/v1/manifest.json"
    requirements_path = project_root / "requirements.txt"

    req_pb_floor = _read_requirements_protobuf_floor(requirements_path)
    disagg_surface_path = proto_root / _DISAGG_SURFACE_REL_PATH

    is_check_mode = args.check or args.check_disagg_surface
    is_update_mode = args.update_manifest or args.update_disagg_surface
    if is_check_mode and is_update_mode:
        print(
            "Conflicting flags: cannot combine check flags (--check / --check-disagg-surface) "
            "with update flags (--update-manifest / --update-disagg-surface).",
            file=sys.stderr,
        )
        return 2

    if args.check_disagg_surface and not args.check:
        return _check_disagg_surface_cli(
            proto_root,
            disagg_surface_path,
            protoc=args.protoc,
            runtime_protobuf_floor=req_pb_floor,
        )

    if (
        args.update_disagg_surface
        and not args.update_manifest
        and args.out_dir is None
        and not args.with_grpc
    ):
        return _update_disagg_surface_cli(
            proto_root,
            disagg_surface_path,
            protoc=args.protoc,
            runtime_protobuf_floor=req_pb_floor,
        )

    per_file, tree_digest = _sha256_tree(proto_root)

    if args.check:
        checked_manifest = False
        if args.proto_root is None:
            if not manifest_path.is_file():
                print(f"Missing contract manifest: {manifest_path}", file=sys.stderr)
                return 1
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("contract") != _CONTRACT_NAME:
                print(
                    f"Manifest contract mismatch: {manifest.get('contract')} != {_CONTRACT_NAME}",
                    file=sys.stderr,
                )
                return 1
            if manifest.get("files") != per_file:
                print(
                    "Manifest file digests drift from contracts/engine/v1/*.proto", file=sys.stderr
                )
                return 1
            if manifest.get("tree_digest") != tree_digest:
                print(
                    f"Manifest tree_digest drift: {manifest.get('tree_digest')} != {tree_digest}",
                    file=sys.stderr,
                )
                return 1
            manifest_pb_floor = manifest.get("runtime_floors", {}).get("protobuf")
            if req_pb_floor is not None and manifest_pb_floor != req_pb_floor:
                print(
                    f"Manifest runtime_floors.protobuf ({manifest_pb_floor}) != "
                    f"requirements.txt protobuf>={req_pb_floor}",
                    file=sys.stderr,
                )
                return 1
            checked_manifest = True

        if out_dir.is_dir():
            expected_names = _expected_artifact_names(include_grpc=args.with_grpc)
            actual_names = {p.name for p in out_dir.iterdir() if p.is_file()}
            if expected_names != actual_names:
                print(
                    f"File mismatch in {out_dir}: extra={actual_names - expected_names} "
                    f"missing={expected_names - actual_names}",
                    file=sys.stderr,
                )
                return 1
            marker = out_dir / _MARKER_NAME
            if not marker.is_file() or marker.is_symlink():
                print(f"Missing or invalid {_MARKER_NAME} in {out_dir}", file=sys.stderr)
                return 1
            marker_lines = marker.read_text(encoding="utf-8").splitlines()
            if f"tree_digest={tree_digest}" not in marker_lines:
                print(f"Generated bindings tree_digest drift in {out_dir}", file=sys.stderr)
                return 1
            if req_pb_floor is not None:
                validate_generated_dir_floor(out_dir, req_pb_floor)
            if args.protoc is not None:
                artifacts = generate_artifacts(
                    proto_root,
                    args.bindings_package,
                    protoc=args.protoc,
                    include_grpc=args.with_grpc,
                    runtime_protobuf_floor=req_pb_floor,
                )
                for name, expected in artifacts.items():
                    actual = (out_dir / name).read_bytes()
                    if actual != expected:
                        print(f"Drift in {out_dir / name}", file=sys.stderr)
                        return 1
            scope = "manifest and generated bindings" if checked_manifest else "generated bindings"
            print(f"OK: {scope} ({len(actual_names)} files) match ({tree_digest})")
        else:
            if args.out_dir is not None:
                print(f"Generated bindings directory not found: {out_dir}", file=sys.stderr)
                return 1
            if not checked_manifest:
                print(
                    "Nothing checked: --proto-root skipped default manifest and _generated/ is absent.",
                    file=sys.stderr,
                )
                return 1
            print(f"OK: manifest matches contracts/engine/v1/*.proto ({tree_digest})")

        if args.check_disagg_surface:
            return _check_disagg_surface_cli(
                proto_root,
                disagg_surface_path,
                protoc=args.protoc,
                runtime_protobuf_floor=req_pb_floor,
            )
        return 0

    runtime_floor = req_pb_floor or _RUNTIME_PROTOBUF_FLOOR
    artifacts = generate_to_dir(
        proto_root,
        out_dir,
        args.bindings_package,
        protoc=args.protoc,
        include_grpc=args.with_grpc,
        runtime_protobuf_floor=runtime_floor,
    )

    if args.update_manifest and args.proto_root is None:
        manifest = {
            "contract": _CONTRACT_NAME,
            "protocol_version": {"major": 1, "minor": 5},
            "tree_digest": tree_digest,
            "files": per_file,
            "runtime_floors": {
                "protobuf": runtime_floor,
            },
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(f"Generated {len(artifacts)} files into {out_dir} ({tree_digest})")
    if args.update_disagg_surface:
        return _update_disagg_surface_cli(
            proto_root,
            disagg_surface_path,
            protoc=args.protoc,
            runtime_protobuf_floor=req_pb_floor,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
