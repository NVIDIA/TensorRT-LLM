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
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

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
    _COPYRIGHT_HEADER + '"""Generated Python bindings for trtllm.engine.v1 (protocol v1.3)."""\n'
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

    per_file, tree_digest = _sha256_tree(proto_root)
    req_pb_floor = _read_requirements_protobuf_floor(requirements_path)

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
            return 0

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
            "protocol_version": {"major": 1, "minor": 3},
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
