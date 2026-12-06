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
"""Writer for `native_prebuilt_imports.json` in post-merge builds."""

from __future__ import annotations

import contextlib
import fnmatch
import hashlib
import json
import os
import re
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from cbts.coverage.selection.native_change_analysis import (
    NATIVE_SOURCE_SUFFIXES,
    PREBUILT_SUFFIXES,
    mask_cpp,
)
from cbts.coverage.selection.native_jit import RUNTIME_COMPILER_APIS
from cbts.coverage.selection.native_paste import WORD_RUN_RE
from cbts.coverage.selection.native_prebuilt import FORMAT, lfs_oid
from cbts.coverage.selection.native_scopes import strip_template_angles

COMMAND_TIMEOUT = 45
_FETCH_SECONDS = 60.0
_AR_MAGIC = b"!<arch>\n"
_ELF_MAGIC = b"\x7fELF"
_GITHUB = "https://github.com"
_MANGLED_RE = re.compile(r"(?<!\S)_Z")
_ABI_TAG_RE = re.compile(r"\[abi:[^\]]*\]")
_SPECIAL_SYMBOL_RE = re.compile(
    r"^(?:VTT|vtable|construction vtable|typeinfo|typeinfo name|guard variable) for "
)


def _clean_symbol(sym: str) -> str:
    sym = _ABI_TAG_RE.sub("", sym).split(" [")[0].split("@")[0].strip()
    stripped = strip_template_angles(sym)
    head, sep, rest = stripped.partition("(")
    return f"{head.strip()}{sep}{rest}"


def _head18(path: Path) -> bytes:
    with contextlib.suppress(OSError):
        with path.open("rb") as s:
            return s.read(18)
    return b""


def _inspect_file(path: Path, *, compute_digest: bool = True) -> tuple[str | None, bool]:
    """Read only 200 bytes for LFS detection; stream SHA-256 only when `compute_digest` is True."""
    try:
        with path.open("rb") as stream:
            head = stream.read(200)
            if not head:
                return None, False
            if oid := lfs_oid(head.decode("utf-8", errors="ignore")):
                return oid, True
            if not compute_digest:
                return None, False
            digest = hashlib.sha256(head)
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
            return digest.hexdigest(), False
    except OSError:
        return None, False


def _extract_libraries(oid: str, content: Path, work_dir: Path) -> list[Path]:
    if _head18(content).startswith((_AR_MAGIC, _ELF_MAGIC)):
        return [content]
    if not tarfile.is_tarfile(content):
        return []
    out_dir = work_dir / f"{oid[:16]}.d"
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(content) as tar:
        members = [m for m in tar.getmembers() if m.isfile() and m.name.endswith(PREBUILT_SUFFIXES)]
        tar.extractall(out_dir, members=members, filter="data")
    return sorted(
        p for p in out_dir.rglob("*") if p.is_file() and p.name.endswith(PREBUILT_SUFFIXES)
    )


def _default_nm(*args: str) -> str:
    return subprocess.run(
        ["nm", *args],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=COMMAND_TIMEOUT,
        check=True,
    ).stdout


def _library_record(
    held: list[Path], nm_runner: Callable[..., str] = _default_nm
) -> dict[str, object]:
    out_u, out_d = [], []
    for lib in held:
        head = _head18(lib)
        dyn = (
            ("-D",)
            if (head.startswith(_ELF_MAGIC) and head[16:18] in (b"\x03\x00", b"\x00\x03"))
            else ()
        )
        out_u.append(nm_runner(*dyn, "-u", "-C", str(lib)))
        out_d.append(nm_runner(*dyn, "--defined-only", "--extern-only", "-C", str(lib)))

    defined: set[str] = set()
    for line in "\n".join(out_d).splitlines():
        parts = line.strip().split(" ", 2)
        if len(parts) == 3 and (sym := parts[2].strip()):
            if _MANGLED_RE.search(sym):
                raise ValueError(f"mangled symbol: {sym}")
            if not _SPECIAL_SYMBOL_RE.match(sym):
                defined.add(_clean_symbol(sym))

    undefined: set[str] = set()
    for line in "\n".join(out_u).splitlines():
        s = line.strip()
        if not s or s.endswith(":"):
            continue
        raw = s[2:].strip() if s.startswith(("U ", "w ", "v ")) else ""
        if not raw:
            continue
        if _MANGLED_RE.search(raw):
            raise ValueError(f"mangled symbol: {raw}")
        cleaned = _clean_symbol(raw)
        if cleaned not in defined and not _SPECIAL_SYMBOL_RE.sub("", cleaned).startswith(
            ("std::", "_", "operator ")
        ):
            undefined.add(cleaned)

    compilers = [
        sym
        for sym in sorted(defined | undefined)
        if sym.partition("(")[0].rsplit("::", 1)[-1].rsplit(" ", 1)[-1] in RUNTIME_COMPILER_APIS
    ]
    return {
        "undefined": sorted(undefined),
        "interface": sorted(defined),
        "compilers": compilers,
    }


def _lfs_patterns(repo: Path) -> list[str]:
    ga = repo / ".gitattributes"
    if not ga.is_file():
        return []
    with contextlib.suppress(OSError):
        out: list[str] = []
        for line in ga.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.lstrip().startswith("#"):
                toks = line.split()
                if len(toks) >= 2 and "filter=lfs" in toks[1:]:
                    out.append(toks[0].lstrip("/"))
        return out
    return []


def _lfs_glob_matches(rel: str, fname: str, pat: str) -> bool:
    if "/" not in pat:
        return fnmatch.fnmatchcase(fname, pat)
    regex = re.escape(pat)
    regex = regex.replace(r"\*\*/", "(?:.+/)?").replace(r"\*\*", ".*")
    regex = regex.replace(r"\*", "[^/]*").replace(r"\?", "[^/]")
    return re.fullmatch(regex, rel) is not None


def _read_json_dict(path: Path | None) -> dict[str, object] | None:
    if path is not None and path.is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    return None


def _dict_map(raw: object) -> dict[str, dict[str, object]]:
    return (
        {k: dict(v) for k, v in raw.items() if isinstance(k, str) and isinstance(v, dict)}
        if isinstance(raw, dict)
        else {}
    )


def build_manifest(
    repo_root: Path,
    *,
    previous_path: Path | None = None,
    nm_runner: Callable[..., str] = _default_nm,
) -> dict[str, object]:
    """Build the format-3 prebuilt imports manifest for `repo_root`."""
    repo = repo_root.resolve()
    prev = _read_json_dict(previous_path) or {}
    prev_valid = prev.get("format") == FORMAT
    prev_objects = _dict_map(prev.get("objects")) if prev_valid else {}
    raw_prev_paths = prev.get("paths") if prev_valid else None
    prev_paths = set(raw_prev_paths) if isinstance(raw_prev_paths, dict) else set()
    prev_tp = _dict_map(prev.get("third_party")) if prev_valid else {}
    prev_tp_inputs = str(prev.get("third_party_inputs") or "") if prev_valid else ""

    objects: dict[str, dict[str, object]] = {}
    paths: dict[str, list[str]] = {}
    lfs_pats = _lfs_patterns(repo)
    cpp_dir = repo / "cpp"

    with tempfile.TemporaryDirectory(prefix="cbts-prebuilt-") as tmp:
        work_dir = Path(tmp)
        for root, subdirs, files in os.walk(cpp_dir) if cpp_dir.is_dir() else ():
            subdirs[:] = sorted(
                d for d in subdirs if not d.startswith(".") and d not in ("build", "CMakeFiles")
            )
            for fname in sorted(files):
                p = Path(root) / fname
                rel = p.relative_to(repo).as_posix()
                is_lib = rel.endswith(PREBUILT_SUFFIXES)
                is_src = rel.endswith(NATIVE_SOURCE_SUFFIXES)
                is_lfs_src = is_src and (
                    rel in prev_paths or any(_lfs_glob_matches(rel, fname, pat) for pat in lfs_pats)
                )
                need_digest = (
                    is_lib or is_lfs_src or (is_src and not prev_paths and bool(prev_objects))
                )
                oid, is_pointer = _inspect_file(p, compute_digest=need_digest)
                if not oid:
                    continue
                if is_lib:
                    paths.setdefault(rel, []).append(oid)
                    prev_rec = prev_objects.get(oid)
                    if prev_rec is not None and (
                        is_pointer or "library" in prev_rec or prev_rec.get("not_library") is True
                    ):
                        objects[oid] = prev_rec
                    elif not is_pointer and oid not in objects:
                        with contextlib.suppress(
                            OSError, subprocess.SubprocessError, tarfile.TarError, ValueError
                        ):
                            held = _extract_libraries(oid, p, work_dir)
                            objects[oid] = (
                                {"library": _library_record(held, nm_runner=nm_runner)}
                                if held
                                else {"not_library": True}
                            )
                elif is_src and (is_pointer or is_lfs_src or oid in prev_objects):
                    paths.setdefault(rel, []).append(oid)
                    prev_rec = prev_objects.get(oid)
                    if prev_rec is not None and (
                        is_pointer or isinstance(prev_rec.get("source"), dict)
                    ):
                        objects[oid] = prev_rec
                    elif not is_pointer and oid not in objects:
                        with contextlib.suppress(OSError):
                            code = mask_cpp(p.read_text(encoding="utf-8", errors="ignore")).code
                            objects[oid] = {
                                "source": {"names": sorted(set(WORD_RUN_RE.findall(code)))}
                            }
                elif is_pointer:
                    paths.setdefault(rel, []).append(oid)
                    if oid in prev_objects:
                        objects[oid] = prev_objects[oid]

    out: dict[str, object] = {"format": FORMAT, "objects": objects, "paths": paths}
    if prev_tp:
        out["third_party"] = prev_tp
    if prev_tp_inputs:
        out["third_party_inputs"] = prev_tp_inputs
    return out


def fetch_dependency(_name: str, dep: dict[str, object], target: Path) -> Path | None:
    """Shallow-fetch pinned `dep` into `target` within `_FETCH_SECONDS`, or return None."""
    tag, repo_url = str(dep.get("git_tag") or ""), str(dep.get("git_repository") or "")
    if dep.get("patch_file") or dep.get("use_url") or not tag or not repo_url:
        return None
    mirror = os.environ.get("GITHUB_MIRROR", "").rstrip("/")
    url = repo_url.replace("${github_base_url}", mirror or _GITHUB)
    if mirror and url.startswith(_GITHUB + "/"):
        url = mirror + url[len(_GITHUB) :]
    deadline = time.monotonic() + _FETCH_SECONDS
    target.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        for args in (
            ["init", "-q"],
            ["fetch", "-q", "--depth", "1", url, tag],
            ["checkout", "-q", "FETCH_HEAD"],
        ):
            if (rem := deadline - time.monotonic()) <= 0:
                return None
            res = subprocess.run(
                ["git", *args],
                cwd=target,
                capture_output=True,
                text=True,
                timeout=rem,
                env=env,
            )
            if res.returncode != 0:
                return None
        return None if (target / ".gitmodules").is_file() else target
    return None


def _scan_namespaces(tree: Path) -> list[str]:
    namespaces: set[str] = set()
    for hdr in sorted(tree.rglob("*")):
        if hdr.is_file() and hdr.suffix in (".h", ".hpp", ".cuh") and ".git" not in hdr.parts:
            with contextlib.suppress(OSError):
                masked = mask_cpp(hdr.read_text(encoding="utf-8", errors="ignore")).text
                namespaces.update(
                    ns
                    for ns in re.findall(
                        r"\bnamespace\s+(?:inline\s+)?([A-Za-z_]\w*)\s*(?:::|\{)", masked
                    )
                    if ns != "inline"
                )
    return sorted(namespaces)


def add_third_party(
    manifest_path: Path,
    deps_dir: Path,
    *,
    repo_root: Path | None = None,
    fetch: Sequence[str] = (),
    previous_path: Path | None = None,
    fetcher: Callable[[str, dict[str, object], Path], Path | None] = fetch_dependency,
) -> None:
    """Scan third-party headers under `deps_dir` (and `--fetch` dependencies) and update `manifest_path`."""
    data = _read_json_dict(manifest_path)
    if data is None:
        return
    repo = (repo_root or manifest_path.parent).resolve()
    resolved_deps = (deps_dir if deps_dir.is_absolute() else repo / deps_dir).resolve()
    raw_fc = _read_json_dict(repo / "3rdparty/fetch_content.json") or {}
    deps = (
        {
            d["name"]: d
            for d in raw_fc["dependencies"]
            if isinstance(d, dict) and isinstance(d.get("name"), str)
        }
        if isinstance(raw_fc.get("dependencies"), list)
        else {}
    )
    lower_map = {k.lower(): k for k in deps}

    prev = _read_json_dict(previous_path) or {}
    prev_tp = _dict_map(prev.get("third_party")) if prev.get("format") == FORMAT else {}
    cur_tp = _dict_map(data.get("third_party"))

    tp: dict[str, dict[str, object]] = {k: v for k, v in cur_tp.items() if k not in deps}
    scanned: set[str] = set()
    if resolved_deps.is_dir():
        for child in sorted(resolved_deps.iterdir()):
            if child.is_dir() and child.name.endswith("-src"):
                raw_name = child.name[: -len("-src")]
                dep_name = lower_map.get(raw_name.lower(), raw_name)
                ver = str(deps.get(dep_name, {}).get("git_tag") or "")
                tp[dep_name] = {"namespaces": _scan_namespaces(child), "version": ver}
                scanned.add(dep_name.lower())

    if fetch:
        with tempfile.TemporaryDirectory(prefix="cbts-tp-fetch-") as tmp:
            for req in fetch:
                dep_name = lower_map.get(req.lower(), req)
                if dep_name.lower() in scanned:
                    continue
                dep_info = deps.get(dep_name)
                ver = str((dep_info or {}).get("git_tag") or "")
                reused = next(
                    (
                        c
                        for c in (cur_tp.get(dep_name), prev_tp.get(dep_name))
                        if isinstance(c, dict)
                        and isinstance(c.get("namespaces"), list)
                        and (not ver or c.get("version") == ver)
                    ),
                    None,
                )
                if reused is not None:
                    tp[dep_name] = reused
                elif (
                    dep_info is not None
                    and (tree := fetcher(dep_name, dep_info, Path(tmp) / dep_name)) is not None
                    and tree.is_dir()
                ):
                    tp[dep_name] = {"namespaces": _scan_namespaces(tree), "version": ver}

    data["third_party"] = dict(sorted(tp.items()))
    payload = json.dumps(data, indent=1, sort_keys=True) + "\n"
    partial = manifest_path.with_name(f"{manifest_path.name}.partial")
    partial.write_text(payload, encoding="utf-8")
    partial.replace(manifest_path)
