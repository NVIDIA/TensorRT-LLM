# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the vendored NIQL copy against its NIQL_VERSION manifest.

pre-commit's file hooks skip cpp/tensorrt_llm/thop/niql/, which is formatted where NIQL is
maintained, so this always-run check keeps the copy and its manifest in step: every file that
the manifest's ``files:`` section lists must exist with its sha256, and the directory may hold
no other file but NIQL_VERSION itself.

With --index, as the pre-commit hook runs it, the copy is what the commit holds: the files that
the Git index being committed tracks under the directory, with their staged bytes
(GIT_INDEX_FILE, which ``git commit -a`` sets, is honored; an object that ``git replace``
substitutes for a staged one is not). A file the index does not track, such as a local build's
objects, is not part of the commit and is not checked. Without it, the check reads the directory
as it stands, for a copy not yet staged. Both read a symbolic link as Git records it, whose bytes
are the path it points to, whether that path exists or not.

Exit codes:
  0  the copy matches its manifest
  1  a file differs from its sha256, is missing, or is not listed; or the manifest is unreadable
"""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

NIQL_DIR = Path("cpp/tensorrt_llm/thop/niql")
MANIFEST = "NIQL_VERSION"


def read_manifest(text: str, where: Path) -> dict[str, str]:
    """Return the manifest's ``files:`` section: each relative path and its sha256."""
    lines = text.splitlines()
    try:
        start = lines.index("files:") + 1
    except ValueError:
        raise ValueError(f"{where}: no files: section") from None
    files = {}
    for line in lines[start:]:
        if not line.strip():
            continue
        fields = line.split(None, 1)
        if len(fields) != 2 or len(fields[0]) != 64:
            raise ValueError(f"{where}: malformed line {line!r}")
        name = fields[1].strip()
        if name in files:
            raise ValueError(f"{where}: {name} is listed twice")
        files[name] = fields[0]
    return files


def directory_files(root: Path) -> dict[str, bytes]:
    """The files under the vendored directory as it stands, by path relative to it.

    A symbolic link is read as Git records it: its bytes are the path it points to.
    """
    directory = root / NIQL_DIR
    files: dict[str, bytes] = {}
    for path in directory.rglob("*"):
        name = path.relative_to(directory).as_posix()
        if path.is_symlink():
            files[name] = os.fsencode(os.readlink(path))
        elif path.is_file():
            files[name] = path.read_bytes()
    return files


def _git(root: Path, args: list[str], data: bytes | None = None) -> bytes:
    env = dict(os.environ)
    if env.get("GIT_INDEX_FILE"):
        # git commit -a's temporary index, which git may name relative to the hook's directory.
        env["GIT_INDEX_FILE"] = os.path.abspath(env["GIT_INDEX_FILE"])
    # The objects the index records, never one that a replacement ref (refs/replace) puts in place.
    env["GIT_NO_REPLACE_OBJECTS"] = "1"
    return subprocess.run(
        ["git", *args], cwd=root, input=data, env=env, capture_output=True, check=True
    ).stdout


def index_files(root: Path) -> dict[str, bytes]:
    """The files the Git index tracks under the vendored directory, with their staged bytes.

    Raises:
        OSError: git cannot run.
        subprocess.CalledProcessError: git cannot read the index or its objects.
        ValueError: a staged file's object is missing.
    """
    listing = _git(root, ["ls-files", "-z", "--stage", "--", NIQL_DIR.as_posix()])
    entries = []
    for record in listing.split(b"\0"):
        if record:
            meta, path = record.split(b"\t", 1)
            _, oid, stage = meta.decode().split()
            if stage == "0":
                entries.append((Path(os.fsdecode(path)).relative_to(NIQL_DIR).as_posix(), oid))
    batch = _git(root, ["cat-file", "--batch"], "".join(f"{oid}\n" for _, oid in entries).encode())
    files, at = {}, 0
    for name, oid in entries:
        end = batch.index(b"\n", at)
        header = batch[at:end].split()
        if len(header) != 3:
            raise ValueError(f"{NIQL_DIR / name}: its staged object {oid} is missing")
        size = int(header[2])
        files[name] = batch[end + 1 : end + 1 + size]
        at = end + 1 + size + 1
    return files


def check(root: Path, index: bool = False) -> list[str]:
    """Return every difference between the copy under ``root`` and its manifest.

    With ``index``, the copy is the files the Git index tracks under the directory, with
    their staged bytes; otherwise the directory as it stands.
    """
    try:
        files = index_files(root) if index else directory_files(root)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        detail = error.stderr.decode(errors="replace").strip() if hasattr(error, "stderr") else ""
        return [f"{NIQL_DIR}: cannot read the copy ({detail or error})"]
    if MANIFEST not in files:
        return [f"{NIQL_DIR / MANIFEST}: missing"]
    try:
        listed = read_manifest(files[MANIFEST].decode("utf-8"), NIQL_DIR / MANIFEST)
    except (UnicodeDecodeError, ValueError) as error:
        return [str(error)]
    problems = []
    for name, digest in sorted(listed.items()):
        if name not in files:
            problems.append(f"{NIQL_DIR / name}: listed in {MANIFEST} but missing")
        elif hashlib.sha256(files[name]).hexdigest() != digest:
            problems.append(f"{NIQL_DIR / name}: differs from its {MANIFEST} sha256")
    for name in sorted(set(files) - set(listed) - {MANIFEST}):
        problems.append(f"{NIQL_DIR / name}: not listed in {MANIFEST}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="the repository root (default: this script's repository)",
    )
    parser.add_argument(
        "--index",
        action="store_true",
        help="check the files the Git index being committed holds, as the pre-commit hook does "
        "(default: the directory as it stands)",
    )
    args = parser.parse_args(argv)
    problems = check(args.root, args.index)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        print(f"Re-vendor NIQL so that {NIQL_DIR / MANIFEST} lists its files.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
