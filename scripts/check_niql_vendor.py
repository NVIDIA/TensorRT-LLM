# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the vendored NIQL copy against its NIQL_VERSION manifest.

pre-commit's file hooks skip cpp/tensorrt_llm/thop/niql/, which is formatted where NIQL is
maintained, so this always-run check keeps the copy and its manifest in step: every file that
the manifest's ``files:`` section lists must exist with its sha256, and the directory may hold
no other file but NIQL_VERSION itself.

Exit codes:
  0  the copy matches its manifest
  1  a file differs from its sha256, is missing, or is not listed; or the manifest is unreadable
"""

import argparse
import hashlib
import sys
from pathlib import Path

NIQL_DIR = Path("cpp/tensorrt_llm/thop/niql")
MANIFEST = "NIQL_VERSION"


def read_manifest(path: Path) -> dict[str, str]:
    """Return the manifest's ``files:`` section: each relative path and its sha256."""
    lines = path.read_text(encoding="utf-8").splitlines()
    try:
        start = lines.index("files:") + 1
    except ValueError:
        raise ValueError(f"{path}: no files: section") from None
    files = {}
    for line in lines[start:]:
        if not line.strip():
            continue
        fields = line.split(None, 1)
        if len(fields) != 2 or len(fields[0]) != 64:
            raise ValueError(f"{path}: malformed line {line!r}")
        name = fields[1].strip()
        if name in files:
            raise ValueError(f"{path}: {name} is listed twice")
        files[name] = fields[0]
    return files


def check(root: Path) -> list[str]:
    """Return every difference between the copy under ``root`` and its manifest."""
    directory = root / NIQL_DIR
    manifest = directory / MANIFEST
    if not manifest.is_file():
        return [f"{NIQL_DIR / MANIFEST}: missing"]
    try:
        listed = read_manifest(manifest)
    except (OSError, ValueError) as error:
        return [str(error)]
    present = {
        path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()
    }
    problems = []
    for name, digest in sorted(listed.items()):
        if name not in present:
            problems.append(f"{NIQL_DIR / name}: listed in {MANIFEST} but missing")
        elif hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            problems.append(f"{NIQL_DIR / name}: differs from its {MANIFEST} sha256")
    for name in sorted(present - set(listed) - {MANIFEST}):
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
    args = parser.parse_args(argv)
    problems = check(args.root)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        print(f"Re-vendor NIQL so that {NIQL_DIR / MANIFEST} lists its files.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
