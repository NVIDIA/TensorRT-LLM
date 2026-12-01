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
"""Checks that the C++ test bundle holds each embedded kernel in one file.

Kernels embedded by cpp/cmake/modules/tllm_cubin_archive.cmake are large, and a test that links
the kernel library directly carries a copy of every one of them. In a bundle build such tests link
a shared test library instead, so the archive carries the kernels once. This script fails when
they are packaged more than once, and names the files that hold them.

An embedded kernel is recognized by two data symbols in a file's symbol table: a start symbol
whose name ends in _cubin, and an end symbol of the same name plus _end. Its size is the distance
between the two. The files must therefore still have their symbol table.

Rules:
    K1: embedded kernels held by more than one packaged file add up to no more than the limit.
    K2: the bundle holds at least one embedded kernel. A bundle where none is found means this
        script no longer recognizes them.

Exit status:
    0: K1 and K2 hold.
    1: K1 or K2 is broken.
    2: the check could not run (the folder is missing, or nm is missing or fails).
"""

import argparse
import concurrent.futures
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

_ELF_MAGIC = b"\x7fELF"
_BYTES_PER_MB = 1_000_000
_DEFAULT_MAX_DUPLICATE_MB = 50.0
_MAX_WORKERS = 8
# A demangled data symbol: namespaces, the kernel's name, _cubin and, for the end symbol, _end.
# The length symbol (_cubin_len) and functions, whose demangled names carry a parameter list, do
# not match.
_KERNEL_SYMBOL = re.compile(r"^(?P<kernel>[\w:]*\w_cubin)(?P<end>_end)?$")
_ADVICE = (
    "In a test bundle build, tests that need the same kernels take them from one shared test\n"
    "library, as the FMHA tests do from tllm_test_fmha. Link the files named above against that\n"
    "library, or add one if the kernel family has none\n"
    '(see cpp/tests/AGENTS.md, "CI bundle and source-build fallback").'
)


class SharedKernels(NamedTuple):
    """Embedded kernels that the same set of files holds."""

    files: tuple[str, ...]
    """Paths of the files that hold the kernels, sorted."""
    count: int
    """Number of kernels."""
    extra_bytes: int
    """Bytes the bundle would lose if only one of the files held the kernels."""


def parse_kernels(nm_listing: str) -> dict[str, int]:
    """Reads the embedded kernels out of a symbol listing.

    Args:
        nm_listing: Output of `nm --defined-only -C` for one file.

    Returns:
        The size in bytes of each embedded kernel, by the qualified name of its start symbol.
    """
    starts: dict[str, int] = {}
    ends: dict[str, int] = {}
    for line in nm_listing.splitlines():
        if "_cubin" not in line:
            continue
        fields = line.split(maxsplit=2)
        if len(fields) != 3:
            continue
        match = _KERNEL_SYMBOL.match(fields[2])
        if match is None:
            continue
        try:
            address = int(fields[0], 16)
        except ValueError:
            continue
        (ends if match["end"] else starts)[match["kernel"]] = address
    return {
        name: ends[name] - start
        for name, start in starts.items()
        if name in ends and ends[name] > start
    }


def find_shared_kernels(kernels_by_file: dict[str, dict[str, int]]) -> list[SharedKernels]:
    """Finds the embedded kernels that more than one file holds.

    Args:
        kernels_by_file: For each file, the size in bytes of each embedded kernel it holds.

    Returns:
        One entry per set of files that share kernels, largest first.
    """
    holders: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for path, kernels in kernels_by_file.items():
        for name, size in kernels.items():
            holders[name].append((path, size))

    counts: dict[tuple[str, ...], int] = defaultdict(int)
    extra_bytes: dict[tuple[str, ...], int] = defaultdict(int)
    for copies in holders.values():
        if len(copies) < 2:
            continue
        files = tuple(sorted(path for path, _ in copies))
        sizes = [size for _, size in copies]
        counts[files] += 1
        extra_bytes[files] += sum(sizes) - max(sizes)
    shared = [SharedKernels(files, counts[files], extra_bytes[files]) for files in counts]
    return sorted(shared, key=lambda group: (-group.extra_bytes, group.files))


def _megabytes(size: int) -> str:
    return f"{size / _BYTES_PER_MB:.1f} MB"


def _family(kernel: str) -> str:
    # tensorrt_llm::_v1::kernels::FmhaSm107aKernel_Qkv... -> FmhaSm107aKernel, and
    # tensorrt_llm::_v1::kernels::cubin_fmha_v2_flash_attention_... -> fmha.
    name = kernel.rsplit("::", 1)[-1].removeprefix("cubin_")
    return name.split("_", 1)[0]


def _holder_line(path: str, kernels: dict[str, int]) -> str:
    by_family: dict[str, int] = defaultdict(int)
    for name, size in kernels.items():
        by_family[_family(name)] += size
    families = ", ".join(
        f"{family} {_megabytes(size)}"
        for family, size in sorted(by_family.items(), key=lambda item: (-item[1], item[0]))
    )
    total = _megabytes(sum(kernels.values()))
    return f"  {path}: {len(kernels)} kernels, {total} ({families})"


def _shared_lines(shared: list[SharedKernels]) -> list[str]:
    return [
        f"  {group.count} kernels, {_megabytes(group.extra_bytes)}: {', '.join(group.files)}"
        for group in shared
    ]


def check(
    kernels_by_file: dict[str, dict[str, int]], files_scanned: int, max_duplicate_mb: float
) -> int:
    """Prints what the bundle holds and applies the rules K1 and K2.

    The report and a broken rule go to the same stream, so a build log shows them in order.

    Args:
        kernels_by_file: For each scanned file, the size in bytes of each embedded kernel it
            holds. Files that hold none may be left out.
        files_scanned: Number of files whose symbols were read.
        max_duplicate_mb: The limit of K1, in megabytes of 10^6 bytes.

    Returns:
        0 when both rules hold and 1 when one is broken.
    """
    holders = {path: kernels for path, kernels in kernels_by_file.items() if kernels}
    distinct = {name for kernels in holders.values() for name in kernels}
    print(f"Scanned {files_scanned} ELF files: {len(distinct)} embedded kernels.")
    for path in sorted(holders, key=lambda path: (-sum(holders[path].values()), path)):
        print(_holder_line(path, holders[path]))

    if not distinct:
        print(
            "ERROR: no embedded kernel was found. Kernels are recognized by a <name>_cubin and a\n"
            "<name>_cubin_end symbol (cpp/cmake/modules/tllm_cubin_archive.cmake). If that\n"
            "convention changed, or the packaged files lost their symbol table, update\n"
            "jenkins/scripts/check_cpp_test_bundle.py."
        )
        return 1

    shared = find_shared_kernels(holders)
    if not shared:
        return 0
    count = sum(group.count for group in shared)
    extra_bytes = sum(group.extra_bytes for group in shared)
    summary = f"{count} embedded kernels ({_megabytes(extra_bytes)}) are packaged more than once"
    limit = f"the limit is {max_duplicate_mb:g} MB"
    if extra_bytes <= max_duplicate_mb * _BYTES_PER_MB:
        print("\n".join([f"NOTE: {summary}; {limit}:", *_shared_lines(shared)]))
        return 0
    print("\n".join([f"ERROR: {summary}; {limit}:", *_shared_lines(shared), _ADVICE]))
    return 1


def _is_elf(path: Path) -> bool:
    with open(path, "rb") as file:
        return file.read(len(_ELF_MAGIC)) == _ELF_MAGIC


def _list_symbols(path: Path) -> str:
    result = subprocess.run(
        ["nm", "--defined-only", "--no-sort", "-C", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def scan_bundle(root: Path) -> tuple[int, dict[str, dict[str, int]]]:
    """Reads the embedded kernels of every ELF file under a folder.

    Args:
        root: The folder that the cpp_test_bundle install component filled.

    Returns:
        The number of ELF files read, and for each of them, by its path relative to `root`, the
        size in bytes of each embedded kernel it holds.

    Raises:
        OSError: A file cannot be read, or nm cannot be started.
        subprocess.CalledProcessError: nm fails on a file.
    """
    elf_files = sorted(
        path
        for folder, _, names in os.walk(root)
        for path in (Path(folder, name) for name in names)
        if path.is_file() and not path.is_symlink() and _is_elf(path)
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=_MAX_WORKERS) as pool:
        listings = list(pool.map(_list_symbols, elf_files))
    kernels_by_file = {
        path.relative_to(root).as_posix(): parse_kernels(listing)
        for path, listing in zip(elf_files, listings)
    }
    return len(elf_files), kernels_by_file


def main(argv: list[str] | None = None) -> int:
    """Runs the check on the folder named on the command line and returns the exit status."""
    parser = argparse.ArgumentParser(
        description="Fail when the C++ test bundle holds embedded kernels in more than one file."
    )
    parser.add_argument(
        "bundle_root",
        type=Path,
        help="folder that `cmake --install ... --component cpp_test_bundle` filled",
    )
    parser.add_argument(
        "--max-duplicate-mb",
        type=float,
        default=_DEFAULT_MAX_DUPLICATE_MB,
        help="megabytes (10^6 bytes) of embedded kernels that more than one file may hold "
        "(default: %(default)g)",
    )
    args = parser.parse_args(argv)

    if not args.bundle_root.is_dir():
        print(f"ERROR: {args.bundle_root} is not a folder; nothing was checked.", file=sys.stderr)
        return 2
    try:
        files_scanned, kernels_by_file = scan_bundle(args.bundle_root)
    except OSError as error:
        print(f"ERROR: the bundle could not be read: {error}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as error:
        print(f"ERROR: {error}\n{error.stderr}", file=sys.stderr)
        return 2
    return check(kernels_by_file, files_scanned, args.max_duplicate_mb)


if __name__ == "__main__":
    sys.exit(main())
