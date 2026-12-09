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
"""Check that an x86_64 ELF binary's .text..bss window stays within 2 GiB."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

PC32_WINDOW_BYTES = 2 * 1024 * 1024 * 1024
MIB = 1024 * 1024
_WIDER_START_SECTIONS = frozenset({".text", ".rodata", ".nv_fatbin"})
_SECTION_RE = re.compile(
    r"^\s*\[\s*\d+\]\s+(?P<name>\S+)\s+\S+\s+"
    r"(?P<addr>[0-9a-fA-F]+)\s+[0-9a-fA-F]+\s+(?P<size>[0-9a-fA-F]+)\s+"
    r"[0-9a-fA-F]+\s+(?P<flags>\S*)"
)


@dataclass(frozen=True)
class ElfSection:
    name: str
    addr: int
    size: int
    flags: str

    @property
    def end(self) -> int:
        return self.addr + self.size

    @property
    def is_alloc(self) -> bool:
        return "A" in self.flags

    @property
    def is_large(self) -> bool:
        return "l" in self.flags


@dataclass(frozen=True)
class WindowReport:
    text_addr: int
    bss_end: int
    wider_start: int
    lrodata_bytes: int

    @property
    def text_to_bss_bytes(self) -> int:
        return self.bss_end - self.text_addr

    @property
    def text_to_bss_pct(self) -> float:
        return 100.0 * self.text_to_bss_bytes / PC32_WINDOW_BYTES

    @property
    def wider_bytes(self) -> int:
        return self.bss_end - self.wider_start

    @property
    def wider_pct(self) -> float:
        return 100.0 * self.wider_bytes / PC32_WINDOW_BYTES


def parse_readelf_sections(readelf_output: str) -> list[ElfSection]:
    sections: list[ElfSection] = []
    for line in readelf_output.splitlines():
        match = _SECTION_RE.match(line)
        if not match:
            continue
        flags = match.group("flags")
        if flags.isdigit():
            flags = ""
        sections.append(
            ElfSection(
                name=match.group("name"),
                addr=int(match.group("addr"), 16),
                size=int(match.group("size"), 16),
                flags=flags,
            )
        )
    return sections


def read_elf_sections(binary_path: Path, readelf: str = "readelf") -> list[ElfSection]:
    result = subprocess.run(
        [readelf, "-SW", str(binary_path)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return parse_readelf_sections(result.stdout)


def measure_text_to_bss_window(sections: list[ElfSection]) -> WindowReport:
    by_name = {section.name: section for section in sections if section.is_alloc}
    text = by_name.get(".text")
    bss = by_name.get(".bss")
    if text is None:
        raise ValueError("ELF binary has no allocatable .text section")
    if bss is None:
        raise ValueError("ELF binary has no allocatable .bss section")
    if bss.end < text.addr:
        raise ValueError(
            f"Unexpected section layout: .bss end (0x{bss.end:x}) precedes .text (0x{text.addr:x})"
        )

    wider_candidates = [
        section.addr
        for section in sections
        if section.is_alloc
        and not section.is_large
        and section.name in _WIDER_START_SECTIONS
        and section.size > 0
    ]
    wider_start = min(wider_candidates) if wider_candidates else text.addr

    lrodata_bytes = sum(
        section.size for section in sections if section.is_alloc and section.is_large
    )
    return WindowReport(
        text_addr=text.addr,
        bss_end=bss.end,
        wider_start=wider_start,
        lrodata_bytes=lrodata_bytes,
    )


def format_summary(binary_path: Path, report: WindowReport, max_window_pct: float) -> str:
    return (
        f"{binary_path.name}: x86_64 .text..bss window is "
        f"{report.text_to_bss_bytes / MIB:.1f} MiB / {PC32_WINDOW_BYTES / MIB:.0f} MiB "
        f"({report.text_to_bss_pct:.1f}%, limit {max_window_pct:.1f}%; "
        f"non-large span {report.wider_bytes / MIB:.1f} MiB ({report.wider_pct:.1f}%), "
        f"SHF_X86_64_LARGE {report.lrodata_bytes / MIB:.1f} MiB)"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify an x86_64 ELF binary's .text..bss window stays within a percentage of 2 GiB."
    )
    parser.add_argument("binary", type=Path, help="Path to the linked x86_64 ELF binary.")
    parser.add_argument("--readelf", default="readelf", help="Path to the readelf executable.")
    parser.add_argument(
        "--max-window-pct",
        type=float,
        default=85.0,
        help="Fail when .text..bss exceeds this percentage of 2 GiB (default: 85.0; 0 disables).",
    )
    args = parser.parse_args(argv)

    if args.max_window_pct <= 0.0:
        return 0

    sections = read_elf_sections(args.binary, readelf=args.readelf)
    report = measure_text_to_bss_window(sections)
    summary = format_summary(args.binary, report, args.max_window_pct)
    if report.text_to_bss_pct > args.max_window_pct:
        print(f"ERROR: {summary}", file=sys.stderr)
        print("Largest sections inside .text..bss:", file=sys.stderr)
        culprits = sorted(
            (
                section
                for section in sections
                if section.is_alloc
                and section.size > 0
                and section.addr >= report.text_addr
                and section.end <= report.bss_end
            ),
            key=lambda section: section.size,
            reverse=True,
        )
        for section in culprits[:10]:
            large_tag = " [SHF_X86_64_LARGE]" if section.is_large else ""
            print(
                f"  {section.name:<32s} {section.size / MIB:8.2f} MiB"
                f"  (0x{section.addr:x}..0x{section.end:x}){large_tag}",
                file=sys.stderr,
            )
        return 1

    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
