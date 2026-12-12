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
"""CXX_LINKER_LAUNCHER for x86_64 cubin-embedding targets.

Probes the complete final link command with `-Wl,--version`. Only when the
linker's version banner identifies LLD < 18 (which lacks native
SHF_X86_64_LARGE placement), appends `-Xlinker -T -Xlinker
<tllm_incbin_lrodata.lds>` to the link command. GNU ld (BFD), GNU gold, and
LLD >= 18 execute with unmodified arguments.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

_LLD_BANNER_RE = re.compile(
    r"^(?:[^/\s-][^\n/]*?\s)?LLD\s+(\d+)\.\d+[^\n]*\(compatible with GNU linkers\)\s*$",
    re.MULTILINE,
)
_LDS_PATH = Path(__file__).resolve().parent.parent / "templates" / "tllm_incbin_lrodata.lds"


def _is_lld_lt_18(cmd: list[str]) -> bool:
    result = subprocess.run(
        [*cmd, "-Wl,--version"],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=60,
    )
    match = _LLD_BANNER_RE.search(result.stdout) or _LLD_BANNER_RE.search(result.stderr)
    return match is not None and int(match.group(1)) < 18


def main(argv: list[str]) -> int:
    if not argv:
        raise SystemExit("tllm_link_cubin_lrodata.py: missing link command")
    cmd = list(argv)
    if _is_lld_lt_18(cmd):
        cmd.extend(["-Xlinker", "-T", "-Xlinker", str(_LDS_PATH)])
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
