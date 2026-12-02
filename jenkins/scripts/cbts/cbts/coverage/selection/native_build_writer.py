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
"""Writer for `native_build_record_<arch>.json` in post-merge builds."""

from __future__ import annotations

from pathlib import Path

from cbts.coverage.selection.native_build import ARCHS, FORMAT


def build_record(repo_root: Path, build_dir: Path, arch: str) -> dict[str, object]:
    """Produce a format-2 build record for `arch` from `build_dir`."""
    if arch not in ARCHS:
        raise ValueError(f"unsupported arch {arch!r}; expected one of {ARCHS}")
    return {
        "format": FORMAT,
        "arch": arch,
        "generated_files": {},
        "outside_names": [],
    }
