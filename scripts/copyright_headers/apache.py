# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Apache 2.0 license text and its comparison.

The copyright header check and the C++ license check use this one definition of the text.
"""

from __future__ import annotations

LICENSE_ID = "Apache-2.0"
LICENSE_TEXT = """Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License."""


def paragraphs(text: str) -> list[str]:
    """Return the paragraphs of a text, with one space for each group of white space."""
    segments = [""]
    for line in text.split("\n"):
        line = line.strip()
        if line:
            segments[-1] += line + " "
        else:
            segments.append("")
    return [" ".join(segment.split()) for segment in segments]


LICENSE_PARAGRAPHS = paragraphs(LICENSE_TEXT)
_NORMALIZED_TEXT = " ".join(LICENSE_PARAGRAPHS)


def starts_with_license_paragraphs(segments: list[str]) -> bool:
    """Compare the first paragraphs with the full license text."""
    return segments[: len(LICENSE_PARAGRAPHS)] == LICENSE_PARAGRAPHS


def starts_with_license_text(text: str) -> bool:
    """Compare the start of a text with the full license text. White space has no effect."""
    return " ".join(text.split()).startswith(_NORMALIZED_TEXT)
