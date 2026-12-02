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

import pytest

from tensorrt_llm.evaluate.covost2 import CoVoST2


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (
            "The guide points to the sign.\nGerman: Das Schild trägt die Aufschrift German: hier entlang.",
            "Das Schild trägt die Aufschrift German: hier entlang.",
        ),
        ("The sign reads German: right this way.", "The sign reads German: right this way."),
        (
            "German: Entwurf.\nThe final translation is German: almost ready.\n German: Fertig.\nZweite Zeile.",
            "Fertig.\nZweite Zeile.",
        ),
        ("İstanbul.\r\n\tGeRmAn:Fertig.", "Fertig."),
        ('Translation: "Guten Morgen."', "Guten Morgen."),
        ("", ""),
    ],
    ids=[
        "inline-label-in-translation",
        "inline-label-without-header",
        "last-header",
        "unicode-offset",
        "plain-text",
        "empty",
    ],
)
def test_covost2_extracts_language_headers(response: str, expected: str) -> None:
    assert CoVoST2._extract_translation(response, "German") == expected
