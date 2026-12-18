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
"""The pool evictor's measured LRU eviction age (eviction.py): a diagnostic in its 30 s report; no decision reads it.

An end's age at its eviction is the time, on the evictor's clock, since its last push into the LRU order
(`EndpointUnit.stamp`): its endpoint being indexed (the end of its prefill, once its saves landed), a longer end on its
path being indexed (which re-ages it as a used prefix), its own end being saved again, or a generation server's lease on
it landing whole. Only ordinary ends count, clean and not small: an unclean end goes first and a small one is ordered
`--demote-small-s` older, so neither says how long an ordinary conversation's chain survives an idle.

The report's field is "median LRU eviction age <seconds> s (last <n> ordinary ends evicted)": the median over the last
WINDOW such evictions at the time of the report (n of them in the window), absent until MIN_SAMPLES are in.
"""

from collections import deque
from typing import Deque, Optional

__all__ = ["EvictionAges"]


class EvictionAges:
    """The ages of the last WINDOW ordinary ends the LRU evicted."""

    WINDOW = 2048
    MIN_SAMPLES = 256

    def __init__(self):
        self.ages: Deque[float] = deque(maxlen=self.WINDOW)

    def add(self, age: float) -> None:
        self.ages.append(float(age))

    @property
    def median(self) -> Optional[float]:
        """The median age over the window; None until MIN_SAMPLES are in."""
        if len(self.ages) < self.MIN_SAMPLES:
            return None
        return sorted(self.ages)[len(self.ages) // 2]

    def report(self) -> str:
        """The evictor report's field, or "" until MIN_SAMPLES are in."""
        median = self.median
        if median is None:
            return ""
        return f"; median LRU eviction age {median:.0f} s (last {len(self.ages)} ordinary ends evicted)"
