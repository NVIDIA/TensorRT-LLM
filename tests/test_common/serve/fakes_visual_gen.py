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
"""Fake VisualGen generator for CPU tests of the standalone VisualGenServer."""

import itertools
from typing import Any, AsyncIterator, Dict, List, Optional

from tensorrt_llm.visual_gen.args import VisualGenArgs

__all__ = ["FakeVisualGen"]


class FakeVisualGen:
    """Lightweight VisualGen generator fake for standalone ``VisualGenServer`` CPU tests."""

    def __init__(self, model: str = "fake-visual-gen") -> None:
        self.model = model
        self.args = VisualGenArgs()
        self.executor = None
        self._req_counter = itertools.count()

    def generate_async(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("FakeVisualGen does not generate.")

    async def get_stats_async(self, timeout: Optional[float] = None) -> AsyncIterator[Dict]:
        del timeout
        if False:
            yield {}

    def get_memory_report(self, timeout: float = 30.0) -> List[Dict[str, Any]]:
        del timeout
        return []

    def shutdown(self) -> None:
        return None
