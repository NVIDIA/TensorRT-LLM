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
"""Shared logging capture and async polling helpers for serving unit tests."""

import asyncio
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import pytest

from tensorrt_llm.logger import logger

_LEVEL_TO_SEVERITY = {
    logging.DEBUG: "debug",
    logging.INFO: "info",
    logging.WARNING: "warning",
    logging.ERROR: "error",
    logging.CRITICAL: "internal_error",
}


@contextmanager
def capture_trtllm_logs(
    monkeypatch: pytest.MonkeyPatch, level: int = logging.WARNING
) -> Iterator[list[tuple[str, str]]]:
    """Capture ``tensorrt_llm.logger`` messages at or above ``level`` as ``(levelname, msg)``."""
    messages: list[tuple[str, str]] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            messages.append((record.levelname, record.getMessage()))

    handler = Capture(level=level)
    stdlib_logger = logger.python_logger
    previous_level = stdlib_logger.level
    with monkeypatch.context() as patch:
        patch.setattr(logger, "_min_severity", _LEVEL_TO_SEVERITY[level])
        patch.setattr(logger, "_module_levels", {})
        stdlib_logger.addHandler(handler)
        stdlib_logger.setLevel(level)
        try:
            yield messages
        finally:
            stdlib_logger.setLevel(previous_level)
            stdlib_logger.removeHandler(handler)


async def wait_until(predicate: Callable[[], bool], timeout: float = 5.0) -> None:
    """Poll ``predicate`` until it returns true or ``timeout`` seconds elapse."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        assert loop.time() < deadline, "condition never became true"
        await asyncio.sleep(0.01)
