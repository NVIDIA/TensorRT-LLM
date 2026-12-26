# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Optional

from tensorrt_llm.scaffolding.task import Task


@dataclass
class MCPCallTask(Task):
    if TYPE_CHECKING:
        output_str: str = field(init=False)

    # mcp inputs
    tool_name: Optional[str] = field(default=None)
    args: Optional[dict] = field(default=None)
    # retrying control
    retry: Optional[int] = field(default=1)
    delay: Optional[float] = field(default=10)

    worker_tag: str | Enum | None = None

    #result field
    result_str: Optional[str] = None

    @staticmethod
    def create_mcptask(tool_name: str,
                       args: dict,
                       retry: int = 1,
                       delay: float = 1) -> "MCPCallTask":
        task = MCPCallTask()
        task.tool_name = tool_name
        task.args = args
        task.retry = retry
        task.delay = delay
        return task


@dataclass
class MCPListTask(Task):
    worker_tag: str | Enum | None = None

    #result field
    result_str: Optional[str] = None
    result_tools = None

    @staticmethod
    def create_mcptask() -> "MCPListTask":
        task = MCPListTask()
        return task
