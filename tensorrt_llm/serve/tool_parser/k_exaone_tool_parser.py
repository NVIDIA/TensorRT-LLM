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
from tensorrt_llm.serve.tool_parser.core_types import StructureInfo, _GetInfoFunc
from tensorrt_llm.serve.tool_parser.qwen3_tool_parser import Qwen3ToolParser


class KExaoneToolParser(Qwen3ToolParser):
    """Tool parser for K-EXAONE.

    K-EXAONE writes the same JSON call object as Qwen3, but with no newline
    inside the tags, as its chat template renders past calls::

        <tool_call>{"name": "get_weather", "arguments": {"city": "Seoul"}}</tool_call>
    """

    def __init__(self):
        super().__init__()
        self.bot_token = "<tool_call>"  # nosec B105
        self.eot_token = "</tool_call>"  # nosec B105

    def structure_info(self) -> _GetInfoFunc:
        return lambda name: StructureInfo(
            begin='<tool_call>{"name": "' + name + '", "arguments": ',
            end="}</tool_call>",
            trigger="<tool_call>",
        )
