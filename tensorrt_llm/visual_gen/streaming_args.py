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
"""Configuration of a VisualGen engine that serves streaming sessions."""

from typing import Optional

from tensorrt_llm.llmapi.llm_args import Field
from tensorrt_llm.llmapi.utils import StrictBaseModel

from .args import VisualGenArgs

__all__ = [
    "SessionConfig",
    "StreamingVisualGenArgs",
]


class SessionConfig(StrictBaseModel):
    """Engine settings for streaming sessions (``StreamingVisualGen.open_session``)."""

    delivery_slots: int = Field(
        2,
        ge=1,
        status="prototype",
        description=(
            "Delivery slots per session: results the worker may hold for the client "
            "at once, each sized for the pipeline's largest result. 2 lets the worker "
            "produce the next result while the client uses the current one; more lets "
            "it run further ahead when inputs are already available."
        ),
    )
    idle_timeout: Optional[float] = Field(
        10.0,
        gt=0,
        status="prototype",
        description=(
            "Seconds a session may wait for the client (no submit, no result request, "
            "no slot return) while only the client can make progress, before the "
            "executor closes it and frees the model instance. Results the client had "
            "not read are discarded, and the session then ends with an error that "
            "says how many. "
            "An open session occupies its model instance, so a client that pauses "
            "longer than this between calls loses the session. None disables the timeout."
        ),
    )


class StreamingVisualGenArgs(VisualGenArgs):
    """``VisualGenArgs`` plus the settings of streaming sessions.

    Pass it to ``StreamingVisualGen``.
    """

    session_config: SessionConfig = Field(
        default_factory=SessionConfig,
        status="prototype",
        description="Streaming session settings: delivery slots per session and the idle timeout.",
    )
