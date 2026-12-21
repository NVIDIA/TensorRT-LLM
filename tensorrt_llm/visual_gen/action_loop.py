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
"""Drive an interactive video session with one chunk of action rows per observation."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tensorrt_llm.llmapi.utils import set_api_status

from .session import SessionInput, SessionResult, VisualGenSession
from .session_errors import SessionError

__all__ = ["ActionLoop", "Actions", "Observation"]


@set_api_status("prototype")
@dataclass(frozen=True, eq=False)
class Actions:
    """The controls for one advance.

    Supply a CPU tensor of shape ``[rows, features]`` with the dtype the session declares.
    Set ``domain_name`` to one embodiment name or a list of names, one per row.
    Omit it to keep the previous live value, including a previous list.
    """

    rows: torch.Tensor
    domain_name: str | list[str] | None = None


@set_api_status("prototype")
@dataclass(frozen=True, eq=False)
class Observation:
    """A video chunk that the caller owns, even after the session closes.

    The tensor keeps the stream shape and dtype. The initial observation has no
    advance index. The first action produces advance zero.
    """

    video: torch.Tensor
    advance_index: int | None


def _observation(result: SessionResult) -> Observation | None:
    if result.done:
        if result.error is not None:
            raise SessionError(result.error)
        return None
    video = result.copy().video
    if video is None:
        raise SessionError("Expected a video chunk in the session result")
    return Observation(video, result.advance_index)


@set_api_status("prototype")
class ActionLoop:
    """Read the initial video, then send one action tensor for each video chunk.

    Use one loop on a newly opened session. Let the session context manager close it.
    Both reads return ``None`` on normal completion and raise ``SessionError`` on a
    terminal failure. Use the underlying session directly for other input or stream layouts.
    """

    def __init__(self, session: VisualGenSession) -> None:
        caps = session.capabilities
        if not caps.lockstep or not caps.initial_result:
            raise ValueError("ActionLoop requires a lockstep session with an initial result")
        queued = caps.queue_inputs
        if len(queued) != 1 or queued[0].name != "actions" or queued[0].type != "tensor":
            raise ValueError("ActionLoop requires a single queued tensor input named 'actions'")
        if len(caps.streams) != 1 or caps.streams[0].name != "video":
            raise ValueError("ActionLoop requires a single output stream named 'video'")
        self._session = session
        self._actions = queued[0]
        self._started = False

    def initial_observation(self) -> Observation | None:
        """Read the initial result once, before the first action."""
        if self._started:
            raise SessionError("The loop already read the initial observation")
        self._started = True
        with self._session.results() as results:
            return _observation(next(results))

    def advance(self, actions: Actions) -> Observation | None:
        """Submit the action rows and any live update together and return the next video."""
        if not self._started:
            raise SessionError("Call initial_observation() before the first advance")
        if not isinstance(actions.rows, torch.Tensor):
            raise ValueError("Actions.rows must be a tensor")
        inputs = [SessionInput(self._actions, actions.rows)]
        domain = actions.domain_name
        if domain is not None:
            spec = self._session.capabilities.input("domain_name")
            if spec.policy != "live" or spec.type != "list":
                raise ValueError("ActionLoop requires 'domain_name' to be a live list input")
            inputs.append(SessionInput(spec, [domain] if isinstance(domain, str) else domain))
        return _observation(self._session.advance(*inputs))
