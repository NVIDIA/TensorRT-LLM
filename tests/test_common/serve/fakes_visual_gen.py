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
"""Fake VisualGen generators for CPU tests of the VISUAL_GEN serving role.

Kept in its own module so that only tests that build a VisualGen app import the
``tensorrt_llm.visual_gen`` tree: ``OpenAIServer`` detects VisualGen generators
by probing ``sys.modules`` for ``tensorrt_llm.visual_gen.visual_gen``, so
importing this module is what makes ``_is_visual_gen_instance`` able to say yes.
"""

import asyncio
import collections
import itertools
import threading
from types import SimpleNamespace
from typing import Any

import torch

from tensorrt_llm._torch.visual_gen.action_policy import (
    RETURN_VIDEO_PARAM,
    SESSION_ID_PARAM,
    ActionPolicySpec,
    action_observation_param_specs,
)
from tensorrt_llm._torch.visual_gen.pipeline import ExtraParamSchema
from tensorrt_llm.visual_gen.args import VisualGenArgs
from tensorrt_llm.visual_gen.output import VisualGenMetrics, VisualGenOutput
from tensorrt_llm.visual_gen.params import VisualGenParams, validate_visual_gen_params
from tensorrt_llm.visual_gen.visual_gen import VisualGen

__all__ = ["FAKE_POLICY_SPEC", "FakeActionPolicy", "FakeVisualGen", "GatedResult"]

# The policy FakeActionPolicy serves: two cameras, pose8 state rows, episode state per
# session and a predicted video, so every optional observation key is declared.
FAKE_POLICY_SPEC = ActionPolicySpec(
    policy_family="fake",
    camera_keys=["exterior", "wrist"],
    state_dim=8,
    state_layout="[x, y, z, qw, qx, qy, qz, grip]",
    action_horizon=4,
    action_dim=3,
    action_layout="[x, y, z]",
    sessions=True,
    predicted_video=True,
    max_sessions=2,
    session_idle_timeout_s=60.0,
)


class FakeVisualGen(VisualGen):
    """VisualGen generator fake; subclassing keeps ``isinstance`` checks true."""

    def __init__(self, model: str = "fake-visual-gen") -> None:
        # Never run VisualGen.__init__ (it loads a pipeline). VisualGen.shutdown,
        # which __del__ calls, returns early when executor is None.
        self.model = model
        self.args = VisualGenArgs()
        self.executor = None
        self._req_counter = itertools.count()

    def generate_async(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("FakeVisualGen does not generate.")


class _ResolvedResult:
    """A ``VisualGenResult`` whose outcome is already known: a value, or the exception it raises."""

    def __init__(self, result: Any) -> None:
        self._result = result

    def result(self, timeout: float | None = None) -> Any:
        if isinstance(self._result, BaseException):
            raise self._result
        return self._result

    async def aresult(self, timeout: float | None = None) -> Any:
        return self.result(timeout)

    def __await__(self):
        return self.aresult().__await__()


class GatedResult(_ResolvedResult):
    """A scripted outcome that resolves only once :meth:`release` is called.

    ``started`` is set when a caller starts waiting, so a test can act while the call
    runs, such as send a second step of the same session.
    """

    def __init__(self, result: Any) -> None:
        super().__init__(result)
        self.started = threading.Event()
        self._gate = threading.Event()

    def release(self) -> None:
        self._gate.set()

    async def aresult(self, timeout: float | None = None) -> Any:
        self.started.set()
        await asyncio.to_thread(self._gate.wait, 30)
        return self.result(timeout)


class FakeActionPolicy(FakeVisualGen):
    """VisualGen fake that serves a scripted action policy.

    ``executor`` carries what the READY handshake gives a real ``VisualGen``: the
    policy declaration, its extra parameters (the observation keys and
    ``guidance_scale_action``) and its default generation parameters.
    ``generate_async`` validates the params as ``VisualGen.generate_async`` does,
    records the call in ``calls`` and resolves to the next result queued with
    :meth:`script`. Without one it returns zero actions of the full horizon, one
    command per action row in ``extras`` and, when the call set ``return_video``,
    a predicted video; a call that names a session that is not open fails as a
    client error, as a pipeline that keeps episodes fails it.

    ``open_action_session_async`` and ``close_action_session_async`` record the
    sessions in ``opened`` and ``closed`` and keep ``open_sessions`` current. An open
    resolves to the declaration, or to the outcome queued with :meth:`script_open`.
    """

    def __init__(
        self, model: str = "fake-policy", spec: ActionPolicySpec = FAKE_POLICY_SPEC
    ) -> None:
        super().__init__(model=model)
        self.executor = SimpleNamespace(
            default_generation_params={"num_inference_steps": 2, "guidance_scale": 4.0},
            extra_param_specs={
                **action_observation_param_specs(spec),
                "guidance_scale_action": ExtraParamSchema(
                    type="float", default=1.0, description="Text guidance on the actions."
                ),
            },
            supports_image_edit=False,
            ref_slot_specs={},
            action_policy_spec=spec,
        )
        self.calls: list[tuple[str, VisualGenParams]] = []
        self.opened: list[tuple[str, VisualGenParams]] = []
        self.closed: list[str] = []
        self.open_sessions: set[str] = set()
        self._scripted: collections.deque[Any] = collections.deque()
        self._scripted_opens: collections.deque[Any] = collections.deque()

    def script(self, result: VisualGenOutput | BaseException | _ResolvedResult) -> None:
        """Queue the outcome of a later call: an output, the exception it raises, or a handle."""
        self._scripted.append(result)

    def script_open(self, result: ActionPolicySpec | BaseException) -> None:
        """Queue the outcome of a later open: the session's declaration, or the exception it raises."""
        self._scripted_opens.append(result)

    def _validated(self, params: VisualGenParams | None) -> VisualGenParams:
        executor = self.executor
        # Like the engine: validate a snapshot, not the caller's object.
        params = (params or VisualGenParams()).model_copy(deep=True)
        validate_visual_gen_params(
            params,
            declared_defaults=executor.default_generation_params,
            extra_param_specs=executor.extra_param_specs,
            ref_slot_specs=executor.ref_slot_specs,
        )
        return params

    def open_action_session_async(
        self, session_id: str, params: VisualGenParams | None = None
    ) -> _ResolvedResult:
        params = self._validated(params)
        self.opened.append((session_id, params))
        result = self._scripted_opens.popleft() if self._scripted_opens else None
        if result is None:
            result = self.executor.action_policy_spec
        if not isinstance(result, BaseException):
            self.open_sessions.add(session_id)
        return _ResolvedResult(result)

    def close_action_session_async(self, session_id: str) -> _ResolvedResult:
        self.closed.append(session_id)
        self.open_sessions.discard(session_id)
        return _ResolvedResult(None)

    def generate_async(self, inputs: str, params: VisualGenParams | None = None) -> _ResolvedResult:
        params = self._validated(params)
        self.calls.append((inputs, params))
        session_id = (params.extra_params or {}).get(SESSION_ID_PARAM)
        if session_id is not None and session_id not in self.open_sessions:
            return _ResolvedResult(ValueError(f"Generation failed: no open session {session_id!r}"))
        if self._scripted:
            result = self._scripted.popleft()
            return result if isinstance(result, _ResolvedResult) else _ResolvedResult(result)
        return _ResolvedResult(self._default_output(params))

    def _default_output(self, params: VisualGenParams) -> VisualGenOutput:
        spec = self.executor.action_policy_spec
        return_video = bool((params.extra_params or {}).get(RETURN_VIDEO_PARAM))
        return VisualGenOutput(
            request_id=next(self._req_counter),
            action=torch.zeros(1, spec.action_horizon, spec.action_dim),
            video=torch.zeros(1, 2, 4, 4, 3, dtype=torch.uint8) if return_video else None,
            metrics=VisualGenMetrics(generation=0.25, denoise=0.125),
            extras={"commands": [{"row": row} for row in range(spec.action_horizon)]},
        )

    def shutdown(self) -> None:
        # No workers to stop; dropping the executor makes later calls fail loudly.
        self.executor = None
