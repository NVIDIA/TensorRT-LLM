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

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call

import pytest

from tensorrt_llm import LLM, AsyncLLM
from tensorrt_llm.llmapi import ExecutorMemoryType, RuntimeMemoryStatus, SleepConfig

pytestmark = pytest.mark.cpu_only


def _make_llm() -> LLM:
    llm = object.__new__(LLM)
    llm.shutdown = MagicMock()
    llm.args = SimpleNamespace(sleep_config=SleepConfig())
    llm._orchestrator_type = None
    llm._encode_only = False
    llm._executor = SimpleNamespace(sleep=MagicMock())
    llm._collective_rpc = MagicMock()
    return llm


def _make_async_llm() -> AsyncLLM:
    llm = object.__new__(AsyncLLM)
    llm.shutdown = MagicMock()
    llm.args = SimpleNamespace(sleep_config=SleepConfig())
    llm._executor = SimpleNamespace(sleep_async=AsyncMock())
    llm.collective_rpc = AsyncMock()
    return llm


@pytest.mark.asyncio
async def test_async_release_defaults_to_all_usable_tags():
    llm = _make_async_llm()

    result = await llm.release()

    expected = [
        tag.value
        for tag in ExecutorMemoryType
        if tag
        not in (
            ExecutorMemoryType.INIT_KV_CACHE,
            ExecutorMemoryType.INIT_EXTRA_RESOURCES,
        )
    ]
    assert result is None
    llm._executor.sleep_async.assert_awaited_once_with(expected)
    llm.collective_rpc.assert_not_awaited()


@pytest.mark.asyncio
async def test_async_release_uses_explicit_sleep_with_normalized_tags():
    llm = _make_async_llm()
    await llm.release(["model", ExecutorMemoryType.KV_CACHE, "model"])
    llm._executor.sleep_async.assert_awaited_once_with(["model", "kv_cache"])
    llm.collective_rpc.assert_not_awaited()


@pytest.mark.asyncio
async def test_async_resume_defaults_to_currently_parked_tags():
    llm = _make_async_llm()
    reply = {"state": "parked", "parked_tags": ["model", "kv_cache"]}
    llm.collective_rpc.side_effect = [[reply, reply], None]

    result = await llm.resume()

    assert result is None
    assert llm.collective_rpc.await_args_list == [
        call("get_memory_status"),
        call("wakeup", args=(["kv_cache", "model"],)),
    ]


@pytest.mark.asyncio
async def test_async_resume_normalizes_explicit_tags_after_status_rpc():
    llm = _make_async_llm()
    reply = {"state": "parked", "parked_tags": ["model", "kv_cache"]}
    llm.collective_rpc.side_effect = [[reply, reply], None]

    result = await llm.resume(
        [
            "model",
            ExecutorMemoryType.KV_CACHE,
            "model",
        ]
    )

    assert result is None
    assert llm.collective_rpc.await_args_list == [
        call("get_memory_status"),
        call("wakeup", args=(["model", "kv_cache"],)),
    ]


@pytest.mark.asyncio
async def test_async_resume_is_noop_when_nothing_is_parked():
    llm = _make_async_llm()
    llm.collective_rpc.return_value = [{"state": "running", "parked_tags": []}]

    result = await llm.resume()

    assert result is None
    llm.collective_rpc.assert_awaited_once_with("get_memory_status")


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["parking", "waking", "failed"])
@pytest.mark.parametrize("parked_tags", [[], ["model"]])
@pytest.mark.parametrize("tags", [None, ["model"]])
async def test_async_resume_rejects_invalid_states(state, parked_tags, tags) -> None:
    llm = _make_async_llm()
    llm.collective_rpc.return_value = [{"state": state, "parked_tags": parked_tags}]

    with pytest.raises(
        RuntimeError, match=f"Cannot resume runtime memory while state is '{state}'"
    ):
        await llm.resume(tags)

    llm.collective_rpc.assert_awaited_once_with("get_memory_status")


@pytest.mark.asyncio
async def test_async_get_memory_status_reconciles_worker_replies():
    llm = _make_async_llm()
    llm.collective_rpc.return_value = [
        {"state": "parked", "parked_tags": ["model", "kv_cache"]},
        {"state": "parked", "parked_tags": ["kv_cache", "model"]},
    ]

    status = await llm.get_memory_status()

    assert status == RuntimeMemoryStatus(
        state="parked",
        parked_tags=[
            ExecutorMemoryType.KV_CACHE,
            ExecutorMemoryType.MODEL_ENGINE_MAIN,
        ],
    )
    llm.collective_rpc.assert_awaited_once_with("get_memory_status")


@pytest.mark.asyncio
async def test_async_get_memory_status_fails_on_worker_divergence():
    llm = _make_async_llm()
    llm.collective_rpc.return_value = [
        {"state": "parked", "parked_tags": ["model"]},
        {"state": "running", "parked_tags": []},
    ]

    with pytest.raises(RuntimeError, match="diverged across workers"):
        await llm.get_memory_status()

    llm.collective_rpc.assert_awaited_once_with("get_memory_status")


@pytest.mark.asyncio
async def test_async_get_memory_status_rejects_empty_replies():
    llm = _make_async_llm()
    llm.collective_rpc.return_value = []

    with pytest.raises(RuntimeError, match="No worker returned"):
        await llm.get_memory_status()

    llm.collective_rpc.assert_awaited_once_with("get_memory_status")


def test_release_defaults_to_all_usable_tags():
    llm = _make_llm()

    llm.release()

    expected = [
        tag.value
        for tag in ExecutorMemoryType
        if tag
        not in (
            ExecutorMemoryType.INIT_KV_CACHE,
            ExecutorMemoryType.INIT_EXTRA_RESOURCES,
        )
    ]
    llm._collective_rpc.assert_called_once_with("sleep", (expected,))


def test_release_normalizes_enum_strings_and_duplicates():
    llm = _make_llm()

    llm.release(
        [
            "model",
            ExecutorMemoryType.KV_CACHE,
            "model",
        ]
    )

    llm._collective_rpc.assert_called_once_with("sleep", (["model", "kv_cache"],))


def test_ray_release_uses_explicit_sleep_with_normalized_tags():
    llm = _make_llm()
    llm._orchestrator_type = "ray"
    assert llm.release(["model", ExecutorMemoryType.KV_CACHE, "model"]) is None
    llm._executor.sleep.assert_called_once_with(["model", "kv_cache"])
    llm._collective_rpc.assert_not_called()


def test_ray_release_rejects_encode_only():
    llm = _make_llm()
    llm._orchestrator_type = "ray"
    llm._encode_only = True
    with pytest.raises(RuntimeError, match="encode_only=True"):
        llm.release(["kv_cache"])
    llm._executor.sleep.assert_not_called()
    llm._collective_rpc.assert_not_called()


def test_ray_release_after_shutdown():
    llm = _make_llm()
    llm._orchestrator_type = "ray"
    llm._executor = None
    with pytest.raises(ValueError, match="active Ray executor"):
        llm.release(["kv_cache"])
    llm._collective_rpc.assert_not_called()


@pytest.mark.asyncio
async def test_async_release_after_shutdown():
    llm = _make_async_llm()
    llm._executor = None
    with pytest.raises(ValueError, match="active Ray executor"):
        await llm.release(["kv_cache"])
    llm.collective_rpc.assert_not_awaited()


@pytest.mark.parametrize(
    "tags, message",
    [
        ([], "must not be empty"),
        (["unknown"], "Invalid runtime memory tag"),
        ([ExecutorMemoryType.INIT_KV_CACHE], "initialization-only"),
        ([None], "Invalid runtime memory tag"),
    ],
)
def test_release_rejects_invalid_explicit_tags(tags, message):
    llm = _make_llm()

    with pytest.raises(ValueError, match=message):
        llm.release(tags)

    llm._collective_rpc.assert_not_called()


def test_resume_defaults_to_currently_parked_tags():
    llm = _make_llm()
    llm.get_memory_status = MagicMock(
        return_value=RuntimeMemoryStatus(
            state="parked",
            parked_tags=[
                ExecutorMemoryType.MODEL_ENGINE_MAIN,
                ExecutorMemoryType.KV_CACHE,
            ],
        )
    )

    llm.resume()

    llm._collective_rpc.assert_called_once_with("wakeup", (["kv_cache", "model"],))


def test_resume_normalizes_explicit_tags_after_status_rpc():
    llm = _make_llm()
    reply = {"state": "parked", "parked_tags": ["model", "kv_cache"]}
    llm._collective_rpc.side_effect = [[reply, reply], None]

    llm.resume(
        [
            "model",
            ExecutorMemoryType.KV_CACHE,
            "model",
        ]
    )

    assert llm._collective_rpc.call_args_list == [
        call("get_memory_status"),
        call("wakeup", (["model", "kv_cache"],)),
    ]


def test_resume_is_noop_when_nothing_is_parked():
    llm = _make_llm()
    llm.get_memory_status = MagicMock(
        return_value=RuntimeMemoryStatus(
            state="running",
            parked_tags=[],
        )
    )

    llm.resume()

    llm._collective_rpc.assert_not_called()


@pytest.mark.parametrize("state", ["parking", "waking", "failed"])
@pytest.mark.parametrize("parked_tags", [[], ["model"]])
@pytest.mark.parametrize("tags", [None, ["model"]])
def test_resume_rejects_invalid_states(state, parked_tags, tags) -> None:
    llm = _make_llm()
    llm._collective_rpc.return_value = [{"state": state, "parked_tags": parked_tags}]

    with pytest.raises(
        RuntimeError, match=f"Cannot resume runtime memory while state is '{state}'"
    ):
        llm.resume(tags)

    llm._collective_rpc.assert_called_once_with("get_memory_status")


def test_runtime_memory_status_sorts_parked_tags():
    status = RuntimeMemoryStatus(
        state="parked",
        parked_tags=[
            ExecutorMemoryType.MODEL_ENGINE_MAIN,
            ExecutorMemoryType.KV_CACHE,
        ],
    )

    assert status.parked_tags == [
        ExecutorMemoryType.KV_CACHE,
        ExecutorMemoryType.MODEL_ENGINE_MAIN,
    ]


def test_get_memory_status_reconciles_worker_replies():
    llm = _make_llm()
    reply = {"state": "parked", "parked_tags": ["model"]}
    llm._collective_rpc.return_value = [reply, reply]

    status = llm.get_memory_status()

    assert status == RuntimeMemoryStatus(
        state="parked",
        parked_tags=[ExecutorMemoryType.MODEL_ENGINE_MAIN],
    )


def test_get_memory_status_fails_on_worker_divergence():
    llm = _make_llm()
    llm._collective_rpc.return_value = [
        {"state": "parked", "parked_tags": ["model"]},
        {"state": "running", "parked_tags": []},
    ]

    with pytest.raises(RuntimeError, match="diverged across workers"):
        llm.get_memory_status()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("reason", ["checkpoint", "sleep_wakeup"])
async def test_memory_status_preserves_failure_reason(asynchronous: bool, reason: str) -> None:
    """Both public APIs preserve the workers' terminal failure category.

    Args:
        asynchronous: Select the asynchronous public API.
        reason: Native admission failure category.
    """
    reply = {"state": "failed", "parked_tags": [], "failure_reason": reason}
    if asynchronous:
        llm = _make_async_llm()
        llm.collective_rpc.return_value = [reply, reply]
        status = await llm.get_memory_status()
    else:
        llm = _make_llm()
        llm._collective_rpc.return_value = [reply, reply]
        status = llm.get_memory_status()
    assert status.state == "failed"
    assert status.failure_reason == reason


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_memory_status_rejects_divergent_failure_reasons(asynchronous: bool) -> None:
    """Identical FAILED states must not hide different worker failure categories.

    Args:
        asynchronous: Select the asynchronous public API.
    """
    replies = [
        {"state": "failed", "parked_tags": [], "failure_reason": reason}
        for reason in ("checkpoint", "sleep_wakeup")
    ]
    with pytest.raises(RuntimeError, match="diverged across workers"):
        if asynchronous:
            llm = _make_async_llm()
            llm.collective_rpc.return_value = replies
            await llm.get_memory_status()
        else:
            llm = _make_llm()
            llm._collective_rpc.return_value = replies
            llm.get_memory_status()


def test_runtime_memory_api_requires_sleep_config():
    llm = _make_llm()
    llm.args.sleep_config = None

    with pytest.raises(ValueError, match="not enabled"):
        llm.release()
    with pytest.raises(ValueError, match="not enabled"):
        llm.resume()
    with pytest.raises(ValueError, match="not enabled"):
        llm.get_memory_status()


def test_standby_private_probe_uses_submitted_generation(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue
    from tensorrt_llm.executor.base_worker import BaseWorker
    from tensorrt_llm.executor.standby import StandbyConflictError, StandbyInstance

    monkeypatch.setenv(
        "TRTLLM_STANDBY_PROBE", '{"prompt_token_ids":[1],"expected_token_ids":[2,3]}'
    )
    queue = ExecutorRequestQueue(SimpleNamespace(rank=0), 2, False, 0)
    group = queue.standby = StandbyInstance(queue, "standby")
    worker = SimpleNamespace(engine=SimpleNamespace(executor_request_queue=queue))
    llm = _make_llm()
    llm._collective_rpc.side_effect = lambda name, args: [BaseWorker.standby_control(worker, *args)]
    llm._prepare_sampling_params = lambda params: params

    def submit(request):
        assert request.prompt_token_ids == [1]
        with queue.enqueue_lock:
            group.admit(
                [
                    SimpleNamespace(
                        py_checkpoint_validation_token=request._checkpoint_validation_token
                    )
                ]
            )
        return SimpleNamespace(
            result=lambda timeout: None, outputs=[SimpleNamespace(token_ids=[2, 3])]
        )

    llm._executor.submit = MagicMock(side_effect=submit)
    command = {"expected_instance_id": group.instance_id, "group_revision": 1, "operation_id": "tx"}
    llm.standby_control("bind", {**command, "command_id": "bind"})
    with pytest.raises(StandbyConflictError):
        llm.standby_control("activate", {**command, "command_id": "early"})
    probe = llm.standby_control("probe", {**command, "command_id": "probe"})
    assert probe["probe_passed"] and not probe["admission_open"]
    assert not set(probe) & {"_probe_token", "_validation"}
    assert llm.standby_control("probe", {**command, "command_id": "probe"}) == probe
    llm._executor.submit.assert_called_once()


def test_legacy_memory_controls_report_standby_owner_conflict():
    from tensorrt_llm.executor.rpc.rpc_common import RPCError
    from tensorrt_llm.executor.standby import StandbyConflictError
    from tensorrt_llm.serve.openai_server import OpenAIServer

    conflict = StandbyConflictError("Standby owns the runtime memory control boundary.")
    for error in (conflict, RPCError(str(conflict), cause=conflict)):
        assert OpenAIServer._runtime_control_error_response(error).status_code == 409
