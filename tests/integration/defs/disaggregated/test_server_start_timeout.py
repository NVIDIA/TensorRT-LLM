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
"""GPU-free unit tests for disaggregated startup helpers.

pytest -sv disaggregated/test_server_start_timeout.py
"""

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import disagg_test_utils
import pytest
from defs.local_venv import PythonVenvRunnerImpl
from disagg_test_utils import (
    ProcessWrapper,
    _start_etcd,
    resolve_server_start_timeout,
    terminate,
    wait_for_disagg_server_ready,
)


def _config(ctx_pp: int, gen_pp: int) -> dict:
    return {
        "context_servers": {"pipeline_parallel_size": ctx_pp},
        "generation_servers": {"pipeline_parallel_size": gen_pp},
    }


def test_resolve_server_start_timeout():
    """900s default across GPUs; an explicit value wins.

    Budgets are written out as numbers so that a change to the default fails here.
    """
    top_level_pp2 = {"pipeline_parallel_size": 2, "context_servers": {}, "generation_servers": {}}
    # (case, config, explicit budget, SM version, expected budget)
    cases = [
        ("ctx PP2 on SM100", _config(2, 1), None, 100, 900),
        ("gen PP2 on SM103", _config(1, 2), None, 103, 900),
        ("PP4 on SM107", _config(4, 4), None, 107, 900),
        ("PP4 on SM90", _config(4, 4), None, 90, 900),
        ("no PP on SM100", _config(1, 1), None, 100, 900),
        ("no PP on SM90", _config(1, 1), None, 90, 900),
        ("no server sections", {}, None, 100, 900),
        ("top-level PP inherited", top_level_pp2, None, 100, 900),
        ("explicit below default", _config(4, 4), 600, 100, 600),
        ("explicit above default", _config(1, 1), 1200, 100, 1200),
    ]
    failures = [
        f"{case}: got {actual}s, expected {expected}s"
        for case, config, explicit, sm_version, expected in cases
        if (actual := resolve_server_start_timeout(config, explicit, sm_version)) != expected
    ]
    assert not failures, "\n".join(failures)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "sm_version,expected_timeout,expected_gen_backend",
    [
        pytest.param(90, 300, None, id="pre_family"),
        pytest.param(
            100,
            1200,
            "cute_dsl_mla,fallback",
            id="explicit_backend",
        ),
        pytest.param(101, 300, None, id="other_family_member"),
        pytest.param(107, 2400, None, id="default_dense_mla"),
    ],
)
def test_fp8_nixl_start_timeout_preserves_backend(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sm_version: int,
    expected_timeout: int,
    expected_gen_backend: str | None,
) -> None:
    """Select the dense MLA budget without changing the worker backend override."""
    import test_disaggregated

    model_root = tmp_path / "weights"
    model_root.mkdir()
    runner = PythonVenvRunnerImpl(
        pip_opts="",
        venv_dir="",
        venv_bin="python3",
        workspace=str(tmp_path / "workspace"),
    )
    launch = MagicMock()
    monkeypatch.setattr(test_disaggregated, "get_sm_version", lambda: sm_version)
    monkeypatch.setattr(test_disaggregated, "run_disaggregated_test", launch)

    test_disaggregated.test_disaggregated_deepseek_v3_lite_fp8_nixl(
        disaggregated_test_root=str(tmp_path),
        disaggregated_example_root=str(tmp_path),
        llm_venv=runner,
        deepseek_v3_model_root=str(model_root),
    )

    assert launch.call_args.kwargs["server_start_timeout"] == expected_timeout
    gen_env = launch.call_args.kwargs["gen_env"] or {}
    assert gen_env.get("TLLM_FMHA_LIBS") == expected_gen_backend


def _healthy_session(peer_url: str) -> MagicMock:
    session = MagicMock()
    session.__enter__.return_value = session
    session.get.return_value.status_code = 200
    session.post.return_value.status_code = 200
    session.post.return_value.json.return_value = {"members": [{"peerURLs": [peer_url]}]}
    return session


def test_start_etcd_rejects_foreign_health_endpoint(monkeypatch) -> None:
    """A healthy foreign member must not complete this attempt's readiness check."""
    foreign_session = _healthy_session("http://127.0.0.1:2380")
    owned_session = _healthy_session("http://127.0.0.1:103")
    sessions = iter([foreign_session, owned_session])
    first_process = MagicMock()
    # Without peer validation, the second poll accepts the foreign member.
    first_process.poll.side_effect = [None, None, 1]
    first_process.returncode = 1
    owned_process = MagicMock()
    owned_process.poll.return_value = None
    owned_process.returncode = None
    stop = MagicMock()

    monkeypatch.setattr(disagg_test_utils.requests, "Session", lambda: next(sessions))
    monkeypatch.setattr(
        disagg_test_utils.subprocess, "Popen", MagicMock(side_effect=[first_process, owned_process])
    )
    monkeypatch.setattr(
        disagg_test_utils, "get_free_port", MagicMock(side_effect=[100, 101, 102, 103])
    )
    monkeypatch.setattr(disagg_test_utils, "_stop_etcd", stop)

    process, uri, _ = _start_etcd("/unused")

    assert process is owned_process
    assert uri == "etcd://127.0.0.1:102"
    stop.assert_called_once()
    assert stop.call_args.args[0] is first_process
    assert foreign_session.post.call_count == 2
    owned_session.post.assert_called_once()


def test_wait_for_disagg_server_ready_fails_fast_on_exited_process(monkeypatch) -> None:
    """wait_for_disagg_server_ready raises immediately when a worker crashes."""

    async def _unexpected_poll(*_args, **_kwargs):
        pytest.fail("status check should not be polled after a worker exited")

    monkeypatch.setattr(disagg_test_utils, "_wait_for_disagg_server_status", _unexpected_poll)
    exited = MagicMock()
    exited.pid = 4242
    exited.poll.return_value = 1
    exited.returncode = 1
    with pytest.raises(RuntimeError, match="exited early with code 1"):
        asyncio.run(
            wait_for_disagg_server_ready(port=1, timeout=900, processes=[ProcessWrapper(exited)])
        )


def test_terminate_kills_process_group(monkeypatch) -> None:
    """terminate() kills and waits on the leader before session-tree cleanup."""
    events: list[tuple] = []
    proc = MagicMock()
    proc.pid = 4242
    proc.kill.side_effect = lambda: events.append(("kill",))
    proc.wait.side_effect = lambda timeout=None: events.append(("wait", timeout))
    log_file = MagicMock()
    log_file.close.side_effect = lambda: events.append(("close",))

    def _cleanup(process, has_session=False):
        events.append(("cleanup", process, has_session))

    monkeypatch.setattr(disagg_test_utils, "cleanup_process_tree", _cleanup)
    wrapper = ProcessWrapper(proc, log_file=log_file)

    terminate(wrapper)

    assert wrapper.process is None
    assert wrapper.log_file is None
    assert events == [
        ("kill",),
        ("wait", 10),
        ("cleanup", proc, True),
        ("close",),
    ]
