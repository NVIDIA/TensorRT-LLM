# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Praxis-1 on trtllm-serve: one policy call per request through the video routes."""

import hashlib
import os
import signal
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
import requests
import torch
from safetensors.torch import load as load_safetensors

from defs.common import get_free_port_in_ci
from defs.visual_gen.modeling_v2.praxis.praxis1.praxis1_cases import (
    FIRST_CALL_ROWS,
    MIN_DEVICE_MEMORY_MIB,
    PROMPT,
    RIGS,
    Rig,
    check_chunk,
    check_video,
    observation,
    requires_praxis_gpu,
    write_serve_config,
)

SERVER_START_TIMEOUT_S = 900
REQUEST_TIMEOUT_S = 300
JOB_TIMEOUT_S = 300


@contextmanager
def _server(llm_root: str, rig: Rig, tmp_path: Path) -> Iterator[str]:
    """Serve ``rig``'s checkpoint with the example config; yields the server URL."""
    config = write_serve_config(llm_root, tmp_path / "praxis.yml")
    port = get_free_port_in_ci()
    url = f"http://127.0.0.1:{port}"
    log_path = tmp_path / "server.log"
    env = dict(
        os.environ,
        TLLM_LOG_LEVEL="INFO",
        PYTHONUNBUFFERED="1",
        TRTLLM_MEDIA_STORAGE_PATH=str(tmp_path / "media"),
    )
    with log_path.open("w") as log:
        process = subprocess.Popen(
            ["trtllm-serve", rig.path, "--host", "127.0.0.1", "--port", str(port)]
            + ["--visual_gen_args", str(config)],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            begin = time.monotonic()
            while time.monotonic() - begin < SERVER_START_TIMEOUT_S:
                assert process.poll() is None, log_path.read_text()[-20000:]
                try:
                    if requests.get(f"{url}/health", timeout=5).status_code == 200:
                        break
                # Not listening yet, or listening but not answering within the probe's timeout.
                except (requests.ConnectionError, requests.exceptions.ReadTimeout):
                    pass
                time.sleep(1)
            else:
                pytest.fail(f"trtllm-serve did not become ready:\n{log_path.read_text()[-20000:]}")
            print(f"trtllm-serve ready in {time.monotonic() - begin:.0f} s")
            yield url
        finally:
            process.terminate()
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=60)


def _body(rig: Rig, *, seed: int, **extra_params) -> dict:
    """A call on the first synthetic frame, its observation as the nested lists JSON carries."""
    obs = observation(rig, count=1, start=0)
    return {
        "prompt": PROMPT,
        "seed": seed,
        "extra_params": {
            "images": {key: frames.tolist() for key, frames in obs["images"].items()},
            "state": obs["state"].tolist(),
            **extra_params,
        },
    }


def _payload(response: requests.Response) -> dict[str, torch.Tensor]:
    """The tensors of a call's response: no format named, so a safetensors payload."""
    assert response.status_code == 200, response.text
    assert response.headers["content-disposition"].endswith('.safetensors"')
    return load_safetensors(response.content)


def _call(url: str, body: dict) -> dict[str, torch.Tensor]:
    begin = time.perf_counter()
    response = requests.post(f"{url}/v1/videos/sync", json=body, timeout=REQUEST_TIMEOUT_S)
    elapsed_ms = 1e3 * (time.perf_counter() - begin)
    payload = _payload(response)
    print(f"seed {body['seed']} call: {sorted(payload)} in {elapsed_ms:.0f} ms")
    return payload


def _queued_call(url: str, body: dict) -> dict[str, torch.Tensor]:
    """The same call as a job: ``POST /v1/videos``, then its content once it completes."""
    response = requests.post(f"{url}/v1/videos", json=body, timeout=REQUEST_TIMEOUT_S)
    assert response.status_code == 202, response.text
    video_id = response.json()["id"]
    deadline = time.monotonic() + JOB_TIMEOUT_S
    while time.monotonic() < deadline:
        job = requests.get(f"{url}/v1/videos/{video_id}", timeout=30).json()
        if job["status"] in ("completed", "failed"):
            break
        time.sleep(0.2)
    assert job["status"] == "completed", job
    return _payload(requests.get(f"{url}/v1/videos/{video_id}/content", timeout=60))


@requires_praxis_gpu
@pytest.mark.skip_less_device_memory(MIN_DEVICE_MEMORY_MIB)
def test_videos_sync(llm_root: str, tmp_path: Path) -> None:
    """DROID on trtllm-serve: calls, a replay with the predicted video, a job and client errors."""
    rig = RIGS["droid"]
    state = observation(rig, count=1, start=0)["state"]
    with _server(llm_root, rig, tmp_path) as url:
        # A request is the first call of an episode of its own: one frame per camera in, a
        # first chunk out, and nothing else in the payload.
        first = _call(url, _body(rig, seed=0))
        assert set(first) == {"action"}
        action = first["action"][None]
        check_chunk(action, rig=rig, rows=FIRST_CALL_ROWS, state=state)
        digest = hashlib.sha256(action.numpy().tobytes()).hexdigest()[:16]
        print(f"droid seed 0 actions sha256 {digest}")

        # The same seed and observation replay the same actions; asking for the predicted video
        # adds it to the payload without changing them.
        replay = _call(url, _body(rig, seed=0, return_video=True))
        torch.testing.assert_close(replay["action"], first["action"], rtol=0, atol=0)
        check_video(
            replay["video"][None], replay["frame_rate"].item(), rig=rig, rows=FIRST_CALL_ROWS
        )

        # A job returns the same payload.
        queued = _queued_call(url, _body(rig, seed=0))
        torch.testing.assert_close(queued["action"], first["action"], rtol=0, atol=0)

        # Client errors: an observation the declaration refuses, and a video container,
        # which cannot carry action rows.
        bad_state = _body(rig, seed=0)
        bad_state["extra_params"]["state"] = [[0.0] * (rig.state_dim - 1)]
        response = requests.post(f"{url}/v1/videos/sync", json=bad_state, timeout=60)
        assert response.status_code == 400, response.text
        assert "state rows" in response.json()["message"]
        response = requests.post(
            f"{url}/v1/videos/sync", json={**_body(rig, seed=0), "format": "mp4"}, timeout=60
        )
        assert response.status_code == 400, response.text
        assert "images" in response.json()["message"]
