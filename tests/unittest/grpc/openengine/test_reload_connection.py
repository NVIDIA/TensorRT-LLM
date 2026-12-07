# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The reload connection file is private, local-IPC only, and removed at shutdown."""

import importlib.util
import json
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.cpu_only

MODULE = Path(__file__).resolve().parents[4] / "tensorrt_llm/grpc/openengine/_reload_connection.py"


def test_connection_is_private_local_and_removed_at_shutdown(tmp_path):
    spec = importlib.util.spec_from_file_location("reload_connection", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def llm(address):
        return SimpleNamespace(_executor=SimpleNamespace(rpc_addr=address, hmac_key=b"x" * 32))

    directory = tmp_path / "prefill"
    with module.publish_reload_connection(llm("ipc:///tmp/experiment"), directory) as path:
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert json.loads(path.read_text()) == {
            "address": "ipc:///tmp/experiment",
            "hmac_key_hex": (b"x" * 32).hex(),
        }
        with pytest.raises(FileExistsError):  # never reuses an existing directory
            with module.publish_reload_connection(llm("ipc:///tmp/experiment"), directory):
                pass
    assert not directory.exists()
    with pytest.raises(ValueError, match="local IPC"):
        with module.publish_reload_connection(llm("tcp://127.0.0.1:3000"), directory):
            pass
    assert not list(tmp_path.iterdir())
