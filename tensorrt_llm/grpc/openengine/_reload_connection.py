# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish existing worker IPC access for an owner-local benchmark driver."""

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol


class _IPCExecutor(Protocol):
    rpc_addr: str
    hmac_key: bytes


class _LLMOwner(Protocol):
    _executor: _IPCExecutor


@contextmanager
def publish_reload_connection(llm: _LLMOwner, directory: Path) -> Iterator[Path]:
    """Own a fresh private directory for the lifetime of an opted-in engine."""
    executor = llm._executor
    address, key = getattr(executor, "rpc_addr", None), getattr(executor, "hmac_key", None)
    if not isinstance(address, str) or not address.startswith("ipc:///"):
        raise ValueError("OpenEngine reload experiments require a local IPC executor")
    if not isinstance(key, bytes) or len(key) != 32:
        raise ValueError("OpenEngine reload experiments require authenticated worker IPC")
    if not directory.is_absolute():
        raise ValueError("OpenEngine reload connection directory must be absolute")
    directory.mkdir(mode=0o700)
    path = directory / "connection.json"
    tmp_path = directory / ".connection.json.tmp"
    try:
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as stream:
            json.dump({"address": address, "hmac_key_hex": key.hex()}, stream)
        os.replace(tmp_path, path)
        yield path
    finally:
        tmp_path.unlink(missing_ok=True)
        path.unlink(missing_ok=True)
        try:
            directory.rmdir()
        except OSError:
            pass
