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
"""CPU-only ABI check of the GPU lend bridge against the installed Mooncake store client.

Starts a local Mooncake master, sets up a TCP store client and calls every bridge
entry point through the client's real PyClient capsule: the endpoint query must
return the client's endpoint, an RDMA mount on the TCP-only client must be
rejected before any registration, an invalid capsule must be rejected, and
retiring an unknown segment must fail in the native client. No GPU is used.

Usage:
  python3 check_bridge.py --store-path      print the Mooncake store library path, without loading it
  python3 check_bridge.py <bridge.so>       the full check
"""

import ctypes
import importlib.machinery
import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
from typing import Optional

ENTRY_POINTS = ("gpu_lend_mount", "gpu_lend_retire", "gpu_lend_released", "gpu_lend_endpoint")


def store_library() -> Optional[str]:
    """Path of the extension that defines MooncakeDistributedStore, found without importing it."""
    spec = importlib.util.find_spec("mooncake")
    for directory in (spec.submodule_search_locations or []) if spec else []:
        for stem in ("_store", "store"):
            for suffix in importlib.machinery.EXTENSION_SUFFIXES:
                path = os.path.join(directory, stem + suffix)
                if os.path.isfile(path):
                    return os.path.realpath(path)
    return None


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def check(library: str) -> None:
    from mooncake.store import MooncakeDistributedStore

    from tensorrt_llm._torch.pyexecutor.store_hbm_lend import load_bridge

    ports = set()
    while len(ports) < 3:
        ports.add(free_port())
    master_port, metrics_port, client_port = sorted(ports)
    master = subprocess.Popen(  # nosec B603 - fixed argument list
        [
            sys.executable,
            "-m",
            "mooncake.cli",
            f"--port={master_port}",
            f"--metrics_port={metrics_port}",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    store = None
    try:
        deadline = time.monotonic() + 30
        while True:
            if master.poll() is not None:
                raise RuntimeError("mooncake master exited")
            try:
                with socket.create_connection(("127.0.0.1", master_port), timeout=1):
                    break
            except OSError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.1)
        # Discovery could install RDMA on a tcp client, and the negative mount
        # below must never reach a registration.
        os.environ["MC_MS_AUTO_DISC"] = "0"
        store = MooncakeDistributedStore()
        status = store.setup(
            f"127.0.0.1:{client_port}", "P2PHANDSHAKE", 0, 0, "tcp", "", f"127.0.0.1:{master_port}"
        )
        if status:
            raise RuntimeError(f"TCP store client setup failed: {status}")
        capsule = store._get_pyclient_capsule()
        bridge = load_bridge(library, store)
        for name in ENTRY_POINTS:
            getattr(bridge, name)
        endpoint = ctypes.create_string_buffer(1024)
        error = ctypes.create_string_buffer(4096)
        status = bridge.gpu_lend_endpoint(capsule, endpoint, len(endpoint), error, len(error))
        if status or not endpoint.value:
            raise RuntimeError(f"endpoint query failed: {status} {error.value!r}")
        high, low = ctypes.c_uint64(), ctypes.c_uint64()
        status = bridge.gpu_lend_mount(
            capsule, 1, 4096, b"rdma", ctypes.byref(high), ctypes.byref(low), error, len(error)
        )
        if status != -1 or b"Requested transport is not installed" not in error.value:
            raise RuntimeError(f"RDMA mount on a TCP client was not rejected: {status}")
        status = bridge.gpu_lend_mount(
            None, 1, 4096, b"rdma", ctypes.byref(high), ctypes.byref(low), error, len(error)
        )
        if status != -1 or b"typed Mooncake PyClient capsule" not in error.value:
            raise RuntimeError(f"an invalid capsule was not rejected: {status}")
        status = bridge.gpu_lend_retire(capsule, 0, 0, 0, error, len(error))
        if status != -2:
            raise RuntimeError(f"retiring an unknown segment did not fail natively: {status}")
        status = bridge.gpu_lend_released(0, 0)
        if status != 0:
            raise RuntimeError(f"an unknown segment was reported released: {status}")
        status = store.close()
        store = None
        if status:
            raise RuntimeError(f"store client close failed: {status}")
        print(
            json.dumps(
                {"result": "GPU_LEND_BRIDGE_CHECK_PASS", "endpoint": endpoint.value.decode()}
            )
        )
    finally:
        if store is not None:
            store.close()
        master.terminate()
        try:
            master.wait(timeout=10)
        except subprocess.TimeoutExpired:
            master.kill()
            master.wait(timeout=10)


def main() -> None:
    args = sys.argv[1:]
    if args == ["--store-path"]:
        path = store_library()
        if not path:
            sys.exit("check_bridge: the Mooncake store library is not installed")
        print(path)
        return
    if len(args) != 1:
        sys.exit(__doc__)
    check(args[0])


if __name__ == "__main__":
    main()
