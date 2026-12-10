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
"""Publish a standalone donation of host memory for remote KV cache levels."""

import argparse
import fcntl
import os
import re
import signal
import socket
import threading
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from tensorrt_llm._torch.pyexecutor.kv_cache.remote_donor import (
    TRANSPORTS,
    ensure_rendezvous_directory,
    resolve_rendezvous_directory,
    scan_donors,
    start_donation,
)
from tensorrt_llm.llmapi.llm_args import RemoteCacheConfig


@contextmanager
def _donor_slot(directory: Path, slot: str) -> Iterator[str]:
    """Fence duplicate starts and withdraw a dead predecessor before reusing its slot."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", slot):
        raise ValueError("slot must be 1 to 128 letters, digits, hyphens or underscores")
    ensure_rendezvous_directory(str(directory))
    path = directory / f"standalone.{slot}.lock"
    flags = os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW
    with os.fdopen(os.open(path, flags, 0o600), "r+") as record:
        try:
            fcntl.flock(record, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"donor slot {slot!r} in {directory} is already running") from error

        # Claims and transfer descriptors refer to one incarnation for their entire lifetime.
        # Withdraw its ready marker first. Claim files belong to the clients that opened them.
        previous = record.read(33)
        if re.fullmatch("[0-9a-f]{32}", previous):
            for suffix in ("ready", "meta", "desc", "fabric", "failed"):
                (directory / f"donor.standalone-{previous}.{suffix}").unlink(missing_ok=True)
        epoch = uuid.uuid4().hex
        record.seek(0)
        record.write(epoch)
        record.truncate()
        record.flush()
        os.fsync(record.fileno())
        yield f"standalone-{epoch}"


def _serve(
    config: RemoteCacheConfig, device: int, numa_node: int | None, slot: str, stop: threading.Event
) -> None:
    directory = resolve_rendezvous_directory(config.directory)
    with _donor_slot(Path(directory), slot) as name:
        if stop.is_set():
            return
        donor = start_donation(config, device, numa_node=numa_node, name=name, require_full=True)
        error = None
        try:
            donor.wait_started()
            published, failed = scan_donors(directory)
            for failure in failed:
                if failure["name"] == name:
                    raise RuntimeError(f"donor {name} failed: {failure['error']}")
            offered = next(
                (entry["offered_bytes"] for entry in published if entry["name"] == name), 0
            )
            if offered != donor.required_bytes or offered == 0:
                error = RuntimeError(
                    f"donor {name} published {offered} of {donor.required_bytes} required bytes"
                )
                raise error
            if not stop.is_set():
                print(f"READY {name} {config.transport.kind} {offered}", flush=True)
                stop.wait()
        finally:
            donor.close(error)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, help="private shared rendezvous directory")
    parser.add_argument(
        "--bytes", required=True, type=int, help="host bytes to donate in whole GiB chunks"
    )
    parser.add_argument("--transport", choices=TRANSPORTS, default="nixl")
    parser.add_argument("--device", type=int, default=0, help="local CUDA device ordinal")
    parser.add_argument(
        "--numa-node", type=int, help="host NUMA node (default: GPU-local placement)"
    )
    parser.add_argument(
        "--slot",
        help="stable donor identity in this directory (default: hostname and local device)",
    )
    parser.add_argument("--ucx-devices", help="NIXL UCX devices, e.g. mlx5_0:1")
    parser.add_argument(
        "--donor-reserve-size", type=int, help="fabric memory reserve in bytes per NUMA node"
    )
    args = parser.parse_args(argv)
    if args.device < 0 or (args.numa_node is not None and args.numa_node < 0):
        parser.error("--device and --numa-node must be nonnegative")
    transport = {"kind": args.transport}
    if args.ucx_devices is not None:
        transport["ucx_devices"] = args.ucx_devices
    if args.donor_reserve_size is not None:
        transport["donor_reserve_size"] = args.donor_reserve_size
    config = RemoteCacheConfig.model_validate(
        {
            "directory": args.dir,
            "transport": transport,
            "donor": {"size": args.bytes},
        }
    )
    slot = args.slot or f"{socket.gethostname().split('.')[0]}-{args.device}"
    stop = threading.Event()
    signals = (signal.SIGINT, signal.SIGTERM)
    previous = {sig: signal.signal(sig, lambda *_: stop.set()) for sig in signals}
    try:
        _serve(config, args.device, args.numa_node, slot, stop)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    main()
