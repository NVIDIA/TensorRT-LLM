# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Submit trusted forward candidates to an existing experimental GPU worker RPC."""

import argparse
import hashlib
import json
import os
import uuid
from pathlib import Path


def export_connection(llm, path: str | Path) -> None:
    """Export an MPI/IPC LLM executor connection for a local experiment agent.

    Call in the persistent driver process after LLM construction. The file grants
    authenticated worker access and is created exclusively with mode 0600.
    The driver and its LLM must remain alive while the agent uses the connection.
    """
    executor = llm._executor
    connection = {"address": executor.rpc_addr, "hmac_key_hex": executor.hmac_key.hex()}
    target = Path(path)
    tmp = target.parent / f".fhr-{os.getpid()}-{uuid.uuid4().hex}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(connection, stream)
        # Publish atomically without replacing an existing descriptor.
        os.link(tmp, target)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def build_command(
    action: str, candidate: str | Path | None, operation_id: str | None
) -> tuple[str, dict]:
    """Read candidate bytes once and build the worker RPC request."""
    if action == "status":
        return "forward_hot_reload_status", {}
    operation_id = operation_id or uuid.uuid4().hex
    if action == "restore":
        return "forward_hot_reload_restore", {"operation_id": operation_id}
    if action != "install" or candidate is None:
        raise ValueError("install requires a candidate file")
    source = Path(candidate).read_bytes()
    return "forward_hot_reload_install", {
        "source": source,
        "sha256": hashlib.sha256(source).hexdigest(),
        "operation_id": operation_id,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["install", "restore", "status"])
    parser.add_argument("--connection", required=True, type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--operation-id", help="reuse to query/retry the same logical operation")
    parser.add_argument("--timeout", type=float, default=900.0)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.action == "install" and args.candidate is None:
        parser.error("install requires --candidate")
    if args.action != "install" and args.candidate is not None:
        parser.error(f"{args.action} does not accept --candidate")
    if args.action == "status" and args.operation_id is not None:
        parser.error("status does not accept --operation-id")
    method, kwargs = build_command(args.action, args.candidate, args.operation_id)
    connection = json.loads(args.connection.read_text())

    from tensorrt_llm.executor.rpc import RPCClient

    client = RPCClient(
        connection["address"],
        hmac_key=bytes.fromhex(connection["hmac_key_hex"]),
        timeout=args.timeout,
    )
    try:
        result = getattr(client, method)(**kwargs).remote()
        print(json.dumps(result, indent=2))
    finally:
        client.close()


if __name__ == "__main__":
    main()
