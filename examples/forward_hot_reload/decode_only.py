# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reload one decode group behind an exclusive disaggregated benchmark driver.

Requires the experimental RPCs from NVIDIA/TensorRT-LLM#23351. The driver
must own admission for *both* groups, including late decode submissions and
KV transfers. Use one coordinator, bounded RPCs and a fresh prefix-cache
namespace for each round. On error tear down the job; never retry in place.

With ExperimentIngress from pd_client and a decode endpoint:

    with ingress.request():
        run_complete_request()
    reload_decode(decode_endpoint, ingress, world_size=4, source=candidate_bytes)
    with ingress.request():
        run_complete_request()
    reload_decode(decode_endpoint, ingress, world_size=4)  # restore

No prefill RPC or adapter is required. Use only reviewed candidates that
preserve KV layout, model semantics and the transfer protocol.
"""

import hashlib
import logging
import uuid
from collections.abc import Callable


def reload_decode(endpoint: Callable, ingress, *, world_size: int,
                  source: bytes | None = None) -> str:
    """Install exact source bytes or restore the decode baseline."""
    if type(world_size) is not int or world_size < 1:
        raise ValueError("Expected a positive decode group size")
    if source is not None and (not isinstance(source, bytes) or not source):
        raise ValueError("Expected nonempty candidate bytes or None")

    tx = uuid.uuid4().hex
    version = "baseline" if source is None else hashlib.sha256(source).hexdigest()

    def step(action, state, **kwargs):
        reply = endpoint("forward_hot_reload_" + action, **kwargs)
        if reply.get("transaction_id") != tx or reply.get("state") != state:
            raise RuntimeError(f"Invalid decode {action} acknowledgement")
        if action != "hold" and reply.get("active_version") != version:
            raise RuntimeError(f"Unexpected decode version after {action}")
        return reply

    ingress.quiesce()
    try:
        step("hold", "HELD", operation_id=tx)
        args = dict(operation_id="install-" + tx, transaction_id=tx)
        if source is None:
            reply = step("restore", "HELD", **args)
        else:
            reply = step("install", "HELD", source=source, sha256=version, **args)
        ranks = reply.get("ranks") or []
        if len(ranks) != world_size or any(
                rank.get("state") != "READY" or rank.get("active_version") != version
                for rank in ranks):
            raise RuntimeError("Incomplete decode rank consensus")
        step("release", "READY", transaction_id=tx, expected_version=version)
    except BaseException:
        # A timeout does not prove that the hold failed. Never fence another
        # transaction, and keep end-to-end admission closed even if fencing fails.
        try:
            endpoint("forward_hot_reload_fence",
                     expected_transaction_id=tx,
                     reason="Decode-only reload failed")
        except Exception:
            logging.exception("Could not confirm decode fence for %s", tx)
        raise
    ingress.resume()
    return version
