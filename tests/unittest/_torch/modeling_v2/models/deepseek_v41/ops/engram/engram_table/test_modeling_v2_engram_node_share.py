# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The node-shared Engram table, on CPU: which copy a process maps, and that mapping one cannot hang the load.

* The node-share key names the checkpoint file that holds the table, as stock's ``_engram_table_share_key``:
  rewriting that file at the same path changes the key, so a process never maps a table another process built from
  different contents.
* ``NodeShare`` (the engine's ``modules/engram/_node_share.py``, which the targets' table joins through) over real
  abstract ``SOCK_SEQPACKET`` sockets: a joiner of an owner that listens but never publishes gives up with
  ``TimeoutError`` once the owner has been silent for ``_OWNER_TIMEOUT_S`` (the table then loads a private copy)
  instead of blocking the weight load. This is the one representative of the table's host-memory and node-share
  corner cases.
"""

import json
import os
import sys
import threading
import uuid

import pytest

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.engram.engram_table.table import (
    ShardedFp8MultiHeadEmbedding,
    table_share_key,
)
from tensorrt_llm._torch.modules.engram import _node_share as node_share
from tensorrt_llm._torch.modules.engram._node_share import NodeShare

pytestmark = pytest.mark.cpu_only

# Every joiner call must return or raise within this; a hang fails the test instead of blocking the suite.
_BOUND_S = 10.0


@pytest.fixture
def short_owner_timeout(monkeypatch):
    """An owner silent for 0.5 s is given up on (stock: 30 min), checked every 0.1 s."""
    monkeypatch.setattr(node_share, "_OWNER_TIMEOUT_S", 0.5)
    monkeypatch.setattr(node_share, "_WAIT_LOG_INTERVAL_S", 0.1)


def _name() -> str:
    return f"trtllm-test-engram-node-share-{os.getpid()}-{uuid.uuid4().hex}"


def _bounded(call):
    """Run ``call`` on a daemon thread; return ``("returned", value)`` or ``("raised", error)``, or fail the test
    if it is still blocked after ``_BOUND_S``."""
    result = {}

    def run():
        try:
            result["returned"] = call()
        except BaseException as error:  # noqa: BLE001 - reported to the test
            result["raised"] = error

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(_BOUND_S)
    assert not thread.is_alive(), f"joiner still blocked after {_BOUND_S} s"
    ((kind, value),) = result.items()
    return kind, value


def test_owner_that_never_publishes_times_out(short_owner_timeout):
    # the targets' table elects and waits on the engine's NodeShare (no family copy)
    impl = sys.modules[ShardedFp8MultiHeadEmbedding._load_node_shared.__module__]
    assert impl.NodeShare is NodeShare
    name = _name()
    owner = NodeShare(name)
    assert owner.join(0.0) is None  # claimed: listening, not yet serving
    joiner = NodeShare(name)
    try:
        kind, value = _bounded(lambda: joiner.join(0.0))
        assert kind == "raised" and isinstance(value, TimeoutError), (kind, value)
        assert "publish" in str(value)
    finally:
        joiner.close()
        owner.close()


def _checkpoint(root, layer=3, shard="model-00002-of-00048.safetensors", content=b"rows-v1"):
    weight_map = {f"layers.{layer}.engram.embed.weight": shard}
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (root / shard).write_bytes(content)
    return root / shard


def test_rewriting_the_checkpoint_at_the_same_path_changes_the_key(tmp_path):
    path = _checkpoint(tmp_path)
    before = table_share_key(str(tmp_path), 3)
    # A new file under the old name (a re-download or re-export): new inode, size and mtime.
    replacement = tmp_path / "replacement.tmp"
    replacement.write_bytes(b"rows-v2, longer")
    stat = path.stat()
    os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    os.replace(replacement, path)
    after = table_share_key(str(tmp_path), 3)
    assert before is not None and after is not None and before != after
