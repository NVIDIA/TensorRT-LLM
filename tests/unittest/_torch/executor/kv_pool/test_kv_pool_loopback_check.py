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
"""The mover side of kv_pool_loopback_check.py on the CPU: the real kv_pool arena (over the fake cuMem driver), the
real mover.make_gen_source and NixlPullSource, and a stand-in NIXL whose READ copies the bytes, from a "GPU pool" in
host memory with the generation side's AgentDesc. Every byte is checked; one flipped byte fails the check. Also the
transport parsing of UCX's protocol tables and the size plan."""

import ctypes
import os
import struct
from types import SimpleNamespace

import kv_pool_loopback_check as lbc
import pytest
from dataplane_fakes import FakeCuMemDriver

pytestmark = pytest.mark.cpu_only

POOL_DIR = os.path.join(
    os.path.dirname(lbc.__file__), *[".."] * 5, "tensorrt_llm", "_torch", "pyexecutor", "kv_pool"
)


class CopyAgent:
    """NIXL Python's nixl_agent as NixlPullSource calls it, whose READ copies the bytes (`flip`: one byte of the last
    request comes out wrong)."""

    def __init__(self, name, config, flip=False):
        self.name, self.config, self.flip = name, config, flip
        self.registered = []

    def register_memory(self, descs, mem):
        self.registered.append((mem, list(descs)))

    def add_remote_agent(self, blob):
        return blob.decode()

    def make_connection(self, name):
        pass

    def remove_remote_agent(self, name):
        pass

    def get_xfer_descs(self, descs, mem):
        return (mem, list(descs))

    def initialize_xfer(self, op, local, remote, name):
        assert op == "READ" and local[0] == "DRAM" and remote[0] == "VRAM"
        return SimpleNamespace(local=local[1], remote=remote[1])

    def transfer(self, handle):
        for (la, ln, _), (ra, rn, _) in zip(handle.local, handle.remote):
            assert ln == rn
            ctypes.memmove(la, ra, ln)
        if self.flip:
            ctypes.c_ubyte.from_address(handle.local[-1][0] + 5).value ^= 0xFF
        return "DONE"

    def check_xfer_state(self, handle):
        return "DONE"

    def release_xfer_handle(self, handle):
        pass


def read(flip=False):
    steps = lbc.plan([4 << 20, 8 << 20])
    need = sum(n for _, n in steps) * lbc.PAGE
    gpu = lbc.pattern(0, need // 8)  # the generation side's pool, in host memory here
    base = int(gpu.ctypes.data)
    blob = b"gen-agent"
    desc = (
        struct.pack("<Q", len(blob))
        + blob
        + struct.pack("<Q", 1)
        + struct.pack("<QQQ", base, need, 2 << 20)
    )
    source = {
        "kind": "nixl",
        "name": "gen",
        "desc": desc.hex(),
        "spans": [[base, need, 0]],
        "regions": {str(lbc.FA_GROUP): [[base, lbc.PAGE, lbc.PAGE]]},
        "page_bytes": lbc.PAGE,
    }
    spec = {
        "kv_pool_dir": POOL_DIR,
        "gen_source": source,
        "device": 0,
        "numa": 0,
        "plan": steps,
        "repeats": 2,
        "timeout_s": 5.0,
        "net_devices": "rdma_vf_rail0:1",
        "gid_index": "3",
        "segment_bytes": 64 << 20,
    }
    nixl = SimpleNamespace(
        nixl_agent=lambda name, config: CopyAgent(name, config, flip=flip),
        nixl_agent_config=lambda **kw: kw,
    )
    return lbc.mover_side(spec, nixl=nixl, driver=FakeCuMemDriver())


@pytest.fixture(autouse=True)
def ucx_env(monkeypatch):
    """make_gen_source sets the mover's UCX settings in the process environment: put them back after each test. Each
    is set through monkeypatch first -- a delenv of an unset variable records nothing to undo, and what the test's code
    set would leak into later tests (a by-path mover inherits it: test_kv_pool_mover_pull)."""
    for key in ("UCX_TLS", "UCX_NET_DEVICES", "UCX_IB_GID_INDEX"):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)


def test_every_page_is_read_into_the_pad_and_checked():
    out = read()
    assert out["ok"] and out["counts"]["connected"] == 1 and out["counts"]["reads"] == 4
    assert {k: (v["pages"], v["bad_words"]) for k, v in out["reads"].items()} == {
        str(4 << 20): (4, 0),
        str(8 << 20): (8, 0),
    }
    assert os.environ["UCX_TLS"] == lbc.MOVER_TLS and os.environ["UCX_IB_GID_INDEX"] == "3"


def test_a_flipped_byte_fails_the_check():
    out = read(flip=True)
    assert not out["ok"] and all(v["bad_words"] for v in out["reads"].values())


def test_the_transports_of_remote_reads_come_from_the_protocol_tables():
    text = "\n".join(
        [
            "[1.0] [h:1:0]   +-----------------------------+------------------------------------------------+",
            "[1.0] [h:1:0]   | ucp_context_0 intra-node cfg#1 | remote memory read by ucp_get* from host memory |",
            "[1.0] [h:1:0]   +-----------------------------+---------------------------------+--------------+",
            "[1.0] [h:1:0]   |                      0..inf | zero-copy                       "
            "| rc_mlx5/rdma_vf_rail0:1 |",
            "[1.0] [h:1:0]   |                      0..inf | zero-copy                       "
            "| rc_mlx5/rdma_vf_rail1:1 |",
            "[1.0] [h:1:0]   | ucp_context_0 intra-node cfg#1 | active message by ucp_am_send* with reply flag |",
            "[1.0] [h:1:0]   |                      0..inf | short                           "
            "| rc_mlx5/rdma_vf_rail2:1 |",
        ]
    )
    assert lbc.transports(text) == ["rc_mlx5/rdma_vf_rail0:1", "rc_mlx5/rdma_vf_rail1:1"]
    assert lbc.transports("rc_mlx5/rdma_vf_rail3:1 then posix/memory") == [
        "posix/memory",
        "rc_mlx5/rdma_vf_rail3:1",
    ]


def test_sizes_and_their_distinct_pages():
    assert [lbc.parse_size(x) for x in ("4M", "64M", "1G", "64MiB")] == [
        4 << 20,
        64 << 20,
        1 << 30,
        64 << 20,
    ]
    assert lbc.plan([4 << 20, 64 << 20, 1 << 30]) == [(0, 4), (4, 64), (68, 1024)]
    assert lbc.label(1 << 30) == "1GiB" and lbc.label(64 << 20) == "64MiB"
    with pytest.raises(ValueError):
        lbc.plan([3 << 19])
