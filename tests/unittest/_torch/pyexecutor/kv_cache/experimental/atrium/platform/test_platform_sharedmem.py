# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""atrium/platform/sharedmem.py: the huge page probe reads the mapping that starts at an address (smaps), and a
connection's end is seen without blocking."""
import socket

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.platform import sharedmem

SMAPS = """\
0000000040000000-0000000060000000 rw-s 00000000 00:01 7   /memfd:hostd-n1-0 (deleted)
Size:             524288 kB
AnonHugePages:         0 kB
ShmemPmdMapped:   262144 kB
FilePmdMapped:         0 kB
VmFlags: rd wr sh mr mw me ms hg
7f0000000000-7f0000200000 rw-p 00000000 00:00 0
Size:               2048 kB
AnonHugePages:      2048 kB
VmFlags: rd wr mr mw me ac
"""


def test_the_probe_reads_the_mapping_that_starts_at_the_address(tmp_path):
    f = tmp_path / "smaps"
    f.write_text(SMAPS)
    assert sharedmem.huge_bytes(0x40000000, str(f)) == 256 << 20  # (shared memory: ShmemPmdMapped)
    assert sharedmem.huge_bytes(0x7F0000000000, str(f)) == 2 << 20  # (anonymous: AnonHugePages)
    assert sharedmem.huge_bytes(0x50000000, str(f)) is None  # (no mapping starts there)


def test_a_connections_end_is_seen_without_blocking():
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
        assert not sharedmem.closed(b)
        a.close()
        assert sharedmem.closed(b)
    finally:
        b.close()
