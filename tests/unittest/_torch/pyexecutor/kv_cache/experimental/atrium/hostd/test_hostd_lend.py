# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A host daemon that lends its arena (atrium/hostd/shared.py, ``--shared``, TRTLLM_ATRIUM_HOSTD_SHARED=1): a memfd
populated like the anonymous arena, transparent huge pages kept only where the probe saw them take, its size sealed
after the trim, a read-only descriptor for readers, served on a socket its hello names with its boot; without it the
daemon's hello and arena are as before."""
import errno
import mmap
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

pytest.importorskip("msgpack")
from fake_kvcm import FakeHostdArena, World  # noqa: E402

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd import HostDaemon  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd import shared as SH  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.platform import sharedmem  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402

pytestmark = pytest.mark.skipif(not os.path.exists("/sys/devices/system/node/node0"), reason="no NUMA node 0")
MiB = 1 << 20


def vmflags(base):
    """The VmFlags of the mapping that starts at ``base`` (hg: MADV_HUGEPAGE, nh: MADV_NOHUGEPAGE)."""
    found = False
    for line in open("/proc/self/smaps"):
        parts = line.split()
        if parts and not parts[0].endswith(":"):
            found = int(parts[0].split("-")[0], 16) == base
        elif found and parts and parts[0] == "VmFlags:":
            return set(parts[1:])
    return None


@pytest.mark.parametrize("took", [False, True])
def test_a_shared_arena_keeps_transparent_huge_pages_only_where_the_probe_saw_them(took):
    """The first ``probe_bytes`` are populated, then the probe reads the mapping's huge pages: none, and the rest is
    populated with MADV_NOHUGEPAGE (the request only slowed the populate down); some, and the request stays."""
    seen = []

    def probe(base):
        seen.append(base)
        return 2 * MiB if took else 0

    a = SH.SharedArena(16 * MiB, 0, chunk=2 * MiB, free_fn=lambda n: 1 << 40, probe_bytes=4 * MiB, huge_fn=probe)
    try:
        assert a.size == a.populated == 16 * MiB and seen == [a.base] and a.thp is took
        flags = vmflags(a.base)
        assert ("nh" in flags) is not took and ("hg" in flags) is took
        assert "did not take" in a.pages() if not took else "took" in a.pages()
    finally:
        a.close()


def test_a_shared_arena_is_sealed_after_its_trim_and_lent_read_only():
    """Populated down to the floor (the rest trimmed), then the file cut to the arena and its size sealed: it can
    neither shrink nor grow, and the descriptor readers get maps read-only only."""
    free = iter([100 * MiB] * 3 + [10 * MiB] * 10)
    a = SH.SharedArena(8 * MiB, 0, floor=50 * MiB, chunk=2 * MiB, free_fn=lambda n: next(free), probe_bytes=2 * MiB,
                       huge_fn=lambda b: 0)
    try:
        assert a.size == 6 * MiB and "floor" in a.stopped and a.sealed and os.fstat(a.fd).st_size == 6 * MiB
        for n in (4 * MiB, 8 * MiB):
            with pytest.raises(PermissionError):
                os.ftruncate(a.fd, n)
        with pytest.raises(PermissionError):
            mmap.mmap(a.ro_fd, a.size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        base = sharedmem.map_readonly(a.ro_fd, a.size)
        import ctypes

        ctypes.memset(a.base + 5 * MiB, 0x5A, 1)
        assert ctypes.c_uint8.from_address(base + 5 * MiB).value == 0x5A  # (the same pages)
        sharedmem.unmap(base, a.size)
    finally:
        a.close()
    assert a.fd == a.ro_fd == -1


def test_an_arena_kept_whole_for_the_watermark_clear_is_sealed_only_at_its_trim():
    """TRTLLM_ATRIUM_HOST_UNBOOST=1 (daemon._unboosted_arena): the tail stays mapped for a second populate; the file is
    sealed at the trim that ends it, not before."""
    a = SH.SharedArena(8 * MiB, 0, floor=0, chunk=2 * MiB, free_fn=lambda n: 1 << 40, keep_tail=True,
                       probe_bytes=2 * MiB, huge_fn=lambda b: 0)
    try:
        assert not a.sealed and a.ro_fd == -1
        a.populate(0)
        a.trim()
        assert a.sealed and a.size == 8 * MiB and a.ro_fd >= 0
        a.trim()  # (once only)
    finally:
        a.close()


def test_hugetlb_pages_only_where_the_nodes_free_ones_hold_the_arena(tmp_path, monkeypatch):
    """The NUMA node's free huge pages of the default size (sysfs) hold the whole arena: hugetlb pages; else none."""
    (tmp_path / "meminfo").write_text("MemTotal: 1 kB\nHugepagesize:    2048 kB\n")
    d = tmp_path / "devices/system/node/node1/hugepages/hugepages-2048kB"
    d.mkdir(parents=True)
    (d / "free_hugepages").write_text("10\n")
    orig = sharedmem.hugetlb_free
    free = lambda numa: orig(numa, str(tmp_path), str(tmp_path / "meminfo"))  # noqa: E731
    assert free(1) == (2 * MiB, 10) and free(0) == (0, 0)
    monkeypatch.setattr(sharedmem, "hugetlb_free", free)
    assert SH.hugetlb_page(1, 20 * MiB) == 2 * MiB and SH.hugetlb_page(1, 21 * MiB) == 2 * MiB
    assert SH.hugetlb_page(1, 23 * MiB) == 0 and SH.hugetlb_page(0, 2 * MiB) == 0


def test_the_daemon_declares_its_socket_and_serves_its_boot():
    """With a lent arena the hello declares hostd_shared (the socket's name), the header carries the daemon's boot,
    and the daemon's loop serves readers. Without one, its hello carries no capabilities, as before."""
    a = SH.SharedArena(4 * MiB, 0, chunk=2 * MiB, free_fn=lambda n: 1 << 40, probe_bytes=2 * MiB, huge_fn=lambda b: 0,
                       name="hostd-n7-0")
    srv = SH.serve(a, "hostd-n7-0")
    sent = []
    ch = type("Ch", (), {"send": lambda self, m: sent.append(m), "poll": lambda self, t: []})()
    try:
        assert srv.name == f"@atrium-hostd-n7-0-{os.getpid()}" and srv.header == {"size": 4 * MiB, "name": "hostd-n7-0"}
        h = HostDaemon("hostd-n7-0", "n7", 0, a, [], ch, boot="b7", shared=srv)
        assert h.hello_msg()["capabilities"] == {P.CAP_HOSTD_SHARED: srv.name} and srv.header["boot"] == "b7"
        conn = sharedmem.connect(srv.name)
        assert sharedmem.receive(conn) is None  # (nothing until the daemon's loop serves it)
        h.pump(0)
        fd, header = sharedmem.receive(conn)
        assert header == {"size": 4 * MiB, "name": "hostd-n7-0", "boot": "b7"} and os.fstat(fd).st_size == 4 * MiB
        os.close(fd)
        assert srv.served == 1 and "lent to 1 readers" in h.stats_line()
        conn.close()
        h.pump(0)
        assert srv.conns == []  # (a reader that went is let go)
    finally:
        srv.close()
        a.close()
    plain = HostDaemon("hostd-n7-0", "n7", 0, FakeHostdArena(World(), "h", 4096), [], ch, boot="b7")
    assert "capabilities" not in plain.hello_msg() and "lent" not in plain.stats_line()


def test_a_reader_of_another_user_is_refused_and_a_path_socket_is_removed(tmp_path, monkeypatch):
    """A socket path (``--shared-dir``) instead of the abstract namespace; a reader of another user gets nothing, and
    the path goes with the server."""
    monkeypatch.chdir(tmp_path)  # (a short path: a Unix socket's has at most 107 bytes)
    fd = sharedmem.sealed_memfd("t", 4096)
    sharedmem.seal_size(fd)
    srv = sharedmem.FdServer("s.sock", fd, {"boot": "b"}, uid=os.getuid() + 1)
    try:
        conn = sharedmem.connect(srv.name)
        srv.pump()
        assert srv.refused == 1 and srv.served == 0
        with pytest.raises(OSError):
            sharedmem.receive(conn)
        conn.close()
    finally:
        srv.close()
        os.close(fd)
    assert not (tmp_path / "s.sock").exists()
    with pytest.raises(OSError) as e:
        sharedmem.connect("s.sock")
    assert e.value.errno in (errno.ENOENT, errno.ECONNREFUSED)


def test_a_reader_refuses_a_file_that_could_shrink_or_is_too_small():
    fd = sharedmem.sealed_memfd("t", 8192)
    try:
        with pytest.raises(OSError, match="not sealed"):
            sharedmem.map_readonly(fd, 8192)
        sharedmem.seal_size(fd)
        with pytest.raises(OSError, match="8192 bytes, 16384 named"):
            sharedmem.map_readonly(fd, 16384)
        base = sharedmem.map_readonly(fd, 8192)
        sharedmem.unmap(base, 8192)
    finally:
        os.close(fd)
