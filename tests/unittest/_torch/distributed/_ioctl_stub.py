# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OS-boundary ``fcntl.ioctl`` and ``getifaddrs`` stubs for CPU socket-interface unit tests."""

from __future__ import annotations

import ctypes
import errno
import fcntl
import socket
from collections.abc import Collection, Sequence

import pytest


def stub_interface_ioctl(
    monkeypatch: pytest.MonkeyPatch,
    addrs: dict[bytes, str],
) -> list[bytes]:
    """Stub ``fcntl.ioctl(0x8915)`` so tests exercise production ``_ipv4_of_interface``."""
    seen: list[bytes] = []

    def fake_ioctl(_fd: int, req: int, arg: bytes) -> bytes:
        assert req == 0x8915
        # Linux devinet_ioctl() NUL-terminates ifr_name[IFNAMSIZ - 1] before lookup.
        ifname = arg[:15].split(b"\x00", 1)[0]
        seen.append(ifname)
        ip = addrs.get(ifname)
        if ip is None:
            raise OSError(errno.ENODEV, "No such device")
        return arg[:20] + socket.inet_aton(ip) + arg[24:]

    monkeypatch.setattr(fcntl, "ioctl", fake_ioctl)
    return seen


def stub_getifaddrs(
    monkeypatch: pytest.MonkeyPatch,
    records: Sequence[tuple[bytes, str | None]],
    *,
    down: Collection[bytes] = (),
) -> None:
    """Stub libc ``getifaddrs``/``freeifaddrs`` so tests exercise ``_iter_running_ipv4_interfaces``."""
    from tensorrt_llm._torch.distributed import initialization

    down_set = set(down)
    keepalive: list[object] = []

    class _FakeLibc:
        def __init__(self) -> None:
            self.getifaddrs = _getifaddrs
            self.freeifaddrs = _freeifaddrs

    def _getifaddrs(out_ptr) -> int:
        nodes: list[initialization._IfAddrs] = []
        for name, ip in records:
            node = initialization._IfAddrs()
            node.ifa_name = name
            node.ifa_flags = 0x1003 if name in down_set else 0x1043
            if ip is not None:
                sa = initialization._SockAddr()
                sa.sa_family = socket.AF_INET
                packed = socket.inet_aton(ip)
                for idx, b in enumerate(packed):
                    sa.sa_data[2 + idx] = b
                keepalive.append(sa)
                node.ifa_addr = ctypes.pointer(sa)
            nodes.append(node)
        for i in range(len(nodes) - 1):
            nodes[i].ifa_next = ctypes.pointer(nodes[i + 1])
        keepalive.extend(nodes)
        if nodes:
            out_ptr._obj.contents = nodes[0]
        return 0

    def _freeifaddrs(head) -> None:
        del head

    fake_libc = _FakeLibc()
    real_cdll = ctypes.CDLL
    monkeypatch.setattr(
        ctypes,
        "CDLL",
        lambda name=None, *args, **kwargs: (
            fake_libc if name is None else real_cdll(name, *args, **kwargs)
        ),
    )
