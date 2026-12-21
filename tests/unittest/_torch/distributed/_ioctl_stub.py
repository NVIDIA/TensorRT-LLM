# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OS-boundary ``fcntl.ioctl`` stub for CPU socket-interface unit tests."""

from __future__ import annotations

import errno
import fcntl
import socket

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
