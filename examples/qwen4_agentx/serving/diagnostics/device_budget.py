# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Additional byte-exact gates for the explicit budget, independent of PID or GPU UUID."""

import re
from fractions import Fraction

TOTAL = 207942356684
FRACTION = 0.90
PROBE = (18478045543, 327197104)
FINAL = (190146061148, 17796295536)
BINDINGS = ((1, 32358, 32358, 170, 170), (2, 621363, 621363, 612, 612))
NUMBER = rb"([0-9]+(?:\.[0-9]+)?)"
RAW = re.compile(rb"max_gpu_total_bytes is provided\. New quota is " + NUMBER + rb"GiB")
TOKENS = re.compile(
    rb"max_tokens (\d+) is provided\. Allowed quota from max_tokens is "
    + NUMBER
    + rb"GiB\. New quota is "
    + NUMBER
    + rb"GiB"
)
DEVICE = re.compile(rb"KV cache manager v2 device quota set to " + NUMBER + rb"GiB")
BIND = re.compile(
    rb"rank 0 binds (\d+) K/V pages, (\d+) QSA index pages, "
    rb"(\d+) recurrent-state slots and (\d+) PLE slots \(bind (\d+)\)"
)
PROFILE = re.compile(
    rb"available KV cache memory when calculating max tokens: "
    + NUMBER
    + rb" GiB, fraction is set "
    + NUMBER
    + rb","
)
EXPLICIT = re.compile(
    rb"max_gpu_total_bytes="
    + NUMBER
    + rb" GiB is provided\. New max memory is "
    + NUMBER
    + rb" GiB"
)
TRACE = (
    "raw",
    "tokens",
    "device",
    "raw",
    "tokens",
    "device",
    "bind",
    "profile",
    "explicit",
    "split",
    "host_split",
    "raw",
    "device",
    "raw",
    "device",
    "bind",
)


def exact_bytes(value):
    # Source prints str(integer / 2**30). Round-trip its unique integer, not a tolerance.
    text = value.decode("ascii")
    n = round(Fraction(text) * (1 << 30))
    if n <= 0 or str(n / (1 << 30)) != text:
        raise ValueError("quota was not logged at byte-resolving precision")
    return n


def events(lines):
    out = []
    for line in lines:
        if b" HTTP/" in line or b"[metrics] iter =" in line:
            continue
        if b"New quota is " in line:
            raw, tokens = RAW.search(line), TOKENS.search(line)
            if raw:
                out.append(("raw", exact_bytes(raw[1])))
            elif tokens:
                out.append(
                    ("tokens", (int(tokens[1]), exact_bytes(tokens[2]), exact_bytes(tokens[3])))
                )
            else:
                raise ValueError("unaccounted device quota adjustment")
        elif m := DEVICE.search(line):
            out.append(("device", exact_bytes(m[1])))
        elif m := BIND.search(line):
            out.append(("bind", (int(m[5]), *map(int, m.groups()[:4]))))
        elif m := PROFILE.search(line):
            out.append(("profile", (m[1].decode(), m[2].decode())))
        elif m := EXPLICIT.search(line):
            out.append(("explicit", tuple(v.decode() for v in m.groups())))
        elif b"Splitting KV cache max_gpu_total_bytes:" in line:
            out.append(("split", line.strip().split(b"Splitting KV cache ", 1)[1].decode()))
        elif b"Splitting KV cache host_cache_size:" in line:
            out.append(("host_split", line.strip().split(b"Splitting KV cache ", 1)[1].decode()))
        elif any(
            s in line
            for s in (
                b"Raising the draft KV cache GPU budget",
                b"Capping the draft KV cache GPU budget",
            )
        ):
            raise ValueError("unexpected post-split device budget adjustment")
    return out


def checked(log_events):
    if tuple(k for k, _ in log_events) != TRACE:
        raise ValueError("no one-to-one explicit two-pass budget trace")

    def get(k):
        return [v for name, v in log_events if name == k]

    if get("raw") != [TOTAL, TOTAL, *FINAL] or get("device") != [*PROBE, *FINAL]:
        raise ValueError("actual manager byte allowances or applied device quotas differ")
    if get("tokens") != [(534528, q, q) for q in PROBE] or tuple(get("bind")) != BINDINGS:
        raise ValueError("estimation token clamp or physical bind/PLE differs")
    rounded, ratio = get("profile")[0]
    # A strictly larger displayed pre-cap value proves the hard cap bound. If rounding
    # leaves that ambiguous, reject even if the eventual pair happened to match.
    if (
        ratio != "0.9"
        or Fraction(rounded) <= Fraction(f"{TOTAL / (1 << 30):.2f}")
        or get("explicit") != [(f"{TOTAL / (1 << 30):.2f}",) * 2]
    ):
        raise ValueError("cannot prove the explicit byte cap bound the final allocation")
    return True


def checked_stream(lines):
    # The collector supplies these lines once, also feeding the old HTTP/capacity checks.
    # Keep only initialization lines; never buffer a whole formal service log in this helper.
    selected = []
    for line in lines:
        if (
            b" HTTP/" not in line
            and b"[metrics] iter =" not in line
            and any(
                k in line
                for k in (
                    b"New quota is ",
                    b"device quota set to ",
                    b" K/V pages, ",
                    b"available KV cache memory when",
                    b" GiB is provided. New max memory",
                    b"Splitting KV cache ",
                    b"Raising the draft KV",
                    b"Capping the draft KV",
                )
            )
        ):
            if len(line) > 32768 or len(selected) >= 128:
                raise ValueError("ambiguous budget transcript")
            selected.append(line)
        yield line
    checked(events(selected))
