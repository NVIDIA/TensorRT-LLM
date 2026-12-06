# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Block keys: the fast chain equals a plain one, prefixes agree, and the look-ahead token matters."""

import hashlib
import random
import sys
import time

from kv_pool import keys


def plain(tokens, tpb, lookahead, start):
    out, prev = [], start
    for i in range(max(0, len(tokens) - lookahead) // tpb):
        block = tokens[i * tpb : i * tpb + tpb + lookahead]
        h = hashlib.blake2b(digest_size=16)
        h.update(prev)
        h.update(b"".join(int(t).to_bytes(8, "little", signed=True) for t in block))
        prev = h.digest()
        out.append(prev)
    return out


def test_keys():
    rng = random.Random(1)
    for lookahead in (0, 1):
        s = keys.seed("salt", lookahead)
        for n in (0, 1, 63, 64, 65, 128, 129, 1000):
            t = [rng.randrange(-5, 200000) for _ in range(n)]
            assert keys.chain(t, 64, lookahead, s) == plain(t, 64, lookahead, s)
    s = keys.seed(None, 1)
    a = [rng.randrange(200000) for _ in range(64 * 10 + 1)]
    b = a[: 64 * 6] + [7] + a[64 * 6 + 1 :]
    ka, kb = keys.chain(a, 64, 1, s), keys.chain(b, 64, 1, s)
    assert len(ka) == 10 and ka[:5] == kb[:5] and ka[5] != kb[5], (
        "the look-ahead token after block 5 differs"
    )
    assert keys.chain(a, 64, 1, s, parent=ka[3], first=4) == ka[4:]
    assert keys.chain(a + [1] * 64, 64, 1, s)[:10] == ka
    assert keys.seed("x", 1) != keys.seed("y", 1) != keys.seed("y", 0)


if __name__ == "__main__":
    test_keys()
    t = list(range(150000))
    t0 = time.perf_counter()
    k = keys.chain(t, 64, 1, keys.seed(None, 1))
    print(
        "ok;",
        len(k),
        "keys of a 150,000-token prompt in %.2f ms" % (1000 * (time.perf_counter() - t0)),
        file=sys.stdout,
    )
