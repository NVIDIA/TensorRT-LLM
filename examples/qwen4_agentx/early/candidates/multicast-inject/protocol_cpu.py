#!/usr/bin/env python3.11
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU only: litmus tests for the proposed cut, asynchronous rank model. Not a GPU test."""

from __future__ import annotations

import json
import random
import struct
from typing import Any, TypedDict


class RankPC(TypedDict):
    e: int
    phase: int
    dest: list[int]


def fp32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bf16(x):
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    rne = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF
    return struct.unpack("<f", struct.pack("<I", rne << 16))[0]


def ordered(values, per_rank_round=False):
    v = 0.0
    for x in values:
        v = (bf16 if per_rank_round else fp32)(v + bf16(x))
    return bf16(v)


def numeric():
    x = [2**30, 1, -(2**30), 1]
    good = ordered(x)
    tree = bf16(fp32(x[0] + x[2]) + fp32(x[1] + x[3]))
    assert good == 1 and tree == 2
    y = [1.0, 1 / 256, 1 / 256, 0.0]
    assert ordered(y) == 1 + 1 / 128 and ordered(y, True) == 1.0
    # g=1, old_hc=-1. All values here are exactly representable in FP32; only the BF16 cut differs.
    z = [1.0, 1 / 256, 0.0, 0.0]
    good_hc = bf16(ordered(z) - 1)
    wrong_hc = bf16(sum(z) - 1)
    assert good_hc == 0 and wrong_hc == 1 / 256
    return dict(
        rank_order=dict(partials=x, stock=good, reordered=tree),
        early_bf16=dict(partials=y, stock=ordered(y), per_add_bf16=ordered(y, True)),
        missing_bf16_before_inject=dict(partials=z, g=1, hc=-1, stock=good_hc, late_round=wrong_hc),
        invalid_alias=dict(
            input="all input partials and HC zero, set g=0",
            note="general injecting site returns fresh contiguous HC even when values happen to equal input",
        ),
    )


def owner_map(rows):
    owners = [(row, by * 64 + tid) for row in range(rows) for by in range(4) for tid in range(64)]
    tx = [(row * 4 + r) * 256 + pack for row, pack in owners for r in range(4)]
    dst = [(row * 4 + s) * 256 + pack for row, pack in owners for s in range(4)]
    assert sorted(tx) == sorted(dst) == list(range(rows * 4 * 256))
    return dict(
        vector_bytes=16,
        local_vectors_per_rank=len(owners),
        local_ctas=rows * 4,
        all_ranks_slot_bytes=len(tx) * 16,
        output_vectors=len(dst),
    )


def schedule(seed: int, wrong_clear: bool = False) -> dict[str, Any]:
    """SC tag model, one cell per rank and row (representative vector); rank PCs are independent.

    Writes to the four UC receivers can arrive separately. Consume only after all words are non-sentinel.
    This model checks tags/extent/rotation logic, not CUDA memory ordering, CTA progress or timing.
    """
    rng = random.Random(seed)
    spans = [4, 1, 1, 4, 1, 32, 1, 4, 1, 4, 4, 1] * 3
    col = 3  # Representative fourth row. Inactive epochs still synchronize through the common first row.
    # Epoch e reads stage e%3, e-1 is the prior, locally dirty stage. At first entry all are sentinel.
    slots: list[list[list[list[int | None]]]] = [
        [[[None] * 32 for _ in range(4)] for _ in range(3)] for _ in range(4)
    ]
    ranks = [RankPC(e=0, phase=0, dest=[]) for _ in range(4)]
    max_lead = 0
    actions = 0
    while min(p["e"] for p in ranks) < len(spans):
        ready = []
        for r, p in enumerate(ranks):
            e = p["e"]
            if e == len(spans):
                continue
            # A vector's poll can finish before the rest of the grid (e.g. before a late peer's row 0).
            if p["phase"] == 3 and col < spans[e]:
                tags = [s[col] for s in slots[r][e % 3]]
                if None not in tags and any(t != e for t in tags):
                    peer = next(i for i, t in enumerate(tags) if t != e)
                    return dict(
                        seed=seed,
                        reader=r,
                        peer=peer,
                        row=col,
                        epoch=e,
                        read_tag=tags[peer],
                        slot=e % 3,
                    )
            if p["phase"] != 3 or all(
                x is not None for s in slots[r][e % 3] for x in s[: spans[e]]
            ):
                ready.append(r)
        assert ready, "deadlock"
        r = rng.choice(ready)
        p = ranks[r]
        e = p["e"]
        phase = p["phase"]
        n = spans[e]
        actions += 1
        if phase == 0:
            p["dest"] = list(range(4))
            rng.shuffle(p["dest"])
            p["phase"] = 1
        elif phase == 1:
            dest = p["dest"].pop()
            dst = slots[dest][e % 3][r]
            dst[:n] = [e] * n
            if not p["dest"]:
                p["phase"] = 2
        elif phase == 2:
            clear = (n if wrong_clear else spans[e - 1]) if e else 0
            for shard in slots[r][(e + 2) % 3]:
                shard[:clear] = [None] * clear
            p["phase"] = 3
        else:
            for peer, shard in enumerate(slots[r][e % 3]):
                for row, tag in enumerate(shard[:n]):
                    if tag != e:
                        return dict(
                            seed=seed,
                            reader=r,
                            peer=peer,
                            row=row,
                            epoch=e,
                            read_tag=tag,
                            slot=e % 3,
                        )
            p.update(e=e + 1, phase=0)
        max_lead = max(max_lead, max(p["e"] for p in ranks) - min(p["e"] for p in ranks))
    assert max_lead <= 1 and not wrong_clear
    return dict(max_lead=max_lead, actions=actions)


def protocol():
    runs = [schedule(i) for i in range(256)]
    assert all(x["max_lead"] == 1 for x in runs)
    bad = schedule(7, True)
    assert "read_tag" in bad
    # Two buffers cannot safely clear the previous one: rank 0 can publish e+1 on rank 1 once it sees
    # rank 1's e, but rank 1 may not yet have cleared its previous slot, the SAME slot in a two-ring.
    return dict(
        abstract_schedules=len(runs),
        epochs_per_rank=36,
        ranks=4,
        ragged_rows=[1, 4, 32],
        max_rank_epoch_lead=max(x["max_lead"] for x in runs),
        modeled_actions=sum(x["actions"] for x in runs),
        wrong_clear_extent_stale_read=bad,
        two_slot_counterexample=[
            "r1 sends e, pauses before its local previous-slot clear",
            "r0 sees all of e and writes e+1 into r1, sharing slot e-1 in a two-ring",
            "r1 resumes and erases r0/e+1, then waits for a word r0 already published",
        ],
        local_snapshot_counterexample=[
            "CTA0 reads current=i, rotates flags without waiting for CTA arrivals",
            "late CTAn reads i+1 for the same kernel, so part of the payload is published to another generation",
        ],
        release_is_not_ready=(
            "rank 0 may publish its partial and launch dependents before rank 3 arrives; "
            "reading HC before griddepcontrol.wait can consume old output"
        ),
    )


def main():
    print(
        json.dumps(
            dict(
                numerical=numeric(),
                slot_model=protocol(),
                owner_map={r: owner_map(r) for r in (1, 4)},
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
