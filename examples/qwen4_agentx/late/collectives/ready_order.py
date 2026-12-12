# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Finite replay of receive schedules within ONE buffer generation. No transport or polling loops."""

DIRTY = 0x80000000


def receive(frames, local_rank, local_words, mode):
    """frames[t][r] is an observed four-word packet; dirty in ANY lane rejects the packet."""
    if (
        mode not in ("reread", "serial", "pending")
        or local_rank not in range(4)
        or len(local_words) != 4
    ):
        raise ValueError("invalid receiver")
    ready, reads = {local_rank: tuple(local_words)}, 0
    for step, frame in enumerate(frames):
        if len(frame) != 4 or any(len(packet) != 4 for packet in frame):
            raise ValueError("incomplete schedule")
        peers = [r for r in range(4) if r != local_rank and (mode == "reread" or r not in ready)]
        # The sequential alternative also takes the stock first sample of all peers.
        if mode == "serial" and step:
            peers = peers[:1]
        for rank in peers:
            words = tuple(frame[rank])
            reads += 1
            if DIRTY not in words:
                ready[rank] = words
        if len(ready) == 4:
            # Do not accumulate in arrival order. FP32 addition is not associative.
            return tuple(ready[r] for r in range(4)), reads, step + 1
    raise ValueError("generation did not close")
