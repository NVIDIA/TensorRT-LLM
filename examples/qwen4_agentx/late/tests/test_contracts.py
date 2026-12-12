# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only synthetic counterexamples. No model, accelerator, service or external package is used."""

import runpy
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def definitions(name):
    return runpy.run_path(str(ROOT / name))


sparse = definitions("attention/reference/sparse_decode.py")
shortlist = sparse["striped_topk"]
bf16 = sparse["bf16"]
refresh = sparse["verify_refresh"]
receive = definitions("collectives/ready_order.py")["receive"]
lengths = definitions("controls/steady_lengths.py")["singleton"]
layout = definitions("recurrent/hc_weight_layout.py")
codec = definitions("vocabulary/packed/encode.py")


class Contracts(unittest.TestCase):
    def test_all_winners_on_one_sender(self):
        scores = [0x40000000 if i // 64 % 4 == 1 else 0 for i in range(2048)]
        winners = [i for i, v in enumerate(scores) if v]
        self.assertEqual(shortlist(scores, len(scores)), winners)
        self.assertGreater(len(winners), 512 // 4)

    def test_attention_id_ties_and_padding(self):
        self.assertEqual(shortlist([0] * 7, 6, k=3, tile=1), [3, 4, 5])
        self.assertEqual(shortlist([0] * 7, 2, k=3, tile=1), [0, 1, -1])

    def test_empty_first_partition_tile(self):
        attn = sparse["split_attention"]
        self.assertEqual(attn([[], [(0.0, 1.0)], []]), 1.0)
        self.assertEqual(attn([[], []]), 0.0)

    def test_round_before_output_gate(self):
        # At gate=0 a factor of 1/2 commutes with BF16 rounding. Use a non-power-of-two gate.
        import math

        x, gate = 1.003, math.log(3.0)
        self.assertEqual(sparse["merge_gate"](x, gate), 0.75)
        self.assertNotEqual(bf16(x * 0.75), 0.75)

    def test_mapping_after_refill(self):
        a = refresh([4, -1], [-2, 27, 9], (2, 9), 1, 4, 4)
        b = refresh([8, -1], [-2, 18, 0], (2, 9), 4, 4, 4)
        self.assertEqual(a[:2], ((2, -1), (-2, 3, 1)))
        self.assertEqual(b[:2], ((4, -1), (-2, 2, 0)))
        self.assertEqual(a[3:], ((-3, -2, -1, 0), (1,) * 4, (-1, -1, 0, 0)))

    def test_capacity_is_not_runtime_length(self):
        a, b = lengths(2, 17, 4, 2), lengths(2, 25, 4, 2)
        self.assertEqual((a.cached, a.runtime_length, a.paged_capacity), (16, 20, 22))
        self.assertEqual(b.runtime_length, 28)
        self.assertEqual(a.runtime_length, 20)
        self.assertIsNone(lengths(2, 2**31, 0))

    def test_tma_holes_do_not_read_next_row(self):
        word = layout["source_word"]
        self.assertEqual(word(0, 0, 0, 0, 1023), 1023)
        self.assertIsNone(word(0, 0, 0, 0, 1024))
        self.assertEqual(word(0, 0, 0, 1, 0), 8192)
        self.assertEqual(word(15, 3, 1, 23, 1023), 384 * 8192 - 1)
        self.assertEqual(layout["completion_bytes"](), 49536)

    def test_resident_rounding_boundaries(self):
        # Synthetic dyadic values make all intermediate FP32 sums and weights exact here.
        partials = (1, 2**-8, 0, 0)
        self.assertNotEqual(bf16((sum(partials) - 1) / 8), bf16((bf16(sum(partials)) - 1) / 8))
        partials = (1 + 2**-8, -1, 0, 0)
        self.assertNotEqual(bf16(sum(map(bf16, partials)) / 8), bf16(bf16(sum(partials)) / 8))

    def test_pending_packets_and_rank_order(self):
        dirty, local = 0x80000000, (0, 0, 0, 0)
        ready = [tuple(4 * r + c for c in range(4)) for r in range(4)]
        frames = [
            [ready[0], ready[1], (1, 2, 3, dirty), (dirty,) * 4],
            [ready[0], ready[1], ready[2], (dirty,) * 4],
            ready,
        ]
        stock, loads, close = receive(frames, 0, local, "reread")
        masks, reduced, mclose = receive(frames, 0, local, "pending")
        self.assertEqual(stock, (local, *ready[1:]))
        self.assertEqual((stock, close), (masks, mclose))
        self.assertLess(reduced, loads)
        with self.assertRaises(ValueError):
            receive(frames[:1], 0, local, "pending")

    def test_codec_raw_and_packed(self):
        a = [((k & 1) << 15) | ((110 + k % 6) << 7) | (k & 127) for k in range(256)]
        a[:2] = [0x8000, 0x0001]
        b = [0x7FC1, 0xFF80, 0x8000, 0x0080] * 64
        index, buf = codec["encode"](a + b)
        self.assertNotEqual(index[0] >> 25, 0)
        self.assertEqual(index[1] >> 25, 0)
        self.assertEqual(len(buf), 384 + 512)
        self.assertEqual(codec["decode_tile"](index[0], buf), tuple(a))
        self.assertEqual(codec["decode_tile"](index[1], buf), tuple(b))
        with self.assertRaises(ValueError):
            codec["decode_tile"](index[1], buf[:-1])

    def test_gather_is_not_reshape(self):
        g = [[[0x8000, 0x7FC1], [1, 2]], [[0, 0x3F80], [3, 4]]]
        expected = [w << 16 for row in zip(*g) for shard in row for w in shard]
        raw = [w for rank in g for row in rank for w in row]
        direct = [
            raw[(rank * 2 + row) * 2 + col] << 16
            for row in range(2)
            for rank in range(2)
            for col in range(2)
        ]
        self.assertEqual(direct, expected)
        self.assertNotEqual(direct, [w << 16 for w in raw])


if __name__ == "__main__":
    unittest.main()
