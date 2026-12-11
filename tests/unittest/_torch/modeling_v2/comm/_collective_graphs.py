# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Capture a collective at each decode batch size and verify checked and burst replays."""

import random

import torch


def warm_up(body, barrier, reps=2):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(reps):
            body()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    barrier()


class CollectiveGraphs:
    def __init__(
        self, batch_sizes, sites, seed, *, make_input, collective, output_shape, reference, barrier
    ):
        self.make_input = make_input
        self.reference = reference
        self.barrier = barrier
        self.inputs = {}
        self.outputs = {}
        self.graphs = {}
        pool = None
        for rows in batch_sizes:
            inputs = [make_input(rows, seed + 13 * site) for site in range(sites)]
            # Save each site's result outside the shared pool before another graph can reuse it.
            outputs = [x.new_empty(output_shape(rows)) for x in inputs]

            def body(inputs=inputs):
                return [collective(x) for x in inputs]

            warm_up(body, barrier)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                for dst, result in zip(outputs, body(), strict=True):
                    dst.copy_(result)
            if pool is None:
                pool = graph.pool()
            self.inputs[rows], self.outputs[rows], self.graphs[rows] = inputs, outputs, graph
            barrier()

    def _refresh(self, rows, seed):
        for site, x in enumerate(self.inputs[rows]):
            x.copy_(self.make_input(rows, seed + 13 * site))

    def _verify(self, rows, seed, where):
        for site, out in enumerate(self.outputs[rows]):
            expected = self.reference(rows, seed + 13 * site)
            torch.testing.assert_close(
                out,
                expected,
                atol=0,
                rtol=0,
                msg=lambda detail: f"{where}, rows={rows}, site={site}: {detail}",
            )

    def replay_checked(self, rows, seed, where):
        self._refresh(rows, seed)
        self.graphs[rows].replay()
        torch.cuda.synchronize()
        self._verify(rows, seed, where)

    def check_orders(self, seed, *, all_orders):
        ascending = list(self.graphs)
        shuffled = ascending.copy()
        random.Random(1234).shuffle(shuffled)
        extremes = []
        lo, hi = 0, len(ascending) - 1
        while lo <= hi:
            extremes.append(ascending[hi])
            if lo != hi:
                extremes.append(ascending[lo])
            lo, hi = lo + 1, hi - 1
        orders = [("shuffled", shuffled), ("extremes", extremes)]
        if all_orders:
            orders = [("ascending", ascending), ("descending", ascending[::-1]), *orders]
        for name, order in orders:
            for rows in order:
                seed += 1000
                self.replay_checked(rows, seed, name)
            self.barrier()
            # Submit the whole burst before synchronizing. A checked replay alone misses
            # output aliasing between captures that share their memory pool.
            staged = {}
            for rows in order:
                seed += 1000
                staged[rows] = seed
                self._refresh(rows, seed)
            for rows in order:
                self.graphs[rows].replay()
            torch.cuda.synchronize()
            for rows in order:
                self._verify(rows, staged[rows], f"{name}/burst")
            self.barrier()
        return seed
