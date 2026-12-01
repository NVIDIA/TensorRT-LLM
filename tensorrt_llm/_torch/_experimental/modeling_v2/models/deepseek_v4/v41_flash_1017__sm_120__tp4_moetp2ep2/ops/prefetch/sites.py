# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The prefetch stream and czie's site policy (czie ``model.py`` L2 prefetch sites, shipped values).

Ported from cz-inference-engine 04989526, ``recipes/deepseek_v41/model.py`` (``_l2pf_*``,
``_spf_*``, ``l2pf_buckets``, ``spf_buckets``, ``l2pf_kv_on``) with the shipped settings as constants:

* captured pure-decode steps at TP > 1 only (eager steps, prefill and TP 1 never prefetch);
* ``DSV41_L2_PREFETCH_BUCKETS = "32,128:16"``: a step of T tokens prefetches iff T <= 128, grid 16;
* site **A** (after layer i's wo_b GEMM, beside the wo_b all-reduce): layer i's router gate weight +
  bias (+ this rank's shared-expert slice when the split shared expert runs), then the speculative
  routed experts (``DSV41_MOE_SPEC_PF = "4:0,8:3,31:0,32:6"``: P = 3 experts at T = 5..8, P = 6 at
  T = 32, none elsewhere; first-stage weights only);
* site **M** (after layer i's routed MoE, beside the MoE all-reduce): layer i+1's attention weights in
  first-use order (Engram wkv / q / k when i+1 is an Engram layer, wq_a, wq_b, wkv, compressor and
  indexer weights, wo_a, wo_b), and the record of layer i's routing for the next step's site A;
* ``DSV41_L2PF_KV = "32"``: at T in (16, 32] site M splits the table around a row prefetch of the KV
  rows layer i+1's sparse attention will gather (wired only where the attention port provides the
  row index list; see INTEGRATION_CZIE.md).
The prefetch stream joins the capture stream ONCE, at the end of the forward (:meth:`join`); nothing
on the main stream waits for it before. Every output stays bitwise (class *exact*).

czie stage-0 numbers (one rank's served linears; net us/layer saved, cold - prefetched, both sites,
all-reduce window W = 10 / 25 / 40 us): M=8 11.9 / 14.3 / 15.1, M=32 8.7 / 10.2 / 11.5; at T = 128 the
widened table (54.8 MB per rank) saved 11.28 us/layer at W = 75 (job 3228). Speculative experts:
b=8 P3 5.46 us, b=32 P6 5.71 us per layer (job 3661).
"""

from typing import Dict, Optional, Sequence

import torch

from . import l2_prefetch as _pf

BUCKETS = ((32, 16), (128, 16))  # (bound, grid) ascending
SPF = ((4, 0), (8, 3), (31, 0), (32, 6))  # (bound, P experts); P = 0: none
KV_BOUNDS = (4, 8, 16, 32)
KV_ON = frozenset({32})
SPF_GRID = 16
VARIANT = 0


def bucket(t: int) -> Optional[tuple]:
    for b, g in BUCKETS:
        if t <= b:
            return b, g
    return None


def spf_experts(t: int) -> int:
    for b, p in SPF:
        if t <= b:
            return p
    return 0


def kv_on(t: int) -> bool:
    for b in KV_BOUNDS:
        if t <= b:
            return b in KV_ON
    return False


class L2PrefetchSites:
    """One per model and device. Build eagerly (:meth:`build`, after weights load / before capture),
    then per forward: :meth:`begin` once, :meth:`site_a` / :meth:`site_m` at the two sites,
    :meth:`join` at the end. Every method is a no-op when the forward is not active."""

    def __init__(self, device, tp_size: int, top_k: int, max_tokens: int = 128):
        self.device = torch.device(device)
        self.tp_size = tp_size
        self.top_k = top_k
        self.stream: Optional[torch.cuda.Stream] = None
        self.tables: Dict[int, Dict[str, torch.Tensor]] = {}
        self.rec: Optional[torch.Tensor] = None  # [n_layers, max_tokens * top_k] int32, -1 = nothing
        self.max_tokens = max_tokens
        self.active = False
        self.grid = 16
        self.p_experts = 0
        self._pending_idx: Dict[int, torch.Tensor] = {}
        self.forks = 0  # host counter (checks read it around a capture)

    # ---- eager setup -------------------------------------------------------------------------------
    def build(
        self,
        attn: Dict[int, Sequence[torch.Tensor]],
        gate: Dict[int, Sequence[torch.Tensor]],
        gate_shared: Optional[Dict[int, Sequence[torch.Tensor]]] = None,
        n_layers: Optional[int] = None,
        experts: Optional[Dict[int, Sequence[torch.Tensor]]] = None,
    ) -> None:
        """Tables per layer (lists of weight tensors in first-use order): ``attn[j]`` = what layer j's
        decode attention (and Engram) reads, ``gate[i]`` = router weight (+ bias), optional
        ``gate_shared[i]`` = gate + this rank's shared-expert slice. ``experts[i]`` = the first-stage
        per-expert tensors for :meth:`site_a`'s speculative prefetch. Eager only (H2D copies, JIT)."""
        assert not torch.cuda.is_current_stream_capturing()
        self.tables = {}
        layers = set(attn) | set(gate) | set(gate_shared or {})
        for i in layers:
            d = {}
            if attn.get(i):
                d["attn"] = _pf.build_table(list(attn[i]), self.device)
            if gate.get(i):
                d["gate"] = _pf.build_table(list(gate[i]), self.device)
            if gate_shared and gate_shared.get(i):
                d["gate_sl"] = _pf.build_table(list(gate_shared[i]), self.device)
            self.tables[i] = d
        self.experts = dict(experts or {})
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=self.device)
        n = n_layers if n_layers is not None else (max(layers) + 1 if layers else 0)
        cur = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(cur)
        with torch.cuda.stream(self.stream):  # compile every launch class before any capture
            for d in self.tables.values():
                for tab in d.values():
                    for g in sorted({g for _, g in BUCKETS}):
                        _pf.prefetch(tab, g, variant=VARIANT)
            if self.experts and any(p for _, p in SPF):
                self.rec = torch.full((n, self.max_tokens * self.top_k), -1, dtype=torch.int32, device=self.device)
                i0 = next(iter(self.experts))
                for t in range(1, max(b for b, _ in SPF) + 1):
                    p = spf_experts(t)
                    if p:
                        _pf.prefetch_experts(
                            self.rec[i0], t * self.top_k, 0, self.experts[i0], p, (), SPF_GRID, VARIANT
                        )
        cur.wait_stream(self.stream)

    # ---- per forward ---------------------------------------------------------------------------------
    def begin(self, num_tokens: int, decode_only: bool) -> bool:
        """Decide once per forward (host only): active iff captured pure decode at TP > 1, T in a bucket."""
        self._pending_idx.clear()
        hit = bucket(num_tokens)
        self.active = bool(
            self.tp_size > 1
            and decode_only
            and hit is not None
            and self.stream is not None
            and self.tables
            and torch.cuda.is_current_stream_capturing()
        )
        self.grid = hit[1] if hit is not None else 16
        self.p_experts = spf_experts(num_tokens) if self.active and self.rec is not None else 0
        if self.p_experts and num_tokens * self.top_k > self.rec.shape[1]:
            self.p_experts = 0
        return self.active

    def _fork(self, fn) -> None:
        self.forks += 1
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            fn()

    def site_a(self, layer: int, num_tokens: int, e0: int = 0, shared_slice: bool = False) -> None:
        """After layer ``layer``'s wo_b GEMM, before its all-reduce: the gate (+ shared slice), then
        the speculative experts from the previous step's record of this layer."""
        if not self.active:
            return
        d = self.tables.get(layer, {})
        tab = d.get("gate_sl") if shared_slice and d.get("gate_sl") is not None else d.get("gate")
        if tab is not None:
            self._fork(lambda: _pf.prefetch(tab, self.grid, variant=VARIANT))
        if self.p_experts and layer in self.experts:
            rec_row, first, p = self.rec[layer], self.experts[layer], self.p_experts
            n = num_tokens * self.top_k
            self._fork(lambda: _pf.prefetch_experts(rec_row, n, e0, first, p, (), SPF_GRID, VARIANT))

    def note_routing(self, layer: int, selected_experts: torch.Tensor) -> None:
        """The MoE's router ids of this layer (int32 [T, top_k]), for site M to record."""
        if self.active and self.p_experts:
            self._pending_idx[layer] = selected_experts

    def site_m(self, layer: int, next_layer_table: str = "attn") -> None:
        """After layer ``layer``'s routed MoE, before its all-reduce: layer + 1's attention table, and
        the routing record of ``layer`` (copied on the prefetch stream, read by the next step's site A)."""
        if not self.active:
            return
        tab = self.tables.get(layer + 1, {}).get(next_layer_table)
        if tab is not None:
            self._fork(lambda: _pf.prefetch(tab, self.grid, variant=VARIANT))
        idx = self._pending_idx.pop(layer, None)
        if idx is not None and self.rec is not None and idx.numel() <= self.rec.shape[1]:
            row = self.rec[layer, : idx.numel()]
            self._fork(lambda: row.copy_(idx.reshape(-1).to(torch.int32)))
            idx.record_stream(self.stream)

    def rows(self, segments) -> None:
        """Fork a KV row prefetch (l2_prefetch.rows_segment tuples) when the step's bucket is on."""
        if self.active and segments:
            self._fork(lambda: _pf.prefetch_rows(segments, self.grid))

    def join(self) -> None:
        """The capture stream waits for the prefetch stream (once per forward, at its end)."""
        if self.active and self.stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self.stream)
        self.active = False
