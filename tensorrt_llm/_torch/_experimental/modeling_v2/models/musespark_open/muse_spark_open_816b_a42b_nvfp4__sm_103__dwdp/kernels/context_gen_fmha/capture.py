# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Served-operand capture of the global layers' context attention (for offline accuracy checks).

OFF unless ``MUSESPARK_OPEN_DEP8_ATTN_CAPTURE`` is set; then ``Dep8ContextFmha.run_context`` hands every armed call's
prepared operands to ``CAPTURE.maybe`` after the engine's preprocess (the call's K / V are in the pool, the e4m3
queries and the scale words written) and before the kernel runs. Off, the cost is one module-global test per call.

Spec: ``<dir>[:ranks=0,4][:layers=1,29,61][:max=30][:every=1][:cap_gib=2]``
  * ``ranks`` (default ``0``): the global ranks that capture; ``layers`` (default ``1,29,61``): the layer indices;
  * ``max``: captures per rank, split evenly over five depth buckets of the call's longest context (< 64k, 64-128k,
    128-256k, 256-512k, >= 512k keys), so the census spans the served depth mix; ``every``: take every n-th eligible
    call;
  * ``cap_gib``: skip a call whose K / V pages exceed this many GiB.

A capture is one ``torch.save`` file ``<dir>/r<rank>_L<layer>_<n>.pt`` holding, on the CPU: ``q`` (e4m3 [tokens, 128,
64]), ``bmm1`` (fp32 [2]) and ``bmm2`` (fp32 [1]) as the preprocess wrote them, ``q_lens`` / ``kv_lens`` per request,
and per request its K and V pages in order (e4m3 [pages, 16, 32, 64] each), i.e. everything a kernel reads for the call.
The copies synchronize the device: a capture run is a measurement run, never a serving run."""

from __future__ import annotations

import os
import threading
from typing import Any, Dict, List, Optional

import torch

from ...dispatch import TAG

ENV = "MUSESPARK_OPEN_DEP8_ATTN_CAPTURE"
#: Upper bounds (keys) of the depth buckets; the last bucket is open.
BUCKETS = (65536, 131072, 262144, 524288)


def _rank() -> int:
    for k in ("OMPI_COMM_WORLD_RANK", "PMIX_RANK", "RANK", "SLURM_PROCID"):
        v = os.environ.get(k)
        if v is not None and v.isdigit():
            return int(v)
    return 0


class AttnCapture:
    """One process's capture state (see the module docstring)."""

    def __init__(self, spec: str) -> None:
        parts = spec.split(":")
        self.dir = parts[0]
        opts: Dict[str, str] = {}
        for p in parts[1:]:
            k, _, v = p.partition("=")
            opts[k.strip()] = v.strip()
        unknown = set(opts) - {"ranks", "layers", "max", "every", "cap_gib"}
        if not self.dir or unknown:
            raise ValueError(
                f"{TAG} dep8 attn capture: bad {ENV}={spec!r} (unknown {sorted(unknown)})"
            )
        self.ranks = {int(x) for x in opts.get("ranks", "0").split(",") if x}
        self.layers = {int(x) for x in opts.get("layers", "1,29,61").split(",") if x}
        self.max = int(opts.get("max", "30"))
        self.every = max(1, int(opts.get("every", "1")))
        self.cap_bytes = float(opts.get("cap_gib", "2")) * (1 << 30)
        self.rank = _rank()
        self.per_bucket = max(1, -(-self.max // (len(BUCKETS) + 1)))
        self.counts = [0] * (len(BUCKETS) + 1)
        self.seen = 0
        self.taken = 0
        self._lock = threading.Lock()
        if self.rank in self.ranks:
            os.makedirs(self.dir, exist_ok=True)

    @staticmethod
    def bucket(max_kv: int) -> int:
        for i, b in enumerate(BUCKETS):
            if max_kv < b:
                return i
        return len(BUCKETS)

    def maybe(self, layer: int, prepared: Any) -> Optional[str]:
        """Capture this call if the spec selects it; returns the file written or None."""
        if self.rank not in self.ranks or layer not in self.layers or self.taken >= self.max:
            return None
        base = getattr(prepared, "base", prepared)
        q = getattr(prepared, "q", None)
        q = base.q if q is None else q
        cu_q = base.cu_q_seqlens.detach().to("cpu", torch.int64)
        cu_kv = base.cu_kv_seqlens.detach().to("cpu", torch.int64)
        q_lens = (cu_q[1:] - cu_q[:-1]).tolist()
        kv_lens = (cu_kv[1:] - cu_kv[:-1]).tolist()
        if not kv_lens:
            return None
        pages = [-(-int(kv) // 32) for kv in kv_lens]
        pool = base.kv_pool
        page_bytes = 2 * pool[0].numel() * pool.element_size()
        with self._lock:
            self.seen += 1
            b = self.bucket(max(kv_lens))
            if (
                (self.seen - 1) % self.every
                or self.counts[b] >= self.per_bucket
                or sum(pages) * page_bytes > self.cap_bytes
            ):
                return None
            self.counts[b] += 1
            self.taken += 1
            n = self.taken
        table = base.block_tables.detach()
        k_pages: List[torch.Tensor] = []
        v_pages: List[torch.Tensor] = []
        for r, np_ in enumerate(pages):
            k_pages.append(pool.index_select(0, table[r, 0, :np_].to(torch.long)).cpu())
            v_pages.append(pool.index_select(0, table[r, 1, :np_].to(torch.long)).cpu())
        path = os.path.join(self.dir, f"r{self.rank}_L{layer}_{n:03d}.pt")
        torch.save(
            {
                "layer": layer,
                "rank": self.rank,
                "q": q.detach().cpu(),
                "bmm1": base.bmm1_scale.detach().cpu(),
                "bmm2": base.bmm2_scale.detach().cpu(),
                "q_lens": q_lens,
                "kv_lens": kv_lens,
                "k_pages": k_pages,
                "v_pages": v_pages,
                "bucket": b,
            },
            path,
        )
        return path


def from_env() -> Optional[AttnCapture]:
    spec = os.environ.get(ENV, "")
    return AttnCapture(spec) if spec else None


#: The process's capture (None: off).
CAPTURE: Optional[AttnCapture] = from_env()
