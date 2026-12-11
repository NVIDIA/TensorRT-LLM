# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_DRAFT_CTX_EARLY: the DSpark drafter's context projection (fc -> hidden_norm -> fused context K/V GEMM) of a
decode step runs on a side stream beside the verify sampling instead of after it.

The projection reads only the target's captured hidden states and the drafter weights; the accept counts and the
positions enter at the context store (RoPE + masked paged write), which stays where it was. So when the worker starts
the verify sampling (softmax -> top-p renorm -> chain sampling: latency-bound kernels that leave SMs and DRAM idle) it
records an event, a side stream waits on it and runs the projection and the K/V GEMM, and the drafter's
``project_target_hidden`` / ``_context_kv_gemm`` hand the results back after the main stream waits on the side.

Placement per decode row count (single-GPU sweep, softmax -> top-p at the served shapes beside the projection):

- ``GREEN_ROWS``: the side stream of a green partition of ``SIDE_SMS`` SMs (``ops.green_partition``; the main stream
  keeps the whole device). On a green context cuBLAS would pick other algorithms for the smaller SM count, so the fc and
  the K/V GEMM run through ``mv2_minimax_m3::minimax_m31_fc_shard_gemm`` at the cuBLASLt configuration the full device
  picks (``PINS``): the same kernels, so the same bits.
- ``PLAIN_ROWS``: a plain side stream on the same context (the same cuBLAS choices).
- any other row count: the stock order.

Before the first capture of a row count the hook runs the side path and the stock path on two seeded probe inputs and
takes the row count only if every output is bitwise equal (a green row count that fails falls back to the plain
stream, which is checked the same way). Taken only on a pure decode step (no context requests) whose captured rows
are the step's K + 1 rows per request.

DEP_DRAFT_CTX_EARLY_LOW: the decode steps of 1..7 requests a rank (``LOW_ROWS``, 8..56 rows) also take the plain side
stream. The same kernels on the same inputs, checked on the probes per row count like every plain row: the same bits.

DEP_DRAFT_CTX_FORK_HEAD: the fork moves to the start of the target's verify head (the logits processor's head override),
where the captured hidden states are already final, so the projection runs beside the head GEMM and its logits
exchange as well as the sampling. The target forward arms the hook with the step's spec metadata (``arm``) and
``disarm`` joins the side stream back into the forward's stream if no drafter call consumed it, so a capture never
ends with the side stream unjoined. A step whose head did not fork it forks at the sampling. The same kernels on the
same inputs: the same bits.

DEP_DRAFT_CTX_FORK_GEMM: at ``FORK_GEMM_ROWS`` verify rows a rank the fork moves to the point where the
vocabulary-parallel verify head's shard GEMM is enqueued (the head's ``after_gemm`` hook), so the projection runs beside
the logits exchange and the sampling instead of sharing HBM with the shard GEMM. A head call that does not take the
vocabulary-parallel path forks where FORK_HEAD forks. The same kernels on the same inputs: the same bits. Microbenchmark
(1 node x 4 ranks, the real 4-rank vocab-parallel verify head + verify sampling + the projection on the plain side
stream, us a step after the GEMM vs at the head start, 8 / 16 / 24 rows): gathered-quantize MXFP8 head +1.9 / -1.9 /
+5.7; pre-quantized push head with the node-parallel fc -1.9 / -1.4 / +13.5, so only the 2-request rows take it.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm.logger import logger

from . import main_stream as _ms

#: Verify rows a rank that fork after the head's shard GEMM (DEP_DRAFT_CTX_FORK_GEMM; measured in the module docstring).
FORK_GEMM_ROWS = frozenset(range(9, 17))  # capacity: fixed: measured rows 8, 16, 24
#: SMs of the green side partition (the main stream keeps the whole device).
SIDE_SMS = 48  # capacity: fixed: measured sweep 28 / 32 / 48 / 64 side SMs
NUM_SMS = 212
#: Decode rows that take the green side partition, with the full-device cuBLASLt configurations of the fc
#: (30720 -> 6144) and of the context K/V GEMM (6144 -> 5 x 2 x 4 x 128): ALGO_ID, TILE_ID, SPLITK_NUM,
#: REDUCTION_SCHEME, CTA_SWIZZLING, CUSTOM_OPTION, STAGES_ID, INNER_SHAPE_ID, CLUSTER_SHAPE_ID.
PINS: Dict[int, Tuple[Tuple[int, ...], Tuple[int, ...]]] = {
    80: ((66, 414, 8, 2, 0, 1, 35, 0, 3), (66, 15, 1, 0, 0, 0, 35, 0, 6)),
}
GREEN_ROWS = frozenset(PINS)
#: DEP_DRAFT_CTX_EARLY_LOW: the low decode rows (1..7 requests a rank at 8 rows each) on the plain side stream
#: (bitwise; single-GPU sweep with the fork at the head vs the stock order: -12.5 / -13.8 / -13.1 / -19.8 / -21.0 us at
#: 8 / 16 / 24 / 32 / 48 rows).
LOW_ROWS = frozenset(range(8, 64))  # capacity: fixed: measured rows 8, 16, 24, 32, 48


def plain_rows() -> frozenset:
    """Decode rows that take a plain side stream, ``LOW_ROWS`` included.

    Bitwise; single-GPU sweep vs the stock order: -16.9 / -17.3 / -15.6 / -16.3 / -15.0 / -33.1 us at 64 / 88 / 96 /
    112 / 128 / 144 rows; 145+ unmeasured.
    """
    rows = frozenset(range(64, 145))  # capacity: fixed: measured rows 64, 88, 96, 112, 128, 144
    return (rows | LOW_ROWS) - GREEN_ROWS


PLAIN_ROWS = plain_rows()
_FC_DIM, _HIDDEN = 30720, 6144
_GREEN, _PLAIN = "green", "plain"


def _key(t: torch.Tensor) -> Tuple[int, Tuple[int, ...], Tuple[int, ...]]:
    return (t.data_ptr(), tuple(t.shape), tuple(t.stride()))


def _probes(rows: int, k: int, device: torch.device):
    """A real-scale and a 2^+-12 block-scaled bf16 probe [rows, k] (128-column blocks), seeded."""
    g = torch.Generator(device="cpu").manual_seed(131 * rows + 3)
    x = torch.randn(rows, k, generator=g)
    yield x.to(torch.bfloat16).to(device)
    e = torch.randint(-12, 13, (rows, (k + 127) // 128), generator=g).float()
    yield (x * torch.pow(2.0, e).repeat_interleave(128, dim=1)[:, :k]).to(torch.bfloat16).to(device)


class _NoHookModel:
    _context_kv_gemm = None


_NO_HOOK = _NoHookModel()


class EarlyCtx:
    """The worker / drafter hooks and the one pending projection of the current step."""

    def __init__(self, worker, draft, part, rank) -> None:
        self.worker, self.draft, self.part, self.rank = worker, draft, part, rank
        self.plain = torch.cuda.Stream()
        self.orig_sample = worker.sample_and_accept_draft_tokens
        self.orig_project = draft.project_target_hidden
        self.orig_kv_hook = getattr(draft, "_context_kv_gemm", None)
        self.op = getattr(family_ops(), "minimax_m31_fc_shard_gemm", None)
        self.pending: Optional[Dict] = None
        self.modes: Dict[int, Optional[str]] = {}
        self.logged = set()
        self.taken = 0
        self.step_spec = None

    def _log(self, key, msg) -> None:
        if key not in self.logged:
            self.logged.add(key)
            logger.info(f"[M3.1 DEP] rank {self.rank}: DEP_DRAFT_CTX_EARLY {msg}")

    # ------------------------------------------------------------------------------------------- computation

    def _kv_weight(self):
        d = self.draft
        if d._fused_kv_weight is None:
            d._build_fused_kv_buffers()
        return d._fused_kv_weight, d._fused_kv_bias

    def _stock(self, hs: torch.Tensor, vpfc=None):
        """The stock projection and K/V GEMM (what the drafter runs after the sampling); with ``vpfc`` (DEP_VP_FC)
        the fc runs column-parallel over the node, bit for bit the drafter's fc."""
        from tensorrt_llm._torch.models.modeling_dflash import context_kv_gemm

        if vpfc is not None:
            d = self.draft
            from .ops.node_parallel_fc import m31_node_parallel_fc

            proj = d.hidden_norm(
                m31_node_parallel_fc(hs.to(d.fc.weight.dtype).contiguous(), d.fc.weight, vpfc)
            )
        else:
            proj = self.orig_project(hs)
        w, b = self._kv_weight()
        p = proj if proj.dtype == w.dtype else proj.to(w.dtype)
        if self.orig_kv_hook is not None:
            out = self.orig_kv_hook(p)
            if out is not None:
                return proj, out
        return proj, context_kv_gemm(_NO_HOOK, p, w, b)

    def _pinned(self, hs: torch.Tensor):
        """The same chain with both GEMMs at the full-device cuBLASLt configurations."""
        fc_cfg, kv_cfg = PINS[int(hs.shape[0])]
        d = self.draft
        x = hs.to(d.fc.weight.dtype).contiguous()
        proj = d.hidden_norm(self.op(x, d.fc.weight, list(fc_cfg)))
        w, _ = self._kv_weight()
        p = proj if proj.dtype == w.dtype else proj.to(w.dtype)
        return proj, self.op(p.contiguous(), w, list(kv_cfg))

    def _side(self, mode: str, hs: torch.Tensor, vpfc=None):
        return self._pinned(hs) if mode == _GREEN else self._stock(hs, vpfc)

    def _stream(self, mode: str):
        return self.part.side_stream if mode == _GREEN else self.plain

    def _green_ok(self) -> Optional[str]:
        d = self.draft
        if self.part is None:
            return "no green partition"
        if self.op is None:
            return "minimax_m31_fc_shard_gemm is not built"
        if (
            getattr(d, "_dflash_fc_split", None) is not None
            or getattr(d, "_dflash_fc_shard", None) is not None
        ):
            return "the drafter fc is split / sharded"
        fc = getattr(d, "fc", None)
        w = getattr(fc, "weight", None)
        if w is None or getattr(fc, "bias", None) is not None or w.dtype != torch.bfloat16:
            return "the fc is not a bias-free bf16 linear"
        if tuple(w.shape) != (_HIDDEN, _FC_DIM):
            return f"fc {tuple(w.shape)}"
        kw, kb = self._kv_weight()
        if kb is not None or kw.dtype != torch.bfloat16:
            return "the context K/V GEMM is not a bias-free bf16 linear"
        return None

    def _check(self, mode: str, rows: int, device) -> bool:
        """The side path on its stream equals the stock path on the main stream on both probes."""
        main = torch.cuda.current_stream()
        stream = self._stream(mode)
        try:
            for x in _probes(rows, _FC_DIM, device):
                ref = self._stock(x)
                ev = torch.cuda.Event()
                ev.record(main)
                stream.wait_event(ev)
                with torch.cuda.stream(stream):
                    got = self._side(mode, x)
                main.wait_stream(stream)
                torch.cuda.synchronize()
                if not all(torch.equal(a, b) for a, b in zip(ref, got)):
                    return False
        except RuntimeError as err:
            self._log(
                ("check-err", mode, rows), f"{mode} check at {rows} rows raised: {str(err)[:160]}"
            )
            return False
        return True

    def _mode(self, rows: int, device) -> Optional[str]:
        """The placement of ``rows`` (decided once per row count, outside capture), or None (stock order)."""
        if rows in self.modes:
            return self.modes[rows]
        if torch.cuda.is_current_stream_capturing():
            return None
        mode = None
        why = "row count outside the measured placements"
        if rows in PLAIN_ROWS and self._vp_fc_rows(rows):
            # DEP_VP_FC is a collective: its rows take the plain side stream on every rank (its set-up already
            # checked the fc bit for bit on every rank; the rest of the chain is the stock kernels on one stream).
            self.modes[rows] = _PLAIN
            self._log(("mode", rows), f"{rows} rows: plain (DEP_VP_FC rows, rank-uniform)")
            return _PLAIN
        if rows in GREEN_ROWS:
            why = self._green_ok()
            if why is None and self._check(_GREEN, rows, device):
                mode = _GREEN
            else:
                why = why or "green side outputs not bitwise"
        if mode is None and (rows in PLAIN_ROWS or rows in GREEN_ROWS):
            plain_ok = self._check(_PLAIN, rows, device)
            mode = _PLAIN if plain_ok else None
            if rows in PLAIN_ROWS:
                why = None if plain_ok else "plain side outputs not bitwise"
            elif not plain_ok:
                why = f"{why}; plain side outputs not bitwise"
        self.modes[rows] = mode
        self._log(
            ("mode", rows),
            f"{rows} rows: {mode or 'stock order'}"
            + (
                f" ({self.part.describe()} side, pinned cuBLASLt)"
                if mode == _GREEN
                else (f" ({why})" if why else "")
            ),
        )
        return mode

    # ------------------------------------------------------------------------------------------------- hooks

    def _fork(self, attn_metadata, spec_metadata, where: str) -> None:
        """Fork this step's projection onto its side stream (no-op outside the placements)."""
        self.pending = None
        hs = self._gen_rows(attn_metadata, spec_metadata)
        mode = self._mode(int(hs.shape[0]), hs.device) if hs is not None else None
        if mode is None:
            return
        vpfc = self._vp_fc(int(hs.shape[0]), attn_metadata) if mode == _PLAIN else None
        main = torch.cuda.current_stream()
        stream = self._stream(mode)
        if mode == _PLAIN:
            stream = _ms.stream_for("dctx", int(hs.shape[0]), stream)
        fork = torch.cuda.Event()
        fork.record(main)
        stream.wait_event(fork)
        with torch.cuda.stream(stream):
            proj, kv = self._side(mode, hs, vpfc)
            done = torch.cuda.Event()
            done.record(stream)
        self.pending = dict(
            key=_key(hs), proj=proj, kv=kv, done=done, joined=False, mode=mode, where=where
        )
        self.taken += 1
        captured = torch.cuda.is_current_stream_capturing()
        self._log(
            ("on", captured, mode, where, int(hs.shape[0]) if vpfc is not None else None),
            f"taken at {int(hs.shape[0])} rows on the {mode} side stream, forked at the {where} "
            f"({'captured' if captured else 'eager'})"
            + (", fc column-parallel over the node (DEP_VP_FC)" if vpfc is not None else ""),
        )

    def sample(self, logits, attn_metadata, spec_metadata):
        p = self.pending
        if p is not None and p["where"] == "head" and not p["joined"]:
            hs = self._gen_rows(attn_metadata, spec_metadata)
            if hs is not None and _key(hs) == p["key"]:
                # DEP_DRAFT_CTX_FORK_HEAD: already forked before the target head of this step.
                return self.orig_sample(logits, attn_metadata, spec_metadata)
        self._fork(attn_metadata, spec_metadata, "sampling")
        return self.orig_sample(logits, attn_metadata, spec_metadata)

    # DEP_DRAFT_CTX_FORK_HEAD: the target forward arms the step, the target head forks it.

    def arm(self, spec_metadata) -> None:
        """Called by the target forward before its layers run: the step's spec metadata for ``before_head``."""
        self.step_spec = spec_metadata

    def before_head(self, attn_metadata) -> None:
        """Fork the projection at the start of the target's verify head (once per armed forward)."""
        spec = self.step_spec
        self.step_spec = None
        if spec is not None:
            self._fork(attn_metadata, spec, "head")

    def disarm(self) -> None:
        """Called by the target forward on its way out: join a projection no drafter call consumed, so the
        forward's stream (and a capture) never ends with the side stream unjoined."""
        self.step_spec = None
        p = self.pending
        if p is not None and not p["joined"]:
            self._join()

    def head_override(self, target_processor, inner):
        """The logits processor's head override: ``before_head`` on the target's head call, then ``inner`` (the
        vocabulary-parallel head, or None for the replicated head)."""

        def override(processor, hidden, head, attn_metadata):
            if processor is not target_processor:
                return None if inner is None else inner(processor, hidden, head, attn_metadata)
            rows = (
                int(hidden.shape[0])
                if isinstance(hidden, torch.Tensor) and hidden.dim() == 2
                else -1
            )
            if inner is not None and self.step_spec is not None and rows in FORK_GEMM_ROWS:
                # DEP_DRAFT_CTX_FORK_GEMM: fork once the vocabulary-parallel head's shard GEMM is enqueued; a head
                # call that does not take that path forks before the replicated head instead.
                forked = []

                def after_gemm():
                    forked.append(True)
                    self._log(
                        ("fork-gemm", torch.cuda.is_current_stream_capturing(), rows),
                        f"fork after the target head's shard GEMM at {rows} rows (DEP_DRAFT_CTX_FORK_GEMM)",
                    )
                    self.before_head(attn_metadata)

                out = inner(processor, hidden, head, attn_metadata, after_gemm=after_gemm)
                if not forked:
                    self.before_head(attn_metadata)
                return out
            self.before_head(attn_metadata)
            return None if inner is None else inner(processor, hidden, head, attn_metadata)

        return override

    def _join(self) -> None:
        p = self.pending
        if not p["joined"]:
            main = torch.cuda.current_stream()
            main.wait_event(p["done"])
            if not torch.cuda.is_current_stream_capturing():
                # Eager: the side-stream blocks must not return to the side stream's pool while main still reads them.
                # Under capture a freed block goes back to the side stream's free list of the graph pool, and the
                # side stream allocates nothing else in the step.
                p["proj"].record_stream(main)
                p["kv"].record_stream(main)
            p["joined"] = True

    def project(self, hidden_states: torch.Tensor) -> torch.Tensor:
        p = self.pending
        if p is not None and _key(hidden_states) == p["key"]:
            self._join()
            captured = torch.cuda.is_current_stream_capturing()
            self._log(
                ("used", captured, p["mode"]),
                f"handed the side projection to the drafter at {int(hidden_states.shape[0])} rows from the "
                f"{p['mode']} side stream ({'captured' if captured else 'eager'})",
            )
            return p["proj"]
        return self.orig_project(hidden_states)

    def kv_hook(self, projected: torch.Tensor):
        p = self.pending
        if (
            p is not None
            and p["joined"]
            and projected.data_ptr() == p["proj"].data_ptr()
            and projected.shape == p["proj"].shape
        ):
            kv = p["kv"]
            self.pending = None
            return kv
        return self.orig_kv_hook(projected) if self.orig_kv_hook is not None else None

    def _vp_fc_rows(self, rows: int) -> bool:
        from . import vp_head

        state = vp_head._STATE.get("fc")
        return state is not None and state.takes(rows)

    def _vp_fc(self, rows: int, attn_metadata):
        from . import vp_head

        return vp_head.fc_for(self.draft, rows, attn_metadata)

    def _gen_rows(self, attn_metadata, spec_metadata) -> Optional[torch.Tensor]:
        """The step's captured gen rows (what the worker projects), or None when the step is not a pure decode."""
        if getattr(attn_metadata, "num_contexts", 1) != 0:
            return None
        num_gens = int(getattr(attn_metadata, "num_seqs", 0) or 0)
        per_req = int(getattr(self.worker, "_draft_tokens_per_req", 0) or 0)
        if num_gens <= 0 or per_req <= 0:
            return None
        if not (hasattr(self.draft, "fc") and hasattr(self.draft, "hidden_norm")):
            return None
        get = getattr(spec_metadata, "get_hidden_states", None)
        hs = get(num_gens * per_req) if get is not None else None
        if hs is None or hs.dim() != 2 or int(hs.shape[0]) != num_gens * per_req:
            return None
        return hs.reshape(-1, hs.shape[-1])


def install(worker, draft, rank=None) -> str:
    """Hook the worker's sampling and the drafter's projection / K/V GEMM (before any capture). Returns the engagement
    text. Per rank, no collective: a rank or row count that declines keeps the stock order (same outputs either way)."""
    if worker is None or draft is None or not hasattr(worker, "sample_and_accept_draft_tokens"):
        return "not installed: no DSpark worker / drafter"
    if not hasattr(draft, "project_target_hidden") or not hasattr(draft, "_build_fused_kv_buffers"):
        return "not installed: the drafter has no context projection"
    if not torch.cuda.is_available():
        return "not installed: no CUDA device"
    part, why = None, ""
    if (
        torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        == NUM_SMS
    ):
        from ..ops import green_partition

        try:
            part = green_partition.get(torch.cuda.current_device(), NUM_SMS - SIDE_SMS)
            if not part.disjoint:
                part, why = None, "; green partition overlaps: plain side stream only"
        except (RuntimeError, ValueError, ImportError) as err:
            part, why = None, f"; green partition unavailable ({err}): plain side stream only"
    else:
        why = f"; not a {NUM_SMS}-SM device: plain side stream only"
    hooks = EarlyCtx(worker, draft, part, rank)
    worker.sample_and_accept_draft_tokens = hooks.sample
    draft.project_target_hidden = hooks.project
    draft._context_kv_gemm = hooks.kv_hook
    worker._dep_draft_ctx_early = hooks
    green = (
        f"green {part.describe()} at {sorted(GREEN_ROWS)} rows"
        if part is not None
        else "no green part"
    )
    where = (
        "forked at the target head, after the shard GEMM at "
        f"{min(FORK_GEMM_ROWS)}..{max(FORK_GEMM_ROWS)} rows"
    )
    return f"on ({green}; plain side stream at {min(PLAIN_ROWS)}..{max(PLAIN_ROWS)} rows{why}; {where})"


__all__ = [
    "EarlyCtx",
    "FORK_GEMM_ROWS",
    "GREEN_ROWS",
    "LOW_ROWS",
    "PINS",
    "PLAIN_ROWS",
    "SIDE_SMS",
    "install",
    "plain_rows",
]
