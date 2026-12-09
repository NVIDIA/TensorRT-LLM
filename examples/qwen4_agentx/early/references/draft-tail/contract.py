# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""In-memory A/B/A repeatability, row and actual grouped-layout checks for one mixed MTP tail.

This is a callable diagnostic contract, not a model path or a producer of device results.
The caller supplies observations from the masked draft candidate; no process hooks or I/O.
"""

import contextvars
import functools
import inspect
from contextlib import contextmanager

FRAME = contextvars.ContextVar("draft_tail_frame", default=None)
LABEL = contextvars.ContextVar("draft_tail_arm", default=None)

SHAPE = (7424, 748, 1, 188)  # context rows, generation rows, context requests, total requests
ARMS = ("A", "B", "Aprime")
CANDIDATE = "a7958fc680bf5198aa34e193d6f0be7a1bdcb3142fcd4793be8f76eacfa27d7b"


def require(value, message):
    if not value:
        raise ValueError(message)


def geometry(nc, lens):
    return sum(lens[:nc]), sum(lens[nc:]), nc, len(lens)


def eligible(nc, lens):
    return (
        geometry(nc, lens) == SHAPE
        and all(n > 0 for n in lens[:nc])
        and all(n == 4 for n in lens[nc:])
    )


class OperandChanged(RuntimeError):
    def __init__(self, arm, checks):
        super().__init__("tail operand mutated in " + arm)
        self.arm, self.checks = arm, dict(checks)


def replay_tail(mask, call, retain, unchanged):
    """Call only the supplied tail three times; return B, snapshots and immutability checks."""
    results, checks, served = {}, {}, None
    for arm in ARMS:
        out = call(arm, mask if arm == "B" else None)
        results[arm] = retain(out)
        if arm == "B":
            served = out
        del out
        checks[arm] = unchanged()
        if not checks[arm]:
            raise OperandChanged(arm, checks)
    return served, results, checks


def verdict(row):
    """Independent recheck of the worker's receipt. A/A' always takes precedence over A/B."""
    require(tuple(row["shape"]) == SHAPE and row["kept"] == 749, "not the measured lane signature")
    require(
        row["arms"] == list(ARMS) and row["retained_bytes"] == 749 * 8192 * 2,
        "incomplete tail test",
    )
    require(
        row["sha256"] == CANDIDATE
        and row["forced"] is False
        and row["index_share"] is True
        and row["sm"] == [10, 3]
        and row["breakable_replays"] == [8192]
        and row["physical_trunk_rows"] == 8192
        and row["tp"] == 1
        and row["dtype"] == "torch.bfloat16"
        and row["tail_shapes"] == [[8172, 8192], [8172, 4096], [8172, 4]],
        "wrong live execution",
    )
    hist = row["accepted_gen_hist"]
    require(
        len(hist) == 4 and all(type(n) is int and n >= 0 for n in hist) and sum(hist) == 187,
        "invalid real accepted offsets",
    )
    if not all(row["immutable"][a] for a in ARMS):
        return "IMMUTABILITY_FAILURE"
    stats = row["per_arm"]
    for a in ARMS:
        s = stats[a]
        c, tiles = s["counts"], s["tiles"]
        require(
            len(c) == len(tiles) == 256 and all(type(n) is int and n >= 0 for n in c),
            "expert counts",
        )
        require(
            tiles == [(n + 127) // 128 for n in c] and sum(tiles) == s["device_ntiles"],
            "layout tiles",
        )
        require(c == s["id_counts"], "layout counts do not match actual routed IDs")
    if (
        not row["repeat_bytes_equal"]
        or not row["repeat_routes_equal"]
        or stats["A"] != stats["Aprime"]
    ):
        return "UNSTABLE_CONTROL"
    if not row["candidate_bytes_equal"]:
        return "NUMERIC_MISMATCH"
    for a in ARMS:
        s = stats[a]
        require(
            s["valid_kept"] and s["interior_ok"], "lost retained route or wrong interior sentinel"
        )
        require(sum(s["counts"]) == (749 if a == "B" else 8172) * 8, "wrong assignment count")
    require(row["kept_routes_equal"] and row["mask_exact"], "route/order/mask differs")
    require(stats["B"]["device_ntiles"] < stats["A"]["device_ntiles"], "no live tile reduction")
    return "PASS"


def verify_roster(batch, spec_metadata, md):
    reqs = [*batch.context_requests, *batch.generation_requests]
    require(
        len(batch.context_requests) == 1 and len(reqs) == 188 and not any(q.is_dummy for q in reqs),
        "dummy or promoted physical batch",
    )
    actual = list(spec_metadata.request_ids)
    require(
        len(actual) == len(set(actual)) == 188
        and actual[0] == reqs[0].py_request_id
        and set(actual) == {q.py_request_id for q in reqs},
        "semantic roster differs",
    )
    lens = md.seq_lens[: md.num_seqs].tolist()
    require(
        eligible(md.num_contexts, lens) and spec_metadata.runtime_draft_len == 3, "query lengths"
    )
    return lens


def tail_weights(m):
    # Include the actual parameter views shared by the calls in the byte immutability check.
    return (
        m.o,
        m.mhc_norm,
        m.mhc_first,
        m.mhc_up,
        m.router,
        m.sh_gug,
        m.sh_dn,
        m.experts.fc1_w,
        m.experts.fc1_s,
        m.experts.fc2_w,
        m.experts.fc2_s,
    )


def byte_view(t):
    import torch

    return t.detach().contiguous().view(torch.uint8)


def tape_plan(old):
    """Read the real layout output after its launch and before FC1, without changing any stage."""

    @functools.wraps(old)
    def plan(*args, **kw):
        out, stages = old(*args, **kw)
        arm = LABEL.get()
        if arm is None:
            return out, stages
        import torch

        frame = FRAME.get()
        require(arm not in frame["per_arm"], "multiple grouped calls for one tail")
        q, sf, ids, weights, fc1, _, fc2, _, offset = args[:9]
        require(
            (q.shape, ids.shape, fc1.shape, fc2.shape, offset)
            == ((8172, 2048), (8172, 8), (256, 1024, 2048), (256, 2048, 512), 0),
            "group geometry",
        )
        require(
            q.dtype == fc1.dtype == fc2.dtype == torch.float8_e4m3fn
            and sf.dtype == torch.float32
            and ids.dtype == torch.int32
            and weights.dtype == torch.bfloat16,
            "group dtypes",
        )
        kept, dead = frame["keep"], frame["dead"]
        kept_ids = ids.index_select(0, kept)
        kept_weights = weights.index_select(0, kept)
        valid = (ids >= 0) & (ids < 256)
        h = torch.bincount(ids[valid].long(), minlength=256).tolist()
        stat = {
            "id_counts": h,
            "valid_kept": bool(((kept_ids >= 0) & (kept_ids < 256)).all()),
            "interior_ok": bool((ids[dead] == -1).all()) if arm == "B" else bool(valid[dead].all()),
        }
        frame["routes"][arm] = (kept_ids, byte_view(kept_weights))
        frame["per_arm"][arm] = stat
        require(
            [name for name, _ in stages]
            == ["count", "layout", "permute", "fc1", "act", "fc2", "finalize"],
            "unexpected grouped stage sequence",
        )
        layout = stages[1][1]
        operands = inspect.getclosurevars(layout).nonlocals
        counts, ntiles, groups = (operands[n] for n in ("cnt", "ntiles", "group"))

        def observed_layout():
            layout()
            n = int(ntiles.item())
            require(0 < n <= groups.numel(), "invalid live tile count")
            assigned = groups[:n].long()
            require(
                bool(((assigned >= 0) & (assigned < 256)).all()), "tile assigned outside window"
            )
            stat.update(
                counts=counts.tolist(),
                device_ntiles=n,
                tiles=torch.bincount(assigned, minlength=256).tolist(),
            )

        return out, [stages[0], ("layout", observed_layout), *stages[2:]]

    return plan


def probe_tail(old):
    @functools.wraps(old)
    def tail(core, m, x, attn, inject, padding, *args, **kw):
        frame = FRAME.get()
        if frame is None:
            # Build the input history with ordinary A. The installed patch still computes
            # its real mask at the call site; only the selected invocation consumes it.
            if kw.get("expert_mask") is not None:
                kw = dict(kw, expert_mask=None)
            return old(core, m, x, attn, inject, padding, *args, **kw)
        import torch

        mask = kw.get("expert_mask")
        if mask is None or padding is not None or args or len(kw) != 1:
            raise ValueError("candidate path not taken")
        require(
            (x.shape, attn.shape, inject.shape) == ((8172, 8192), (8172, 4096), (8172, 4)),
            "tail geometry",
        )
        require(all(t.dtype == torch.bfloat16 for t in (x, attn, inject)), "tail precision")
        md = frame["metadata"]
        cr, gen, nc, b = SHAPE
        md_lens = md.seq_lens_cuda[:b].long()
        require(md_lens.tolist() == frame["lens"], "stale device lengths")
        idx = md.qsa_req_idx_per_token[: len(x)].long()
        expected = torch.repeat_interleave(
            torch.arange(b, device=x.device), md_lens, output_size=len(x)
        )
        require(torch.equal(idx, expected), "packed row owners do not match lengths")
        ends = md_lens[:nc].cumsum(0) - 1
        keep = torch.cat([ends, torch.arange(cr, cr + gen, device=x.device)])
        dead = torch.ones(len(x), device=x.device, dtype=torch.bool)
        dead[keep] = False
        require(
            mask.dtype == torch.bool
            and mask.shape == (len(x), 1)
            and torch.equal(dead, mask[:, 0]),
            "mask dropped a retained row or kept an interior row",
        )
        slot = core._draft_bound.share_slot
        require(
            slot in md.qsa_shared_topk_captured_slots
            and md.qsa_block_table is md.qsa_draft_block_table,
            "IndexShare capture or draft page-table bind missing",
        )
        acc = md.qsa_mtp_num_accepted[nc:b].long()
        require(bool(((acc >= 1) & (acc <= 4)).all()), "invalid actual accepted counts")
        receipt = frame["receipt"]
        receipt.update(
            kept=len(keep),
            accepted_gen_hist=torch.bincount(acc, minlength=5)[1:].tolist(),
            mask_exact=True,
            tail_shapes=[list(t.shape) for t in (x, attn, inject)],
            cap_slot=int(slot),
            dtype=str(x.dtype),
        )
        frame.update(keep=keep, dead=dead)
        operands = (
            x,
            attn,
            inject,
            mask,
            *tail_weights(m),
            core._hc_norm_w1[m.mhc_norm.data_ptr()],
        )
        original = [byte_view(t).clone() for t in operands]

        def call(arm, expert_mask):
            token = LABEL.set(arm)
            try:
                out = old(core, m, x, attn, inject, padding, expert_mask=expert_mask)
                require(out.shape == x.shape and out.dtype == x.dtype, "tail result layout")
                return out
            finally:
                LABEL.reset(token)

        try:
            served, results, immutable = replay_tail(
                mask,
                call,
                lambda out: byte_view(out.index_select(0, keep)),
                lambda: all(torch.equal(s, byte_view(t)) for s, t in zip(original, operands)),
            )
        except OperandChanged as exc:
            receipt.update(status="IMMUTABILITY_FAILURE", arm=exc.arm, immutable=exc.checks)
            raise
        routes = frame["routes"]
        require(set(routes) == set(ARMS), "missing grouped expert invocation")

        def eq_route(arm):
            return all(torch.equal(s, t) for s, t in zip(routes["A"], routes[arm]))

        receipt.update(
            arms=list(ARMS),
            immutable=immutable,
            per_arm=frame["per_arm"],
            retained_bytes=results["A"].numel(),
            repeat_bytes_equal=torch.equal(results["A"], results["Aprime"]),
            candidate_bytes_equal=torch.equal(results["A"], results["B"]),
            repeat_routes_equal=eq_route("Aprime"),
            kept_routes_equal=eq_route("B"),
        )
        receipt["status"] = verdict(receipt)
        require(receipt["status"] == "PASS", receipt["status"])
        return served

    return tail


@contextmanager
def comparison_frame(metadata, lengths, receipt):
    """Scope the plan/tail callables to one already-qualified, unscored mixed batch.

    The caller supplies the real model/worker metadata, validated roster and receipt identity.
    Pass the ordinary grouped-plan and tail functions to tape_plan() and probe_tail(); the
    wrappers are local callables, not global hooks. No KV stores or sampler calls are repeated.
    The receipt is populated in memory; nothing here installs a service observer or writes files.
    """
    state = dict(metadata=metadata, lens=lengths, receipt=receipt, per_arm={}, routes={})
    token = FRAME.set(state)
    try:
        yield
    finally:
        FRAME.reset(token)
