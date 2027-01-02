# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM90 Triton replay decode against its FP64 references, over multi-step drafts.

Two levels: the replay GDP step (``gdp.gdp_replay``) against ``reference.replay_step``, and the whole
op (``op.gdp_conv_replay``: conv, replay, gated norm) against ``reference.conv_replay_step``. Every step
is checked on the kernels' own pre-step rings, conv state and checkpoint (the reference reads the same
bytes), so the bands bound one step's error. The trackers then advance by a random accepted count,
which walks the history through partial acceptance, flush steps and bank flips. The CPU tests cover
the sm_90 opt-in and its admission table, the backend selection and the op wrapper's routing.
"""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modules.nemotron_shortcut import _gdp_replay_sm90 as sm90
from tensorrt_llm._torch.modules.nemotron_shortcut import gdp_replay_state as replay_state
from tensorrt_llm._torch.modules.nemotron_shortcut._gdp_replay_sm90 import op as sm90_op
from tensorrt_llm._torch.modules.nemotron_shortcut._gdp_replay_sm90 import reference as ref

DK, DV, NU = 128, 64, 3
C_HEAD = NU * (DV + DK) + DK
SCALE = DK**-0.5
EPS = 1e-6
# Bands. out: |error| over the max |value| of its 64-value row, in units of 2^-8 (BF16 ulps);
# U, K, Q, V: the same per row in units of 2^-11 (FP16 ulps; they are stored FP16); fold: over the
# max of the head's [64, 128] checkpoint, in units of 2^-11; g: absolute plus relative.
OUT_MAX, OUT_RMS = 2.0, 0.25
U_MAX, U_RMS = 2.0, 0.25
FOLD_MAX = 0.05
G_ABS = 1e-5
# The whole op: conv outputs round once from FP32 here and once from FP64 in the reference, so a value
# can land on the other FP16 neighbour (one unit), which the replay and the norm carry along. Its
# outputs are BF16 and its U FP16, whose rounding alone has an RMS near 0.2 of these units, so the
# RMS gates bound the excess over that floor (the reference's own rounding to the stored dtype).
OP_OUT_MAX, OP_OUT_RMS_EXCESS = 3.0, 0.1
OP_ROW_MAX = 2.0
OP_U_MAX, OP_U_RMS_EXCESS = 3.0, 0.1

CELLS = (
    dict(why="T6 draft with a padding row, block_v 32", batch=3, tokens=6, heads=4, block_v=32),
    dict(why="shortest draft T2, block_v 64", batch=2, tokens=2, heads=2, block_v=64),
    dict(
        why="widest draft T8, accept-all steps reach P = 16 at the flush",
        batch=2,
        tokens=8,
        heads=2,
        block_v=32,
        accept="all",
    ),
    dict(
        why="T3 with flush_min 3 (frequent flushes), block_v 16",
        batch=2,
        tokens=3,
        heads=2,
        block_v=16,
        flush_min=3,
    ),
    dict(why="warm single-token T1", batch=2, tokens=1, heads=2, block_v=32),
    dict(why="T5 on rings sized for T8 (S = 16)", batch=2, tokens=5, heads=2, block_v=32, slots=16),
    dict(
        why="rows shorter than T (valid_len < T)",
        batch=3,
        tokens=7,
        heads=2,
        block_v=32,
        short=True,
    ),
    dict(why="decay at the -5 clamp", batch=2, tokens=6, heads=2, block_v=32, decay="strong"),
    dict(why="decay near 1 (long memory)", batch=2, tokens=6, heads=2, block_v=32, decay="weak"),
    dict(
        why="null_block_id 0 marks slot 0 as padding",
        batch=3,
        tokens=4,
        heads=2,
        block_v=32,
        null_block_id=0,
    ),
    dict(
        why="block-inverse solve, T8 and a padding row",
        batch=3,
        tokens=8,
        heads=2,
        block_v=32,
        solve="inverse",
    ),
    dict(
        why="block-inverse solve on a 16-row panel",
        batch=2,
        tokens=4,
        heads=2,
        block_v=64,
        solve="inverse",
    ),
    dict(
        why="correlated keys, beta near 1, decay near 1 (forward solve)",
        batch=2,
        tokens=8,
        heads=2,
        block_v=32,
        keys="correlated",
        decay="weak",
    ),
    dict(
        why="correlated keys, beta near 1, decay near 1 (inverse solve)",
        batch=2,
        tokens=8,
        heads=2,
        block_v=32,
        keys="correlated",
        decay="weak",
        solve="inverse",
    ),
    dict(
        why="B x H = 65,560 items, over the 65,535 blocks of a grid's y, every row padding",
        batch=1639,
        tokens=1,
        heads=40,
        block_v=64,
        idle=True,
    ),
)

OP_CELLS = (
    dict(why="T6, 4 heads, padding row, norm in the epilogue", batch=3, tokens=6, heads=4),
    dict(
        why="T2 on the minimal conv ring (R_c = T + 2), flush_min 3, standalone norm",
        batch=2,
        tokens=2,
        heads=2,
        conv_rows=4,
        flush_min=3,
        placement="standalone",
    ),
    dict(why="T8, 8 heads, inverse solve", batch=2, tokens=8, heads=8, solve="inverse"),
    dict(
        why="T1 without a decay bound, flush_min 3",
        batch=2,
        tokens=1,
        heads=2,
        flush_min=3,
        lower_bound=None,
    ),
    dict(
        why="T3, flush_min 3, null_block_id 0, R_c 5",
        batch=3,
        tokens=3,
        heads=2,
        flush_min=3,
        null_block_id=0,
        conv_rows=5,
    ),
    dict(
        why="T5 on T8-sized rings (S 16, R_c 12)",
        batch=2,
        tokens=5,
        heads=2,
        slots=16,
        conv_rows=12,
    ),
    dict(
        why="rows shorter than T, standalone norm, eps 0",
        batch=3,
        tokens=7,
        heads=2,
        short=True,
        placement="standalone",
        eps=0.0,
    ),
    dict(why="raw readouts (no gated norm)", batch=2, tokens=4, heads=2, norm=False),
    dict(
        why="T6, 4 heads, log decays past the -5 lower bound (the conv clamps them)",
        batch=3,
        tokens=6,
        heads=4,
        a_log=2.0,
    ),
)


def _gates(shape, regime, generator, device):
    raw = torch.randn(shape, generator=generator, device=device)
    if regime == "strong":
        return -5.0 + 0.01 * raw.abs()
    if regime == "weak":
        return -1e-3 * raw.abs()
    return (-0.6 * torch.nn.functional.softplus(raw)).clamp_min(-5.0)


def _unit_rows(x):
    return x / x.square().sum(-1, keepdim=True).sqrt()


def _units(got, want, unit, dims):
    scale = want.abs().amax(dim=dims, keepdim=True).clamp_min(1e-30)
    return (got.double() - want).abs() / scale / unit


def _finite(errors):
    """The errors, checked finite first: max(worst, nan) keeps worst, so a NaN would pass a band."""
    assert torch.isfinite(errors).all(), "non-finite error values"
    return errors


def _stats(parts):
    cat = _finite(torch.cat([x.flatten() for x in parts]))
    return float(cat.max()), float(cat.square().mean().sqrt())


def _workspace(tokens, batch, heads, device):
    """A 128-B aligned workspace of workspace_bytes(T, B, H) (CPU allocations align to 64 B only)."""
    need = sm90.workspace_bytes(tokens, batch, heads)
    raw = torch.empty(need + 128, dtype=torch.uint8, device=device)
    offset = (-raw.data_ptr()) % 128
    return raw[offset : offset + need]


class _Rings:
    """One layer's checkpoint, rings and trackers (the replay state of a few requests)."""

    def __init__(self, cell, device, seed):
        self.cell = cell
        self.batch, self.tokens, self.heads = cell["batch"], cell["tokens"], cell["heads"]
        self.bank_slots = cell.get("slots", 8 + self.tokens)
        self.flush_min = cell.get("flush_min", 9)
        self.null_block_id = cell.get("null_block_id", -1)
        self.device = device
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.host_gen = torch.Generator().manual_seed(seed)
        # The rows of an idle cell are all padding and never touch the pool, so it stays small.
        pool = 2 if cell.get("idle") else self.batch + 2
        h, s = self.heads, self.bank_slots
        self.state = 0.2 * torch.randn(pool, h, DV, DK, generator=self.gen, device=device)
        # Stale ring contents, which a correct step never reads.
        self.k_ring = torch.randn(pool, h, 2, s, NU, DK, generator=self.gen, device=device).half()
        self.u_ring = torch.randn(pool, h, 2, s, NU, DV, generator=self.gen, device=device).half()
        self.g_ring = -torch.rand(pool, h, 2, s, generator=self.gen, device=device)
        # Distinct live slots; a third row is padding (slot null_block_id).
        if cell.get("idle"):
            slots = [self.null_block_id] * self.batch
        else:
            first = 1 if self.null_block_id == 0 else 0
            slots = list(range(first + 1, first + 1 + self.batch))
            if self.batch > 2:
                slots[-1] = self.null_block_id
        self.slots = torch.tensor(slots, dtype=torch.int32, device=device)
        self.hist_len = torch.zeros(self.batch, dtype=torch.int32, device=device)
        self.bank = torch.zeros(self.batch, dtype=torch.int32, device=device)
        self.valid_len = torch.full((self.batch,), self.tokens, dtype=torch.int32, device=device)

    def live_rows(self):
        return [r for r in range(self.batch) if int(self.slots[r]) > self.null_block_id]

    def append_at(self, r):
        entries, bank = int(self.hist_len[r]), int(self.bank[r])
        return (1 - bank, 0) if entries >= self.flush_min else (bank, entries)

    def draw_lengths(self):
        if self.cell.get("short"):
            lengths = torch.randint(1, self.tokens + 1, (self.batch,), generator=self.host_gen)
            self.valid_len.copy_(lengths.to(torch.int32))

    def advance(self, accept=None):
        """gdp_replay_kernels.advance on the host: commit 1..n tokens of every live row."""
        flushed = []
        for r in self.live_rows():
            n = int(self.valid_len[r])
            taken = (
                n
                if accept == "all"
                else int(torch.randint(1, n + 1, (1,), generator=self.host_gen))
            )
            entries = int(self.hist_len[r])
            if entries >= self.flush_min:
                self.bank[r] = 1 - self.bank[r]
                flushed.append((r, entries))
                entries = 0
            self.hist_len[r] = entries + taken
        return flushed

    def check_untouched(self, before, written_k):
        """Slots of no live row, the U / g rows not appended and (without a flush) the checkpoint
        keep their bytes; the K ring changes only where ``written_k`` says."""
        state0, k0, u0, g0 = before[:4]
        live_slots = {int(self.slots[r]) for r in self.live_rows()}
        for s in range(self.state.shape[0]):
            if s not in live_slots:
                assert torch.equal(self.state[s], state0[s]) and torch.equal(self.u_ring[s], u0[s])
                assert torch.equal(self.g_ring[s], g0[s]) and torch.equal(self.k_ring[s], k0[s])
        for r in self.live_rows():
            slot = int(self.slots[r])
            bank, first = self.append_at(r)
            n = int(self.valid_len[r])
            written = torch.zeros(self.u_ring.shape[2:4], dtype=torch.bool, device=self.device)
            written[bank, first : first + n] = True
            assert torch.equal(self.u_ring[slot][:, ~written], u0[slot][:, ~written])
            assert torch.equal(self.g_ring[slot][:, ~written], g0[slot][:, ~written])
            if written_k:
                assert torch.equal(self.k_ring[slot][:, ~written], k0[slot][:, ~written])
            else:
                assert torch.equal(self.k_ring[slot], k0[slot]), "the replay never writes K"
            if int(self.hist_len[r]) < self.flush_min:
                assert torch.equal(self.state[slot], state0[slot]), "no flush, no checkpoint store"


class _Replay(_Rings):
    """The replay GDP step alone, fed FP16 Q / K / V and FP32 gates directly."""

    def inputs(self):
        b, t, h, g, dev = self.batch, self.tokens, self.heads, self.gen, self.device
        q = (_unit_rows(torch.randn(b, t, h, DK, generator=g, device=dev)) * SCALE).half()
        k = torch.randn(b, t, h, NU, DK, generator=g, device=dev)
        logits = torch.randn(b, t, h, NU, generator=g, device=dev)
        if self.cell.get("keys") == "correlated":
            # Nearly one key per head and beta near 1: the solve's A has entries near 1 and its
            # inverse needs cancellation (a power-series inverse loses all precision here).
            k = torch.randn(b, 1, h, 1, DK, generator=g, device=dev) + 0.05 * k
            logits = logits + 3.0
        k = _unit_rows(k).half()
        v = (0.5 * torch.randn(b, t, h, NU, DV, generator=g, device=dev)).half()
        la = _gates((b, t, h), self.cell.get("decay"), g, dev)
        beta = torch.sigmoid(logits)
        self.draw_lengths()
        return q, k, v, la, beta

    def write_k(self, k):
        """The conv's K-ring stores of the step's tokens (the append slots of live rows)."""
        for r in self.live_rows():
            slot, n = int(self.slots[r]), int(self.valid_len[r])
            bank, first = self.append_at(r)
            self.k_ring[slot, :, bank, first : first + n] = k[r, :n].transpose(0, 1)

    def snapshot(self):
        return [t.clone() for t in (self.state, self.k_ring, self.u_ring, self.g_ring)]

    def step(self, q, v, la, beta, out=None, block_v=32, solve="forward"):
        return sm90.gdp_replay(
            q,
            v,
            la,
            beta,
            self.state,
            self.k_ring,
            self.u_ring,
            self.g_ring,
            self.slots,
            self.hist_len,
            self.bank,
            self.valid_len,
            flush_min=self.flush_min,
            out=out,
            null_block_id=self.null_block_id,
            block_v=block_v,
            solve=solve,
        )


def _check_replay_outputs(rings, result, out, u_parts, out_parts):
    """Appended U, g and folds against the reference step; returns the worst g and fold values."""
    worst_g = worst_fold = 0.0
    for r in range(rings.batch):
        slot = int(rings.slots[r])
        if slot <= rings.null_block_id:
            assert not out[r].any(), "padding rows hold +0"
            continue
        n = int(rings.valid_len[r])
        bank, first = result.append_bank[r], result.append_slot[r]
        out_parts.append(r)
        assert not out[r, n:].any(), "rows of tokens >= valid_len hold +0"
        got_u = rings.u_ring[slot, :, bank, first : first + n].transpose(0, 1)
        u_parts.append(_units(got_u.double(), result.u[r, :n], 2.0**-11, (-1,)))
        got_g = rings.g_ring[slot, :, bank, first : first + n].transpose(0, 1).double()
        want_g = result.g[r, :n]
        g_err = _finite((got_g - want_g).abs() / (1.0 + 0.1 * want_g.abs()))
        worst_g = max(worst_g, float(g_err.max()))
        if result.flush[r]:
            fold = _units(rings.state[slot].double(), result.fold[r], 2.0**-11, (-2, -1))
            worst_fold = max(worst_fold, float(_finite(fold).max()))
    return worst_g, worst_fold


def _run_cell(cell, device, steps=12, seed=7):
    """Drive one replay cell for ``steps`` steps; returns the worst values and the flush count."""
    replay = _Replay(cell, device, seed=seed)
    worst = dict(out=0.0, out_rms=0.0, u=0.0, u_rms=0.0, fold=0.0, g=0.0)
    flushes = 0
    for _ in range(steps):
        q, k, v, la, beta = replay.inputs()
        replay.write_k(k)
        before = replay.snapshot()
        out = torch.full(
            (replay.batch, replay.tokens, replay.heads, DV), float("nan"), device=device
        )
        replay.step(q, v, la, beta, out, cell["block_v"], cell.get("solve", "forward"))
        if cell.get("idle"):
            # No live row: the grid launches, every out row holds +0, no ring or checkpoint changes.
            assert not out.any(), "padding rows hold +0"
            replay.check_untouched(before, written_k=False)
            break
        result = ref.replay_step(
            q,
            v,
            la,
            beta,
            *before,
            replay.slots,
            replay.hist_len,
            replay.bank,
            replay.valid_len,
            flush_min=replay.flush_min,
            null_block_id=replay.null_block_id,
        )
        rows, u_parts = [], []
        worst_g, worst_fold = _check_replay_outputs(replay, result, out, u_parts, rows)
        replay.check_untouched(before, written_k=False)
        if rows:
            out_max, out_rms = _stats(
                [
                    _units(
                        out[r, : int(replay.valid_len[r])].double(),
                        result.out[r, : int(replay.valid_len[r])],
                        2.0**-8,
                        (-1,),
                    )
                    for r in rows
                ]
            )
            u_max, u_rms = _stats(u_parts)
            step_worst = dict(
                out=out_max, out_rms=out_rms, u=u_max, u_rms=u_rms, fold=worst_fold, g=worst_g
            )
            for key, value in step_worst.items():
                worst[key] = max(worst[key], value)
        flushes += sum(result.flush[r] for r in replay.live_rows())
        replay.advance(cell.get("accept"))
    return worst, flushes


class _Op(_Rings):
    """The whole op: in_proj rows in, normalized outputs out, conv state in its ring."""

    def __init__(self, cell, device, seed):
        super().__init__(cell, device, seed)
        h, pool = self.heads, self.batch + 2
        self.conv_rows = cell.get("conv_rows", sm90.conv_state_rows(self.tokens))
        self.lower_bound = cell.get("lower_bound", -5.0)
        self.norm = cell.get("norm", True)
        self.placement = cell.get("placement")
        self.eps = cell.get("eps", EPS)
        self.solve = cell.get("solve", "forward")
        g, dev = self.gen, device
        self.conv_state = (
            0.3 * torch.randn(pool, self.conv_rows, C_HEAD * h, generator=g, device=dev)
        ).bfloat16()
        self.conv_weight = (0.3 * torch.randn(C_HEAD * h, 4, generator=g, device=dev)).bfloat16()
        # (A_log; dt_bias). Log decays are -exp(A_log) softplus(a + dt_bias), about -0.4 at the
        # default A_log -0.5; the cells with a_log 2 put a part of them below the lower bound.
        self.gate_params = torch.stack(
            (
                0.3 * torch.randn(h, generator=g, device=dev) + cell.get("a_log", -0.5),
                0.3 * torch.randn(h, generator=g, device=dev),
            )
        ).contiguous()
        self.norm_weight = (1.0 + 0.1 * torch.randn(DV * h, generator=g, device=dev)).bfloat16()
        self.ring_start = torch.randint(
            0, self.conv_rows, (self.batch,), generator=self.host_gen, dtype=torch.int32
        ).to(device)

    def inputs(self):
        rows, h = self.batch * self.tokens, self.heads
        proj = (
            0.5
            * torch.randn(
                rows, DV * h + C_HEAD * h + (NU + 1) * h, generator=self.gen, device=self.device
            )
        ).bfloat16()
        self.draw_lengths()
        # The gates of padding rows and of tokens >= valid_len are NaN: their out rows stay +0.
        live = torch.zeros(self.batch, self.tokens, dtype=torch.bool, device=self.device)
        for r in self.live_rows():
            live[r, : int(self.valid_len[r])] = True
        proj[:, : DV * h][~live.flatten()] = float("nan")
        z = proj[:, : DV * h]
        x = proj[:, DV * h : DV * h + C_HEAD * h]
        ab = proj[:, DV * h + C_HEAD * h :]
        return z, x, ab

    def snapshot(self):
        return [
            t.clone() for t in (self.state, self.k_ring, self.u_ring, self.g_ring, self.conv_state)
        ]

    def step(self, z, x, ab, workspace):
        out = torch.full(
            (self.batch, self.tokens, self.heads, DV), float("nan"), device=self.device
        )
        return sm90.gdp_conv_replay(
            x,
            ab,
            self.conv_weight,
            self.conv_state,
            self.slots,
            self.gate_params,
            self.state,
            self.k_ring,
            self.u_ring,
            self.g_ring,
            self.slots,
            self.ring_start,
            self.hist_len,
            self.valid_len,
            None,
            scale=SCALE,
            flush_min=self.flush_min,
            out=out.bfloat16(),
            zero_inactive_out=True,
            hist_bank=self.bank,
            null_block_id=self.null_block_id,
            workspace=workspace,
            gated_norm=(z, self.norm_weight, self.eps) if self.norm else None,
            gated_norm_placement=self.placement,
            lower_bound=self.lower_bound,
            solve=self.solve,
        )

    def advance(self, accept=None):
        for r, entries in super().advance(accept):
            self.ring_start[r] = (int(self.ring_start[r]) + entries) % self.conv_rows


def _run_op_cell(cell, device, steps=8, seed=13):
    """Drive one op cell; returns the worst values (per name) and the flush count."""
    op = _Op(cell, device, seed=seed)
    worst = dict(
        out=0.0, out_rms=0.0, k=0.0, q=0.0, v=0.0, gates=0.0, u=0.0, u_rms=0.0, fold=0.0, g=0.0
    )
    worst.update(out_rms_excess=-1.0, u_rms_excess=-1.0)
    flushes = clamped = 0
    for _ in range(steps):
        z, x, ab = op.inputs()
        before = op.snapshot()
        workspace = _workspace(op.tokens, op.batch, op.heads, device)
        out = op.step(z, x, ab, workspace)
        result = ref.conv_replay_step(
            x,
            ab,
            op.conv_weight,
            before[4],
            op.slots,
            op.gate_params,
            before[0],
            before[1],
            before[2],
            before[3],
            op.slots,
            op.ring_start,
            op.hist_len,
            op.valid_len,
            scale=SCALE,
            hist_bank=op.bank,
            flush_min=op.flush_min,
            null_block_id=op.null_block_id,
            gated_norm=(z, op.norm_weight, op.eps) if op.norm else None,
            lower_bound=op.lower_bound,
        )
        q_buf, v_buf, la_buf, beta_buf = sm90_op._workspace_views(
            workspace, op.batch, op.tokens, op.heads
        )
        rows, u_parts = [], []
        worst_g, worst_fold = _check_replay_outputs(op, result.step, out, u_parts, rows)
        op.check_untouched(before, written_k=True)
        conv0 = before[4]
        written = torch.zeros(op.conv_state.shape[:2], dtype=torch.bool, device=device)
        parts = dict(out=[], k=[], q=[], v=[], out_floor=[], u_floor=[])
        for r in rows:
            n, slot = int(op.valid_len[r]), int(op.slots[r])
            line, ring_rows, x_rows = result.conv.rows[r]
            for t, row in enumerate(ring_rows):
                written[line, row] = True
                assert torch.equal(op.conv_state[line, row], x_rows[t]), "conv-state rows hold x"
            want = result.out[r, :n]
            parts["out"].append(_units(out[r, :n].double(), want, 2.0**-8, (-1,)))
            parts["out_floor"].append(_units(want.to(out.dtype).double(), want, 2.0**-8, (-1,)))
            want_u = result.step.u[r, :n]
            parts["u_floor"].append(_units(want_u.half().double(), want_u, 2.0**-11, (-1,)))
            bank, first = result.step.append_bank[r], result.step.append_slot[r]
            got_k = op.k_ring[slot, :, bank, first : first + n].transpose(0, 1)
            parts["k"].append(_units(got_k.double(), result.conv.k[r, :n], 2.0**-11, (-1,)))
            parts["q"].append(_units(q_buf[r, :n].double(), result.conv.q[r, :n], 2.0**-11, (-1,)))
            parts["v"].append(_units(v_buf[r, :n].double(), result.conv.v[r, :n], 2.0**-11, (-1,)))
            gates = torch.cat(
                (
                    (
                        (la_buf[r, :n].double() - result.conv.log_alpha[r, :n]).abs()
                        / (1e-6 + result.conv.log_alpha[r, :n].abs())
                    ).flatten(),
                    (beta_buf[r, :n].double() - result.conv.beta[r, :n]).abs().flatten(),
                )
            )
            worst["gates"] = max(worst["gates"], float(_finite(gates).max()))
            if op.lower_bound is not None:
                clamped += int((result.conv.log_alpha[r, :n] == op.lower_bound).sum())
        assert torch.equal(op.conv_state[~written], conv0[~written]), (
            "other conv-state rows keep their bytes"
        )
        if rows:
            out_max, out_rms = _stats(parts["out"])
            worst["out"] = max(worst["out"], out_max)
            worst["out_rms"] = max(worst["out_rms"], out_rms)
            worst["out_rms_excess"] = max(
                worst["out_rms_excess"], out_rms - _stats(parts["out_floor"])[1]
            )
            for key in ("k", "q", "v"):
                worst[key] = max(worst[key], _stats(parts[key])[0])
            u_max, u_rms = _stats(u_parts)
            worst["u"], worst["u_rms"] = max(worst["u"], u_max), max(worst["u_rms"], u_rms)
            worst["u_rms_excess"] = max(worst["u_rms_excess"], u_rms - _stats(parts["u_floor"])[1])
            worst["fold"], worst["g"] = max(worst["fold"], worst_fold), max(worst["g"], worst_g)
        flushes += sum(result.step.flush[r] for r in op.live_rows())
        op.advance(cell.get("accept"))
    if "a_log" in cell:
        assert clamped > 0, "no log decay of the trajectory reached the lower bound"
    return worst, flushes


# sm_90 only: no other GPU selects this backend.
_SM90_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="the SM90 replay kernels are selected on sm_90 GPUs only",
)


@_SM90_ONLY
@pytest.mark.parametrize("cell", CELLS, ids=lambda c: c["why"])
def test_gdp_replay_steps_match_reference(cell):
    worst, flushes = _run_cell(cell, torch.device("cuda"))
    print(f"gdp_replay[{cell['why']}] worst={worst} flushes={flushes}")
    assert flushes > 0 or cell.get("idle"), "the trajectory never flushed"
    assert worst["out"] <= OUT_MAX and worst["out_rms"] <= OUT_RMS, worst
    assert worst["u"] <= U_MAX and worst["u_rms"] <= U_RMS, worst
    assert worst["fold"] <= FOLD_MAX and worst["g"] <= G_ABS, worst


@_SM90_ONLY
@pytest.mark.parametrize("cell", OP_CELLS, ids=lambda c: c["why"])
def test_gdp_conv_replay_steps_match_reference(cell):
    worst, flushes = _run_op_cell(cell, torch.device("cuda"))
    print(f"gdp_conv_replay[{cell['why']}] worst={worst} flushes={flushes}")
    assert flushes > 0, "the trajectory never flushed"
    assert worst["out"] <= OP_OUT_MAX and worst["out_rms_excess"] <= OP_OUT_RMS_EXCESS, worst
    assert max(worst["k"], worst["q"], worst["v"]) <= OP_ROW_MAX and worst["gates"] <= 1e-5, worst
    assert worst["u"] <= OP_U_MAX and worst["u_rms_excess"] <= OP_U_RMS_EXCESS, worst
    assert worst["fold"] <= FOLD_MAX and worst["g"] <= G_ABS, worst


@pytest.mark.cpu_only
@pytest.mark.parametrize("tokens,flush_min", [(6, 9), (3, 3), (1, 9), (8, 9)])
def test_replay_reference_tracks_the_recurrence(tokens, flush_min):
    """With FP64 rings and checkpoint, replay steps plus commits are the plain recurrence."""
    gen = torch.Generator().manual_seed(3)
    f64 = dict(dtype=torch.float64)
    heads, batch, s = 2, 2, 8 + tokens
    state = 0.2 * torch.randn(batch, heads, DV, DK, generator=gen, **f64)
    k_ring = torch.zeros(batch, heads, 2, s, NU, DK, **f64)
    u_ring = torch.zeros(batch, heads, 2, s, NU, DV, **f64)
    g_ring = torch.zeros(batch, heads, 2, s, **f64)
    slots = torch.arange(batch, dtype=torch.int32)
    hist_len = torch.zeros(batch, dtype=torch.int32)
    bank = torch.zeros(batch, dtype=torch.int32)
    valid_len = torch.full((batch,), tokens, dtype=torch.int32)
    exact = state.clone()
    flushes = 0
    for _ in range(10):
        q = _unit_rows(torch.randn(batch, tokens, heads, DK, generator=gen, **f64))
        k = _unit_rows(torch.randn(batch, tokens, heads, NU, DK, generator=gen, **f64))
        v = torch.randn(batch, tokens, heads, NU, DV, generator=gen, **f64)
        la = -torch.rand(batch, tokens, heads, generator=gen, **f64)
        beta = torch.rand(batch, tokens, heads, NU, generator=gen, **f64)
        for r in range(batch):
            entries, b = int(hist_len[r]), int(bank[r])
            b, first = (1 - b, 0) if entries >= flush_min else (b, entries)
            k_ring[r, :, b, first : first + tokens] = k[r].transpose(0, 1)
        result = ref.replay_step(
            q,
            v,
            la,
            beta,
            state,
            k_ring,
            u_ring,
            g_ring,
            slots,
            hist_len,
            bank,
            valid_len,
            flush_min=flush_min,
        )
        ref.commit(result, state, k_ring, u_ring, g_ring, slots, valid_len)
        for r in range(batch):
            want_out, want_states = ref.recurrence_step(exact[r], q[r], k[r], v[r], la[r], beta[r])
            torch.testing.assert_close(result.out[r], want_out, rtol=1e-12, atol=1e-12)
            taken = int(torch.randint(1, tokens + 1, (1,), generator=gen))
            exact[r] = want_states[taken - 1]
            entries = int(hist_len[r])
            if entries >= flush_min:
                flushes += 1
                bank[r] = 1 - bank[r]
                entries = 0
            hist_len[r] = entries + taken
            b = int(bank[r])
            rebuilt, _ = ref.rebuild(
                state[r], k_ring[r, :, b], u_ring[r, :, b], g_ring[r, :, b], int(hist_len[r])
            )
            torch.testing.assert_close(rebuilt, exact[r], rtol=1e-12, atol=1e-12)
    assert flushes > 0


def _shortcut_config():
    """A two-layer text config whose GDP geometry the replay kernels support (8 heads)."""
    from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig

    return NemotronShortcutTextConfig(
        layer_types=["linear_attention", "shortcut_moe_attn"],
        architectures=[NemotronShortcutTextConfig.causal_lm_architecture],
        dtype=torch.bfloat16,
        head_dim=64,
        index_topk=32,
        index_head_dim=128,
        gdp_num_heads=8,
        gdp_num_groups=8,
        gdp_num_householder=3,
        gdp_head_dim=64,
        gdp_key_head_dim=128,
        gdp_conv_kernel=4,
    )


def _load_before_cuda_stubs():
    """Load what replay resolution imports lazily, before a test stubs torch.cuda: some of those
    modules probe the GPU when they load (through Triton's active driver), and would read the
    stubs instead."""
    from tensorrt_llm._torch.pyexecutor import config_utils  # noqa: F401
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig

    assert MTPDecodingConfig(max_draft_len=1).spec_dec_mode is not None
    replay_state.get_gdp_replay_kernels()


def _replay_inputs():
    """Call before stubbing torch.cuda (_load_before_cuda_stubs)."""
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig, MTPDecodingConfig
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    _load_before_cuda_stubs()
    quant_configs = {
        "nvfp4": QuantConfig(quant_algo=QuantAlgo.MIXED_PRECISION),
        "mxfp8": QuantConfig(quant_algo=QuantAlgo.MXFP8),
        "bf16": QuantConfig(),
        None: None,
    }
    config = _shortcut_config()

    def resolve(
        ssm_dtype=torch.float32,
        block_reuse=False,
        *,
        layout=(4, False, 4, 1),
        tokens=5,
        quant="nvfp4",
        gate=False,
    ):
        """layout: (world size, attention DP, MoE TP, MoE EP); tokens: tokens per step (T); gate:
        an acceptance-rate gate, which can switch drafting off at run time."""
        world, attention_dp, moe_tp, moe_ep = layout
        acceptance_gate = (
            dict(acceptance_rate_window_size=16, acceptance_rate_threshold=0.5) if gate else {}
        )
        return replay_state.resolve_gdp_replay_spec(
            config,
            mapping=Mapping(
                world_size=world,
                tp_size=world,
                enable_attention_dp=attention_dp,
                moe_tp_size=moe_tp,
                moe_ep_size=moe_ep,
            ),
            spec_config=MTPDecodingConfig(max_draft_len=tokens - 1, **acceptance_gate),
            kv_cache_config=KvCacheConfig(enable_block_reuse=block_reuse),
            conv_dtype=torch.bfloat16,
            ssm_dtype=ssm_dtype,
            conv_kernel=4,
            head_dim=64,
            state_size=128,
            is_draft=False,
            quant_config=quant_configs[quant],
        )

    return resolve


@pytest.mark.cpu_only
def test_sm90_replay_is_opt_in_and_takes_an_fp32_checkpoint(monkeypatch):
    """sm_90 resolves a replay spec only with the opt-in switch; the switch changes nothing else."""
    resolve = _replay_inputs()
    capability = [(9, 0)]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=0: capability[0])
    for name in (
        replay_state.REPLAY_ENV,
        replay_state.SM90_REPLAY_ENV,
        replay_state.CHECKPOINT_ENV,
        "FORCE_DETERMINISTIC",
    ):
        monkeypatch.delenv(name, raising=False)
    off = (None, "the kernels need an sm_100, sm_103, or sm_107 GPU")
    assert resolve() == off
    monkeypatch.setenv(replay_state.SM90_REPLAY_ENV, "0")
    assert resolve() == off
    monkeypatch.setenv(replay_state.SM90_REPLAY_ENV, "1")
    spec, reason = resolve()
    assert reason is None
    assert (spec.tokens, spec.heads, spec.ring_slots, spec.conv_rows, spec.base_modulus) == (
        5,
        2,
        13,
        8,
        8,
    )
    assert spec.checkpoint_dtype == torch.float32 and not spec.own_slots
    assert resolve(block_reuse=True)[0].own_slots
    fp32_only = (None, "the sm_90 replay kernels fold an FP32 checkpoint only")
    assert resolve(ssm_dtype=torch.float16) == fp32_only
    monkeypatch.setenv(replay_state.CHECKPOINT_ENV, "fp16")
    assert resolve() == fp32_only
    monkeypatch.delenv(replay_state.CHECKPOINT_ENV)
    monkeypatch.setenv(replay_state.REPLAY_ENV, "0")
    assert resolve() == (None, f"{replay_state.REPLAY_ENV}=0")
    monkeypatch.delenv(replay_state.REPLAY_ENV)
    # Other architectures ignore the sm_90 switch.
    capability[0] = (8, 0)
    assert resolve() == off
    capability[0] = (10, 0)
    with_switch = resolve()
    monkeypatch.delenv(replay_state.SM90_REPLAY_ENV)
    assert resolve() == with_switch and with_switch[1] is None


@pytest.mark.cpu_only
def test_sm90_replay_takes_effect_only_in_admitted_deployments(monkeypatch):
    """With the sm_90 switch, replay resolves only for the (precision, layout, T) cells of
    _SM90_REPLAY_ADMITTED without an acceptance-rate gate; any other cell, and one without a quant
    config, keeps the per-candidate decode. With the switch unset or 0, and on other GPUs, the cells
    resolve as before."""
    resolve = _replay_inputs()
    capability = [(9, 0)]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=0: capability[0])
    for name in (
        replay_state.REPLAY_ENV,
        replay_state.SM90_REPLAY_ENV,
        replay_state.CHECKPOINT_ENV,
        "FORCE_DETERMINISTIC",
    ):
        monkeypatch.delenv(name, raising=False)
    tp4, adp4 = (4, False, 4, 1), (4, True, 1, 4)
    admitted = [dict(layout=tp4, tokens=5), dict(layout=adp4, tokens=6)]
    refused = [
        dict(layout=tp4, tokens=5, quant="mxfp8"),
        dict(layout=tp4, tokens=5, quant="bf16"),
        dict(layout=tp4, tokens=5, quant=None),
        dict(layout=(4, False, 2, 2), tokens=5),
        dict(layout=(4, False, 2, 2), tokens=3),
        dict(layout=(4, False, 1, 4), tokens=5),
        dict(layout=(4, True, 4, 1), tokens=6),
        dict(layout=tp4, tokens=3),
        dict(layout=tp4, tokens=6),
        dict(layout=adp4, tokens=5),
        dict(layout=(1, False, 1, 1), tokens=5),
        dict(layout=tp4, tokens=5, gate=True),
    ]
    monkeypatch.setenv(replay_state.SM90_REPLAY_ENV, "1")
    for cell, heads in zip(admitted, (2, 8)):
        spec, reason = resolve(**cell)
        assert reason is None and (spec.tokens, spec.heads) == (cell["tokens"], heads), cell
    for cell in refused:
        spec, reason = resolve(**cell)
        assert spec is None and reason.startswith(replay_state.SM90_REPLAY_NOT_ADMITTED), cell
    off = (None, "the kernels need an sm_100, sm_103, or sm_107 GPU")
    for value in ("0", None):
        if value is None:
            monkeypatch.delenv(replay_state.SM90_REPLAY_ENV)
        else:
            monkeypatch.setenv(replay_state.SM90_REPLAY_ENV, value)
        for cell in admitted + refused:
            assert resolve(**cell) == off, (value, cell)
    capability[0] = (10, 0)
    for cell in admitted + refused:
        without = resolve(**cell)
        monkeypatch.setenv(replay_state.SM90_REPLAY_ENV, "1")
        assert resolve(**cell) == without, cell
        monkeypatch.delenv(replay_state.SM90_REPLAY_ENV)


@pytest.mark.cpu_only
def test_sm90_kv_estimate_and_cache_manager_agree_on_replay(monkeypatch):
    """On sm_90 with the switch, the KV cache estimate prices the replay planes exactly where the
    cache manager sets replay up: in an admitted deployment both do, outside the table neither."""
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modules.nemotron_shortcut.cache_manager import (
        NemotronShortcutCacheManager,
    )
    from tensorrt_llm._torch.pyexecutor.config_utils import extract_mamba_kv_cache_params
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
        MambaHybridCacheManagerV2,
    )
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig, MTPDecodingConfig
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    _load_before_cuda_stubs()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=0: (9, 0))
    for name in (
        replay_state.REPLAY_ENV,
        replay_state.CHECKPOINT_ENV,
        "FORCE_DETERMINISTIC",
        "TLLM_SHORTCUT_GDP_STATE_FP16",
        "TLLM_SHORTCUT_NVFP4_INDEX_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    # The manager decides on replay before the hybrid base allocates anything.
    monkeypatch.setattr(MambaHybridCacheManagerV2, "__init__", lambda self, *args, **kwargs: None)
    config = _shortcut_config()
    mapping = Mapping(world_size=4, tp_size=4)  # attention TP4, MoE TP4 x EP1
    model = ModelConfig(
        pretrained_config=config,
        mapping=mapping,
        quant_config=QuantConfig(quant_algo=QuantAlgo.MIXED_PRECISION),
    )
    cache = KvCacheConfig(
        mamba_ssm_cache_dtype="float32", enable_block_reuse=False, use_kv_cache_manager_v2=True
    )

    def fixed_bytes(spec, switch):
        monkeypatch.setenv(replay_state.SM90_REPLAY_ENV, switch)
        return NemotronShortcutCacheManager.get_cache_size_per_token(
            model,
            mapping,
            max_batch_size=4,
            kv_cache_config=cache,
            tokens_per_block=32,
            max_seq_len=128,
            spec_config=spec,
        )[1]

    for tokens, admitted in ((5, True), (6, False)):
        spec = MTPDecodingConfig(max_draft_len=tokens - 1)
        priced = fixed_bytes(spec, "1") > fixed_bytes(spec, "0")
        monkeypatch.setenv(replay_state.SM90_REPLAY_ENV, "1")
        manager = NemotronShortcutCacheManager(
            dtype=DataType.BF16,
            model_config=model,
            mamba_params=extract_mamba_kv_cache_params(config, spec_config=spec),
            mapping=mapping,
            kv_cache_config=cache,
            tokens_per_block=32,
            spec_config=spec,
        )
        assert priced is admitted and (manager._gdp_replay_spec is not None) is admitted, tokens


@pytest.mark.cpu_only
def test_sm90_backend_exports_the_replay_contract():
    """get_gdp_replay_kernels((9, 0)) is the Triton package, with the CuTe package's ring geometry
    and workspace sizes; the default resolution is unchanged."""
    backend, geometry = replay_state.get_gdp_replay_kernels((9, 0))
    assert backend is sm90 and geometry is replay_state.GDP_REPLAY_GEOMETRY
    required_symbols = (
        "gdp_conv_replay",
        "gdp_gated_rmsnorm",
        "hist_slots",
        "conv_state_rows",
        "ring_start_modulus",
        "workspace_bytes",
    )
    assert all(callable(getattr(backend, name)) for name in required_symbols)
    default, _ = replay_state.get_gdp_replay_kernels()
    assert default is not sm90
    for tokens in range(1, 9):
        for layout in ("banked", "canonical"):
            assert sm90.hist_slots(tokens, layout) == default.hist_slots(tokens, layout)
        assert sm90.conv_state_rows(tokens) == default.conv_state_rows(tokens)
        rows, slots = default.conv_state_rows(tokens), default.hist_slots(tokens)
        assert sm90.ring_start_modulus(slots, rows) == default.ring_start_modulus(slots, rows)
        for batch in (1, 3, 64):
            for heads in (2, 10, 40):
                assert sm90.workspace_bytes(tokens, batch, heads) == default.workspace_bytes(
                    tokens, batch, heads
                )


@pytest.mark.cpu_only
def test_replay_op_routes_sm90_devices_to_the_triton_backend(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm import gdp_replay_decode

    capabilities = {0: (9, 0), 1: (10, 0)}
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda device=None: capabilities[getattr(device, "index", None) or 0],
    )
    monkeypatch.setattr(gdp_replay_decode, "_SM90_DEVICES", {})
    assert gdp_replay_decode._backend_for(torch.device("cuda", 0)) is sm90
    assert gdp_replay_decode._backend_for(torch.device("cuda", 1)) is gdp_replay_decode._GDP_OP
    assert sm90.__name__ not in getattr(gdp_replay_decode._GDP_OP, "__name__", "")


@pytest.mark.cpu_only
def test_replay_op_dispatches_sm90_when_default_backend_is_absent(monkeypatch):
    """On sm_90, the op dispatches to the Triton backend even when _GDP_OP is None."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm import gdp_replay_decode

    capabilities = {0: (9, 0), 1: (10, 0)}
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda device=None: capabilities[getattr(device, "index", None) or 0],
    )
    monkeypatch.setattr(gdp_replay_decode, "_GDP_OP", None)
    monkeypatch.setattr(gdp_replay_decode, "_SM90_DEVICES", {})
    calls = []
    monkeypatch.setattr(
        sm90, "gdp_conv_replay", lambda *args, **kwargs: calls.append((args, kwargs))
    )

    def invoke(device_index):
        conv_in = SimpleNamespace(device=torch.device("cuda", device_index))
        out = object()
        return (
            gdp_replay_decode.gdp_replay_decode_op(
                conv_in,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                SCALE,
                9,
                None,
                None,
                None,
                EPS,
                -5.0,
                out,
            ),
            out,
        )

    got, expected_out = invoke(0)
    assert got is expected_out and len(calls) == 1
    with pytest.raises(AssertionError, match="no GDP replay backend"):
        invoke(1)


@pytest.mark.cpu_only
def test_gdp_conv_replay_rejects_invalid_solve_before_mutating_state(monkeypatch):
    """An invalid solve raises ValueError before run_conv mutates conv_state or k_hist."""
    op = _Op(
        dict(batch=2, tokens=2, heads=2, conv_rows=4, flush_min=3), torch.device("cpu"), seed=5
    )
    z, x, ab = op.inputs()
    workspace = _workspace(op.tokens, op.batch, op.heads, torch.device("cpu"))
    before = op.snapshot()

    called = []

    def mutate_on_call(*args, **kwargs):
        called.append(True)
        op.conv_state.zero_()
        op.k_ring.zero_()

    monkeypatch.setattr(sm90_op, "_check_device", lambda _x: None)
    monkeypatch.setattr(sm90_op, "run_conv", mutate_on_call)
    op.solve = "invalid"
    with pytest.raises(ValueError, match="solve must be one of"):
        op.step(z, x, ab, workspace)
    assert not called
    for current, saved in zip(
        (op.state, op.k_ring, op.u_ring, op.g_ring, op.conv_state), before, strict=True
    ):
        assert torch.equal(current, saved)
