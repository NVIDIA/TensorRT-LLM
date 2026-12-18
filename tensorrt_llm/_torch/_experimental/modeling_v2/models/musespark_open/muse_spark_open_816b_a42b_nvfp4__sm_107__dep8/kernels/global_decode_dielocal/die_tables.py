# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The die tables of a KV pool for ``global_decode_dielocal``: learned, validated, or declined.

Learned once per (KV cache manager, pool) on this rank, eagerly (never inside a CUDA-graph capture:
the tables' device pointers are baked into every captured decode graph), before the first decode
step that would use them. ``learn_and_validate`` runs, in about 0.1 s for a 146 GiB pool:

1. **Learn** (``dep8_dielocal_learn``): the parity of every 2 MiB page and the die of every SM, from
   dependency-chained latency probes; the learner's own validation re-probes fresh granules of up to
   512 pages from SM 0 and from a die-1 SM.
2. **Shape**: every SM seen and labelled, each die at least ``MIN_DIE_SMS`` SMs (the most uneven split
   the kernel was timed at stays above the bound; the kernel steals across dies, so the split costs time, not
   correctness).
3. **Independent probe**: ``PROBE_PAIRS`` random (slot, global layer, head pair) granules of the
   manager's own pool, K and V (V = K + 128 KiB), timed from SM 0: the tables must predict near / far
   for both, and K and V must land on one die (the slot order is the co-located one).
4. **Functional self-test** (decisive): the attention kernel die-local (mode 0) against die-agnostic
   (mode 1) over the real pool with a synthetic 32 x 4,426-block table, both with the L2 prefetch the
   GPU serves with; mode 0 must take at most ``MAX_SELFTEST_RATIO`` of mode 1. An inverted table makes
   mode 0 about 2x mode 1 and fails here. (The ratios below were measured on an earlier two-kernel form,
   whose attention kernel is the same producer / consumer without the prefetch and the epilogue.)

A failure of any step declines the pool on this rank: the global layers keep ``global_decode_splitkv``
there, and one warning line says why. The thresholds and the measured values they were set from:

==========================  =========  ===========================================================
check                       threshold  measured
==========================  =========  ===========================================================
learner agreement           >= 0.93    0.961-0.975 (7 processes, classes A and B)
probe label agreement K, V  >= 0.93    0.973 / 0.977
K / V same die              >= 0.85    0.939-0.953 (co-located order); 0.631 for the image-order K pages
                                       (``validate`` probes V at K + 128 KiB: declined); 0.066
                                       with V at K + 32 KiB (a control layout)
self-test m0 / m1           <= 0.95    0.916 class A, 0.865 class B; 1.83-2.0 with an inverted table
SMs per die                 >= 100     every observed split above the bound
==========================  =========  ===========================================================
"""

from __future__ import annotations

import ctypes
import dataclasses
import statistics
import time
from typing import Any, Dict, List, Optional

import torch

from ...ops.attention.global_decode_dielocal import (
    COLOCATED_VOFF,
    GMASK_BITS,
    HEAD_DIM,
    HEADS,
    PAGE,
    PAGE_BYTES,
    DieTables,
    Workspace,
    global_decode_dielocal,
)

PROBERS_PER_DIE = 4
BOOT_PAGES = 256
MIN_LEARN_AGREEMENT = 0.93
MIN_PROBE_AGREEMENT = 0.93
MIN_KV_SAME_DIE = 0.85
MAX_SELFTEST_RATIO = 0.95
MIN_DIE_SMS = 100
PROBE_PAIRS = 4096
SELFTEST_CALLS = 10
SELFTEST_BATCH = 32
SELFTEST_BLOCKS = 4426
#: The self-test's timing means nothing on a pool L2 can hold a good part of: smaller pools are declined.
#: The KV estimation's manager never gets here (``decode.LayerDecodeDielocal._verdict`` identifies it by
#: its ``is_estimating_kv_cache`` flag and logs it at INFO); a serving pool below this is a real decline.
MIN_POOL_BYTES = 16 << 30
#: SM id of the probes' timing source; its die is the tables' reference.
PROBE_SM = 0
#: The page-parity table's last entry, past the learned pages: the label of a trailing 1 MiB half page
#: (not learned; any defined value keeps every block covered exactly once, the label only picks the role).
SPARE_PAGE_LABEL = 0


@dataclasses.dataclass
class Verdict:
    """What ``learn_and_validate`` found: the tables (None before learning) and whether they serve."""

    tables: Optional[DieTables]
    valid: bool
    reason: str
    record: Dict[str, Any]


def _labels(tables_par: torch.Tensor, base: int, addresses: torch.Tensor) -> torch.Tensor:
    """The die label (0: the probe SM's die when ``dtab[PROBE_SM]`` is 0) of each absolute address."""
    pages = (addresses >> 21) - (base >> 21)
    bits = (addresses >> 12) & (GMASK_BITS >> 12)
    parity = torch.zeros_like(bits)
    for b in range(9):
        parity ^= (bits >> b) & 1
    return tables_par[pages].long() ^ parity


def _flush_buffer(device: torch.device) -> torch.Tensor:
    """Twice the L2 (at least 64 MiB) of fp32 the probes write to evict L2 between passes."""
    props = torch.cuda.get_device_properties(device)
    return torch.empty(
        max(2 * int(getattr(props, "L2_cache_size", 0) or (128 << 20)), 64 << 20) // 4,
        dtype=torch.float32,
        device=device,
    )


def learn(lib: Any, pool: torch.Tensor) -> Verdict:
    """Learn the tables of ``pool`` (a flat uint8 tensor from its base) and check the learner's own
    result (step 1-2 of the module docstring). ``valid`` is the learner's verdict only; ``validate``
    runs the rest. The tables cover the pool's whole 2 MiB pages (``nbytes``); ``par`` has one more
    entry, ``SPARE_PAGE_LABEL``, for a trailing half page. Synchronizes the current stream; never
    inside a CUDA-graph capture."""
    record: Dict[str, Any] = {}
    base, nbytes = pool.data_ptr(), (pool.numel() >> 21) << 21
    if base % (2 << 20):
        return Verdict(None, False, f"the pool base 0x{base:x} is not 2 MiB aligned", record)
    stream = torch.cuda.current_stream()
    stream.synchronize()
    t0 = time.time()
    flush = _flush_buffer(pool.device)
    npages = nbytes >> 21
    # One entry per learned 2 MiB page, then a spare entry 0 (``SPARE_PAGE_LABEL``) for a trailing half page: a
    # pool of an odd number of 1 MiB slots ends in one, whose blocks the kernel labels with par[npages].
    par = torch.full((npages + 1,), SPARE_PAGE_LABEL, dtype=torch.uint8)
    dtab = torch.empty(1024, dtype=torch.uint8)
    stats = (ctypes.c_double * lib.nstats)()
    rc = lib.lib.dep8_dielocal_learn(
        base,
        nbytes,
        GMASK_BITS,
        PROBERS_PER_DIE,
        BOOT_PAGES,
        flush.data_ptr(),
        flush.numel(),
        par.data_ptr(),
        npages,
        dtab.data_ptr(),
        stats,
        lib.nstats,
        stream.cuda_stream,
    )
    if rc:
        return Verdict(None, False, f"learning failed: {lib.error()}", record)
    from ...ops.attention._dielocal.library import LEARN_STATS

    record.update({name: float(stats[i]) for i, name in enumerate(LEARN_STATS)})
    record["t_learn_s"] = time.time() - t0
    tables = DieTables(par=par.to(pool.device), dtab=dtab.to(pool.device), base=base, nbytes=nbytes)
    sm_count = torch.cuda.get_device_properties(pool.device).multi_processor_count
    if int(record["sm_missing"]) or int(record["sm_seen"]) != sm_count:
        return Verdict(
            tables,
            False,
            f"the SM census labelled {int(record['sm_seen']) - int(record['sm_missing'])} "
            f"of {sm_count} SMs",
            record,
        )
    if min(record["sm_die0"], record["sm_die1"]) < MIN_DIE_SMS:
        return Verdict(
            tables,
            False,
            f"an uneven die split {int(record['sm_die0'])}/{int(record['sm_die1'])} (each "
            f"die needs >= {MIN_DIE_SMS} SMs)",
            record,
        )
    if int(dtab[PROBE_SM]) != 0:
        return Verdict(
            tables,
            False,
            f"SM {PROBE_SM} is labelled die {int(dtab[PROBE_SM])}, not the reference die 0",
            record,
        )
    if min(record["validate_agree_sm0"], record["validate_agree_die1"]) < MIN_LEARN_AGREEMENT:
        return Verdict(
            tables,
            False,
            f"learner agreement {record['validate_agree_sm0']:.3f} / "
            f"{record['validate_agree_die1']:.3f} < {MIN_LEARN_AGREEMENT}",
            record,
        )
    return Verdict(tables, True, "", record)


def validate(
    lib: Any,
    pool: torch.Tensor,
    tables: DieTables,
    record: Dict[str, Any],
    slot_bytes: int,
    k_page_offsets: List[int],
    sm_scale: float,
    workspace: Workspace,
    prefetch: int,
) -> Verdict:
    """Steps 3-4 of the module docstring for ``tables`` over ``pool``: the independent probe of the
    pool's own granules and the functional self-test (with the kernel's L2 prefetch distance
    ``prefetch``). Adds its numbers to ``record``. Synchronizes the current stream; never inside a
    CUDA-graph capture."""
    t0 = time.time()
    record = dict(record)
    base, nbytes = tables.base, tables.nbytes

    def done(valid: bool, reason: str) -> Verdict:
        record["t_validate_s"] = time.time() - t0
        record["t_total_s"] = record.get("t_learn_s", 0.0) + record["t_validate_s"]
        return Verdict(tables, valid, reason, record)

    if nbytes < MIN_POOL_BYTES:
        return done(
            False,
            f"the pool ({nbytes >> 30} GiB) is below the self-test's {MIN_POOL_BYTES >> 30} GiB",
        )
    stream = torch.cuda.current_stream()
    stream.synchronize()
    flush = _flush_buffer(pool.device)
    # 3. independent probe of the pool's own granules
    g = torch.Generator().manual_seed(4096)
    nslots = nbytes // int(slot_bytes)
    slots = torch.randint(0, nslots, (PROBE_PAIRS,), generator=g)
    layer = torch.tensor(k_page_offsets)[
        torch.randint(0, len(k_page_offsets), (PROBE_PAIRS,), generator=g)
    ]
    pair = torch.randint(0, 8, (PROBE_PAIRS,), generator=g)
    offs = slots * int(slot_bytes) + layer * PAGE_BYTES + pair * 4096
    lat = (ctypes.c_longlong * (2 * PROBE_PAIRS))()
    offs_dev = offs.to(device=pool.device, dtype=torch.int64)
    rc = lib.lib.dep8_dielocal_probe_pairs(
        base,
        offs_dev.data_ptr(),
        PROBE_PAIRS,
        COLOCATED_VOFF,
        PROBE_SM,
        lat,
        flush.data_ptr(),
        flush.numel(),
        stream.cuda_stream,
    )
    if rc:
        return done(False, f"the pair probe failed: {lib.error()}")
    lat_t = torch.tensor(list(lat), dtype=torch.int64).view(PROBE_PAIRS, 2)
    far = (lat_t > record["thr_cycles"]).long()
    par_cpu = tables.par.cpu().long()
    pred_k = _labels(par_cpu, base, offs + base) ^ int(tables.dtab[PROBE_SM])
    pred_v = _labels(par_cpu, base, offs + base + COLOCATED_VOFF) ^ int(tables.dtab[PROBE_SM])
    record["probe_agree_k"] = float((pred_k == far[:, 0]).double().mean())
    record["probe_agree_v"] = float((pred_v == far[:, 1]).double().mean())
    record["kv_same_die"] = float((far[:, 0] == far[:, 1]).double().mean())
    if min(record["probe_agree_k"], record["probe_agree_v"]) < MIN_PROBE_AGREEMENT:
        return done(
            False,
            f"probe label agreement K {record['probe_agree_k']:.3f} / V {record['probe_agree_v']:.3f} "
            f"< {MIN_PROBE_AGREEMENT}",
        )
    if record["kv_same_die"] < MIN_KV_SAME_DIE:
        return done(
            False,
            f"K and V on one die for {record['kv_same_die']:.3f} of the probed granules < "
            f"{MIN_KV_SAME_DIE} (the slot order is not the co-located one)",
        )
    del flush
    # 4. functional self-test over the real pool
    entries_per_slot = int(slot_bytes) // PAGE_BYTES
    gen = torch.Generator(device=pool.device).manual_seed(4426)
    table = (
        torch.randint(
            0, nslots, (SELFTEST_BATCH, SELFTEST_BLOCKS), generator=gen, device=pool.device
        )
        * entries_per_slot
    ).to(torch.int32)
    lens = torch.full(
        (SELFTEST_BATCH,), SELFTEST_BLOCKS * PAGE, dtype=torch.int32, device=pool.device
    )
    q = torch.randn(SELFTEST_BATCH, HEADS, HEAD_DIM, generator=gen, device=pool.device).to(
        torch.bfloat16
    )
    out = torch.empty(SELFTEST_BATCH, HEADS * HEAD_DIM, dtype=torch.bfloat16, device=pool.device)
    koff = int(k_page_offsets[0]) * PAGE_BYTES

    def call(mode: int) -> None:
        global_decode_dielocal(
            pool[:nbytes],
            table,
            lens,
            q,
            out,
            tables,
            workspace,
            koff,
            COLOCATED_VOFF,
            PAGE_BYTES,
            SELFTEST_BLOCKS,
            sm_scale,
            mode,
            prefetch,
        )

    times: Dict[int, list] = {0: [], 1: []}
    try:
        for mode in (0, 1, 0, 1):
            call(mode)
        stream.synchronize()
        for i in range(SELFTEST_CALLS):
            for mode in (0, 1) if i % 2 == 0 else (1, 0):
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                call(mode)
                end.record()
                end.synchronize()
                times[mode].append(start.elapsed_time(end) * 1000.0)
    except RuntimeError as error:
        return done(False, f"the self-test failed: {error}")
    workspace.err.zero_()
    record["selftest_m0_us"] = statistics.median(times[0])
    record["selftest_m1_us"] = statistics.median(times[1])
    record["selftest_ratio"] = record["selftest_m0_us"] / record["selftest_m1_us"]
    if record["selftest_ratio"] > MAX_SELFTEST_RATIO:
        return done(
            False,
            f"the self-test's die-local / die-agnostic time {record['selftest_ratio']:.3f} > "
            f"{MAX_SELFTEST_RATIO} ({record['selftest_m0_us']:.1f} / {record['selftest_m1_us']:.1f} us)",
        )
    return done(True, "")


def learn_and_validate(
    lib: Any,
    pool: torch.Tensor,
    slot_bytes: int,
    k_page_offsets: List[int],
    sm_scale: float,
    workspace: Workspace,
    prefetch: int,
) -> Verdict:
    """``learn`` then, if the learner's checks hold, ``validate``: the whole boot check."""
    if ((pool.numel() >> 21) << 21) < MIN_POOL_BYTES:
        return Verdict(
            None,
            False,
            f"the pool ({pool.numel() >> 30} GiB) is below the self-test's "
            f"{MIN_POOL_BYTES >> 30} GiB",
            {},
        )
    learned = learn(lib, pool)
    if not learned.valid:
        return learned
    return validate(
        lib,
        pool,
        learned.tables,
        learned.record,
        slot_bytes,
        k_page_offsets,
        sm_scale,
        workspace,
        prefetch,
    )
