# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""Transports the column-sharded pool and unpool GEMMs publish into on 33..512-row decode steps (TP4).

From 33 rows the built-in MoE multiplies the whole replicated pool (8192 -> 4096) and
unpool (4096 -> 8192) weights on every rank: 67 MB per projection per rank. Here each
rank multiplies only its column slice (16.8 MB: pool ``[R, 8192] x [1024, 8192]^T``,
unpool ``[R, 4096] x [2048, 4096]^T``) and the GEMM's output tensor *is* this rank's slot
of a multicast transport, so the GEMM's own epilogue stores publish the slice to every
rank. The consumers -- the pre-expert RMSNorm + NVFP4 quantization
(``pool_publish_fp4quant``) and the post-FFN join (``unpool_publish_join`` below) --
poll their rows of their own copy, reset them and compute the built-in kernels'
arithmetic on the gathered row. ``unpool_publish_join_mxfp8`` is that join which also
writes the MXFP8 quantization of the next input it hands on (``decode_qkv_mxfp8``).

Transport (Lamport, payload as flag). Every rank holds ``BUFFERS x TP source ranks x
max_rows x columns`` BF16 -- rank-major, so rank ``r``'s slot of buffer ``b`` is one
contiguous ``[rows, columns]`` block, a GEMM output as it is -- filled with the sentinel
word ``0xFFFEFFFE``: two BF16 NaNs with payload ``0x7E``. Float-to-BF16 rounding
(``cvt.rn.bf16{x2}.f32``, the GEMM epilogues') turns every NaN into the canonical
``0x7FFF``, so no GEMM output holds the half ``0xFFFE``; a 16-bit half that still holds
it has not arrived. The test is per 16-bit half, so a store that reached the poller in
pieces reads as not arrived until every piece did. Own slot included: the producer's
multicast stores reach the local copy asynchronously, like the peers'.

Ownership and reuse (cuFlow):

* One writer per element per call: rank ``r``'s slice GEMM (``publish_projection``,
  cuBLAS through ``torch.mm`` with the slot as its output) stores each element of slot
  ``r`` once, from its epilogue, with its final value. cuBLAS picks a beta-zero kernel
  (no read-back of the output); where it splits K it reduces the partial products from
  its workspace in a separate reduction kernel, whose single store is the publication.
  The census test drives this with a concurrent poller at every served row count;
  the census holds for the cuBLAS it ran on, so the path publishes only with that
  cuBLAS, torch and device (``producer_refusal``).
* One reader and resetter per element per call: the consumer thread of each rank that
  owns that element of its row, on its own copy.
* Reuse: no two consecutive calls on a transport use the same buffer, the last call of a
  step and the first of the next included (``buffer_sequence``: the buffers alternate
  call by call and the last call of an odd cycle takes the third). Rank ``A``'s producer
  of call ``m`` stores only after ``A``'s call ``m - 1`` completed (stream order), which
  needed rank ``B``'s call-``(m - 1)`` slot, which ``B`` stored only after every earlier
  call of ``B`` -- among them ``B``'s last call on that buffer, resets included --
  completed.
* Progress: producers wait on nothing remote; a consumer thread waits only for its own
  elements of the call. A consumer is launched in stream order after its producer, so no
  poller of a call is ever in flight on a rank while that rank still has to launch a
  producer the poll depends on (no co-residency assumption).
* Poll guard: a poll that has seen no arrival for its guard sets a guard word in pinned
  host memory and keeps polling; it never consumes a half that has not arrived. A late
  peer still completes the call exactly; a slot that never arrives leaves the rank
  waiting (the host watch logs the rank, the executor's hang detector is the backstop).
  ``guard_break``, which stops the poll, exists for tests of a broken call sequence only.

Calls on one transport must be issued in the same order on every rank, with the same
row counts and buffers. The transports are this path's alone: the 8-row and 32-row
inboxes and every other collective use their own memory.
"""

from __future__ import annotations

import ctypes
import os
import threading
import time
from typing import Optional, Sequence, Tuple

import torch
from cuda.bindings import runtime as _cudart

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, OpWrapper
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from .unpool_direct_boundary import buffer_sequence, check_buffer_sequence

__all__ = [
    "BUFFERS",
    "MAX_ROWS",
    "MIN_ROWS",
    "POOL_HIDDEN",
    "PublishTransport",
    "UNPOOL_HIDDEN",
    "WORLD",
    "WORLDS",
    "buffer_sequence",
    "check_buffer_sequence",
    "configure",
    "local_columns",
    "mxfp8_reference",
    "mxfp8_scale_bytes",
    "producer_refusal",
    "publish_projection",
    "unpool_publish_join",
    "unpool_publish_join_mxfp8",
]

#: The TP size the transports connect: one tray.
WORLD = 4
#: The TP sizes a transport serves: one tray, or two trays over MNNVL (TP8), whose 33..64-row
#: decode steps (5..8 requests) multiply the whole replicated pool and unpool weights on every
#: rank too.
WORLDS = (4, 8)
#: The decode rows the transports serve: five to 64 requests at K = 7 (and the counts between).
MIN_ROWS, MAX_ROWS = 33, 512
#: Width of the pooled (expert) activation and of the residual stream.
POOL_HIDDEN, UNPOOL_HIDDEN = 4096, 8192
#: Buffers of a transport (``buffer_sequence``).
BUFFERS = 3
#: The empty-slot word: two BF16 NaNs with the payload no float-to-BF16 rounding produces.
SENTINEL = 0xFFFEFFFE
SENTINEL_HALF = 0xFFFE
_SENTINEL_I16 = SENTINEL_HALF - (1 << 16)
#: Per-rank control words in pinned host memory: ``GUARD_WORD`` is set by a poll that
#: outlived its guard.
CONTROL_WORDS = 4
GUARD_WORD = 0
#: Default poll guard of the CuTe consumer in ns, far above any wait the protocol produces.
GUARD_NS = 1 << 33
#: Default poll guard of the Triton consumer in polling rounds (each round reloads the row;
#: far above any wait the protocol produces).
GUARD_ROUNDS = 1 << 24
#: Seconds between two reads of the guard word by the watch thread.
GUARD_WATCH_S = 1.0
#: Seconds between two warnings of the watch thread while polls keep outliving their guard.
GUARD_RELOG_S = 60.0
#: The producers the census certified: at every served row count of both sites, cuBLAS
#: (``torch.mm`` into the slot) picks beta-zero kernels that store each element once, and
#: splits K only through a separate reduction kernel. Keyed by (torch version, cuBLASLt
#: version, SM count): cuBLAS's kernel choice depends on all three. 212 SMs is Rubin (sm107).
CERTIFIED_PRODUCERS = frozenset({("2.14.0a0+b2c75dd062.nv26.09", 130800, 212)})
#: The TP8 slice shapes (pool ``[R, 8192] x [512, 8192]^T``, unpool ``[R, 4096] x [1024, 4096]^T``)
#: are other GEMMs than the TP4 census drove, so TP8 publishes only with a producer the TP8 census
#: (33..448 rows, both sites) certified. Same key as above.
CERTIFIED_PRODUCERS_TP8 = frozenset({("2.14.0a0+b2c75dd062.nv26.09", 130800, 212)})
#: Environment variables that resize torch's cuBLAS workspaces, which changes cuBLAS's choice
#: of split-K kernels; the census ran with none set.
CUBLAS_WORKSPACE_ENV = ("CUBLAS_WORKSPACE_CONFIG", "CUBLASLT_WORKSPACE_SIZE")

#: ``tep8_publish_splitk`` (``configure``) publishes the TP8 pool and unpool slices of 33..64-row
#: decode steps (5..8 requests at K = 7) from the split-K kernel (``ops/gemm/splitk_gemm.py``,
#: flashinfer's ``dense_bf16_gemm_sm100_splitk`` moved into this target) instead of cuBLAS. The
#: kernel reduces its K slices in-kernel (cluster DSMEM) and only its owner CTA stores, each element
#: of the slot once with its final value, from registers (no read-back, no partials in the slot: the
#: census property), so a publication is one launch instead of cuBLAS's nvjet + splitKreduce, and
#: the weight is staged before the dependency wait. split_k 4 is the 8-row cells' (``dense_gemms``
#: SM107_KERNELS), so every row keeps its one-request bits; against cuBLAS one BF16 ulp at most
#: (99.87-99.96 % of elements equal). Needs the kernel's 64-row tiles (``splitk_gemm``'s wide64
#: setting, the ``tep8_wide64_splitk`` lever). Publishes only with the (SM count, pool producer key,
#: unpool producer key) that the split-K producer census certified
#: (``CERTIFIED_SPLITK_PRODUCERS_TP8``: every row count 33..64 of both sites, two trials each); a
#: producer key is ``splitk_gemm.producer_key``: the kernel's device code and what the publication
#: compiles with under this process's settings, so host-side edits of the kernel file keep the
#: certification and a kernel change drops it. Otherwise, and when off, cuBLAS as before.
#: Rank-uniform: every rank applies the same plan and reads the same files and device type.
TEP8_PUBLISH_SPLITK = False
#: Rows the split-K producer serves (the kernel's M <= 64 under the wide64 gate); other row counts keep cuBLAS.
SPLITK_MIN_ROWS, SPLITK_MAX_ROWS = 33, 64
#: ``configure``'s ``tep8_publish_splitk_max_rows`` (the ``tep8_publish_splitk`` lever's MAX_ROWS):
#: the last row count the split-K producer publishes, 64 by default. Above 64 (up to
#: ``SPLITK_WIDE_LIMIT``: 9..16 requests at K = 7) a slice publishes in ONE launch of the same
#: tactic, compiled exactly as the 64-row launch (``_launch_options(SPLITK_MAX_ROWS, 4)``, so the
#: same producer key), whose grid's second dimension takes the extra 64-row token tiles
#: (``_run_splitk_wide``): split_k 4 is the 8-row cells', so every row keeps its one-request bits, as
#: at 33..64 rows (vs cuBLAS one BF16 ulp at most). Each token tile's owner CTAs store each element
#: of the slot once from registers (the census property, per tile), and the launch waits on its
#: prerequisite grid before reading, so ``tep8_pool_programmatic_fork`` applies to these rows too.
#: The GB300 port (``sm_103__tep8``, ``PUBLISH_WIDE=splitk`` + ``PUBLISH_WIDE_ONE=1``) served the
#: same one-launch publication at 65..448 rows (device census and bits: PASS). Rubin needs its own
#: census at 65..128 rows before a served run (``CERTIFIED_SPLITK_PRODUCERS_TP8`` keys the device
#: code, which this does not change). Calls above the bound keep cuBLAS.
SPLITK_WIDE_MAX_ROWS = 64
#: Up to 448 rows: the same one launch, extra token tiles on grid y; each row keeps its one-request
#: bits.
SPLITK_WIDE_LIMIT = 448
#: ``configure``'s ``tep8_publish_splitk_wide_pool_tile`` (the ``tep8_publish_splitk`` lever's
#: WIDE_POOL_TILE): the pool slice's tile in that one launch (65..``SPLITK_WIDE_MAX_ROWS`` rows).
#: ``64x16`` (default) is the 33..64-row tactic (64, 16, 4, 10): 8 x ceil(R / 16) x 4 CTAs (192 at
#: 96 rows, 256 at 128: above 212 SMs at one CTA each, so a second wave), every 16-row token tile
#: re-reading the rank's 8 MiB weight slice (6x / 8x). ``64x32`` is (64, 32, 4, 8): 96 CTAs at
#: 65..96 rows, 128 at 97..128 (one wave), the slice read 3x / 4x. split_k 4 as the served tile (the
#: 8-row cells'), so every row keeps its one-request bits. Its producer key is the unpool's
#: certified one (same device code, owner epilogue, v4 mailbox, opt-in shared memory, PDL: the
#: key does not name the shape), so it publishes only while that key is in a
#: ``CERTIFIED_SPLITK_PRODUCERS_TP8`` entry of this SM count (``_splitk_publisher``), else the
#: served tile. The census drove that key on the unpool's shape: rerun it at 65..128 rows with the
#: pool on ``64x32`` before a served run (as the 65..128-row band itself needs).
#: ``64x64`` is (64, 64, 4, 5): 8 x 2 x 4 = 64 CTAs at 65..128 rows (the slice read twice). Its
#: point is co-residence: at 9..16 requests the pool GEMM runs beside the router push (96 / 128 CTAs
#: of ~120 KiB shared memory each, holding their SMs ~8 us); with 64 CTAs of 208 KiB the pool takes
#: the free SMs in one wave instead of waiting for the push's. Its key is unpool 64x64's.
SPLITK_WIDE_POOL_TILES = {"64x16": None, "64x32": (64, 32, 4, 8), "64x64": (64, 64, 4, 5)}
SPLITK_WIDE_POOL_TILE = "64x16"
#: ``configure``'s ``tep8_publish_splitk_wide_unpool_tile`` (the lever's WIDE_UNPOOL_TILE): the unpool
#: slice's tile in that one launch. ``64x32`` (default) is the 33..64-row tactic (64, 32, 4, 8): 16 x
#: ceil(R / 32) x 4 CTAs (192 at 65..96 rows, 256 at 97..128: a second wave on 212 SMs), the 8 MiB
#: weight slice read 3x / 4x. ``64x64`` is (64, 64, 4, 5): 128 CTAs at 65..128 rows (one wave), the
#: slice read twice; 5 stages keep the opt-in shared memory. split_k 4: each row's one-request bits.
#: Its producer key is certified by the 65..128-row census entry of ``CERTIFIED_SPLITK_PRODUCERS_TP8`` (212
#: SMs); on a device or kernel build whose key no entry names, a set ``64x64`` is refused with an ERROR
#: line and the unpool keeps its served tile (``_wide_unpool_tactic``): no run publishes uncensused.
SPLITK_WIDE_UNPOOL_TILES = {"64x32": None, "64x64": (64, 64, 4, 5)}
SPLITK_WIDE_UNPOOL_TILE = "64x32"
#: ``configure``'s ``tep8_publish_splitk_pool_carveout_tactic`` (the lever's POOL_CARVEOUT with
#: POOL_CARVEOUT_TILE, named ``TEP8_POOL_CARVEOUT_TILE``): when set, the pool slice's tile in that one
#: launch (WIDE_TILE_MIN_ROWS..MAX_ROWS rows) instead of WIDE_POOL_TILE's, a tactic that
#: ``splitk_gemm.configure``'s ``right_sized`` names: its launch requests its own shared memory (64x32 at 3
#: stages ~98 KiB, 64x64 at 2 ~113 KiB, 64x32 at 2 ~74 KiB, vs the opt-in 227 KiB of every served tile) and its
#: kernel gets the preferred carveout, so its CTAs can start on SMs the router push's CTAs hold (~110 KiB
#: each) instead of waiting for free SMs. split_k 4: each row's one-request bits. Publishes only while its
#: producer key (the request is in it) is certified at this SM count (``_wide_tile_tactic``), else WIDE_POOL_TILE's
#: tile, with an ERROR line. ``MUSESPARK_OPEN_POOL_CARVEOUT_SHADOW=1`` (diagnostic): every eager (not captured)
#: call on it also runs WIDE_POOL_TILE's tile on the same operands into a scratch tensor and logs the
#: differing elements (``_pool_carveout_shadow``).
TEP8_POOL_CARVEOUT_TACTIC: Optional[Tuple[int, int, int, int]] = None
TEP8_POOL_CARVEOUT_TILE = ""
#: ``configure``'s ``tep8_publish_splitk_pool_carveout_mid_min_rows`` (the lever's POOL_CARVEOUT_MID_MIN_ROWS; 0, the
#: default: ``SPLITK_WIDE_TILE_MIN_ROWS``'s): pool slices of this..``SPLITK_WIDE_TILE_MIN_ROWS`` - 1 rows (65..) also take
#: the POOL_CARVEOUT tile in their one launch; the unpool keeps its tile there (WIDE_TILE_MIN_ROWS moves both).
TEP8_POOL_CARVEOUT_MID_MIN_ROWS = 0
_POOL_CARVEOUT_SHADOW = os.environ.get("MUSESPARK_OPEN_POOL_CARVEOUT_SHADOW", "") == "1"
#: ``MUSESPARK_OPEN_H1_POOL_TACTIC`` (unset = off): a name of ``_H1_POOL_TACTICS``. The pool slice of
#: ``_H1_POOL_ROWS`` rows (65..96) publishes from that right-sized
#: split-K-4 tactic where the POOL_CARVEOUT_MID branch would publish from the POOL_CARVEOUT tile (same split_k:
#: each row's one-request bits). Only while its producer key is in ``_H1_POOL_CERTIFIED`` at this SM count, else an ERROR line and the POOL_CARVEOUT tile.
_H1_POOL_TACTICS = {"64x16s4": (64, 16, 4, 4)}
_H1_POOL_TACTIC_NAME = os.environ.get("MUSESPARK_OPEN_H1_POOL_TACTIC", "").strip()
_H1_POOL_ROWS = (65, 96)
#: (SM count, producer key) pairs of the H1 pool tactics whose census passed (concurrent poller: every slot element read
#: only as the sentinel or its final value; bit for bit the served path). Empty: no H1 pool tactic publishes.
_H1_POOL_CERTIFIED: frozenset = frozenset(
    {
        # census: 64x16s4 bitwise the POOL_CARVEOUT tile and the served path at 65 / 72 / 80 / 88 / 96 rows x 3
        # trials; a concurrent poller at 80 / 96 rows x 4 trials: 0 bad reads, 0 unobserved, final values equal.
        (212, ("534e6f639ccb0b27b855884d278a2883", (64, 16, 4, 4), "owner", "v4", 96256, True)),
    }
)
_pool_shadow_stats = {"calls": 0, "bad": 0, "rows": set()}
#: ``configure``'s ``tep8_publish_splitk_wide_tile_min_rows`` (the lever's WIDE_TILE_MIN_ROWS): the
#: fewest rows of a slice that takes WIDE_POOL_TILE / WIDE_UNPOOL_TILE; a 65..(this - 1)-row slice keeps
#: the served tile in its one launch (same split_k: the same bits either way). 65 (default): the whole
#: one-launch band. The served tiles fit one wave of 212 SMs up to 96 rows (pool 64x16: 8 x 6 x 4 = 192
#: CTAs, unpool 64x32: 16 x 3 x 4 = 192) and spill into a second from 97 (224 / 256): A/Bs
#: measured the wide tiles +0.14..+0.33 ms at bs12 (96 rows) and -0.08..-0.20 at bs13..16, so 97 keeps
#: them where the served grid has a second wave.
SPLITK_WIDE_TILE_MIN_ROWS = SPLITK_MAX_ROWS + 1
#: ``configure``'s ``tep8_publish_splitk_min_rows`` (the ``tep8_publish_splitk`` lever's MIN_ROWS):
#: the fewest rows of a TP8 decode step the publication takes, ``MIN_ROWS`` (33) by default. Below
#: 33 (down to ``PUBLISH_MIN_LIMIT``: the 2..4-request steps at K = 7) a step publishes its pool /
#: unpool slices, and its consumers (``pool_publish_fp4quant``, the post-FFN join) poll them, as a
#: 33..64-row step does, instead of the 9..32-row gathers (``projection_gathers``), and only from the
#: split-K producer: the cuBLAS census covers 33..448 rows, so these rows never publish from cuBLAS
#: (``publish_min_rows``; ``publish_projection`` raises rather than run an uncensused producer).
#: The split-K publication of these rows is the 33..64-row tactics' launch (the same pool / unpool
#: tactics as the 9..32-row wide table's pool / unpool cells, split_k 4: each row's one-request
#: bits), compiled with the 64-row launch's options (``_launch_options``: the conflict-free mailbox
#: at every row count), so the same producer key: ``_splitk_publisher`` checks that the key at
#: MIN_ROWS is the certified one and keeps 33 otherwise. The census drove 33..64 rows; Rubin needs
#: the same census at MIN_ROWS..32 rows (both sites, the concurrent poller) before a served run.
PUBLISH_MIN_ROWS = MIN_ROWS
PUBLISH_MIN_LIMIT = 9
#: (K, columns) of the TP8 slice -> (mma_m, mma_n, split_k, ab_stages): the fastest split-K-4 tile
#: at 40..64 rows behind an early-releasing predecessor, from a sweep of the kernel's tactics.
TP8_PUBLISH_SPLITK_TACTICS = {
    (UNPOOL_HIDDEN, POOL_HIDDEN // 8): (64, 16, 4, 10),  # pool [R, 8192] x [512, 8192]^T
    (POOL_HIDDEN, UNPOOL_HIDDEN // 8): (64, 32, 4, 8),  # unpool [R, 4096] x [1024, 4096]^T
}
#: The pool slice's (K, columns) key of ``TP8_PUBLISH_SPLITK_TACTICS``.
POOL_SLICE = (UNPOOL_HIDDEN, POOL_HIDDEN // 8)
#: The unpool slice's (K, columns) key of ``TP8_PUBLISH_SPLITK_TACTICS``.
UNPOOL_SLICE = (POOL_HIDDEN, UNPOOL_HIDDEN // 8)
#: (SM count, pool producer key, unpool producer key). The census first ran keyed on the hash of
#: flashinfer's kernel file: the build with 64-row tiles, and that build with the deeper stages in
#: oversized shared memory (128 checks, 0 failures), both with these tactics at 212 SMs. The entry
#: below is the latter census carried over to ``ops/gemm/splitk_gemm.py``: for these two bias-free
#: split-K-4 tactics, without the reduce-scatter epilogue (its branches are compile-time out), that
#: kernel traces the same code at the same launch (opt-in shared memory, mailbox v4, owner store,
#: PDL). A census rerun on the unified file confirms it.
#: The md5 is of the device code as formatted in this tree; its AST is the census build's, so the
#: census carries over.
CERTIFIED_SPLITK_PRODUCERS_TP8 = frozenset(
    {
        (
            212,
            ("534e6f639ccb0b27b855884d278a2883", (64, 16, 4, 10), "owner", "v4", "opt-in", True),
            ("534e6f639ccb0b27b855884d278a2883", (64, 32, 4, 8), "owner", "v4", "opt-in", True),
        ),
        # The 65..128-row one-launch tiles (WIDE_POOL_TILE 64x32, WIDE_UNPOOL_TILE 64x64): census
        # (test_modeling_v2_wide128_bits.py, 212 SMs): under a concurrent poller every slot element read only as the sentinel
        # or its final value and was observed before its store, at 65 / 72 / 96 / 104 / 120 / 127 / 128
        # rows, two trials each; each row bitwise the 33..64-row tactic and the 8-row cells (18 passed).
        (
            212,
            ("534e6f639ccb0b27b855884d278a2883", (64, 32, 4, 8), "owner", "v4", "opt-in", True),
            ("534e6f639ccb0b27b855884d278a2883", (64, 64, 4, 5), "owner", "v4", "opt-in", True),
        ),
        # tep8_publish_splitk__POOL_CARVEOUT's right-sized pool tiles (64x32s3 / 64x64s2 / 64x32s2: the request is the
        # allocator's bytes + 1 KiB, the kernel carveout 100): census (test_modeling_v2_wide128_bits.py, 212 SMs): under
        # a concurrent poller every slot element
        # read only as the sentinel or its final value and was observed before its store, at 97 / 104 / 128 / 129 / 160 /
        # 192 / 200 / 255 / 256 rows, two trials each; each row bitwise WIDE_POOL_TILE 64x64's one launch, the 33..64-row
        # tactic and the 8-row cells. Only the gate's flattened key set reads this entry (no publisher key has 4 fields).
        # 64x32s3 at 33..96 rows (POOL_CARVEOUT_LOW / _MID bands, census): through publish_projection at 33 / 40 / 48 / 56 / 63 / 64 /
        # 65 / 72 / 80 / 96 rows, two trials each, every slot element read only as the sentinel or its final value and
        # observed before its store, bitwise the default path.
        (
            212,
            ("534e6f639ccb0b27b855884d278a2883", (64, 32, 4, 3), "owner", "v4", 100352, True),
            ("534e6f639ccb0b27b855884d278a2883", (64, 64, 4, 2), "owner", "v4", 116736, True),
            ("534e6f639ccb0b27b855884d278a2883", (64, 32, 4, 2), "owner", "v4", 75776, True),
        ),
    }
)
#: Whether the kernel launches with programmatic dependent launch (the model's ``dispatch.LAUNCH_PDL``): it reads only
#: the weight (a parameter) before its dependency wait, and stores into the slot only after it.
_SPLITK_PDL = True
_splitk_state: dict = {}


def _splitk_site_key(
    splitk, tactic: Tuple[int, int, int, int], rows=(SPLITK_MIN_ROWS, SPLITK_MAX_ROWS)
):
    """The producer key of one site's tactic, the same at every row count of ``rows`` (the served
    ones by default), else None."""
    keys = {splitk.producer_key(r, splitk.SplitKTactic(*tactic), _SPLITK_PDL) for r in rows}
    return keys.pop() if len(keys) == 1 else None


def _wide_tile_tactic(
    splitk, site: str, knob: str, tile: str, tactic, fallback: str = "its 33..64-row tile"
):
    """``tactic`` (``site``'s one-launch tile named ``tile`` by the lever's ``knob``) when its producer
    key at the one launch's options is a certified key of this SM count (any site's), else None: the
    ``fallback`` tile publishes, logged as an ERROR when the knob cannot engage (an uncertified key, or
    no key: the census gate fails then too), a warning when MAX_ROWS 64 leaves it no band."""
    try:
        sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        key = _splitk_site_key(splitk, tactic, (SPLITK_MAX_ROWS,))
    except Exception as error:  # noqa: BLE001 - no key: the served tile publishes
        sms, key = None, f"unavailable ({error!r})"
    certified = {
        key for entry in CERTIFIED_SPLITK_PRODUCERS_TP8 if entry[0] == sms for key in entry[1:]
    }
    no_band = (
        SPLITK_WIDE_MAX_ROWS <= SPLITK_MAX_ROWS or SPLITK_WIDE_TILE_MIN_ROWS > SPLITK_WIDE_MAX_ROWS
    )
    if no_band or key not in certified:
        (logger.warning if no_band else logger.error)(
            f"[musespark_open] projection_publish: tep8_publish_splitk {knob} {tile} ignored: "
            + (
                f"no one-launch band (MAX_ROWS {SPLITK_WIDE_MAX_ROWS}, WIDE_TILE_MIN_ROWS "
                f"{SPLITK_WIDE_TILE_MIN_ROWS})"
                if no_band
                else f"its producer key {key} is not certified at {sms} SMs"
            )
            + f"; the {site} keeps {fallback}"
        )
        return None
    logger.info(
        f"[musespark_open] projection_publish: tep8_publish_splitk {knob} {tile}: the {site} slice "
        f"of {SPLITK_WIDE_TILE_MIN_ROWS}..{SPLITK_WIDE_MAX_ROWS}-row steps publishes in one launch of "
        f"{tactic} (a certified producer key; split_k 4: each row's one-request bits)"
        + (
            f"; {SPLITK_MAX_ROWS + 1}..{SPLITK_WIDE_TILE_MIN_ROWS - 1} rows keep the served tile "
            "(WIDE_TILE_MIN_ROWS)"
            if SPLITK_WIDE_TILE_MIN_ROWS > SPLITK_MAX_ROWS + 1
            else ""
        )
    )
    return tactic


def _carveout_pool_tactic(splitk):
    """``TEP8_POOL_CARVEOUT_TACTIC`` for the POOL_CARVEOUT_MID band when its producer key (at the 64-row launch's
    options, which every 33..64-row call and every one launch compiles with) is certified at this SM count, else None
    (the served tiles publish, with an ERROR line)."""
    tactic = TEP8_POOL_CARVEOUT_TACTIC
    try:
        sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        key = _splitk_site_key(splitk, tactic, (SPLITK_MIN_ROWS, SPLITK_MAX_ROWS))
    except Exception as error:  # noqa: BLE001 - no key: the served tiles publish
        sms, key = None, f"unavailable ({error!r})"
    certified = {
        k for entry in CERTIFIED_SPLITK_PRODUCERS_TP8 if entry[0] == sms for k in entry[1:]
    }
    bands = f"{TEP8_POOL_CARVEOUT_MID_MIN_ROWS}..{SPLITK_WIDE_TILE_MIN_ROWS - 1} rows"
    if key not in certified:
        logger.error(
            f"[musespark_open] projection_publish: tep8_publish_splitk POOL_CARVEOUT_MID ({bands}) ignored: "
            f"{TEP8_POOL_CARVEOUT_TILE} {tactic}'s producer key {key} is not certified at {sms} SMs; the pool keeps "
            "its served tiles there"
        )
        return None
    logger.info(
        f"[musespark_open] projection_publish: tep8_publish_splitk POOL_CARVEOUT_MID: the pool slice of {bands} "
        f"publishes from {TEP8_POOL_CARVEOUT_TILE} {tactic} (a certified producer key; split_k 4: each row's one-request "
        "bits); the unpool keeps its tiles"
    )
    return tactic


def _h1_pool_tactic(splitk):
    """(H1_POOL_TACTIC) ``_H1_POOL_TACTICS[_H1_POOL_TACTIC_NAME]`` when its producer key is certified here (after adding it to
    splitk_gemm's ``right_sized`` set), else None with an ERROR line."""
    import dataclasses

    name = _H1_POOL_TACTIC_NAME
    if name not in _H1_POOL_TACTICS:
        logger.error(
            f"[musespark_open] projection_publish: MUSESPARK_OPEN_H1_POOL_TACTIC {name!r} is not one of {list(_H1_POOL_TACTICS)}"
        )
        return None
    tactic = _H1_POOL_TACTICS[name]
    try:
        sized = tuple(dataclasses.astuple(t) for t in splitk._RIGHT_SIZED)
        if tactic not in sized:
            splitk.configure(
                mailbox_v4=splitk._MAILBOX_V4,
                oversized_smem=splitk._OVERSIZED_SMEM,
                rs_split_k=splitk._RS_SPLIT_K,
                wide64=splitk._WIDE64,
                right_sized=sized + (tactic,),
                carveout=splitk._RIGHT_SIZED_CARVEOUT,
            )
        sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        key = _splitk_site_key(splitk, tactic, (SPLITK_MIN_ROWS, SPLITK_MAX_ROWS))
    except Exception as error:  # noqa: BLE001 - no key: the carve tile publishes
        sms, key = None, f"unavailable ({error!r})"
    if (sms, key) not in _H1_POOL_CERTIFIED:
        logger.error(
            f"[musespark_open] projection_publish: MUSESPARK_OPEN_H1_POOL_TACTIC {name} {tactic} ignored: its producer "
            f"key {key} is not certified at {sms} SMs; the pool keeps the POOL_CARVEOUT tile"
        )
        return None
    logger.warning(
        f"[musespark_open] projection_publish: H1_POOL_TACTIC engaged: the pool slice of {_H1_POOL_ROWS[0]}..{_H1_POOL_ROWS[1]} "
        f"rows publishes from {name} {tactic} (right-sized, certified key {key}; split_k 4: each row's one-request bits)"
    )
    return tactic


def _wide_pool_tactic(splitk):
    """``TEP8_POOL_CARVEOUT_TACTIC`` when set and certified, else ``SPLITK_WIDE_POOL_TILE``'s tactic, or
    None (``_wide_tile_tactic``)."""
    if TEP8_POOL_CARVEOUT_TACTIC is not None:
        tactic = _wide_tile_tactic(
            splitk,
            "pool",
            "POOL_CARVEOUT_TILE",
            TEP8_POOL_CARVEOUT_TILE,
            TEP8_POOL_CARVEOUT_TACTIC,
            fallback=f"WIDE_POOL_TILE {SPLITK_WIDE_POOL_TILE}",
        )
        if tactic is not None:
            return tactic
    if SPLITK_WIDE_POOL_TILES[SPLITK_WIDE_POOL_TILE] is None:
        return None
    return _wide_tile_tactic(
        splitk,
        "pool",
        "WIDE_POOL_TILE",
        SPLITK_WIDE_POOL_TILE,
        SPLITK_WIDE_POOL_TILES[SPLITK_WIDE_POOL_TILE],
    )


def _wide_unpool_tactic(splitk):
    """``SPLITK_WIDE_UNPOOL_TILE``'s tactic, or None (``_wide_tile_tactic``)."""
    return _wide_tile_tactic(
        splitk,
        "unpool",
        "WIDE_UNPOOL_TILE",
        SPLITK_WIDE_UNPOOL_TILE,
        SPLITK_WIDE_UNPOOL_TILES[SPLITK_WIDE_UNPOOL_TILE],
    )


def splitk_min_rows() -> int:
    """The fewest rows the split-K producer publishes: ``PUBLISH_MIN_ROWS`` once ``_splitk_publisher``
    accepted the band below 33 (``_splitk_state["low"]``), else ``SPLITK_MIN_ROWS``."""
    return PUBLISH_MIN_ROWS if _splitk_state.get("low") else SPLITK_MIN_ROWS


def publish_min_rows() -> int:
    """The fewest rows of a TP8 decode step the publication takes: ``MIN_ROWS`` (33), or the
    ``tep8_publish_splitk`` lever's MIN_ROWS when the split-K producer publishes and its key at that
    row count is the certified one (``_splitk_publisher``). Rank-uniform: the plan, the files and the
    device type decide."""
    if PUBLISH_MIN_ROWS >= MIN_ROWS or _splitk_publisher() is None:
        return MIN_ROWS
    return splitk_min_rows()


def _splitk_publisher():
    """``(run_splitk_dense, SplitKTactic)`` when the split-K producer is selected and certified here, else None.

    Decided once per ``configure`` and logged once; every rank decides alike (same plan, files and
    device type).
    """
    if "publisher" in _splitk_state:
        return _splitk_state["publisher"]
    publisher, reason = None, None
    if not TEP8_PUBLISH_SPLITK:
        _splitk_state["publisher"] = None
        return None
    try:
        from ..gemm import splitk_gemm as splitk

        enabled = getattr(splitk, "_wide64_enabled", None)
        if enabled is None or not enabled():
            reason = (
                "the split-K kernel does not serve 33..64 rows (needs its wide64 setting, the "
                "tep8_wide64_splitk lever)"
            )
        else:
            key = (
                torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count,
                _splitk_site_key(
                    splitk, TP8_PUBLISH_SPLITK_TACTICS[(UNPOOL_HIDDEN, POOL_HIDDEN // 8)]
                ),
                _splitk_site_key(
                    splitk, TP8_PUBLISH_SPLITK_TACTICS[(POOL_HIDDEN, UNPOOL_HIDDEN // 8)]
                ),
            )
            if key not in CERTIFIED_SPLITK_PRODUCERS_TP8:
                reason = f"the split-K producer census does not cover {key}"
            else:
                publisher = (splitk.run_splitk_dense, splitk.SplitKTactic)
                if PUBLISH_MIN_ROWS < SPLITK_MIN_ROWS:
                    # The band below 33 publishes only with the certified key at its first row.
                    low = tuple(
                        _splitk_site_key(
                            splitk, TP8_PUBLISH_SPLITK_TACTICS[site], (PUBLISH_MIN_ROWS,)
                        )
                        for site in (
                            (UNPOOL_HIDDEN, POOL_HIDDEN // 8),
                            (POOL_HIDDEN, UNPOOL_HIDDEN // 8),
                        )
                    )
                    _splitk_state["low"] = low == key[1:]
                    if not _splitk_state["low"]:
                        logger.warning(
                            "[musespark_open] projection_publish: tep8_publish_splitk MIN_ROWS "
                            f"{PUBLISH_MIN_ROWS} ignored: the split-K producer key at "
                            f"{PUBLISH_MIN_ROWS} rows {low} is not the certified one; decode steps "
                            f"below {SPLITK_MIN_ROWS} rows keep the 9..32-row path"
                        )
    except Exception as error:  # noqa: BLE001 - an unusable producer keeps cuBLAS
        reason = f"split-K kernel unavailable ({error!r})"
    if publisher is not None and (
        TEP8_POOL_CARVEOUT_TACTIC is not None
        or SPLITK_WIDE_POOL_TILES[SPLITK_WIDE_POOL_TILE] is not None
    ):
        _splitk_state["wide_pool"] = _wide_pool_tactic(splitk)
    if (
        publisher is not None
        and TEP8_POOL_CARVEOUT_TACTIC is not None
        and TEP8_POOL_CARVEOUT_MID_MIN_ROWS
    ):
        _splitk_state["carveout_pool"] = _carveout_pool_tactic(splitk)
        if _H1_POOL_TACTIC_NAME and _splitk_state["carveout_pool"] is not None:
            _splitk_state["h1_pool"] = _h1_pool_tactic(splitk)
    if publisher is not None and SPLITK_WIDE_UNPOOL_TILES[SPLITK_WIDE_UNPOOL_TILE] is not None:
        _splitk_state["wide_unpool"] = _wide_unpool_tactic(splitk)
    if publisher is not None:
        wide = (
            f" ({SPLITK_MAX_ROWS + 1}..{SPLITK_WIDE_MAX_ROWS} rows in one launch of the same "
            "tactics)"
            if SPLITK_WIDE_MAX_ROWS > SPLITK_MAX_ROWS
            else ""
        )
        logger.info(
            "[musespark_open] projection_publish: TP8 pool / unpool slices of "
            f"{splitk_min_rows()}..{SPLITK_WIDE_MAX_ROWS}-row steps publish from flashinfer split-K "
            f"(tep8_publish_splitk){wide}"
        )
        if _splitk_state.get("low"):
            logger.info(
                "[musespark_open] projection_publish: tep8_publish_splitk MIN_ROWS "
                f"{PUBLISH_MIN_ROWS}: decode steps of {PUBLISH_MIN_ROWS}..{SPLITK_MIN_ROWS - 1} rows "
                "publish and join as 33..64-row steps do (split-K only, the 33..64-row tactics and "
                "producer key), instead of the 9..32-row gathers"
            )
    else:
        logger.warning(
            "[musespark_open] projection_publish: tep8_publish_splitk ignored, cuBLAS publishes: "
            f"{reason}"
        )
    _splitk_state["publisher"] = publisher
    return publisher


#: ``tep8_pool_programmatic`` (``configure``; the ``tep8_pool_programmatic_fork`` lever) gives the
#: TP8 pool slice GEMM of a 33..64-row step (on the MoE preparation stream) a programmatic edge from
#: the post-attention hop instead of the full edge of the stream fork. At TEP8 bs4-8 the pool GEMM
#: starts 3.3-4.5 us after the wide hop ends (bs8: 4.35-4.77 us, p10-p90), while the router GEMM --
#: the hop's programmatic dependent on the main stream -- starts before it ends; the pool chain
#: (GEMM, consumer) then trails the router chain by ~4.3 us per layer and is the join's critical
#: input. With the edge programmatic the hop's trigger launches both dependents (a grid may have
#: two; CUDA 13.4 graphs take a kernel node with two outgoing programmatic edges): the split-K GEMM
#: stages its weight slice before ``griddepcontrol.wait`` and reads the hop's output, and stores
#: into the transport, only after it -- so only launch order and edges change (bitwise). Taken only
#: while capturing, only when the split-K producer (``_splitk_tactic``) publishes the call (a kernel
#: that waits on its prerequisite grid before reading), and only when the stream fork's source was
#: exactly one kernel node.
TEP8_POOL_PROGRAMMATIC = False

#: ``tep8_join_pdl`` (``configure``; the ``tep8_publish_join`` lever) launches the post-FFN join
#: (``UnpoolPublishJoin``, ``_unpool_publish_join_kernel``) with programmatic dependent launch and
#: an entry trigger, when the model launches with PDL (``dispatch.LAUNCH_PDL``). Every program first
#: waits for its prerequisite grid (``griddepcontrol.wait``, before any read: the residual, the
#: gains and the poll of the transport all follow it), then releases its dependents
#: (``griddepcontrol.launch_dependents``). The next layer's QKV GEMM -- flashinfer's split-K, a PDL
#: launch that stages its weight slice before its own dependency wait and reads the join's output
#: only after it -- then becomes resident on the SMs the join's programs leave and streams its
#: weight while the join waits for the exchange; it can read ``next_input`` only after this grid
#: completes, and the join's completion still implies its predecessor's (the join waited). Only
#: launch order changes: bitwise. Off: the plain launch.
TEP8_JOIN_PDL = False

#: ``join_entry_trigger`` (``configure``; the ``tep8_publish_join`` lever's ENTRY_TRIGGER): under
#: ``tep8_join_pdl`` the post-FFN join releases its dependents at entry, before its own
#: ``griddepcontrol.wait``, instead of right after it. The next layer's QKV GEMM then becomes resident
#: while the unpool GEMM (the join's predecessor) still runs and stages its weight beside the MoE tail
#: (the HBM is idle there: the experts are done, the finalize is an exchange); as with the 8- / 32-row
#: boundaries' entry release (``boundary_early_release``). Its own ``griddepcontrol.wait`` still returns
#: only once the join completed, which implies the unpool GEMM's completion (the join waits for it
#: before any read): launch order only, bitwise. Off: the trigger after the wait.
JOIN_ENTRY_TRIGGER = False


_join_pdl_logged: list = []


def _join_pdl() -> bool:
    """Whether the join launches with PDL: the gate, and the model launching with PDL (logged once)."""
    if not TEP8_JOIN_PDL:
        return False
    try:
        from ...dispatch import LAUNCH_PDL
    except Exception:  # noqa: BLE001 - no model dispatch module: keep the plain launch
        return False
    if not _join_pdl_logged:
        _join_pdl_logged.append(True)
        logger.info(
            "[musespark_open] projection_publish: tep8_join_pdl: the post-FFN join launches "
            f"{'with PDL and an entry trigger' if LAUNCH_PDL else 'plain (the model launches without PDL)'}"
        )
    return bool(LAUNCH_PDL)


#: ``join_cluster`` (``configure``; the ``tep8_publish_join`` lever) runs the post-FFN join
#: (``UnpoolPublishJoin``) as a cluster kernel (NVRTC, CUDA C++) instead of the Triton program a
#: row: the same 512 threads a row as the Triton join (layout #blocked: Triton thread T owns
#: elements [8T, 8T+8) and [4096+8T, 4096+8T+8)) split over a cluster of CL CTAs (8 up to 128 rows,
#: 4 above), with the arithmetic of the PTX Triton emits for this kernel at BLOCK_H 8192 and 16
#: warps, operation for operation: the BF16 gain product, the fma / add in-thread tree, the
#: xor-16..1 warp butterfly, the 16 warp sums reduced in the order every lane of Triton's xor-8..1
#: cross-warp butterfly computes (shared across the cluster through DSMEM st.async + mbarrier),
#: div.full.f32 by 8192, rsqrt.approx.ftz.f32, fma(residual, alpha, normed * beta), and the
#: FP32-residual variant's mul / add next-variance tree. Bitwise the Triton join on every output
#: (checked at worlds 16 / 8 / 4, rows 33..448, NORM_FP32 0 / 1, gain on, 3 seeds each; the
#: transport polled per thread and reset to the sentinel as the Triton join does: each element still
#: has one reader and one resetter). Launched as the Triton join is launched: with PDL and an entry
#: trigger under ``tep8_join_pdl``, plain otherwise. Compiled with NVRTC on the first eager call per
#: (device, gain, FP32 residual, cluster); a call inside a capture before that keeps the Triton join
#: (logged once). Off: the Triton join exactly.
JOIN_CLUSTER = False
#: Rows from which the cluster size is 4 (measured: CL 8 -2.07 / -1.89 / -1.50 us at 40 / 64 / 128
#: rows, CL 4 -0.80 at 192 where CL 8 ties).
JOIN_CLUSTER_4_FROM_ROWS = 129
#: ``join_carveout`` (``configure``; ``tep8_publish_join``'s CARVEOUT, 0 = unset): the cluster join kernel's
#: CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, set once on each compiled function. Unset, the
#: driver runs the join (144 B of static shared memory) in a small-shared-memory configuration, and the
#: next layer's 2-CTA QKV GEMM (221 KB a CTA, PDL-launched at the join's entry trigger) starts only as the
#: join's CTAs exit; at 100 those SMs keep the full shared memory and the GEMM's CTAs can become resident
#: beside the polling join. Launch placement only: the same bytes.
JOIN_CARVEOUT = 0
#: ``join_carveout_rows``: the row counts whose joins take ``JOIN_CARVEOUT``
#: (the 2-CTA QKV band, 65..128 rows by default); every other call launches as served. ``join_carveout_post_wait``
#: (CARVEOUT_POST_WAIT): in that band the join releases its dependents after its dependency wait instead of at entry,
#: so the early-resident QKV's weight prefetch overlaps the join's polling rather than this rank's unpool GEMM.
JOIN_CARVEOUT_ROWS: Tuple[int, int] = (65, 128)
JOIN_CARVEOUT_POST_WAIT = False
#: Join no-wait (``NOWAIT``, off in this build; Q1, load order only): the post-FFN cluster
#: join of a ``NOWAIT_ROWS`` (129..256) row call drops its ``griddepcontrol.wait`` when
#: this rank's unpool publish of the same layer was launched by a producer that cannot fire its PDL trigger before its
#: own wait : cuBLAS (``torch.mm``, no trigger), or a split-K tactic with
#: ``0 < ab_stages < K tiles per split`` (its weight DMA warp blocks on empty barriers until the MMA has consumed the
#: activations, which come after the producer's wait). Then the join launches only after every unpool CTA is past
#: its wait (upstream complete and flushed), and the slots it reads are covered by the sentinel poll. Any other
#: producer (an early-trigger / weight-stationary tactic) keeps the wait.
NOWAIT = False
NOWAIT_ROWS = (129, 256)
_NOWAIT_SAFE = [False]
_NOWAIT_LOGGED: list = []


def _nowait_note_unpool(tactic, k: int) -> None:
    """Record whether this unpool publish's producer is wait-safe for a no-wait join (``tactic`` None = cuBLAS)."""
    if tactic is None:
        _NOWAIT_SAFE[0] = True
        return
    # NOTE: valid for the image's split-K kernel only. A weight-stationary (WSU) producer issues all weight tiles and
    # triggers at entry regardless of ab_stages: it must never reach here as "safe" (the wsu-h1 bundle needs the 6c
    # load-move + fence join instead).
    st, sk = int(getattr(tactic, "ab_stages", 0) or 0), int(getattr(tactic, "split_k", 1) or 1)
    _NOWAIT_SAFE[0] = 0 < st < (int(k) // 128) // sk


_JOIN_CL_FN: dict = {}
_JOIN_CL_LOGGED: list = []


def configure(
    *,
    tep8_publish_splitk: bool = False,
    tep8_publish_splitk_max_rows: int = 64,
    tep8_publish_splitk_min_rows: int = MIN_ROWS,
    tep8_publish_splitk_wide_pool_tile: str = "64x16",
    tep8_publish_splitk_wide_unpool_tile: str = "64x32",
    tep8_publish_splitk_wide_tile_min_rows: int = SPLITK_MAX_ROWS + 1,
    tep8_publish_splitk_pool_carveout_tactic: Optional[Tuple[int, int, int, int]] = None,
    tep8_publish_splitk_pool_carveout_tile: str = "",
    tep8_publish_splitk_pool_carveout_mid_min_rows: int = 0,
    tep8_pool_programmatic: bool = False,
    tep8_join_pdl: bool = False,
    join_cluster: bool = False,
    join_entry_trigger: bool = False,
    join_carveout: int = 0,
    join_carveout_rows: Tuple[int, int] = (65, 128),
    join_carveout_post_wait: bool = False,
) -> None:
    """Set the TP8 publication and post-FFN join settings this module reads at install and launch.

    ``lever_settings.apply`` sets them from the model's plan before any install. The defaults
    are the cuBLAS publication, the full stream-fork edge and the plain Triton join.

    Args:
        tep8_publish_splitk: TP8 slices of 33..``tep8_publish_splitk_max_rows`` rows publish from
            the split-K kernel when its producer is certified (``TEP8_PUBLISH_SPLITK``).
        tep8_publish_splitk_max_rows: that bound (``SPLITK_WIDE_MAX_ROWS``): 64..
            ``SPLITK_WIDE_LIMIT``; above 64 rows one launch per slice (``_run_splitk_wide``).
        tep8_publish_splitk_min_rows: the fewest rows of a step the publication takes
            (``PUBLISH_MIN_ROWS``): ``PUBLISH_MIN_LIMIT``..``MIN_ROWS``; below 33 only with the
            split-K producer (``publish_min_rows``).
        tep8_publish_splitk_wide_pool_tile: the pool slice's tile at 65..
            ``tep8_publish_splitk_max_rows`` rows (``SPLITK_WIDE_POOL_TILE``), a name of
            ``SPLITK_WIDE_POOL_TILES``.
        tep8_publish_splitk_wide_unpool_tile: the unpool slice's tile there
            (``SPLITK_WIDE_UNPOOL_TILE``), a name of ``SPLITK_WIDE_UNPOOL_TILES``.
        tep8_publish_splitk_wide_tile_min_rows: the fewest rows of a slice that takes those two
            tiles (``SPLITK_WIDE_TILE_MIN_ROWS``): ``SPLITK_MAX_ROWS`` + 1..``SPLITK_WIDE_LIMIT``.
        tep8_publish_splitk_pool_carveout_tactic: the pool slice's right-sized one-launch tactic
            (``TEP8_POOL_CARVEOUT_TACTIC``; split_k 4), named ``tep8_publish_splitk_pool_carveout_tile``;
            None: WIDE_POOL_TILE's.
        tep8_publish_splitk_pool_carveout_mid_min_rows: ``TEP8_POOL_CARVEOUT_MID_MIN_ROWS`` (0, or 65..``SPLITK_WIDE_LIMIT``).
        tep8_pool_programmatic: the TP8 pool slice GEMM's fork edge from the post-attention hop
            is made programmatic while capturing (``TEP8_POOL_PROGRAMMATIC``).
        tep8_join_pdl: the post-FFN join launches with PDL and an entry trigger
            (``TEP8_JOIN_PDL``).
        join_cluster: the post-FFN join runs as the bitwise cluster kernel (``JOIN_CLUSTER``).
        join_entry_trigger: under ``tep8_join_pdl`` the join releases its dependents at entry
            (``JOIN_ENTRY_TRIGGER``).
        join_carveout: the cluster join's preferred shared-memory carveout, 0 (unset) or 1..100
            (``JOIN_CARVEOUT``; placement only), on ``join_carveout_rows`` (``JOIN_CARVEOUT_ROWS``) only.
        join_carveout_post_wait: in that band the join triggers after its wait (``JOIN_CARVEOUT_POST_WAIT``).

    Raises:
        ValueError: for a ``tep8_publish_splitk_max_rows`` outside
            ``SPLITK_MAX_ROWS``..``SPLITK_WIDE_LIMIT`` or a ``tep8_publish_splitk_min_rows``
            outside ``PUBLISH_MIN_LIMIT``..``MIN_ROWS``, or a
            ``tep8_publish_splitk_wide_pool_tile`` not in ``SPLITK_WIDE_POOL_TILES`` (or an unpool
            tile not in ``SPLITK_WIDE_UNPOOL_TILES``), or a ``tep8_publish_splitk_wide_tile_min_rows``
            outside ``SPLITK_MAX_ROWS`` + 1..``SPLITK_WIDE_LIMIT``; nothing is set then.
    """
    global \
        TEP8_PUBLISH_SPLITK, \
        TEP8_POOL_PROGRAMMATIC, \
        TEP8_JOIN_PDL, \
        JOIN_CLUSTER, \
        JOIN_ENTRY_TRIGGER
    global SPLITK_WIDE_MAX_ROWS, PUBLISH_MIN_ROWS, SPLITK_WIDE_POOL_TILE, SPLITK_WIDE_UNPOOL_TILE
    global SPLITK_WIDE_TILE_MIN_ROWS, TEP8_POOL_CARVEOUT_TACTIC, TEP8_POOL_CARVEOUT_TILE
    global JOIN_CARVEOUT, JOIN_CARVEOUT_ROWS, JOIN_CARVEOUT_POST_WAIT
    if not 0 <= int(join_carveout) <= 100:
        raise ValueError(f"projection_publish: join_carveout {join_carveout} is outside 0..100")
    band_lo, band_hi = (int(v) for v in join_carveout_rows)
    if not 1 <= band_lo <= band_hi:
        raise ValueError(
            f"projection_publish: join_carveout_rows {join_carveout_rows} is not an ascending row band"
        )
    carveout_tactic = (
        None
        if tep8_publish_splitk_pool_carveout_tactic is None
        else tuple(int(f) for f in tep8_publish_splitk_pool_carveout_tactic)
    )
    if carveout_tactic is not None and (len(carveout_tactic) != 4 or carveout_tactic[2] != 4):
        raise ValueError(
            "projection_publish: tep8_publish_splitk_pool_carveout_tactic "
            f"{carveout_tactic} is not a split_k 4 tactic (mma_m, mma_n, 4, ab_stages)"
        )
    carve_mid = int(tep8_publish_splitk_pool_carveout_mid_min_rows)
    if carve_mid and not SPLITK_MAX_ROWS + 1 <= carve_mid <= SPLITK_WIDE_LIMIT:
        raise ValueError(
            f"projection_publish: tep8_publish_splitk_pool_carveout_mid_min_rows {carve_mid} is not 0 or "
            f"{SPLITK_MAX_ROWS + 1}..{SPLITK_WIDE_LIMIT}"
        )
    tile_rows = int(tep8_publish_splitk_wide_tile_min_rows)
    if not SPLITK_MAX_ROWS + 1 <= tile_rows <= SPLITK_WIDE_LIMIT:
        raise ValueError(
            f"projection_publish: tep8_publish_splitk_wide_tile_min_rows {tile_rows} is outside "
            f"{SPLITK_MAX_ROWS + 1}..{SPLITK_WIDE_LIMIT}"
        )
    if tep8_publish_splitk_wide_unpool_tile not in SPLITK_WIDE_UNPOOL_TILES:
        raise ValueError(
            "projection_publish: tep8_publish_splitk_wide_unpool_tile "
            f"{tep8_publish_splitk_wide_unpool_tile!r} is not one of {list(SPLITK_WIDE_UNPOOL_TILES)}"
        )
    if tep8_publish_splitk_wide_pool_tile not in SPLITK_WIDE_POOL_TILES:
        raise ValueError(
            "projection_publish: tep8_publish_splitk_wide_pool_tile "
            f"{tep8_publish_splitk_wide_pool_tile!r} is not one of {list(SPLITK_WIDE_POOL_TILES)}"
        )
    wide_rows = int(tep8_publish_splitk_max_rows)
    if not SPLITK_MAX_ROWS <= wide_rows <= SPLITK_WIDE_LIMIT:
        raise ValueError(
            f"projection_publish: tep8_publish_splitk_max_rows {wide_rows} is outside "
            f"{SPLITK_MAX_ROWS}..{SPLITK_WIDE_LIMIT}"
        )
    low_rows = int(tep8_publish_splitk_min_rows)
    if not PUBLISH_MIN_LIMIT <= low_rows <= MIN_ROWS:
        raise ValueError(
            f"projection_publish: tep8_publish_splitk_min_rows {low_rows} is outside "
            f"{PUBLISH_MIN_LIMIT}..{MIN_ROWS}"
        )
    SPLITK_WIDE_MAX_ROWS = wide_rows
    PUBLISH_MIN_ROWS = low_rows
    SPLITK_WIDE_POOL_TILE = str(tep8_publish_splitk_wide_pool_tile)
    SPLITK_WIDE_UNPOOL_TILE = str(tep8_publish_splitk_wide_unpool_tile)
    SPLITK_WIDE_TILE_MIN_ROWS = tile_rows
    TEP8_POOL_CARVEOUT_TACTIC = carveout_tactic
    TEP8_POOL_CARVEOUT_TILE = str(tep8_publish_splitk_pool_carveout_tile)
    global TEP8_POOL_CARVEOUT_MID_MIN_ROWS
    TEP8_POOL_CARVEOUT_MID_MIN_ROWS = carve_mid
    TEP8_PUBLISH_SPLITK = bool(tep8_publish_splitk)
    TEP8_POOL_PROGRAMMATIC = bool(tep8_pool_programmatic)
    TEP8_JOIN_PDL = bool(tep8_join_pdl)
    JOIN_CLUSTER = bool(join_cluster)
    JOIN_ENTRY_TRIGGER = bool(join_entry_trigger)
    JOIN_CARVEOUT = int(join_carveout)
    JOIN_CARVEOUT_ROWS = (band_lo, band_hi)
    JOIN_CARVEOUT_POST_WAIT = bool(join_carveout_post_wait)
    # The split-K producer is decided once from TEP8_PUBLISH_SPLITK (``_splitk_publisher``).
    _splitk_state.clear()
    if JOIN_CLUSTER:
        logger.info(
            "[musespark_open] projection_publish: join_cluster: the post-FFN join of 33..512-row "
            "decode steps runs as the bitwise cluster kernel (8 CTAs a row up to 128 rows, 4 above)"
            + (
                f"; preferred shared-memory carveout {JOIN_CARVEOUT} at {band_lo}..{band_hi} rows"
                + (" (trigger after the wait there)" if JOIN_CARVEOUT_POST_WAIT else "")
                if JOIN_CARVEOUT
                else ""
            )
        )


_JOIN_CL_SRC = r"""
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
#ifndef NORM_FP32
#define NORM_FP32 0
#endif
#ifndef HAS_GAIN
#define HAS_GAIN 1
#endif
#ifndef PUB
#define PUB 1
#endif
#ifndef CL
#define CL 4  // CTAs a row; each runs 512 / CL of the Triton join's 512 threads
#endif
#ifndef ENTRY_TRIG
#define ENTRY_TRIG 0  // join_entry_trigger: release the dependents at entry (before the wait)
#endif
#ifndef CAP
#define CAP 0  // pdlB capture_fold: also store cvt.rn.bf16.f32(updated) into the DFlash capture view
#endif
#define NT (512 / CL)
#define NW (NT / 32)
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ u32 f2bf(float f) { unsigned short r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
__device__ __forceinline__ float rbf(float f) { return bf2f(f2bf(f)); }
__device__ __forceinline__ float div_full(float a, float b) { float r; asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float rsqrt_ftz(float a) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
__device__ __forceinline__ void unpack8(uint4 q, float* v) {
  v[0] = bf2f(q.x & 0xffffu); v[1] = bf2f(q.x >> 16); v[2] = bf2f(q.y & 0xffffu); v[3] = bf2f(q.y >> 16);
  v[4] = bf2f(q.z & 0xffffu); v[5] = bf2f(q.z >> 16); v[6] = bf2f(q.w & 0xffffu); v[7] = bf2f(q.w >> 16); }
__device__ __forceinline__ uint4 ld16(const void* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint4 ld_vol(const void* p) {
  uint4 q; asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w) : "l"(p) : "memory");
  return q; }
__device__ __forceinline__ bool has_sentinel(uint4 q) {
  u32 w[4] = {q.x, q.y, q.z, q.w};
  bool s = false;
#pragma unroll
  for (int i = 0; i < 4; ++i) s |= ((w[i] & 0xffffu) == 0xfffeu) | ((w[i] >> 16) == 0xfffeu);
  return s; }
// Triton's in-thread order (fma tree: the first variance, and the BF16-first next variance)
__device__ __forceinline__ float thread_sum_fma(const float* x, const float* y) {
  const float ax = __fmaf_rn(x[0], x[0], __fmul_rn(x[2], x[2])), ay = __fmaf_rn(x[1], x[1], __fmul_rn(x[3], x[3]));
  const float bx = __fmaf_rn(x[4], x[4], __fmul_rn(x[6], x[6])), by = __fmaf_rn(x[5], x[5], __fmul_rn(x[7], x[7]));
  const float cx = __fmaf_rn(y[0], y[0], __fmul_rn(y[2], y[2])), cy = __fmaf_rn(y[1], y[1], __fmul_rn(y[3], y[3]));
  const float dx = __fmaf_rn(y[4], y[4], __fmul_rn(y[6], y[6])), dy = __fmaf_rn(y[5], y[5], __fmul_rn(y[7], y[7]));
  return __fadd_rn(__fadd_rn(__fadd_rn(ax, bx), __fadd_rn(cx, dx)), __fadd_rn(__fadd_rn(ay, by), __fadd_rn(cy, dy))); }
// the FP32-residual next variance: squares then an add tree, no fma (the PTX Triton emits there)
__device__ __forceinline__ float thread_sum_mul(const float* x, const float* y) {
  float q[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) { q[i] = __fmul_rn(x[i], x[i]); q[8 + i] = __fmul_rn(y[i], y[i]); }
  const float ax = __fadd_rn(q[0], q[2]), ay = __fadd_rn(q[1], q[3]), bx = __fadd_rn(q[4], q[6]), by = __fadd_rn(q[5], q[7]);
  const float cx = __fadd_rn(q[8], q[10]), cy = __fadd_rn(q[9], q[11]), dx = __fadd_rn(q[12], q[14]), dy = __fadd_rn(q[13], q[15]);
  return __fadd_rn(__fadd_rn(__fadd_rn(ax, bx), __fadd_rn(cx, dx)), __fadd_rn(__fadd_rn(ay, by), __fadd_rn(cy, dy))); }
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
// the row total: warp butterfly, the 16 warp sums to every CTA of the row's cluster (st.async + mbarrier),
// then the tree every lane of Triton's cross-warp xor-8/4/2/1 butterfly computes
__device__ __forceinline__ float row_sum(float s, float* wsum, u64* bar, int rank) {
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, off));
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane < CL) {  // lane q sends this warp's sum to CTA q
    u32 raddr, rbar;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(raddr) : "r"(smem_u32(wsum + NW * rank + warp)), "r"(lane));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"(smem_u32(bar)), "r"(lane));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
                 :: "r"(raddr), "r"(__float_as_uint(s)), "r"(rbar) : "memory");
  }
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W;\n}"
               :: "r"(smem_u32(bar)) : "memory");
  float W[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) W[i] = wsum[i];
  const float a0 = __fadd_rn(__fadd_rn(W[0], W[8]), __fadd_rn(W[4], W[12]));
  const float a2 = __fadd_rn(__fadd_rn(W[2], W[10]), __fadd_rn(W[6], W[14]));
  const float a1 = __fadd_rn(__fadd_rn(W[1], W[9]), __fadd_rn(W[5], W[13]));
  const float a3 = __fadd_rn(__fadd_rn(W[3], W[11]), __fadd_rn(W[7], W[15]));
  return __fadd_rn(__fadd_rn(a0, a2), __fadd_rn(a1, a3)); }

extern "C" __global__ void __launch_bounds__(NT)
pubjoin4(float* out, const float* residual, const u16* branch, const u16* gain, const float* alpha, const float* beta,
         float eps, u16* next_out, const u16* next_w, float next_eps, int* guard, int buffer, int world, int capacity,
         int columns, long long guard_rounds, int trigger
#if CAP
         , u16* cap, long long cap_ld
#endif
         ) {
  __shared__ __align__(16) float wsum0[16];
  __shared__ __align__(16) float wsum1[16];
  __shared__ __align__(8) u64 bars[2];
#if ENTRY_TRIG
  if (trigger) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  const int t = threadIdx.x, rank = blockIdx.x % CL, row = blockIdx.x / CL;
  const int T = rank * NT + t;
  const int c0 = 8 * T, c1 = 4096 + 8 * T;
  if (t == 0) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(bars + i)) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 64;" :: "r"(smem_u32(bars + i)) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.aligned;" ::: "memory");
#if !NOWAIT
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
#if !ENTRY_TRIG
  if (trigger) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  // every input first (their latencies overlap), the branch last
  const long long rb = (long long)row * 8192;
  uint4 g0q = ld16(gain + c0), g1q = ld16(gain + c1), w0q = ld16(next_w + c0), w1q = ld16(next_w + c1);
  float r0[8], r1[8], a0[8], a1[8], b0[8], b1[8];
  *reinterpret_cast<float4*>(r0) = *reinterpret_cast<const float4*>(residual + rb + c0);
  *reinterpret_cast<float4*>(r0 + 4) = *reinterpret_cast<const float4*>(residual + rb + c0 + 4);
  *reinterpret_cast<float4*>(r1) = *reinterpret_cast<const float4*>(residual + rb + c1);
  *reinterpret_cast<float4*>(r1 + 4) = *reinterpret_cast<const float4*>(residual + rb + c1 + 4);
  *reinterpret_cast<float4*>(a0) = *reinterpret_cast<const float4*>(alpha + c0);
  *reinterpret_cast<float4*>(a0 + 4) = *reinterpret_cast<const float4*>(alpha + c0 + 4);
  *reinterpret_cast<float4*>(a1) = *reinterpret_cast<const float4*>(alpha + c1);
  *reinterpret_cast<float4*>(a1 + 4) = *reinterpret_cast<const float4*>(alpha + c1 + 4);
  *reinterpret_cast<float4*>(b0) = *reinterpret_cast<const float4*>(beta + c0);
  *reinterpret_cast<float4*>(b0 + 4) = *reinterpret_cast<const float4*>(beta + c0 + 4);
  *reinterpret_cast<float4*>(b1) = *reinterpret_cast<const float4*>(beta + c1);
  *reinterpret_cast<float4*>(b1 + 4) = *reinterpret_cast<const float4*>(beta + c1 + 4);
  float x[8], y[8];
#if PUB
  const int s0 = c0 / columns, s1 = c1 / columns;
  u16* box0 = const_cast<u16*>(branch) + ((long long)(buffer * world + s0) * capacity + row) * columns + (c0 - s0 * columns);
  u16* box1 = const_cast<u16*>(branch) + ((long long)(buffer * world + s1) * capacity + row) * columns + (c1 - s1 * columns);
  uint4 q0 = ld_vol(box0), q1 = ld_vol(box1);
  long long rounds = 0;
  while (has_sentinel(q0) | has_sentinel(q1)) {
    q0 = ld_vol(box0); q1 = ld_vol(box1);
    if (guard_rounds > 0 && ++rounds == guard_rounds) atomicExch_system(guard, 1);
  }
  const uint4 sent = make_uint4(0xfffefffeu, 0xfffefffeu, 0xfffefffeu, 0xfffefffeu);
  *reinterpret_cast<uint4*>(box0) = sent;  // retire the consumed halves
  *reinterpret_cast<uint4*>(box1) = sent;
  unpack8(q0, x); unpack8(q1, y);
#else
  unpack8(ld16(branch + rb + c0), x); unpack8(ld16(branch + rb + c1), y);
#endif
#if HAS_GAIN
  {
    float g0[8], g1[8];
    unpack8(g0q, g0); unpack8(g1q, g1);
#pragma unroll
    for (int i = 0; i < 8; ++i) { x[i] = rbf(__fmul_rn(x[i], g0[i])); y[i] = rbf(__fmul_rn(y[i], g1[i])); }
  }
#endif
  const float inv = rsqrt_ftz(__fadd_rn(div_full(row_sum(thread_sum_fma(x, y), wsum0, bars, rank), 8192.0f), eps));
  float u0[8], u1[8], n0[8], n1[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    u0[i] = __fmaf_rn(r0[i], a0[i], __fmul_rn(rbf(__fmul_rn(inv, x[i])), b0[i]));
    u1[i] = __fmaf_rn(r1[i], a1[i], __fmul_rn(rbf(__fmul_rn(inv, y[i])), b1[i]));
#if NORM_FP32
    n0[i] = u0[i]; n1[i] = u1[i];
#else
    n0[i] = rbf(u0[i]); n1[i] = rbf(u1[i]);
#endif
  }
  float* o = out + rb;
  *reinterpret_cast<float4*>(o + c0) = make_float4(u0[0], u0[1], u0[2], u0[3]);
  *reinterpret_cast<float4*>(o + c0 + 4) = make_float4(u0[4], u0[5], u0[6], u0[7]);
  *reinterpret_cast<float4*>(o + c1) = make_float4(u1[0], u1[1], u1[2], u1[3]);
  *reinterpret_cast<float4*>(o + c1 + 4) = make_float4(u1[4], u1[5], u1[6], u1[7]);
#if CAP
  {  // the DFlash capture: the bytes of the built-in updated.to(bfloat16) (round to nearest even)
    u16* co = cap + (long long)row * cap_ld;
    *reinterpret_cast<uint4*>(co + c0) = make_uint4(f2bf(u0[0]) | (f2bf(u0[1]) << 16), f2bf(u0[2]) | (f2bf(u0[3]) << 16),
                                                f2bf(u0[4]) | (f2bf(u0[5]) << 16), f2bf(u0[6]) | (f2bf(u0[7]) << 16));
    *reinterpret_cast<uint4*>(co + c1) = make_uint4(f2bf(u1[0]) | (f2bf(u1[1]) << 16), f2bf(u1[2]) | (f2bf(u1[3]) << 16),
                                                f2bf(u1[4]) | (f2bf(u1[5]) << 16), f2bf(u1[6]) | (f2bf(u1[7]) << 16));
  }
#endif
#if NORM_FP32
  const float sum2 = thread_sum_mul(n0, n1);
#else
  const float sum2 = thread_sum_fma(n0, n1);
#endif
  const float inv2 = rsqrt_ftz(__fadd_rn(div_full(row_sum(sum2, wsum1, bars + 1, rank), 8192.0f), next_eps));
  float w0[8], w1[8];
  unpack8(w0q, w0); unpack8(w1q, w1);
  u32 p0[4], p1[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    p0[i] = f2bf(__fmul_rn(__fmul_rn(inv2, n0[2 * i]), __fadd_rn(w0[2 * i], 1.0f)))
          | (f2bf(__fmul_rn(__fmul_rn(inv2, n0[2 * i + 1]), __fadd_rn(w0[2 * i + 1], 1.0f))) << 16);
    p1[i] = f2bf(__fmul_rn(__fmul_rn(inv2, n1[2 * i]), __fadd_rn(w1[2 * i], 1.0f)))
          | (f2bf(__fmul_rn(__fmul_rn(inv2, n1[2 * i + 1]), __fadd_rn(w1[2 * i + 1], 1.0f))) << 16);
  }
  u16* no = next_out + rb;
  *reinterpret_cast<uint4*>(no + c0) = make_uint4(p0[0], p0[1], p0[2], p0[3]);
  *reinterpret_cast<uint4*>(no + c1) = make_uint4(p1[0], p1[1], p1[2], p1[3]);
  if (!trigger) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
"""


def _join_cl_size(rows: int) -> int:
    return 4 if rows >= JOIN_CLUSTER_4_FROM_ROWS else 8


def _join_cl_check(r):
    if int(r[0]) != 0:
        raise RuntimeError(f"projection_publish join cluster kernel: CUDA/NVRTC error {r!r}")
    return r[1] if len(r) == 2 else r[1:]


def _join_variants(rows: Optional[int] = None):
    """``(entry trigger, carveout)`` of a join of ``rows`` rows, or (``rows`` None) every variant this
    configuration launches: the served one, and the JOIN_CARVEOUT band's."""
    served = (bool(JOIN_ENTRY_TRIGGER), 0)
    band = (bool(JOIN_ENTRY_TRIGGER) and not JOIN_CARVEOUT_POST_WAIT, int(JOIN_CARVEOUT))
    if not JOIN_CARVEOUT:
        return served if rows is not None else (served,)
    if rows is None:
        return (served, band)
    return band if JOIN_CARVEOUT_ROWS[0] <= rows <= JOIN_CARVEOUT_ROWS[1] else served


def _join_cl_function(
    device: torch.device,
    has_gain: bool,
    norm_fp32: bool,
    cl: int,
    cap: bool = False,
    rows: int = 0,
    nowait: bool = False,
):
    """The compiled cluster join of a ``rows``-row call, or ``None`` if it is not compiled yet and a capture
    is running.

    ``cap`` (pdlB): the variant that also stores the DFlash capture (``-DCAP=1``). An eager compile of
    either variant compiles the other too, and every JOIN_CARVEOUT band variant, so a capture never finds
    only one of them.
    """
    trig, carveout = _join_variants(rows)
    fn = _join_cl_compiled(device, has_gain, norm_fp32, cl, cap, trig, carveout, nowait)
    if fn is not None and not torch.cuda.is_current_stream_capturing():
        for t, c in _join_variants():
            for k in (cap, not cap):
                for nw in (False, True) if NOWAIT else (False,):
                    _join_cl_compiled(device, has_gain, norm_fp32, cl, k, t, c, nw)
    return fn


def _join_cl_compiled(
    device: torch.device,
    has_gain: bool,
    norm_fp32: bool,
    cl: int,
    cap: bool,
    entry_trig: bool,
    carveout: int,
    nowait: bool = False,
):
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (
        index,
        bool(has_gain),
        bool(norm_fp32),
        int(cl),
        bool(entry_trig),
        bool(cap),
        int(carveout),
        bool(nowait),
    )
    fn = _JOIN_CL_FN.get(key)
    if fn is not None:
        return fn
    if torch.cuda.is_current_stream_capturing():
        if not _JOIN_CL_LOGGED:
            _JOIN_CL_LOGGED.append(True)
            logger.warning(
                "[musespark_open] projection_publish: join_cluster: first join inside a CUDA-graph "
                "capture; this capture keeps the Triton join (the cluster kernel compiles on an "
                "eager call)"
            )
        return None
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    major, minor = torch.cuda.get_device_capability(index)
    if (major, minor) != (10, 7):
        raise RuntimeError("projection_publish join cluster kernel: built for sm_107 only")
    prog = _join_cl_check(
        nvrtc.nvrtcCreateProgram(_JOIN_CL_SRC.encode(), b"publish_join_cluster.cu", 0, [], [])
    )
    opts = [
        f"--gpu-architecture=sm_{major}{minor}".encode(),
        b"-std=c++17",
        b"-default-device",
        b"-DPUB=1",
        f"-DHAS_GAIN={int(bool(has_gain))}".encode(),
        f"-DNORM_FP32={int(bool(norm_fp32))}".encode(),
        f"-DCL={int(cl)}".encode(),
        f"-DENTRY_TRIG={int(bool(entry_trig))}".encode(),
        f"-DCAP={int(bool(cap))}".encode(),
        f"-DNOWAIT={int(bool(nowait))}".encode(),
    ]
    r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    if int(r[0]) != 0:
        n = _join_cl_check(nvrtc.nvrtcGetProgramLogSize(prog))
        log = b" " * n
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(
            "projection_publish join cluster kernel: NVRTC compile failed:\n"
            + log.decode(errors="replace")
        )
    n = _join_cl_check(nvrtc.nvrtcGetCUBINSize(prog))
    cubin = b" " * n
    _join_cl_check(nvrtc.nvrtcGetCUBIN(prog, cubin))
    with torch.cuda.device(index):
        mod = _join_cl_check(cu.cuModuleLoadData(cubin))
        f = _join_cl_check(cu.cuModuleGetFunction(mod, b"pubjoin4"))
        if carveout:
            attr = cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
            _join_cl_check((cu.cuFuncSetAttribute(f, attr, int(carveout))[0], None))
    regs = int(
        _join_cl_check(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, f))
    )
    lmem = int(
        _join_cl_check(
            cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f)
        )
    )
    _JOIN_CL_FN[key] = (f, mod)
    logger.info(
        "[musespark_open] projection_publish: join_cluster: post-FFN join cluster kernel "
        f"compiled for sm_{major}{minor} on device {index} (cluster {cl} x {512 // cl} threads, gain {bool(has_gain)}, "
        f"FP32 next-norm residual {bool(norm_fp32)}, entry trigger {bool(entry_trig)}, capture {bool(cap)}, "
        f"carveout {int(carveout) or 'unset'}, no-wait {bool(nowait)}, regs {regs}, "
        f"local {lmem} B)"
    )
    return _JOIN_CL_FN[key]


def _join_cl_launch(
    fn,
    cl,
    rows,
    updated,
    residual,
    receive,
    gain,
    alpha,
    beta,
    post_eps,
    next_input,
    weight,
    pre_eps,
    guard_ptr,
    buffer,
    world,
    capacity,
    columns,
    guard_rounds,
    pdl,
    capture=None,
):
    from cuda.bindings import driver as cu

    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = cl * rows, 1, 1
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 512 // cl, 1, 1
    cfg.sharedMemBytes = 0
    cfg.hStream = cu.CUstream(torch.cuda.current_stream(residual.device).cuda_stream)
    a1 = cu.CUlaunchAttribute()
    a1.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    a1.value.clusterDim.x, a1.value.clusterDim.y, a1.value.clusterDim.z = cl, 1, 1
    attrs = [a1]
    if pdl:
        a2 = cu.CUlaunchAttribute()
        a2.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        a2.value.programmaticStreamSerializationAllowed = 1
        attrs.append(a2)
    cfg.attrs = attrs
    cfg.numAttrs = len(attrs)
    vp, ll, fl, ii = ctypes.c_void_p, ctypes.c_longlong, ctypes.c_float, ctypes.c_int
    args = (
        (
            updated.data_ptr(),
            residual.data_ptr(),
            receive.data_ptr(),
            gain.data_ptr(),
            alpha.data_ptr(),
            beta.data_ptr(),
            float(post_eps),
            next_input.data_ptr(),
            weight.data_ptr(),
            float(pre_eps),
            int(guard_ptr),
            int(buffer),
            int(world),
            int(capacity),
            int(columns),
            int(guard_rounds),
            int(bool(pdl)),
        )
        + (() if capture is None else (capture.data_ptr(), int(capture.stride(0)))),
        (vp, vp, vp, vp, vp, vp, fl, vp, vp, fl, vp, ii, ii, ii, ii, ll, ii)
        + (() if capture is None else (vp, ll)),
    )
    _join_cl_check((cu.cuLaunchKernelEx(cfg, fn[0], args, 0)[0], None))


def capture_dependencies(stream: torch.cuda.Stream):
    """``(nodes, edge_data)`` the next node captured on ``stream`` would depend on, or None when not capturing."""
    from cuda.bindings import runtime as cudart

    err, status, _, _, nodes, edges, count = cudart.cudaStreamGetCaptureInfo(stream.cuda_stream)
    if (
        err != cudart.cudaError_t.cudaSuccess
        or status != cudart.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive
    ):
        return None
    return list(nodes)[:count], list(edges)[:count]


def single_kernel_node(nodes) -> bool:
    """Whether ``nodes`` is exactly one kernel node (the only kind a programmatic edge may start from)."""
    from cuda.bindings import runtime as cudart

    if len(nodes) != 1:
        return False
    err, kind = cudart.cudaGraphNodeGetType(nodes[0])
    return (
        err == cudart.cudaError_t.cudaSuccess
        and kind == cudart.cudaGraphNodeType.cudaGraphNodeTypeKernel
    )


def programmatic_from(stream: torch.cuda.Stream, sources) -> bool:
    """Make the capture edges from ``sources`` to ``stream``'s next node programmatic (from the kernel's programmatic
    port), keeping every other dependency as it is. True when an edge was changed."""
    from cuda.bindings import runtime as cudart

    current = capture_dependencies(stream)
    if current is None:
        return False
    nodes, edges = current
    keys = {int(node) for node in sources}
    changed = False
    new_edges = []
    for node, edge in zip(nodes, edges):
        data = cudart.cudaGraphEdgeData()
        data.from_port, data.to_port, data.type = edge.from_port, edge.to_port, edge.type
        if int(node) in keys:
            data.from_port = cudart.cudaGraphKernelNodePortProgrammatic
            data.type = cudart.cudaGraphDependencyType.cudaGraphDependencyTypeProgrammatic
            changed = True
        new_edges.append(data)
    if not changed:
        return False
    (err,) = cudart.cudaStreamUpdateCaptureDependencies(
        stream.cuda_stream,
        nodes,
        new_edges,
        len(nodes),
        cudart.cudaStreamUpdateCaptureDependenciesFlags.cudaStreamSetCaptureDependencies,
    )
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(
            f"[musespark_open] projection_publish: programmatic pool fork failed: {err}"
        )
    return True


def _splitk_tactic(hidden: torch.Tensor, weight: torch.Tensor, slot: torch.Tensor):
    """The split-K tactic for this publication, or None (cuBLAS)."""
    if hidden.dim() != 2 or hidden.shape[0] > SPLITK_WIDE_MAX_ROWS:
        return None
    if hidden.shape[0] < SPLITK_MIN_ROWS and (
        PUBLISH_MIN_ROWS >= SPLITK_MIN_ROWS or hidden.shape[0] < publish_min_rows()
    ):
        return None
    tactic = TP8_PUBLISH_SPLITK_TACTICS.get((hidden.shape[1], weight.shape[0]))
    if tactic is None or _splitk_publisher() is None:
        return None
    if not (
        hidden.dtype == weight.dtype == slot.dtype == torch.bfloat16
        and hidden.is_contiguous()
        and weight.is_contiguous()
        and slot.is_contiguous()
        and tuple(slot.shape) == (hidden.shape[0], weight.shape[0])
        and hidden.data_ptr() % 32 == 0
        and weight.data_ptr() % 32 == 0
        and slot.data_ptr() % 16 == 0
        and not torch.is_grad_enabled()
    ):
        return None
    return tactic


def local_columns(width: int, world: int = WORLD) -> int:
    """Columns of a ``width``-wide projection output one of ``world`` ranks computes."""
    return width // world


class PublishTransport:
    """One site's multicast transport on every rank of a TP4 group, for up to ``max_rows`` rows.

    ``slot(buffer, rows)`` is this rank's ``[rows, columns]`` BF16 slot of ``buffer`` on the
    multicast address: a GEMM given it as its output publishes into every rank's copy;
    nothing may read it. ``receive()`` is this rank's copy (``int16``,
    ``[BUFFERS, WORLD, max_rows, columns]``), which the consumers poll and reset.
    Construction is collective over the group (fabric allocation, sentinel fill) and
    succeeds on every rank or raises on every rank.

    The guard word lives in pinned host memory, so the host reads it while the device still
    polls (``guard_fired(sync=False)``, ``start_guard_watch``).
    """

    def __init__(self, mapping: Mapping, columns: int, max_rows: int = MAX_ROWS, comm=None):
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _make_mnnvl_mcast_buffer,
            _mnnvl_device_index,
            _mnnvl_workspace_all_succeeded,
        )

        if mapping.tp_size not in WORLDS or mapping.enable_attention_dp or mapping.cp_size != 1:
            raise ValueError(
                "the projection publish transport needs TP4 or TP8 without attention DP or CP"
            )
        world = mapping.tp_size
        if columns not in (local_columns(POOL_HIDDEN, world), local_columns(UNPOOL_HIDDEN, world)):
            raise ValueError(f"no projection site has {columns} columns per rank at TP{world}")
        if not MIN_ROWS <= max_rows <= MAX_ROWS:
            raise ValueError(f"max_rows must be in {MIN_ROWS}..{MAX_ROWS}, got {max_rows}")
        self.rank = mapping.tp_rank
        self.world = mapping.tp_size
        self.columns = int(columns)
        self.max_rows = int(max_rows)
        self.nbytes = BUFFERS * self.world * self.max_rows * self.columns * 2
        self.device = torch.device("cuda", _mnnvl_device_index(mapping))
        self._watch: Optional[threading.Thread] = None
        #: Warnings the watch thread logged (tests).
        self.guard_warnings = 0
        #: Device memory the transport took on this rank (the multicast allocation rounds up).
        self.allocated = 0
        self._comm = comm if comm is not None else _get_mnnvl_workspace_comm(mapping)
        refusal: Optional[str] = None
        if torch.cuda.get_device_capability(self.device) != (10, 7):
            refusal = "the projection publish transport runs on SM107 only"
        elif not prefer_pinned():
            refusal = "the guard words need pinned host memory, which this platform does not pin"
        if not _mnnvl_workspace_all_succeeded(self._comm, refusal is None):
            raise RuntimeError(
                "projection publish transport refused on at least one rank"
                f"{f' (this rank: {refusal})' if refusal is not None else ''}"
            )
        error: Optional[BaseException] = None
        try:
            torch.cuda.synchronize(self.device)
            free_before, _ = torch.cuda.mem_get_info(self.device)
            self._handle = _make_mnnvl_mcast_buffer(
                self._comm, self.nbytes, mapping, mapping.is_multi_node()
            )
            shape = (BUFFERS, self.world, self.max_rows, self.columns)
            self._receive = self._handle.get_uc_buffer(self.rank, shape, torch.int16, 0)
            self._slots = self._handle.get_mc_buffer(shape, torch.bfloat16, 0)
            with torch.cuda.device(self.device):
                self._receive.fill_(_SENTINEL_I16)
                # Pinned host memory is mapped into the device's address space at the same
                # address (unified addressing): a guard store reaches it at system scope and
                # the host reads it without a synchronization.
                self.control = torch.zeros(
                    CONTROL_WORDS, dtype=torch.int32, pin_memory=prefer_pinned()
                )
                status, pointer = _cudart.cudaHostGetDevicePointer(self.control.data_ptr(), 0)
                if status != _cudart.cudaError_t.cudaSuccess:
                    raise RuntimeError(f"cudaHostGetDevicePointer of the guard words: {status}")
                self._control_ptr = int(pointer)
                torch.cuda.synchronize(self.device)
            self.allocated = max(0, free_before - torch.cuda.mem_get_info(self.device)[0])
        except Exception as exc:  # noqa: BLE001 - every failure must reach the agreement
            error = exc
        if not _mnnvl_workspace_all_succeeded(self._comm, error is None):
            raise RuntimeError(
                "projection publish transport failed on at least one rank"
                f"{f' (this rank: {error!r})' if error is not None else ''}"
            ) from error

    def slot(self, buffer: int, rows: int) -> torch.Tensor:
        """This rank's ``[rows, columns]`` BF16 slot of ``buffer``, on the multicast address.

        Write-only: a store through it reaches every rank's copy; nothing may read it.
        """
        if buffer not in range(BUFFERS) or not 1 <= rows <= self.max_rows:
            raise ValueError(f"no slot for buffer {buffer}, {rows} rows")
        return self._slots[buffer, self.rank, :rows]

    def is_slot(self, tensor: torch.Tensor, buffer: int, rows: int) -> bool:
        """Whether ``tensor`` is this rank's slot of ``buffer`` at ``rows`` rows (address and shape)."""
        return (
            buffer in range(BUFFERS)
            and 1 <= rows <= self.max_rows
            and tensor.dim() == 2
            and tuple(tensor.shape) == (rows, self.columns)
            and tensor.data_ptr() == self._slots[buffer, self.rank].data_ptr()
        )

    def receive(self) -> torch.Tensor:
        """This rank's copy of the transport, ``int16 [BUFFERS, WORLD, max_rows, columns]``."""
        return self._receive

    def control_ptr(self) -> int:
        """The device address of the guard words (pinned host memory)."""
        return self._control_ptr

    def is_clean(self) -> bool:
        """Whether every half of this rank's copy holds the sentinel (synchronizes; tests)."""
        torch.cuda.synchronize(self.device)
        return bool((self._receive == _SENTINEL_I16).all().item())

    def reset(self) -> None:
        """Every half of this rank's copy back to the sentinel (tests; nothing may be in flight)."""
        torch.cuda.synchronize(self.device)
        self._receive.fill_(_SENTINEL_I16)
        torch.cuda.synchronize(self.device)

    def guard_fired(self, sync: bool = True) -> bool:
        """Whether a poll of this transport ever outlasted its guard.

        ``sync``: synchronize the device first (tests). Without it the word is read as it
        stands in host memory, while kernels may still be polling.
        """
        if sync:
            torch.cuda.synchronize(self.device)
        return int(self.control[GUARD_WORD]) != 0

    def clear_guard(self) -> None:
        """Zero the guard words (tests; nothing may be in flight)."""
        torch.cuda.synchronize(self.device)
        self.control.zero_()

    def start_guard_watch(
        self,
        name: str,
        interval_s: float = GUARD_WATCH_S,
        abort: bool = False,
        relog_s: float = GUARD_RELOG_S,
    ) -> bool:
        """Read the guard word from a host thread every ``interval_s`` seconds (0: no thread).

        An expired guard means a poll has waited longer than its guard for its slot. The
        consumer keeps polling and consumes nothing before the slot arrives: a peer that is
        only late (a host stall) still completes the call exactly, while a slot that never
        arrives (the ranks' call sequences differ, or a peer stopped) leaves this rank
        waiting, which the executor's hang detector reports. The thread logs a warning
        naming the rank, clears the word and keeps watching (a poll still waiting may set it
        again; at most one warning per ``relog_s``). With ``abort`` it aborts the process at
        the first expiry instead. Idempotent; returns whether a thread runs.
        """
        if self._watch is not None:
            return True
        if interval_s <= 0:
            return False
        stop = threading.Event()

        def watch():
            logged = None
            while not stop.wait(interval_s):
                if not self.guard_fired(sync=False):
                    continue
                if abort:
                    logger.error(
                        f"[musespark_open] projection_publish: rank {self.rank} polled the {name} "
                        "transport past its guard without its slot arriving; aborting"
                    )
                    os.abort()
                self.control[GUARD_WORD] = 0
                now = time.monotonic()
                if logged is not None and now - logged < relog_s:
                    continue
                logged = now
                self.guard_warnings += 1
                logger.warning(
                    f"[musespark_open] projection_publish: rank {self.rank} has polled the {name} "
                    "transport for longer than its guard without its slot arriving. The consumer "
                    "keeps polling and consumes nothing before the slot arrives: a late peer "
                    "completes the call normally; if the slot never arrives (the ranks' call "
                    "sequences differ, or a peer stopped), this rank waits and the executor's hang "
                    "detector reports it"
                )

        self._watch_stop = stop
        self._watch = threading.Thread(
            target=watch, name=f"musespark_open.projection_publish_{name}_watch", daemon=True
        )
        self._watch.start()
        return True

    def stop_guard_watch(self) -> None:
        """Stop the watch thread, if one runs (tests)."""
        if self._watch is not None:
            self._watch_stop.set()
            self._watch.join()
            self._watch = None


def cublaslt_version() -> Optional[int]:
    """``cublasLtGetVersion()`` of the cuBLASLt this process loaded (torch's), or None."""
    try:
        with open("/proc/self/maps") as maps:
            paths = sorted({line.split()[-1] for line in maps if "libcublasLt.so" in line})
    except OSError:
        return None
    for path in paths:
        try:
            library = ctypes.CDLL(path)
        except OSError:
            continue
        library.cublasLtGetVersion.restype = ctypes.c_size_t
        return int(library.cublasLtGetVersion())
    return None


def producer_refusal(device: torch.device, world: int = WORLD) -> Optional[str]:
    """Why ``publish_projection`` may not publish on ``device`` in this process, or None.

    The single-store property of the cuBLAS producer is a property of the kernels cuBLAS
    picks, which the census certified for one torch, cuBLASLt and SM count
    (``CERTIFIED_PRODUCERS``) with torch's default cuBLAS workspaces. Anything else may
    pick a kernel that writes partial sums into the slot or reads it back.
    """
    torch.cuda.init()
    key = (
        str(torch.__version__),
        cublaslt_version(),
        torch.cuda.get_device_properties(device).multi_processor_count,
    )
    certified = CERTIFIED_PRODUCERS_TP8 if world == 8 else CERTIFIED_PRODUCERS
    if key not in certified:
        return (
            f"the TP{world} cuBLAS producer census does not cover (torch, cuBLASLt, SMs) = {key} "
            f"(certified: {sorted(certified)})"
        )
    overrides = [name for name in CUBLAS_WORKSPACE_ENV if os.environ.get(name)]
    if overrides:
        return f"{', '.join(overrides)} resize the cuBLAS workspaces the producer census ran with"
    return None


def publish_projection(hidden: torch.Tensor, weight: torch.Tensor, slot: torch.Tensor) -> None:
    """``hidden @ weight^T`` (cuBLAS through ``torch.mm``) stored straight into ``slot``.

    ``slot`` is a transport slot (``PublishTransport.slot``): the GEMM's epilogue stores
    are the publication. ``weight`` is the rank's ``[columns, K]`` row slice of the
    projection's weight (contiguous rows of the loaded weight; no copy). Only with a
    certified producer (``producer_refusal``). With ``TEP8_PUBLISH_SPLITK`` a TP8 slice of
    33..``SPLITK_WIDE_MAX_ROWS`` rows publishes from the split-K kernel instead, when its producer
    is certified (``_splitk_publisher``); above 64 rows in one launch (``_run_splitk_wide``).
    """
    tactic = _splitk_tactic(hidden, weight, slot)
    if tactic is None and hidden.dim() == 2 and hidden.shape[0] < MIN_ROWS:
        # tep8_publish_splitk's MIN_ROWS: never cuBLAS (uncensused) and never a per-site fallback.
        tactic, hidden, weight = _low_rows_operands(hidden, weight, slot)
    if tactic is not None:
        run_splitk_dense, splitk_tactic = _splitk_publisher()
        rows = hidden.shape[0]
        carve = (
            _splitk_state.get("carveout_pool")
            if (hidden.shape[1], weight.shape[0]) == POOL_SLICE
            else None
        )
        if (
            carve is not None
            and TEP8_POOL_CARVEOUT_MID_MIN_ROWS
            and TEP8_POOL_CARVEOUT_MID_MIN_ROWS <= rows < SPLITK_WIDE_TILE_MIN_ROWS
        ):
            # POOL_CARVEOUT_MID: the right-sized tile where the served one is the 33..64-row tactic
            h1p = _splitk_state.get("h1_pool")
            if h1p is not None and _H1_POOL_ROWS[0] <= rows <= _H1_POOL_ROWS[1]:
                carve = (
                    h1p  # (H1_POOL_TACTIC) certified right-sized split-K-4 tactic: the same bits
                )
            _run_splitk_wide(hidden, weight, slot, splitk_tactic(*carve))
            if _POOL_CARVEOUT_SHADOW:
                _pool_carveout_shadow(hidden, weight, carve, tactic, splitk_tactic, replaced=tactic)
            return
        if hidden.shape[0] > SPLITK_MAX_ROWS:
            if hidden.shape[0] < SPLITK_WIDE_TILE_MIN_ROWS:
                pass  # WIDE_TILE_MIN_ROWS: the served tile (the same bits)
            elif (hidden.shape[1], weight.shape[0]) == POOL_SLICE:
                served = tactic
                tactic = _splitk_state.get("wide_pool") or tactic
                if (
                    TEP8_POOL_CARVEOUT_TACTIC is not None
                    and tuple(tactic) == TEP8_POOL_CARVEOUT_TACTIC
                    and _POOL_CARVEOUT_SHADOW
                ):
                    _run_splitk_wide(hidden, weight, slot, splitk_tactic(*tactic))
                    _pool_carveout_shadow(hidden, weight, tactic, served, splitk_tactic)
                    return
            elif (hidden.shape[1], weight.shape[0]) == UNPOOL_SLICE:
                tactic = _splitk_state.get("wide_unpool") or tactic
                _nowait_note_unpool(splitk_tactic(*tactic), hidden.shape[1])
            _run_splitk_wide(hidden, weight, slot, splitk_tactic(*tactic))
            return
        if (hidden.shape[1], weight.shape[0]) == UNPOOL_SLICE:
            _nowait_note_unpool(splitk_tactic(*tactic), hidden.shape[1])
        run_splitk_dense(hidden, weight.t(), None, slot, _SPLITK_PDL, splitk_tactic(*tactic))
        return
    if (hidden.shape[1], weight.shape[0]) == UNPOOL_SLICE:
        _nowait_note_unpool(None, hidden.shape[1])
    torch.mm(hidden, weight.t(), out=slot)


_LOW_ROWS_COPIES: list = []


def _low_rows_operands(hidden: torch.Tensor, weight: torch.Tensor, slot: torch.Tensor):
    """``(tactic, hidden, weight)`` for a slice of fewer than ``MIN_ROWS`` rows that ``_splitk_tactic``
    declined, on a step the publication armed (``publish_min_rows``, so the split-K producer and its
    certified key at MIN_ROWS are there).

    Below 33 rows cuBLAS never publishes (its census is 33..448), and a slice may not fall back to
    the 9..32-row gathers on its own: its layer's buffer would drop out of the transport's alternation
    (two consecutive calls on one buffer) while its peers, which took the publication, poll the slot.
    So every rank-local reason ``_splitk_tactic`` declines for is served here instead: grad mode (the
    kernel is inference-only either way) and an activation or weight slice that is not contiguous
    or 32-byte aligned (published from a fresh contiguous copy: same values, so same bits). Only a
    call the split-K producer cannot serve at all raises: no tactic for the shape, no producer, a
    dtype other than BF16, or a slot that is not this call's ``[rows, columns]`` (all fixed by the
    layer and the plan, so alike on every rank and step, and excluded by ``PublishedProjections``).
    """
    rows = hidden.shape[0]
    tactic = TP8_PUBLISH_SPLITK_TACTICS.get((hidden.shape[1], weight.shape[0]))
    reason = None
    if tactic is None or _splitk_publisher() is None or rows < publish_min_rows():
        reason = "no split-K producer serves it"
    elif not hidden.dtype == weight.dtype == slot.dtype == torch.bfloat16:
        reason = f"dtypes {hidden.dtype} / {weight.dtype} / {slot.dtype}"
    elif tuple(slot.shape) != (rows, weight.shape[0]) or not slot.is_contiguous():
        reason = f"slot {tuple(slot.shape)} contiguous={slot.is_contiguous()}"
    elif slot.data_ptr() % 32:
        reason = "a slot that is not 32-byte aligned"
    if reason is not None:
        raise RuntimeError(
            f"[musespark_open] projection_publish: a {rows}-row slice {tuple(hidden.shape)} x "
            f"{tuple(weight.shape)} cannot publish from the split-K producer ({reason}), and the cuBLAS "
            f"census covers {MIN_ROWS}..448 rows only"
        )
    copied = []
    if not hidden.is_contiguous() or hidden.data_ptr() % 32:
        hidden = torch.empty(hidden.shape, dtype=hidden.dtype, device=hidden.device).copy_(hidden)
        copied.append("activation")
    if not weight.is_contiguous() or weight.data_ptr() % 32:
        weight = torch.empty(weight.shape, dtype=weight.dtype, device=weight.device).copy_(weight)
        copied.append("weight slice")
    key = ("copy", tuple(copied)) if copied else ("grad", torch.is_grad_enabled())
    if key not in _LOW_ROWS_COPIES:
        _LOW_ROWS_COPIES.append(key)
        logger.warning(
            f"[musespark_open] projection_publish: a {rows}-row slice publishes from split-K "
            + (
                f"through a contiguous aligned copy of its {' and '.join(copied)}"
                if copied
                else f"with grad mode {'on' if torch.is_grad_enabled() else 'off'}"
            )
            + " (_splitk_tactic declined it; below 33 rows there is no cuBLAS fallback)"
        )
    return tactic, hidden, weight


def _pool_carveout_shadow(hidden, weight, tactic, served, splitk_tactic, replaced=None) -> None:
    """``MUSESPARK_OPEN_POOL_CARVEOUT_SHADOW``: on an eager call (not captured), the pool slice on the
    POOL_CARVEOUT tile and on the tile it replaces (WIDE_POOL_TILE's, else the 33..64-row tactic),
    both into scratch tensors from the same operands (the slot itself is the transport's, polled and
    reset by its consumers), compared bit for bit; one line per call with differences, else on the
    first 4 calls and every 500th. Synchronizes (the comparison's ``item``)."""
    if torch.cuda.is_current_stream_capturing():
        return
    replaced = replaced or SPLITK_WIDE_POOL_TILES[SPLITK_WIDE_POOL_TILE] or served
    rows = hidden.shape[0]
    out = torch.empty(rows, weight.shape[0], dtype=hidden.dtype, device=hidden.device)
    ref = torch.empty_like(out)
    _run_splitk_wide(hidden, weight, out, splitk_tactic(*tactic))
    _run_splitk_wide(hidden, weight, ref, splitk_tactic(*replaced))
    differing = int((out.view(torch.int16) != ref.view(torch.int16)).sum().item())
    stats = _pool_shadow_stats
    stats["calls"] += 1
    stats["bad"] += int(differing > 0)
    stats["rows"].add(rows)
    if differing or stats["calls"] <= 4 or stats["calls"] % 500 == 0:
        print(
            f"[pool_carveout_shadow] rows {rows}: {tuple(tactic)} vs {tuple(replaced)}: {differing} "
            f"differing elements of {out.numel()}; calls {stats['calls']}, with differences "
            f"{stats['bad']}, row counts {len(stats['rows'])} ({min(stats['rows'])}..{max(stats['rows'])})",
            flush=True,
        )


def _run_splitk_wide(
    hidden: torch.Tensor, weight: torch.Tensor, slot: torch.Tensor, tactic
) -> None:
    """``SPLITK_WIDE_MAX_ROWS``: ``run_splitk_dense`` of a 65..``SPLITK_WIDE_LIMIT``-row slice in ONE
    launch, compiled exactly as the 64-row launch (``_launch_options(SPLITK_MAX_ROWS, split_k)``: the
    33..64-row publication's producer key). The tactic is validated at the 64-row launch's M (tile,
    K partition, shared memory); the kernel itself tiles any M (grid y = token tiles x split_k).
    split_k fixes every element's bits (the K partition and its cluster-rank reduction order), so each
    row is what the 33..64-row launch gives it (its one-request bits)."""
    from ..gemm import splitk_gemm as sk

    a, b = hidden, weight.t()
    m, n, k = sk._validate_runtime_tensors(a, b, None, slot)
    if not SPLITK_MAX_ROWS < m <= SPLITK_WIDE_LIMIT:
        raise ValueError(
            f"projection_publish: one-launch split-K publication takes {SPLITK_MAX_ROWS + 1}.."
            f"{SPLITK_WIDE_LIMIT} rows, got {m}"
        )
    sk.validate_tactic(tactic, SPLITK_MAX_ROWS, n, k)
    cute_tensors = sk._to_cute_swap(a, b, slot, None)
    compiled = sk._get_compiled_splitk_kernel(
        dtype=a.dtype,
        tactic=tactic,
        use_pdl=_SPLITK_PDL,
        has_bias=False,
        leading_dims=cute_tensors[4],
        **sk._launch_options(SPLITK_MAX_ROWS, tactic.split_k),
    )
    compiled(*cute_tensors[:3], sk._cuda.CUstream(torch.cuda.current_stream(a.device).cuda_stream))
    # POOL_CARVEOUT: a right-sized tactic's kernel gets its carveout after its first launch (no-op otherwise).
    sk.carveout_after_launch(tactic, compiled, cute_tensors[:3])


class _GuardWords:
    """The guard words handed to the Triton consumer as a pointer argument.

    Triton reads ``data_ptr()`` and ``dtype`` of a pointer argument; the pinned guard
    words' device address is their host address (unified addressing).
    """

    dtype = torch.int32

    def __init__(self, pointer: int) -> None:
        self._pointer = int(pointer)

    def data_ptr(self) -> int:
        return self._pointer


try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - the image ships Triton
    triton = None

if triton is not None:

    @triton.jit(do_not_specialize=["buffer"])
    def _unpool_publish_join_kernel(
        out_ptr,  # [T, HIDDEN] fp32, the new residual stream
        residual_ptr,  # [T, HIDDEN] fp32, the old one
        receive_ptr,  # int16 [BUFFERS, WORLD, CAPACITY, COLUMNS], this rank's copy
        gain_ptr,  # [HIDDEN] (1 + w) when HAS_GAIN, else unread
        alpha_ptr,  # [HIDDEN] fp32
        beta_ptr,  # [HIDDEN] fp32
        eps,
        next_out_ptr,
        next_weight_ptr,
        next_eps,
        guard_ptr,  # int32, pinned host memory
        buffer,
        WORLD_SIZE: tl.constexpr,
        CAPACITY: tl.constexpr,
        COLUMNS: tl.constexpr,
        HIDDEN: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HAS_GAIN: tl.constexpr,
        NORM_FP32_RESIDUAL: tl.constexpr,
        SENTINEL_I16: tl.constexpr,
        GUARD: tl.constexpr,
        GUARD_BREAK: tl.constexpr,
        PDL: tl.constexpr = False,
        ENTRY: tl.constexpr = False,
    ):
        """The built-in ``_gated_residual_after_rmsnorm_kernel`` (FUSE_NEXT_NORM) on a published branch.

        The branch row is read from the transport: element ``c`` of row ``token`` is element
        ``c % COLUMNS`` of source rank ``c // COLUMNS``'s slot of ``buffer``. The row is
        polled until no half holds the sentinel, reset to the sentinel, and then the
        built-in kernel's statements run unchanged on it (the same ``[BLOCK_H]`` tensors and
        ``num_warps``, so the same reductions).
        """
        if PDL:
            # TEP8_JOIN_PDL: wait for the prerequisite grid before any read, then let the dependent
            # (the next QKV GEMM) become resident and stage its weight (JOIN_ENTRY_TRIGGER: before the wait).
            if ENTRY:
                tl.extra.cuda.gdc_launch_dependents()
            tl.extra.cuda.gdc_wait()
            if not ENTRY:
                tl.extra.cuda.gdc_launch_dependents()
        token = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < HIDDEN
        base = token * HIDDEN + offs

        source = offs // COLUMNS
        box = (
            receive_ptr
            + ((buffer * WORLD_SIZE + source) * CAPACITY + token) * COLUMNS
            + (offs - source * COLUMNS)
        )
        raw = tl.load(box, mask=mask, other=0, volatile=True)
        pending = tl.max((raw == SENTINEL_I16).to(tl.int32), axis=0)
        rounds = 0
        while pending != 0:
            raw = tl.load(box, mask=mask, other=0, volatile=True)
            pending = tl.max((raw == SENTINEL_I16).to(tl.int32), axis=0)
            if GUARD > 0:
                rounds += 1
                if rounds == GUARD:
                    tl.atomic_xchg(guard_ptr, 1, sem="relaxed", scope="sys")
                    if GUARD_BREAK:
                        pending = pending * 0
        # Retire the consumed halves before this grid can complete.
        tl.store(box, tl.full([BLOCK_H], SENTINEL_I16, tl.int16), mask=mask)
        branch = raw.to(tl.bfloat16, bitcast=True)

        scaled = branch.to(tl.float32)
        if HAS_GAIN:
            gain = tl.load(gain_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            scaled = (scaled * gain).to(branch.dtype).to(tl.float32)
        variance = tl.sum(scaled * scaled, axis=0) / HIDDEN
        normed = (scaled * tl.rsqrt(variance + eps)).to(branch.dtype).to(tl.float32)

        residual = tl.load(residual_ptr + base, mask=mask, other=0.0).to(tl.float32)
        alpha = tl.load(alpha_ptr + offs, mask=mask, other=0.0)
        beta = tl.load(beta_ptr + offs, mask=mask, other=0.0)
        updated = alpha * residual + beta * normed
        tl.store(out_ptr + base, updated, mask=mask)
        if NORM_FP32_RESIDUAL:
            next_input = updated
        else:
            next_input = updated.to(branch.dtype).to(tl.float32)
        next_variance = tl.sum(next_input * next_input, axis=0) / HIDDEN
        next_weight = tl.load(next_weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        next_output = next_input * tl.rsqrt(next_variance + next_eps)
        next_output = next_output * (next_weight + 1.0)
        tl.store(next_out_ptr + base, next_output, mask=mask)

    @triton.jit(do_not_specialize=["buffer", "rows", "pad_rows"])
    def _unpool_publish_join_mxfp8_kernel(
        out_ptr,  # [T, HIDDEN] fp32, the new residual stream
        residual_ptr,  # [T, HIDDEN] fp32, the old one
        receive_ptr,  # int16 [BUFFERS, WORLD, CAPACITY, COLUMNS], this rank's copy
        gain_ptr,  # [HIDDEN] (1 + w) when HAS_GAIN, else unread
        alpha_ptr,  # [HIDDEN] fp32
        beta_ptr,  # [HIDDEN] fp32
        eps,
        next_out_ptr,
        next_weight_ptr,
        next_eps,
        values_ptr,  # [T, HIDDEN] E4M3, the MXFP8 values of next_out
        scales_ptr,  # int32 words of next_out's 128x4-swizzled UE8M0 scales
        guard_ptr,  # int32, pinned host memory
        buffer,
        rows,  # T
        pad_rows,  # T rounded up to 128
        WORLD_SIZE: tl.constexpr,
        CAPACITY: tl.constexpr,
        COLUMNS: tl.constexpr,
        HIDDEN: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HAS_GAIN: tl.constexpr,
        NORM_FP32_RESIDUAL: tl.constexpr,
        SENTINEL_I16: tl.constexpr,
        GUARD: tl.constexpr,
        GUARD_BREAK: tl.constexpr,
    ):
        """``_unpool_publish_join_kernel``, then the MXFP8 quantization of the BF16 row it stored.

        Up to the BF16 store of ``next_out`` the statements are ``_unpool_publish_join_kernel``'s,
        unchanged, so ``out`` and ``next_out`` are its bits. After a CTA barrier, which makes
        every thread's BF16 stores of the row visible to the whole program, the program reads
        the row back as ``[HIDDEN / 32, 32]`` blocks and writes ``quant.mxfp8_quantize``'s
        recipe of it (``context_fp8_dense``): one UE8M0 scale per 1x32 block, amax / 448
        rounded up to a power of two, the values divided by it and rounded to E4M3. Reading
        the row back instead of reusing the registers keeps the join's registers and layouts
        those of the served kernel (64 registers per thread, two programs per SM).

        Scales go to the 128x4-swizzled layout the MXFP8 GEMMs read
        (``get_sf_out_offset_128x4``): the four scales of blocks ``4c .. 4c + 3`` of row ``r``
        are one 32-bit word. Program ``t`` also zeroes the scale rows ``t + rows + j * rows``
        below ``pad_rows`` (the 128-row pad), so the scale buffer holds what
        ``mxfp8_quantize`` writes, pad included.
        """
        token = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < HIDDEN
        base = token * HIDDEN + offs

        source = offs // COLUMNS
        box = (
            receive_ptr
            + ((buffer * WORLD_SIZE + source) * CAPACITY + token) * COLUMNS
            + (offs - source * COLUMNS)
        )
        raw = tl.load(box, mask=mask, other=0, volatile=True)
        pending = tl.max((raw == SENTINEL_I16).to(tl.int32), axis=0)
        rounds = 0
        while pending != 0:
            raw = tl.load(box, mask=mask, other=0, volatile=True)
            pending = tl.max((raw == SENTINEL_I16).to(tl.int32), axis=0)
            if GUARD > 0:
                rounds += 1
                if rounds == GUARD:
                    tl.atomic_xchg(guard_ptr, 1, sem="relaxed", scope="sys")
                    if GUARD_BREAK:
                        pending = pending * 0
        # Retire the consumed halves before this grid can complete.
        tl.store(box, tl.full([BLOCK_H], SENTINEL_I16, tl.int16), mask=mask)
        branch = raw.to(tl.bfloat16, bitcast=True)

        scaled = branch.to(tl.float32)
        if HAS_GAIN:
            gain = tl.load(gain_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            scaled = (scaled * gain).to(branch.dtype).to(tl.float32)
        variance = tl.sum(scaled * scaled, axis=0) / HIDDEN
        normed = (scaled * tl.rsqrt(variance + eps)).to(branch.dtype).to(tl.float32)

        residual = tl.load(residual_ptr + base, mask=mask, other=0.0).to(tl.float32)
        alpha = tl.load(alpha_ptr + offs, mask=mask, other=0.0)
        beta = tl.load(beta_ptr + offs, mask=mask, other=0.0)
        updated = alpha * residual + beta * normed
        tl.store(out_ptr + base, updated, mask=mask)
        if NORM_FP32_RESIDUAL:
            next_input = updated
        else:
            next_input = updated.to(branch.dtype).to(tl.float32)
        next_variance = tl.sum(next_input * next_input, axis=0) / HIDDEN
        next_weight = tl.load(next_weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        next_output = next_input * tl.rsqrt(next_variance + next_eps)
        next_output = next_output * (next_weight + 1.0)
        tl.store(next_out_ptr + base, next_output, mask=mask)

        tl.debug_barrier()
        GROUPS: tl.constexpr = HIDDEN // 32
        WORDS: tl.constexpr = GROUPS // 4
        K_TILES: tl.constexpr = HIDDEN // 128
        block = tl.arange(0, GROUPS)
        at = token * HIDDEN + block[:, None] * 32 + tl.arange(0, 32)[None, :]
        x = tl.load(next_out_ptr + at).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
        # UE8M0 rounded towards +inf: the exponent, plus one when any mantissa bit is set.
        exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        exponent = tl.minimum(exponent, 254)
        # 2^(127 - exponent), the reciprocal of the scale; 0 for an all-zero block.
        inverse = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
        inverse = tl.where(amax > 0.0, inverse, 0.0)
        tl.store(values_ptr + at, (x * inverse[:, None]).to(tl.float8e4nv))
        words = tl.sum(tl.reshape(exponent, (WORDS, 4)) << (tl.arange(0, 4) * 8)[None, :], axis=1)
        word = tl.arange(0, WORDS) * 128
        row_word = (token // 128) * (K_TILES * 128) + (token % 32) * 4 + (token % 128) // 32
        tl.store(scales_ptr + row_word + word, words)
        for pad in range(rows + token, pad_rows, rows):
            pad_word = (pad // 128) * (K_TILES * 128) + (pad % 32) * 4 + (pad % 128) // 32
            tl.store(scales_ptr + pad_word + word, tl.zeros([WORDS], tl.int32))


def _residual_num_warps() -> int:
    """The built-in join's warps per program (its reductions follow from them)."""
    from tensorrt_llm._torch.models.modeling_musespark_open import _RESIDUAL_NUM_WARPS

    return _RESIDUAL_NUM_WARPS


class UnpoolPublishJoin(OpWrapper):
    """The built-in post-FFN join (residual join + next pre-attention norm) on a published unpool slot.

    ``transport`` is the unpool site's ``PublishTransport``; ``buffer`` the call's buffer,
    whose slots every rank's unpool GEMM wrote for this call (``publish_projection``).
    ``rows`` rows; ``residual`` FP32 ``[rows, 8192]``; ``gain``, ``alpha``, ``beta``,
    ``weight``, the epsilons and ``norm_fp32_residual`` are the built-in
    ``MuseSparkOpenGatedResidual._add_after_rmsnorm_and_norm``'s. Returns its
    ``(updated, next_input)`` for the gathered branch.

    A collective over the TP4 group: every rank calls it with the same row count and
    buffer, in the same order relative to its other calls on ``transport``, and no two
    consecutive calls on one buffer (``buffer_sequence``). ``guard`` (polling rounds, 0:
    none) and ``guard_break`` select the poll guard (``guard_break`` for tests only).
    """

    ARCHS = frozenset({Arch.SM_107})

    note = """
    Certified bit for bit against the built-in Triton join run on the gathered branch
    (the four ranks' slots concatenated), through CUDA-graph replays with changing inputs,
    back-to-back 61-layer chains on the model's buffer sequence with a delayed rank, and
    against `reference` within its band. The slots are published by the production
    producer (cuBLAS into the multicast slot) and by an elementwise copy.
    """

    def __call__(
        self,
        transport: PublishTransport,
        buffer: int,
        rows: int,
        residual: torch.Tensor,
        gain: Optional[torch.Tensor],
        alpha: torch.Tensor,
        beta: torch.Tensor,
        weight: torch.Tensor,
        post_eps: float,
        pre_eps: float,
        norm_fp32_residual: bool = False,
        guard: int = GUARD_ROUNDS,
        guard_break: bool = False,
        capture: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # pdlB: ``capture`` (a DFlash capture view [rows, 8192] BF16, row stride a multiple of 8, 16-byte
        # aligned) is stored by the cluster join as updated.to(bfloat16); ``_CAPTURE_STORED`` (host-side, per
        # call; ``capture_stored()``) says whether it was. Not stored: the caller makes the built-in capture.
        _CAPTURE_STORED[0] = False
        updated = torch.empty_like(residual)
        next_input = torch.empty(
            (rows, UNPOOL_HIDDEN), dtype=torch.bfloat16, device=residual.device
        )
        pdl = _join_pdl()
        if (
            JOIN_CLUSTER
            and not guard_break
            and residual.is_contiguous()
            and next_input.is_contiguous()
        ):
            # The bitwise cluster join (JOIN_CLUSTER above).
            cl = _join_cl_size(rows)
            cap = capture is not None and _capture_ok(capture, rows, residual.device)
            # Join no-wait only behind a wait-safe unpool producer of this rank's same layer (see NOWAIT)
            nw = bool(
                NOWAIT and pdl and NOWAIT_ROWS[0] <= rows <= NOWAIT_ROWS[1] and _NOWAIT_SAFE[0]
            )
            _NOWAIT_SAFE[0] = False
            if NOWAIT and not _NOWAIT_LOGGED and nw:
                _NOWAIT_LOGGED.append(True)
                logger.info(
                    f"[musespark_open] projection_publish: NOWAIT pubjoin4 no-wait engaged rows={rows} band {NOWAIT_ROWS}"
                )
            fn = _join_cl_function(
                residual.device, gain is not None, bool(norm_fp32_residual), cl, cap, rows, nw
            )
            if fn is None and cap:
                cap = False
                fn = _join_cl_function(
                    residual.device, gain is not None, bool(norm_fp32_residual), cl, False, rows, nw
                )
            if fn is not None:
                _join_cl_launch(
                    fn,
                    cl,
                    rows,
                    updated,
                    residual,
                    transport.receive(),
                    gain if gain is not None else weight,
                    alpha,
                    beta,
                    post_eps,
                    next_input,
                    weight,
                    pre_eps,
                    transport.control_ptr(),
                    int(buffer),
                    transport.world,
                    transport.max_rows,
                    transport.columns,
                    int(guard),
                    pdl,
                    capture if cap else None,
                )
                _CAPTURE_STORED[0] = cap
                return updated, next_input
        _unpool_publish_join_kernel[(rows,)](
            updated,
            residual,
            transport.receive(),
            gain if gain is not None else alpha,
            alpha,
            beta,
            post_eps,
            next_input,
            weight,
            pre_eps,
            _GuardWords(transport.control_ptr()),
            int(buffer),
            WORLD_SIZE=transport.world,
            CAPACITY=transport.max_rows,
            COLUMNS=transport.columns,
            HIDDEN=UNPOOL_HIDDEN,
            BLOCK_H=UNPOOL_HIDDEN,
            HAS_GAIN=gain is not None,
            NORM_FP32_RESIDUAL=bool(norm_fp32_residual),
            SENTINEL_I16=_SENTINEL_I16,
            GUARD=int(guard),
            GUARD_BREAK=bool(guard_break),
            num_warps=_residual_num_warps(),
            # Passed only under TEP8_JOIN_PDL, so the plain build is unchanged.
            **({"PDL": True, "launch_pdl": True} if pdl else {}),
            **({"ENTRY": True} if pdl and JOIN_ENTRY_TRIGGER else {}),
        )
        return updated, next_input

    def reference(
        self,
        per_rank_slices: Sequence[torch.Tensor],
        residual: torch.Tensor,
        gain: Optional[torch.Tensor],
        alpha: torch.Tensor,
        beta: torch.Tensor,
        weight: torch.Tensor,
        post_eps: float,
        pre_eps: float,
        norm_fp32_residual: bool = False,
        capture: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The join on the concatenated slices, float64 between the built-in's BF16 roundings.

        The collective exception to mirroring: ``per_rank_slices`` is every rank's published
        slice in ascending rank order.
        """
        branch = torch.cat(list(per_rank_slices), dim=1)
        scaled = branch.double()
        if gain is not None:
            scaled = (scaled * gain.double()).to(torch.bfloat16).double()
        normed = scaled * torch.rsqrt(scaled.square().mean(-1, keepdim=True) + post_eps)
        normed = normed.to(torch.bfloat16).double()
        updated = alpha.double() * residual.double() + beta.double() * normed
        nxt = updated if norm_fp32_residual else updated.to(torch.bfloat16).double()
        out = nxt * torch.rsqrt(nxt.square().mean(-1, keepdim=True) + pre_eps)
        out = out * (weight.double() + 1.0)
        return updated.float(), out.to(torch.bfloat16)

    def is_valid(
        self,
        transport: PublishTransport,
        buffer: int,
        rows: int,
        residual: torch.Tensor,
        gain: Optional[torch.Tensor],
        alpha: torch.Tensor,
        beta: torch.Tensor,
        weight: torch.Tensor,
        post_eps: float,
        pre_eps: float,
        norm_fp32_residual: bool = False,
        guard: int = GUARD_ROUNDS,
        guard_break: bool = False,
        **unused_kwargs,
    ) -> None:
        """Rows beyond the transport's capacity address outside it; a strided or misaligned
        operand is read as if packed; a non-unpool transport has another row layout."""
        if transport.columns != local_columns(UNPOOL_HIDDEN, transport.world):
            raise ValueError(
                f"transport carries {transport.columns}-column slots, not the unpool's"
            )
        if buffer not in range(BUFFERS) or not 1 <= rows <= transport.max_rows:
            raise ValueError(f"buffer {buffer} / rows {rows} outside the transport")
        expected = (
            (residual, (rows, UNPOOL_HIDDEN), torch.float32),
            (alpha, (UNPOOL_HIDDEN,), torch.float32),
            (beta, (UNPOOL_HIDDEN,), torch.float32),
            (weight, (UNPOOL_HIDDEN,), torch.bfloat16),
        ) + (((gain, (UNPOOL_HIDDEN,), torch.bfloat16),) if gain is not None else ())
        for tensor, shape, dtype in expected:
            if (
                tuple(tensor.shape) != shape
                or tensor.dtype != dtype
                or not tensor.is_contiguous()
                or tensor.data_ptr() % 16
                or tensor.device != transport.device
            ):
                raise ValueError(
                    f"expected a contiguous 16-byte aligned {dtype} {shape} tensor on "
                    f"{transport.device}, got {tensor.dtype} {tuple(tensor.shape)}"
                )


#: pdlB: whether the last ``unpool_publish_join`` call stored its ``capture`` (host-side).
_CAPTURE_STORED = [False]


def capture_stored() -> bool:
    """pdlB: whether the last ``unpool_publish_join`` call stored the capture it was handed."""
    return bool(_CAPTURE_STORED[0])


def _capture_ok(capture: torch.Tensor, rows: int, device: torch.device) -> bool:
    """pdlB: whether the cluster join's capture stores address ``capture`` correctly."""
    return (
        capture.dtype == torch.bfloat16
        and capture.dim() == 2
        and tuple(capture.shape) == (rows, UNPOOL_HIDDEN)
        and capture.stride(1) == 1
        and capture.stride(0) >= UNPOOL_HIDDEN
        and capture.stride(0) % 8 == 0
        and capture.data_ptr() % 16 == 0
        and capture.device == device
    )


unpool_publish_join = UnpoolPublishJoin()


#: Elements per MXFP8 block (one UE8M0 scale each), and the row tile of the swizzled scales.
MXFP8_BLOCK = 32
MXFP8_SCALE_ROWS = 128


def mxfp8_scale_bytes(rows: int, columns: int = UNPOOL_HIDDEN) -> int:
    """Bytes of the 128x4-swizzled UE8M0 scales of ``rows`` x ``columns`` MXFP8 values."""
    padded = -(-rows // MXFP8_SCALE_ROWS) * MXFP8_SCALE_ROWS
    return padded * (columns // MXFP8_BLOCK)


def mxfp8_reference(rows_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(E4M3 values, 128x4-swizzled UE8M0 scales)`` of BF16 ``[M, K]`` rows, in plain torch.

    The recipe of ``context_fp8_dense.quant.mxfp8_quantize`` (and ``trtllm::mxfp8_quantize``):
    per 1x32 block, scale = amax / 448 rounded up to a power of two, values ``x / scale``
    rounded to nearest E4M3; an all-zero block has scale byte 0 and zero values. The scale of
    block ``b`` of row ``r`` sits at ``get_sf_out_offset_128x4(r, b)``; rows past ``M`` up to
    the 128-row pad are zero.
    """
    m, k = rows_bf16.shape
    blocks = k // MXFP8_BLOCK
    x = rows_bf16.float().view(m, blocks, MXFP8_BLOCK)
    amax = x.abs().amax(dim=-1)
    bits = (amax * (1.0 / 448.0)).view(torch.int32)
    exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    exponent = exponent.clamp(max=254)
    inverse = ((254 - exponent) << 23).view(torch.float32)
    inverse = torch.where(amax > 0, inverse, torch.zeros_like(inverse))
    values = (x * inverse[..., None]).view(m, k).to(torch.float8_e4m3fn)
    padded = -(-m // MXFP8_SCALE_ROWS) * MXFP8_SCALE_ROWS
    row = torch.arange(padded, device=rows_bf16.device)[:, None]
    block = torch.arange(blocks, device=rows_bf16.device)[None, :]
    offset = (
        (row // 128) * (blocks // 4) * 512
        + (block // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + (block % 4)
    )
    full = torch.zeros((padded, blocks), dtype=torch.uint8, device=rows_bf16.device)
    full[:m] = exponent.to(torch.uint8)
    scales = torch.empty(padded * blocks, dtype=torch.uint8, device=rows_bf16.device)
    scales[offset.flatten()] = full.flatten()
    return values, scales


class UnpoolPublishJoinMxfp8(OpWrapper):
    """``UnpoolPublishJoin``, which also writes the MXFP8 quantization of the next input.

    The arguments are ``UnpoolPublishJoin``'s. Returns ``(updated, next_input, values,
    scales)``: the join's two outputs, bit for bit those of ``unpool_publish_join``, and
    ``mxfp8_reference(next_input)``: E4M3 ``[rows, 8192]`` values and the 128x4-swizzled
    UE8M0 scales (``mxfp8_scale_bytes(rows)`` bytes), the operands the Rubin MXFP8 GEMMs
    take for the next layer's QKV projection. A collective over the TP4 group, as
    ``UnpoolPublishJoin``.

    Ownership: program ``t`` is the only writer of row ``t`` of every output, of its scale
    row and of the pad scale rows ``rows + t + j * rows``; the values and scales are fresh
    tensors that no other kernel writes. A consumer launched after this grid (in stream
    order, or as a PDL dependent that waits on it) reads them complete.
    """

    ARCHS = frozenset({Arch.SM_107})

    note = """
    The join part is the served kernel's statements, unchanged; its outputs are certified
    bit for bit against `unpool_publish_join` and the MXFP8 outputs against
    `mxfp8_reference` (itself bit for bit `context_fp8_dense.quant.mxfp8_quantize`), on an
    emulated transport, through CUDA-graph replays with changing inputs.
    """

    def __call__(
        self,
        transport: PublishTransport,
        buffer: int,
        rows: int,
        residual: torch.Tensor,
        gain: Optional[torch.Tensor],
        alpha: torch.Tensor,
        beta: torch.Tensor,
        weight: torch.Tensor,
        post_eps: float,
        pre_eps: float,
        norm_fp32_residual: bool = False,
        guard: int = GUARD_ROUNDS,
        guard_break: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        updated = torch.empty_like(residual)
        next_input = torch.empty(
            (rows, UNPOOL_HIDDEN), dtype=torch.bfloat16, device=residual.device
        )
        values = torch.empty(
            (rows, UNPOOL_HIDDEN), dtype=torch.float8_e4m3fn, device=residual.device
        )
        scales = torch.empty(mxfp8_scale_bytes(rows), dtype=torch.uint8, device=residual.device)
        pad_rows = -(-rows // MXFP8_SCALE_ROWS) * MXFP8_SCALE_ROWS
        _unpool_publish_join_mxfp8_kernel[(rows,)](
            updated,
            residual,
            transport.receive(),
            gain if gain is not None else alpha,
            alpha,
            beta,
            post_eps,
            next_input,
            weight,
            pre_eps,
            values,
            scales.view(torch.int32),
            _GuardWords(transport.control_ptr()),
            int(buffer),
            int(rows),
            int(pad_rows),
            WORLD_SIZE=transport.world,
            CAPACITY=transport.max_rows,
            COLUMNS=transport.columns,
            HIDDEN=UNPOOL_HIDDEN,
            BLOCK_H=UNPOOL_HIDDEN,
            HAS_GAIN=gain is not None,
            NORM_FP32_RESIDUAL=bool(norm_fp32_residual),
            SENTINEL_I16=_SENTINEL_I16,
            GUARD=int(guard),
            GUARD_BREAK=bool(guard_break),
            num_warps=_residual_num_warps(),
        )
        return updated, next_input, values, scales

    def reference(
        self,
        per_rank_slices: Sequence[torch.Tensor],
        residual: torch.Tensor,
        gain: Optional[torch.Tensor],
        alpha: torch.Tensor,
        beta: torch.Tensor,
        weight: torch.Tensor,
        post_eps: float,
        pre_eps: float,
        norm_fp32_residual: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``UnpoolPublishJoin.reference``, then ``mxfp8_reference`` of its BF16 next input.

        The collective exception to mirroring, as ``UnpoolPublishJoin.reference``.
        """
        updated, next_input = unpool_publish_join.reference(
            per_rank_slices,
            residual,
            gain,
            alpha,
            beta,
            weight,
            post_eps,
            pre_eps,
            norm_fp32_residual,
        )
        values, scales = mxfp8_reference(next_input)
        return updated, next_input, values, scales

    def is_valid(self, *args, **kwargs) -> None:
        """``UnpoolPublishJoin.is_valid``: the same operands and transport."""
        unpool_publish_join.is_valid(*args, **kwargs)


unpool_publish_join_mxfp8 = UnpoolPublishJoinMxfp8()


def available() -> bool:
    """Whether this image can build the unpool consumer (Triton)."""
    return triton is not None
