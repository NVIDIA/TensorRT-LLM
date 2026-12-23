# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""A sliding-window layer's decode attention block, from the QKV projection to o_proj's input.

Between the QKV projection and the output projection a sliding-window decode
step of this target launches four dependent kernels: ``preattn_prep`` (the
weightless Q/K norms, the query pre-scale, RoPE and the gate copy),
``paged_decode_attention``'s split and combine, and the output norm-gate. The
window's FP8 K/V is half a megabyte, so the block is launch edges and the
dependent loads behind each one, not bytes.

This entry is that block with fewer edges, in the same arithmetic:

* The split kernel reads what does not depend on its predecessor *before*
  ``griddepcontrol.wait``: the sequence length, the block-table entries of its
  key block, the cached K/V of the keys before this step (``j < past``), and,
  with ``fused_prep``, the step's positions and their RoPE table rows. Only the
  projection operand is read after the wait.
* ``fused_prep``: the split programs normalize, scale and rotate their own
  query rows and the step's keys from the raw projection, with
  ``preattn_prep``'s statements (its thread-order sum, ``rsqrt.approx.ftz``,
  BF16 roundings, ``fma.rn.ftz`` / ``mul.rn.ftz`` rotation), so the prep
  launch is gone. The gate stays where the projection put it.
* ``gate``: the combine kernel applies the per-head RMSNorm and the BF16
  sigmoid gate to the head it has just merged, with the built-in norm-gate
  kernel's summation tree written out, and lets the output projection launch
  right after its own wait, as the PDL norm-gate copy does.

Every value is the one the four-kernel chain computes, bit for bit: the KV
cache bytes, the attention output and the gated o_proj input.

Each program of the split grid owns exactly one 32-key block (``num_splits``
must cover the window's largest block count, which ``window_splits`` does);
that is what lets its cached K/V be read before the wait.

``blocks_per_program`` > 1 runs the split as fewer programs: each owns that
many consecutive key blocks, reads the cached K/V of all of them before the
wait, prepares its query rows once, then runs each block with the
one-block program's statements from a fresh online-softmax state and stores
that block's partial in the block's own slot. The partials, the combine and
every output bit are the ones of ``blocks_per_program = 1``; what changes is
how many programs the grid has (``ceil(num_splits / blocks_per_program)`` per
head and row group), which decides how many rounds of resident programs a
step of several sequences needs.

``split_max_registers`` (with ``blocks_per_program`` > 1) compiles that split
kernel under a register cap per thread (Triton's ``maxnreg``): register
allocation only, so the same instructions on the same values and the same
bits, with more programs resident per SM (``SPLIT_REGISTER_CAP``: three).

``split_keys`` (64, 128 or 256; the default is the 32-key block above) cuts the
window into fewer, longer key tiles that hold cached keys only, and adds one
program per KV head and row group (the step program, ``split == num_splits``)
that preps, writes and attends the step's own keys as one 16-row tile. No tile
then preps a tile-sized key operand, and the combine merges ``num_splits + 1``
partials instead of 66. The arithmetic per key is the same; the softmax and the
merge are cut at other points, so the attention output may differ from the
32-key layout's in the last BF16 place (the KV cache bytes do not).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice
except ImportError:  # the pre-3.2 layout
    from triton.language.extra.cuda import libdevice

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, OpWrapper

from ..gemm.dense_gemm import _bulk_prefetch_l2
from . import swa_t5o2_tep8 as _t5o2
from .paged_decode_attention import (
    BLOCK_N,
    MAX_ROWS,
    NUM_WARPS,
    Q_PER_KV,
    ROWS_PER_PROGRAM,
    _to_cache_fp8,
)
from .paged_decode_attention import HEAD_DIM as _HEAD_DIM
from .paged_decode_attention import paged_decode_attention as _paged_decode_attention
from .preattn_prep import _normalize, _rotate, _rsqrt_approx_ftz
from .preattn_prep import preattn_prep as _preattn_prep

HEAD_DIM = _HEAD_DIM
#: Stages of the split kernel's key loop: it runs at most once per program.
NUM_STAGES = 1
#: The key blocks one split program may own (``blocks_per_program``).
MAX_BLOCKS_PER_PROGRAM = 4
#: Registers per thread at which three 128-thread split programs fit an SM's 64K registers
#: (65536 / 384 = 170, rounded down to the allocation granule of 8).
SPLIT_REGISTER_CAP = 168
#: The register caps ``split_max_registers`` takes.
MIN_SPLIT_REGISTERS = 128
MAX_SPLIT_REGISTERS = 255
#: The key tiles ``split_keys`` takes beyond the 32-key block.
LONG_SPLIT_KEYS = (64, 128, 256)
#: Warps of a combine program merging ``num_splits + 1`` long-split partials.
LONG_SPLIT_COMBINE_WARPS = 1

#: The split kernel takes 144 registers: 3 CTAs of 4 warps per SM.
_SPLIT_CTAS_PER_SM = 3
_SM_COUNT = {}

# The launch paths below are module settings that ``configure`` sets; the defaults are the stock
# paths.
#: ``prep_split`` (lever ``swa_prep_split``): on decode steps of 2+ sequences whose 32-row split
#: grid takes more than one wave, run the prep as its own launch (``preattn_prep``, dependents
#: released at its entry) and the block on its fused operand -- the stock
#: ``SwaBlockPlan.fused_prep=False`` composition, certified bit-identical to the fused-prep build.
#: Bit-identical; the split programs then load prepared rows instead of each re-running the query
#: prep, so the split grid is lighter.
_SWA_PREP_SPLIT = False
#: ``one2`` (lever ``swa_eight_requests``): TEP4 decode steps of 2..4 sequences (4 KV heads per
#: rank) and TEP8 steps of 5..8 sequences (2 KV heads per rank; fused prep with the norm-gate,
#: 32-key pages) run the whole sliding-window block in ONE launch (ONE2) -- prep, K/V append,
#: window attention over 17 programs of 128 keys per (sequence, KV head), a merge by the last
#: programs of each group to arrive (4 at TEP4, 16 at TEP8) and the norm-gate. The appended K/V
#: bytes are the stock's; the output is not bit-identical (its own softmax split and merge; mean
#: error vs the float reference within ~7 % of the stock's). Grids above one wave (17 x 4 x 4 =
#: 272 programs) run with 128 registers (2 CTAs/SM). Other shapes take the paths below unchanged.
_SWA_ONE2 = False
_ONE2_KEYS = 128
#: ONE2 at TEP8 also takes decode steps of 5..8 sequences (2 KV heads per rank), which otherwise
#: run on the built-in FMHA; kernels/swa_block/attention.py lifts the wide_swa_block cap to it for
#: those layers.
_ONE2_MAX_REQUESTS = 8

#: The one-cluster SWA block (CL8, lever ``swa_one_cluster_block``) has one kernel source, built
#: per KV-head count (``hkv``), and two gates, each serving only its own head count and request
#: range:
#: - ``cl8_tep4`` (``_SWA_CL8``): TEP4, 4 KV heads per rank, 2..4 requests ("all": also 1).
#: - ``cl8_tep8`` (``_TEP8_SWA_CL8``): TEP8, 2 KV heads per rank, 5..8 requests (by default:
#:   ``cl8_tep8_min_requests`` / ``cl8_tep8_max_requests`` move the band to 2..16).
#:
#: ``cl8_tep4`` "1": TEP4 decode steps of 2..4 requests (4 KV heads and 32 query heads per rank,
#: 32-key FP8 pages, window 2048, fused prep with the norm-gate, q_fp8, at most 8 rows per
#: request) run the whole sliding-window block as ONE cluster launch instead of ONE2: grid
#: (8, 4, requests), cluster of 8 CTAs per (request, KV head), each CTA one SM (320 threads,
#: 180 KB dynamic SMEM requested); before the dependency wait the page ids and the window's cached
#: K/V; after it the q/k prep (preattn_prep's statements), the step's K/V append (the stock
#: bytes), mma.sync attention over 288 keys per CTA (FP8 Q.K^T, f16 P.V), and the partials merged
#: through distributed shared memory (st.async + mbarrier), then the norm-gate. "all" also takes
#: one-request steps. Outputs are not bit-identical to ONE2 (another softmax partition, P in f16;
#: accuracy gated on GSM8K). "0" leaves the paths below unchanged. The kernel is compiled with
#: NVRTC on its first eager call per device (a call inside a CUDA-graph capture before that falls
#: back to the paths below and warns once).
_SWA_CL8 = "0"
#: ``cl8_tep8``: TEP8 decode steps of 5..8 requests by default (``_CL8_TEP8_MIN_REQUESTS``..
#: ``_CL8_TEP8_MAX_REQUESTS``; 2 KV heads and 16 query heads per rank,
#: 32-key FP8 pages, window 2048, fused prep with the norm-gate, q_fp8, at most 8 rows per request)
#: run the whole sliding-window block as ONE cluster launch instead of ONE2: the same CL8 source
#: (no ``__restrict__`` on the QKV projection or the gate; see the kernel) compiled with 2 KV heads
#: per rank (``-DHKV=2``), grid (8, 2, requests), cluster of 8 CTAs per (request, KV head), 320
#: threads, 180 KB dynamic SMEM, one CTA per SM. Each CTA computes what the TEP4 build's computes
#: for its (request, KV head): 8 query heads of 64 per KV head at both TP sizes. Not bit-identical
#: to ONE2 (another softmax partition, P in f16); K/V cache bytes are the stock's. Off leaves ONE2
#: unchanged. Compiled with NVRTC on the first eager call per device (a call inside a capture
#: before that keeps the ONE2 path and warns once).
_TEP8_SWA_CL8 = False
#: Requests per step the TEP8 CL8 path takes (the ONE2 range at 2 KV heads). The last one is
#: ``configure``'s ``cl8_tep8_max_requests`` (the ``swa_one_cluster_block`` lever's
#: TEP8_MAX_REQUESTS, 8 by default): up to ``CL8_TEP8_REQUESTS_LIMIT`` it also takes the TEP8 steps of
#: 9..16 requests (65..128 rows), which otherwise decline the block (built-in FMHA after the
#: multi-request prep-append, then the norm-gate). The launch is the same kernel on a grid of
#: (8, 2, requests): each (request, KV head) is its own cluster with no exchange across clusters, so
#: a request's output and K/V bytes are what CL8 gives it at 5..8 requests (batch-invariant); up to 13
#: requests the 16 * requests CTAs fit one wave on Rubin's 212 SMs (one CTA per SM). Those steps run
#: only when CL8 runs them (``cl8_tep8_ready``; ``swa_block_multi`` refuses 9+ sequences without it).
#: Like 5..8, they need ``one2`` (CL8-TEP8 is gated on ONE2, whose routing it extends; see
#: ``cl8_tep8_requests``).
#:
#: The first one is ``configure``'s ``cl8_tep8_min_requests`` (the lever's TEP8_MIN_REQUESTS, 5 by
#: default, the band before it; ``CL8_TEP8_MIN_REQUESTS_FLOOR``..5): below 5 CL8 also takes the TEP8
#: steps of 2..4 requests (16..32 rows at K = 7), which otherwise run the split / combine kernels
#: (with ``prep_split``, ``preattn_prep`` first). Same kernel and grid (8, 2, requests), so 4..8
#: clusters of 8 CTAs, one wave; each request gets the bits it gets inside a 5..8-request step (the
#: GB300 port's MUSESPARK_OPEN_TEP8_SWA_CL8_MIN_REQUESTS, device-checked there). The caller already
#: sends those steps to the block with their raw projection (``wide_swa_block``: 2..4 sequences;
#: ``multi_request_prep_append`` takes 5+ only), and a capture before the build keeps the split
#: path. Gated on ``one2`` like the rest of the TEP8 band (``cl8_tep8_takes``).
_CL8_TEP8_MIN_REQUESTS, _CL8_TEP8_MAX_REQUESTS = 5, 8
CL8_TEP8_REQUESTS_LIMIT = 16
CL8_TEP8_MIN_REQUESTS_FLOOR = 2
#: The request counts the TEP8 CL8 build has launched in this process (its once-per-count log).
_CL8_TEP8_LOGGED = set()


def cl8_tep8_requests() -> int:
    """The most requests of a TEP8 (2 KV heads) step the one-launch block paths take: ONE2's 8, or
    the CL8 build's ``_CL8_TEP8_MAX_REQUESTS`` when that is on and larger.

    Without ``one2``, ``MULTI_MAX_REQUESTS`` whatever CL8's setting: CL8-TEP8 extends ONE2's
    routing. The caller sends no TEP8 step of 5..8 sequences to the block without it, and
    ``install_multi`` leaves ``multi_request_prep_append`` on every step above
    ``MULTI_MAX_REQUESTS``; a 9..16-sequence step routed here would reach the block prepped
    by the prep-append (no raw projection, no gate), which CL8 does not take, and be refused.
    """
    if not _SWA_ONE2:
        return MULTI_MAX_REQUESTS
    if _TEP8_SWA_CL8 and _CL8_TEP8_MAX_REQUESTS > _ONE2_MAX_REQUESTS:
        return _CL8_TEP8_MAX_REQUESTS
    return _ONE2_MAX_REQUESTS


def cl8_tep8_ready(device_index: int) -> bool:
    """Whether a TEP8 CL8 call on ``device_index`` launches CL8 now: a 2-KV-head build is compiled,
    or no capture is running (the call compiles it). Host state only; every rank alike."""
    if not _TEP8_SWA_CL8:
        return False
    if any(key[0] == device_index and key[2] == 2 for key in _CL8_FN):
        return True
    return not torch.cuda.is_current_stream_capturing()


def cl8_tep8_takes(reqs: int) -> bool:
    """Whether a TEP8 (2 KV heads) step of ``reqs`` sequences is the CL8 build's by its request
    count: ``cl8_tep8`` on, under ``one2``, and ``_CL8_TEP8_MIN_REQUESTS`` <= ``reqs`` <=
    ``_CL8_TEP8_MAX_REQUESTS``. ``swa_block_multi`` then launches CL8 if the call fits it
    (``_cl8_eligible``, 32-key pages) and the build is ready; otherwise the paths below it.

    ``one2`` changes nothing at 5..16 (``swa_block_multi`` refuses those counts without it); it
    keeps the 2..4 band off where the rest of CL8-TEP8 is (``configure`` logs it inactive).
    """
    return _TEP8_SWA_CL8 and _SWA_ONE2 and _CL8_TEP8_MIN_REQUESTS <= reqs <= _CL8_TEP8_MAX_REQUESTS


def configure(
    *,
    cl8_tep4: str = "0",
    cl8_tep8: bool = False,
    cl8_tep8_min_requests: int = 5,
    cl8_tep8_max_requests: int = 8,
    cl8_tep8_wide_min_requests: int = 0,
    prep_split: bool = False,
    cl8_tep8_two_cta_min_requests: int = 0,
    one2: bool = False,
    cl8_exact: bool = False,
    cl8_tep8_fast: bool = False,
    cl8_tep8_row_split_max_requests: int = 0,
    cl8_tep8_early_dependents: bool = False,
    cl8_tep8_fast_one_request: bool = False,
    cl8_tep8_fast_max_requests: int = 0,
    cl8_tep8_fast_poststage: bool = False,
    cl8_tep8_fast_two_cta: bool = False,
) -> None:
    """Set the launch paths of the sliding-window decode block.

    ``cl8_exact`` (``_CL8_EXACT``; the ``swa_one_cluster_block`` lever's EXACT): every CL8 build is the
    ``CL8_EXACT`` variant -- the replaced ONE2 / split path's dtypes and operations at every rounding
    point (fp32 scaled scores and exp2, fp32 row sums, bf16 P and V into the P.V MMA, fp32 partials and
    merge); only the order of the sums differs. Set while no CL8 path is on, it logs ERROR.

    ``lever_settings.apply`` sets them from the model's plan before any install; the defaults
    are the stock paths.

    Args:
        cl8_tep4: the one-cluster block on TEP4 decode steps (``swa_one_cluster_block``): "0"
            off, "1" on steps of 2..4 requests, "all" on steps of 1..4.
        cl8_tep8: the one-cluster block on TEP8 decode steps of
            ``cl8_tep8_min_requests``..``cl8_tep8_max_requests`` requests
            (``swa_one_cluster_block``).
        cl8_tep8_min_requests: that range's first request count (``_CL8_TEP8_MIN_REQUESTS``):
            ``CL8_TEP8_MIN_REQUESTS_FLOOR``..5.
        cl8_tep8_max_requests: that range's last request count (``_CL8_TEP8_MAX_REQUESTS``):
            8..``CL8_TEP8_REQUESTS_LIMIT``.
        cl8_tep8_wide_min_requests: the fewest requests of a TEP8 CL8 step that runs one cluster
            per request over both KV heads (``swa_cl8w``, ``_CL8_TEP8_WIDE_MIN_REQUESTS``); 0 none,
            else 2..``CL8_TEP8_REQUESTS_LIMIT``.
        prep_split: the prep as its own launch on decode steps of 2+ requests whose split grid
            takes more than one wave (``swa_prep_split``).
        one2: the one-launch block on TEP4 decode steps of 2..4 requests and TEP8 steps of 5..8
            (``swa_eight_requests``).
        cl8_tep8_fast: the TEP8 one-CTA CL8 steps launch ``swa_cl8f`` (``_CL8_TEP8_FAST``; the
            ``swa_one_cluster_block`` lever's TEP8_FAST): the exact build restructured, the same bits (needs
            ``cl8_exact``; the two-CTA and one-cluster-per-request builds keep ``swa_cl8``).
        cl8_tep8_row_split_max_requests: up to this many requests (0: none, else 2..
            ``CL8_TEP8_ROW_SPLIT_LIMIT``) ``swa_cl8f`` runs two clusters per (request, KV head), four tokens each
            (``_CL8_TEP8_ROW_SPLIT_MAX_REQUESTS``; the lever's TEP8_ROW_SPLIT_MAX_REQUESTS; the same bits).
        cl8_tep8_early_dependents: ``swa_cl8f`` releases its PDL dependents at entry instead of after its
            dependency wait (``_CL8_TEP8_EARLY_DEPENDENTS``; the lever's TEP8_EARLY_DEPENDENTS).
        cl8_tep8_fast_one_request: TEP8 decode steps of ONE request (``swa_block_attention``) launch ``swa_cl8f``
            at RS ``CL8_TEP8_ONE_REQUEST_RS`` instead of the split / combine kernels (``_CL8_TEP8_FAST_ONE_REQUEST``;
            the lever's TEP8_FAST_ONE_REQUEST; needs cl8_tep8_fast). ORDER-ONLY vs the split / combine path (the
            exact CL8 arithmetic, as at 2+ requests): K/V cache bytes equal, output within the order-only class.
        cl8_tep8_fast_max_requests: swa_cl8f serves TEP8 CL8 steps of at most this many requests (0: no limit); larger
            steps keep swa_cl8 (``_CL8_TEP8_FAST_MAX_REQUESTS``; the lever's TEP8_FAST_MAX_REQUESTS).
        cl8_tep8_fast_poststage: swa_cl8f keeps the window's cached K/V in registers across griddepcontrol.wait and stages
            them to SMEM after it, behind the q load (``-DPOSTSTAGE=1``; the same bits), so its wait and its dependents'
            release are not delayed by the staging when the predecessor ends early (``_CL8_TEP8_FAST_POSTSTAGE``).
        cl8_tep8_fast_two_cta: the TEP8 CL8 steps that take the two-CTA build (``cl8_tep8_two_cta_min_requests``)
            launch ``swa_cl8f`` compiled for two CTAs per SM instead of the two-CTA ``swa_cl8`` (``_CL8F2_SRC``,
            ``_CL8_TEP8_FAST_TWO_CTA``; the lever's TEP8_FAST_TWO_CTA; needs cl8_tep8_fast; the same bits).

    Raises:
        ValueError: for a ``cl8_tep4`` other than "0", "1" or "all", a ``cl8_tep8_min_requests``
            outside ``CL8_TEP8_MIN_REQUESTS_FLOOR``..5, or a ``cl8_tep8_max_requests`` outside
            8..``CL8_TEP8_REQUESTS_LIMIT``, or a ``cl8_tep8_wide_min_requests`` other than 0 or
            2..``CL8_TEP8_REQUESTS_LIMIT``.
    """
    global _SWA_CL8, _TEP8_SWA_CL8, _SWA_PREP_SPLIT, _SWA_ONE2, _CL8_EXACT
    global _CL8_TEP8_MIN_REQUESTS, _CL8_TEP8_MAX_REQUESTS, _CL8_TEP8_WIDE_MIN_REQUESTS
    global _CL8_TEP8_TWO_CTA_MIN_REQUESTS
    global \
        _CL8_TEP8_FAST, \
        _CL8_TEP8_ROW_SPLIT_MAX_REQUESTS, \
        _CL8_TEP8_EARLY_DEPENDENTS, \
        _CL8_TEP8_FAST_ONE_REQUEST
    global _CL8_TEP8_FAST_MAX_REQUESTS, _CL8_TEP8_FAST_POSTSTAGE, _CL8_TEP8_FAST_TWO_CTA
    two_cta_min = int(cl8_tep8_two_cta_min_requests)
    if two_cta_min and not CL8_TEP8_MIN_REQUESTS_FLOOR <= two_cta_min <= CL8_TEP8_REQUESTS_LIMIT:
        raise ValueError(
            f"swa_block: cl8_tep8_two_cta_min_requests is 0 or {CL8_TEP8_MIN_REQUESTS_FLOOR}.."
            f"{CL8_TEP8_REQUESTS_LIMIT}, got {cl8_tep8_two_cta_min_requests}"
        )
    _CL8_TEP8_TWO_CTA_MIN_REQUESTS = two_cta_min
    _CL8_TEP8_FAST = bool(cl8_tep8_fast)
    if _CL8_TEP8_FAST and not bool(cl8_exact):
        raise ValueError("swa_block: cl8_tep8_fast is the exact build's (cl8_exact)")
    row_split = int(cl8_tep8_row_split_max_requests)
    if row_split and not (
        CL8_TEP8_MIN_REQUESTS_FLOOR <= row_split <= CL8_TEP8_ROW_SPLIT_LIMIT and _CL8_TEP8_FAST
    ):
        raise ValueError(
            f"swa_block: cl8_tep8_row_split_max_requests is 0 or {CL8_TEP8_MIN_REQUESTS_FLOOR}.."
            f"{CL8_TEP8_ROW_SPLIT_LIMIT} with cl8_tep8_fast, got {cl8_tep8_row_split_max_requests}"
        )
    _CL8_TEP8_ROW_SPLIT_MAX_REQUESTS = row_split
    _CL8_TEP8_EARLY_DEPENDENTS = bool(cl8_tep8_early_dependents) and _CL8_TEP8_FAST
    if bool(cl8_tep8_fast_one_request) and not _CL8_TEP8_FAST:
        raise ValueError("swa_block: cl8_tep8_fast_one_request needs cl8_tep8_fast")
    _CL8_TEP8_FAST_ONE_REQUEST = bool(cl8_tep8_fast_one_request)
    if int(cl8_tep8_fast_max_requests) < 0:
        raise ValueError(
            f"swa_block: cl8_tep8_fast_max_requests is >= 0, got {cl8_tep8_fast_max_requests}"
        )
    _CL8_TEP8_FAST_MAX_REQUESTS = int(cl8_tep8_fast_max_requests)
    _CL8_TEP8_FAST_POSTSTAGE = bool(cl8_tep8_fast_poststage) and _CL8_TEP8_FAST
    if bool(cl8_tep8_fast_two_cta) and not _CL8_TEP8_FAST:
        raise ValueError("swa_block: cl8_tep8_fast_two_cta needs cl8_tep8_fast")
    _CL8_TEP8_FAST_TWO_CTA = bool(cl8_tep8_fast_two_cta)
    wide_min = int(cl8_tep8_wide_min_requests)
    if wide_min and not CL8_TEP8_MIN_REQUESTS_FLOOR <= wide_min <= CL8_TEP8_REQUESTS_LIMIT:
        raise ValueError(
            f"swa_block: cl8_tep8_wide_min_requests is 0 or {CL8_TEP8_MIN_REQUESTS_FLOOR}.."
            f"{CL8_TEP8_REQUESTS_LIMIT}, got {cl8_tep8_wide_min_requests}"
        )
    if cl8_tep4 not in ("0", "1", "all"):
        raise ValueError(f'swa_block: cl8_tep4 is "0", "1" or "all", got {cl8_tep4!r}')
    if not CL8_TEP8_MIN_REQUESTS_FLOOR <= int(cl8_tep8_min_requests) <= 5:
        raise ValueError(
            f"swa_block: cl8_tep8_min_requests is {CL8_TEP8_MIN_REQUESTS_FLOOR}..5, got "
            f"{cl8_tep8_min_requests}"
        )
    if not 8 <= int(cl8_tep8_max_requests) <= CL8_TEP8_REQUESTS_LIMIT:
        raise ValueError(
            f"swa_block: cl8_tep8_max_requests is 8..{CL8_TEP8_REQUESTS_LIMIT}, got "
            f"{cl8_tep8_max_requests}"
        )
    _SWA_CL8 = cl8_tep4
    _TEP8_SWA_CL8 = bool(cl8_tep8)
    _CL8_TEP8_MIN_REQUESTS = int(cl8_tep8_min_requests)
    _CL8_TEP8_MAX_REQUESTS = int(cl8_tep8_max_requests)
    _CL8_TEP8_WIDE_MIN_REQUESTS = wide_min
    _SWA_PREP_SPLIT = bool(prep_split)
    _SWA_ONE2 = bool(one2)
    _CL8_EXACT = bool(cl8_exact)
    if _CL8_EXACT:
        if cl8_tep4 == "0" and not bool(cl8_tep8):
            _cl8_log(
                "[musespark_open] swa_block CL8 cl8_exact is set but no CL8 path is on "
                "(swa_one_cluster_block off): no step runs the exact one-cluster block",
                error=True,
            )
        else:
            _cl8_log(
                "[musespark_open] swa_block CL8 cl8_exact: the one-cluster block runs the replaced path's "
                "arithmetic (fp32 exp2 of the fp32 scaled scores, fp32 row sums, bf16 P and V, fp32 merge)"
            )
    if _SWA_CL8 != "0":
        _cl8_log(
            f"[musespark_open] swa_block CL8 gate: cl8_tep4={_SWA_CL8} "
            f"({'1-4' if _SWA_CL8 == 'all' else '2-4'} requests per TEP4 decode step run the "
            "one-cluster SWA block)"
        )
    if _TEP8_SWA_CL8:
        _cl8_log(
            "[musespark_open] swa_block CL8 gate: cl8_tep8 "
            f"({_CL8_TEP8_MIN_REQUESTS}-{_CL8_TEP8_MAX_REQUESTS} requests per TEP8 decode step "
            "run the one-cluster SWA block)"
            + (
                ""
                if _SWA_ONE2
                else "; inactive: it extends one2 (swa_eight_requests), which is off"
            )
        )
        if _CL8_TEP8_TWO_CTA_MIN_REQUESTS:
            _cl8_log(
                "[musespark_open] swa_block CL8 gate: cl8_tep8_two_cta_min_requests "
                f"{_CL8_TEP8_TWO_CTA_MIN_REQUESTS}: TEP8 steps of {_CL8_TEP8_TWO_CTA_MIN_REQUESTS}+ requests run the "
                "two-CTA-per-SM build of swa_cl8 (the same bits; more co-resident clusters)"
            )
        if _CL8_TEP8_FAST:
            _cl8_log(
                "[musespark_open] swa_block CL8 gate: cl8_tep8_fast: the one-CTA TEP8 CL8 steps run swa_cl8f "
                "(the exact build restructured; the same bits)"
                + (
                    f"; up to {_CL8_TEP8_ROW_SPLIT_MAX_REQUESTS} requests two clusters per (request, KV head)"
                    if _CL8_TEP8_ROW_SPLIT_MAX_REQUESTS
                    else ""
                )
                + ("; dependents released at entry" if _CL8_TEP8_EARLY_DEPENDENTS else "")
                + (
                    f"; one-request steps too (RS {CL8_TEP8_ONE_REQUEST_RS}, order-only vs split / combine)"
                    if _CL8_TEP8_FAST_ONE_REQUEST
                    else ""
                )
                + (
                    "; two-CTA steps run swa_cl8f two CTAs per SM (f2)"
                    + (
                        ""
                        if _CL8_TEP8_TWO_CTA_MIN_REQUESTS
                        else ", inactive: cl8_tep8_two_cta_min_requests is 0"
                    )
                    if _CL8_TEP8_FAST_TWO_CTA
                    else ""
                )
            )
        if _CL8_TEP8_WIDE_MIN_REQUESTS:
            _cl8_log(
                "[musespark_open] swa_block CL8 gate: cl8_tep8_wide_min_requests "
                f"{_CL8_TEP8_WIDE_MIN_REQUESTS}: TEP8 steps of {_CL8_TEP8_WIDE_MIN_REQUESTS}+ requests "
                "run one 8-CTA cluster per request over both KV heads (swa_cl8w, one cluster per request)"
            )


_CL8_SMEM = 180 * 1024
#: ``cl8_tep8_two_cta_min_requests`` (``configure``; the ``swa_one_cluster_block`` lever's TEP8_TWO_CTA_MIN_REQUESTS): TEP8 CL8
#: steps of that many requests or more launch the ``swa_cl8`` source compiled for TWO CTAs per SM
#: (``__launch_bounds__(NT, 2)``: registers capped at 102, 96 allocated + a 56 B spill) with a ``_CL8_TWO_CTA_SMEM`` request
#: (the kernel's layout ends at 99,712 B). The same source and statements, so the same bits; what changes is residency:
#: about twice as many eight-CTA clusters co-reside, so the 12..16-request steps (24..32 clusters) run in one wave instead of two
#: (1 GPU, no PDL: 11.7-11.8 vs 14.2-14.4 us; 0.7 us slower than the one-CTA build at 2..11 requests). 0 (the default): off.
_CL8_TEP8_TWO_CTA_MIN_REQUESTS = 0
_CL8_TWO_CTA_SMEM = 100 * 1024
_CL8_SRC = r"""
typedef unsigned short u16; typedef unsigned int u32; typedef unsigned char u8;
typedef unsigned long long u64;

#define D 64
#define PG 32
#ifndef HKV
#define HKV 4  // KV heads per rank (tep4); -DHKV=2 builds tep8
#endif
#define GQ 8
#define R 64
#define S 8
#define PAGES 9
#define KEYS (PAGES * PG)
#define RM (R / S)
#define NPART S
#define WINDOW 2048
#define ROWF 68
#define NT 320
#define NTM 256  // the attention warps 0-7; warps 8-9 prep the step's new keys and values
#define SK_OFF 0                         // K: FP8 [288][64 B]
#define SV_OFF (KEYS * D)                // V: f16 [288][128 B]
#define SQ_OFF (SV_OFF + KEYS * D * 2)   // Q: FP8 [64][64 B]
#define RECV_OFF (SQ_OFF + R * D)
#define SIDS_OFF (RECV_OFF + NPART * RM * ROWF * 4)
#define WID_OFF (SIDS_OFF + 128)
#define CS_OFF (WID_OFF + 128)
#define SCR_OFF (CS_OFF + 8 * 64 * 4)          // key-half combine scratch [4][36][32] floats
#define BAR_OFF (SCR_OFF + 4 * 36 * 32 * 4)
#define RECV_BYTES (S * RM * 66 * 4)            // 8 senders x 8 rows x (64 O + m + l)
#define NEG_INF __int_as_float(0xff800000)
#ifdef CL8_POS64
typedef long long pos_t;  // int64 position ids (a compile-time variant: a runtime select costs ~2 us here)
#else
typedef int pos_t;
#endif
#ifndef CL8_ABL
#define CL8_ABL 0
#endif
// The QKV projection's output (q, k, v and the gate view) is written by the PDL predecessor while
// this grid already runs. Declared `const __restrict__`, it is data the compiler may treat as
// invariant for the whole kernel: a build with that qualifier loaded the gate through the
// read-only path ABOVE griddepcontrol.wait and so read the previous layer's gate in the engine
// (GSM8K 2/400). These two pointers therefore carry no __restrict__ (plain loads after the wait,
// checked in the compiled code).
#define LDP(p) (*(p))  // a load before the dependency wait
#ifdef CL8_INSTR
#define TSTAMP(k) do { __syncthreads(); if (tid == 0) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); \
    tbuf[(blockIdx.x + 8 * (blockIdx.y + HKV * blockIdx.z)) * 16 + (k)] = t_; } } while (0)
#define TSTAMPM(k) do { asm volatile("bar.sync 1, 256;" ::: "memory"); if (tid == 0) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); \
    tbuf[(blockIdx.x + 8 * (blockIdx.y + HKV * blockIdx.z)) * 16 + (k)] = t_; } } while (0)
#else
#define TSTAMP(k) do {} while (0)
#define TSTAMPM(k) do {} while (0)
#endif

__device__ __forceinline__ u32 sm32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ u32 swz(int row, int chunk) { return (u32)(row * 128 + ((chunk ^ (row & 7)) << 4)); }
// 64-byte rows (FP8 tiles): 16-byte chunk XOR (row / 2) % 4, conflict-free for ldmatrix's 8 rows
__device__ __forceinline__ u32 swz8(int row, int chunk) { return (u32)(row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4)); }
__device__ __forceinline__ u32 ex2h2(u32 x) { u32 r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x)); return r; }
__device__ __forceinline__ void mma16832(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float f_add(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_mul(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_mul_ftz(float a, float b) { float r; asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_fma_ftz(float a, float b, float c) { float r; asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
__device__ __forceinline__ float f_rsqrt(float x) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float f_ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ u16 f2bf(float x) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float((h & 0xffffu) << 16); }
__device__ __forceinline__ float bf16r(float x) { return bf2f(f2bf(x)); }
// two fp32 -> two E4M3 bytes, a in the low byte (RN, satfinite)
__device__ __forceinline__ u32 e4m3x2(float a, float b) { u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(b), "f"(a)); return (u32)r; }
// two E4M3 bytes (low byte first) -> f16x2 (low half first); exact
__device__ __forceinline__ u32 e4m3x2_f16x2(u32 v) { u32 r; u16 h = (u16)v; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(h)); return r; }
// two fp32 -> f16x2 (lo in the low half)
__device__ __forceinline__ u32 f16x2(float lo, float hi) { u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ void ldsm4(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#ifdef CL8_EXACT
// CL8_EXACT: the replaced (ONE2 / split) Triton path's operations at each rounding point.
// TRITON_EX2 / TRITON_DIV: the PTX Triton emits for tl.math.exp2 / the fp32 ``/`` of those kernels.
__device__ __forceinline__ float t_ex2(float x) { float r; asm(TRITON_EX2 " %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float t_div(float a, float b) { float r; asm(TRITON_DIV " %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_sub(float a, float b) { float r; asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
// two fp32 -> bf16x2 (lo in the low half), RN: tl.Tensor.to(tl.bfloat16)
__device__ __forceinline__ u32 bf16x2(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
// two E4M3 bytes (low byte first) -> bf16x2 (low half first); exact (E4M3 -> f16 -> f32 -> bf16, each exact)
__device__ __forceinline__ u32 e4m3x2_bf16x2(u32 v) {
  const u32 h = e4m3x2_f16x2(v);
  float lo, hi;
  asm("{ .reg .f16 a, b; mov.b32 {a, b}, %2; cvt.f32.f16 %0, a; cvt.f32.f16 %1, b; }" : "=f"(lo), "=f"(hi) : "r"(h));
  return bf16x2(lo, hi);
}
__device__ __forceinline__ void mma16816bf(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif
__device__ __forceinline__ void st_async2(u32 addr, float a, float b, u32 rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(addr), "f"(a), "f"(b), "r"(rbar) : "memory");
}
__device__ __forceinline__ u32 mapa(u32 a, u32 rank) { u32 r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
__device__ __forceinline__ void st_cluster2(u32 addr, float a, float b) {
  asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};" :: "r"(addr), "f"(a), "f"(b) : "memory");
}

// preattn_prep's norm (+ scale) and RoPE of one thread's 16 dims (quarter `qt` = lanes 2qt, 2qt+1 of a 64-wide
// head). The head's four quarters are lanes 4k .. 4k+3 of the warp (lane ^ 1, lane ^ 2). y: BF16 values as fp32.
__device__ __forceinline__ void prep16(const float* x, float* y, float eps, float scale, const float* cs_row, int qt,
                                       int rope) {
  float sl[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    float s = f_add(f_mul(x[8 * j], x[8 * j]), f_mul(x[8 * j + 1], x[8 * j + 1]));
#pragma unroll
    for (int e = 2; e < 8; ++e) s = f_add(s, f_mul(x[8 * j + e], x[8 * j + e]));
    sl[j] = s;
  }
  float u = f_add(sl[0], sl[1]);                                 // lane bit 0
  float v = f_add(u, __shfl_xor_sync(0xffffffffu, u, 1));        // lane bit 1
  float total = f_add(v, __shfl_xor_sync(0xffffffffu, v, 2));    // lane bit 2
  float inv = f_rsqrt(f_add(f_mul(total, 0.015625f), eps));
#pragma unroll
  for (int i = 0; i < 16; ++i) y[i] = bf16r(f_mul(bf16r(f_mul(x[i], inv)), scale));
  if (rope) {
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const float c = cs_row[qt * 8 + p], s = cs_row[32 + qt * 8 + p];
      const float e = y[2 * p], od = y[2 * p + 1];
      y[2 * p] = bf16r(f_fma_ftz(e, c, f_mul_ftz(-od, s)));
      y[2 * p + 1] = bf16r(f_fma_ftz(od, c, f_mul_ftz(e, s)));
    }
  }
}

__device__ __forceinline__ void load16_bf16(const u16* p, float* x) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint4 v = *reinterpret_cast<const uint4*>(p + 8 * i);
    x[8 * i + 0] = bf2f(v.x); x[8 * i + 1] = bf2f(v.x >> 16);
    x[8 * i + 2] = bf2f(v.y); x[8 * i + 3] = bf2f(v.y >> 16);
    x[8 * i + 4] = bf2f(v.z); x[8 * i + 5] = bf2f(v.z >> 16);
    x[8 * i + 6] = bf2f(v.w); x[8 * i + 7] = bf2f(v.w >> 16);
  }
}

#ifdef CL8_EXACT
#define CL8_MX_OFF (BAR_OFF + 128)  // the two key halves' row maxima: 4 x 2 x 2 x 32 floats
#endif
extern "C" __global__ void __launch_bounds__(NT, 1)
swa_cl8(const u16* qkv, long long qkv_stride, u8* __restrict__ pool, const int* __restrict__ bt,
        long long bt_req_stride, long long bt_kv_stride, const int* __restrict__ seq_lens,
        const float* __restrict__ kv_scale, const float* __restrict__ cos_sin, const pos_t* __restrict__ positions,
        float prep_eps, float q_scale, float sm_scale_log2, u16* __restrict__ out, long long out_stride,
        const u16* gate, long long gate_tok_stride, long long gate_head_stride, float gate_eps,
        int M, int q_stride, int k_col0, int v_col0, int rope, int pdl, u64* tbuf) {
  extern __shared__ __align__(128) u8 smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x, h = blockIdx.y, req = blockIdx.z;
  TSTAMP(0);
#ifdef CL8_INSTR
  if (tid == 0) { u32 sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); tbuf[(blockIdx.x + 8 * (blockIdx.y + HKV * blockIdx.z)) * 16 + 9] = sm_; }
#endif

  // ---------------- before the dependency wait: graph inputs and older cache bytes only
  const int L = LDP(seq_lens + req);
  const int past = L - M;
  int lo = past - (WINDOW - 1);
  if (lo < 0) lo = 0;
  const int first_page = (lo >> 5) + rank * PAGES;
  const int key0 = first_page * PG;
  const float scale = LDP(kv_scale);
  const float sb = bf16r(scale);
#ifdef CL8_EXACT
  const float dequant = t_div(1.0f, scale);  // the replaced path's 1.0 / scale
#else
  const float dequant = __fdiv_rn(1.0f, scale);
#endif
  const float qk_scale = f_mul(f_mul(sm_scale_log2, dequant), dequant);
  int* wpid = reinterpret_cast<int*>(smem + WID_OFF);
  float* cs = reinterpret_cast<float*>(smem + CS_OFF);
  const int* btr = bt + (long long)req * bt_req_stride;
  if (tid == 0) {
    const u32 bar = sm32(smem + BAR_OFF);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(RECV_BYTES) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // arrive now, wait right before the first push (by then every peer's mbarrier is armed): off the critical path
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  // warps 0-7: the window's cached K/V into registers, each thread loading its own pages' ids (no SMEM hand-off):
  // keys < past only; keys >= L and missing pages are zero; keys in [past, L) are the step's own (warps 8-9)
  uint4 rb[9];
  if (tid < NTM) {
    int pids[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int pl = 2 * i + (tid >> 7), kv = pl / PAGES, p = pl % PAGES, page = first_page + p;
      pids[i] = (page * PG < past) ? LDP(btr + kv * bt_kv_stride + page) : -1;
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * NTM + tid, pl = c >> 7, w = c & 127, p = pl % PAGES;
      const int key = (first_page + p) * PG + (w >> 2);
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (pids[i] >= 0 && key < past)
        v = LDP(reinterpret_cast<const uint4*>(pool + ((long long)pids[i] * HKV + h) * (PG * D) + w * 16));
      rb[i] = v;
    }
  } else {
    // warps 8-9: the new rows' page ids and the step's RoPE rows
    const int u = tid - NTM;
    if (u < 16) {
      const int t = u >> 1, kv = u & 1, pos = past + t, page = pos >> 5;
      int pid = -1;
      if (t < M && page >= first_page && page < first_page + PAGES) pid = LDP(btr + kv * bt_kv_stride + page);
      wpid[2 * t + kv] = pid;
    }
    if (rope) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int i = k * 64 + u, t = i >> 6, c = i & 63;
        float v = 0.f;
        if (t < M) v = LDP(cos_sin + (long long)LDP(positions + req * M + t) * 64 + c);
        cs[i] = v;
      }
    }
  }
  TSTAMP(1);
  // ---------------- the dependency wait: the QKV projection (q, k, v and the gate) from here on
  if (pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  __syncthreads();  // wpid / RoPE rows
  TSTAMP(2);
  // gate of the token this CTA merges (token `rank`): warp = query head, two columns per lane
  float gv0 = 0.f, gv1 = 0.f;
  if (rank < M && warp < 8) {
    const u32 g2 = *reinterpret_cast<const u32*>(gate + (long long)(req * M + rank) * gate_tok_stride +
                                                 (long long)(h * GQ + warp) * gate_head_stride + 2 * lane);
    gv0 = bf2f(g2); gv1 = bf2f(g2 >> 16);
  }
  // query rows: row = token * 8 + query head, four threads per row (16 dims each). The q loads are issued first,
  // the window's K/V tiles are written while they are in flight, then the prep runs.
  if (warp < 8) {
    const int row = tid >> 2, qt = tid & 3, t = row >> 3, qh = h * GQ + (row & 7);
    float x[16], y[16];
    if (t < M) {
      load16_bf16(qkv + (long long)(req * M + t) * qkv_stride + (long long)qh * q_stride + qt * 16, x);
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) x[i] = 0.f;
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * NTM + tid, pl = c >> 7, w = c & 127, kv = pl / PAGES, p = pl % PAGES;
      const int krow = p * PG + (w >> 2), part = w & 3;
      const int key = key0 + krow;
      if (key >= past && key < L) continue;  // the step's own keys: warps 8-9 write them
      const uint4 v = rb[i];
      if (kv == 0) {
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz8(krow, part)) = v;
      } else {
        uint4 a, b;
#ifdef CL8_EXACT
        a.x = e4m3x2_bf16x2(v.x); a.y = e4m3x2_bf16x2(v.x >> 16); a.z = e4m3x2_bf16x2(v.y); a.w = e4m3x2_bf16x2(v.y >> 16);
        b.x = e4m3x2_bf16x2(v.z); b.y = e4m3x2_bf16x2(v.z >> 16); b.z = e4m3x2_bf16x2(v.w); b.w = e4m3x2_bf16x2(v.w >> 16);
#else
        a.x = e4m3x2_f16x2(v.x); a.y = e4m3x2_f16x2(v.x >> 16); a.z = e4m3x2_f16x2(v.y); a.w = e4m3x2_f16x2(v.y >> 16);
        b.x = e4m3x2_f16x2(v.z); b.y = e4m3x2_f16x2(v.z >> 16); b.z = e4m3x2_f16x2(v.w); b.w = e4m3x2_f16x2(v.w >> 16);
#endif
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part)) = a;
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part + 1)) = b;
      }
    }
    if (CL8_ABL == 5) {
#pragma unroll
      for (int i = 0; i < 16; ++i) y[i] = x[i];
    } else {
      prep16(x, y, prep_eps, q_scale, cs + (t < M ? t : 0) * 64, qt, rope);
    }
    u32 q8[4];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      float a = 0.f, b = 0.f;
      if (t < M) { a = bf16r(f_mul(y[2 * p], sb)); b = bf16r(f_mul(y[2 * p + 1], sb)); }
      const u32 e = e4m3x2(a, b);
      if (p & 1) q8[p >> 1] |= e << 16; else q8[p >> 1] = e;
    }
    *reinterpret_cast<uint4*>(smem + SQ_OFF + swz8(row, qt)) = make_uint4(q8[0], q8[1], q8[2], q8[3]);
  }
  // the step's keys (warp 8) and values (warp 9) on this CTA's pages, four lanes per token
  // the step's rows are consecutive positions on at most two pages: this CTA holds one iff it holds the first or last
  if (warp >= 8 && (wpid[0] >= 0 || wpid[2 * (M - 1)] >= 0)) {
    const int kvsel = warp - 8, t = lane >> 2, qt = lane & 3;
    const int pid = (t < M) ? wpid[2 * t + kvsel] : -1;
    float x[16], y[16];
    if (pid >= 0) {
      load16_bf16(qkv + (long long)(req * M + t) * qkv_stride + (kvsel ? v_col0 : k_col0) + h * D + qt * 16, x);
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) x[i] = 0.f;
    }
    prep16(x, y, prep_eps, 1.0f, cs + t * 64, qt, rope);  // keys; the value warp discards it
    if (pid >= 0) {
      u32 e8[4], w[8];
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        const float a = bf16r(f_mul(kvsel ? x[2 * p] : y[2 * p], sb));
        const float b = bf16r(f_mul(kvsel ? x[2 * p + 1] : y[2 * p + 1], sb));
        const u32 e = e4m3x2(a, b);
        if (p & 1) e8[p >> 1] |= e << 16; else e8[p >> 1] = e;
#ifdef CL8_EXACT
        w[p] = e4m3x2_bf16x2(e);
#else
        w[p] = e4m3x2_f16x2(e);
#endif
      }
      const int pos = past + t;
      u8* dst = pool + ((long long)pid * HKV + h) * (PG * D) + (pos & 31) * D + qt * 16;
      *reinterpret_cast<uint4*>(dst) = make_uint4(e8[0], e8[1], e8[2], e8[3]);
      const int row = pos - key0;
      if (kvsel == 0) {
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz8(row, qt)) = make_uint4(e8[0], e8[1], e8[2], e8[3]);
      } else {
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(row, 2 * qt)) = make_uint4(w[0], w[1], w[2], w[3]);
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(row, 2 * qt + 1)) = make_uint4(w[4], w[5], w[6], w[7]);
      }
    }
  }
  __syncthreads();
  TSTAMP(3);

  if (warp < 8) {  // ======== attention warps
  // ---------------- S = Q K^T: warp w = row block rb (rows 16rb.., tokens 2rb, 2rb+1) x key half kh (144 keys)
  const int rb = warp & 3, kh = warp >> 2;
  const int g = lane >> 2, c4 = lane & 3, mi = lane >> 3, rin = lane & 7;  // codespell:ignore
  u32 qa[2][4];
  {
    const u32 sq = sm32(smem + SQ_OFF);
    const int row = rb * 16 + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) ldsm4(sq + swz8(row, 2 * kk + (mi >> 1)), qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3]);
  }
  const int t_lo = 2 * rb, t_hi = t_lo + 1;
  const int qp_lo = past + t_lo, qp_hi = past + t_hi;
  // the keys row t attends: [max(lo, qp - WINDOW + 1), qp] (empty for t >= M)
  const int jlo_lo = max(lo, qp_lo - WINDOW + 1), jhi_lo = t_lo < M ? qp_lo : -1;
  const int jlo_hi = max(lo, qp_hi - WINDOW + 1), jhi_hi = t_hi < M ? qp_hi : -1;
  const int jhi_u = max(jhi_lo, jhi_hi);  // the union of both rows' ranges is [jlo_lo, jhi_u]
  const int kbase = key0 + kh * 144;
  float sa[18][4];
#pragma unroll
  for (int n = 0; n < 18; ++n) sa[n][0] = sa[n][1] = sa[n][2] = sa[n][3] = 0.f;
  if (CL8_ABL != 1) {
    const u32 sk = sm32(smem + SK_OFF);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int n = 0; n < 18; n += 2) {
        // matrices: (tile n, dims 32kk..+15), (tile n, +16..31), (tile n+1, ..), (tile n+1, ..): FP8 bytes
        const int krow = kh * 144 + 8 * (n + (mi >> 1)) + rin;  // codespell:ignore
        u32 b0, b1, b2, b3;
        ldsm4(sk + swz8(krow, 2 * kk + (mi & 1)), b0, b1, b2, b3);
        mma16832(sa[n], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
        mma16832(sa[n + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b2, b3);
      }
    }
  }
  TSTAMPM(4);
#ifdef CL8_EXACT
  // CL8_EXACT: the replaced (ONE2 / split) path at every rounding point. sc = s * qk_scale (fp32), keys outside the
  // row's range -inf; the partition (this CTA's 288 keys) row max m = max(-1e30, max sc); p = exp2(sc - m) in fp32
  // (Triton's exp2); l = the fp32 sum of p; P rounded to bf16 for the bf16 P.V MMA (fp32 accumulate); the partial is
  // (acc * dequant, m, l). Only the order of the sums differs.
  float m_lo = NEG_INF, m_hi = NEG_INF;
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const int jt = kbase + 8 * n;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int j = jt + 2 * c4 + e;
      float a = f_mul(sa[n][e], qk_scale), b = f_mul(sa[n][2 + e], qk_scale);
      if ((unsigned)(j - jlo_lo) > (unsigned)(jhi_lo - jlo_lo)) a = NEG_INF;
      if ((unsigned)(j - jlo_hi) > (unsigned)(jhi_hi - jlo_hi)) b = NEG_INF;
      sa[n][e] = a; sa[n][2 + e] = b;
      m_lo = fmaxf(m_lo, a); m_hi = fmaxf(m_hi, b);
    }
  }
  m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 1)); m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
  m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 1)); m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
  {
    // the CTA's two key halves (warps rb and rb + 4) exchange their row maxima: one max per partition
    float* mx = reinterpret_cast<float*>(smem + CL8_MX_OFF);
    mx[((rb * 2 + kh) * 2) * 32 + lane] = m_lo;
    mx[((rb * 2 + kh) * 2 + 1) * 32 + lane] = m_hi;
    asm volatile("bar.sync 1, 256;" ::: "memory");
    m_lo = fmaxf(m_lo, mx[((rb * 2 + (kh ^ 1)) * 2) * 32 + lane]);
    m_hi = fmaxf(m_hi, mx[((rb * 2 + (kh ^ 1)) * 2 + 1) * 32 + lane]);
  }
  m_lo = fmaxf(m_lo, -1.0e30f);
  m_hi = fmaxf(m_hi, -1.0e30f);
  u32 pl[18], ph[18];
  float l_lo = 0.f, l_hi = 0.f;
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const float p0 = t_ex2(f_sub(sa[n][0], m_lo)), p1 = t_ex2(f_sub(sa[n][1], m_lo));
    const float p2 = t_ex2(f_sub(sa[n][2], m_hi)), p3 = t_ex2(f_sub(sa[n][3], m_hi));
    l_lo = f_add(f_add(l_lo, p0), p1);
    l_hi = f_add(f_add(l_hi, p2), p3);
    pl[n] = bf16x2(p0, p1);
    ph[n] = bf16x2(p2, p3);
  }
  l_lo = f_add(l_lo, __shfl_xor_sync(0xffffffffu, l_lo, 1)); l_lo = f_add(l_lo, __shfl_xor_sync(0xffffffffu, l_lo, 2));
  l_hi = f_add(l_hi, __shfl_xor_sync(0xffffffffu, l_hi, 1)); l_hi = f_add(l_hi, __shfl_xor_sync(0xffffffffu, l_hi, 2));
  TSTAMPM(5);
  // ---------------- O = P V over the warp's keys: bf16 P and V, fp32 accumulate
  float oa[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) oa[n][0] = oa[n][1] = oa[n][2] = oa[n][3] = 0.f;
  {
    const u32 sv = sm32(smem + SV_OFF);
#pragma unroll
    for (int kk = 0; kk < 9; ++kk) {
      const u32 a0 = pl[2 * kk], a1 = ph[2 * kk], a2 = pl[2 * kk + 1], a3 = ph[2 * kk + 1];
      const int vrow = kh * 144 + 16 * kk + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        u32 b0, b1, b2, b3;
        ldsm4t(sv + swz(vrow, 2 * q + (mi >> 1)), b0, b1, b2, b3);
        mma16816bf(oa[2 * q], a0, a1, a2, a3, b0, b1);
        mma16816bf(oa[2 * q + 1], a0, a1, a2, a3, b2, b3);
      }
    }
  }
  TSTAMPM(6);
  // ---------------- the two key halves share the partition's max: their P.V and row sums add
  float* scr = reinterpret_cast<float*>(smem + SCR_OFF) + rb * 36 * 32 + lane;
  if (kh == 1) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
      for (int e = 0; e < 4; ++e) scr[(4 * n + e) * 32] = oa[n][e];
    }
    scr[34 * 32] = l_lo; scr[35 * 32] = l_hi;
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (kh == 0) {
    const float L_lo = f_add(l_lo, scr[34 * 32]), L_hi = f_add(l_hi, scr[35 * 32]);
    float* recv = reinterpret_cast<float*>(smem + RECV_OFF);
    const u32 slot = sm32(recv + (rank * RM + g) * ROWF);
    const u32 bar = sm32(smem + BAR_OFF);
    const u32 ra_lo = mapa(slot, t_lo), ra_hi = mapa(slot, t_hi);
    const u32 rb_lo = mapa(bar, t_lo), rb_hi = mapa(bar, t_hi);
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const float o0 = f_mul(f_add(oa[n][0], scr[(4 * n + 0) * 32]), dequant);
      const float o1 = f_mul(f_add(oa[n][1], scr[(4 * n + 1) * 32]), dequant);
      const float o2 = f_mul(f_add(oa[n][2], scr[(4 * n + 2) * 32]), dequant);
      const float o3 = f_mul(f_add(oa[n][3], scr[(4 * n + 3) * 32]), dequant);
      if (t_lo < M) st_async2(ra_lo + (8 * n + 2 * c4) * 4, o0, o1, rb_lo);
      if (t_hi < M) st_async2(ra_hi + (8 * n + 2 * c4) * 4, o2, o3, rb_hi);
    }
    if (c4 == 0) {
      if (t_lo < M) st_async2(ra_lo + 64 * 4, m_lo, L_lo, rb_lo);
      if (t_hi < M) st_async2(ra_hi + 64 * 4, m_hi, L_hi, rb_hi);
    }
  }
#else
  // mask (only tiles that straddle a row's range), softmax over the warp's 144 keys; the scale (> 0) is folded
  // into the exponent: p = 2^(s * qk_scale - m * qk_scale)
  float m_lo = NEG_INF, m_hi = NEG_INF;
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const int jt = kbase + 8 * n;
    const bool in_lo = jt >= jlo_lo && jt + 7 <= jhi_lo, in_hi = jt >= jlo_hi && jt + 7 <= jhi_hi;
    if (!(in_lo && in_hi)) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int j = jt + 2 * c4 + e;
        if ((unsigned)(j - jlo_lo) > (unsigned)(jhi_lo - jlo_lo)) sa[n][e] = NEG_INF;
        if ((unsigned)(j - jlo_hi) > (unsigned)(jhi_hi - jlo_hi)) sa[n][2 + e] = NEG_INF;
      }
    }
    m_lo = fmaxf(m_lo, fmaxf(sa[n][0], sa[n][1]));
    m_hi = fmaxf(m_hi, fmaxf(sa[n][2], sa[n][3]));
  }
  m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 1)); m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
  m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 1)); m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
  // ONE2's m is max(-1e30, max(s * scale)); here m is kept in raw units and scaled once
  const float ms_lo = fmaxf(m_lo * qk_scale, -1.0e30f), ms_hi = fmaxf(m_hi * qk_scale, -1.0e30f);
  // P = 2^(s * scale - m) in f16 straight from the MUFU (ex2.approx.f16x2: two per op); the row sums come from the
  // P.V MMA itself (a ones column), so they are the sums of exactly the P values that weigh V
  u32 pl[18], ph[18];
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const u32 xl = f16x2(fmaf(sa[n][0], qk_scale, -ms_lo), fmaf(sa[n][1], qk_scale, -ms_lo));
    const u32 xh = f16x2(fmaf(sa[n][2], qk_scale, -ms_hi), fmaf(sa[n][3], qk_scale, -ms_hi));
    pl[n] = (CL8_ABL == 3) ? xl : ex2h2(xl);
    ph[n] = (CL8_ABL == 3) ? xh : ex2h2(xh);
  }
  const float m_lo_out = ms_lo, m_hi_out = ms_hi;
  TSTAMPM(5);
  // ---------------- O = P V over the warp's keys, plus l = P . 1 in an extra n8 tile (column 64)
  float oa[8][4], la[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int n = 0; n < 8; ++n) oa[n][0] = oa[n][1] = oa[n][2] = oa[n][3] = 0.f;
  {
    const u32 sv = sm32(smem + SV_OFF);
    const u32 ones = (g == 0) ? 0x3C003C00u : 0u;  // B column 0 of the extra tile: two f16 1.0
#pragma unroll
    for (int kk = 0; kk < 9; ++kk) {
      if (CL8_ABL == 1 || CL8_ABL == 2) continue;
      const u32 a0 = pl[2 * kk], a1 = ph[2 * kk], a2 = pl[2 * kk + 1], a3 = ph[2 * kk + 1];
      const int vrow = kh * 144 + 16 * kk + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        u32 b0, b1, b2, b3;
        ldsm4t(sv + swz(vrow, 2 * q + (mi >> 1)), b0, b1, b2, b3);
        mma16816(oa[2 * q], a0, a1, a2, a3, b0, b1);
        mma16816(oa[2 * q + 1], a0, a1, a2, a3, b2, b3);
      }
      mma16816(la, a0, a1, a2, a3, ones, ones);
    }
  }
  // row sums live in column 64 (lanes with c4 == 0): give them to the whole quad
  const float l_lo = __shfl_sync(0xffffffffu, la[0], lane & ~3), l_hi = __shfl_sync(0xffffffffu, la[2], lane & ~3);
  TSTAMPM(6);
  // ---------------- combine the two key halves of each row block in the CTA (warp rb + 4 into warp rb)
  float* scr = reinterpret_cast<float*>(smem + SCR_OFF) + rb * 36 * 32 + lane;
  if (kh == 1) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
      for (int e = 0; e < 4; ++e) scr[(4 * n + e) * 32] = oa[n][e];
    }
    scr[32 * 32] = m_lo_out; scr[33 * 32] = m_hi_out; scr[34 * 32] = l_lo; scr[35 * 32] = l_hi;
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (kh == 0) {
    const float m1_lo = scr[32 * 32], m1_hi = scr[33 * 32], l1_lo = scr[34 * 32], l1_hi = scr[35 * 32];
    const float mlo = fmaxf(m_lo_out, m1_lo), mhi = fmaxf(m_hi_out, m1_hi);
    const float a_lo = f_ex2(m_lo_out - mlo), b_lo = f_ex2(m1_lo - mlo);
    const float a_hi = f_ex2(m_hi_out - mhi), b_hi = f_ex2(m1_hi - mhi);
    const float L_lo = l_lo * a_lo + l1_lo * b_lo, L_hi = l_hi * a_hi + l1_hi * b_hi;
    // push: row lo -> CTA t_lo, row hi -> CTA t_hi (only tokens < M: no CTA waits for the others)
    float* recv = reinterpret_cast<float*>(smem + RECV_OFF);
    const u32 slot = sm32(recv + (rank * RM + g) * ROWF);
    const u32 bar = sm32(smem + BAR_OFF);
    const u32 ra_lo = mapa(slot, t_lo), ra_hi = mapa(slot, t_hi);
    const u32 rb_lo = mapa(bar, t_lo), rb_hi = mapa(bar, t_hi);
    const float dq_lo = dequant, dq_hi = dequant;
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const float o0 = (oa[n][0] * a_lo + scr[(4 * n + 0) * 32] * b_lo) * dq_lo;
      const float o1 = (oa[n][1] * a_lo + scr[(4 * n + 1) * 32] * b_lo) * dq_lo;
      const float o2 = (oa[n][2] * a_hi + scr[(4 * n + 2) * 32] * b_hi) * dq_hi;
      const float o3 = (oa[n][3] * a_hi + scr[(4 * n + 3) * 32] * b_hi) * dq_hi;
      if (t_lo < M) st_async2(ra_lo + (8 * n + 2 * c4) * 4, o0, o1, rb_lo);
      if (t_hi < M) st_async2(ra_hi + (8 * n + 2 * c4) * 4, o2, o3, rb_hi);
    }
    if (c4 == 0) {
      if (t_lo < M) st_async2(ra_lo + 64 * 4, mlo, L_lo, rb_lo);
      if (t_hi < M) st_async2(ra_hi + 64 * 4, mhi, L_hi, rb_hi);
    }
  }
#endif
  }  // ======== attention warps
  TSTAMP(7);
  // ---------------- merge token `rank` once its 8 partials (one per CTA) have landed: query head = warp
  if (rank < M && warp < 8 && CL8_ABL != 6) {
    const u32 bar = sm32(smem + BAR_OFF);
    u32 done = 0;
    while (!done) {
      asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                   : "=r"(done) : "r"(bar) : "memory");
    }
    const float* recv = reinterpret_cast<const float*>(smem + RECV_OFF);
    float ms[NPART], ls[NPART], mmax = NEG_INF;
#pragma unroll
    for (int s = 0; s < NPART; ++s) {
      const float2 ml = *reinterpret_cast<const float2*>(recv + (s * RM + warp) * ROWF + 64);
      ms[s] = ml.x; ls[s] = ml.y;
      mmax = fmaxf(mmax, ms[s]);
    }
    float den = 0.f, n0 = 0.f, n1 = 0.f;
#pragma unroll
    for (int s = 0; s < NPART; ++s) {
#ifdef CL8_EXACT
      const float w = ls[s] > 0.f ? t_ex2(f_sub(ms[s], mmax)) : 0.f;  // the replaced merge's exp2(m - m_max)
      den = f_add(den, f_mul(w, ls[s]));
#else
      const float w = ls[s] > 0.f ? f_ex2(ms[s] - mmax) : 0.f;
      den += w * ls[s];
#endif
      const float2 o = *reinterpret_cast<const float2*>(recv + (s * RM + warp) * ROWF + 2 * lane);
#ifdef CL8_EXACT
      n0 = f_add(n0, f_mul(o.x, w)); n1 = f_add(n1, f_mul(o.y, w));
#else
      n0 += o.x * w; n1 += o.y * w;
#endif
    }
#ifdef CL8_EXACT
    const float a0 = bf16r(t_div(n0, den)), a1 = bf16r(t_div(n1, den));
#else
    const float a0 = bf16r(n0 / den), a1 = bf16r(n1 / den);
#endif
    float sq = a0 * a0 + a1 * a1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float inv = f_rsqrt(sq * 0.015625f + gate_eps);
    const float r0 = bf16r(a0 * inv) * bf16r(1.f / (1.f + __expf(-gv0)));
    const float r1 = bf16r(a1 * inv) * bf16r(1.f / (1.f + __expf(-gv1)));
    *reinterpret_cast<u32*>(out + (long long)(req * M + rank) * out_stride + (h * GQ + warp) * D + 2 * lane) =
        (u32)f2bf(r0) | ((u32)f2bf(r1) << 16);
  }
  TSTAMP(8);
}
"""
#: ``cl8_tep8_wide_min_requests`` (``configure``; the ``swa_one_cluster_block`` lever's
#: TEP8_WIDE_MIN_REQUESTS): the TEP8 CL8 steps of that many requests or more launch ``swa_cl8w``
#: instead of ``swa_cl8``: ONE 8-CTA cluster per request (grid 8 x 1 x requests) that runs the
#: request's two KV heads in turn, where ``swa_cl8`` runs one cluster per (request, KV head) (grid 8 x
#: 2 x requests). swa_cl8w needs half the clusters of swa_cl8 at a given request count, so it stays in one
#: wave up to twice as many requests. Each head's pass is ``swa_cl8``'s
#: cluster of that head statement for statement -- the same 288 keys per CTA, the same 8 partials,
#: pushes and merge order, the same appended K/V bytes -- so every request's output and cache bytes
#: are swa_cl8's bit for bit (batch-invariant as swa_cl8). KV head 1's window is staged raw in shared
#: memory (cp.async, before the dependency wait, zero-filled where head 0 reads zero); each head has
#: its own receive buffer and mbarrier, and the two merges run after both passes. TEP8 (2 KV heads)
#: only; the TEP8 build compiles both kernels at once (``_cl8_function``), and a capture that finds
#: swa_cl8w missing launches swa_cl8 (the same bits). 0 (the default): swa_cl8 at every request count.
#: Generated from ``_CL8_SRC``'s kernel by a fixed list of edits (the shared helpers and constants
#: are ``_CL8_SRC``'s own text).
_CL8W_KERNEL = r"""// swa_cl8w: swa_cl8 with ONE cluster per request (grid 8 x 1 x requests) that runs the request's two KV heads in turn
// (TEP8: HKV 2), so 12..16-request steps fit one wave. Each head's pass is swa_cl8's cluster of that head statement for
// statement (the same pages per CTA, partials, pushes and merge order): the same bits. Head 1's window is staged in
// shared memory before the dependency wait; each head has its own receive buffer and mbarrier, and both merges run
// after both passes.
#if HKV != 2
#error "swa_cl8w is the TEP8 build (2 KV heads per rank)"
#endif
#define BAR1_OFF (BAR_OFF + 8)
#define RECV1_OFF (BAR_OFF + 16)                       // head 1's receive buffer
#define STG_OFF (RECV1_OFF + NPART * RM * ROWF * 4)    // head 1's window bytes, raw: [9 * 256][16 B]
#define CL8W_SMEM_END (STG_OFF + 9 * NTM * 16)
#ifndef CL8W_SMEM
#define CL8W_SMEM (180 * 1024)
#endif
static_assert(CL8W_SMEM_END <= CL8W_SMEM, "swa_cl8w shared memory");
static_assert((RECV1_OFF % 16) == 0 && (STG_OFF % 16) == 0, "swa_cl8w alignment");
#ifdef CL8_EXACT
#undef CL8_MX_OFF
#define CL8_MX_OFF CL8W_SMEM_END  // the two key halves' row maxima: 4 x 2 x 2 x 32 floats
static_assert(CL8_MX_OFF + 2048 <= CL8W_SMEM, "swa_cl8w exact: shared memory");
#endif

extern "C" __global__ void __launch_bounds__(NT, 1)
swa_cl8w(const u16* qkv, long long qkv_stride, u8* __restrict__ pool, const int* __restrict__ bt,
        long long bt_req_stride, long long bt_kv_stride, const int* __restrict__ seq_lens,
        const float* __restrict__ kv_scale, const float* __restrict__ cos_sin, const pos_t* __restrict__ positions,
        float prep_eps, float q_scale, float sm_scale_log2, u16* __restrict__ out, long long out_stride,
        const u16* gate, long long gate_tok_stride, long long gate_head_stride, float gate_eps,
        int M, int q_stride, int k_col0, int v_col0, int rope, int pdl, u64* tbuf) {
  extern __shared__ __align__(128) u8 smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x, req = blockIdx.z;  // gridDim.y == 1: this cluster runs both KV heads
  TSTAMP(0);
#ifdef CL8_INSTR
  if (tid == 0) { u32 sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); tbuf[(blockIdx.x + 8 * (blockIdx.y + HKV * blockIdx.z)) * 16 + 9] = sm_; }
#endif

  // ---------------- before the dependency wait: graph inputs and older cache bytes only
  const int L = LDP(seq_lens + req);
  const int past = L - M;
  int lo = past - (WINDOW - 1);
  if (lo < 0) lo = 0;
  const int first_page = (lo >> 5) + rank * PAGES;
  const int key0 = first_page * PG;
  const float scale = LDP(kv_scale);
  const float sb = bf16r(scale);
#ifdef CL8_EXACT
  const float dequant = t_div(1.0f, scale);  // the replaced path's 1.0 / scale
#else
  const float dequant = __fdiv_rn(1.0f, scale);
#endif
  const float qk_scale = f_mul(f_mul(sm_scale_log2, dequant), dequant);
  int* wpid = reinterpret_cast<int*>(smem + WID_OFF);
  float* cs = reinterpret_cast<float*>(smem + CS_OFF);
  const int* btr = bt + (long long)req * bt_req_stride;
  if (tid == 0) {
#pragma unroll
    for (int hb = 0; hb < HKV; ++hb) {  // one receive mbarrier (and buffer) per KV head
      const u32 bar = sm32(smem + BAR_OFF + 8 * hb);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(RECV_BYTES) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // arrive now, wait right before the first push (by then every peer's mbarrier is armed): off the critical path
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  // warps 0-7: the window's cached K/V into registers, each thread loading its own pages' ids (no SMEM hand-off):
  // keys < past only; keys >= L and missing pages are zero; keys in [past, L) are the step's own (warps 8-9)
  uint4 rb[9];
  if (tid < NTM) {
    int pids[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int pl = 2 * i + (tid >> 7), kv = pl / PAGES, p = pl % PAGES, page = first_page + p;
      pids[i] = (page * PG < past) ? LDP(btr + kv * bt_kv_stride + page) : -1;
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * NTM + tid, pl = c >> 7, w = c & 127, p = pl % PAGES;
      const int key = (first_page + p) * PG + (w >> 2);
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (pids[i] >= 0 && key < past)
        v = LDP(reinterpret_cast<const uint4*>(pool + ((long long)pids[i] * HKV + 0) * (PG * D) + w * 16));
      rb[i] = v;
    }
    // KV head 1's window bytes, staged raw in shared memory (cp.async, zero-filled where head 0 loads zero) while the
    // predecessor runs: head 1's pass reads them from there instead of from global memory
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * NTM + tid, pl = c >> 7, w = c & 127, p = pl % PAGES;
      const int key = (first_page + p) * PG + (w >> 2);
      const bool ok = pids[i] >= 0 && key < past;
      const u8* src = ok ? pool + ((long long)pids[i] * HKV + 1) * (PG * D) + w * 16 : pool;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                   :: "r"(sm32(smem + STG_OFF + c * 16)), "l"(src), "r"(ok ? 16 : 0) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  } else {
    // warps 8-9: the new rows' page ids and the step's RoPE rows
    const int u = tid - NTM;
    if (u < 16) {
      const int t = u >> 1, kv = u & 1, pos = past + t, page = pos >> 5;
      int pid = -1;
      if (t < M && page >= first_page && page < first_page + PAGES) pid = LDP(btr + kv * bt_kv_stride + page);
      wpid[2 * t + kv] = pid;
    }
    if (rope) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int i = k * 64 + u, t = i >> 6, c = i & 63;
        float v = 0.f;
        if (t < M) v = LDP(cos_sin + (long long)LDP(positions + req * M + t) * 64 + c);
        cs[i] = v;
      }
    }
  }
  TSTAMP(1);
  // ---------------- the dependency wait: the QKV projection (q, k, v and the gate) from here on
  if (pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  __syncthreads();  // wpid / RoPE rows
  TSTAMP(2);
  float gva0 = 0.f, gva1 = 0.f, gvb0 = 0.f, gvb1 = 0.f;  // each KV head's gate values, for the merges
  // ======== the two KV heads in turn, each exactly as swa_cl8's cluster of that head computes it
#pragma unroll
  for (int h = 0; h < HKV; ++h) {
  if (h) {
    // head 0's attention has read its tiles (SK / SV / SQ / SCR are reused); head 1's staged bytes have landed
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
  }
  // gate of the token this CTA merges (token `rank`): warp = query head, two columns per lane
  float gv0 = 0.f, gv1 = 0.f;
  if (rank < M && warp < 8) {
    const u32 g2 = *reinterpret_cast<const u32*>(gate + (long long)(req * M + rank) * gate_tok_stride +
                                                 (long long)(h * GQ + warp) * gate_head_stride + 2 * lane);
    gv0 = bf2f(g2); gv1 = bf2f(g2 >> 16);
  }
  if (h == 0) { gva0 = gv0; gva1 = gv1; } else { gvb0 = gv0; gvb1 = gv1; }
  // query rows: row = token * 8 + query head, four threads per row (16 dims each). The q loads are issued first,
  // the window's K/V tiles are written while they are in flight, then the prep runs.
  if (warp < 8) {
    const int row = tid >> 2, qt = tid & 3, t = row >> 3, qh = h * GQ + (row & 7);
    float x[16], y[16];
    if (t < M) {
      load16_bf16(qkv + (long long)(req * M + t) * qkv_stride + (long long)qh * q_stride + qt * 16, x);
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) x[i] = 0.f;
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * NTM + tid, pl = c >> 7, w = c & 127, kv = pl / PAGES, p = pl % PAGES;
      const int krow = p * PG + (w >> 2), part = w & 3;
      const int key = key0 + krow;
      if (key >= past && key < L) continue;  // the step's own keys: warps 8-9 write them
      const uint4 v = h ? *reinterpret_cast<const uint4*>(smem + STG_OFF + c * 16) : rb[i];
      if (kv == 0) {
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz8(krow, part)) = v;
      } else {
        uint4 a, b;
#ifdef CL8_EXACT
        a.x = e4m3x2_bf16x2(v.x); a.y = e4m3x2_bf16x2(v.x >> 16); a.z = e4m3x2_bf16x2(v.y); a.w = e4m3x2_bf16x2(v.y >> 16);
        b.x = e4m3x2_bf16x2(v.z); b.y = e4m3x2_bf16x2(v.z >> 16); b.z = e4m3x2_bf16x2(v.w); b.w = e4m3x2_bf16x2(v.w >> 16);
#else
        a.x = e4m3x2_f16x2(v.x); a.y = e4m3x2_f16x2(v.x >> 16); a.z = e4m3x2_f16x2(v.y); a.w = e4m3x2_f16x2(v.y >> 16);
        b.x = e4m3x2_f16x2(v.z); b.y = e4m3x2_f16x2(v.z >> 16); b.z = e4m3x2_f16x2(v.w); b.w = e4m3x2_f16x2(v.w >> 16);
#endif
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part)) = a;
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part + 1)) = b;
      }
    }
    if (CL8_ABL == 5) {
#pragma unroll
      for (int i = 0; i < 16; ++i) y[i] = x[i];
    } else {
      prep16(x, y, prep_eps, q_scale, cs + (t < M ? t : 0) * 64, qt, rope);
    }
    u32 q8[4];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      float a = 0.f, b = 0.f;
      if (t < M) { a = bf16r(f_mul(y[2 * p], sb)); b = bf16r(f_mul(y[2 * p + 1], sb)); }
      const u32 e = e4m3x2(a, b);
      if (p & 1) q8[p >> 1] |= e << 16; else q8[p >> 1] = e;
    }
    *reinterpret_cast<uint4*>(smem + SQ_OFF + swz8(row, qt)) = make_uint4(q8[0], q8[1], q8[2], q8[3]);
  }
  // the step's keys (warp 8) and values (warp 9) on this CTA's pages, four lanes per token
  // the step's rows are consecutive positions on at most two pages: this CTA holds one iff it holds the first or last
  if (warp >= 8 && (wpid[0] >= 0 || wpid[2 * (M - 1)] >= 0)) {
    const int kvsel = warp - 8, t = lane >> 2, qt = lane & 3;
    const int pid = (t < M) ? wpid[2 * t + kvsel] : -1;
    float x[16], y[16];
    if (pid >= 0) {
      load16_bf16(qkv + (long long)(req * M + t) * qkv_stride + (kvsel ? v_col0 : k_col0) + h * D + qt * 16, x);
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) x[i] = 0.f;
    }
    prep16(x, y, prep_eps, 1.0f, cs + t * 64, qt, rope);  // keys; the value warp discards it
    if (pid >= 0) {
      u32 e8[4], w[8];
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        const float a = bf16r(f_mul(kvsel ? x[2 * p] : y[2 * p], sb));
        const float b = bf16r(f_mul(kvsel ? x[2 * p + 1] : y[2 * p + 1], sb));
        const u32 e = e4m3x2(a, b);
        if (p & 1) e8[p >> 1] |= e << 16; else e8[p >> 1] = e;
#ifdef CL8_EXACT
        w[p] = e4m3x2_bf16x2(e);
#else
        w[p] = e4m3x2_f16x2(e);
#endif
      }
      const int pos = past + t;
      u8* dst = pool + ((long long)pid * HKV + h) * (PG * D) + (pos & 31) * D + qt * 16;
      *reinterpret_cast<uint4*>(dst) = make_uint4(e8[0], e8[1], e8[2], e8[3]);
      const int row = pos - key0;
      if (kvsel == 0) {
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz8(row, qt)) = make_uint4(e8[0], e8[1], e8[2], e8[3]);
      } else {
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(row, 2 * qt)) = make_uint4(w[0], w[1], w[2], w[3]);
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(row, 2 * qt + 1)) = make_uint4(w[4], w[5], w[6], w[7]);
      }
    }
  }
  __syncthreads();
  TSTAMP(3);

  if (warp < 8) {  // ======== attention warps
  // ---------------- S = Q K^T: warp w = row block rb (rows 16rb.., tokens 2rb, 2rb+1) x key half kh (144 keys)
  const int rb = warp & 3, kh = warp >> 2;
  const int g = lane >> 2, c4 = lane & 3, mi = lane >> 3, rin = lane & 7;  // codespell:ignore
  u32 qa[2][4];
  {
    const u32 sq = sm32(smem + SQ_OFF);
    const int row = rb * 16 + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) ldsm4(sq + swz8(row, 2 * kk + (mi >> 1)), qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3]);
  }
  const int t_lo = 2 * rb, t_hi = t_lo + 1;
  const int qp_lo = past + t_lo, qp_hi = past + t_hi;
  // the keys row t attends: [max(lo, qp - WINDOW + 1), qp] (empty for t >= M)
  const int jlo_lo = max(lo, qp_lo - WINDOW + 1), jhi_lo = t_lo < M ? qp_lo : -1;
  const int jlo_hi = max(lo, qp_hi - WINDOW + 1), jhi_hi = t_hi < M ? qp_hi : -1;
  const int jhi_u = max(jhi_lo, jhi_hi);  // the union of both rows' ranges is [jlo_lo, jhi_u]
  const int kbase = key0 + kh * 144;
  float sa[18][4];
#pragma unroll
  for (int n = 0; n < 18; ++n) sa[n][0] = sa[n][1] = sa[n][2] = sa[n][3] = 0.f;
  if (CL8_ABL != 1) {
    const u32 sk = sm32(smem + SK_OFF);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int n = 0; n < 18; n += 2) {
        // matrices: (tile n, dims 32kk..+15), (tile n, +16..31), (tile n+1, ..), (tile n+1, ..): FP8 bytes
        const int krow = kh * 144 + 8 * (n + (mi >> 1)) + rin;  // codespell:ignore
        u32 b0, b1, b2, b3;
        ldsm4(sk + swz8(krow, 2 * kk + (mi & 1)), b0, b1, b2, b3);
        mma16832(sa[n], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
        mma16832(sa[n + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b2, b3);
      }
    }
  }
  TSTAMPM(4);
#ifdef CL8_EXACT
  // CL8_EXACT: the replaced (ONE2 / split) path at every rounding point. sc = s * qk_scale (fp32), keys outside the
  // row's range -inf; the partition (this CTA's 288 keys) row max m = max(-1e30, max sc); p = exp2(sc - m) in fp32
  // (Triton's exp2); l = the fp32 sum of p; P rounded to bf16 for the bf16 P.V MMA (fp32 accumulate); the partial is
  // (acc * dequant, m, l). Only the order of the sums differs.
  float m_lo = NEG_INF, m_hi = NEG_INF;
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const int jt = kbase + 8 * n;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int j = jt + 2 * c4 + e;
      float a = f_mul(sa[n][e], qk_scale), b = f_mul(sa[n][2 + e], qk_scale);
      if ((unsigned)(j - jlo_lo) > (unsigned)(jhi_lo - jlo_lo)) a = NEG_INF;
      if ((unsigned)(j - jlo_hi) > (unsigned)(jhi_hi - jlo_hi)) b = NEG_INF;
      sa[n][e] = a; sa[n][2 + e] = b;
      m_lo = fmaxf(m_lo, a); m_hi = fmaxf(m_hi, b);
    }
  }
  m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 1)); m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
  m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 1)); m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
  {
    // the CTA's two key halves (warps rb and rb + 4) exchange their row maxima: one max per partition
    float* mx = reinterpret_cast<float*>(smem + CL8_MX_OFF);
    mx[((rb * 2 + kh) * 2) * 32 + lane] = m_lo;
    mx[((rb * 2 + kh) * 2 + 1) * 32 + lane] = m_hi;
    asm volatile("bar.sync 1, 256;" ::: "memory");
    m_lo = fmaxf(m_lo, mx[((rb * 2 + (kh ^ 1)) * 2) * 32 + lane]);
    m_hi = fmaxf(m_hi, mx[((rb * 2 + (kh ^ 1)) * 2 + 1) * 32 + lane]);
  }
  m_lo = fmaxf(m_lo, -1.0e30f);
  m_hi = fmaxf(m_hi, -1.0e30f);
  u32 pl[18], ph[18];
  float l_lo = 0.f, l_hi = 0.f;
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const float p0 = t_ex2(f_sub(sa[n][0], m_lo)), p1 = t_ex2(f_sub(sa[n][1], m_lo));
    const float p2 = t_ex2(f_sub(sa[n][2], m_hi)), p3 = t_ex2(f_sub(sa[n][3], m_hi));
    l_lo = f_add(f_add(l_lo, p0), p1);
    l_hi = f_add(f_add(l_hi, p2), p3);
    pl[n] = bf16x2(p0, p1);
    ph[n] = bf16x2(p2, p3);
  }
  l_lo = f_add(l_lo, __shfl_xor_sync(0xffffffffu, l_lo, 1)); l_lo = f_add(l_lo, __shfl_xor_sync(0xffffffffu, l_lo, 2));
  l_hi = f_add(l_hi, __shfl_xor_sync(0xffffffffu, l_hi, 1)); l_hi = f_add(l_hi, __shfl_xor_sync(0xffffffffu, l_hi, 2));
  TSTAMPM(5);
  // ---------------- O = P V over the warp's keys: bf16 P and V, fp32 accumulate
  float oa[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) oa[n][0] = oa[n][1] = oa[n][2] = oa[n][3] = 0.f;
  {
    const u32 sv = sm32(smem + SV_OFF);
#pragma unroll
    for (int kk = 0; kk < 9; ++kk) {
      const u32 a0 = pl[2 * kk], a1 = ph[2 * kk], a2 = pl[2 * kk + 1], a3 = ph[2 * kk + 1];
      const int vrow = kh * 144 + 16 * kk + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        u32 b0, b1, b2, b3;
        ldsm4t(sv + swz(vrow, 2 * q + (mi >> 1)), b0, b1, b2, b3);
        mma16816bf(oa[2 * q], a0, a1, a2, a3, b0, b1);
        mma16816bf(oa[2 * q + 1], a0, a1, a2, a3, b2, b3);
      }
    }
  }
  TSTAMPM(6);
  // ---------------- the two key halves share the partition's max: their P.V and row sums add
  float* scr = reinterpret_cast<float*>(smem + SCR_OFF) + rb * 36 * 32 + lane;
  if (kh == 1) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
      for (int e = 0; e < 4; ++e) scr[(4 * n + e) * 32] = oa[n][e];
    }
    scr[34 * 32] = l_lo; scr[35 * 32] = l_hi;
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (kh == 0) {
    const float L_lo = f_add(l_lo, scr[34 * 32]), L_hi = f_add(l_hi, scr[35 * 32]);
    float* recv = reinterpret_cast<float*>(smem + (h ? RECV1_OFF : RECV_OFF));
    const u32 slot = sm32(recv + (rank * RM + g) * ROWF);
    const u32 bar = sm32(smem + BAR_OFF + 8 * h);
    const u32 ra_lo = mapa(slot, t_lo), ra_hi = mapa(slot, t_hi);
    const u32 rb_lo = mapa(bar, t_lo), rb_hi = mapa(bar, t_hi);
    if (h == 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // once: every peer's mbarriers armed
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const float o0 = f_mul(f_add(oa[n][0], scr[(4 * n + 0) * 32]), dequant);
      const float o1 = f_mul(f_add(oa[n][1], scr[(4 * n + 1) * 32]), dequant);
      const float o2 = f_mul(f_add(oa[n][2], scr[(4 * n + 2) * 32]), dequant);
      const float o3 = f_mul(f_add(oa[n][3], scr[(4 * n + 3) * 32]), dequant);
      if (t_lo < M) st_async2(ra_lo + (8 * n + 2 * c4) * 4, o0, o1, rb_lo);
      if (t_hi < M) st_async2(ra_hi + (8 * n + 2 * c4) * 4, o2, o3, rb_hi);
    }
    if (c4 == 0) {
      if (t_lo < M) st_async2(ra_lo + 64 * 4, m_lo, L_lo, rb_lo);
      if (t_hi < M) st_async2(ra_hi + 64 * 4, m_hi, L_hi, rb_hi);
    }
  }
#else
  // mask (only tiles that straddle a row's range), softmax over the warp's 144 keys; the scale (> 0) is folded
  // into the exponent: p = 2^(s * qk_scale - m * qk_scale)
  float m_lo = NEG_INF, m_hi = NEG_INF;
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const int jt = kbase + 8 * n;
    const bool in_lo = jt >= jlo_lo && jt + 7 <= jhi_lo, in_hi = jt >= jlo_hi && jt + 7 <= jhi_hi;
    if (!(in_lo && in_hi)) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int j = jt + 2 * c4 + e;
        if ((unsigned)(j - jlo_lo) > (unsigned)(jhi_lo - jlo_lo)) sa[n][e] = NEG_INF;
        if ((unsigned)(j - jlo_hi) > (unsigned)(jhi_hi - jlo_hi)) sa[n][2 + e] = NEG_INF;
      }
    }
    m_lo = fmaxf(m_lo, fmaxf(sa[n][0], sa[n][1]));
    m_hi = fmaxf(m_hi, fmaxf(sa[n][2], sa[n][3]));
  }
  m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 1)); m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
  m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 1)); m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
  // ONE2's m is max(-1e30, max(s * scale)); here m is kept in raw units and scaled once
  const float ms_lo = fmaxf(m_lo * qk_scale, -1.0e30f), ms_hi = fmaxf(m_hi * qk_scale, -1.0e30f);
  // P = 2^(s * scale - m) in f16 straight from the MUFU (ex2.approx.f16x2: two per op); the row sums come from the
  // P.V MMA itself (a ones column), so they are the sums of exactly the P values that weigh V
  u32 pl[18], ph[18];
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const u32 xl = f16x2(fmaf(sa[n][0], qk_scale, -ms_lo), fmaf(sa[n][1], qk_scale, -ms_lo));
    const u32 xh = f16x2(fmaf(sa[n][2], qk_scale, -ms_hi), fmaf(sa[n][3], qk_scale, -ms_hi));
    pl[n] = (CL8_ABL == 3) ? xl : ex2h2(xl);
    ph[n] = (CL8_ABL == 3) ? xh : ex2h2(xh);
  }
  const float m_lo_out = ms_lo, m_hi_out = ms_hi;
  TSTAMPM(5);
  // ---------------- O = P V over the warp's keys, plus l = P . 1 in an extra n8 tile (column 64)
  float oa[8][4], la[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int n = 0; n < 8; ++n) oa[n][0] = oa[n][1] = oa[n][2] = oa[n][3] = 0.f;
  {
    const u32 sv = sm32(smem + SV_OFF);
    const u32 ones = (g == 0) ? 0x3C003C00u : 0u;  // B column 0 of the extra tile: two f16 1.0
#pragma unroll
    for (int kk = 0; kk < 9; ++kk) {
      if (CL8_ABL == 1 || CL8_ABL == 2) continue;
      const u32 a0 = pl[2 * kk], a1 = ph[2 * kk], a2 = pl[2 * kk + 1], a3 = ph[2 * kk + 1];
      const int vrow = kh * 144 + 16 * kk + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        u32 b0, b1, b2, b3;
        ldsm4t(sv + swz(vrow, 2 * q + (mi >> 1)), b0, b1, b2, b3);
        mma16816(oa[2 * q], a0, a1, a2, a3, b0, b1);
        mma16816(oa[2 * q + 1], a0, a1, a2, a3, b2, b3);
      }
      mma16816(la, a0, a1, a2, a3, ones, ones);
    }
  }
  // row sums live in column 64 (lanes with c4 == 0): give them to the whole quad
  const float l_lo = __shfl_sync(0xffffffffu, la[0], lane & ~3), l_hi = __shfl_sync(0xffffffffu, la[2], lane & ~3);
  TSTAMPM(6);
  // ---------------- combine the two key halves of each row block in the CTA (warp rb + 4 into warp rb)
  float* scr = reinterpret_cast<float*>(smem + SCR_OFF) + rb * 36 * 32 + lane;
  if (kh == 1) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
      for (int e = 0; e < 4; ++e) scr[(4 * n + e) * 32] = oa[n][e];
    }
    scr[32 * 32] = m_lo_out; scr[33 * 32] = m_hi_out; scr[34 * 32] = l_lo; scr[35 * 32] = l_hi;
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (kh == 0) {
    const float m1_lo = scr[32 * 32], m1_hi = scr[33 * 32], l1_lo = scr[34 * 32], l1_hi = scr[35 * 32];
    const float mlo = fmaxf(m_lo_out, m1_lo), mhi = fmaxf(m_hi_out, m1_hi);
    const float a_lo = f_ex2(m_lo_out - mlo), b_lo = f_ex2(m1_lo - mlo);
    const float a_hi = f_ex2(m_hi_out - mhi), b_hi = f_ex2(m1_hi - mhi);
    const float L_lo = l_lo * a_lo + l1_lo * b_lo, L_hi = l_hi * a_hi + l1_hi * b_hi;
    // push: row lo -> CTA t_lo, row hi -> CTA t_hi (only tokens < M: no CTA waits for the others)
    float* recv = reinterpret_cast<float*>(smem + (h ? RECV1_OFF : RECV_OFF));
    const u32 slot = sm32(recv + (rank * RM + g) * ROWF);
    const u32 bar = sm32(smem + BAR_OFF + 8 * h);
    const u32 ra_lo = mapa(slot, t_lo), ra_hi = mapa(slot, t_hi);
    const u32 rb_lo = mapa(bar, t_lo), rb_hi = mapa(bar, t_hi);
    const float dq_lo = dequant, dq_hi = dequant;
    if (h == 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // once: every peer's mbarriers armed
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const float o0 = (oa[n][0] * a_lo + scr[(4 * n + 0) * 32] * b_lo) * dq_lo;
      const float o1 = (oa[n][1] * a_lo + scr[(4 * n + 1) * 32] * b_lo) * dq_lo;
      const float o2 = (oa[n][2] * a_hi + scr[(4 * n + 2) * 32] * b_hi) * dq_hi;
      const float o3 = (oa[n][3] * a_hi + scr[(4 * n + 3) * 32] * b_hi) * dq_hi;
      if (t_lo < M) st_async2(ra_lo + (8 * n + 2 * c4) * 4, o0, o1, rb_lo);
      if (t_hi < M) st_async2(ra_hi + (8 * n + 2 * c4) * 4, o2, o3, rb_hi);
    }
    if (c4 == 0) {
      if (t_lo < M) st_async2(ra_lo + 64 * 4, mlo, L_lo, rb_lo);
      if (t_hi < M) st_async2(ra_hi + 64 * 4, mhi, L_hi, rb_hi);
    }
  }
#endif
  }  // ======== attention warps
  }  // ======== KV heads
  TSTAMP(7);
  // ---------------- merge token `rank` once its 8 partials (one per CTA) have landed: query head = warp
#pragma unroll
  for (int h = 0; h < HKV; ++h) {
  const float gv0 = h ? gvb0 : gva0, gv1 = h ? gvb1 : gva1;
  if (rank < M && warp < 8 && CL8_ABL != 6) {
    const u32 bar = sm32(smem + BAR_OFF + 8 * h);
    u32 done = 0;
    while (!done) {
      asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                   : "=r"(done) : "r"(bar) : "memory");
    }
    const float* recv = reinterpret_cast<const float*>(smem + (h ? RECV1_OFF : RECV_OFF));
    float ms[NPART], ls[NPART], mmax = NEG_INF;
#pragma unroll
    for (int s = 0; s < NPART; ++s) {
      const float2 ml = *reinterpret_cast<const float2*>(recv + (s * RM + warp) * ROWF + 64);
      ms[s] = ml.x; ls[s] = ml.y;
      mmax = fmaxf(mmax, ms[s]);
    }
    float den = 0.f, n0 = 0.f, n1 = 0.f;
#pragma unroll
    for (int s = 0; s < NPART; ++s) {
#ifdef CL8_EXACT
      const float w = ls[s] > 0.f ? t_ex2(f_sub(ms[s], mmax)) : 0.f;  // the replaced merge's exp2(m - m_max)
      den = f_add(den, f_mul(w, ls[s]));
#else
      const float w = ls[s] > 0.f ? f_ex2(ms[s] - mmax) : 0.f;
      den += w * ls[s];
#endif
      const float2 o = *reinterpret_cast<const float2*>(recv + (s * RM + warp) * ROWF + 2 * lane);
#ifdef CL8_EXACT
      n0 = f_add(n0, f_mul(o.x, w)); n1 = f_add(n1, f_mul(o.y, w));
#else
      n0 += o.x * w; n1 += o.y * w;
#endif
    }
#ifdef CL8_EXACT
    const float a0 = bf16r(t_div(n0, den)), a1 = bf16r(t_div(n1, den));
#else
    const float a0 = bf16r(n0 / den), a1 = bf16r(n1 / den);
#endif
    float sq = a0 * a0 + a1 * a1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float inv = f_rsqrt(sq * 0.015625f + gate_eps);
    const float r0 = bf16r(a0 * inv) * bf16r(1.f / (1.f + __expf(-gv0)));
    const float r1 = bf16r(a1 * inv) * bf16r(1.f / (1.f + __expf(-gv1)));
    *reinterpret_cast<u32*>(out + (long long)(req * M + rank) * out_stride + (h * GQ + warp) * D + 2 * lane) =
        (u32)f2bf(r0) | ((u32)f2bf(r1) << 16);
  }
  }  // ======== merges, one per KV head
  TSTAMP(8);
}
"""
_CL8W_SRC = _CL8_SRC.split('extern "C" __global__')[0] + _CL8W_KERNEL
_CL8_TEP8_WIDE_MIN_REQUESTS = 0
#: ``cl8_tep8_fast`` (``configure``; the ``swa_one_cluster_block`` lever's TEP8_FAST): the TEP8 one-CTA CL8 steps
#: launch ``swa_cl8f``, swa_cl8's exact arithmetic restructured (BITWISE to swa_cl8: out and the appended cache bytes;
#: a shorter chain than swa_cl8 at 2..9 requests). Its source is
#: swa_cl8's helpers plus ``_CL8F_HELPERS`` and ``_CL8F_KERNEL`` (``-DRS``, ``-DEARLYDEP``; keyed).
_CL8_TEP8_FAST = False
#: ``cl8_tep8_row_split_max_requests``: up to this many requests swa_cl8f runs RS 2 (grid 8 x 2 HKV x requests: two
#: clusters per (request, KV head), four tokens each); one wave holds 22 clusters, so at most CL8_TEP8_ROW_SPLIT_LIMIT.
_CL8_TEP8_ROW_SPLIT_MAX_REQUESTS = 0
CL8_TEP8_ROW_SPLIT_LIMIT = 5
#: ``cl8_tep8_early_dependents``: swa_cl8f releases its PDL dependents at entry (-DEARLYDEP=1).
_CL8_TEP8_EARLY_DEPENDENTS = False
#: ``cl8_tep8_fast_one_request``: TEP8 one-request steps launch swa_cl8f at RS CL8_TEP8_ONE_REQUEST_RS (order-only vs the
#: split / combine kernels they replace, whose launches it removes).
_CL8_TEP8_FAST_ONE_REQUEST = False
CL8_TEP8_ONE_REQUEST_RS = 2
#: ``cl8_tep8_fast_max_requests``: swa_cl8f only up to this many requests (0: no limit); e.g. 6 keeps the 72-row (9-request)
#: neighbour regime on swa_cl8 (at bs9 swa_cl8f measured +0.06 / +0.11 ms/step).
_CL8_TEP8_FAST_MAX_REQUESTS = 0
#: ``cl8_tep8_fast_poststage``: swa_cl8f stages the cached K/V after griddepcontrol.wait (-DPOSTSTAGE=1; keyed). In-server
#: profile: the pre-wait staging overruns the 2.7-2.8 us QKV window and delays o_proj's release by 0.6-0.8 us.
_CL8_TEP8_FAST_POSTSTAGE = False
#: ``cl8_tep8_fast_two_cta``: the two-CTA steps launch ``_CL8F2_SRC`` (swa_cl8f for two CTAs per SM, "f2") instead of the
#: two-CTA swa_cl8. f2 = the swa_cl8f source at RS 1 with FP8 K in SMEM (KF16 0, QE4 0: the served two-CTA layout),
#: POSTSTAGE 0 (no K/V held in registers across the wait), ``__launch_bounds__(NT, 2)`` (96 registers + an 88 B spill)
#: and its partial staging (17,408 B) on the K region, which is dead after QK and P.V (the staging follows the key-half
#: combine), so its layout ends at 99,712 B like the two-CTA swa_cl8's and it launches with ``_CL8_TWO_CTA_SMEM``.
#: The same bits as the two-CTA swa_cl8 (R 12 / 14 / 16, out + pool); faster per call at 12 / 14 / 16 requests.
_CL8_TEP8_FAST_TWO_CTA = False
#: Debug, eager only (``MUSESPARK_OPEN_SWA_F2_SHADOW=1``, default off): every f2 launch outside a capture is followed by the
#: two-CTA swa_cl8 on the same arguments (it rewrites the step's K/V with the same bytes); the outputs and the step rows'
#: cache bytes are compared bitwise and counted per request count, logged every ``_F2_SHADOW_EVERY`` calls and at the first
#: mismatch. Nothing the step consumes changes (f2's output is returned).
_F2_SHADOW = __import__("os").environ.get("MUSESPARK_OPEN_SWA_F2_SHADOW", "") == "1"
_F2_SHADOW_EVERY = 200
_F2_SHADOW_STATS = {}
#: ``MUSESPARK_OPEN_SM107_TEP8_SWA_KF_T5`` (default off): ``bddf`` sends every TEP8 CL8 step of at
#: most ``_KF_T5_MAX_REQUESTS`` requests that the kernel fits (``swa_t5_kernel.ineligible``: 8 rows per request, the raw
#: non-permuted projection at row stride 2304 and its gate view, RoPE, int32 positions) to the fused SWA kernel
#: swa_t5 (ops/attention/swa_t5_kernel.py; grid (4, 2, requests), 4-CTA clusters, one CTA per SM). ORDER-ONLY vs
#: swa_cl8f / f2 (the same rounding points; the MMA accumulation order and the merge association
#: differ); the appended K/V bytes are BITWISE. Band: ``_KF_T5_MIN_REQUESTS``..``_KF_T5_MAX_REQUESTS`` requests (the floor is
#: ``MUSESPARK_OPEN_SM107_TEP8_SWA_KF_T5__MIN_REQUESTS``, default 12 = the f2 two-CTA band; 2..16, anything else
#: raises). Every other step (below the floor; above 16 requests: the fused gate's 128-row cap) keeps the paths below, unchanged.
#: Unset / "" / "0" / "off": nothing changes.
_KF_T5 = __import__("os").environ.get("MUSESPARK_OPEN_SM107_TEP8_SWA_KF_T5", "").strip().lower()
if _KF_T5 in ("0", "off"):
    _KF_T5 = ""
if _KF_T5 not in ("", "bddf"):
    raise ValueError(
        f"MUSESPARK_OPEN_SM107_TEP8_SWA_KF_T5 is unset, 0, off or bddf, got {_KF_T5!r}"
    )
_KF_T5_MAX_REQUESTS = 16
_KF_T5_MIN_RAW = (
    __import__("os").environ.get("MUSESPARK_OPEN_SM107_TEP8_SWA_KF_T5__MIN_REQUESTS", "").strip()
)
if not _KF_T5_MIN_RAW:
    _KF_T5_MIN_REQUESTS = 12
elif _KF_T5_MIN_RAW.isdigit() and 2 <= int(_KF_T5_MIN_RAW) <= _KF_T5_MAX_REQUESTS:
    _KF_T5_MIN_REQUESTS = int(_KF_T5_MIN_RAW)
else:
    raise ValueError(
        "MUSESPARK_OPEN_SM107_TEP8_SWA_KF_T5__MIN_REQUESTS is unset (12) or an integer 2..16, got "
        + repr(_KF_T5_MIN_RAW)
    )
#: ``MUSESPARK_OPEN_SM107_TEP8_SWA_KF_T5_O2__BDDF_MAX_REQUESTS`` (0 / unset = off; 17..23, with
#: ``_KF_T5`` bddf): the O2-band TEP8 steps of up to that many requests launch swa_t5 bddf instead of O2 HKV 2 (one wave to 23
#: requests; BITWISE vs O2 at 17..23).
_KF_T5_O2_BDDF_MAX = int(
    __import__("os").environ.get("MUSESPARK_OPEN_SM107_TEP8_SWA_KF_T5_O2__BDDF_MAX_REQUESTS", "")
    or 0
)
if _KF_T5_O2_BDDF_MAX and not 17 <= _KF_T5_O2_BDDF_MAX <= 23:
    raise ValueError(
        f"MUSESPARK_OPEN_SM107_TEP8_SWA_KF_T5_O2__BDDF_MAX_REQUESTS is 0 or 17..23, got {_KF_T5_O2_BDDF_MAX}"
    )
#: The request counts swa_t5 has launched in this process (its once-per-count log), and the fallback reasons logged.
_KF_T5_LOGGED = set()
_KF_T5_WARNED = set()


def _kf_t5_try(
    qkv,
    kv_pool,
    block_tables,
    seq_lens,
    kv_scale_orig_quant,
    cos_sin,
    positions,
    prep_eps,
    q_scale,
    gate,
    gate_eps,
    qkv_permuted,
    enable_pdl,
    rope,
    pos64,
    reqs,
    rows,
    num_q_heads,
    num_kv_heads,
):
    """swa_t5 on a TEP8 CL8 step (``_KF_T5``): its output, or None for the served paths (each reason logged once)."""
    from . import swa_t5_kernel as _t5

    if reqs > _KF_T5_MAX_REQUESTS:
        why = f"more than {_KF_T5_MAX_REQUESTS} requests"
    else:
        why = _t5.ineligible(qkv, gate, rows, rope, pos64, qkv_permuted, num_q_heads, num_kv_heads)
    fn = None
    if why is None:
        fn = _t5.t5_function(qkv.device)
        if fn is None:
            why = "first call inside a CUDA-graph capture (swa_t5 compiles on an eager call)"
    if why is not None:
        if why not in _KF_T5_WARNED:
            _KF_T5_WARNED.add(why)
            _cl8_log(
                f"[musespark_open] swa_block t5: a TEP8 CL8 step of {reqs} requests keeps the served path ({why})",
                warning=True,
            )
        return None
    out = torch.empty(
        (qkv.shape[0], num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device
    )
    _t5.launch(
        fn,
        qkv,
        kv_pool,
        block_tables,
        seq_lens,
        kv_scale_orig_quant,
        cos_sin,
        positions,
        prep_eps,
        q_scale,
        gate,
        gate_eps,
        out,
        enable_pdl,
    )
    if reqs not in _KF_T5_LOGGED:
        _KF_T5_LOGGED.add(reqs)
        _cl8_log(
            f"[musespark_open] swa_block t5 (TEP8): decode steps of {reqs} requests run swa_t5 {_KF_T5} "
            f"(band {_KF_T5_MIN_REQUESTS}-{_KF_T5_MAX_REQUESTS} requests; grid 4 x 2 x {reqs}, cluster 4, 640 threads)"
        )
    return out


_CL8F_HELPERS = r"""
// ======== swa_cl8f (cl8_tep8_fast): swa_cl8's exact arithmetic, restructured (every change BITWISE: the same ops on the
// same operands, only which CTA / warp / thread runs them):
//  - the window's cached K/V tiles are loaded before griddepcontrol.wait and staged to SMEM (V as BF16) after it, behind
//    the q load (POSTSTAGE; 0 stages them before the wait);
//  - each CTA preps one token's q rows (8 lanes per row, prep16's op tree; fp32 add commutes) and multicasts the E4M3
//    rows to the cluster (st.async + a Q mbarrier) instead of every CTA prepping all 64 rows;
//  - the step's new K rows on warps 8-9 and V rows on two idle warps, 8 lanes per token;
//  - the two key halves split the combine (4 column tiles each), stage the partials per destination CTA in SMEM and
//    send them with one cp.async.bulk per destination (complete_tx on the peer's mbarrier);
//  - the gate sigmoid is computed before the partials' wait;
//  - QK runs the compiler's emulation of mma.m16n8k32.e4m3 exactly (its SASS: T = HMMA.16816(low halves, 0); T =
//    HMMA.16816(high halves, T); D = C + T), on F16 operands laid out as its F2FP UNPACK_B produces them (K converted
//    before the wait; E4M3 -> F16 is exact for every E4M3 value), and the window mask is the QK accumulators' initial value.
// RS (cl8_tep8_row_split_max_requests): 2 = two clusters per (request, KV head), 4 tokens each (grid 8 x 2 HKV x R):
// the same 288-key partitions and per-warp work, 4 attention warps per CTA, half the partial bytes; one wave to 5
// requests. EARLYDEP (cl8_tep8_early_dependents): launch_dependents at entry instead of after the dependency wait.
#ifndef RS
#define RS 1
#endif
#ifndef EARLYDEP
#define EARLYDEP 0
#endif
#ifndef KF16
#define KF16 1  // QK operands as F16 in the e4m3 mma.sync emulation's exact register layout: the same HMMAs, run natively
#endif
#ifndef QE4
#define QE4 1   // Q stays E4M3 in SMEM / the multicast; unpacked to those F16 registers after ldmatrix
#endif
#ifndef MASKINIT
#define MASKINIT 1  // the window mask as the QK accumulators' initial value (-inf / 0), computed before the wait
#endif
#ifndef POSTSTAGE
#define POSTSTAGE 0  // cached K/V stay in registers across the wait; staged to SMEM after the q load issue (served-style)
#endif
#define TPC (8 / RS)       // tokens per cluster
#define QROWS (64 / RS)    // q rows per CTA
#define NRB (4 / RS)       // 16-row blocks per CTA
#define NAW (2 * NRB)      // attention warps: row block x key half
#define MH (8 / RS)        // heads of one token this CTA merges
#define QPW (RS == 1 ? 0 : NAW)   // first Q-prep warp (MH / 4 of them)
#define VW0 (RS == 1 ? 2 : 6)     // the two V-append warps (K: warps 8-9)
#define QBAR_OFF (BAR_OFF + 16)
#define RECV_BYTES_F (S * MH * ROWF * 4)  // 8 senders x MH rows x ROWF (64 O + m + l + pad)
#undef TSTAMP
#undef TSTAMPM
#ifdef CL8_INSTR
#define TSTAMP(k) do { __syncthreads(); if (tid == 0) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); \
    tbuf[(blockIdx.x + 8 * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 + (k)] = t_; } } while (0)
#define TSTAMPM(k) do { asm volatile("bar.sync 1, %0;" :: "r"(NAW * 32) : "memory"); if (tid == 0) { u64 t_; \
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); tbuf[(blockIdx.x + 8 * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 + (k)] = t_; } } while (0)
#else
#define TSTAMP(k) do {} while (0)
#define TSTAMPM(k) do {} while (0)
#endif
__device__ __forceinline__ void prep8(const float* x, float* y, float eps, float scale, const float* cs_row, int qt,
                                      int j, int rope) {
  float s = f_add(f_mul(x[0], x[0]), f_mul(x[1], x[1]));
#pragma unroll
  for (int e = 2; e < 8; ++e) s = f_add(s, f_mul(x[e], x[e]));   // prep16's sl[j]
  float u = f_add(s, __shfl_xor_sync(0xffffffffu, s, 1));         // sl[0] + sl[1]
  float v = f_add(u, __shfl_xor_sync(0xffffffffu, u, 2));         // quarters qt ^ 1
  float total = f_add(v, __shfl_xor_sync(0xffffffffu, v, 4));     // quarters qt ^ 2
  float inv = f_rsqrt(f_add(f_mul(total, 0.015625f), eps));
#pragma unroll
  for (int i = 0; i < 8; ++i) y[i] = bf16r(f_mul(bf16r(f_mul(x[i], inv)), scale));
  if (rope) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float c = cs_row[qt * 8 + 4 * j + p], sn = cs_row[32 + qt * 8 + 4 * j + p];
      const float e = y[2 * p], od = y[2 * p + 1];
      y[2 * p] = bf16r(f_fma_ftz(e, c, f_mul_ftz(-od, sn)));
      y[2 * p + 1] = bf16r(f_fma_ftz(od, c, f_mul_ftz(e, sn)));
    }
  }
}
__device__ __forceinline__ void st_async_u2(u32 addr, u32 a, u32 b, u32 rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];" :: "r"(addr), "r"(a), "r"(b), "r"(rbar) : "memory");
}

"""
_CL8F_KERNEL = r"""
#if KF16
// K [288][64 f16 permuted] and Q [64][64 f16 permuted]: 128-B rows (swz); per 32-dim chunk kk: slots 0-15 = dims with
// (d mod 4) in {0,1}, slots 16-31 = (d mod 4) in {2,3}, each in (d / 4, d mod 2) order
#undef SV_OFF
#undef SQ_OFF
#undef RECV_OFF
#define SV_OFF (KEYS * 128)
#define SQ_OFF (SV_OFF + KEYS * 128)
#define RECV_OFF (SQ_OFF + 64 * (QE4 ? 64 : 128))
#endif
#define STG_OFF (CL8_MX_OFF + 2048)  // partial staging: [8 destination CTAs][MH rows][ROWF] floats
__device__ __forceinline__ void mbar_wait0(u32 bar) {
  u32 done = 0;
  while (!done) {
    asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                 : "=r"(done) : "r"(bar) : "memory");
  }
}
extern "C" __global__ void __launch_bounds__(NT, 1)
swa_cl8f(const u16* qkv, long long qkv_stride, u8* __restrict__ pool, const int* __restrict__ bt,
        long long bt_req_stride, long long bt_kv_stride, const int* __restrict__ seq_lens,
        const float* __restrict__ kv_scale, const float* __restrict__ cos_sin, const pos_t* __restrict__ positions,
        float prep_eps, float q_scale, float sm_scale_log2, u16* __restrict__ out, long long out_stride,
        const u16* gate, long long gate_tok_stride, long long gate_head_stride, float gate_eps,
        int M, int q_stride, int k_col0, int v_col0, int rope, int pdl, u64* tbuf) {
  extern __shared__ __align__(128) u8 smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = blockIdx.x, h = blockIdx.y / RS, req = blockIdx.z;
  const int T0 = (blockIdx.y % RS) * TPC;                 // this cluster's tokens: T0 .. T0 + TPC - 1
  const int ntok = max(0, min(M - T0, TPC));              // of them < M
  const int mt = T0 + rank / RS, mh0 = (rank % RS) * MH;  // this CTA merges token mt, heads mh0 .. mh0 + MH - 1
  // EARLYDEP: release the successor (o_proj) at entry, so its pre-wait weight streaming overlaps our predecessor too;
  // its griddepcontrol.wait still waits for this whole grid (and its memory) to complete
  if (EARLYDEP && pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  TSTAMP(0);

  // ---------------- before the dependency wait: graph inputs and older cache bytes only
  const int L = LDP(seq_lens + req);
  const int past = L - M;
  int lo = past - (WINDOW - 1);
  if (lo < 0) lo = 0;
  const int first_page = (lo >> 5) + rank * PAGES;
  const int key0 = first_page * PG;
  const float scale = LDP(kv_scale);
  const float sb = bf16r(scale);
  const float dequant = t_div(1.0f, scale);  // the replaced path's 1.0 / scale
  const float qk_scale = f_mul(f_mul(sm_scale_log2, dequant), dequant);
  int* wpid = reinterpret_cast<int*>(smem + WID_OFF);
  float* cs = reinterpret_cast<float*>(smem + CS_OFF);
  const int* btr = bt + (long long)req * bt_req_stride;
  if (tid == 0) {
    const u32 bar = sm32(smem + BAR_OFF);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(RECV_BYTES_F) : "memory");
    const u32 qbar = sm32(smem + QBAR_OFF);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(qbar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(qbar), "r"(ntok * (KF16 && !QE4 ? 1024 : 512)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  // warps 0-7: the window's cached K/V (keys < past) straight to SMEM (V as BF16); keys >= L and missing pages zero;
  // keys in [past, L) are the step's own (written after the wait)
  uint4 rb[9];
  if (tid < NTM) {
    int pids[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int pl = 2 * i + (tid >> 7), kv = pl / PAGES, p = pl % PAGES, page = first_page + p;
      pids[i] = (page * PG < past) ? LDP(btr + kv * bt_kv_stride + page) : -1;
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * NTM + tid, pl = c >> 7, w = c & 127, p = pl % PAGES;
      const int key = (first_page + p) * PG + (w >> 2);
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (pids[i] >= 0 && key < past)
        v = LDP(reinterpret_cast<const uint4*>(pool + ((long long)pids[i] * HKV + h) * (PG * D) + w * 16));
      rb[i] = v;
    }
#if !POSTSTAGE
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * NTM + tid, pl = c >> 7, w = c & 127, kv = pl / PAGES, p = pl % PAGES;
      const int krow = p * PG + (w >> 2), part = w & 3;
      const int key = key0 + krow;
      if (key >= past && key < L) continue;
      const uint4 v = rb[i];
      if (kv == 0) {
#if KF16
        const int kk = part >> 1, b = part & 1;
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz(krow, 4 * kk + b)) =
            make_uint4(e4m3x2_f16x2(v.x), e4m3x2_f16x2(v.y), e4m3x2_f16x2(v.z), e4m3x2_f16x2(v.w));
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz(krow, 4 * kk + 2 + b)) =
            make_uint4(e4m3x2_f16x2(v.x >> 16), e4m3x2_f16x2(v.y >> 16), e4m3x2_f16x2(v.z >> 16), e4m3x2_f16x2(v.w >> 16));
#else
        *reinterpret_cast<uint4*>(smem + SK_OFF + swz8(krow, part)) = v;
#endif
      } else {
        uint4 a, b;
        a.x = e4m3x2_bf16x2(v.x); a.y = e4m3x2_bf16x2(v.x >> 16); a.z = e4m3x2_bf16x2(v.y); a.w = e4m3x2_bf16x2(v.y >> 16);
        b.x = e4m3x2_bf16x2(v.z); b.y = e4m3x2_bf16x2(v.z >> 16); b.z = e4m3x2_bf16x2(v.w); b.w = e4m3x2_bf16x2(v.w >> 16);
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part)) = a;
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part + 1)) = b;
      }
    }
#endif
    {  // Q rows of tokens >= M are zero (the served prep writes e4m3(0) there)
      const int row = tid >> 2, qt = tid & 3;
#if KF16 && !QE4
      if (row < QROWS && T0 + (row >> 3) >= M) {
        *reinterpret_cast<uint4*>(smem + SQ_OFF + swz(row, 2 * qt)) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(smem + SQ_OFF + swz(row, 2 * qt + 1)) = make_uint4(0u, 0u, 0u, 0u);
      }
#else
      if (row < QROWS && T0 + (row >> 3) >= M) *reinterpret_cast<uint4*>(smem + SQ_OFF + swz8(row, qt)) = make_uint4(0u, 0u, 0u, 0u);
#endif
    }
  } else {
    // warps 8-9: the new rows' page ids and the step's RoPE rows
    const int u = tid - NTM;
    if (u < 16) {
      const int t = u >> 1, kv = u & 1, pos = past + t, page = pos >> 5;
      int pid = -1;
      if (t < M && page >= first_page && page < first_page + PAGES) pid = LDP(btr + kv * bt_kv_stride + page);
      wpid[2 * t + kv] = pid;
    }
    if (rope) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int i = k * 64 + u, t = i >> 6, c = i & 63;
        float v = 0.f;
        if (t < M) v = LDP(cos_sin + (long long)LDP(positions + req * M + t) * 64 + c);
        cs[i] = v;
      }
    }
  }
#if MASKINIT
  // the attention warps' QK accumulators start at -inf for keys outside the row's range (the mask), else 0
  float sa[18][4];
  if (warp < NAW) {
    const int rb = warp % NRB, kh = warp / NRB, c4 = lane & 3;
    const int t_lo = T0 + 2 * rb, t_hi = t_lo + 1;
    const int qp_lo = past + t_lo, qp_hi = past + t_hi;
    const int jlo_lo = max(lo, qp_lo - WINDOW + 1), jhi_lo = t_lo < M ? qp_lo : -1;
    const int jlo_hi = max(lo, qp_hi - WINDOW + 1), jhi_hi = t_hi < M ? qp_hi : -1;
    const int kbase = key0 + kh * 144;
#pragma unroll
    for (int n = 0; n < 18; ++n) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int j = kbase + 8 * n + 2 * c4 + e;
        sa[n][e] = ((unsigned)(j - jlo_lo) > (unsigned)(jhi_lo - jlo_lo)) ? NEG_INF : 0.f;
        sa[n][2 + e] = ((unsigned)(j - jlo_hi) > (unsigned)(jhi_hi - jlo_hi)) ? NEG_INF : 0.f;
      }
    }
  }
#endif
  TSTAMP(1);
  // ---------------- the dependency wait: the QKV projection (q, k, v and the gate) from here on
  if (pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (!EARLYDEP) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every peer's mbarriers are armed
  __syncthreads();  // wpid / RoPE rows
  TSTAMP(2);
  // gate of the (token, head) rows this CTA merges: warp = head - mh0, two columns per lane
  float gv0 = 0.f, gv1 = 0.f;
  if (mt < M && warp < MH) {
    const u32 g2 = *reinterpret_cast<const u32*>(gate + (long long)(req * M + mt) * gate_tok_stride +
                                                 (long long)(h * GQ + mh0 + warp) * gate_head_stride + 2 * lane);
    gv0 = bf2f(g2); gv1 = bf2f(g2 >> 16);
  }
  // q rows of (token mt, heads mh0..): 8 lanes per row (8 dims each), prep16's op tree (prep8), multicast as E4M3 to
  // the cluster's 8 CTAs (st.async + Q mbarrier) at local row (mt - T0) * 8 + head
  const bool qwarp = warp >= QPW && warp < QPW + (MH >= 4 ? MH / 4 : 1) && mt < M;
#if POSTSTAGE
  uint4 qv = make_uint4(0u, 0u, 0u, 0u);
  if (qwarp) {
    const int u = tid - QPW * 32, r = min(u >> 3, MH - 1), qt = (u >> 1) & 3, j = u & 1, qh = h * GQ + mh0 + r;
    qv = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + mt) * qkv_stride + (long long)qh * q_stride + qt * 16 + 8 * j);
  }
  if (tid < NTM) {
#pragma unroll
      for (int i = 0; i < 9; ++i) {
        const int c = i * NTM + tid, pl = c >> 7, w = c & 127, kv = pl / PAGES, p = pl % PAGES;
        const int krow = p * PG + (w >> 2), part = w & 3;
        const int key = key0 + krow;
        if (key >= past && key < L) continue;
        const uint4 v = rb[i];
        if (kv == 0) {
  #if KF16
          const int kk = part >> 1, b = part & 1;
          *reinterpret_cast<uint4*>(smem + SK_OFF + swz(krow, 4 * kk + b)) =
              make_uint4(e4m3x2_f16x2(v.x), e4m3x2_f16x2(v.y), e4m3x2_f16x2(v.z), e4m3x2_f16x2(v.w));
          *reinterpret_cast<uint4*>(smem + SK_OFF + swz(krow, 4 * kk + 2 + b)) =
              make_uint4(e4m3x2_f16x2(v.x >> 16), e4m3x2_f16x2(v.y >> 16), e4m3x2_f16x2(v.z >> 16), e4m3x2_f16x2(v.w >> 16));
  #else
          *reinterpret_cast<uint4*>(smem + SK_OFF + swz8(krow, part)) = v;
  #endif
        } else {
          uint4 a, b;
          a.x = e4m3x2_bf16x2(v.x); a.y = e4m3x2_bf16x2(v.x >> 16); a.z = e4m3x2_bf16x2(v.y); a.w = e4m3x2_bf16x2(v.y >> 16);
          b.x = e4m3x2_bf16x2(v.z); b.y = e4m3x2_bf16x2(v.z >> 16); b.z = e4m3x2_bf16x2(v.w); b.w = e4m3x2_bf16x2(v.w >> 16);
          *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part)) = a;
          *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part + 1)) = b;
        }
      }
  }
#endif
  if (qwarp) {
    const int u = tid - QPW * 32, r = min(u >> 3, MH - 1), qt = (u >> 1) & 3, j = u & 1, head = mh0 + r, qh = h * GQ + head;
    float x[8], y[8];
    {
#if POSTSTAGE
      const uint4 v = qv;
      (void)qh;
#else
      const uint4 v = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + mt) * qkv_stride + (long long)qh * q_stride + qt * 16 + 8 * j);
#endif
      x[0] = bf2f(v.x); x[1] = bf2f(v.x >> 16); x[2] = bf2f(v.y); x[3] = bf2f(v.y >> 16);
      x[4] = bf2f(v.z); x[5] = bf2f(v.z >> 16); x[6] = bf2f(v.w); x[7] = bf2f(v.w >> 16);
    }
    prep8(x, y, prep_eps, q_scale, cs + mt * 64, qt, j, rope);
    u32 q8[2];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float a = bf16r(f_mul(y[2 * p], sb)), b = bf16r(f_mul(y[2 * p + 1], sb));
      const u32 e = e4m3x2(a, b);
      if (p & 1) q8[p >> 1] |= e << 16; else q8[p >> 1] = e;
    }
    const u32 qbar = sm32(smem + QBAR_OFF);
#if KF16 && !QE4
    const int qrow = (mt - T0) * 8 + head, kk = qt >> 1, b = qt & 1;
    const u32 dlo = sm32(smem + SQ_OFF + swz(qrow, 4 * kk + b) + 8 * j);
    const u32 dhi = sm32(smem + SQ_OFF + swz(qrow, 4 * kk + 2 + b) + 8 * j);
    const u32 l0 = e4m3x2_f16x2(q8[0]), l1 = e4m3x2_f16x2(q8[1]), h0 = e4m3x2_f16x2(q8[0] >> 16), h1 = e4m3x2_f16x2(q8[1] >> 16);
    if (u < MH * 8) {
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        st_async_u2(mapa(dlo, c), l0, l1, mapa(qbar, c));
        st_async_u2(mapa(dhi, c), h0, h1, mapa(qbar, c));
      }
    }
#else
    const u32 dst = sm32(smem + SQ_OFF + swz8((mt - T0) * 8 + head, qt) + 8 * j);
    if (u < MH * 8) {
#pragma unroll
      for (int c = 0; c < 8; ++c) st_async_u2(mapa(dst, c), q8[0], q8[1], mapa(qbar, c));
    }
#endif
  }
  // the step's keys (warps 8-9) and values (warps VW0, VW0 + 1) on this CTA's pages, 8 lanes per token (8 dims); only
  // the first row-split cluster writes them to the pool (every cluster to its SMEM)
  if ((warp >= 8 || warp == VW0 || warp == VW0 + 1) && (wpid[0] >= 0 || wpid[2 * (M - 1)] >= 0)) {
    const int kvsel = warp < 8, t = ((warp & 1) << 2) + (lane >> 3), qt = (lane >> 1) & 3, j = lane & 1;
    const int pid = (t < M) ? wpid[2 * t + kvsel] : -1;
    float x[8], y[8];
    if (pid >= 0) {
      const uint4 v = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + t) * qkv_stride + (kvsel ? v_col0 : k_col0) + h * D + qt * 16 + 8 * j);
      x[0] = bf2f(v.x); x[1] = bf2f(v.x >> 16); x[2] = bf2f(v.y); x[3] = bf2f(v.y >> 16);
      x[4] = bf2f(v.z); x[5] = bf2f(v.z >> 16); x[6] = bf2f(v.w); x[7] = bf2f(v.w >> 16);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] = 0.f;
    }
    if (!kvsel) prep8(x, y, prep_eps, 1.0f, cs + (t < M ? t : 0) * 64, qt, j, rope);  // keys (warp-uniform branch)
    if (pid >= 0) {
      u32 e8[2], w[4];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float a = bf16r(f_mul(kvsel ? x[2 * p] : y[2 * p], sb));
        const float b = bf16r(f_mul(kvsel ? x[2 * p + 1] : y[2 * p + 1], sb));
        const u32 e = e4m3x2(a, b);
        if (p & 1) e8[p >> 1] |= e << 16; else e8[p >> 1] = e;
        w[p] = e4m3x2_bf16x2(e);
      }
      const int pos = past + t;
      if (T0 == 0) {
        u8* dst = pool + ((long long)pid * HKV + h) * (PG * D) + (pos & 31) * D + qt * 16 + 8 * j;
        *reinterpret_cast<uint2*>(dst) = make_uint2(e8[0], e8[1]);
      }
      const int row = pos - key0;
      if (kvsel == 0) {
#if KF16
        const int kk = qt >> 1, b = qt & 1;
        *reinterpret_cast<uint2*>(smem + SK_OFF + swz(row, 4 * kk + b) + 8 * j) = make_uint2(e4m3x2_f16x2(e8[0]), e4m3x2_f16x2(e8[1]));
        *reinterpret_cast<uint2*>(smem + SK_OFF + swz(row, 4 * kk + 2 + b) + 8 * j) =
            make_uint2(e4m3x2_f16x2(e8[0] >> 16), e4m3x2_f16x2(e8[1] >> 16));
#else
        *reinterpret_cast<uint2*>(smem + SK_OFF + swz8(row, qt) + 8 * j) = make_uint2(e8[0], e8[1]);
#endif
      } else {
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(row, 2 * qt + j)) = make_uint4(w[0], w[1], w[2], w[3]);
      }
    }
  }
  __syncthreads();
  if (ntok > 0) mbar_wait0(sm32(smem + QBAR_OFF));
  TSTAMP(3);

  if (warp < NAW) {  // ======== attention warps
  // ---------------- S = Q K^T: warp = row block rb (local rows 16rb.., tokens T0 + 2rb, +1) x key half kh (144 keys)
  const int rb = warp % NRB, kh = warp / NRB;
  const int g = lane >> 2, c4 = lane & 3, mi = lane >> 3, rin = lane & 7;  // codespell:ignore
#if KF16 && QE4
  u32 qa[2][2][4];  // [kk][low / high 16 bits of the E4M3 words][fragment], unpacked from the E4M3 tile
  {
    const u32 sq = sm32(smem + SQ_OFF);
    const int row = rb * 16 + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      u32 w[4];
      ldsm4(sq + swz8(row, 2 * kk + (mi >> 1)), w[0], w[1], w[2], w[3]);
#pragma unroll
      for (int f = 0; f < 4; ++f) { qa[kk][0][f] = e4m3x2_f16x2(w[f]); qa[kk][1][f] = e4m3x2_f16x2(w[f] >> 16); }
    }
  }
#elif KF16
  u32 qa[2][2][4];  // [kk][low / high 16 bits of the E4M3 words][fragment]
  {
    const u32 sq = sm32(smem + SQ_OFF);
    const int row = rb * 16 + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh)
        ldsm4(sq + swz(row, 4 * kk + 2 * hh + (mi >> 1)), qa[kk][hh][0], qa[kk][hh][1], qa[kk][hh][2], qa[kk][hh][3]);
  }
#else
  u32 qa[2][4];
  {
    const u32 sq = sm32(smem + SQ_OFF);
    const int row = rb * 16 + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) ldsm4(sq + swz8(row, 2 * kk + (mi >> 1)), qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3]);
  }
#endif
  const int t_lo = T0 + 2 * rb, t_hi = t_lo + 1;
  const int qp_lo = past + t_lo, qp_hi = past + t_hi;
  const int jlo_lo = max(lo, qp_lo - WINDOW + 1), jhi_lo = t_lo < M ? qp_lo : -1;
  const int jlo_hi = max(lo, qp_hi - WINDOW + 1), jhi_hi = t_hi < M ? qp_hi : -1;
  const int kbase = key0 + kh * 144;
#if !MASKINIT
  float sa[18][4];
#pragma unroll
  for (int n = 0; n < 18; ++n) sa[n][0] = sa[n][1] = sa[n][2] = sa[n][3] = 0.f;
#endif
  {
    const u32 sk = sm32(smem + SK_OFF);
#if KF16
    // per k32 chunk, the compiler's emulation of mma.m16n8k32.e4m3 exactly (its SASS): T = HMMA.16816(low 16 bits of the
    // E4M3 words, C = 0); T = HMMA.16816(high 16 bits, C = T); D = C + T (FADD)
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int n = 0; n < 18; n += 2) {
        const int krow = kh * 144 + 8 * (n + (mi >> 1)) + rin;  // codespell:ignore
        u32 l0, l1, l2, l3, h0, h1, h2, h3;
        ldsm4(sk + swz(krow, 4 * kk + (mi & 1)), l0, l1, l2, l3);
        ldsm4(sk + swz(krow, 4 * kk + 2 + (mi & 1)), h0, h1, h2, h3);
        float t0[4] = {0.f, 0.f, 0.f, 0.f}, t1[4] = {0.f, 0.f, 0.f, 0.f};
        mma16816(t0, qa[kk][0][0], qa[kk][0][1], qa[kk][0][2], qa[kk][0][3], l0, l1);
        mma16816(t1, qa[kk][0][0], qa[kk][0][1], qa[kk][0][2], qa[kk][0][3], l2, l3);
        mma16816(t0, qa[kk][1][0], qa[kk][1][1], qa[kk][1][2], qa[kk][1][3], h0, h1);
        mma16816(t1, qa[kk][1][0], qa[kk][1][1], qa[kk][1][2], qa[kk][1][3], h2, h3);
#pragma unroll
        for (int i = 0; i < 4; ++i) { sa[n][i] = f_add(sa[n][i], t0[i]); sa[n + 1][i] = f_add(sa[n + 1][i], t1[i]); }
      }
    }
#else
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int n = 0; n < 18; n += 2) {
        const int krow = kh * 144 + 8 * (n + (mi >> 1)) + rin;  // codespell:ignore
        u32 b0, b1, b2, b3;
        ldsm4(sk + swz8(krow, 2 * kk + (mi & 1)), b0, b1, b2, b3);
        mma16832(sa[n], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
        mma16832(sa[n + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b2, b3);
      }
    }
#endif
  }
  TSTAMPM(4);
  // the replaced (ONE2 / split) path at every rounding point: sc = s * qk_scale, keys outside the row's range -inf;
  // partition row max m = max(-1e30, max sc); p = exp2(sc - m) fp32; l = fp32 sum; bf16 P into the bf16 P.V MMA
  float m_lo = NEG_INF, m_hi = NEG_INF;
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const int jt = kbase + 8 * n;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int j = jt + 2 * c4 + e;
      float a = f_mul(sa[n][e], qk_scale), b = f_mul(sa[n][2 + e], qk_scale);
#if !MASKINIT
      if ((unsigned)(j - jlo_lo) > (unsigned)(jhi_lo - jlo_lo)) a = NEG_INF;
      if ((unsigned)(j - jlo_hi) > (unsigned)(jhi_hi - jlo_hi)) b = NEG_INF;
#else
      (void)j;
#endif
      sa[n][e] = a; sa[n][2 + e] = b;
      m_lo = fmaxf(m_lo, a); m_hi = fmaxf(m_hi, b);
    }
  }
  m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 1)); m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
  m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 1)); m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
  {
    float* mx = reinterpret_cast<float*>(smem + CL8_MX_OFF);
    mx[((rb * 2 + kh) * 2) * 32 + lane] = m_lo;
    mx[((rb * 2 + kh) * 2 + 1) * 32 + lane] = m_hi;
    asm volatile("bar.sync 1, %0;" :: "r"(NAW * 32) : "memory");
    m_lo = fmaxf(m_lo, mx[((rb * 2 + (kh ^ 1)) * 2) * 32 + lane]);
    m_hi = fmaxf(m_hi, mx[((rb * 2 + (kh ^ 1)) * 2 + 1) * 32 + lane]);
  }
  m_lo = fmaxf(m_lo, -1.0e30f);
  m_hi = fmaxf(m_hi, -1.0e30f);
  u32 pl[18], ph[18];
  float l_lo = 0.f, l_hi = 0.f;
#pragma unroll
  for (int n = 0; n < 18; ++n) {
    const float p0 = t_ex2(f_sub(sa[n][0], m_lo)), p1 = t_ex2(f_sub(sa[n][1], m_lo));
    const float p2 = t_ex2(f_sub(sa[n][2], m_hi)), p3 = t_ex2(f_sub(sa[n][3], m_hi));
    l_lo = f_add(f_add(l_lo, p0), p1);
    l_hi = f_add(f_add(l_hi, p2), p3);
    pl[n] = bf16x2(p0, p1);
    ph[n] = bf16x2(p2, p3);
  }
  l_lo = f_add(l_lo, __shfl_xor_sync(0xffffffffu, l_lo, 1)); l_lo = f_add(l_lo, __shfl_xor_sync(0xffffffffu, l_lo, 2));
  l_hi = f_add(l_hi, __shfl_xor_sync(0xffffffffu, l_hi, 1)); l_hi = f_add(l_hi, __shfl_xor_sync(0xffffffffu, l_hi, 2));
  TSTAMPM(5);
  float oa[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) oa[n][0] = oa[n][1] = oa[n][2] = oa[n][3] = 0.f;
  {
    const u32 sv = sm32(smem + SV_OFF);
#pragma unroll
    for (int kk = 0; kk < 9; ++kk) {
      const u32 a0 = pl[2 * kk], a1 = ph[2 * kk], a2 = pl[2 * kk + 1], a3 = ph[2 * kk + 1];
      const int vrow = kh * 144 + 16 * kk + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        u32 b0, b1, b2, b3;
        ldsm4t(sv + swz(vrow, 2 * q + (mi >> 1)), b0, b1, b2, b3);
        mma16816bf(oa[2 * q], a0, a1, a2, a3, b0, b1);
        mma16816bf(oa[2 * q + 1], a0, a1, a2, a3, b2, b3);
      }
    }
  }
  TSTAMPM(6);
  // ---------------- the key halves combine (each half takes 4 of the 8 column tiles; fp32 add commutes), stage the
  // partials per destination CTA, one bulk copy per destination
  float* scr = reinterpret_cast<float*>(smem + SCR_OFF) + rb * 36 * 32 + lane;
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    if ((n < 4) == (kh == 1)) {
#pragma unroll
      for (int e = 0; e < 4; ++e) scr[(4 * n + e) * 32] = oa[n][e];
    }
  }
  scr[(kh == 1 ? 34 : 32) * 32] = l_lo; scr[(kh == 1 ? 35 : 33) * 32] = l_hi;
  asm volatile("bar.sync 1, %0;" :: "r"(NAW * 32) : "memory");
  {
    float* recv = reinterpret_cast<float*>(smem + RECV_OFF);
    const u32 bar = sm32(smem + BAR_OFF);
    float o[4][4];
    if (kh == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int e = 0; e < 4; ++e) o[i][e] = f_mul(f_add(oa[i][e], scr[(4 * i + e) * 32]), dequant);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int e = 0; e < 4; ++e) o[i][e] = f_mul(f_add(scr[(4 * (i + 4) + e) * 32], oa[i + 4][e]), dequant);
      }
    }
    // row lo = (local token 2rb, head g) -> CTA (2rb) * RS + g / MH, row g % MH; row hi likewise for 2rb + 1
    float* stg = reinterpret_cast<float*>(smem + STG_OFF);
    float* s_lo = stg + (((2 * rb) * RS + g / MH) * MH + g % MH) * ROWF;
    float* s_hi = stg + (((2 * rb + 1) * RS + g / MH) * MH + g % MH) * ROWF;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col = 8 * (kh * 4 + i) + 2 * c4;
      *reinterpret_cast<float2*>(s_lo + col) = make_float2(o[i][0], o[i][1]);
      *reinterpret_cast<float2*>(s_hi + col) = make_float2(o[i][2], o[i][3]);
    }
    if (kh == 0 && c4 == 0) {
      const float L_lo = f_add(l_lo, scr[34 * 32]), L_hi = f_add(l_hi, scr[35 * 32]);
      *reinterpret_cast<float2*>(s_lo + 64) = make_float2(m_lo, L_lo);
      *reinterpret_cast<float2*>(s_hi + 64) = make_float2(m_hi, L_hi);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync 1, %0;" :: "r"(NAW * 32) : "memory");
    if (lane < 8 / NAW) {  // destination CTA d: this CTA's partials of d's MH rows -> d's recv slot `rank`
      const int d = warp * (8 / NAW) + lane;
      if (T0 + d / RS < M) {
        const u32 src = sm32(stg + d * MH * ROWF);
        const u32 dst = mapa(sm32(recv + rank * MH * ROWF), d), mb = mapa(bar, d);
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(dst), "r"(src), "r"(MH * ROWF * 4), "r"(mb) : "memory");
      }
    }
  }
  }  // ======== attention warps
  TSTAMP(7);
  // ---------------- merge (token mt, head mh0 + warp) once its 8 partials (one per key partition) have landed
  if (mt < M && warp < MH) {
    const float sg0 = bf16r(1.f / (1.f + __expf(-gv0))), sg1 = bf16r(1.f / (1.f + __expf(-gv1)));
    mbar_wait0(sm32(smem + BAR_OFF));
    const float* recv = reinterpret_cast<const float*>(smem + RECV_OFF);
    float ms[NPART], ls[NPART], mmax = NEG_INF;
#pragma unroll
    for (int s = 0; s < NPART; ++s) {
      const float2 ml = *reinterpret_cast<const float2*>(recv + (s * MH + warp) * ROWF + 64);
      ms[s] = ml.x; ls[s] = ml.y;
      mmax = fmaxf(mmax, ms[s]);
    }
    float den = 0.f, n0 = 0.f, n1 = 0.f;
#pragma unroll
    for (int s = 0; s < NPART; ++s) {
      const float w = ls[s] > 0.f ? t_ex2(f_sub(ms[s], mmax)) : 0.f;  // the replaced merge's exp2(m - m_max)
      den = f_add(den, f_mul(w, ls[s]));
      const float2 o = *reinterpret_cast<const float2*>(recv + (s * MH + warp) * ROWF + 2 * lane);
      n0 = f_add(n0, f_mul(o.x, w)); n1 = f_add(n1, f_mul(o.y, w));
    }
    const float a0 = bf16r(t_div(n0, den)), a1 = bf16r(t_div(n1, den));
    float sq = a0 * a0 + a1 * a1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float inv = f_rsqrt(sq * 0.015625f + gate_eps);
    const float r0 = bf16r(a0 * inv) * sg0;
    const float r1 = bf16r(a1 * inv) * sg1;
    *reinterpret_cast<u32*>(out + (long long)(req * M + mt) * out_stride + (h * GQ + mh0 + warp) * D + 2 * lane) =
        (u32)f2bf(r0) | ((u32)f2bf(r1) << 16);
  }
  TSTAMP(8);
}
"""
_CL8F_SRC = _CL8_SRC.split('extern "C" __global__')[0] + _CL8F_HELPERS + _CL8F_KERNEL
_CL8F2_SRC = "#define KF16 0\n#define QE4 0\n" + _CL8F_SRC.replace(
    "__launch_bounds__(NT, 1)", "__launch_bounds__(NT, 2)"
).replace(
    "#define STG_OFF (CL8_MX_OFF + 2048)",
    "#define STG_OFF SK_OFF  // f2: the K region, dead after QK and P.V",
)
assert _CL8F_SRC.count("__launch_bounds__(NT, 1)") == 1
assert _CL8F_SRC.count("#define STG_OFF (CL8_MX_OFF + 2048)") == 1


def _f2_step_bytes(kv_pool, block_tables, seq_lens, rows):
    """The cache bytes of every request's step rows (K and V pages of positions L - rows .. L - 1)."""
    lens = seq_lens.long()
    pos = lens[:, None] - rows + torch.arange(rows, device=lens.device)[None, :]
    page, slot = pos // 32, pos % 32
    reqs = lens.numel()
    rid = torch.arange(reqs, device=lens.device)[:, None].expand(reqs, rows)
    k_ids = block_tables[rid, 0, page].long()
    v_ids = block_tables[rid, 1, page].long()
    raw = kv_pool.view(torch.uint8)
    return torch.stack([raw[k_ids, :, slot], raw[v_ids, :, slot]]).clone()


def _f2_shadow(
    out,
    qkv,
    kv_pool,
    block_tables,
    seq_lens,
    kv_scale,
    cos_sin,
    positions,
    prep_eps,
    q_scale,
    gate,
    gate_eps,
    qkv_permuted,
    enable_pdl,
    rope,
    pos64,
    hkv,
    reqs,
):
    """Debug (``_F2_SHADOW``): the two-CTA swa_cl8 on f2's arguments; outputs and step bytes compared bitwise."""
    two_fn = _cl8_function(qkv.device, pos64, hkv, two_cta=True)
    if two_fn is None:
        return
    rows = qkv.shape[0] // reqs
    before = _f2_step_bytes(kv_pool, block_tables, seq_lens, rows)
    ref = torch.empty_like(out)
    _cl8_launch(
        two_fn,
        qkv,
        kv_pool,
        block_tables,
        seq_lens,
        kv_scale,
        cos_sin,
        positions,
        prep_eps,
        q_scale,
        gate,
        gate_eps,
        ref,
        qkv_permuted,
        enable_pdl,
        rope,
        False,
        True,
        1,
    )
    after = _f2_step_bytes(kv_pool, block_tables, seq_lens, rows)
    same_out = bool(torch.equal(out.view(torch.int16), ref.view(torch.int16)))
    same_kv = bool(torch.equal(before, after))
    st = _F2_SHADOW_STATS.setdefault(reqs, [0, 0, 0])
    st[0] += 1
    st[1] += int(same_out)
    st[2] += int(same_kv)
    if not (same_out and same_kv) or st[0] % _F2_SHADOW_EVERY == 1:
        _cl8_log(
            f"[musespark_open] swa_block f2 shadow: {reqs} requests, calls {st[0]}, out bitwise {st[1]}, step K/V bitwise "
            f"{st[2]}"
            + (
                ""
                if same_out and same_kv
                else f" MISMATCH this call (out eq frac {float((out.view(torch.int16) == ref.view(torch.int16)).float().mean()):.4f})"
            ),
            error=not (same_out and same_kv),
        )


def cl8_tep8_fast_rs(reqs: int) -> int:
    """The row split swa_cl8f runs a TEP8 CL8 step of ``reqs`` requests with: 2 up to
    ``_CL8_TEP8_ROW_SPLIT_MAX_REQUESTS``, else 1."""
    return 2 if _CL8_TEP8_ROW_SPLIT_MAX_REQUESTS and reqs <= _CL8_TEP8_ROW_SPLIT_MAX_REQUESTS else 1


def cl8_tep8_wide_takes(reqs: int) -> bool:
    """Whether a TEP8 CL8 step of ``reqs`` requests (``cl8_tep8_takes``) launches ``swa_cl8w``: one
    cluster per request over both KV heads (``_CL8_TEP8_WIDE_MIN_REQUESTS`` <= ``reqs``)."""
    return bool(_CL8_TEP8_WIDE_MIN_REQUESTS) and reqs >= _CL8_TEP8_WIDE_MIN_REQUESTS


def cl8_tep8_two_cta_takes(reqs: int) -> bool:
    """Whether a TEP8 CL8 step of ``reqs`` requests launches the two-CTA-per-SM build of ``swa_cl8``."""
    return bool(_CL8_TEP8_TWO_CTA_MIN_REQUESTS) and reqs >= _CL8_TEP8_TWO_CTA_MIN_REQUESTS


_CL8_FN = {}
_CL8_WARNED = set()
#: ``cl8_exact`` (``configure``): every CL8 build is ``-DCL8_EXACT`` (keyed apart).
_CL8_EXACT = False
#: The PTX the replaced Triton kernels emit for ``tl.math.exp2`` and the fp32 ``/``, which the exact build
#: issues at the same points (``-DTRITON_EX2`` / ``-DTRITON_DIV``; keyed). Read off their PTX on sm_107:
#: the ONE2 kernel's softmax and merge exp2 are ex2.approx.ftz.f32 (38 of its 39 ex2; the
#: other, non-ftz, is its sigmoid), the split kernel's all 12, and every fp32 division is div.full.f32.
CL8_EXACT_EX2 = "ex2.approx.ftz.f32"
CL8_EXACT_DIV = "div.full.f32"


def _cl8_log(msg: str, warning: bool = False, error: bool = False) -> None:
    try:
        from tensorrt_llm.logger import logger

        (logger.error if error else logger.warning if warning else logger.info)(msg)
    except Exception:  # noqa: BLE001 - standalone copies load this file without tensorrt_llm
        print(msg, flush=True)


def _cl8_check(r):
    if int(r[0]) != 0:
        raise RuntimeError(f"swa_block CL8: CUDA/NVRTC error {r!r}")
    return r[1] if len(r) == 2 else r[1:]


def _cl8_fast_companions(device, pos64: bool, hkv: int) -> None:
    """Compile the swa_cl8f builds a TEP8 capture may launch (RS 1, and RS 2 under the row split), on an eager call."""
    if int(hkv) != 2 or not _CL8_TEP8_FAST or torch.cuda.is_current_stream_capturing():
        return
    rss = {1}
    if _CL8_TEP8_ROW_SPLIT_MAX_REQUESTS:
        rss.add(2)
    if _CL8_TEP8_FAST_ONE_REQUEST:
        rss.add(CL8_TEP8_ONE_REQUEST_RS)
    for rs in sorted(rss):
        _cl8_function(device, pos64, hkv, fast_rs=rs)
    if _CL8_TEP8_FAST_TWO_CTA and _CL8_TEP8_TWO_CTA_MIN_REQUESTS:
        _cl8_function(device, pos64, hkv, two_cta=True, fast2=True)


#: tp4attn O2 at TEP8 (``swa_t5o2_tep8``): engagement / fallback logged once each.
_T5O2_LOGGED = set()


def t5o2_tep8_ready(device_index: int) -> bool:
    """Whether a swa_t5o2_tep8 step on ``device_index`` launches O2 HKV 2 now: compiled, or no capture is running."""
    if not _t5o2.ENABLED:
        return False
    from . import swa_t5_o2 as _o2

    return _o2.compiled(device_index, 2) or not torch.cuda.is_current_stream_capturing()


def t5o2_tep8_precompile(device: torch.device):
    """Compile O2 HKV 2 on ``device`` now (eager, ``install_multi``)."""
    from . import swa_t5_o2 as _o2

    fn = _o2.o2_function(device, 2)
    if fn is None:
        raise RuntimeError("swa_t5o2_tep8: precompile ran inside a CUDA-graph capture")
    if _t5o2.TAIL:
        from . import swa_t5_kernel as _t5k

        _t5k.t5_function(
            device
        )  # SWA_ONEWAVE OT: the tail's bddf build, before any capture # codespell:ignore
        from . import swa_t5_otc as _otc

        if _otc.ENABLED:
            _otc.otc_function(
                device
            )  # SWA_OTC: the concurrent cluster-free tail (+ its workspace), before any capture
    return fn


def _cl8_function(
    device: torch.device,
    pos64: bool,
    hkv: int,
    wide: bool = False,
    two_cta: bool = False,
    fast_rs: int = 0,
    fast2: bool = False,
):
    """The compiled CL8 kernel of ``device`` (int64 or int32 position ids: two compile-time builds; ``hkv`` KV heads
    per rank: 4 at tep4, 2 at tep8); ``None`` if it is not compiled yet and a capture is running. ``wide``: the
    one-cluster-per-request kernel ``swa_cl8w`` (TEP8 only). Every eager call for the TEP8 build under
    ``cl8_tep8_wide_min_requests`` also compiles ``swa_cl8w`` if it is missing -- including when the TEP8
    build itself was compiled before the setting (a cache hit) -- so a capture finds both."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (
        (index, bool(pos64), int(hkv))
        + (("w",) if wide else ())
        + (("2cta",) if two_cta else ())
        + (
            ("fast", int(fast_rs), _CL8_TEP8_EARLY_DEPENDENTS, _CL8_TEP8_FAST_POSTSTAGE)
            if fast_rs
            else ()
        )
        + (("fast2", _CL8_TEP8_EARLY_DEPENDENTS) if fast2 else ())
        + (("exact", CL8_EXACT_EX2, CL8_EXACT_DIV) if _CL8_EXACT else ())
    )
    fn = _CL8_FN.get(key)
    if fn is not None:
        if (
            int(hkv) == 2
            and not wide
            and not two_cta
            and not fast_rs
            and _CL8_TEP8_TWO_CTA_MIN_REQUESTS
            and key[:3] + ("2cta",) + key[3:] not in _CL8_FN
            and not torch.cuda.is_current_stream_capturing()
        ):
            _cl8_function(device, pos64, hkv, two_cta=True)
        if (
            int(hkv) == 2
            and not wide
            and not fast_rs
            and _CL8_TEP8_WIDE_MIN_REQUESTS
            and (index, bool(pos64), int(hkv), "w")
            + (("exact", CL8_EXACT_EX2, CL8_EXACT_DIV) if _CL8_EXACT else ())
            not in _CL8_FN
            and not torch.cuda.is_current_stream_capturing()
        ):
            _cl8_function(device, pos64, hkv, wide=True)
        if not wide and not two_cta and not fast_rs:
            _cl8_fast_companions(device, pos64, hkv)
        return fn
    if fast_rs and (wide or two_cta or int(hkv) != 2 or not _CL8_EXACT):
        raise ValueError("swa_block CL8: swa_cl8f is the TEP8 one-CTA exact build's")
    if fast2 and (wide or not two_cta or fast_rs or int(hkv) != 2 or not _CL8_EXACT):
        raise ValueError(
            "swa_block CL8: f2 (swa_cl8f two CTAs per SM) is the TEP8 two-CTA exact build's"
        )
    if wide and int(hkv) != 2:
        raise ValueError(
            f"swa_block CL8: the one-cluster-per-request build is TEP8's (2 KV heads), got {hkv}"
        )
    if torch.cuda.is_current_stream_capturing():
        if key not in _CL8_WARNED:
            _CL8_WARNED.add(key)
            _cl8_log(
                f"[musespark_open] swa_block CL8{' swa_cl8w' if wide else ''}"
                f"{' (cl8_exact)' if _CL8_EXACT else ''}: first call inside a "
                "CUDA-graph capture; this capture keeps the path CL8 replaces"
                + (" (swa_cl8, the same bits)" if wide else "")
                + " (compile happens on an eager call)",
                warning=not _CL8_EXACT,
                error=_CL8_EXACT,
            )
        return None
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    capability = torch.cuda.get_device_capability(index)
    if tuple(capability) != (10, 7):
        raise RuntimeError(
            f"swa_block CL8 is built for sm_107 only, not compute capability {capability}"
        )
    prog = _cl8_check(
        nvrtc.nvrtcCreateProgram(
            (
                _CL8F2_SRC
                if fast2
                else _CL8F_SRC
                if fast_rs
                else _CL8W_SRC
                if wide
                else _CL8_SRC.replace("__launch_bounds__(NT, 1)", "__launch_bounds__(NT, 2)")
                if two_cta
                else _CL8_SRC
            ).encode(),
            b"swa_cl8f.cu" if fast_rs or fast2 else b"swa_cl8w.cu" if wide else b"swa_cl8.cu",
            0,
            [],
            [],
        )
    )
    opts = [b"--gpu-architecture=sm_107", b"-std=c++17", b"-default-device"]
    if hkv != 4:
        # The source's HKV defaults to 4 (the TEP4 build); the TEP8 build passes -DHKV=2.
        opts.append(f"-DHKV={int(hkv)}".encode())
    if pos64:
        opts.append(b"-DCL8_POS64")
    if wide:
        opts.append(f"-DCL8W_SMEM={_CL8_SMEM}".encode())
    if fast_rs:
        opts.append(f"-DRS={int(fast_rs)}".encode())
        opts.append(f"-DEARLYDEP={int(_CL8_TEP8_EARLY_DEPENDENTS)}".encode())
        opts.append(f"-DPOSTSTAGE={int(_CL8_TEP8_FAST_POSTSTAGE)}".encode())
    if fast2:
        opts.append(b"-DRS=1")
        opts.append(f"-DEARLYDEP={int(_CL8_TEP8_EARLY_DEPENDENTS)}".encode())
        opts.append(b"-DPOSTSTAGE=0")
    if _CL8_EXACT:
        opts.append(b"-DCL8_EXACT")
        opts.append(f'-DTRITON_EX2="{CL8_EXACT_EX2}"'.encode())
        opts.append(f'-DTRITON_DIV="{CL8_EXACT_DIV}"'.encode())
    r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    n = _cl8_check(nvrtc.nvrtcGetProgramLogSize(prog))
    log = b" " * n
    nvrtc.nvrtcGetProgramLog(prog, log)
    if int(r[0]) != 0:
        raise RuntimeError(
            f"swa_block CL8{' swa_cl8w' if wide else ''} NVRTC compile failed:\n"
            + log.decode(errors="replace")
        )
    n = _cl8_check(nvrtc.nvrtcGetCUBINSize(prog))
    cubin = b" " * n
    _cl8_check(nvrtc.nvrtcGetCUBIN(prog, cubin))
    with torch.cuda.device(index):
        mod = _cl8_check(cu.cuModuleLoadData(cubin))
        f = _cl8_check(
            cu.cuModuleGetFunction(
                mod, b"swa_cl8f" if fast_rs or fast2 else b"swa_cl8w" if wide else b"swa_cl8"
            )
        )
        _cl8_check(
            cu.cuFuncSetAttribute(
                f,
                cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                _CL8_TWO_CTA_SMEM if two_cta else _CL8_SMEM,
            )
        )
    regs = int(
        _cl8_check(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, f))
    )
    lmem = int(
        _cl8_check(
            cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f)
        )
    )
    _CL8_FN[key] = (f, mod)
    # The TEP4 build's line names its gate's value, the TEP8 build's its KV heads per rank.
    if hkv == 4:
        head, heads = f"[musespark_open] swa_block CL8: cl8_tep4={_SWA_CL8}", ""
    else:
        head = f"[musespark_open] swa_block CL8 (TEP8): cl8_tep8={_TEP8_SWA_CL8}"
        heads = f"{int(hkv)} KV heads per rank, "
        if wide:
            head += " swa_cl8w (one cluster per request)"
            heads += "both per cluster, "
        if two_cta:
            head += " two CTAs per SM"
        if fast_rs:
            head += f" swa_cl8f (RS {int(fast_rs)})"
        if fast2:
            head += " swa_cl8f f2 (RS 1)"
    _cl8_log(
        f"{head} compiled for sm_107 on device {index} (regs {regs}, local "
        f"{lmem} B, smem {(_CL8_TWO_CTA_SMEM if two_cta else _CL8_SMEM) // 1024} KB, cluster 8, 320 threads, {heads}"
        f"{'int64' if pos64 else 'int32'} positions)"
    )
    if int(hkv) == 2 and not wide and not two_cta and not fast_rs and _CL8_TEP8_WIDE_MIN_REQUESTS:
        _cl8_function(device, pos64, hkv, wide=True)
    if (
        int(hkv) == 2
        and not wide
        and not two_cta
        and not fast_rs
        and _CL8_TEP8_TWO_CTA_MIN_REQUESTS
    ):
        _cl8_function(device, pos64, hkv, two_cta=True)
    if not wide and not two_cta and not fast_rs:
        _cl8_fast_companions(device, pos64, hkv)
    return _CL8_FN[key]


def _cl8_eligible(
    qkv,
    kv_pool,
    num_q_heads,
    num_kv_heads,
    window,
    rows,
    q_fp8,
    fused_prep,
    gate,
    cos_sin,
    position_ids,
    hkv,
) -> bool:
    """A call the CL8 build of ``hkv`` KV heads per rank serves: ``hkv`` KV / ``8 hkv`` query heads
    per rank (4 / 32 at TEP4, 2 / 16 at TEP8), the kernel's other conditions."""
    return (
        fused_prep
        and gate is not None
        and q_fp8
        and num_kv_heads == hkv
        and num_q_heads == 8 * hkv
        and window == 2048
        and 1 <= rows <= MAX_ROWS
        and kv_pool.dim() == 4
        and tuple(kv_pool.shape[1:]) == (hkv, 32, HEAD_DIM)
        and qkv.stride(0) % 8 == 0
        and qkv.data_ptr() % 16 == 0
        and kv_pool.data_ptr() % 16 == 0
        and (
            cos_sin is None
            or position_ids is None
            or position_ids.dtype in (torch.int32, torch.int64)
        )
    )


def _cl8_launch(
    fn,
    qkv,
    kv_pool,
    bt,
    seq_lens,
    kv_scale,
    cos_sin,
    positions,
    prep_eps,
    q_scale,
    gate,
    gate_eps,
    out,
    qkv_permuted,
    enable_pdl,
    rope,
    wide: bool = False,
    two_cta: bool = False,
    rs: int = 1,
):
    """Launch a CL8 build: grid 8 x ``hkv`` x requests (``swa_cl8``), or 8 x 1 x requests for
    ``wide`` (``swa_cl8w``: one cluster per request over its KV heads); the same arguments."""
    import ctypes

    from cuda.bindings import driver as cu

    reqs = seq_lens.numel()
    rows = qkv.shape[0] // reqs
    hkv = int(kv_pool.shape[1])
    hq = 8 * hkv
    # the raw projection: [q | gate] per query head (or [q | k | v | gate] permuted), then K and V of the KV heads
    q_stride, k_col0 = (64, hq * 64) if qkv_permuted else (128, 2 * hq * 64)
    v_col0 = k_col0 + hkv * 64
    gts = gate.stride(0)
    ghs = gate.stride(1) if gate.dim() == 3 else HEAD_DIM
    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = 8, (1 if wide else hkv * int(rs)), reqs
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 320, 1, 1
    cfg.sharedMemBytes = _CL8_TWO_CTA_SMEM if two_cta else _CL8_SMEM
    cfg.hStream = cu.CUstream(torch.cuda.current_stream(qkv.device).cuda_stream)
    a1 = cu.CUlaunchAttribute()
    a1.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    a1.value.clusterDim.x, a1.value.clusterDim.y, a1.value.clusterDim.z = 8, 1, 1
    attrs = [a1]
    if enable_pdl:
        a2 = cu.CUlaunchAttribute()
        a2.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        a2.value.programmaticStreamSerializationAllowed = 1
        attrs.append(a2)
    cfg.attrs = attrs
    cfg.numAttrs = len(attrs)
    vp, ll, fl, ii = ctypes.c_void_p, ctypes.c_longlong, ctypes.c_float, ctypes.c_int
    args = (
        (
            qkv.data_ptr(),
            qkv.stride(0),
            kv_pool.data_ptr(),
            bt.data_ptr(),
            bt.stride(0),
            bt.stride(1),
            seq_lens.data_ptr(),
            kv_scale.data_ptr(),
            cos_sin.data_ptr() if rope else 0,
            positions.data_ptr() if rope else 0,
            float(prep_eps),
            float(q_scale),
            math.log2(math.e) / 8.0,
            out.data_ptr(),
            out.stride(0),
            gate.data_ptr(),
            gts,
            ghs,
            float(gate_eps),
            rows,
            q_stride,
            k_col0,
            v_col0,
            int(rope),
            int(bool(enable_pdl)),
            0,
        ),
        (
            vp,
            ll,
            vp,
            vp,
            ll,
            ll,
            vp,
            vp,
            vp,
            vp,
            fl,
            fl,
            fl,
            vp,
            ll,
            vp,
            ll,
            ll,
            fl,
            ii,
            ii,
            ii,
            ii,
            ii,
            ii,
            vp,
        ),
    )
    _cl8_check(cu.cuLaunchKernelEx(cfg, fn[0], args, 0))
    return out


@triton.jit
def _prep_rows(
    ptr,
    row_off,
    col_off,
    mask,
    cos,
    sin,
    scale,
    eps,
    N: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
):
    """``preattn_prep`` of ``N`` 64-wide heads of the raw projection, as BF16 ``[N, 64]``.

    Head ``n`` starts at ``ptr + row_off[n] + col_off[n]``. Thread ``l`` of a head
    owns elements ``8 l .. 8 l + 7``; its squares are summed in order with
    ``add.rn``, then threads pair over bit 0, 1, 2 -- ``preattn_prep``'s tree.
    The norm, the scale and the rotation are its elementwise statements on the
    same values, so each element rounds exactly as there. Masked heads read 0.
    """
    d = tl.arange(0, 64)
    lane = tl.arange(0, 8)
    head = ptr + row_off[:, None] + col_off[:, None]
    m = mask[:, None]
    x0 = tl.load(head + lane[None, :] * 8 + 0, mask=m, other=0.0).to(tl.float32)
    x1 = tl.load(head + lane[None, :] * 8 + 1, mask=m, other=0.0).to(tl.float32)
    x2 = tl.load(head + lane[None, :] * 8 + 2, mask=m, other=0.0).to(tl.float32)
    x3 = tl.load(head + lane[None, :] * 8 + 3, mask=m, other=0.0).to(tl.float32)
    x4 = tl.load(head + lane[None, :] * 8 + 4, mask=m, other=0.0).to(tl.float32)
    x5 = tl.load(head + lane[None, :] * 8 + 5, mask=m, other=0.0).to(tl.float32)
    x6 = tl.load(head + lane[None, :] * 8 + 6, mask=m, other=0.0).to(tl.float32)
    x7 = tl.load(head + lane[None, :] * 8 + 7, mask=m, other=0.0).to(tl.float32)
    s = libdevice.add_rn(x0 * x0, x1 * x1)
    s = libdevice.add_rn(s, x2 * x2)
    s = libdevice.add_rn(s, x3 * x3)
    s = libdevice.add_rn(s, x4 * x4)
    s = libdevice.add_rn(s, x5 * x5)
    s = libdevice.add_rn(s, x6 * x6)
    s = libdevice.add_rn(s, x7 * x7)
    # lane = 4a + 2b + c: pair over c (bit 0), then b, then a.
    s = tl.reshape(s, [N, 2, 2, 2])
    total = tl.sum(tl.sum(tl.sum(s, axis=3), axis=2), axis=1)
    inverse_rms = _rsqrt_approx_ftz(total / 64.0 + eps)
    x = tl.load(head + d[None, :], mask=m, other=0.0).to(tl.float32)
    y = _normalize(x, inverse_rms[:, None], scale)
    if APPLY_ROPE:
        even, odd = tl.split(tl.reshape(y, [N, 32, 2]))
        even, odd = _rotate(even, odd, cos, sin)
        y = tl.reshape(tl.join(even, odd), [N, 64])
    return y.to(tl.bfloat16)


@triton.jit
def _rope_rows(cos_sin_ptr, positions_ptr, index, mask, APPLY_ROPE: tl.constexpr):
    """``(cos, sin)`` ``[N, 32]`` of the positions ``positions[index]`` (zeros where masked)."""
    half = tl.arange(0, 32)
    if APPLY_ROPE:
        position = tl.load(positions_ptr + index, mask=mask, other=0).to(tl.int64)
        row = cos_sin_ptr + position[:, None] * 64 + half[None, :]
        cos = tl.load(row, mask=mask[:, None], other=0.0)
        sin = tl.load(row + 32, mask=mask[:, None], other=0.0)
    else:
        cos = tl.zeros([index.shape[0], 32], tl.float32)
        sin = tl.zeros([index.shape[0], 32], tl.float32)
    return cos, sin


@triton.jit
def _swa_split_kernel(
    qkv_ptr,
    qkv_stride,
    pool_ptr,
    bt_ptr,
    bt_stride_kv,
    seq_len_ptr,
    scale_ptr,
    cos_sin_ptr,
    positions_ptr,
    prep_eps,
    q_scale,
    part_o_ptr,
    part_ml_ptr,
    sm_scale_log2,
    num_splits,
    pf_base,
    pf_bytes,
    pf_chunk,
    M: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    P: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
    R: tl.constexpr,
    Q_FP8: tl.constexpr,
    FUSED_PREP: tl.constexpr,
    QKV_PERMUTED: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    LAUNCH_WITH_PDL: tl.constexpr,
    REQS: tl.constexpr = 1,
    STEP_PROGRAM: tl.constexpr = False,
    PREFETCH: tl.constexpr = False,
    PF_LANES: tl.constexpr = 128,
):
    G: tl.constexpr = HQ // HKV
    PAGE: tl.constexpr = HKV * P * D
    # The step program's key rows: the step's keys (at most 8) as one MMA-wide tile.
    STEP_ROWS: tl.constexpr = 16
    split = tl.program_id(0)
    h = tl.program_id(1)
    row_group = tl.program_id(2)
    # Partials per row: one per key tile, and with STEP_PROGRAM the step program's.
    num_parts = num_splits + (1 if STEP_PROGRAM else 0)
    # This program's index in the launch, for its slice of the L2 prefetch (PREFETCH).
    pf_program = split + num_parts * (h + HKV * row_group)
    if REQS > 1:
        # Several sequences of M rows each, request-major in the operand: program
        # (split, h, req * RG + row_group) is the one-sequence program of request
        # ``req`` on its own rows, length, block-table row, positions and partials.
        RG: tl.constexpr = (M * G + R - 1) // R
        req = row_group // RG
        row_group = row_group % RG
        qkv_ptr += req * M * qkv_stride
        bt_ptr += req * 2 * bt_stride_kv  # [requests, 2, pages], K then V rows
        seq_len_ptr += req
        if APPLY_ROPE:
            positions_ptr += req * M
        part_o_ptr += req * num_parts * HKV * M * G * D
        part_ml_ptr += req * num_parts * HKV * M * G * 2
    d = tl.arange(0, D)

    # Column offsets of this program's heads in the operand: the prep output
    # [q | k | v], or the raw projection (checkpoint order [q_0 | gate_0 | ... |
    # k | v], or the low-latency layout [q | k | v | gate]).
    q_stride = D
    k_col = HQ * D + h * D
    v_col = (HQ + HKV) * D + h * D
    if FUSED_PREP:
        if not QKV_PERMUTED:
            q_stride = 2 * D
            k_col = 2 * HQ * D + h * D
            v_col = 2 * HQ * D + HKV * D + h * D

    # ---- Before the wait: graph inputs and cache bytes no grid in flight writes.
    # seq_lens, the block table and the positions are written before the graph;
    # the cached keys (j < past) were written by earlier steps; this step's own
    # keys (j >= past) are written by this grid's (0, h, 0) program only (with
    # STEP_PROGRAM, by its (num_splits, h, 0) program).
    L = tl.load(seq_len_ptr)
    past = L - M
    if WINDOW > 0:
        lo = tl.maximum(past - WINDOW + 1, 0)
    else:
        lo = 0
    base = (lo // BLOCK) * BLOCK
    n_blocks = tl.cdiv(L - base, BLOCK)
    per_split = tl.cdiv(n_blocks, num_splits)
    b0 = split * per_split
    b1 = tl.minimum(b0 + per_split, n_blocks)
    scale = tl.load(scale_ptr)
    scale_bf16 = scale.to(tl.bfloat16)
    dequant = 1.0 / scale

    j = base + b0 * BLOCK + tl.arange(0, BLOCK)
    live = b0 < b1
    # Never touch a page outside the attended range: a sliding-window layer's
    # block table need not hold a valid page there.
    cached = (j >= lo) & (j < past) & live
    new = (j >= past) & (j < L) & live
    page_k = tl.load(bt_ptr + j // P, mask=cached, other=0).to(tl.int64)
    page_v = tl.load(bt_ptr + bt_stride_kv + j // P, mask=cached, other=0).to(tl.int64)
    in_page = (h * P + j % P) * D
    k_old = tl.load(
        pool_ptr + (page_k * PAGE + in_page)[:, None] + d[None, :],
        mask=cached[:, None],
        other=0.0,
    )
    v_old = tl.load(
        pool_ptr + (page_v * PAGE + in_page)[:, None] + d[None, :],
        mask=cached[:, None],
        other=0.0,
    )

    if STEP_PROGRAM:
        # The tiles hold cached keys only; the step program (split == num_splits, an
        # empty tile) preps, writes and attends the step's own keys after the tiles'.
        tok = tl.arange(0, STEP_ROWS)
        tok_ok = (tok < M) & (split == num_splits)
        write_ok = tok_ok & (row_group == 0)
        rope_ok = tok_ok
    else:
        writer = (split == 0) & (row_group == 0)
        tok = tl.arange(0, 8)
        tok_ok = tok < M
        write_ok = tok_ok & writer
        rope_ok = write_ok
    pos = past + tok
    w_page_k = tl.load(bt_ptr + pos // P, mask=write_ok, other=0).to(tl.int64)
    w_page_v = tl.load(bt_ptr + bt_stride_kv + pos // P, mask=write_ok, other=0).to(tl.int64)
    slot = (h * P + pos % P) * D

    r = row_group * R + tl.arange(0, R)  # row = token * G + query head within the KV group
    t = r // G
    row_ok = t < M
    new_row = j - past
    if FUSED_PREP:
        cos_q, sin_q = _rope_rows(cos_sin_ptr, positions_ptr, t, row_ok, APPLY_ROPE)
        cos_k, sin_k = _rope_rows(cos_sin_ptr, positions_ptr, new_row, new, APPLY_ROPE)
        cos_w, sin_w = _rope_rows(cos_sin_ptr, positions_ptr, tok, rope_ok, APPLY_ROPE)

    if LAUNCH_WITH_PDL:
        # From here on the operand: the previous kernel's output. The combine
        # kernel may launch now and waits for this grid.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    if PREFETCH:
        # One bulk L2 prefetch of this program's slice of ``pf_bytes`` (lane 0 issues it;
        # ``PF_LANES`` is the program's thread count, so no element is held twice): the
        # o_proj weight the multi-request decode prep would have asked for. The asm yields
        # 0, so the store never happens; it keeps the request live.
        lane = tl.arange(0, PF_LANES)
        pf_start = pf_program.to(tl.int64) * pf_chunk
        pf_size = tl.minimum(pf_bytes - pf_start, pf_chunk)
        pf_size = tl.where((lane == 0) & (pf_size > 0), pf_size, 0).to(tl.int32)
        issued = _bulk_prefetch_l2(tl.full([PF_LANES], 0, tl.int64) + pf_base + pf_start, pf_size)
        tl.store(part_ml_ptr + lane, issued.to(tl.float32), mask=issued != 0)

    if not STEP_PROGRAM:
        if writer:
            # The step's K/V into the paged cache: what applyBiasRopeUpdateKVCacheV2 stores.
            if FUSED_PREP:
                k_new = _prep_rows(
                    qkv_ptr,
                    tok * qkv_stride,
                    tl.zeros([8], tl.int32) + k_col,
                    tok_ok,
                    cos_w,
                    sin_w,
                    1.0,
                    prep_eps,
                    8,
                    APPLY_ROPE,
                )
            else:
                k_new = tl.load(
                    qkv_ptr + tok[:, None] * qkv_stride + k_col + d[None, :],
                    mask=tok_ok[:, None],
                    other=0.0,
                )
            v_new = tl.load(
                qkv_ptr + tok[:, None] * qkv_stride + v_col + d[None, :],
                mask=tok_ok[:, None],
                other=0.0,
            )
            tl.store(
                pool_ptr + (w_page_k * PAGE + slot)[:, None] + d[None, :],
                _to_cache_fp8(k_new, scale_bf16),
                mask=tok_ok[:, None],
            )
            tl.store(
                pool_ptr + (w_page_v * PAGE + slot)[:, None] + d[None, :],
                _to_cache_fp8(v_new, scale_bf16),
                mask=tok_ok[:, None],
            )

    q_head = h * G + r % G
    if FUSED_PREP:
        q = _prep_rows(
            qkv_ptr,
            t * qkv_stride,
            q_head * q_stride,
            row_ok,
            cos_q,
            sin_q,
            q_scale,
            prep_eps,
            R,
            APPLY_ROPE,
        )
        q = tl.where(row_ok[:, None], q, 0.0)
    else:
        q = tl.load(
            qkv_ptr + t[:, None] * qkv_stride + q_head[:, None] * D + d[None, :],
            mask=row_ok[:, None],
            other=0.0,
        )
    qk_scale = sm_scale_log2 * dequant
    if Q_FP8:
        q = _to_cache_fp8(q, scale_bf16).to(tl.bfloat16)
        qk_scale = qk_scale * dequant
    q_pos = past + t
    m_i = tl.full([R], -1.0e30, tl.float32)
    l_i = tl.zeros([R], tl.float32)
    acc = tl.zeros([R, D], tl.float32)
    # Whether this program's key block holds any of the step's own keys.
    has_new = base + b0 * BLOCK + BLOCK > past
    for b in range(b0, b1):  # at most once: one key block per program
        if STEP_PROGRAM:
            k = k_old
            v = v_old
        else:
            if FUSED_PREP:
                k_new = tl.zeros([BLOCK, D], tl.bfloat16)
                if has_new:
                    k_new = _prep_rows(
                        qkv_ptr,
                        new_row * qkv_stride,
                        tl.zeros([BLOCK], tl.int32) + k_col,
                        new,
                        cos_k,
                        sin_k,
                        1.0,
                        prep_eps,
                        BLOCK,
                        APPLY_ROPE,
                    )
            else:
                k_new = tl.load(
                    qkv_ptr + new_row[:, None] * qkv_stride + k_col + d[None, :],
                    mask=new[:, None],
                    other=0.0,
                )
            v_new = tl.load(
                qkv_ptr + new_row[:, None] * qkv_stride + v_col + d[None, :],
                mask=new[:, None],
                other=0.0,
            )
            k = tl.where(new[:, None], _to_cache_fp8(k_new, scale_bf16), k_old)
            v = tl.where(new[:, None], _to_cache_fp8(v_new, scale_bf16), v_old)
        s = tl.dot(q, tl.trans(k.to(tl.bfloat16))) * qk_scale
        keep = (j[None, :] <= q_pos[:, None]) & (j[None, :] >= lo)
        if STEP_PROGRAM:
            keep = keep & (j[None, :] < past)
        if WINDOW > 0:
            keep = keep & (j[None, :] > q_pos[:, None] - WINDOW)
        s = tl.where(keep, s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16))
        m_i = m_new
    if STEP_PROGRAM:
        if split == num_splits:
            # The step's keys, converted as the cache write converts them: row group 0
            # stores them, every row group attends them (key past + i for row t when i <= t).
            if FUSED_PREP:
                k_step = _prep_rows(
                    qkv_ptr,
                    tok * qkv_stride,
                    tl.zeros([STEP_ROWS], tl.int32) + k_col,
                    tok_ok,
                    cos_w,
                    sin_w,
                    1.0,
                    prep_eps,
                    STEP_ROWS,
                    APPLY_ROPE,
                )
            else:
                k_step = tl.load(
                    qkv_ptr + tok[:, None] * qkv_stride + k_col + d[None, :],
                    mask=tok_ok[:, None],
                    other=0.0,
                )
            v_step = tl.load(
                qkv_ptr + tok[:, None] * qkv_stride + v_col + d[None, :],
                mask=tok_ok[:, None],
                other=0.0,
            )
            k_step = _to_cache_fp8(k_step, scale_bf16)
            v_step = _to_cache_fp8(v_step, scale_bf16)
            tl.store(
                pool_ptr + (w_page_k * PAGE + slot)[:, None] + d[None, :],
                k_step,
                mask=write_ok[:, None],
            )
            tl.store(
                pool_ptr + (w_page_v * PAGE + slot)[:, None] + d[None, :],
                v_step,
                mask=write_ok[:, None],
            )
            s = tl.dot(q, tl.trans(k_step.to(tl.bfloat16))) * qk_scale
            keep = (pos[None, :] <= q_pos[:, None]) & tok_ok[None, :]
            s = tl.where(keep, s, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_step.to(tl.bfloat16))
            m_i = m_new
    # An empty split (b0 >= b1) stores l = 0, which the combine weighs as zero.
    part = (split * HKV + h) * (M * G) + r
    tl.store(part_o_ptr + part[:, None] * D + d[None, :], acc * dequant, mask=row_ok[:, None])
    tl.store(part_ml_ptr + part * 2, m_i, mask=row_ok)
    tl.store(part_ml_ptr + part * 2 + 1, l_i, mask=row_ok)


@triton.jit
def _block_kv(
    pool_ptr,
    bt_ptr,
    bt_stride_kv,
    h,
    base,
    blk,
    n_blocks,
    lo,
    past,
    L,
    D: tl.constexpr,
    P: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Key block ``blk``'s keys ``j``, its step-key mask and its cached K/V (zeros elsewhere).

    ``_swa_split_kernel``'s pre-wait statements for a program whose block is ``blk``: the
    block-table entries and the FP8 K/V of the cached keys ``lo <= j < past``; a block at or
    past ``n_blocks`` is empty and loads nothing.
    """
    d = tl.arange(0, D)
    j = base + blk * BLOCK + tl.arange(0, BLOCK)
    live = blk < n_blocks
    cached = (j >= lo) & (j < past) & live
    new = (j >= past) & (j < L) & live
    page_k = tl.load(bt_ptr + j // P, mask=cached, other=0).to(tl.int64)
    page_v = tl.load(bt_ptr + bt_stride_kv + j // P, mask=cached, other=0).to(tl.int64)
    in_page = (h * P + j % P) * D
    k_old = tl.load(
        pool_ptr + (page_k * PAGE + in_page)[:, None] + d[None, :],
        mask=cached[:, None],
        other=0.0,
    )
    v_old = tl.load(
        pool_ptr + (page_v * PAGE + in_page)[:, None] + d[None, :],
        mask=cached[:, None],
        other=0.0,
    )
    return j, new, k_old, v_old


@triton.jit
def _block_attend(
    m_i,
    l_i,
    acc,
    q,
    qk_scale,
    q_pos,
    j,
    new,
    k_old,
    v_old,
    blk,
    n_blocks,
    base,
    lo,
    past,
    qkv_ptr,
    qkv_stride,
    k_col,
    v_col,
    cos_sin_ptr,
    positions_ptr,
    prep_eps,
    scale_bf16,
    D: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
    FUSED_PREP: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
):
    """One key block's online-softmax update of ``(m_i, l_i, acc)``: ``_swa_split_kernel``'s
    key loop for a program whose block is ``blk``, statement for statement (the step's keys
    of the block are prepared from the projection here; their RoPE rows are read here too,
    which is after the wait and the same values)."""
    d = tl.arange(0, D)
    new_row = j - past
    # Whether this key block holds any of the step's own keys.
    has_new = base + blk * BLOCK + BLOCK > past
    for b in range(blk, tl.minimum(blk + 1, n_blocks)):  # at most once
        if FUSED_PREP:
            k_new = tl.zeros([BLOCK, D], tl.bfloat16)
            if has_new:
                cos_k, sin_k = _rope_rows(cos_sin_ptr, positions_ptr, new_row, new, APPLY_ROPE)
                k_new = _prep_rows(
                    qkv_ptr,
                    new_row * qkv_stride,
                    tl.zeros([BLOCK], tl.int32) + k_col,
                    new,
                    cos_k,
                    sin_k,
                    1.0,
                    prep_eps,
                    BLOCK,
                    APPLY_ROPE,
                )
        else:
            k_new = tl.load(
                qkv_ptr + new_row[:, None] * qkv_stride + k_col + d[None, :],
                mask=new[:, None],
                other=0.0,
            )
        v_new = tl.load(
            qkv_ptr + new_row[:, None] * qkv_stride + v_col + d[None, :],
            mask=new[:, None],
            other=0.0,
        )
        k = tl.where(new[:, None], _to_cache_fp8(k_new, scale_bf16), k_old)
        v = tl.where(new[:, None], _to_cache_fp8(v_new, scale_bf16), v_old)
        s = tl.dot(q, tl.trans(k.to(tl.bfloat16))) * qk_scale
        keep = (j[None, :] <= q_pos[:, None]) & (j[None, :] >= lo)
        if WINDOW > 0:
            keep = keep & (j[None, :] > q_pos[:, None] - WINDOW)
        s = tl.where(keep, s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16))
        m_i = m_new
    return m_i, l_i, acc


@triton.jit
def _store_partial(
    part_o_ptr,
    part_ml_ptr,
    slot,
    slots,
    h,
    r,
    row_ok,
    acc,
    m_i,
    l_i,
    dequant,
    HKV: tl.constexpr,
    MG: tl.constexpr,
    D: tl.constexpr,
):
    """Store one partial at ``slot`` (nothing at or past ``slots``), as the split kernel does."""
    d = tl.arange(0, D)
    ok = row_ok & (slot < slots)
    part = (slot * HKV + h) * MG + r
    tl.store(part_o_ptr + part[:, None] * D + d[None, :], acc * dequant, mask=ok[:, None])
    tl.store(part_ml_ptr + part * 2, m_i, mask=ok)
    tl.store(part_ml_ptr + part * 2 + 1, l_i, mask=ok)


@triton.jit
def _swa_split_bpp_kernel(
    qkv_ptr,
    qkv_stride,
    pool_ptr,
    bt_ptr,
    bt_stride_kv,
    seq_len_ptr,
    scale_ptr,
    cos_sin_ptr,
    positions_ptr,
    prep_eps,
    q_scale,
    part_o_ptr,
    part_ml_ptr,
    sm_scale_log2,
    num_splits,
    M: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    P: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
    R: tl.constexpr,
    Q_FP8: tl.constexpr,
    FUSED_PREP: tl.constexpr,
    QKV_PERMUTED: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    LAUNCH_WITH_PDL: tl.constexpr,
    BPP: tl.constexpr,
    REQS: tl.constexpr = 1,
    MERGE: tl.constexpr = False,
):
    """``_swa_split_kernel`` with ``BPP`` (2..4) consecutive key blocks per program.

    Program ``(s, h, row group)`` owns blocks ``s * BPP .. s * BPP + BPP - 1``. Before the
    wait it reads what the one-block programs of those blocks read there (their cached K/V,
    the graph inputs) except the RoPE rows of the step's keys, which it reads with the
    projection; after the wait it writes the step's K/V when it owns block 0 and prepares its
    query rows once. Each block then runs that block's one-block statements from the initial
    online-softmax state and stores its partial in slot ``block`` (``num_splits`` slots, the
    combine unchanged), so every partial and every cache byte is the one-block kernel's.

    ``MERGE`` (not used by the ops; the profile bench measures it) instead carries the
    softmax state across the program's blocks and stores one partial per program in slot
    ``s`` of ``ceil(num_splits / BPP)``: a different association of the same FP32 merge,
    which does not reproduce the one-block bits.
    """
    G: tl.constexpr = HQ // HKV
    PAGE: tl.constexpr = HKV * P * D
    MG: tl.constexpr = M * G
    pid = tl.program_id(0)
    h = tl.program_id(1)
    row_group = tl.program_id(2)
    if MERGE:
        slots = tl.cdiv(num_splits, BPP)
    else:
        slots = num_splits
    if REQS > 1:
        # As _swa_split_kernel: request ``req``'s rows, length, table row, positions, partials.
        RG: tl.constexpr = (M * G + R - 1) // R
        req = row_group // RG
        row_group = row_group % RG
        qkv_ptr += req * M * qkv_stride
        bt_ptr += req * 2 * bt_stride_kv  # [requests, 2, pages], K then V rows
        seq_len_ptr += req
        if APPLY_ROPE:
            positions_ptr += req * M
        part_o_ptr += req * slots * HKV * MG * D
        part_ml_ptr += req * slots * HKV * MG * 2
    d = tl.arange(0, D)

    q_stride = D
    k_col = HQ * D + h * D
    v_col = (HQ + HKV) * D + h * D
    if FUSED_PREP:
        if not QKV_PERMUTED:
            q_stride = 2 * D
            k_col = 2 * HQ * D + h * D
            v_col = 2 * HQ * D + HKV * D + h * D

    # ---- Before the wait: as _swa_split_kernel, for every block this program owns.
    L = tl.load(seq_len_ptr)
    past = L - M
    if WINDOW > 0:
        lo = tl.maximum(past - WINDOW + 1, 0)
    else:
        lo = 0
    base = (lo // BLOCK) * BLOCK
    n_blocks = tl.cdiv(L - base, BLOCK)
    scale = tl.load(scale_ptr)
    scale_bf16 = scale.to(tl.bfloat16)
    dequant = 1.0 / scale

    blk = pid * BPP
    j0, new0, k_old0, v_old0 = _block_kv(
        pool_ptr, bt_ptr, bt_stride_kv, h, base, blk, n_blocks, lo, past, L, D, P, PAGE, BLOCK
    )
    if BPP > 1:
        j1, new1, k_old1, v_old1 = _block_kv(
            pool_ptr, bt_ptr, bt_stride_kv, h, base, blk + 1, n_blocks, lo, past, L, D, P, PAGE,
            BLOCK,
        )  # fmt: skip
    if BPP > 2:
        j2, new2, k_old2, v_old2 = _block_kv(
            pool_ptr, bt_ptr, bt_stride_kv, h, base, blk + 2, n_blocks, lo, past, L, D, P, PAGE,
            BLOCK,
        )  # fmt: skip
    if BPP > 3:
        j3, new3, k_old3, v_old3 = _block_kv(
            pool_ptr, bt_ptr, bt_stride_kv, h, base, blk + 3, n_blocks, lo, past, L, D, P, PAGE,
            BLOCK,
        )  # fmt: skip

    writer = (pid == 0) & (row_group == 0)
    tok = tl.arange(0, 8)
    tok_ok = tok < M
    write_ok = tok_ok & writer
    pos = past + tok
    w_page_k = tl.load(bt_ptr + pos // P, mask=write_ok, other=0).to(tl.int64)
    w_page_v = tl.load(bt_ptr + bt_stride_kv + pos // P, mask=write_ok, other=0).to(tl.int64)
    slot = (h * P + pos % P) * D

    r = row_group * R + tl.arange(0, R)  # row = token * G + query head within the KV group
    t = r // G
    row_ok = t < M
    if FUSED_PREP:
        cos_q, sin_q = _rope_rows(cos_sin_ptr, positions_ptr, t, row_ok, APPLY_ROPE)
        cos_w, sin_w = _rope_rows(cos_sin_ptr, positions_ptr, tok, write_ok, APPLY_ROPE)

    if LAUNCH_WITH_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    if writer:
        # The step's K/V into the paged cache, as _swa_split_kernel's (0, h, 0) program.
        if FUSED_PREP:
            k_new = _prep_rows(
                qkv_ptr,
                tok * qkv_stride,
                tl.zeros([8], tl.int32) + k_col,
                tok_ok,
                cos_w,
                sin_w,
                1.0,
                prep_eps,
                8,
                APPLY_ROPE,
            )
        else:
            k_new = tl.load(
                qkv_ptr + tok[:, None] * qkv_stride + k_col + d[None, :],
                mask=tok_ok[:, None],
                other=0.0,
            )
        v_new = tl.load(
            qkv_ptr + tok[:, None] * qkv_stride + v_col + d[None, :],
            mask=tok_ok[:, None],
            other=0.0,
        )
        tl.store(
            pool_ptr + (w_page_k * PAGE + slot)[:, None] + d[None, :],
            _to_cache_fp8(k_new, scale_bf16),
            mask=tok_ok[:, None],
        )
        tl.store(
            pool_ptr + (w_page_v * PAGE + slot)[:, None] + d[None, :],
            _to_cache_fp8(v_new, scale_bf16),
            mask=tok_ok[:, None],
        )

    # The query rows, once for all the program's blocks.
    q_head = h * G + r % G
    if FUSED_PREP:
        q = _prep_rows(
            qkv_ptr,
            t * qkv_stride,
            q_head * q_stride,
            row_ok,
            cos_q,
            sin_q,
            q_scale,
            prep_eps,
            R,
            APPLY_ROPE,
        )
        q = tl.where(row_ok[:, None], q, 0.0)
    else:
        q = tl.load(
            qkv_ptr + t[:, None] * qkv_stride + q_head[:, None] * D + d[None, :],
            mask=row_ok[:, None],
            other=0.0,
        )
    qk_scale = sm_scale_log2 * dequant
    if Q_FP8:
        q = _to_cache_fp8(q, scale_bf16).to(tl.bfloat16)
        qk_scale = qk_scale * dequant
    q_pos = past + t

    m_i = tl.full([R], -1.0e30, tl.float32)
    l_i = tl.zeros([R], tl.float32)
    acc = tl.zeros([R, D], tl.float32)
    m_i, l_i, acc = _block_attend(
        m_i, l_i, acc, q, qk_scale, q_pos, j0, new0, k_old0, v_old0, blk, n_blocks, base, lo,
        past, qkv_ptr, qkv_stride, k_col, v_col, cos_sin_ptr, positions_ptr, prep_eps,
        scale_bf16, D, WINDOW, BLOCK, FUSED_PREP, APPLY_ROPE,
    )  # fmt: skip
    if not MERGE:
        _store_partial(part_o_ptr, part_ml_ptr, blk, slots, h, r, row_ok, acc, m_i, l_i,
                       dequant, HKV, MG, D)  # fmt: skip
    if BPP > 1:
        if not MERGE:
            m_i = tl.full([R], -1.0e30, tl.float32)
            l_i = tl.zeros([R], tl.float32)
            acc = tl.zeros([R, D], tl.float32)
        m_i, l_i, acc = _block_attend(
            m_i, l_i, acc, q, qk_scale, q_pos, j1, new1, k_old1, v_old1, blk + 1, n_blocks,
            base, lo, past, qkv_ptr, qkv_stride, k_col, v_col, cos_sin_ptr, positions_ptr,
            prep_eps, scale_bf16, D, WINDOW, BLOCK, FUSED_PREP, APPLY_ROPE,
        )  # fmt: skip
        if not MERGE:
            _store_partial(part_o_ptr, part_ml_ptr, blk + 1, slots, h, r, row_ok, acc, m_i,
                           l_i, dequant, HKV, MG, D)  # fmt: skip
    if BPP > 2:
        if not MERGE:
            m_i = tl.full([R], -1.0e30, tl.float32)
            l_i = tl.zeros([R], tl.float32)
            acc = tl.zeros([R, D], tl.float32)
        m_i, l_i, acc = _block_attend(
            m_i, l_i, acc, q, qk_scale, q_pos, j2, new2, k_old2, v_old2, blk + 2, n_blocks,
            base, lo, past, qkv_ptr, qkv_stride, k_col, v_col, cos_sin_ptr, positions_ptr,
            prep_eps, scale_bf16, D, WINDOW, BLOCK, FUSED_PREP, APPLY_ROPE,
        )  # fmt: skip
        if not MERGE:
            _store_partial(part_o_ptr, part_ml_ptr, blk + 2, slots, h, r, row_ok, acc, m_i,
                           l_i, dequant, HKV, MG, D)  # fmt: skip
    if BPP > 3:
        if not MERGE:
            m_i = tl.full([R], -1.0e30, tl.float32)
            l_i = tl.zeros([R], tl.float32)
            acc = tl.zeros([R, D], tl.float32)
        m_i, l_i, acc = _block_attend(
            m_i, l_i, acc, q, qk_scale, q_pos, j3, new3, k_old3, v_old3, blk + 3, n_blocks,
            base, lo, past, qkv_ptr, qkv_stride, k_col, v_col, cos_sin_ptr, positions_ptr,
            prep_eps, scale_bf16, D, WINDOW, BLOCK, FUSED_PREP, APPLY_ROPE,
        )  # fmt: skip
        if not MERGE:
            _store_partial(part_o_ptr, part_ml_ptr, blk + 3, slots, h, r, row_ok, acc, m_i,
                           l_i, dequant, HKV, MG, D)  # fmt: skip
    if MERGE:
        _store_partial(part_o_ptr, part_ml_ptr, pid, slots, h, r, row_ok, acc, m_i, l_i,
                       dequant, HKV, MG, D)  # fmt: skip


def launch_split_bpp(
    qkv: torch.Tensor,
    kv_pool: torch.Tensor,
    block_tables: torch.Tensor,
    table_stride_kv: int,
    seq_lens: torch.Tensor,
    kv_scale_orig_quant: torch.Tensor,
    cos_sin: Optional[torch.Tensor],
    positions: Optional[torch.Tensor],
    prep_eps: float,
    q_scale: float,
    part_o: torch.Tensor,
    part_ml: torch.Tensor,
    num_splits: int,
    *,
    rows: int,
    reqs: int,
    num_q_heads: int,
    num_kv_heads: int,
    window: int,
    q_fp8: bool,
    fused_prep: bool,
    qkv_permuted: bool,
    enable_pdl: bool,
    blocks_per_program: int,
    merge: bool = False,
    max_registers: Optional[int] = None,
):
    """Launch ``_swa_split_bpp_kernel`` of a ``reqs``-sequence step into ``part_o`` / ``part_ml``.

    ``blocks_per_program`` 2..4 key blocks per program, ``ceil(num_splits /
    blocks_per_program)`` programs per head and row group, with the arguments the ops pass
    ``_swa_split_kernel`` (``blocks_per_program = 1`` is that kernel, which the ops launch
    themselves). ``cos_sin`` / ``positions`` are ``None`` without RoPE. ``merge`` is for
    measurements only (see the kernel); the ops never pass it. ``max_registers``: the compile's
    register cap per thread (``maxnreg``; register allocation only, the same instructions'
    results). Returns the compiled kernel.
    """
    rope = cos_sin is not None
    row_groups = reqs * triton.cdiv(rows * Q_PER_KV, ROWS_PER_PROGRAM)
    args = (
        qkv,
        qkv.stride(0),
        kv_pool,
        block_tables,
        table_stride_kv,
        seq_lens,
        kv_scale_orig_quant,
        cos_sin if rope else kv_scale_orig_quant,
        positions if rope else seq_lens,
        prep_eps,
        q_scale,
        part_o,
        part_ml,
        math.log2(math.e) / math.sqrt(HEAD_DIM),
        num_splits,
    )
    meta = dict(
        M=rows,
        HQ=num_q_heads,
        HKV=num_kv_heads,
        D=HEAD_DIM,
        P=kv_pool.shape[2],
        WINDOW=window,
        BLOCK=BLOCK_N,
        R=ROWS_PER_PROGRAM,
        Q_FP8=q_fp8,
        FUSED_PREP=fused_prep,
        QKV_PERMUTED=qkv_permuted,
        APPLY_ROPE=rope,
        LAUNCH_WITH_PDL=enable_pdl,
    )
    if reqs > 1:
        meta["REQS"] = reqs
    if max_registers is not None:
        meta["maxnreg"] = max_registers
    programs = triton.cdiv(num_splits, blocks_per_program)
    return _swa_split_bpp_kernel[(programs, num_kv_heads, row_groups)](
        *args,
        **meta,
        BPP=blocks_per_program,
        MERGE=merge,
        num_warps=NUM_WARPS,
        num_stages=NUM_STAGES,
        launch_pdl=enable_pdl,
    )


def check_blocks_per_program(
    blocks_per_program: int, split_max_registers: Optional[int] = None
) -> None:
    """Raise ValueError unless ``blocks_per_program`` is 1..``MAX_BLOCKS_PER_PROGRAM`` and
    ``split_max_registers`` is ``None`` or, with ``blocks_per_program`` > 1, a cap in
    ``[MIN_SPLIT_REGISTERS, MAX_SPLIT_REGISTERS]`` (the one-block kernel has no cap)."""
    if (
        isinstance(blocks_per_program, bool)
        or not isinstance(blocks_per_program, int)
        or not 1 <= blocks_per_program <= MAX_BLOCKS_PER_PROGRAM
    ):
        raise ValueError(
            f"swa_block takes 1..{MAX_BLOCKS_PER_PROGRAM} key blocks per split program, got "
            f"{blocks_per_program!r}"
        )
    if split_max_registers is None:
        return
    if (
        blocks_per_program == 1
        or isinstance(split_max_registers, bool)
        or not isinstance(split_max_registers, int)
        or not MIN_SPLIT_REGISTERS <= split_max_registers <= MAX_SPLIT_REGISTERS
    ):
        raise ValueError(
            f"swa_block's split register cap must be None or {MIN_SPLIT_REGISTERS}.."
            f"{MAX_SPLIT_REGISTERS} with 2..{MAX_BLOCKS_PER_PROGRAM} key blocks per split "
            f"program, got {split_max_registers!r} at {blocks_per_program!r}"
        )


@triton.jit
def _norm_gate_sum_of_squares(x):
    """``sum(x * x)`` of one 64-wide head in the built-in norm-gate kernel's add order.

    That kernel (4 warps, one element per thread) reduces with a butterfly
    across the 32 threads of a warp, thread-index bit 4 first, then joins the two warps
    holding the head: element ``32 w + 16 b4 + 8 b3 + 4 b2 + 2 b1 + b0`` is
    paired over ``b4``, ``b3``, ``b2``, ``b1``, ``b0``, then ``w``. Each size-2
    sum is one IEEE add, which commutes, so the result is that kernel's bits.
    """
    sq = tl.reshape(x * x, [2, 2, 2, 2, 2, 2])
    sq = tl.sum(sq, axis=1)  # b4
    sq = tl.sum(sq, axis=1)  # b3
    sq = tl.sum(sq, axis=1)  # b2
    sq = tl.sum(sq, axis=1)  # b1
    sq = tl.sum(sq, axis=1)  # b0
    return tl.sum(sq, axis=0)  # w


@triton.jit
def _swa_combine_kernel(
    part_o_ptr,
    part_ml_ptr,
    out_ptr,
    out_stride,
    gate_ptr,
    gate_token_stride,
    gate_head_stride,
    gate_eps,
    num_splits,
    M: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
    FUSED_GATE: tl.constexpr,
    LAUNCH_WITH_PDL: tl.constexpr,
    REQS: tl.constexpr = 1,
):
    G: tl.constexpr = HQ // HKV
    row = tl.program_id(0)  # token * G + query head within the KV group
    h = tl.program_id(1)
    if REQS > 1:
        # Request ``program_id(2)``'s partials, output rows and gate rows.
        req = tl.program_id(2)
        part_o_ptr += req * num_splits * HKV * M * G * D
        part_ml_ptr += req * num_splits * HKV * M * G * 2
        out_ptr += req * M * out_stride
        if FUSED_GATE:
            gate_ptr += req * M * gate_token_stride
    if LAUNCH_WITH_PDL:
        tl.extra.cuda.gdc_wait()
        if FUSED_GATE:
            # As the PDL norm-gate copy: the output projection may launch once
            # this grid has passed its wait.
            tl.extra.cuda.gdc_launch_dependents()
    sp = tl.arange(0, BLOCK_S)
    s_ok = sp < num_splits
    d = tl.arange(0, D)
    part = (sp * HKV + h) * (M * G) + row
    m_split = tl.load(part_ml_ptr + part * 2, mask=s_ok, other=-1.0e30)
    l_split = tl.load(part_ml_ptr + part * 2 + 1, mask=s_ok, other=0.0)
    m_max = tl.max(m_split, 0)
    w = tl.where(s_ok & (l_split > 0), tl.math.exp2(m_split - m_max), 0.0)
    den = tl.sum(w * l_split, 0)
    o = tl.load(part_o_ptr + part[:, None] * D + d[None, :], mask=s_ok[:, None], other=0.0)
    num = tl.sum(o * w[:, None], 0)
    t = row // G
    head = h * G + row % G
    attention = (num / den).to(tl.bfloat16)
    if FUSED_GATE:
        # The built-in _attention_norm_gate_kernel's statements on this head.
        x = attention.to(tl.float32)
        variance = _norm_gate_sum_of_squares(x) / D
        normed = (x * tl.rsqrt(variance + gate_eps)).to(tl.bfloat16)
        g = tl.load(gate_ptr + t * gate_token_stride + head * gate_head_stride + d).to(tl.float32)
        sigmoid = tl.sigmoid(g).to(tl.bfloat16)
        result = normed.to(tl.float32) * sigmoid.to(tl.float32)
        tl.store(out_ptr + t * out_stride + head * D + d, result)
    else:
        tl.store(out_ptr + t * out_stride + head * D + d, attention)


@triton.jit
def _fence_acq_rel_gpu(x):
    return tl.inline_asm_elementwise(
        "fence.acq_rel.gpu; mov.u32 $0, $1;", "=r,r", [x], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _rows_norm_gate_sum_of_squares(x, RM: tl.constexpr):
    """``_norm_gate_sum_of_squares`` of each row of ``[RM, 64]``, the same add tree per row."""
    sq = tl.reshape(x * x, [RM, 2, 2, 2, 2, 2, 2])
    sq = tl.sum(sq, axis=2)  # b4
    sq = tl.sum(sq, axis=2)  # b3
    sq = tl.sum(sq, axis=2)  # b2
    sq = tl.sum(sq, axis=2)  # b1
    sq = tl.sum(sq, axis=2)  # b0
    return tl.sum(sq, axis=1)  # w


@triton.jit
def _swa_one2_kernel(
    qkv_ptr,
    qkv_stride,
    pool_ptr,
    bt_ptr,
    bt_stride_kv,
    seq_len_ptr,
    scale_ptr,
    cos_sin_ptr,
    positions_ptr,
    prep_eps,
    q_scale,
    part_o_ptr,
    part_ml_ptr,
    sm_scale_log2,
    out_ptr,
    out_stride,
    gate_ptr,
    gate_token_stride,
    gate_head_stride,
    gate_eps,
    cnt_ptr,
    M: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    P: tl.constexpr,
    WINDOW: tl.constexpr,
    KEYS: tl.constexpr,
    S: tl.constexpr,
    SP: tl.constexpr,
    RM: tl.constexpr,
    Q_FP8: tl.constexpr,
    QKV_PERMUTED: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    LAUNCH_WITH_PDL: tl.constexpr,
    ABL: tl.constexpr = 0,  # codespell:ignore
    NM: tl.constexpr = 4,
):
    G: tl.constexpr = HQ // HKV
    R: tl.constexpr = 8 * G  # 64 query rows of one KV head: 8 token slots x 8 query heads
    PAGE: tl.constexpr = HKV * P * D
    s_id = tl.program_id(0)
    h = tl.program_id(1)
    req = tl.program_id(2)
    group = req * HKV + h
    qkv_ptr += req * M * qkv_stride
    bt_ptr += req * 2 * bt_stride_kv
    seq_len_ptr += req
    if APPLY_ROPE:
        positions_ptr += req * M
    out_ptr += req * M * out_stride
    gate_ptr += req * M * gate_token_stride
    part_o_ptr += group * S * R * D
    part_ml_ptr += group * S * R * 2
    d = tl.arange(0, D)
    q_stride = 2 * D
    k_col = 2 * HQ * D + h * D
    v_col = 2 * HQ * D + HKV * D + h * D
    if QKV_PERMUTED:
        q_stride = D
        k_col = HQ * D + h * D
        v_col = (HQ + HKV) * D + h * D

    # ---- before the wait: graph inputs, cached K/V (j < past), RoPE rows, the gate rows this program merges
    L = tl.load(seq_len_ptr)
    past = L - M
    lo = tl.maximum(past - WINDOW + 1, 0)
    base = (lo // 32) * 32
    j = base + s_id * KEYS + tl.arange(0, KEYS)
    live = j < L
    cached = (j >= lo) & (j < past) & live
    new = (j >= past) & live
    scale = tl.load(scale_ptr)
    scale_bf16 = scale.to(tl.bfloat16)
    dequant = 1.0 / scale
    page_k = tl.load(bt_ptr + j // P, mask=cached, other=0).to(tl.int64)
    page_v = tl.load(bt_ptr + bt_stride_kv + j // P, mask=cached, other=0).to(tl.int64)
    in_page = (h * P + j % P) * D
    k_old = tl.load(
        pool_ptr + (page_k * PAGE + in_page)[:, None] + d[None, :], mask=cached[:, None], other=0.0
    )
    v_old = tl.load(
        pool_ptr + (page_v * PAGE + in_page)[:, None] + d[None, :], mask=cached[:, None], other=0.0
    )
    holds_new = base + s_id * KEYS + KEYS > past
    tok = tl.arange(0, 16)
    tok_ok = tok < M
    write_ok = tok_ok & holds_new
    pos = past + tok
    w_page_k = tl.load(bt_ptr + pos // P, mask=write_ok, other=0).to(tl.int64)
    w_page_v = tl.load(bt_ptr + bt_stride_kv + pos // P, mask=write_ok, other=0).to(tl.int64)
    slot = (h * P + pos % P) * D
    r = tl.arange(0, R)
    t = r // G
    row_ok = t < M
    q_head = h * G + r % G
    new_row = j - past
    cos_q, sin_q = _rope_rows(cos_sin_ptr, positions_ptr, t, row_ok, APPLY_ROPE)
    cos_w, sin_w = _rope_rows(cos_sin_ptr, positions_ptr, tok, write_ok, APPLY_ROPE)

    if LAUNCH_WITH_PDL:
        # From here on the QKV projection (raw q/k/v and the gate, a strided view of it): the producer's output.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    k16 = tl.zeros([16, D], tl.bfloat16)
    v16 = tl.zeros([16, D], tl.bfloat16)
    if holds_new:
        k_w = _prep_rows(
            qkv_ptr,
            tok * qkv_stride,
            tl.zeros([16], tl.int32) + k_col,
            tok_ok,
            cos_w,
            sin_w,
            1.0,
            prep_eps,
            16,
            APPLY_ROPE,
        )
        v_w = tl.load(
            qkv_ptr + tok[:, None] * qkv_stride + v_col + d[None, :],
            mask=tok_ok[:, None],
            other=0.0,
        )
        k8 = _to_cache_fp8(k_w, scale_bf16)
        v8 = _to_cache_fp8(v_w, scale_bf16)
        tl.store(
            pool_ptr + (w_page_k * PAGE + slot)[:, None] + d[None, :], k8, mask=tok_ok[:, None]
        )
        tl.store(
            pool_ptr + (w_page_v * PAGE + slot)[:, None] + d[None, :], v8, mask=tok_ok[:, None]
        )
        k16 = tl.where(tok_ok[:, None], k8.to(tl.bfloat16), 0.0)
        v16 = tl.where(tok_ok[:, None], v8.to(tl.bfloat16), 0.0)

    if ABL >= 2:  # ablation: raw q, no prep  # codespell:ignore
        q = tl.load(
            qkv_ptr + t[:, None] * qkv_stride + (q_head * q_stride)[:, None] + d[None, :],
            mask=row_ok[:, None],
            other=0.0,
        )
    else:
        q = _prep_rows(
            qkv_ptr,
            t * qkv_stride,
            q_head * q_stride,
            row_ok,
            cos_q,
            sin_q,
            q_scale,
            prep_eps,
            R,
            APPLY_ROPE,
        )
    q = tl.where(row_ok[:, None], q, 0.0)
    qk_scale = sm_scale_log2 * dequant
    if Q_FP8:
        q = _to_cache_fp8(q, scale_bf16).to(tl.bfloat16)
        qk_scale = qk_scale * dequant
    k = k_old.to(tl.bfloat16)
    v = v_old.to(tl.bfloat16)
    if holds_new:
        onehot = ((new_row[:, None] == tok[None, :]) & new[:, None]).to(tl.bfloat16)  # [KEYS, 16]
        k_ins = tl.dot(onehot, k16)
        v_ins = tl.dot(onehot, v16)
        k = tl.where(new[:, None], k_ins.to(tl.bfloat16), k)
        v = tl.where(new[:, None], v_ins.to(tl.bfloat16), v)
    if ABL >= 3:  # ablation: no MMA / softmax work  # codespell:ignore
        sc = (
            tl.zeros([R, KEYS], tl.float32)
            + tl.sum(k.to(tl.float32), 1)[None, :] * 0.0
            + tl.sum(q.to(tl.float32), 1)[:, None] * 0.0
        )
    else:
        sc = tl.dot(q, tl.trans(k)) * qk_scale
    q_pos = past + t
    keep = (
        (j[None, :] <= q_pos[:, None]) & (j[None, :] >= lo) & (j[None, :] > q_pos[:, None] - WINDOW)
    )
    sc = tl.where(keep, sc, -float("inf"))
    m_i = tl.maximum(tl.full([R], -1.0e30, tl.float32), tl.max(sc, 1))
    p = tl.math.exp2(sc - m_i[:, None])
    l_i = tl.sum(p, 1)
    if ABL >= 3:  # codespell:ignore
        acc = (
            tl.zeros([R, D], tl.float32)
            + tl.sum(v.to(tl.float32), 0)[None, :] * 0.0
            + l_i[:, None] * 0.0
        )
    else:
        acc = tl.dot(p.to(tl.bfloat16), v)
    tl.store(part_o_ptr + (s_id * R + r)[:, None] * D + d[None, :], acc * dequant)
    tl.store(part_ml_ptr + (s_id * R + r) * 2, m_i)
    tl.store(part_ml_ptr + (s_id * R + r) * 2 + 1, l_i)

    if ABL >= 1:  # ablation: partial only, no barrier / merge / norm-gate  # codespell:ignore
        return
    # ---- arrive; the last NM arrivals of the group each merge 64 / NM rows once all S partials are stored
    _fence_acq_rel_gpu(tl.zeros([R], tl.int32))
    tl.debug_barrier()
    arrived = tl.atomic_add(cnt_ptr + group * 2, 1, sem="acq_rel", scope="gpu")
    if arrived >= S - NM:
        RM2: tl.constexpr = R // NM
        rm = (arrived - (S - NM)) * RM2 + tl.arange(0, RM2)
        rm_ok = (rm < R) & ((rm // G) < M)
        t_m = rm // G
        head_m = h * G + rm % G
        cur = tl.atomic_add(cnt_ptr + group * 2, 0, sem="acquire", scope="gpu")
        while cur < S:
            cur = tl.atomic_add(cnt_ptr + group * 2, 0, sem="acquire", scope="gpu")
        tl.debug_barrier()
        g = tl.load(
            gate_ptr
            + t_m[:, None] * gate_token_stride
            + head_m[:, None] * gate_head_stride
            + d[None, :],
            mask=rm_ok[:, None],
            other=0.0,
        )
        sp = tl.arange(0, SP)
        s_ok = sp < S
        pidx = sp[:, None] * R + rm[None, :]  # [SP, RM2]
        mm = tl.load(
            part_ml_ptr + pidx * 2,
            mask=s_ok[:, None] & rm_ok[None, :],
            other=-1.0e30,
            cache_modifier=".cg",
        )
        ll = tl.load(
            part_ml_ptr + pidx * 2 + 1,
            mask=s_ok[:, None] & rm_ok[None, :],
            other=0.0,
            cache_modifier=".cg",
        )
        m_max = tl.max(mm, 0)
        w = tl.where(s_ok[:, None] & (ll > 0), tl.math.exp2(mm - m_max[None, :]), 0.0)
        den = tl.sum(w * ll, 0)
        o = tl.load(
            part_o_ptr + pidx[:, :, None] * D + d[None, None, :],
            mask=(s_ok[:, None] & rm_ok[None, :])[:, :, None],
            other=0.0,
            cache_modifier=".cg",
        )
        num = tl.sum(o * w[:, :, None], 0)
        attention = (num / den[:, None]).to(tl.bfloat16)
        x = attention.to(tl.float32)
        variance = _rows_norm_gate_sum_of_squares(x, RM2) / D
        normed = (x * tl.rsqrt(variance + gate_eps)[:, None]).to(tl.bfloat16)
        sig = tl.sigmoid(g.to(tl.float32)).to(tl.bfloat16)
        res = normed.to(tl.float32) * sig.to(tl.float32)
        tl.store(
            out_ptr + t_m[:, None] * out_stride + head_m[:, None] * D + d[None, :],
            res.to(tl.bfloat16),
            mask=rm_ok[:, None],
        )
        left = tl.atomic_add(cnt_ptr + group * 2 + 1, 1, sem="acq_rel", scope="gpu")
        if left == NM - 1:
            tl.atomic_xchg(cnt_ptr + group * 2, 0, sem="relaxed", scope="gpu")
            tl.atomic_xchg(cnt_ptr + group * 2 + 1, 0, sem="relaxed", scope="gpu")


_ONE2_COUNTERS = {}


def _one2_counters(device: torch.device) -> Optional[torch.Tensor]:
    """The device's zeroed ``_swa_one2_kernel`` counters (each launch's mergers reset theirs), created on first use;
    ``None`` if it does not exist yet and a capture is running (never allocate inside a captured graph)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    buf = _ONE2_COUNTERS.get(index)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        buf = _ONE2_COUNTERS[index] = torch.zeros(4096, dtype=torch.int32, device=device)
    return buf


def max_blocks(window: int, rows: int, keys: int = BLOCK_N) -> int:
    """The most ``keys``-key tiles a ``window``-key step of ``rows`` rows can attend."""
    return triton.cdiv(window + rows - 2, keys) + 1


def long_splits(window: int, keys: int) -> int:
    """The key tiles ``split_keys=keys`` cuts a ``window``-key layer into, for any step."""
    return max_blocks(window, MAX_ROWS, keys)


def _check_split_keys(split_keys: int, blocks_per_program: int = 1) -> None:
    if split_keys != BLOCK_N and split_keys not in LONG_SPLIT_KEYS:
        raise ValueError(
            f"swa_block split_keys must be {BLOCK_N} or one of {LONG_SPLIT_KEYS}, got {split_keys}"
        )
    if split_keys != BLOCK_N and blocks_per_program > 1:
        # The multi-block programs own consecutive 32-key blocks; the long splits are one tile each.
        raise ValueError(
            f"swa_block split_keys {split_keys} runs one tile per program; got "
            f"blocks_per_program {blocks_per_program}"
        )


def gate_head_stride(gate: torch.Tensor) -> int:
    """The stride between heads of ``gate`` as the built-in norm-gate launch computes it."""
    return gate.stride(1) if gate.ndim == 3 else HEAD_DIM


class SwaBlockAttention(OpWrapper):
    """A sliding-window layer's decode attention block, with fewer launches, the same bits.

    With ``M`` rows (positions ``L - M .. L - 1``, ``L = seq_lens[0]``), ``H``
    query and ``G = H / 8`` KV heads of width 64:

    * ``fused_prep=False``: ``qkv`` is ``preattn_prep``'s fused operand
      ``[M, (H + 2G) * 64]`` and the result is ``paged_decode_attention``'s.
    * ``fused_prep=True``: ``qkv`` is the raw QKV projection
      ``[M, 2 (H + G) * 64]`` (checkpoint order, or ``qkv_permuted``), and the
      result is ``paged_decode_attention(preattn_prep(qkv, ...)[0], ...)``
      with ``cos_sin``, ``position_ids``, ``prep_eps``, ``q_scale`` as
      ``preattn_prep`` takes them (``cos_sin=None``: NoPE).
    * ``gate`` (``[M, H * 64]`` or a ``[M, H, 64]`` view, unit last stride):
      the result is additionally the built-in output norm-gate,
      ``bf16(rmsnorm(head, gate_eps)) * bf16(sigmoid(gate head))`` per head.

    The step's K/V are written into the paged FP8 cache in place, as
    ``paged_decode_attention`` writes them. Returns a fresh ``[M, H * 64]``
    BF16 tensor. Batch 1, one sequence.

    Fusion boundary: the QKV projection before, the output projection after.

    ``enable_pdl``: both kernels launch with programmatic dependent launch. The
    split kernel reads its graph inputs and the cached K/V before
    ``griddepcontrol.wait`` and the operand after it, then lets the combine
    launch; the combine waits and, with ``gate``, lets its dependent launch.

    ``blocks_per_program`` (1..4): key blocks per split program (see the module
    docstring); 1 is the one-block kernel, every value computes the same bits.
    ``split_max_registers`` (``None`` or, with 2..4 blocks, a register cap per thread):
    the split kernel's compile register cap, the same bits.
    ``split_keys`` (``LONG_SPLIT_KEYS``): ``num_splits`` tiles of that many cached
    keys (at least ``max_blocks(window, rows, split_keys)``, ``long_splits`` for any
    step) plus the step program, and a combine of ``num_splits + 1`` partials. The
    cache bytes are the same; the output is the same attention cut at other points.
    """

    ARCHS = frozenset({Arch.SM_107})

    note = """
    Metadata consumed: seq_lens[0], the sequence's K and V page ids, the
    positions (with fused_prep and RoPE), all on the device and read before
    griddepcontrol.wait; the layer's pool view; the FP8 KV scale. Call site:
    the target's sliding-window attention layers on decode steps of one
    sequence and at most 8 rows, under the swa_block fast path. Grids: split
    (ceil(num_splits / blocks_per_program), G, M*8/32), combine (M*8, G).

    blocks_per_program (1..4, default 1): key blocks per split program. 1 is
    the one-block kernel; 2..4, uncapped and under split_max_registers =
    SPLIT_REGISTER_CAP, are gated bit for bit against it (cache bytes,
    output, gated output, 1..4 sequences, window and page boundaries, a late
    PDL operand, CUDA-graph replays).

    Gated by its own tests, bit for bit against the chain it replaces
    (preattn_prep -> paged_decode_attention -> the built-in norm-gate kernel):
    KV cache bytes, attention output and gated output, at 1..8 rows across the
    window and page boundaries, eagerly and through CUDA-graph replays at
    changing contexts, behind a PDL predecessor that writes the operand late
    (the negative control); the PTX audit lists every global load before the
    wait and traces each to the seq_lens, block-table, pool, positions,
    cos/sin or scale parameter.

    Loud preconditions (ValueError): those of paged_decode_attention and, with
    fused_prep, of preattn_prep; a sliding window (window > 0); num_splits >=
    the window's largest block count; with gate, a BF16 [M, H*64] or
    [M, H, 64] gate of unit last stride.

    Not certified: full (window 0) attention, more than one sequence, head
    width other than 64, a query/KV head ratio other than 8.
    """

    def __call__(
        self,
        qkv: torch.Tensor,
        kv_pool: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        kv_scale_orig_quant: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        window: int,
        num_splits: int,
        q_fp8: bool = False,
        fused_prep: bool = False,
        cos_sin: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        prep_eps: float = 0.0,
        q_scale: float = 1.0,
        qkv_permuted: bool = False,
        gate: Optional[torch.Tensor] = None,
        gate_eps: float = 0.0,
        enable_pdl: bool = False,
        blocks_per_program: int = 1,
        split_max_registers: Optional[int] = None,
        split_keys: int = BLOCK_N,
    ) -> torch.Tensor:
        check_blocks_per_program(blocks_per_program, split_max_registers)
        _check_split_keys(split_keys, blocks_per_program)
        rows = qkv.shape[0]
        page = kv_pool.shape[2] if kv_pool.dim() == 4 else 0
        width = (2 if fused_prep else 1) * (num_q_heads + num_kv_heads) * HEAD_DIM
        if not fused_prep:
            width += num_kv_heads * HEAD_DIM
        if (
            qkv.dtype != torch.bfloat16
            or qkv.dim() != 2
            or qkv.stride(-1) != 1
            or qkv.shape[1] != width
            or num_q_heads != Q_PER_KV * num_kv_heads
            or not 1 <= rows <= MAX_ROWS
            or kv_pool.dtype != torch.float8_e4m3fn
            or kv_pool.dim() != 4
            or tuple(kv_pool.shape[1:]) != (num_kv_heads, page, HEAD_DIM)
            or not kv_pool.is_contiguous()
            or page & (page - 1) != 0
            or block_tables.dtype != torch.int32
            or block_tables.dim() != 2
            or block_tables.shape[0] != 2
            or block_tables.stride(-1) != 1
            or seq_lens.dtype != torch.int32
            or kv_scale_orig_quant.dtype != torch.float32
            or window <= 0
            or num_splits < max_blocks(window, rows, split_keys)
        ):
            raise ValueError(
                "swa_block takes BF16 qkv [1..8, "
                + ("2 (H + G) * 64" if fused_prep else "(H + 2G) * 64")
                + "] with H = 8 G, an FP8 E4M3 pool [pages, G, P, 64] (P a power of two), an int32 "
                "[2, pages] block table, int32 seq_lens, an fp32 scale, a sliding window and at least "
                f"one split per key block; got qkv {qkv.dtype} {tuple(qkv.shape)}, H={num_q_heads} "
                f"G={num_kv_heads}, pool {kv_pool.dtype} {tuple(kv_pool.shape)}, table "
                f"{block_tables.dtype} {tuple(block_tables.shape)}, seq_lens {seq_lens.dtype}, scale "
                f"{kv_scale_orig_quant.dtype}, window {window}, splits {num_splits} (need "
                f"{max_blocks(window, rows, split_keys) if window > 0 else 'a window'})"
            )
        rope = fused_prep and cos_sin is not None
        positions = None
        if rope:
            positions = position_ids.reshape(-1)
            if (
                positions.numel() != rows
                or cos_sin.dtype != torch.float32
                or cos_sin.dim() != 3
                or tuple(cos_sin.shape[1:]) != (2, HEAD_DIM // 2)
                or not cos_sin.is_contiguous()
            ):
                raise ValueError(
                    f"swa_block RoPE needs one position per row and a contiguous fp32 "
                    f"[max_positions, 2, {HEAD_DIM // 2}] table, got {positions.numel()} positions "
                    f"for {rows} rows and a {cos_sin.dtype} {tuple(cos_sin.shape)} table"
                )
        if gate is not None and (
            gate.dtype != torch.bfloat16
            or gate.ndim not in (2, 3)
            or gate.stride(-1) != 1
            or gate.shape[0] != rows
            or gate.numel() != rows * num_q_heads * HEAD_DIM
            or (gate.ndim == 3 and gate.shape[-1] != HEAD_DIM)
        ):
            raise ValueError(
                f"swa_block's gate must be BF16 [rows, H * {HEAD_DIM}] or [rows, H, {HEAD_DIM}] "
                f"with unit last stride, got {gate.dtype} {tuple(gate.shape)}"
            )
        if _SWA_CL8 == "all" and _cl8_eligible(
            qkv,
            kv_pool,
            num_q_heads,
            num_kv_heads,
            window,
            rows,
            q_fp8,
            fused_prep,
            gate,
            cos_sin,
            position_ids,
            4,
        ):
            fn = _cl8_function(qkv.device, rope and positions.dtype == torch.int64, 4)
            if fn is not None:
                out = torch.empty(
                    (rows, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device
                )
                return _cl8_launch(
                    fn,
                    qkv,
                    kv_pool,
                    block_tables.unsqueeze(0) if block_tables.dim() == 2 else block_tables,
                    seq_lens,
                    kv_scale_orig_quant,
                    cos_sin,
                    positions,
                    prep_eps,
                    q_scale,
                    gate,
                    gate_eps,
                    out,
                    qkv_permuted,
                    enable_pdl,
                    rope,
                )
        if (
            _CL8_TEP8_FAST_ONE_REQUEST
            and _CL8_EXACT
            and int(seq_lens.numel()) == 1
            and _cl8_eligible(
                qkv,
                kv_pool,
                num_q_heads,
                num_kv_heads,
                window,
                rows,
                q_fp8,
                fused_prep,
                gate,
                cos_sin,
                position_ids,
                2,
            )
        ):
            # TEP8 one-request step on swa_cl8f (cl8_tep8_fast_one_request): order-only vs split / combine below.
            pos64 = rope and positions.dtype == torch.int64
            fn = _cl8_function(qkv.device, pos64, 2, fast_rs=CL8_TEP8_ONE_REQUEST_RS)
            if fn is not None:
                if (1, "one-request") not in _CL8_TEP8_LOGGED:
                    _CL8_TEP8_LOGGED.add((1, "one-request"))
                    _cl8_log(
                        "[musespark_open] swa_block CL8 (TEP8): decode steps of 1 request run swa_cl8f "
                        f"(RS {CL8_TEP8_ONE_REQUEST_RS}: grid 8 x {2 * CL8_TEP8_ONE_REQUEST_RS} x 1)"
                    )
                out = torch.empty(
                    (rows, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device
                )
                return _cl8_launch(
                    fn,
                    qkv,
                    kv_pool,
                    block_tables.unsqueeze(0) if block_tables.dim() == 2 else block_tables,
                    seq_lens,
                    kv_scale_orig_quant,
                    cos_sin,
                    positions,
                    prep_eps,
                    q_scale,
                    gate,
                    gate_eps,
                    out,
                    qkv_permuted,
                    enable_pdl,
                    rope,
                    False,
                    False,
                    CL8_TEP8_ONE_REQUEST_RS,
                )
        out = torch.empty((rows, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device)
        group_rows = rows * Q_PER_KV
        long = split_keys != BLOCK_N
        num_parts = num_splits + 1 if long else num_splits
        part_o = torch.empty(
            (num_parts * num_kv_heads * group_rows, HEAD_DIM),
            dtype=torch.float32,
            device=qkv.device,
        )
        part_ml = torch.empty(
            (num_parts * num_kv_heads * group_rows, 2), dtype=torch.float32, device=qkv.device
        )
        if blocks_per_program > 1:
            launch_split_bpp(
                qkv, kv_pool, block_tables, block_tables.stride(0), seq_lens, kv_scale_orig_quant,
                cos_sin if rope else None, positions, prep_eps, q_scale, part_o, part_ml,
                num_splits, rows=rows, reqs=1, num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads, window=window, q_fp8=q_fp8, fused_prep=fused_prep,
                qkv_permuted=qkv_permuted, enable_pdl=enable_pdl,
                blocks_per_program=blocks_per_program, max_registers=split_max_registers,
            )  # fmt: skip
        else:
            _swa_split_kernel[(num_parts, num_kv_heads, triton.cdiv(group_rows, ROWS_PER_PROGRAM))](
                qkv,
                qkv.stride(0),
                kv_pool,
                block_tables,
                block_tables.stride(0),
                seq_lens,
                kv_scale_orig_quant,
                cos_sin if rope else kv_scale_orig_quant,
                positions if rope else seq_lens,
                prep_eps,
                q_scale,
                part_o,
                part_ml,
                math.log2(math.e) / math.sqrt(HEAD_DIM),
                num_splits,
                0,
                0,
                16,
                M=rows,
                HQ=num_q_heads,
                HKV=num_kv_heads,
                D=HEAD_DIM,
                P=page,
                WINDOW=window,
                BLOCK=split_keys,
                R=ROWS_PER_PROGRAM,
                Q_FP8=q_fp8,
                FUSED_PREP=fused_prep,
                QKV_PERMUTED=qkv_permuted,
                APPLY_ROPE=rope,
                LAUNCH_WITH_PDL=enable_pdl,
                STEP_PROGRAM=long,
                num_warps=NUM_WARPS,
                num_stages=NUM_STAGES,
                launch_pdl=enable_pdl,
            )
        _swa_combine_kernel[(group_rows, num_kv_heads)](
            part_o,
            part_ml,
            out,
            out.stride(0),
            out if gate is None else gate,
            0 if gate is None else gate.stride(0),
            0 if gate is None else gate_head_stride(gate),
            gate_eps,
            num_parts,
            M=rows,
            HQ=num_q_heads,
            HKV=num_kv_heads,
            D=HEAD_DIM,
            BLOCK_S=triton.next_power_of_2(num_parts),
            FUSED_GATE=gate is not None,
            LAUNCH_WITH_PDL=enable_pdl,
            num_warps=LONG_SPLIT_COMBINE_WARPS if long else 4,
            launch_pdl=enable_pdl,
        )
        return out

    def reference(
        self,
        qkv: torch.Tensor,
        kv_pool: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        kv_scale_orig_quant: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        window: int,
        num_splits: int,
        q_fp8: bool = False,
        fused_prep: bool = False,
        cos_sin: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        prep_eps: float = 0.0,
        q_scale: float = 1.0,
        qkv_permuted: bool = False,
        gate: Optional[torch.Tensor] = None,
        gate_eps: float = 0.0,
        enable_pdl: bool = False,
        blocks_per_program: int = 1,
        split_max_registers: Optional[int] = None,
        split_keys: int = BLOCK_N,
    ) -> torch.Tensor:
        """The three references in sequence: ``preattn_prep``'s (with ``fused_prep``), then
        ``paged_decode_attention``'s (which writes the step's rows into ``kv_pool``), then the
        norm-gate in float64 between its BF16 rounding points (with ``gate``).

        ``num_splits``, ``enable_pdl``, ``blocks_per_program``, ``split_max_registers``
        and ``split_keys`` change how the op is cut and launched, not what it computes,
        and are ignored here.
        """
        if fused_prep:
            rope = cos_sin is not None
            qkv, _ = _preattn_prep.reference(
                qkv,
                cos_sin,
                position_ids if rope else None,
                num_q_heads,
                num_kv_heads,
                prep_eps,
                q_scale,
                qkv_permuted,
            )
        out = _paged_decode_attention.reference(
            qkv,
            kv_pool,
            block_tables,
            seq_lens,
            kv_scale_orig_quant,
            num_q_heads,
            num_kv_heads,
            window,
            num_splits,
            q_fp8,
        )
        if gate is None:
            return out
        rows = out.shape[0]
        x = out.reshape(rows, num_q_heads, HEAD_DIM).double()
        normed = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + gate_eps)).to(torch.bfloat16)
        g = gate.reshape(rows, num_q_heads, HEAD_DIM).double()
        sigmoid = torch.sigmoid(g).to(torch.bfloat16)
        gated = (normed.double() * sigmoid.double()).to(torch.bfloat16)
        return gated.reshape(rows, num_q_heads * HEAD_DIM)

    def is_valid(
        self,
        qkv: torch.Tensor,
        kv_pool: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        kv_scale_orig_quant: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        window: int,
        num_splits: int,
        q_fp8: bool = False,
        fused_prep: bool = False,
        cos_sin: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        prep_eps: float = 0.0,
        q_scale: float = 1.0,
        qkv_permuted: bool = False,
        gate: Optional[torch.Tensor] = None,
        gate_eps: float = 0.0,
        enable_pdl: bool = False,
        blocks_per_program: int = 1,
        split_max_registers: Optional[int] = None,
        split_keys: int = BLOCK_N,
    ) -> None:
        """What the kernels take and answer wrongly with no error: those of
        ``paged_decode_attention`` (a context shorter than the step, a block table too short, page
        ids outside the pool) and, with RoPE, a position outside the table."""
        rows = qkv.shape[0]
        length = int(seq_lens[0])
        page = kv_pool.shape[2]
        if length < rows:
            raise ValueError(f"seq_lens[0] = {length} is shorter than the step's {rows} rows")
        pages = (length + page - 1) // page
        if block_tables.shape[1] < pages:
            raise ValueError(
                f"a [2, {block_tables.shape[1]}] block table cannot address {length} keys "
                f"of {page}-token pages"
            )
        lo = max(length - rows - window + 1, 0) if window > 0 else 0
        used = block_tables[:, lo // page : pages]
        if used.numel() and (int(used.min()) < 0 or int(used.max()) >= kv_pool.shape[0]):
            raise ValueError(
                f"page ids [{int(used.min())}, {int(used.max())}] outside the {kv_pool.shape[0]}-page pool"
            )
        if fused_prep and cos_sin is not None and position_ids is not None and position_ids.numel():
            low, high = int(position_ids.min()), int(position_ids.max())
            if low < 0 or high >= cos_sin.shape[0]:
                raise ValueError(
                    f"positions [{low}, {high}] outside the RoPE table of {cos_sin.shape[0]}"
                )


swa_block_attention = SwaBlockAttention()


#: Sequences one multi-request call takes: a TP4 decode step of up to four requests.
MULTI_MAX_REQUESTS = 4
#: Sequences a multi-request call takes at 4 KV heads on a decode step of five or more
#: requests (``batch_swa_block``): the same split programs, ``2 * sequences`` row groups per
#: split. Above it the trtllm-gen FMHA is faster (latency x waves of the split grid).
BATCH_MAX_REQUESTS = 8


class SwaBlockMultiAttention(OpWrapper):
    """``swa_block_attention`` of a decode step of several sequences, in the same two launches.

    ``qkv`` holds ``B = seq_lens.numel()`` sequences of ``M = rows / B`` rows each,
    request-major (rows ``b M .. b M + M - 1`` are sequence ``b``'s, at positions
    ``seq_lens[b] - M .. seq_lens[b] - 1``); ``block_tables`` is ``[B, 2, pages]`` (each
    sequence's K and V page ids, the TRT-LLM table's layout); ``position_ids`` and ``gate``
    are per row in the same order. Row block ``b`` of the result, and every cache byte the
    call writes for sequence ``b``, is what ``swa_block_attention`` computes for that
    sequence alone, bit for bit: each program is a one-sequence program of the same kernel
    on its sequence's rows, length, page ids, positions and partials (the kernels' ``REQS``
    axis; ``REQS = 1`` is the one-sequence build, unchanged).

    Fusion boundary, PDL and pre-wait loads: as ``swa_block_attention``; ``blocks_per_program``,
    ``split_max_registers`` and ``split_keys`` as there.

    At 4 KV heads up to ``MULTI_MAX_REQUESTS`` sequences on the ``wide_swa_block`` path, and
    up to ``BATCH_MAX_REQUESTS`` on ``batch_swa_block``'s steps of five or more requests, which
    take the split kernels (the one-cluster and ONE2 builds keep their 2..4-sequence range).
    ``prefetch`` (optional) is a tensor whose bytes the split grid asks the L2 to fetch: each
    program issues one ``cp.async.bulk.prefetch.L2`` of an equal slice after its wait, as the
    multi-request decode prep does for the o_proj weight it no longer preps on those steps
    (the multi-block programs issue none). It changes no value.
    """

    ARCHS = frozenset({Arch.SM_107})

    note = """
    Metadata consumed: seq_lens[0..B), each sequence's K and V page ids, the
    positions (with fused_prep and RoPE), all on the device and read before
    griddepcontrol.wait; the layer's pool view; the FP8 KV scale. Call site:
    the target's sliding-window attention layers on TP4 decode steps of 2..4
    sequences of equal row count (each request's spec-decoding verify), under
    the wide_swa_block fast path. Grids: split (ceil(num_splits /
    blocks_per_program), G, B*ceil(M*8/32)), combine (M*8, G, B).

    Gated by its own tests, bit for bit against swa_block_attention of each
    sequence alone (cache bytes and output), eagerly and through CUDA-graph
    replays at changing contexts.

    Loud preconditions (ValueError): those of swa_block_attention per sequence;
    2..8 sequences at 4 KV heads, rows a multiple of their number, at most 8 rows
    each; an int32 [B, 2, pages] block table whose sequence stride is two rows;
    contiguous seq_lens and positions; a contiguous, 16-byte aligned prefetch
    tensor of a multiple of 16 bytes.

    Not certified: sequences of different row counts, more than 8 sequences at
    4 KV heads.
    """

    def __call__(
        self,
        qkv: torch.Tensor,
        kv_pool: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        kv_scale_orig_quant: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        window: int,
        num_splits: int,
        q_fp8: bool = False,
        fused_prep: bool = False,
        cos_sin: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        prep_eps: float = 0.0,
        q_scale: float = 1.0,
        qkv_permuted: bool = False,
        gate: Optional[torch.Tensor] = None,
        gate_eps: float = 0.0,
        enable_pdl: bool = False,
        blocks_per_program: int = 1,
        split_max_registers: Optional[int] = None,
        split_keys: int = BLOCK_N,
        prefetch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        check_blocks_per_program(blocks_per_program, split_max_registers)
        _check_split_keys(split_keys, blocks_per_program)
        total = qkv.shape[0]
        reqs = seq_lens.numel()
        rows = total // reqs if reqs else 0
        page = kv_pool.shape[2] if kv_pool.dim() == 4 else 0
        width = (2 if fused_prep else 1) * (num_q_heads + num_kv_heads) * HEAD_DIM
        if not fused_prep:
            width += num_kv_heads * HEAD_DIM
        if (
            # ONE2 lifts the cap to 8 at TEP8 (2 KV heads), and CL8's TEP8 build to its
            # _CL8_TEP8_MAX_REQUESTS, as kernels/swa_block/attention.py's caller does; 4 KV heads
            # take 2..4, and 5..BATCH_MAX_REQUESTS under batch_swa_block.
            not 2
            <= reqs
            <= (
                (reqs if _t5o2.in_band(reqs, num_kv_heads) else cl8_tep8_requests())
                if num_kv_heads == 2
                else BATCH_MAX_REQUESTS
            )
            or rows * reqs != total
            or not 1 <= rows <= MAX_ROWS
            or qkv.dtype != torch.bfloat16
            or qkv.dim() != 2
            or qkv.stride(-1) != 1
            or qkv.shape[1] != width
            or num_q_heads != Q_PER_KV * num_kv_heads
            or kv_pool.dtype != torch.float8_e4m3fn
            or kv_pool.dim() != 4
            or tuple(kv_pool.shape[1:]) != (num_kv_heads, page, HEAD_DIM)
            or not kv_pool.is_contiguous()
            or page & (page - 1) != 0
            or block_tables.dtype != torch.int32
            or block_tables.dim() != 3
            or tuple(block_tables.shape[:2]) != (reqs, 2)
            or block_tables.stride(-1) != 1
            or block_tables.stride(0) != 2 * block_tables.stride(1)
            or seq_lens.dtype != torch.int32
            or not seq_lens.is_contiguous()
            or kv_scale_orig_quant.dtype != torch.float32
            or window <= 0
            or num_splits < max_blocks(window, rows, split_keys)
        ):
            raise ValueError(
                f"swa_block_multi takes 2..{BATCH_MAX_REQUESTS} sequences of 1..{MAX_ROWS} rows "
                "each, request-major BF16 qkv [B * M, "
                + ("2 (H + G) * 64" if fused_prep else "(H + 2G) * 64")
                + "] with H = 8 G, an FP8 E4M3 pool [pages, G, P, 64] (P a power of two), an int32 "
                "[B, 2, pages] block table of sequence stride two rows, contiguous int32 seq_lens "
                "[B], an fp32 scale, a sliding window and at least one split per key block; got "
                f"qkv {qkv.dtype} {tuple(qkv.shape)}, {reqs} sequences, H={num_q_heads} "
                f"G={num_kv_heads}, pool {kv_pool.dtype} {tuple(kv_pool.shape)}, table "
                f"{block_tables.dtype} {tuple(block_tables.shape)} strides "
                f"{tuple(block_tables.stride())}, seq_lens {seq_lens.dtype}, scale "
                f"{kv_scale_orig_quant.dtype}, window {window}, splits {num_splits}"
            )
        rope = fused_prep and cos_sin is not None
        positions = None
        if rope:
            positions = position_ids.reshape(-1)
            if (
                positions.numel() != total
                or not positions.is_contiguous()
                or cos_sin.dtype != torch.float32
                or cos_sin.dim() != 3
                or tuple(cos_sin.shape[1:]) != (2, HEAD_DIM // 2)
                or not cos_sin.is_contiguous()
            ):
                raise ValueError(
                    f"swa_block_multi RoPE needs one contiguous position per row and a contiguous "
                    f"fp32 [max_positions, 2, {HEAD_DIM // 2}] table, got {positions.numel()} "
                    f"positions for {total} rows and a {cos_sin.dtype} {tuple(cos_sin.shape)} table"
                )
        if gate is not None and (
            gate.dtype != torch.bfloat16
            or gate.ndim not in (2, 3)
            or gate.stride(-1) != 1
            or gate.shape[0] != total
            or gate.numel() != total * num_q_heads * HEAD_DIM
            or (gate.ndim == 3 and gate.shape[-1] != HEAD_DIM)
        ):
            raise ValueError(
                f"swa_block_multi's gate must be BF16 [rows, H * {HEAD_DIM}] or "
                f"[rows, H, {HEAD_DIM}] with unit last stride, got {gate.dtype} {tuple(gate.shape)}"
            )
        if _t5o2.in_band(reqs, num_kv_heads):
            # tp4attn O2 at TEP8 (MUSESPARK_OPEN_SM107_TEP8_SWA_KF_T5_O2): TEP8 steps of R_MIN..R_MAX requests (above every served
            # TEP8 block path) on the overlapped two-head swa_t5 HKV 2 build. The caller routed the step here
            # (kernels/swa_block/attention.py) and multi_request_prep_append stood down.
            from . import swa_t5_kernel as _t5k
            from . import swa_t5_o2 as _o2

            pos64 = rope and positions.dtype == torch.int64
            o2_why = None
            if not fused_prep or gate is None or not q_fp8 or window != 2048 or page != BLOCK_N:
                o2_why = (
                    f"call not swa_t5-eligible (fused_prep {fused_prep}, gate {gate is not None}, q_fp8 {q_fp8}, "
                    f"window {window}, page {page})"
                )
            else:
                o2_why = _t5k.ineligible(
                    qkv, gate, rows, rope, pos64, qkv_permuted, num_q_heads, num_kv_heads
                )
            if o2_why is None and _KF_T5 and reqs <= _KF_T5_O2_BDDF_MAX:
                # The in-band steps up to BDDF_MAX requests on swa_t5 bddf (grid 4 x 2 x reqs) instead of O2 HKV 2:
                # the same call (eligibility checked above), BITWISE vs O2 at 17..23 requests. O2 when bddf is not compiled
                # (capture).
                t5_fn = _t5k.t5_function(qkv.device)
                if t5_fn is not None:
                    out = torch.empty(
                        (total, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device
                    )
                    _t5k.launch(
                        t5_fn,
                        qkv,
                        kv_pool,
                        block_tables,
                        seq_lens,
                        kv_scale_orig_quant,
                        cos_sin,
                        positions,
                        prep_eps,
                        q_scale,
                        gate,
                        gate_eps,
                        out,
                        enable_pdl,
                    )
                    if ("bddf", reqs) not in _T5O2_LOGGED:
                        _T5O2_LOGGED.add(("bddf", reqs))
                        _cl8_log(
                            f"[musespark_open] swa_block bddf band: TEP8 decode steps of {reqs} requests run swa_t5 bddf "
                            f"(grid 4 x 2 x {reqs}; O2 band {_t5o2.BAND[0]}-{_t5o2.BAND[1]}, bddf to {_KF_T5_O2_BDDF_MAX})"
                        )
                    return out
            if o2_why is None:
                o2_fn = _o2.o2_function(qkv.device, 2)
                if o2_fn is not None:
                    if ("on", reqs) not in _T5O2_LOGGED:
                        _T5O2_LOGGED.add(("on", reqs))
                        _cl8_log(
                            f"[musespark_open] swa_block swa_t5o2_tep8: TEP8 decode steps of {reqs} requests run swa_t5 O2 HKV 2 "
                            f"(grid 4 x 1 x {reqs}, prep + append + attention + norm-gate in one launch; band "
                            f"{_t5o2.BAND[0]}-{_t5o2.BAND[1]}; cubin {o2_fn[6]}; ORDER-ONLY vs the served chain)"
                        )
                    out = torch.empty(
                        (total, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device
                    )
                    if _t5o2.TAIL and reqs > _t5o2.ONE_WAVE:
                        # SWA_ONEWAVE OT: O2 on the first ONE_WAVE requests (one wave), the served bddf on the rest (one # codespell:ignore
                        # wave); per-request slices of every per-request input (rows, table, lengths, positions, gate, out).
                        k, kr = _t5o2.ONE_WAVE, _t5o2.ONE_WAVE * rows
                        bddf_fn = _t5k.t5_function(qkv.device)
                        if bddf_fn is None:
                            raise RuntimeError(
                                "swa_t5o2_tep8 tail: the bddf build is not compiled before this capture"
                            )
                        if ("tail", reqs) not in _T5O2_LOGGED:
                            _T5O2_LOGGED.add(("tail", reqs))
                            _cl8_log(
                                f"[musespark_open] swa_block swa_t5o2_tep8 TAIL: {reqs}-request TEP8 decode steps run O2 on {k} "
                                f"requests + swa_t5 bddf on {reqs - k} (two launches, bitwise to bddf)"
                            )
                        from . import swa_t5_otc as _otc

                        if _otc.ENABLED and reqs <= _otc.OTC_MAX:
                            # SWA_OTC: O2 as the o2otc build (triggers at entry, flags QKV done) + the tail as
                            # swa_t5_otc (1-CTA launches on the SMs O2's clusters leave free, concurrently with O2; BITWISE
                            # vs bddf); the same per-request slices.
                            otc_fn = _otc.otc_function(qkv.device)
                            if otc_fn is None:
                                raise RuntimeError(
                                    "swa_t5o2_tep8 OTC: the swa_t5_otc build is not compiled before this capture"
                                )
                            _otc.launch_o2(
                                otc_fn,
                                qkv[:kr],
                                kv_pool,
                                block_tables[:k],
                                seq_lens[:k],
                                kv_scale_orig_quant,
                                cos_sin,
                                positions[:kr] if positions is not None else None,
                                prep_eps,
                                q_scale,
                                gate[:kr],
                                gate_eps,
                                out[:kr],
                                enable_pdl,
                            )
                            if ("otc", reqs) not in _T5O2_LOGGED:
                                _T5O2_LOGGED.add(("otc", reqs))
                                _cl8_log(
                                    f"[musespark_open] swa_block OTC: {reqs}-request TEP8 decode steps run O2 on {k} "
                                    f"requests + swa_t5_otc on {reqs - k} concurrently (cubin {otc_fn[5]}, bitwise to bddf)"
                                )
                            _otc.launch(
                                otc_fn,
                                qkv[kr:],
                                kv_pool,
                                block_tables[k:],
                                seq_lens[k:],
                                kv_scale_orig_quant,
                                cos_sin,
                                positions[kr:] if positions is not None else None,
                                prep_eps,
                                q_scale,
                                gate[kr:],
                                gate_eps,
                                out[kr:],
                                enable_pdl,
                            )
                            return out
                        _o2.launch(
                            o2_fn,
                            qkv[:kr],
                            kv_pool,
                            block_tables[:k],
                            seq_lens[:k],
                            kv_scale_orig_quant,
                            cos_sin,
                            positions[:kr] if positions is not None else None,
                            prep_eps,
                            q_scale,
                            gate[:kr],
                            gate_eps,
                            out[:kr],
                            enable_pdl,
                        )
                        _t5k.launch(
                            bddf_fn,
                            qkv[kr:],
                            kv_pool,
                            block_tables[k:],
                            seq_lens[k:],
                            kv_scale_orig_quant,
                            cos_sin,
                            positions[kr:] if positions is not None else None,
                            prep_eps,
                            q_scale,
                            gate[kr:],
                            gate_eps,
                            out[kr:],
                            enable_pdl,
                        )
                        return out
                    _o2.launch(
                        o2_fn,
                        qkv,
                        kv_pool,
                        block_tables,
                        seq_lens,
                        kv_scale_orig_quant,
                        cos_sin,
                        positions,
                        prep_eps,
                        q_scale,
                        gate,
                        gate_eps,
                        out,
                        enable_pdl,
                    )
                    return out
                o2_why = "the O2 HKV 2 build is not compiled (capture)"
            if ("off", reqs, o2_why) not in _T5O2_LOGGED:
                _T5O2_LOGGED.add(("off", reqs, o2_why))
                _cl8_log(
                    f"[musespark_open] swa_block swa_t5o2_tep8: a {reqs}-request TEP8 step fell back ({o2_why})",
                    error=True,
                )
            raise ValueError(
                f"swa_block_multi: a {reqs}-request TEP8 step reached the block for swa_t5o2_tep8 and O2 cannot take it ({o2_why}); "
                "no other block path takes more than 16 sequences at 2 KV heads"
            )
        if (
            _SWA_CL8 in ("1", "all")
            and reqs <= MULTI_MAX_REQUESTS
            and _cl8_eligible(
                qkv,
                kv_pool,
                num_q_heads,
                num_kv_heads,
                window,
                rows,
                q_fp8,
                fused_prep,
                gate,
                cos_sin,
                position_ids,
                4,
            )
        ):
            fn = _cl8_function(qkv.device, rope and positions.dtype == torch.int64, 4)
            if fn is not None:
                out = torch.empty(
                    (total, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device
                )
                return _cl8_launch(
                    fn,
                    qkv,
                    kv_pool,
                    block_tables,
                    seq_lens,
                    kv_scale_orig_quant,
                    cos_sin,
                    positions,
                    prep_eps,
                    q_scale,
                    gate,
                    gate_eps,
                    out,
                    qkv_permuted,
                    enable_pdl,
                    rope,
                )
        if (
            cl8_tep8_takes(reqs)
            and page == BLOCK_N
            and _cl8_eligible(
                qkv,
                kv_pool,
                num_q_heads,
                num_kv_heads,
                window,
                rows,
                q_fp8,
                fused_prep,
                gate,
                cos_sin,
                position_ids,
                2,
            )
        ):
            # The one-cluster SWA block at TEP8 (``cl8_tep8``), on
            # cl8_tep8_min_requests..cl8_tep8_max_requests sequences (5..8 by default).
            pos64 = rope and positions.dtype == torch.int64
            if _KF_T5 and reqs >= _KF_T5_MIN_REQUESTS:
                if not torch.cuda.is_current_stream_capturing():
                    # keep the served builds compiled for the steps swa_t5 does not take
                    _cl8_function(qkv.device, pos64, num_kv_heads)
                t5_out = _kf_t5_try(
                    qkv,
                    kv_pool,
                    block_tables,
                    seq_lens,
                    kv_scale_orig_quant,
                    cos_sin,
                    positions,
                    prep_eps,
                    q_scale,
                    gate,
                    gate_eps,
                    qkv_permuted,
                    enable_pdl,
                    rope,
                    pos64,
                    reqs,
                    rows,
                    num_q_heads,
                    num_kv_heads,
                )
                if t5_out is not None:
                    return t5_out
            fn = _cl8_function(qkv.device, pos64, num_kv_heads)
            wide = False
            if fn is not None and cl8_tep8_wide_takes(reqs):
                # One cluster per request over both KV heads (swa_cl8w), the same bits; swa_cl8 when
                # a capture finds it not compiled.
                wide_fn = _cl8_function(qkv.device, pos64, num_kv_heads, wide=True)
                if wide_fn is not None:
                    fn, wide = wide_fn, True
            two_cta = False
            if fn is not None and not wide and cl8_tep8_two_cta_takes(reqs):
                # The two-CTA-per-SM build of swa_cl8 (the same bits); swa_cl8 when a capture finds it not compiled.
                two_fn = _cl8_function(qkv.device, pos64, num_kv_heads, two_cta=True)
                if two_fn is not None:
                    fn, two_cta = two_fn, True
            fast2 = False
            if (
                fn is not None
                and two_cta
                and _CL8_TEP8_FAST
                and _CL8_TEP8_FAST_TWO_CTA
                and (not _CL8_TEP8_FAST_MAX_REQUESTS or reqs <= _CL8_TEP8_FAST_MAX_REQUESTS)
            ):
                # f2: swa_cl8f two CTAs per SM (the same bits); the two-CTA swa_cl8 when a capture finds it not compiled.
                f2_fn = _cl8_function(qkv.device, pos64, num_kv_heads, two_cta=True, fast2=True)
                if f2_fn is not None:
                    fn, fast2 = f2_fn, True
            fast_rs = 0
            if (
                fn is not None
                and not wide
                and not two_cta
                and _CL8_TEP8_FAST
                and (not _CL8_TEP8_FAST_MAX_REQUESTS or reqs <= _CL8_TEP8_FAST_MAX_REQUESTS)
            ):
                # swa_cl8f (the same bits); swa_cl8 when a capture finds it not compiled.
                rs = cl8_tep8_fast_rs(reqs)
                fast_fn = _cl8_function(qkv.device, pos64, num_kv_heads, fast_rs=rs)
                if fast_fn is not None:
                    fn, fast_rs = fast_fn, rs
            if fn is not None:
                if (reqs, wide, two_cta, fast_rs, fast2) not in _CL8_TEP8_LOGGED:
                    _CL8_TEP8_LOGGED.add((reqs, wide, two_cta, fast_rs, fast2))
                    if fast2:
                        _cl8_log(
                            f"[musespark_open] swa_block CL8 (TEP8): decode steps of {reqs} requests run swa_cl8f two "
                            f"CTAs per SM (f2, RS 1: grid 8 x {num_kv_heads} x {reqs})"
                        )
                    if fast_rs:
                        _cl8_log(
                            f"[musespark_open] swa_block CL8 (TEP8): decode steps of {reqs} requests run swa_cl8f "
                            f"(RS {fast_rs}: grid 8 x {num_kv_heads * fast_rs} x {reqs})"
                        )
                    if two_cta and not fast2:
                        _cl8_log(
                            f"[musespark_open] swa_block CL8 (TEP8): decode steps of {reqs} requests run the "
                            "two-CTA-per-SM swa_cl8 build (cl8_tep8_two_cta_min_requests "
                            f"{_CL8_TEP8_TWO_CTA_MIN_REQUESTS})"
                        )
                    _cl8_log(
                        f"[musespark_open] swa_block CL8 (TEP8): decode steps of {reqs} requests "
                        f"run the one-cluster SWA block (grid 8 x {1 if wide else num_kv_heads} x {reqs}, band "
                        f"{_CL8_TEP8_MIN_REQUESTS}-{_CL8_TEP8_MAX_REQUESTS}"
                        + (
                            f"; swa_cl8w: one cluster per request over both KV heads from "
                            f"{_CL8_TEP8_WIDE_MIN_REQUESTS} requests)"
                            if wide
                            else ")"
                        )
                    )
                out = torch.empty(
                    (total, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device
                )
                launched = _cl8_launch(
                    fn,
                    qkv,
                    kv_pool,
                    block_tables,
                    seq_lens,
                    kv_scale_orig_quant,
                    cos_sin,
                    positions,
                    prep_eps,
                    q_scale,
                    gate,
                    gate_eps,
                    out,
                    qkv_permuted,
                    enable_pdl,
                    rope,
                    wide,
                    two_cta,
                    max(fast_rs, 1),
                )
                if fast2 and _F2_SHADOW and not torch.cuda.is_current_stream_capturing():
                    _f2_shadow(
                        out,
                        qkv,
                        kv_pool,
                        block_tables,
                        seq_lens,
                        kv_scale_orig_quant,
                        cos_sin,
                        positions,
                        prep_eps,
                        q_scale,
                        gate,
                        gate_eps,
                        qkv_permuted,
                        enable_pdl,
                        rope,
                        pos64,
                        num_kv_heads,
                        reqs,
                    )
                return launched
        if reqs > _ONE2_MAX_REQUESTS:
            # 9..16 sequences are CL8's alone (cl8_tep8_max_requests): the split / ONE2 builds
            # below are not certified there, and the caller routes them here only when CL8 is
            # ready (cl8_tep8_ready).
            raise ValueError(
                f"swa_block_multi: a step of {reqs} sequences reached the block without the TEP8 "
                "CL8 build (it takes 9+ sequences only through CL8)"
            )
        pf_base, pf_bytes, pf_chunk = 0, 0, 16
        if prefetch is not None:
            pf_bytes = prefetch.numel() * prefetch.element_size()
            if not (
                prefetch.is_cuda
                and prefetch.is_contiguous()
                and prefetch.data_ptr() % 16 == 0
                and pf_bytes % 16 == 0
            ):
                raise ValueError(
                    "swa_block_multi prefetches a contiguous, 16-byte aligned CUDA tensor of a "
                    f"multiple of 16 bytes, got {tuple(prefetch.shape)} {prefetch.dtype} at "
                    f"{prefetch.data_ptr():#x}"
                )
        out = torch.empty((total, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device)
        group_rows = rows * Q_PER_KV
        long = split_keys != BLOCK_N
        num_parts = num_splits + 1 if long else num_splits
        if prefetch is not None:
            programs = num_parts * num_kv_heads * reqs * triton.cdiv(group_rows, ROWS_PER_PROGRAM)
            pf_base = prefetch.data_ptr()
            pf_chunk = ((pf_bytes + programs - 1) // programs + 15) // 16 * 16
        sms = None
        if _SWA_PREP_SPLIT or _SWA_ONE2:
            index = (
                qkv.device.index if qkv.device.index is not None else torch.cuda.current_device()
            )
            sms = _SM_COUNT.get(index)
            if sms is None:
                sms = _SM_COUNT[index] = torch.cuda.get_device_properties(
                    index
                ).multi_processor_count
        # The split grid (with split_keys, the long tiles and the step program); prep_split
        # applies only where it takes more than one wave.
        multi_wave = sms is not None and (
            num_parts * num_kv_heads * reqs * triton.cdiv(group_rows, ROWS_PER_PROGRAM)
            > _SPLIT_CTAS_PER_SM * sms
        )
        if (
            _SWA_ONE2
            and fused_prep
            and gate is not None
            and (
                (num_kv_heads == 4 and 2 <= reqs <= MULTI_MAX_REQUESTS)
                or (num_kv_heads == 2 and MULTI_MAX_REQUESTS < reqs <= _ONE2_MAX_REQUESTS)
            )
            and page == BLOCK_N
            and rows <= MAX_ROWS
        ):
            counters = _one2_counters(qkv.device)
            programs = triton.cdiv(max_blocks(window, rows) * BLOCK_N, _ONE2_KEYS)
            groups = reqs * num_kv_heads
            if counters is not None and 2 * groups <= counters.numel() and programs >= 4:
                part_o = torch.empty(
                    (groups * programs * 64, HEAD_DIM), dtype=torch.float32, device=qkv.device
                )
                part_ml = torch.empty(
                    (groups * programs * 64, 2), dtype=torch.float32, device=qkv.device
                )
                options = {"maxnreg": 128} if programs * groups > sms else {}
                _swa_one2_kernel[(programs, num_kv_heads, reqs)](
                    qkv,
                    qkv.stride(0),
                    kv_pool,
                    block_tables,
                    block_tables.stride(1),
                    seq_lens,
                    kv_scale_orig_quant,
                    cos_sin if rope else kv_scale_orig_quant,
                    positions if rope else seq_lens,
                    prep_eps,
                    q_scale,
                    part_o,
                    part_ml,
                    math.log2(math.e) / math.sqrt(HEAD_DIM),
                    out,
                    out.stride(0),
                    gate,
                    gate.stride(0),
                    gate_head_stride(gate),
                    gate_eps,
                    counters,
                    M=rows,
                    HQ=num_q_heads,
                    HKV=num_kv_heads,
                    D=HEAD_DIM,
                    P=page,
                    WINDOW=window,
                    KEYS=_ONE2_KEYS,
                    S=programs,
                    SP=triton.next_power_of_2(programs),
                    RM=4,
                    Q_FP8=q_fp8,
                    QKV_PERMUTED=qkv_permuted,
                    APPLY_ROPE=rope,
                    LAUNCH_WITH_PDL=enable_pdl,
                    # 16 mergers of 4 rows at TEP8 5..8 sequences (-0.8 us per layer at 8 sequences
                    # in a standalone benchmark; same bits).
                    NM=16 if num_kv_heads == 2 else 4,
                    num_warps=8,
                    num_stages=1,
                    launch_pdl=enable_pdl,
                    **options,
                )
                return out
        if _SWA_PREP_SPLIT and multi_wave and fused_prep:
            prepped, prep_gate = _preattn_prep(
                qkv,
                cos_sin if rope else None,
                positions if rope else None,
                num_q_heads,
                num_kv_heads,
                prep_eps,
                q_scale,
                qkv_permuted,
                enable_pdl=enable_pdl,
                trigger_at_entry=True,
            )
            return self(
                prepped,
                kv_pool,
                block_tables,
                seq_lens,
                kv_scale_orig_quant,
                num_q_heads,
                num_kv_heads,
                window,
                num_splits,
                q_fp8,
                fused_prep=False,
                gate=None if gate is None else prep_gate,
                gate_eps=gate_eps,
                enable_pdl=enable_pdl,
                split_keys=split_keys,
                prefetch=prefetch,
            )
        part_o = torch.empty(
            (reqs * num_parts * num_kv_heads * group_rows, HEAD_DIM),
            dtype=torch.float32,
            device=qkv.device,
        )
        part_ml = torch.empty(
            (reqs * num_parts * num_kv_heads * group_rows, 2),
            dtype=torch.float32,
            device=qkv.device,
        )
        if blocks_per_program > 1:
            launch_split_bpp(
                qkv, kv_pool, block_tables, block_tables.stride(1), seq_lens, kv_scale_orig_quant,
                cos_sin if rope else None, positions, prep_eps, q_scale, part_o, part_ml,
                num_splits, rows=rows, reqs=reqs, num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads, window=window, q_fp8=q_fp8, fused_prep=fused_prep,
                qkv_permuted=qkv_permuted, enable_pdl=enable_pdl,
                blocks_per_program=blocks_per_program, max_registers=split_max_registers,
            )  # fmt: skip
        else:
            _swa_split_kernel[
                (num_parts, num_kv_heads, reqs * triton.cdiv(group_rows, ROWS_PER_PROGRAM))
            ](
                qkv,
                qkv.stride(0),
                kv_pool,
                block_tables,
                block_tables.stride(1),
                seq_lens,
                kv_scale_orig_quant,
                cos_sin if rope else kv_scale_orig_quant,
                positions if rope else seq_lens,
                prep_eps,
                q_scale,
                part_o,
                part_ml,
                math.log2(math.e) / math.sqrt(HEAD_DIM),
                num_splits,
                pf_base,
                pf_bytes,
                pf_chunk,
                M=rows,
                HQ=num_q_heads,
                HKV=num_kv_heads,
                D=HEAD_DIM,
                P=page,
                WINDOW=window,
                BLOCK=split_keys,
                R=ROWS_PER_PROGRAM,
                Q_FP8=q_fp8,
                FUSED_PREP=fused_prep,
                QKV_PERMUTED=qkv_permuted,
                APPLY_ROPE=rope,
                LAUNCH_WITH_PDL=enable_pdl,
                REQS=reqs,
                STEP_PROGRAM=long,
                PREFETCH=prefetch is not None,
                PF_LANES=NUM_WARPS * 32,
                num_warps=NUM_WARPS,
                num_stages=NUM_STAGES,
                launch_pdl=enable_pdl,
            )
        _swa_combine_kernel[(group_rows, num_kv_heads, reqs)](
            part_o,
            part_ml,
            out,
            out.stride(0),
            out if gate is None else gate,
            0 if gate is None else gate.stride(0),
            0 if gate is None else gate_head_stride(gate),
            gate_eps,
            num_parts,
            M=rows,
            HQ=num_q_heads,
            HKV=num_kv_heads,
            D=HEAD_DIM,
            BLOCK_S=triton.next_power_of_2(num_parts),
            FUSED_GATE=gate is not None,
            LAUNCH_WITH_PDL=enable_pdl,
            REQS=reqs,
            num_warps=LONG_SPLIT_COMBINE_WARPS if long else 4,
            launch_pdl=enable_pdl,
        )
        return out

    def reference(
        self,
        qkv: torch.Tensor,
        kv_pool: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        kv_scale_orig_quant: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        window: int,
        num_splits: int,
        q_fp8: bool = False,
        fused_prep: bool = False,
        cos_sin: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        prep_eps: float = 0.0,
        q_scale: float = 1.0,
        qkv_permuted: bool = False,
        gate: Optional[torch.Tensor] = None,
        gate_eps: float = 0.0,
        enable_pdl: bool = False,
        blocks_per_program: int = 1,
        split_max_registers: Optional[int] = None,
        split_keys: int = BLOCK_N,
        prefetch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``swa_block_attention.reference`` of each sequence alone, rows concatenated."""
        reqs = seq_lens.numel()
        rows = qkv.shape[0] // reqs
        positions = position_ids.reshape(-1) if position_ids is not None else None
        outs = []
        for b in range(reqs):
            sl = slice(b * rows, (b + 1) * rows)
            outs.append(
                swa_block_attention.reference(
                    qkv[sl],
                    kv_pool,
                    block_tables[b],
                    seq_lens[b : b + 1],
                    kv_scale_orig_quant,
                    num_q_heads,
                    num_kv_heads,
                    window,
                    num_splits,
                    q_fp8,
                    fused_prep,
                    cos_sin,
                    positions[sl] if positions is not None else None,
                    prep_eps,
                    q_scale,
                    qkv_permuted,
                    gate[sl] if gate is not None else None,
                    gate_eps,
                )
            )
        return torch.cat(outs)

    def is_valid(
        self,
        qkv: torch.Tensor,
        kv_pool: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        kv_scale_orig_quant: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        window: int,
        num_splits: int,
        q_fp8: bool = False,
        fused_prep: bool = False,
        cos_sin: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        prep_eps: float = 0.0,
        q_scale: float = 1.0,
        qkv_permuted: bool = False,
        gate: Optional[torch.Tensor] = None,
        gate_eps: float = 0.0,
        enable_pdl: bool = False,
        blocks_per_program: int = 1,
        split_max_registers: Optional[int] = None,
        split_keys: int = BLOCK_N,
        prefetch: Optional[torch.Tensor] = None,
    ) -> None:
        """``swa_block_attention.is_valid`` of each sequence, and no page written by two of them."""
        reqs = seq_lens.numel()
        rows = qkv.shape[0] // reqs
        positions = position_ids.reshape(-1) if position_ids is not None else None
        page = kv_pool.shape[2]
        written = set()
        for b in range(reqs):
            sl = slice(b * rows, (b + 1) * rows)
            swa_block_attention.is_valid(
                qkv[sl],
                kv_pool,
                block_tables[b],
                seq_lens[b : b + 1],
                kv_scale_orig_quant,
                num_q_heads,
                num_kv_heads,
                window,
                num_splits,
                q_fp8,
                fused_prep,
                cos_sin,
                positions[sl] if positions is not None else None,
            )
            length = int(seq_lens[b])
            first, last = (length - rows) // page, (length - 1) // page
            for kv in range(2):
                pages = set(block_tables[b, kv, first : last + 1].tolist())
                if pages & written:
                    raise ValueError(f"sequence {b} writes a page another sequence writes")
                written |= pages


swa_block_multi_attention = SwaBlockMultiAttention()
