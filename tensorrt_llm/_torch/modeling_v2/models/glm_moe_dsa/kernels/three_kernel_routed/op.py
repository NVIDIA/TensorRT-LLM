# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""routed_experts: GLM-5.2's routed experts of one TP rank for up to 8 rows in one CuTe DSL
kernel (routing from the top-k ids, FC1 + SwiGLU + NVFP4 requantization, FC2 + finalize): the K2
kernel of the three-kernel MoE block.

    weights = prepare_weights(gate, up, down, a1g, a1u, a2)        # once per layer
    out = routed_experts(x, x_sf, topk_ids, topk_weights, weights, out)

* One token bucket of 8 columns: a call with T <= 8 rows computes every column of the bucket
  (the columns from T on are zero). The tensors of a call have T rows: the kernel reads no row
  from T on (they need not exist, and nothing has to be zero-filled) and stores no output row
  from T on.
* Graph capturable: no host synchronization, no allocation and no copy
  to the device after the first call per configuration (which compiles the kernel and makes
  the workspace and the work-split table); launches on torch.cuda.current_stream() with
  programmatic dependent launch. A captured launch holds the tensors' addresses, the row count
  and the weights' ``a2max``: every tensor of the call must stay alive and in place for the replays.
* What the caller guarantees about the tensors:
  - x: contiguous, 16-byte aligned (it is loaded by TMA); x_sf: contiguous, 4-byte aligned;
    topk_ids / topk_weights: contiguous. The weights and their scales: contiguous, 128-byte
    aligned.
  - All of them stay valid and unchanged from the launch until the kernel has ended (the
    weights and their scalars are read from the launch on, whatever the readiness
    mode; see Readiness for the ids, the routing weights and the activations).
  - The ids of a token are distinct.
  - out is not read. Row t < T is stored at out.data_ptr() + t * out_row_stride elements, H
    elements, and nothing else is written: out.data_ptr() is 8-byte aligned and out_row_stride
    a multiple of 4 elements for BF16 (8-byte stores). Every 8-byte word of those rows is
    stored exactly once per call, by a plain store, with its final value, also when the rank
    has no active expert (zeros); no stored BF16 element is -0.0, so no 32-bit word of a row
    is 0x80000000 and no 8-byte word has 0x80000000 as its upper half: a reader that polls
    rows marked empty with such words (another kernel's exchange rows, e.g. this rank's slots
    of multicast rows [T, ranks, H] with out_row_stride = ranks * H) sees a word change exactly
    once. The rows must be empty before the kernel's activations are ready (they are stored
    after that gate only), and whoever polls them must not wait for rows from T on. FP32 output
    is stored 4 bytes at a time and keeps -0.0.
* Readiness. The ids / routing weights and the activations have separate readiness inputs:
  - hoist=True (default): topk_ids / topk_weights are read when the kernel launches, and every
    expert weight that fits the shared memory is loaded at once; x, x_sf, the workspace and the
    output are touched only after griddepcontrol.wait. The ids and weights must therefore be
    visible GPU-wide when the kernel launches: their producer must have completed, or fenced
    its stores before triggering its dependents. Every warp of every CTA derives its work from
    its own CTA's read of the ids, so CTAs that read different ids wait on each other forever.
  - hoist=False: everything is read after griddepcontrol.wait (no preload).
  - ids_ready=(int32 tensor, tag) and / or x_ready=(int32 tensor, tag): the kernel polls word 0
    of the tensor until it equals the tag, instead of relying on the launch / on
    griddepcontrol.wait. The writer must make the data visible GPU-wide before the word
    (stores, fence.acq_rel.gpu, then the word), must not let the word keep an old call's tag,
    and "x ready" must imply that every earlier kernel using this workspace or ``out`` is done.
  - x_ready=(int32 tensor, tag, n): the activations are ready when each of words 0 .. n - 1
    holds the tag (one word per writer, each stored behind that writer's own data and fence:
    the head kernel's ``x_ready`` words); the kernel polls them together.
  - ids_packed=True (with ids_ready): the tensor of ids_ready holds the routing itself, one
    int32 word per [token, k]: the expert id in bits 0-9, the routing weight's BF16 bits in
    bits 10-25 and the tag (1 .. 63) in bits 26-31, each word stored whole (the head kernel's
    ``route_idw``). The kernel polls the T * 8 words until all carry the tag and takes
    ids and weights from them: no tag word, no fence; topk_ids / topk_weights are not read.
    w_late=True (with ids_packed): the words of ids_ready carry id and tag only (weight bits
    zero; the head's ``route_ids``) and topk_ids holds the words with the weights (id, weight
    bits, tag; ``route_idw``): the kernel routes and loads expert weights from ids_ready alone
    and polls the T * 8 words of topk_ids where it takes the routing weights (for the pairs' factors), and
    only on a rank with an active expert. A word must not keep the tag of an earlier call
    when the call's kernel may look at it: a call's tag differs from the tag of every earlier
    call whose words still stand in its T rows.
* Compiled once per (device and its architecture, shared memory per CTA and grid, local
  experts, token bucket, output dtype, PDL, hoist, readiness mode, kernel
  setting, fold_wref); call warmup() before capturing so no compilation happens
  inside capture. ``fold_boost_log2`` and ``a2max`` are launch arguments: no new kernel.
* Weight layout: the kernel's own, built by ``prepare_weights`` from the logical per-expert
  ``(codes, block scales)`` pairs ``gate`` [E, I, H / 2], ``up`` [E, I, H / 2] and ``down``
  [E, H, I / 2] (the pairs the staircase's layout is built from): FC1 [E, 2 I, H / 2] with the
  rows of every 128-row block as four groups of [16 gate rows, 16 up rows], FC2 [E, H, I / 2]
  with the hidden channels as rows, both with their E4M3 scales in the 128x4 layout.
* Requantization of FC1's results (see kernel.py). What depends on the (expert, token) pair
  is folded into the activations before they are quantized, as
  c = (a2[e] / a2max) * (w[t, e] / wref[t]) * 2^k, and the output row of token t is
  ((a2max / 2^k) * wref[t]) * (FC2's sum).
  - ``fold_wref=True`` (default): wref[t] is the largest |w| of token t among its experts on
    this rank, so that a token's heaviest pair is quantized at the scale of its unweighted
    activations (times a2[e] / a2max and the boost). False: wref = 1.
  - ``fold_boost_log2`` = k (default 0): SwiGLU is unbounded, so no k is safe whatever the
    data; with the staircase's scalars the unweighted activations u * g * sigmoid(g) already
    sit inside E4M3's range (a1u carries FC2's input scale), and c <= 2^k. A scale beyond 448
    is stored as 448 and its block's values clip.
  - ``fold_wref=False, fold_boost_log2=0`` (``UNSCALED_FOLD``) is c = (a2[e] / a2max) * w
    and the output a2max * (FC2's sum).
  ``fold_boost_log2_used`` returns the k of the last call on a workspace.
* Kernel setting: the activations' scales staged from one copy in shared memory, 8
  shared-memory stages and 2 MMA warps (``DEFAULT_SETTING``; the K3 kernel's, measured best on B200 at 8
  tokens). ``extra=DERIVED_SETTING`` selects the scales staged from the MMA warps' registers
  with as many stages as the device's shared memory holds. The two settings sum FC1 in
  different orders: their outputs agree to the rounding of the sums, not bitwise. Four epilogue
  warps (512 threads a CTA with the default setting). Where a device's shared memory does not
  hold 8 stages the kernel takes the largest count the MMA warps divide, which is another order
  of the sums.
* Grid: 2-CTA clusters, one CTA per SM, on all the SMs the device gives to 2-CTA clusters at
  once (``cutlass.utils.HardwareInfo.get_max_active_clusters(2)``, read once per device) but
  RESERVED_SMS; grid_ctas overrides. Clusters that cannot be resident with the others run as a
  second wave that the others wait for (see kernel.py): where SMs are held by another kernel
  for the whole step, pass a grid_ctas that leaves them out. The shared memory a CTA may use is
  the device architecture's (``cutlass.memory.get_smem_capacity_in_bytes``).
* Workspace: one per (device, local experts, bucket, grid), shared by all layers on a stream.
  It needs no per-call reset (every CTA of the grid adds one to its own call counter per call;
  flags and published words carry that generation). Two of these kernels must not run
  concurrently on the same workspace, and every kernel that shares a workspace must launch the
  same grid. ``workspace_of`` returns it: after a call, ``act`` [active expert, token, I / 2]
  holds FC1's requantized results (packed E2M1) of the call's active experts in ascending
  order of their local index, and ``act_sf`` [active expert, I / 64, 512] their E4M3 block
  scales (the scale of token t and columns 16 c .. 16 c + 15 is byte (c % 4) + 16 t of the
  512-byte atom c // 4). A kernel with ``act_words`` (see kernel.py) leaves them as tagged
  words in ``act_words`` instead; ``act`` and ``act_sf`` of the workspace then decode those
  (``decode_act_words``), so a reader finds the last call's results under the same names.
* out: BF16 [T, H] or FP32 [T, H], deterministic (fixed summation order); this rank's partial
  sum. BF16 is stored 8 bytes at a time, -0.0 as +0.0; a 128-row hidden tile is stored by one
  CTA.
"""

import threading
from typing import NamedTuple, Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils
import torch
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import Float32, Int32

from .kernel import BOOST_LOG2_MAX, PROF_SLOTS, SF_ATOM, SF_VEC, SmallMoeNvfp4Kernel, assign_table

BUCKETS = (8,)
TOP_K = 8
# SMs left free by default (one cluster): a CTA's shared memory leaves no room for a second
# one on its SM, so the cluster that would land on the SM of a still-running PDL predecessor
# starts only when that kernel exits, and everything waits for it.
RESERVED_SMS = 2
# The kernel setting the op launches with, and the one derived from the device's shared memory
# (pass it as ``extra``): see the module docstring.
DEFAULT_SETTING = dict(act_sf=True, stages=8, n_mma=2)
DERIVED_SETTING = dict(act_sf=False, stages=0, n_mma=0)
# The fold without a reference weight and without a boost (keyword arguments of a call).
UNSCALED_FOLD = dict(fold_wref=False, fold_boost_log2=0)
_lock = threading.Lock()
_kernels = {}
_workspaces = {}
_devices = {}


class RoutedWeights(NamedTuple):
    """A layer's experts as the kernel reads them (``prepare_weights``)."""

    w1: torch.Tensor  # [E, 2 I, H / 2] uint8: FC1, [16 gate rows, 16 up rows] groups
    w1_sf: torch.Tensor  # [E, 2 I, H / 16] uint8: FC1's E4M3 scales, 128x4 layout
    w2: torch.Tensor  # [E, H, I / 2] uint8: FC2, hidden channels as rows
    w2_sf: torch.Tensor  # [E, H, I / 16] uint8: FC2's E4M3 scales, 128x4 layout
    a1: torch.Tensor  # [2, E] float32: FC1's scale of the gate rows, of the up rows
    a2: torch.Tensor  # [E] float32: FC2's scale
    global_sf: torch.Tensor  # [1] float32: the scale FC2's input is quantized with (1)
    a2max: float  # the largest a2 (a host number: no read of the device per call)


def swizzle_sf(scales: torch.Tensor) -> torch.Tensor:
    """[..., M, KS] scale bytes (row m, scale column kk; M % 128 == 0, KS % 4 == 0) in the 128x4
    layout, same shape: the scale of row m and column kk is byte
    (m // 128) * (KS / 4 * 512) + (kk // 4) * 512 + (m % 32) * 16 + ((m % 128) // 32) * 4 + kk % 4."""
    *b, m, ks = scales.shape
    assert m % 128 == 0 and ks % 4 == 0
    v = scales.reshape(*b, m // 128, 4, 32, ks // 4, 4)
    nb = len(b)
    perm = list(range(nb)) + [nb + 0, nb + 3, nb + 2, nb + 1, nb + 4]
    return v.permute(*perm).contiguous().reshape(*b, m, ks)


def _gate_up_rows(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """[E, I, C] gate and up rows as [E, 2 I, C]: intermediate column j has its gate row at
    32 * (j // 16) + j % 16 and its up row 16 rows behind it."""
    e, i, c = gate.shape
    return torch.stack([gate.view(e, i // 16, 16, c), up.view(e, i // 16, 16, c)], dim=2).reshape(
        e, 2 * i, c
    )


def prepare_weights(
    gate: Tuple[torch.Tensor, torch.Tensor],
    up: Tuple[torch.Tensor, torch.Tensor],
    down: Tuple[torch.Tensor, torch.Tensor],
    a1g: torch.Tensor,
    a1u: torch.Tensor,
    a2: torch.Tensor,
    global_sf: float = 1.0,
) -> RoutedWeights:
    """A layer's experts in the kernel's layout, from the logical per-expert pairs.

    gate / up: (codes [E, I, H / 2] uint8, block scales [E, I, H / 16] E4M3 bytes, row-major) of
    FC1's gate rows (the SwiGLU's sigmoid branch) and up rows; down: (codes [E, H, I / 2], block
    scales [E, H, I / 16]) of FC2. Codes are packed E2M1, element 2 i in the low nibble of byte i.
    a1g / a1u / a2 [E]: the scales of FC1's gate rows, of its up rows and of FC2 (the
    staircase's ``output1_scale_gate_scalar``, ``output1_scale_scalar``,
    ``output2_scale_scalar``). Reads ``a2`` on the host once (``a2max``)."""
    gc, gs = gate
    uc, us = up
    dc, ds = down
    e, inter, hc = gc.shape
    hidden = 2 * hc
    assert gc.dtype == torch.uint8 and uc.shape == gc.shape and inter % 64 == 0
    assert (
        gs.numel() * gs.element_size() == e * inter * (hidden // SF_VEC)
        and us.numel() == gs.numel()
    )
    assert dc.shape == (e, hidden, inter // 2) and hidden % 128 == 0
    assert ds.numel() * ds.element_size() == e * hidden * (inter // SF_VEC)
    gs = gs.contiguous().view(torch.uint8).view(e, inter, hidden // SF_VEC)
    us = us.contiguous().view(torch.uint8).view(e, inter, hidden // SF_VEC)
    ds = ds.contiguous().view(torch.uint8).view(e, hidden, inter // SF_VEC)
    w1 = _gate_up_rows(gc, uc).contiguous()
    w1_sf = swizzle_sf(_gate_up_rows(gs, us))
    w2 = dc.contiguous().clone() if dc.data_ptr() % 128 else dc.contiguous()
    w2_sf = swizzle_sf(ds)
    a1 = torch.stack([a1g.float().reshape(e), a1u.float().reshape(e)]).contiguous()
    a2 = a2.float().reshape(e).contiguous()
    gsf = torch.full((1,), float(global_sf), dtype=torch.float32, device=gc.device)
    for t in (w1, w1_sf, w2, w2_sf):
        assert t.is_contiguous() and t.data_ptr() % 128 == 0
    return RoutedWeights(w1, w1_sf, w2, w2_sf, a1, a2, gsf, float(a2.max().item()))


def route_words(
    topk_ids: torch.Tensor, topk_weights: Optional[torch.Tensor], tag: int
) -> torch.Tensor:
    """The routing as packed words (``ids_packed``): int32 [T, K], the expert id in bits 0-9, the
    BF16 bits of the weight in bits 10-25 (zero without ``topk_weights``: the id words of
    ``w_late``) and the tag in bits 26-31. A host helper for tests and for callers without the
    head kernel."""
    assert 1 <= tag <= 63
    w = topk_ids.to(torch.int64) & 0x3FF
    if topk_weights is not None:
        bits = (
            topk_weights.to(torch.bfloat16).contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
        )
        w = w | (bits << 10)
    w = w | (tag << 26)
    return torch.where(w >= 2**31, w - 2**32, w).to(torch.int32).contiguous()


def token_bucket(T: int) -> int:
    for b in BUCKETS:
        if T <= b:
            return b
    raise ValueError(f"routed_experts handles at most {BUCKETS[-1]} rows, got {T}")


def _smem_capacity(major: int, minor: int) -> int:
    """Shared memory per CTA of an architecture (the CuTe DSL's table)."""
    try:
        from cutlass.memory import get_smem_capacity_in_bytes
    except ImportError:
        from cutlass.utils import get_smem_capacity_in_bytes
    return int(get_smem_capacity_in_bytes(f"sm_{major}{minor}"))


def device_info(device) -> dict:
    """What the kernel's configuration takes from a device, read once per device: its
    ``capability`` (major, minor), ``sms``, the shared memory a CTA may use (``smem_bytes``) and
    the 2-CTA clusters it hosts at once (``clusters2``; 0 when the query fails). The cluster
    query goes through ``cutlass.utils.HardwareInfo``, so it sees what is patched into that
    class before the first call for the device; ``reset_device_info`` forgets the devices."""
    dev = _device(device)
    info = _devices.get(dev.index)
    if info is None:
        with _lock:
            info = _devices.get(dev.index)
            if info is None:
                major, minor = torch.cuda.get_device_capability(dev)
                with torch.cuda.device(dev):
                    torch.empty(1, device=dev)  # (the query needs the device's CUDA context)
                    try:
                        clusters2 = int(
                            cutlass.utils.HardwareInfo(dev.index).get_max_active_clusters(2)
                        )
                    except (RuntimeError, ValueError):
                        clusters2 = 0
                info = dict(
                    capability=(major, minor),
                    sms=torch.cuda.get_device_properties(dev).multi_processor_count,
                    smem_bytes=_smem_capacity(major, minor),
                    clusters2=clusters2,
                )
                _devices[dev.index] = info
    return info


def reset_device_info() -> None:
    """Forget what ``device_info`` has read (the next call for a device reads it again)."""
    with _lock:
        _devices.clear()


def default_grid(device) -> int:
    """The CTAs a call launches by default: the SMs the device gives to 2-CTA clusters at once,
    less RESERVED_SMS."""
    info = device_info(device)
    sms = info["sms"]
    if info["clusters2"] > 0:
        sms = min(sms, 2 * info["clusters2"])
    return (sms - RESERVED_SMS) & ~1


class _Workspace:
    def __init__(self, device, n_tile, grid, inter, kern: SmallMoeNvfp4Kernel):
        na = kern.NACT_MAX
        # FC1's results for FC2: packed E2M1 rows and their E4M3 scales as 128x4 atoms ...
        self._act = torch.zeros(na, n_tile, inter // 2, dtype=torch.uint8, device=device)
        self._act_sf = torch.zeros(na, kern.NCH, SF_ATOM, dtype=torch.uint8, device=device)
        # ... or, for the kernels with ``act_words``, two tagged 8-byte words per block of 16.
        self.act_words = torch.zeros(
            na, n_tile, inter // SF_VEC, 2, dtype=torch.int64, device=device
        )
        # Words that different CTAs store never share a 128-byte line (a shared line delays
        # every reader). FC1 tile: 4 warp flags.
        self.flag = torch.zeros(na * kern.RT, 16, dtype=torch.int64, device=device)
        # FC2 parts, tagged.
        # (a line of 128 words per cluster and token, or with ``pub_wide`` per CTA and token)
        self.pub2 = torch.zeros(grid, n_tile, 128, dtype=torch.int64, device=device)
        self.cnt = torch.zeros(grid, 16, dtype=torch.int64, device=device)  # per-CTA call counter
        self.dbg = torch.zeros(grid * PROF_SLOTS, dtype=torch.int64, device=device)
        self.dummy = torch.zeros(4, dtype=torch.int32, device=device)

    def words_last(self) -> bool:
        """Whether the last call on this workspace left FC1's results as words (``act_words``):
        the first CTA stores the generation of such a call beside its call counter. A host read."""
        last = int(self.cnt[0, 3])
        return last != 0 and last == int(self.cnt[0, 0])

    @property
    def act(self) -> torch.Tensor:
        """FC1's packed codes of the last call [active expert, token, I / 2]: the kernel's own
        tensor, or what ``decode_act_words`` makes of the words where the last call stored words
        (a host read tells which)."""
        return decode_act_words(self.act_words)[0] if self.words_last() else self._act

    @property
    def act_sf(self) -> torch.Tensor:
        """FC1's block scales of the last call as 128x4 atoms [active expert, I / 64, 512], as
        ``act``."""
        return decode_act_words(self.act_words)[1] if self.words_last() else self._act_sf


def decode_act_words(words: torch.Tensor):
    """FC1's results of a kernel with ``act_words`` in the layout of the other kernels' workspace.

    ``words`` [active expert, token, I / 16, 2] int64: per block of 16 intermediate columns two
    words, each with eight E2M1 codes (bits 0-31, the first lowest; the block's first eight in
    its first word), the block's E4M3 scale (32-39, in both) and the tag of the call that stored
    it (40-63; 0: never stored, or emptied). Returns (codes [A, N, I / 2] uint8, scales
    [A, I / 64, 512] uint8 in the 128x4 layout, tags [A, N, I / 16, 2] int64)."""
    na, n, groups, _ = words.shape
    raw = words.contiguous().view(torch.uint8).view(na, n, groups, 2, 8)
    codes = raw[..., :4].reshape(na, n, groups * 8).contiguous()
    atoms = torch.zeros(na, groups // 4, SF_ATOM // 16, 16, dtype=torch.uint8, device=words.device)
    atoms[:, :, :n, :4] = raw[:, :, :, 0, 4].view(na, n, groups // 4, 4).permute(0, 2, 1, 3)
    return codes, atoms.view(na, groups // 4, SF_ATOM), (words >> 40) & 0xFFFFFF


def _device(device) -> torch.device:
    """``device`` with its index spelled out (the caches are keyed by the device)."""
    d = torch.device(device)
    return torch.device("cuda", torch.cuda.current_device()) if d.index is None else d


def _ptr(dt, t, align=16):
    return make_ptr(dt, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


def _config(
    device,
    num_local_experts,
    T,
    out_dtype,
    pdl,
    grid_ctas,
    prof=False,
    hoist=True,
    extra=None,
    ids_flag=False,
    x_flag=False,
    fold_wref=True,
    ids_packed=False,
    w_late=False,
    x_words=False,
    topk=TOP_K,
):
    b = token_bucket(T)
    info = device_info(device)
    grid = (grid_ctas & ~1) if grid_ctas > 0 else default_grid(device)
    cfg = dict(
        n_local=num_local_experts,
        n_tile=b,
        t_epi=b,
        topk=topk,
        out_fp32=(out_dtype == torch.float32),
        grid_ctas=grid,
        smem_bytes=info["smem_bytes"],
        pdl=pdl,
        prof=prof,
        hoist=hoist,
        ids_flag=ids_flag,
        x_flag=x_flag,
        # The weight loads are marked to leave the L2 first: the weights of a step pass once,
        # and what is read again (and what other kernels wrote) stays.
        w_evict=1,
        fold_wref=bool(fold_wref),
        **DEFAULT_SETTING,
    )
    # (options of their own only where they are on: the other variants keep their keys)
    if ids_packed:
        cfg["ids_packed"] = True
    if w_late:
        cfg["w_late"] = True
    if x_words:
        cfg["x_words"] = True
    if extra:
        cfg.update(extra)
    if cfg.get("act_t"):
        # (``act_t``: the activation words of the call's tokens only, compiled per power-of-two token count)
        cfg["act_t"] = 1 << max(0, int(T) - 1).bit_length()
    if cfg.get("fc_stride"):
        # (dealt work: no CTA can end before every cluster of the grid is resident, see kernel.py)
        hosted = min(info["sms"], 2 * info["clusters2"]) if info["clusters2"] > 0 else info["sms"]
        if cfg["grid_ctas"] > hosted:
            raise ValueError(
                f"routed_experts: fc_stride needs every cluster resident at once; a grid of "
                f"{cfg['grid_ctas']} CTAs is more than the device hosts ({hosted})"
            )
    return cfg


def _get(device, hidden, inter, cfg, mk_args):
    """(kernel object, compiled kernel, work-split table) of a configuration."""
    key = (
        str(device),
        device_info(device)["capability"],
        hidden,
        inter,
        tuple(sorted(cfg.items())),
    )
    kern = _kernels.get(key)
    if kern is None:
        with _lock:
            kern = _kernels.get(key)
            if kern is None:
                k = SmallMoeNvfp4Kernel(hidden=hidden, inter=inter, **cfg)
                tab = torch.from_numpy(
                    assign_table(
                        k.NACT_MAX,
                        k.NC,
                        k.HT,
                        k.RT,
                        k.KT,
                        k.KT2,
                        k.STAGES,
                        k.LATE,
                        k.fc_stride,
                        k.fc2_own,
                    )
                ).to(device)
                kern = (k, cute.compile(k, *mk_args(tab)), tab)
                _kernels[key] = kern
    return kern


def _workspace(device, hidden, inter, cfg):
    # A CTA marks its whole FC1 tiles with one lane a tile, so it can own at most 32 of them; a
    # launch on a smaller grid would not return. (A call has at most rows * top_k active experts.)
    k0 = SmallMoeNvfp4Kernel(
        n_local=cfg["n_local"],
        n_tile=cfg["n_tile"],
        t_epi=cfg["n_tile"],
        topk=cfg["topk"],
        grid_ctas=cfg["grid_ctas"],
        hidden=hidden,
        inter=inter,
    )
    fc1_tiles = k0.NACT_MAX * (2 * inter // 128)
    # (the clusters of ``late_clusters`` take no FC1 tile: the others share all of them)
    fc1_ctas = cfg["grid_ctas"] - 2 * cfg.get("late_clusters", 0)
    tiles_per_cta = -(-fc1_tiles // fc1_ctas) if fc1_ctas > 0 else 33
    if tiles_per_cta > 32:
        raise ValueError(
            f"routed_experts: {fc1_ctas} CTAs with FC1 tiles (a grid of {cfg['grid_ctas']}) give a CTA up to "
            f"{tiles_per_cta} FC1 tiles of {k0.NACT_MAX} active experts; the kernel handles at most 32 a CTA"
        )
    wkey = (
        str(device),
        cfg["n_local"],
        cfg["n_tile"],
        cfg["topk"],
        cfg["grid_ctas"],
        hidden,
        inter,
    )
    ws = _workspaces.get(wkey)
    if ws is None:
        with _lock:
            ws = _workspaces.get(wkey)
            if ws is None:
                ws = _Workspace(device, cfg["n_tile"], cfg["grid_ctas"], inter, k0)
                _workspaces[wkey] = ws
    return ws


def fold_boost_log2_used(device, num_local_experts, T, hidden=6144, inter=256, grid_ctas=0) -> int:
    """The boost exponent of the last call on the workspace of these parameters (a host read of
    the workspace: for tests and checks)."""
    return int(workspace_of(device, num_local_experts, T, hidden, inter, grid_ctas).cnt[0, 1])


def routed_experts(
    x: torch.Tensor,
    x_sf: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: Optional[torch.Tensor],
    weights: RoutedWeights,
    out: torch.Tensor,
    *,
    local_expert_start: int = 0,
    pdl: bool = True,
    grid_ctas: int = 0,
    prof: bool = False,
    hoist: bool = True,
    extra: dict = None,
    ids_ready=None,
    x_ready=None,
    out_row_stride: int = 0,
    fold_wref: bool = True,
    fold_boost_log2: int = 0,
    ids_packed: bool = False,
    w_late: bool = False,
    stamps: Optional[torch.Tensor] = None,
    xpf: Optional[tuple] = None,
    xpf2: Optional[tuple] = None,
) -> torch.Tensor:
    """This rank's routed experts for T <= 8 rows, finalized (routing-weighted sum) into ``out``.

    x [T, H / 2] uint8 (E2M1 pairs, element 2 i in the low nibble of byte i) and x_sf [T, H / 16]
    uint8 (E4M3, row-major): the NVFP4 MoE input as ``fp4_quantize(x, global_scale, 16, False,
    False)`` returns it (the global scale stays in the values: the weights' a1g / a1u carry it).
    topk_ids [T, K] int32 (expert ids, distinct per token) and topk_weights [T, K] bfloat16,
    K = 8; with ids_packed they give the shapes only (topk_weights may be None), and with w_late
    topk_ids holds the words with the weights.
    weights: ``prepare_weights``' result for the layer.
    out [T, H] bfloat16 or float32, or (with out_row_stride) the first row's place in rows that
    are out_row_stride elements apart (exchange rows: out_row_stride = slots * H).
    hoist=True reads topk_ids / topk_weights before the kernel's dependency wait (see the module
    docstring for what their producer must guarantee); hoist=False reads them after it.
    ids_ready / x_ready: optional (int32 tensor, tag) pairs. When given, the kernel polls word 0
    of the tensor until it equals the tag before it reads the ids and routing weights / before
    it touches x, x_sf, the workspace and the output. x_ready=(tensor, tag, n) polls n words.
    ids_packed / w_late: the routing as packed words in ids_ready (and, with w_late, the words
    with the weights in topk_ids); see the module docstring.
    extra: kernel constructor overrides (``DERIVED_SETTING``; experiments: stages, n_mma,
    act_sf, prefetch, fc2_delay_ns, flag_fence, w_evict, ceil; the polls: poll_gap_ns,
    poll_gap_at, w_poll, ids_one; FC1 -> FC2 and the parts: act_words, fc_stride, late_clusters,
    pub_wide, pub_halves, fc2_own; prof_tail; see kernel.py).
    stamps: with ``prof``, an int64 tensor of at least grid x PROF_SLOTS words that takes the call's time
    stamps instead of the workspace's ``dbg`` (one buffer per call site keeps the stamps of a chain apart).
    out_row_stride: elements between the starts of consecutive output rows (default H:
    contiguous [T, H]). Row t is stored at out.data_ptr() + t * out_row_stride elements, 8 bytes
    at a time for BF16 (-0.0 as +0.0), every 8-byte word exactly once per call with its final
    value.
    fold_wref / fold_boost_log2: how the pair's factor is folded into FC1's results before their
    requantization (see the module docstring): the per-token reference weight, and the exponent
    k of the boost 2^k (0 .. 30). ``**UNSCALED_FOLD`` is the fold without either.
    """
    w1, w1_sf, w2, w2_sf, a1, a2, global_sf, a2max = weights
    T = x.shape[0]
    H = x.shape[1] * 2
    E = w1.shape[0]
    inter = w1.shape[1] // 2
    K = topk_ids.shape[1]
    assert 1 <= T <= BUCKETS[-1]
    assert x.dim() == 2 and x.element_size() == 1 and x.is_contiguous()
    assert x.data_ptr() % 16 == 0
    assert x_sf.element_size() == 1 and x_sf.numel() == T * (H // 16) and x_sf.is_contiguous()
    assert x_sf.data_ptr() % 4 == 0
    assert topk_ids.dtype == torch.int32 and topk_ids.shape == (T, K) and topk_ids.is_contiguous()
    if topk_weights is None:
        assert ids_packed
        topk_weights = topk_ids
    else:
        assert (
            topk_weights.dtype == torch.bfloat16
            and topk_weights.shape == (T, K)
            and topk_weights.is_contiguous()
        )
    assert w1.shape == (E, 2 * inter, H // 2) and w1.element_size() == 1
    assert w1_sf.numel() * w1_sf.element_size() == E * 2 * inter * (H // 16)
    assert w2.shape == (E, H, inter // 2) and w2.element_size() == 1
    assert w2_sf.numel() * w2_sf.element_size() == E * H * (inter // 16)
    assert a1.dtype == torch.float32 and a1.numel() == 2 * E and a1.is_contiguous()
    assert a2.dtype == torch.float32 and a2.numel() == E
    assert global_sf.dtype == torch.float32 and global_sf.numel() >= 1
    assert out.dtype in (torch.bfloat16, torch.float32)
    if out_row_stride in (0, H):
        out_row_stride = H
        assert out.shape == (T, H) and out.is_contiguous()
    else:
        # Row t is stored at out.data_ptr() + t * out_row_stride elements (8-byte stores: rows
        # 8-byte aligned).
        assert out_row_stride >= H and out_row_stride % 4 == 0 and out.data_ptr() % 8 == 0
        if out.dim() == 2 and out.shape == (T, H):
            assert T == 1 or out.stride() == (out_row_stride, 1)
        else:
            assert out.is_contiguous() and out.numel() >= (T - 1) * out_row_stride + H
    for t in (w1, w1_sf, w2, w2_sf):
        assert t.is_contiguous() and t.data_ptr() % 128 == 0
    assert a2max > 0.0
    assert 0 <= fold_boost_log2 <= BOOST_LOG2_MAX
    dev = _device(x.device)
    cfg = _config(
        dev,
        E,
        T,
        out.dtype,
        pdl,
        grid_ctas,
        prof,
        hoist,
        extra,
        ids_ready is not None,
        x_ready is not None,
        fold_wref,
        ids_packed,
        w_late,
        x_ready is not None and len(x_ready) == 3,
        K,
    )
    ws = _workspace(dev, H, inter, cfg)
    if stamps is not None:
        assert prof and stamps.dtype == torch.int64 and stamps.is_contiguous()
        assert stamps.numel() >= ws.dbg.numel() and stamps.device == ws.dbg.device
    idsf, ids_tag = ids_ready if ids_ready is not None else (ws.dummy, 0)
    xf, x_tag, x_count = (tuple(x_ready) + (1,))[:3] if x_ready is not None else (ws.dummy, 0, 1)
    assert idsf.dtype == torch.int32 and xf.dtype == torch.int32
    assert 1 <= x_count <= min(32, xf.numel())
    assert ids_packed or not w_late
    if ids_packed:
        assert ids_ready is not None and 1 <= ids_tag <= 63 and idsf.numel() >= T * K
        assert local_expert_start + E <= 1024
    out_dt = cutlass.Float32 if out.dtype == torch.float32 else cutlass.BFloat16
    st = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)

    def mk_args(tab):
        return (
            _ptr(cutlass.Float4E2M1FN, w1, 128),
            _ptr(cutlass.Float8E4M3FN, w1_sf, 128),
            _ptr(cutlass.Float4E2M1FN, x, 16),
            _ptr(cutlass.Uint8, x_sf, 4),
            _ptr(cutlass.Int32, topk_ids),
            _ptr(cutlass.BFloat16, topk_weights),
            _ptr(cutlass.Float32, a1),
            _ptr(cutlass.Float32, a2),
            _ptr(cutlass.Float32, global_sf),
            _ptr(cutlass.Float4E2M1FN, w2, 128),
            _ptr(cutlass.Float8E4M3FN, w2_sf, 128),
            _ptr(out_dt, out),
            # (the activations' place: the words for a kernel with ``act_words``)
            _ptr(cutlass.Uint8, ws.act_words if cfg.get("act_words") else ws._act, 128),
            _ptr(cutlass.Uint8, ws._act_sf, 128),
            _ptr(cutlass.Int64, ws.flag),
            _ptr(cutlass.Int64, ws.cnt),
            _ptr(cutlass.Int64, ws.dbg if stamps is None else stamps),
            _ptr(cutlass.Int32, idsf),
            _ptr(cutlass.Int32, xf),
            _ptr(cutlass.Int64, ws.pub2),
            _ptr(cutlass.Int32, tab),
            Int32(T),
            Int32(local_expert_start),
            Int32(ids_tag),
            Int32(x_tag),
            Int32(out_row_stride),
            Float32(a2max),
            Int32(fold_boost_log2),
            Int32(x_count),
            _ptr(cutlass.Uint8, xpf[0] if xpf is not None else ws.dummy),
            Int32(int(xpf[1]) // 128 if xpf is not None else 0),
            _ptr(cutlass.Uint8, xpf2[0] if xpf2 is not None else ws.dummy),
            Int32(int(xpf2[1]) // 128 if xpf2 is not None else 0),
            st,
        )

    _, compiled, tab = _get(dev, H, inter, cfg, mk_args)
    compiled(*mk_args(tab))
    return out


def workspace_of(device, num_local_experts, T, hidden=6144, inter=256, grid_ctas=0, topk=TOP_K):
    """The persistent workspace a call with these parameters uses (for tests / profiling)."""
    cfg = _config(_device(device), num_local_experts, T, torch.bfloat16, True, grid_ctas, topk=topk)
    return _workspace(_device(device), hidden, inter, cfg)


def kernel_of(
    device, num_local_experts, T, hidden=6144, inter=256, grid_ctas=0, topk=TOP_K, **cfg_over
):
    """A kernel object with the parameters a call would use (not compiled): STAGES, NM, threads,
    the active experts a call can have (NACT_MAX), ..."""
    cfg = _config(
        _device(device),
        num_local_experts,
        T,
        torch.bfloat16,
        True,
        grid_ctas,
        extra=cfg_over or None,
        topk=topk,
    )
    return SmallMoeNvfp4Kernel(hidden=hidden, inter=inter, **cfg)


def warmup(
    x,
    x_sf,
    topk_ids,
    topk_weights,
    weights,
    *,
    local_expert_start=0,
    out_dtype=torch.bfloat16,
    rows=(1,),
    pdl=True,
    grid_ctas=0,
    hoist=True,
    ids_ready=None,
    x_ready=None,
    extra=None,
    fold_wref=True,
    fold_boost_log2=0,
    ids_packed=False,
    w_late=False,
):
    """Compile (and run once) the kernel of a configuration outside graph capture. The tensors
    only provide shapes, dtypes and device (x, x_sf, topk_ids and topk_weights with at least
    max(rows) rows). One kernel serves every row count: ``rows`` only says with which the kernel
    is run.

    ids_ready, x_ready, ids_packed and w_late as the calls will pass them: the variant that
    polls is then the one compiled, and it runs on what the words hold, so they must already
    carry the tags."""
    H = x.shape[1] * 2
    for b in rows:
        out = torch.empty(b, H, dtype=out_dtype, device=x.device)
        routed_experts(
            x[:b].contiguous(),
            x_sf.reshape(x.shape[0], -1)[:b].contiguous(),
            topk_ids[:b].contiguous(),
            None if topk_weights is None else topk_weights[:b].contiguous(),
            weights,
            out,
            local_expert_start=local_expert_start,
            pdl=pdl,
            grid_ctas=grid_ctas,
            hoist=hoist,
            ids_ready=ids_ready,
            x_ready=x_ready,
            extra=extra,
            fold_wref=fold_wref,
            fold_boost_log2=fold_boost_log2,
            ids_packed=ids_packed,
            w_late=w_late,
        )
        # A launch under PDL starts behind the first CTAs of the launch in front of it: each
        # one has ended before the next is made.
        torch.cuda.synchronize(x.device)
