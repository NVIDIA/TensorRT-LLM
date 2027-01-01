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
"""moe_head: the head of the GLM-5.2 MoE block under TP8 in one CuTe DSL kernel (Blackwell).

    moe_head(x, gate_weight, bias, gate_up_weight, route_ids, route_idw, x_codes, x_sf, x_ready, h, h_ready,
             tag=..., global_scale=..., routed_scaling_factor=2.5)

For ``T = x.shape[0]`` rows (1 .. 8) of the block's normed input ``x`` [T, 6144] BF16 it computes, on every rank
(all of it is the same on every rank but ``h``, which is this rank's slice of the shared expert):

* the routing: logits ``x @ gate_weight.T`` (FP32 sums), ``sigmoid = 0.5 tanh(logit / 2) + 0.5``, the eight
  experts of the largest ``score = sigmoid + bias`` (ties: the smaller expert), the weights
  ``(score - bias) * routed_scaling_factor / (sum of the eight)`` rounded to BF16, as the staircase's fused router
  does (glmMoeFusedRouter.cu). Stored as tagged words (the hand-over I1 of the block's interface spec):
  ``route_ids[t * 8 + k]`` = expert | tag << 26 as soon as place ``k`` of token ``t`` is known, then
  ``route_idw[t * 8 + k]`` = expert | BF16 bits of its weight << 10 | tag << 26. Place ``k`` is the k-th best.
* the NVFP4 quantization of ``x``: bitwise ``fp4_quantize(x, global_scale, 16, False, False)`` (linear scales):
  ``x_codes`` [T, 3072] uint8 (element 2i in the low nibble), ``x_sf`` [T, 384] uint8 (E4M3), then
  ``x_ready[t]`` = tag behind the stores of token ``t`` (I2; ``x_writers(T)`` = T words).
* the shared expert's hidden rows ``h = SwiGLU(x @ gate_up_weight.T)`` [T, 256] BF16 (gate_up rows 0-255 the
  gate ``a``, 256-511 the up ``b``; the products rounded to BF16 first, then ``a * sigmoid(a) * b`` in the operations
  of the staircase's Triton ``silu_and_mul``), then the 64 words of ``h_ready`` = tag, each behind the stores of one
  CTA (I3; ``h_writers(T)`` = 64 words).

Contract:
* Graph capturable after ``prepare`` (or a first call per configuration outside capture): no host
  synchronization, no allocation; launches on ``torch.cuda.current_stream()`` with programmatic dependent launch.
* ``x`` is read only after the kernel's grid dependency wait: the kernel that writes it must precede this one on
  the stream. The weights and the bias are read from the launch on: they must not change while kernels run.
* Every CTA releases the kernel's dependents with its first instructions. The kernels behind read the hand-overs
  by polling their tagged words, never by the stream order: a word is stored whole; the tag words of I2 and I3
  are stored behind ``fence.acq_rel.gpu`` of every thread that stored the data.
* Nothing empties the hand-over words: a word keeps a call's tag until a later call stores it. A call's tag (1 ..
  63) must differ from the tag of every earlier call whose words still stand among the words its readers look at
  (the block gives layer ``i`` the tag ``1 + i % 63`` and resets the words when the row count changes).
* Calls on one device must not overlap: they share the kernel's local memory ``aux`` (router words between its
  CTAs, emptied again by the call).
* Grid: one wave of ``UNITS + T`` CTAs of 768 threads, one per SM (each takes more than half of an SM's shared
  memory): 96 unit CTAs that hold eight weight rows each (32 router units, 64 shared-expert units) and a host CTA
  per token. The device must have that many SMs (``supported``).
* ``global_scale`` is the FC1-input global scale as a host float (the FP32 value of ``fc31_input_scale``, read once
  when the block is built); ``routed_scaling_factor`` likewise. Both are launch arguments.
* ``hop`` (optional): the post-attention hop runs in the kernel, so the block is three kernels. ``x`` is then
  this call's output (the normalized rows), and ``hop`` gives ``shard`` (this rank's attention-output partial,
  BF16 [T, 6144]), ``residual`` (BF16 [T, 6144], from the kernel in front), ``gamma`` (the post-attention
  RMSNorm weight, BF16 [6144]), ``eps``, ``residual_out`` (BF16 [T, 6144]: sum over the ranks + residual, the
  tail's residual), the partial slots ``pxch`` / ``pxch_mc`` (this rank's copy and its multicast view of
  ``partial_slots_shape`` BF16 rows, every 32-bit word 0x80000000 at first), ``pset_off`` (``partial_set_offset``
  of this call's set; consecutive calls on a GPU take different sets), ``rank`` and ``sq_words`` (int64
  [>= T * 96 * SQ_STRIDE], every word 0 or an earlier call's tag at first). The unit CTAs exchange the partials
  (64 columns each, -0.0 stored as +0.0), sum them in rank order in FP32 rounded to BF16, add the residual in BF16
  and store ``residual_out``; ``x = (r * rsqrt(mean(r^2) + eps)) * gamma`` from it and the units' tagged sums of
  squares, computed by every CTA that reads ``x`` (see kernel.py). ``shard`` and ``residual`` are read after the
  grid dependency wait.
* ``part`` (optional): "router" runs the router units and the hosts only (I1, I2; no h), "shared" the shared-expert
  units only (I3: h and h_ready), for a block that runs the shared expert's gate_up on a stream of its own; the
  two calls together store what one "all" call stores, bit for bit. "pack" runs the hosts only: the I1 words from
  ``routing`` (int32 [2, T, 8]: the expert ids, then the FP32 bits of their weights, as a hop that ranks the
  experts stores them; read after the grid dependency wait) and I2. ``grid(tokens, part)`` gives the CTAs.
* Compiled once per (device, T, PDL, w_evict, debug, stamps, hop, part); ``prepare`` compiles outside graph capture.
* ``debug_products`` (FP32 [T, 768]: the logits, then the gate rows' and the up rows' products) and ``stamps``
  (int64 [grid, N_STAMPS], see kernel.py) select separately compiled variants for tests and benches.
"""

import struct
import threading
from typing import Dict, Iterable, Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import Int32

from .kernel import (
    AUX_BYTES,
    DBG_W,
    EMPTY_I32,
    EXPERTS,
    G_ROUTER,
    HID,
    I_S,
    N_GROUPS,
    N_STAMPS,
    SH,
    SQ_STRIDE,
    T_MAX,
    THREADS,
    TOPK,
    UNITS,
    GlmMoeHead,
)

MAX_TOKENS = T_MAX
HOP_RANKS = 8


def partial_slots_shape(sets: int = 2) -> tuple:
    """Shape of the hop's partial slots: ``[sets, MAX_TOKENS, 8 ranks, 6144]`` BF16."""
    return sets, MAX_TOKENS, HOP_RANKS, HID


def partial_set_offset(index: int) -> int:
    """Element offset of set ``index`` in the partial slots."""
    return int(index) * MAX_TOKENS * HOP_RANKS * HID


X_CODE_COLS = HID // 2
X_SF_COLS = N_GROUPS
H_COLS = I_S
TAG_BITS = 26  # the tag's place in a routing word; the id is bits 0-9, the weight's BF16 bits 10-25

_lock = threading.Lock()
_kernels: Dict[tuple, tuple] = {}
_states: Dict[int, "_State"] = {}


class _State:
    """Per device: the kernel's local memory between its CTAs."""

    def __init__(self, device: torch.device):
        self.aux = torch.full((AUX_BYTES // 4,), EMPTY_I32, dtype=torch.int32, device=device)
        self.unused = torch.zeros(16, dtype=torch.int64, device=device)
        props = torch.cuda.get_device_properties(device)
        self.sms = props.multi_processor_count
        self.smem_optin = props.shared_memory_per_block_optin


def _device_index(device) -> int:
    device = torch.device(device)
    return torch.cuda.current_device() if device.index is None else device.index


def _state(device) -> _State:
    key = _device_index(device)
    state = _states.get(key)
    if state is None:
        with _lock:
            state = _states.get(key)
            if state is None:
                state = _State(torch.device("cuda", key))
                _states[key] = state
    return state


def _ptr(t: torch.Tensor):
    return make_ptr(cutlass.Int32, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)


def _f32_bits(v: float) -> int:
    return struct.unpack("<i", struct.pack("<f", float(v)))[0]


def x_writers(tokens: int) -> int:
    """Words of ``x_ready`` that a call of ``tokens`` rows stores (one per token): the routed kernel polls them."""
    return tokens


def h_writers(tokens: int) -> int:
    """Words of ``h_ready`` that a call stores (one per shared-expert unit CTA): the tail kernel polls them."""
    return SH


def grid(tokens: int, part: str = "all") -> int:
    """CTAs of a call: the unit CTAs and a host per token (``part``: see ``moe_head``)."""
    return {"all": UNITS + tokens, "router": G_ROUTER + tokens, "shared": SH, "pack": tokens}[part]


def stamp_layout(tokens: int) -> tuple:
    """Shape of the ``stamps`` buffer of a call: ``(grid, N_STAMPS)``; rows ``0 .. UNITS - 1`` are the unit CTAs
    (0 .. 31 router units, 32 .. 95 shared-expert units), the rows behind them the hosts."""
    return grid(tokens), N_STAMPS


def smem_bytes(tokens: int, w_evict: bool = False) -> int:
    """Dynamic shared memory of a CTA of a call of ``tokens`` rows (every CTA has the same)."""
    return GlmMoeHead(tokens, w_evict=int(bool(w_evict)), sms=1 << 20).SMEM


def supported(tokens: int, device=None) -> bool:
    """Whether a call of ``tokens`` rows runs on ``device`` (default: the current one): a Blackwell GPU (sm_10x)
    with at least ``grid(tokens)`` SMs and room for a CTA's shared memory."""
    if not 1 <= tokens <= MAX_TOKENS:
        return False
    idx = _device_index(device if device is not None else "cuda")
    major, _ = torch.cuda.get_device_capability(idx)
    props = torch.cuda.get_device_properties(idx)
    return (
        major == 10
        and props.multi_processor_count >= grid(tokens)
        and props.shared_memory_per_block_optin >= smem_bytes(tokens) + 1024
    )


def make_handover(device, rows: int = MAX_TOKENS) -> Dict[str, torch.Tensor]:
    """The hand-over buffers of the block for up to ``rows`` rows, every tag word 0 (no call's tag)."""
    device = torch.device(device)
    return dict(
        route_ids=torch.zeros(rows * TOPK, dtype=torch.int32, device=device),
        route_idw=torch.zeros(rows * TOPK, dtype=torch.int32, device=device),
        x_codes=torch.zeros(rows, X_CODE_COLS, dtype=torch.uint8, device=device),
        x_sf=torch.zeros(rows, X_SF_COLS, dtype=torch.uint8, device=device),
        x_ready=torch.zeros(max(rows, 16), dtype=torch.int32, device=device),
        h=torch.zeros(rows, H_COLS, dtype=torch.bfloat16, device=device),
        h_ready=torch.zeros(SH, dtype=torch.int32, device=device),
    )


def _kernel(
    device,
    tokens: int,
    pdl: bool,
    w_evict: bool,
    debug: bool,
    prof: bool,
    sms: int,
    args,
    hop: bool = False,
    part: str = "all",
    l2pf: bool = False,
) -> tuple:
    key = (
        _device_index(device),
        tokens,
        bool(pdl),
        bool(w_evict),
        bool(debug),
        bool(prof),
        bool(hop),
        part,
        bool(l2pf),
    )
    kern = _kernels.get(key)
    if kern is None:
        with _lock:
            kern = _kernels.get(key)
            if kern is None:
                head = GlmMoeHead(
                    tokens,
                    pdl=pdl,
                    prof=prof,
                    dbg=debug,
                    sms=sms,
                    w_evict=int(bool(w_evict)),
                    hop=hop,
                    part=part,
                    l2pf=l2pf,
                )
                kern = (head, cute.compile(head, *args))
                _kernels[key] = kern
    return kern


def _aligned(t: torch.Tensor, boundary: int) -> bool:
    return t.data_ptr() % boundary == 0


def moe_head(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    bias: torch.Tensor,
    gate_up_weight: torch.Tensor,
    route_ids: torch.Tensor,
    route_idw: torch.Tensor,
    x_codes: torch.Tensor,
    x_sf: torch.Tensor,
    x_ready: torch.Tensor,
    h: torch.Tensor,
    h_ready: torch.Tensor,
    *,
    tag: int,
    global_scale: float,
    routed_scaling_factor: float = 2.5,
    pdl: bool = True,
    w_evict: bool = False,
    debug_products: Optional[torch.Tensor] = None,
    stamps: Optional[torch.Tensor] = None,
    hop: Optional[dict] = None,
    part: str = "all",
    routing: Optional[torch.Tensor] = None,
    l2pf: bool = False,
    _compile_only: bool = False,
) -> None:
    """See the module docstring. ``bias`` is the routing bias as FP32 [256] (the BF16 bias converted once)."""
    tokens = x.shape[0]
    device = x.device
    assert 1 <= tokens <= MAX_TOKENS, f"{tokens} rows: the head takes 1 to {MAX_TOKENS}"
    assert 1 <= int(tag) <= 63, f"tag {tag} is not in 1 .. 63"
    assert x.dtype == torch.bfloat16 and x.shape == (tokens, HID) and x.is_contiguous()
    assert gate_weight.dtype == torch.bfloat16 and gate_weight.shape == (EXPERTS, HID)
    assert gate_up_weight.dtype == torch.bfloat16 and gate_up_weight.shape == (2 * I_S, HID)
    assert gate_weight.is_contiguous() and gate_up_weight.is_contiguous()
    assert bias.dtype == torch.float32 and bias.numel() == EXPERTS and bias.is_contiguous()
    for t, dtype, n in (
        (route_ids, torch.int32, tokens * TOPK),
        (route_idw, torch.int32, tokens * TOPK),
        (x_ready, torch.int32, x_writers(tokens)),
        (h_ready, torch.int32, h_writers(tokens)),
    ):
        assert t.dtype == dtype and t.is_contiguous() and t.numel() >= n
    assert (
        x_codes.dtype == torch.uint8
        and x_codes.is_contiguous()
        and x_codes.shape[-1] == X_CODE_COLS
    )
    assert x_sf.dtype == torch.uint8 and x_sf.is_contiguous() and x_sf.shape[-1] == X_SF_COLS
    assert x_codes.shape[0] >= tokens and x_sf.shape[0] >= tokens
    assert (
        h.dtype == torch.bfloat16
        and h.is_contiguous()
        and h.shape[-1] == H_COLS
        and h.shape[0] >= tokens
    )
    # 16-byte loads of x and of the weights (32-byte with w_evict), 8-byte stores of the codes and of h.
    weight_align = 32 if w_evict else 16
    assert (
        _aligned(x, 16)
        and _aligned(gate_weight, weight_align)
        and _aligned(gate_up_weight, weight_align)
    )
    assert (
        _aligned(x_codes, 8)
        and _aligned(h, 8)
        and _aligned(route_ids, 4)
        and _aligned(route_idw, 4)
    )
    if debug_products is not None:
        assert debug_products.dtype == torch.float32 and debug_products.is_contiguous()
        assert debug_products.numel() >= tokens * DBG_W
    if stamps is not None:
        assert stamps.dtype == torch.int64 and stamps.is_contiguous()
        assert stamps.numel() >= grid(tokens, part) * N_STAMPS
    for t in (
        gate_weight,
        bias,
        gate_up_weight,
        route_ids,
        route_idw,
        x_codes,
        x_sf,
        x_ready,
        h,
        h_ready,
    ):
        assert t.device == device
    if hop is not None:
        for k in ("shard", "residual", "residual_out"):
            t = hop[k]
            assert t.dtype == torch.bfloat16 and t.is_contiguous() and t.shape == (tokens, HID), k
            assert _aligned(t, 32) and t.device == device, k
        assert _aligned(x, 32)
        g = hop["gamma"]
        assert (
            g.dtype == torch.bfloat16 and g.is_contiguous() and g.numel() == HID and _aligned(g, 16)
        )
        for k in ("pxch", "pxch_mc"):
            t = hop[k]
            assert t.dtype == torch.bfloat16 and t.is_contiguous() and _aligned(t, 32), k
            assert t.numel() >= int(hop["pset_off"]) + MAX_TOKENS * HOP_RANKS * HID, k
        sw = hop["sq_words"]
        assert (
            sw.dtype == torch.int64
            and sw.is_contiguous()
            and sw.numel() >= tokens * UNITS * SQ_STRIDE
        )
        assert 0 <= int(hop["rank"]) < HOP_RANKS
    state = _state(device)
    assert part in ("all", "router", "shared", "pack") and (part == "all" or hop is None)
    if part == "pack":
        assert routing is not None and routing.dtype == torch.int32 and routing.is_contiguous()
        assert routing.shape == (2, tokens, TOPK) and routing.device == device
    assert state.sms >= grid(tokens, part), (
        f"{grid(tokens)} CTAs are more than the {state.sms} SMs of the device"
    )
    unused = _ptr(state.unused)
    args = (
        _ptr(x),
        _ptr(gate_weight),
        _ptr(bias),
        _ptr(gate_up_weight),
        _ptr(state.aux),
        _ptr(route_ids),
        _ptr(route_idw),
        _ptr(x_codes),
        _ptr(x_sf),
        _ptr(x_ready),
        _ptr(h),
        _ptr(h_ready),
        unused if debug_products is None else _ptr(debug_products),
        unused if stamps is None else _ptr(stamps),
        # (the hop's tensors: ``hop`` = dict(shard, residual, gamma, residual_out, pxch, pxch_mc, sq_words,
        # pset_off, rank, eps), or the unused word where the head reads x as stored by a hop in front of it)
        *(
            (unused,) * 7
            if hop is None
            else tuple(
                _ptr(hop[k])
                for k in (
                    "shard",
                    "residual",
                    "gamma",
                    "residual_out",
                    "pxch",
                    "pxch_mc",
                    "sq_words",
                )
            )
        ),
        unused if routing is None else _ptr(routing),
        Int32(_f32_bits(routed_scaling_factor)),
        Int32(int(tag)),
        Int32(_f32_bits(global_scale)),
        Int32(0 if hop is None else int(hop["pset_off"])),
        Int32(0 if hop is None else int(hop["rank"])),
        Int32(_f32_bits(1e-5 if hop is None else float(hop["eps"]))),
        cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
    )
    _, compiled = _kernel(
        device,
        tokens,
        pdl,
        w_evict,
        debug_products is not None,
        stamps is not None,
        state.sms,
        args,
        hop is not None,
        part,
        l2pf,
    )
    if not _compile_only:
        compiled(*args)


def prepare(
    device,
    token_counts: Iterable[int],
    *,
    pdl: bool = True,
    w_evict: bool = False,
    debug: bool = False,
    prof: bool = False,
    hop: bool = False,
    part: str = "all",
    l2pf: bool = False,
) -> None:
    """Compile the kernels of ``token_counts`` outside graph capture (nothing is launched)."""
    device = torch.device("cuda", _device_index(device))
    bufs = make_handover(device)
    x = torch.zeros(MAX_TOKENS, HID, dtype=torch.bfloat16, device=device)
    gw = torch.zeros(EXPERTS, HID, dtype=torch.bfloat16, device=device)
    guw = torch.zeros(2 * I_S, HID, dtype=torch.bfloat16, device=device)
    bias = torch.zeros(EXPERTS, dtype=torch.float32, device=device)
    dbg = torch.zeros(MAX_TOKENS * DBG_W, dtype=torch.float32, device=device) if debug else None
    st = (
        torch.zeros(grid(MAX_TOKENS) * N_STAMPS, dtype=torch.int64, device=device) if prof else None
    )
    for tokens in sorted(set(int(t) for t in token_counts)):
        moe_head(
            x[:tokens],
            gw,
            bias,
            guw,
            tag=1,
            global_scale=1.0,
            pdl=pdl,
            w_evict=w_evict,
            debug_products=dbg,
            stamps=st,
            hop=_hop_dummies(device, tokens) if hop else None,
            part=part,
            routing=torch.zeros(2, tokens, TOPK, dtype=torch.int32, device=device)
            if part == "pack"
            else None,
            l2pf=l2pf,
            _compile_only=True,
            **bufs,
        )


def _hop_dummies(device, tokens: int) -> dict:
    """Tensors of the hop's shapes for a compile-only call."""
    rows = torch.zeros(3, tokens, HID, dtype=torch.bfloat16, device=device)
    slots = torch.zeros(partial_slots_shape(1), dtype=torch.bfloat16, device=device)
    return dict(
        shard=rows[0],
        residual=rows[1],
        residual_out=rows[2],
        gamma=torch.zeros(HID, dtype=torch.bfloat16, device=device),
        eps=1e-5,
        pxch=slots,
        pxch_mc=slots,
        pset_off=0,
        rank=0,
        sq_words=torch.zeros(MAX_TOKENS * UNITS * SQ_STRIDE, dtype=torch.int64, device=device),
    )


def kernel_attributes(tokens: int, w_evict: bool = False) -> Dict[str, int]:
    """Grid, threads and dynamic shared memory of a CTA of a call (for co-residency notes; the registers are the
    compiled variant's: 37 to 40 a thread up to four rows, 54 to 61 from five rows on, with CuTe DSL 4.8)."""
    return dict(grid=grid(tokens), threads=THREADS, smem_bytes=smem_bytes(tokens, w_evict))
