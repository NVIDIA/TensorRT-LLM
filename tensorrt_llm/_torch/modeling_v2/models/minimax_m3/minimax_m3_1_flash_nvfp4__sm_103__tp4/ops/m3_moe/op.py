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
"""Host side of the MiniMax-M3 routed + shared expert kernel on one TP4 rank (`m3_moe_kernel_b2lag.py`).

One launch runs a whole MoE layer for `ENGINE_TOKENS` (8) decode tokens: the fp32 router GEMV (bit-exact with
m3_router_gemv_fp4), the sigmoid top-4 routing, the activation's NVFP4 quantization, the routed experts read in place
from the TRTLLM-Gen NVFP4 buffers, and the shared MXFP8 expert on `SHARED_CTAS` dedicated CTAs. It returns
bf16(shared + routed). Other token counts are not built: :func:`m3_moe_state` returns None for them.

The kernel is built with one fixed configuration (`_BUILD_CONFIG`, the trace-time keys of the kernel file):

* `sfa_cp`: 18 KB ring stages, the A scales copied by cp.async into the MMA instruction layout; `stages` 6.
* `b2img`: the FC1 -> FC2 hand-off through per-group global B images and release counters.
* `ar_pre`: the finalize's all-reduce push with its call parities and descriptor preloaded.
* `early0_n` 3: warp 4 issues three group-0 ring stages right after its top-k.
* `reader_fast`: a split FC1 unit's second CTA loads its partner's partials before waiting on its own accumulator.
* `b1wide`: the NVFP4 activation quantized by every warp of the CTA.
* `lag` 4: pipeline step p streams FC1 of group p and FC2 of group p - 4, on :func:`make_phase_plan`'s lag-2 work
  split (see the kernel file).
* `cluster2`: the grid launches as clusters of 2 CTAs, when every cluster can be resident at once
  (:func:`cluster2_fits`); otherwise the kernel launches without clusters and computes the same outputs.

Every option keeps the FC1 / FC2 / finalize arithmetic: the outputs do not depend on any of them.

Usage (build before CUDA-graph capture; every call is capture-safe afterwards)::

    state = m3_moe_state(device, num_tokens=8)  # workspace + compiled kernel, shared by all layers
    layer = state.layer(
        w3_w1_weight,
        w3_w1_weight_scale,
        w2_weight,
        w2_weight_scale,
        fc31_alpha,
        fc31_scale_c,
        act_alpha,
        act_beta,
        act_clamp,
        fc2_alpha,
        e_score_correction_bias,
        router_weight=router_weight,
        fc31_input_scale=fc31_input_scale,
        shared_weights=(gate_up_w, gate_up_sf, down_w, down_sf),
    )
    out = layer(hidden)  # bf16 [8, 6144]
"""

from __future__ import annotations

import importlib.util
import os
import sys
from typing import Dict, Optional, Tuple

import torch

from tensorrt_llm.logger import logger

HIDDEN = 6144  # capacity: fixed: the checkpoint's hidden size
INTER = 768
NUM_EXPERTS = 128
SHARED_INTER = 768  # capacity: fixed: the shared expert's width per tp4 rank
# The shared-expert CTAs, beside the `num_ctas` routed CTAs.
SHARED_CTAS = 24  # capacity: fixed: an SM split, not a size
TOP_K = 4
U1 = 2 * INTER // 32  # FC1 units per expert.
# The router GEMV takes at most 2 experts per CTA (router weights held in registers).
MIN_CTAS = 64  # capacity: fixed: an SM split, not a size
# The token count the kernel is built for: one request verifying 7 draft tokens.
ENGINE_TOKENS = 8  # capacity: fixed: the kernel's trace-time row count
# Threads per CTA of the 8-token build (256 + 32 x 4 extra routing warps).
_THREADS = 384  # capacity: fixed: the kernel's block size at 8 tokens

_UNIT_BYTES = 32 * (HIDDEN // 2 + HIDDEN // 16)  # One FC1 unit's weight + scale bytes.
_ROW2_BYTES = INTER // 2 + INTER // 16  # One FC2 weight row's bytes (values + scales).
_S1 = 6  # FC1 stages (items) per unit.  # capacity: fixed: pipeline stages
_ITEM_BYTES = _UNIT_BYTES // _S1  # capacity: fixed: a ring item's bytes
# The phase lag the work split is balanced for (FC2 of group p - PLAN_LAG beside FC1 of group p).
PLAN_LAG = 2
# The kernel's phase lag (see the module docstring).
KERNEL_LAG = 4

# The kernel's trace-time configuration, beside num_ctas, nb2_cap and cluster2, which the state adds.
_BUILD_CONFIG: Dict[str, int] = {
    "m_max": ENGINE_TOKENS,
    "fused_router": 1,
    "shared": 1,
    "sfa_cp": 1,
    "b2img": 1,
    "ar_pre": 1,
    "stages": 6,
    "early0_n": 3,
    "reader_fast": 1,
    "b1wide": 1,
    "lag": KERNEL_LAG,
}

_ENGINE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "m3_moe_kernel_b2lag.py")
_modules: Dict[tuple, object] = {}
_compiled: Dict[tuple, object] = {}
_CLUSTER2_FITS: Dict[str, Tuple[bool, str]] = {}
_CLUSTER2_WARNED: set = set()


def cluster2_fits(device: torch.device, ctas: int, threads: int) -> Tuple[bool, str]:
    """Whether `ctas` CTAs of `threads` threads, one per SM (the kernel's shared memory), launched as clusters of
    2 can all be resident on `device` at once (the kernel's CTAs wait on each other): cuOccupancyMaxActiveClusters
    of a stand-in kernel with the per-block shared-memory maximum. Returns (fits, detail); an error answers False."""
    key = f"{device}:{ctas}:{threads}"
    hit = _CLUSTER2_FITS.get(key)
    if hit is not None:
        return hit
    try:
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc

        major, minor = torch.cuda.get_device_capability(device)
        with torch.cuda.device(device):
            torch.cuda.synchronize()
            err, prog = nvrtc.nvrtcCreateProgram(
                b'extern "C" __global__ void m3_moe_cluster_probe() {}',
                b"m3_moe_cluster_probe.cu",
                0,
                [],
                [],
            )
            assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS, err
            opts = [f"--gpu-architecture=sm_{major}{minor}".encode()]
            (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
            assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS, err
            err, size = nvrtc.nvrtcGetCUBINSize(prog)
            assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS, err
            cubin = b" " * size
            (err,) = nvrtc.nvrtcGetCUBIN(prog, cubin)
            assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS, err
            nvrtc.nvrtcDestroyProgram(prog)
            err, mod = cu.cuModuleLoadData(cubin)
            assert err == cu.CUresult.CUDA_SUCCESS, err
            try:
                err, fn = cu.cuModuleGetFunction(mod, b"m3_moe_cluster_probe")
                assert err == cu.CUresult.CUDA_SUCCESS, err
                smem = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
                (err,) = cu.cuFuncSetAttribute(
                    fn,
                    cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    smem,
                )
                assert err == cu.CUresult.CUDA_SUCCESS, err
                cfg = cu.CUlaunchConfig()
                cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = ctas, 1, 1
                cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = threads, 1, 1
                cfg.sharedMemBytes = smem
                attr = cu.CUlaunchAttribute()
                attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
                attr.value.clusterDim.x, attr.value.clusterDim.y, attr.value.clusterDim.z = 2, 1, 1
                cfg.attrs = [attr]
                cfg.numAttrs = 1
                err, n = cu.cuOccupancyMaxActiveClusters(fn, cfg)
                assert err == cu.CUresult.CUDA_SUCCESS, err
            finally:
                cu.cuModuleUnload(mod)
        res = (
            2 * int(n) >= ctas,
            f"{int(n)} clusters of 2 resident at {smem} B shared memory, {ctas} CTAs",
        )
    except Exception as exc:  # noqa: BLE001 - any failure: do not launch clusters the device may not hold
        res = (False, f"cluster occupancy query failed: {exc!r}")
    _CLUSTER2_FITS[key] = res
    return res


def _kernel_module(config: dict, path: str):
    """The kernel file loaded as a module with `M3_CONFIG = config` (its trace-time configuration), once per config."""
    key = (os.path.basename(path),) + tuple(sorted(config.items()))
    mod = _modules.get(key)
    if mod is None:
        name = (
            f"{__name__}_"
            + os.path.splitext(os.path.basename(path))[0]
            + "_"
            + "_".join(f"{k}{v}" for k, v in key[1:])
        )
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        mod.M3_CONFIG = dict(config)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        _modules[key] = mod
    return mod


def _view(t: torch.Tensor, align: int):
    from cutlass.cute.runtime import from_dlpack

    return from_dlpack(t.detach(), assumed_align=align)


def is_supported(device: Optional[torch.device] = None) -> tuple:
    if not torch.cuda.is_available():
        return False, "no CUDA"
    major, _ = torch.cuda.get_device_capability(device)
    if major != 10:
        return False, "needs the sm_100 family (tcgen05 block-scaled NVFP4 MMA)"
    try:
        import cutlass  # noqa: F401
    except ImportError:
        return False, "CuTe DSL (nvidia-cutlass-dsl) is not installed"
    return True, ""


def ar_push_desc(
    mc_ptr: int, flags_ptr: int, rank: int, world: int, max_tokens: int, device
) -> torch.Tensor:
    """The `arp` descriptor that makes a call also push its bf16 output into a multicast all-reduce exchange (set A
    of m3_mc_allreduce's workspace at `mc_ptr`, slot half = the all-reduce CTA's call parity in `flags_ptr`).
    With it the kernel releases its PDL dependents only after every push; without it (enable word 0) the kernel
    pushes nothing."""
    return torch.tensor(
        [1, mc_ptr, flags_ptr, rank, world, max_tokens, 0, 0], dtype=torch.int64, device=device
    )


def _shared_views(shared_weights, who):
    """(gate_up, its scales, down, its scales) of the shared expert as flat uint8 views, checked."""
    if shared_weights is None:
        raise ValueError(f"{who} (shared): shared_weights are required")
    gu_w, gu_sf, dn_w, dn_sf = shared_weights
    want = {"gate_up": (gu_w, (2 * SHARED_INTER, HIDDEN)), "down": (dn_w, (HIDDEN, SHARED_INTER))}
    for name, (t, shape) in want.items():
        if t.dtype != torch.float8_e4m3fn or tuple(t.shape) != shape or not t.is_contiguous():
            raise ValueError(f"{who} (shared): {name} weight must be contiguous e4m3 {shape}")
    if (
        gu_sf.element_size() != 1
        or dn_sf.element_size() != 1
        or gu_sf.numel() != 2 * SHARED_INTER * HIDDEN // 32
        or dn_sf.numel() != HIDDEN * SHARED_INTER // 32
    ):
        raise ValueError(
            f"{who} (shared): the UE8M0 scales must be the swizzled 1-byte [N, K / 32] buffers"
        )
    return (
        gu_w.view(torch.uint8).view(-1),
        gu_sf.view(torch.uint8).reshape(-1),
        dn_w.view(torch.uint8).view(-1),
        dn_sf.view(torch.uint8).reshape(-1),
    )


def make_phase_plan(num_ctas: int, m_max: int, lag: int = PLAN_LAG):
    """The work split of the kernel for each distinct-expert count G (4 .. 4 m_max): FC2 32-row output blocks in
    contiguous per-CTA ranges (the same for every group), and per group p (slots 4 p ..) a range of its unit-major FC1
    stages per CTA, balancing the bytes each CTA streams in phase p (FC1 of group p plus FC2 of group p - lag, and the
    trailing FC2s with the last group). Group 0's ranges are the same for every G (the early group-0 issue knows token
    0's experts only), so the trailing FC2s are not added to a last group that is group 0. Ranges are empty or >= 6
    stages (a unit is split over at most two CTAs); a group too small for every CTA gets whole units on the CTAs with
    the least FC2 work. Returns int32 [4 m_max + 1, num_ctas, m_max + 1] (per group i0 | i1 << 16, then b0 | nb << 16)
    and the largest block count."""
    gcap = TOP_K * m_max
    nb2 = HIDDEN // 32
    plan = torch.zeros(gcap + 1, num_ctas, m_max + 1, dtype=torch.int32)
    nbs = [nb2 // num_ctas + (1 if c < nb2 % num_ctas else 0) for c in range(num_ctas)]
    b0s = [sum(nbs[:c]) for c in range(num_ctas)]
    blk_bytes = 32 * _ROW2_BYTES  # One block, one slot.
    for g in range(TOP_K, gcap + 1):
        ng = (g + 3) // 4
        for c in range(num_ctas):
            plan[g, c, m_max] = b0s[c] | (nbs[c] << 16)
        for p in range(ng):
            n_p = min(4, g - 4 * p)
            total = n_p * U1 * _S1
            fc2 = [0] * num_ctas
            for c in range(num_ctas):
                if p >= lag:
                    fc2[c] += nbs[c] * min(4, g - 4 * (p - lag)) * blk_bytes
                if p == ng - 1 and not (p == 0 and m_max >= 2):
                    for q in range(max(0, ng - lag), ng):
                        fc2[c] += nbs[c] * min(4, g - 4 * q) * blk_bytes
            items = [0] * num_ctas
            if total >= _S1 * num_ctas:

                def counts_for(limit):
                    return [max(_S1, (limit - f) // _ITEM_BYTES) for f in fc2]

                lo, hi = 0, max(fc2) + total * _ITEM_BYTES
                while lo < hi:
                    mid = (lo + hi) // 2
                    if sum(counts_for(mid)) >= total:
                        hi = mid
                    else:
                        lo = mid + 1
                items = counts_for(lo)
                extra = sum(items) - total
                while extra > 0:
                    c = min(
                        (c for c in range(num_ctas) if items[c] > _S1),
                        key=lambda c: (-(fc2[c] + items[c] * _ITEM_BYTES), c),
                    )
                    items[c] -= 1
                    extra -= 1
            else:
                chosen = sorted(sorted(range(num_ctas), key=lambda c: (fc2[c], c))[: total // _S1])
                for c in chosen:
                    items[c] = _S1
            i0 = 0
            for c in range(num_ctas):
                if items[c]:
                    plan[g, c, p] = i0 | ((i0 + items[c]) << 16)
                i0 += items[c]
            assert i0 == total
    return plan, max(nbs)


class M3MoeState:
    """Workspace + compiled kernel for `ENGINE_TOKENS` tokens per call on one device, shared by the layers that run
    on it in one stream order. Build before CUDA-graph capture; the first call compiles."""

    def __init__(
        self,
        device: torch.device,
        num_tokens: int = ENGINE_TOKENS,
        num_ctas: Optional[int] = None,
    ):
        if num_tokens != ENGINE_TOKENS:
            raise ValueError(
                f"m3_moe is built for {ENGINE_TOKENS} tokens per call, not {num_tokens}"
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "M3MoeState allocates and compiles: build it before CUDA-graph capture"
            )
        self.device = torch.device(device)
        ok, why = is_supported(self.device)
        if not ok:
            raise RuntimeError(f"m3_moe: {why}")
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.num_ctas = num_ctas or sms - SHARED_CTAS
        if not MIN_CTAS <= self.num_ctas <= sms - SHARED_CTAS:
            raise ValueError(
                f"m3_moe runs {MIN_CTAS} .. {sms - SHARED_CTAS} routed CTAs beside {SHARED_CTAS} shared-expert "
                f"CTAs (all resident at once), not {self.num_ctas}"
            )
        self.m = num_tokens
        plan, nb_cap = make_phase_plan(self.num_ctas, num_tokens)
        self.config = dict(_BUILD_CONFIG, num_ctas=self.num_ctas, nb2_cap=nb_cap)
        # Clusters of 2 need an even CTA count and every cluster resident at once.
        if self.num_ctas % 2 or SHARED_CTAS % 2:
            fits, detail = False, f"odd CTA counts ({self.num_ctas} + {SHARED_CTAS})"
        else:
            fits, detail = cluster2_fits(self.device, self.num_ctas + SHARED_CTAS, _THREADS)
        if fits:
            self.config["cluster2"] = 1
        elif detail not in _CLUSTER2_WARNED:
            _CLUSTER2_WARNED.add(detail)
            logger.warning(f"m3_moe launches without 2-CTA clusters: {detail}")
        try:
            self.mod = mod = _kernel_module(self.config, _ENGINE_PATH)
        except AssertionError as err:
            raise ValueError(
                f"m3_moe: num_ctas={self.num_ctas} does not fit the shared memory / TMEM budget (fewer CTAs "
                f"means more FC2 blocks per CTA): {err}"
            ) from err
        kw = dict(device=self.device)
        self.plan = plan.to(self.device)
        self.partials = torch.full((mod.G_CAP * U1 * num_tokens * 32,), -1, dtype=torch.int32, **kw)
        self.hbuf32 = torch.zeros(mod.G_CAP * num_tokens * U1 * 4, dtype=torch.int32, **kw)
        self.epochs = torch.zeros(self.num_ctas + mod.NSH, dtype=torch.int32, **kw)
        self.route_dbg = torch.zeros(num_tokens, 8, dtype=torch.int32, **kw)
        self.tdbg = torch.zeros(self.num_ctas + mod.NSH, 64, dtype=torch.int64, **kw)
        self.lgbuf = torch.zeros(mod.LG_REPL * mod.LG_STRIDE, dtype=torch.int64, **kw)
        self._dummy = torch.zeros(4, dtype=torch.int32, **kw)
        self._ar_off = torch.zeros(8, dtype=torch.int64, **kw)
        # Per-group FC2 B images and their unit counters (int32; every group gains CNT_PER_CALL per call).
        self.img32 = torch.zeros(max(1, mod.NG_CAP * mod.IMG_BYTES // 4), dtype=torch.int32, **kw)
        self.cnt = torch.zeros(mod.NG_CAP * 8 + 8, dtype=torch.int32, **kw)
        # The shared expert's h and y_sh as (call tag << 16 | bf16), tag 0 = never written.
        self.hx = torch.zeros(num_tokens * SHARED_INTER, dtype=torch.int32, **kw)
        self.dnx = torch.zeros(num_tokens * HIDDEN, dtype=torch.int32, **kw)
        # The kernel's 10 trailing operands (the expert L2 warm and the fused boundary all-reduce, neither built in
        # this configuration, so never read): placeholders.
        fz = torch.zeros(16, dtype=torch.int32, **kw)
        self._tail = (
            self._dummy.view(torch.uint8),
            self._dummy.view(torch.uint8),
            self._dummy,
        ) + (fz,) * 7
        self._fn = None

    def layer(
        self,
        w3_w1_weight,
        w3_w1_weight_scale,
        w2_weight,
        w2_weight_scale,
        fc31_alpha,
        fc31_scale_c,
        act_alpha,
        act_beta,
        act_clamp,
        fc2_alpha,
        e_score_correction_bias,
        router_weight=None,
        fc31_input_scale=None,
        shared_weights=None,
    ) -> "M3MoeLayer":
        """One MoE layer's operands (the TRTLLM-Gen NVFP4 expert buffers, read in place, never copied).
        `shared_weights`: the shared expert's (gate_up e4m3 [1536, 6144], its swizzled UE8M0 scales, down e4m3
        [6144, 768], its swizzled UE8M0 scales)."""
        layer = M3MoeLayer(
            self,
            w3_w1_weight,
            w3_w1_weight_scale,
            w2_weight,
            w2_weight_scale,
            fc31_alpha,
            fc31_scale_c,
            act_alpha,
            act_beta,
            act_clamp,
            fc2_alpha,
            e_score_correction_bias,
            router_weight,
            fc31_input_scale,
        )
        layer.shared_weights = _shared_views(shared_weights, "m3_moe")
        layer.shared_mxfp8 = tuple(shared_weights)
        return layer

    def run(self, layer, hidden, out=None, arp=None) -> torch.Tensor:
        m = self.m
        if (
            hidden is None
            or hidden.dtype != torch.bfloat16
            or tuple(hidden.shape) != (m, HIDDEN)
            or not hidden.is_contiguous()
        ):
            raise ValueError(
                f"m3_moe (fused router): expects contiguous bf16 hidden states [{m}, {HIDDEN}]"
            )
        fz = (
            hidden.view(-1).view(torch.int32),
            layer.router_weight.view(-1),
            layer.fc31_input_scale.view(-1),
            self.lgbuf,
        )
        lgv, xq, xs = self._dummy.view(torch.float32), self._dummy, self._dummy
        if out is None:
            out = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=self.device)
        elif (
            out.dtype != torch.bfloat16
            or tuple(out.shape) != (m, HIDDEN)
            or not out.is_contiguous()
        ):
            raise ValueError(f"m3_moe: out must be a contiguous bf16 [{m}, {HIDDEN}] buffer")
        if arp is not None and (
            arp.dtype != torch.int64 or arp.shape != self._ar_off.shape or not arp.is_contiguous()
        ):
            raise ValueError(
                "m3_moe: the all-reduce descriptor must be a contiguous int64 [8] (ar_push_desc)"
            )
        args = (
            layer.w3_w1_weight,
            layer.w3_w1_weight_scale.view(-1),
            layer.w2_weight,
            layer.w2_weight_scale.view(-1),
            lgv,
            layer.bias,
            xq,
            xs,
            layer.escal,
            self.plan.view(-1),
            self.partials,
            self.hbuf32,
            self.epochs,
            out.view(-1),
            self.route_dbg.view(-1),
            self.tdbg.view(-1),
            *fz,
            *layer.shared_weights,
            self.hx,
            self.dnx,
            self._ar_off if arp is None else arp,
            layer.w3_w1_weight_scale.view(torch.uint8).reshape(-1).view(torch.int32),
            layer.w2_weight_scale.view(torch.uint8).reshape(-1).view(torch.int32),
            self.img32,
            self.cnt,
            *self._tail,
        )
        if self._fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("m3_moe compiles on its first call: call it once before capture")
            import cutlass.cute as cute

            # Every operand is 16-byte aligned except the epochs and fc31_input_scale (4 bytes).
            aligns = [16] * len(args)
            aligns[12] = 4
            aligns[18] = 4
            sig = [_view(t, a) for t, a in zip(args, aligns)]
            key = (_ENGINE_PATH,) + tuple(sorted(self.config.items()))
            fn = _compiled.get(key)
            if fn is None:
                fn = _compiled[key] = cute.compile(
                    self.mod.m3_moe,
                    *sig,
                    cute.runtime.make_fake_stream(),
                    options="--enable-tvm-ffi",
                )
            self._fn = fn
        self._fn(*args, torch.cuda.current_stream(self.device).cuda_stream)
        return out


def m3_moe_state(
    device: torch.device, num_tokens: int, num_ctas: Optional[int] = None
) -> Optional[M3MoeState]:
    """The kernel state for `num_tokens` tokens per call, or None for any count but `ENGINE_TOKENS`."""
    if num_tokens != ENGINE_TOKENS:
        return None
    return M3MoeState(device, num_tokens, num_ctas)


class M3MoeLayer:
    """One MoE layer on a :class:`M3MoeState`: `layer(hidden)`. The expert buffers are read in place, never copied;
    the per-expert scalars are packed once (layer constants: rebuild the layer after reloading weights)."""

    shared_weights = None  # The kernel's view of the shared expert.
    shared_mxfp8 = None  # The shared expert's (gate_up, its scales, down, its scales) as given.

    def __init__(
        self,
        state,
        w3_w1_weight,
        w3_w1_weight_scale,
        w2_weight,
        w2_weight_scale,
        fc31_alpha,
        fc31_scale_c,
        act_alpha,
        act_beta,
        act_clamp,
        fc2_alpha,
        bias,
        router_weight=None,
        fc31_input_scale=None,
    ):
        e = NUM_EXPERTS
        expected = {
            "w3_w1_weight": (w3_w1_weight, (e, 2 * INTER, HIDDEN // 2)),
            "w3_w1_weight_scale": (w3_w1_weight_scale, (e, 2 * INTER, HIDDEN // 16)),
            "w2_weight": (w2_weight, (e, HIDDEN, INTER // 2)),
            "w2_weight_scale": (w2_weight_scale, (e, HIDDEN, INTER // 16)),
        }
        for name, (t, shape) in expected.items():
            if t.element_size() != 1 or tuple(t.shape) != shape or not t.is_contiguous():
                raise ValueError(
                    f"m3_moe: {name} is {t.dtype} {tuple(t.shape)}, expected contiguous 1-byte {shape}"
                )
        self.state = state
        self.w3_w1_weight = w3_w1_weight.view(torch.uint8)
        self.w3_w1_weight_scale = w3_w1_weight_scale.view(torch.uint8)
        self.w2_weight = w2_weight.view(torch.uint8)
        self.w2_weight_scale = w2_weight_scale.view(torch.uint8)
        self.escal = torch.stack(
            [fc31_alpha, fc31_scale_c, act_alpha, act_beta, act_clamp, fc2_alpha]
        ).float()
        self.escal = self.escal.reshape(6, e).contiguous()
        if tuple(bias.shape) != (e,):
            raise ValueError(f"m3_moe: the router bias must be [{e}], got {tuple(bias.shape)}")
        self.bias = bias.float().contiguous()
        if (
            router_weight is None
            or fc31_input_scale is None
            or router_weight.dtype != torch.float32
            or tuple(router_weight.shape) != (e, HIDDEN)
            or not router_weight.is_contiguous()
            or fc31_input_scale.dtype != torch.float32
            or fc31_input_scale.numel() != 1
        ):
            raise ValueError(
                "m3_moe (fused router): needs router_weight f32 [128, 6144] and fc31_input_scale f32 [1]"
            )
        self.router_weight = router_weight
        self.fc31_input_scale = fc31_input_scale

    def __call__(
        self,
        hidden: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        arp: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """`hidden`: contiguous bf16 [8, 6144]. `arp` (int64 [8], see :func:`ar_push_desc`): also push the output
        into an all-reduce exchange."""
        return self.state.run(self, hidden, out, arp=arp)
