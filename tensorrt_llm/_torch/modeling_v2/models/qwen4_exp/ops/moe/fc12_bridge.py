# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 fused FC1+SwiGLU+FC2 contiguous MoE bridge.

Key invariants:
  1. Resolves `sm103_fused_fc12_contig` via package import.
  2. Eagerly preloads weights on `core._decode._layers` before CUDA graph capture (never repacks,
     allocates, or compiles during graph capture).
  3. Performs zero-VRAM-overhead in-place `[up64,gate64] -> [gate16,up16]` repacking when all
     active decode buckets stay below `max_m_gate` (default 1024), with explicit opt-in dual-copy
     mode (`TRTLLM_QWEN4_EXP_DEP_FUSED_FC12_DUAL_COPY=1`) for mixed-bucket deployments and strict
     layout ownership tracking keyed by `L.fc1_w.data_ptr()`.
  4. Uses deterministic per-`(core, dev, layer_idx)` counter-slab management.
  5. Honors global PDL (`get_env_enable_pdl()`) and enforces the `l2_atomic` scheduler.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_ptr

import tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops as _cdo
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.moe.fused_moe.quantization import swizzle_sf, unswizzle_sf
from tensorrt_llm._torch.utils import ActivationType as _ActT


def _load_sm103_kernel_cls():
    try:
        from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.sm103_fused_fc12_contig import (
            Sm103BlockScaledContiguousGroupedGemmFusedFc12Kernel,
        )

        return Sm103BlockScaledContiguousGroupedGemmFusedFc12Kernel
    except ImportError:
        here = pathlib.Path(__file__).resolve().parent / "sm103_fused_fc12_contig.py"
        spec = importlib.util.spec_from_file_location("_sm103_fused_fc12_contig", str(here))
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod.Sm103BlockScaledContiguousGroupedGemmFusedFc12Kernel


Sm103BlockScaledContiguousGroupedGemmFusedFc12Kernel = _load_sm103_kernel_cls()

_PERM_CACHE: dict = {}
_LAUNCHER_CACHE: dict = {}


def fc12_max_m() -> int:
    return int(os.environ.get("TRTLLM_QWEN4_EXP_DEP_FUSED_FC12_MAX_M", "1024"))


def _up64_gate64_to_gate16_up16_perm(n2: int, device) -> torch.Tensor:
    key = (n2, device)
    p = _PERM_CACHE.get(key)
    if p is not None:
        return p
    inter = n2 // 2
    assert inter % 64 == 0, f"inter={inter} must be multiple of 64"
    idx = []
    for s in range(inter // 16):
        b = s // 4
        off = (s % 4) * 16
        gate_src = b * 128 + 64 + off
        up_src = b * 128 + off
        idx.extend(range(gate_src, gate_src + 16))
        idx.extend(range(up_src, up_src + 16))
    p = torch.tensor(idx, dtype=torch.long, device=device)
    _PERM_CACHE[key] = p
    return p


def _layer_key(L) -> int:
    # Key by underlying fc1_w storage pointer (scoped to `core`, never a module global) so all
    # NamedTuple target views (_decode, _verify, _graph, _prefill) wrapping the same GPU weight
    # tensor observe the exact same layout tag and never double-repack.
    return L.fc1_w.data_ptr()


def get_fc1_layout(core, L) -> str:
    return getattr(core, "_fc12_layouts", {}).get(_layer_key(L), "up64_gate64")


def _set_fc1_layout(core, L, layout: str) -> None:
    d = getattr(core, "_fc12_layouts", None)
    if d is None:
        d = {}
        core._fc12_layouts = d
    d[_layer_key(L)] = layout


def get_fc12_repacked(core, L):
    return getattr(core, "_fc12_repacked", {}).get(_layer_key(L), None)


def _set_fc12_repacked(core, L, val) -> None:
    d = getattr(core, "_fc12_repacked", None)
    if d is None:
        d = {}
        core._fc12_repacked = d
    d[_layer_key(L)] = val


def clear_fc12_repacked(core, L) -> None:
    d = getattr(core, "_fc12_repacked", None)
    if d is not None:
        d.pop(_layer_key(L), None)


def _repack_layer_fc1(core, L, hidden: int, in_place: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack one layer's FC1 weights & scales from [up64,gate64] to [gate16,up16].
    State is stored on `core` keyed by `id(L)` (compatible with @dataclass(slots=True) _LayerWeights
    and strictly scoped to `core`'s lifetime so zero cross-engine aliasing is possible).
    """
    if get_fc1_layout(core, L) == "gate16_up16":
        return L.fc1_w.view(torch.float4_e2m1fn_x2), L.fc1_s.view(torch.uint8)
    cached = get_fc12_repacked(core, L)
    if cached is not None:
        return cached
    assert not torch.cuda.is_current_stream_capturing(), (
        "fc12_bridge: FC1 weight repacking must happen eagerly before CUDA graph capture"
    )
    w1_u8 = L.fc1_w.view(torch.uint8)
    s1_u8 = L.fc1_s.view(torch.uint8)
    E, n2, _ = w1_u8.shape
    perm = _up64_gate64_to_gate16_up16_perm(n2, w1_u8.device)
    w1_tmp = w1_u8.index_select(1, perm).contiguous()
    s1_in = s1_u8.view(E, -1).contiguous()
    s1_tmp = torch.empty_like(s1_in)
    for e in range(E):
        un = unswizzle_sf(s1_in[e], n2, hidden, 16).view(n2, hidden // 16)
        un_p = un.index_select(0, perm).contiguous()
        s1_tmp[e].copy_(swizzle_sf(un_p, n2, hidden, 16).view(-1))
    if in_place:
        # Zero extra VRAM: overwrite L.fc1_w & L.fc1_s in-place and tag layout on core.
        w1_u8.copy_(w1_tmp)
        s1_u8.view(E, -1).copy_(s1_tmp)
        del w1_tmp, s1_tmp
        _set_fc1_layout(core, L, "gate16_up16")
        return L.fc1_w.view(torch.float4_e2m1fn_x2), L.fc1_s.view(torch.uint8)
    res = (w1_tmp.view(torch.float4_e2m1fn_x2), s1_tmp.contiguous())
    _set_fc12_repacked(core, L, res)
    return res


def get_trunk_layers(core):
    dec = getattr(core, "_decode", None)
    layers = getattr(dec, "_layers", None) if dec is not None else None
    if layers is None:
        layers = getattr(core, "_layers", None) or getattr(core, "layers", None)
    return layers


def preload_core_fc12(core, max_g_served: int | None = None, max_m_hint: int = 16384) -> bool:
    """Eagerly repack all trunk MoE layers + pre-size runner workspace BEFORE CUDA graph capture.
    Returns True if FC12 is ready for this core; raises on any real error (never silently swallows).
    """
    if os.environ.get("TRTLLM_QWEN4_EXP_DEP_FUSED_FC12", "0") != "1":
        return False
    assert not torch.cuda.is_current_stream_capturing(), (
        "preload_core_fc12 cannot run during capture"
    )
    layers = get_trunk_layers(core)
    assert layers is not None and len(layers) > 0, (
        "preload_core_fc12: cannot find trunk layers on core"
    )
    gate_max = fc12_max_m()
    # Use zero-VRAM in-place repack ONLY when we know no served decode bucket >= gate_max AND
    # caller has not explicitly requested dual-copy mode (mixed small+large buckets or eager v34 oracle).
    dual_copy = os.environ.get("TRTLLM_QWEN4_EXP_DEP_FUSED_FC12_DUAL_COPY", "0") == "1"
    in_place_env = os.environ.get("TRTLLM_QWEN4_EXP_DEP_FUSED_FC12_INPLACE", "1") != "0"
    in_place = (
        in_place_env and not dual_copy and max_g_served is not None and max_g_served < gate_max
    )
    for L in layers:
        if getattr(L, "fc1_w", None) is not None and getattr(L, "fc1_s", None) is not None:
            _repack_layer_fc1(core, L, core.hidden, in_place=in_place)
    core._fc12_in_place = in_place
    core._fc12_preloaded = True
    # Pre-allocate runner workspace up to max_m_hint so graph capture NEVER allocates.
    L0 = layers[0]
    dev = L0.fc1_w.device
    inter = L0.fc1_w.shape[1] // 2
    mma_n = int(os.environ.get("TRTLLM_QWEN4_EXP_DEP_FUSED_FC12_N", "128"))
    runner = _get_runner(core, dev, mma_n=mma_n, tile=128)
    runner.ensure_workspace(max(max_m_hint, 16384), inter, core.hidden, dev, num_layers=len(layers))
    return True


class _Sm103ContigFc12Runner:
    def __init__(self, num_experts, topk, local_experts, mma_n=128, tile_size=128, use_pdl=True):
        self.num_experts = num_experts
        self.topk = topk
        self.local_experts = local_experts
        self.tile_size = tile_size
        self.use_pdl = bool(use_pdl)
        mma_tiler = (tile_size, mma_n, 256)
        mma_inst_shape = (tile_size, mma_n, 64)
        cluster_shape_mn = (1, 1)
        self.max_active_clusters = _cdo.get_max_activate_clusters(1)
        self.gemm = Sm103BlockScaledContiguousGroupedGemmFusedFc12Kernel(
            16,
            mma_inst_shape,
            mma_tiler,
            cluster_shape_mn,
            True,
            topk=topk,
            use_pdl=self.use_pdl,
            swiglu_limit=-1.0,
            scheduler="l2_atomic",
            activation_type=_ActT.Swiglu,
            contiguous_fc2_out=True,
        )
        self._compiled = None
        self._ws_cap = 0
        self._fc1_c = None
        self._fc1_sfc = None
        self._ctrs_slab = None
        self._ctr_slots = 0
        self._out_y = None
        self._dummy_wts = None
        self._layer_ptr_to_idx: dict[int, int] = {}

    def ensure_workspace(self, cap: int, inter: int, hidden: int, dev, num_layers: int = 64):
        need_slots = max(int(num_layers), 64)
        if self._fc1_c is not None and self._ws_cap >= cap and self._ctr_slots >= need_slots:
            return
        assert not torch.cuda.is_current_stream_capturing(), (
            f"fc12_bridge: workspace growth (cap={cap} > {self._ws_cap}) forbidden during CUDA graph capture"
        )
        self._ws_cap = cap
        self._fc1_c = torch.empty((cap, inter // 2), dtype=torch.uint8, device=dev)
        sf_rows = ((cap + 127) // 128) * 128
        sf_cols = (((inter // 16) + 3) // 4) * 4
        self._fc1_sfc = torch.empty((sf_rows * sf_cols,), dtype=torch.uint8, device=dev)
        self._ctr_stride = cap // self.tile_size + 4
        self._ctr_slots = need_slots
        self._ctrs_slab = torch.zeros(
            (self._ctr_slots, self._ctr_stride), dtype=torch.int32, device=dev
        )
        self._out_y = torch.empty((cap, hidden), dtype=torch.bfloat16, device=dev)
        self._dummy_wts = torch.ones((1, self.topk), dtype=torch.float32, device=dev)

    def _build(self):
        gemm = self.gemm
        topk_cx = self.topk
        max_act = self.max_active_clusters

        @cute.jit
        def _run(
            a_ptr,
            b_ptr,
            c_ptr,
            sfa_ptr,
            sfb_ptr,
            sfc_ptr,
            norm_c_ptr,
            t2e_ptr,
            t2lim_ptr,
            p2e_ptr,
            non_exit_ptr,
            a1_ptr,
            a2_ptr,
            ready_ptr,
            sched1_ptr,
            sched2_ptr,
            w2_ptr,
            out_ptr,
            w2_sf_ptr,
            dummy_wts_ptr,
            M_in,
            K_in,
            N_fc1,
            L_in,
            max_m,
            num_tiles,
            seq_out,
            stream,
        ):
            import cutlass.utils.blockscaled_layout as bsu

            a_t = cute.make_tensor(
                a_ptr, cute.make_ordered_layout((M_in, K_in, 1), order=(1, 0, 2))
            )
            b_t = cute.make_tensor(
                b_ptr, cute.make_ordered_layout((N_fc1, K_in, L_in), order=(1, 0, 2))
            )
            inter = N_fc1 // 2
            c_t = cute.make_tensor(
                c_ptr, cute.make_ordered_layout((max_m, inter, 1), order=(1, 0, 2))
            )
            sfa_t = cute.make_tensor(
                sfa_ptr, cute.make_ordered_layout((M_in, K_in // 16, 1), order=(1, 0, 2))
            )
            sfb_t = cute.make_tensor(sfb_ptr, bsu.tile_atom_to_shape_SF((N_fc1, K_in, L_in), 16))
            sfc_t = cute.make_tensor(sfc_ptr, bsu.tile_atom_to_shape_SF((max_m, inter, 1), 16))
            nc_t = cute.make_tensor(norm_c_ptr, cute.make_layout((1,)))
            t2e_t = cute.make_tensor(t2e_ptr, cute.make_layout((num_tiles,)))
            t2lim_t = cute.make_tensor(t2lim_ptr, cute.make_layout((num_tiles,)))
            p2e_t = cute.make_tensor(p2e_ptr, cute.make_layout((max_m,)))
            ne_t = cute.make_tensor(non_exit_ptr, cute.make_layout((1,)))
            a1_t = cute.make_tensor(a1_ptr, cute.make_layout((L_in,)))
            a2_t = cute.make_tensor(a2_ptr, cute.make_layout((L_in,)))
            rdy_t = cute.make_tensor(ready_ptr, cute.make_layout((num_tiles,)))
            s1_t = cute.make_tensor(sched1_ptr, cute.make_layout((1,)))
            s2_t = cute.make_tensor(sched2_ptr, cute.make_layout((1,)))
            w2_t = cute.make_tensor(
                w2_ptr, cute.make_ordered_layout((K_in, inter, L_in), order=(1, 0, 2))
            )
            out_t = cute.make_tensor(
                out_ptr, cute.make_ordered_layout((seq_out, K_in, 1), order=(1, 0, 2))
            )
            w2sf_t = cute.make_tensor(w2_sf_ptr, bsu.tile_atom_to_shape_SF((K_in, inter, L_in), 16))
            wts_t = cute.make_tensor(
                dummy_wts_ptr, cute.make_ordered_layout((1, topk_cx), order=(1, 0))
            )
            gemm(
                a_t,
                b_t,
                c_t,
                sfa_t,
                sfb_t,
                sfc_t,
                nc_t,
                t2e_t,
                t2lim_t,
                ne_t,
                a1_t,
                a2_t,
                rdy_t,
                s1_t,
                s2_t,
                w2_t,
                out_t,
                w2sf_t,
                p2e_t,
                wts_t,
                max_act,
                stream,
            )

        return _run

    def _resolve_layer_idx(self, core, L, layer_idx: int | None) -> int:
        if layer_idx is not None:
            return int(layer_idx)
        ptr = L.fc1_w.data_ptr()
        idx = self._layer_ptr_to_idx.get(ptr)
        if idx is not None:
            return idx
        layers = get_trunk_layers(core)
        if layers is not None:
            for i, lyr in enumerate(layers):
                if getattr(lyr, "fc1_w", None) is not None:
                    self._layer_ptr_to_idx[lyr.fc1_w.data_ptr()] = i
            idx = self._layer_ptr_to_idx.get(ptr)
            if idx is not None:
                return idx
        raise RuntimeError(
            "fc12_bridge: could not determine deterministic trunk layer_idx for counter slot"
        )

    def forward(self, core, L, xq, xsf, t2e, t2lim, p2e_use, live, layer_idx: int | None = None):
        if get_fc1_layout(core, L) == "gate16_up16":
            w1_fp4, s1_u8 = L.fc1_w.view(torch.float4_e2m1fn_x2), L.fc1_s.view(torch.uint8)
        else:
            w1_fp4, s1_u8 = _repack_layer_fc1(core, L, core.hidden, in_place=False)
        w2_fp4 = L.fc2_w.view(torch.float4_e2m1fn_x2)
        s2_u8 = L.fc2_s.view(torch.uint8)
        m = int(xq.shape[0])
        max_m = int(p2e_use.shape[0])
        num_tiles = int(t2e.shape[0])
        inter = int(w1_fp4.shape[1]) // 2
        assert max_m == num_tiles * self.tile_size, (
            f"max_m={max_m} != num_tiles*tile={num_tiles * self.tile_size}"
        )
        assert core.hidden % 128 == 0, f"hidden={core.hidden} must be multiple of 128"

        layers = get_trunk_layers(core)
        n_layers = len(layers) if layers is not None else 64
        capturing = torch.cuda.is_current_stream_capturing()
        # Use persistent workspace when max_m fits (covers all decode CUDA graphs); for rare
        # non-captured large eager prefills (max_m > ws_cap), allocate transient buffers and free
        # them immediately so we never bloat persistent GPU memory.
        if self._fc1_c is None:
            self.ensure_workspace(
                max(min(max_m, 16384), 16384), inter, core.hidden, xq.device, num_layers=n_layers
            )
        if max_m <= self._ws_cap:
            slot = self._resolve_layer_idx(core, L, layer_idx)
            assert 0 <= slot < self._ctr_slots, f"slot={slot} >= ctr_slots={self._ctr_slots}"
            if capturing:
                # In full-model CUDA graph capture, layer 0 clears all layer slots once so layers 1..N-1
                # issue zero cudaMemsetAsync between a2a_disp_poll and Sm103FusedFc12 (100% PDL intact).
                if slot == 0:
                    self._ctrs_slab.zero_()
            else:
                self._ctrs_slab[slot, : num_tiles + 2].zero_()
            fc1_c = self._fc1_c[:max_m]
            fc1_sfc = self._fc1_sfc
            out_y = self._out_y[:max_m]
            ctrs = self._ctrs_slab[slot]
        else:
            assert not capturing, (
                f"fc12_bridge: max_m={max_m} exceeds pre-allocated workspace cap={self._ws_cap} during capture"
            )
            fc1_c = torch.empty((max_m, inter // 2), dtype=torch.uint8, device=xq.device)
            sf_rows = ((max_m + 127) // 128) * 128
            sf_cols = (((inter // 16) + 3) // 4) * 4
            fc1_sfc = torch.empty((sf_rows * sf_cols,), dtype=torch.uint8, device=xq.device)
            out_y = torch.empty((max_m, core.hidden), dtype=torch.bfloat16, device=xq.device)
            ctrs = torch.zeros((num_tiles + 4,), dtype=torch.int32, device=xq.device)
        ready_ptr = make_ptr(cutlass.Int32, ctrs.data_ptr(), cute.AddressSpace.gmem)
        s1_ptr = make_ptr(cutlass.Int32, ctrs.data_ptr() + num_tiles * 4, cute.AddressSpace.gmem)
        s2_ptr = make_ptr(
            cutlass.Int32, ctrs.data_ptr() + (num_tiles + 1) * 4, cute.AddressSpace.gmem
        )
        st = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        args = (
            make_ptr(cutlass.Float4E2M1FN, xq.data_ptr(), cute.AddressSpace.gmem, assumed_align=32),
            make_ptr(
                cutlass.Float4E2M1FN, w1_fp4.data_ptr(), cute.AddressSpace.gmem, assumed_align=32
            ),
            make_ptr(
                cutlass.Float4E2M1FN, fc1_c.data_ptr(), cute.AddressSpace.gmem, assumed_align=32
            ),
            make_ptr(
                cutlass.Float8E4M3FN, xsf.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                cutlass.Float8E4M3FN, s1_u8.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                cutlass.Float8E4M3FN, fc1_sfc.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(cutlass.Float32, L.global_sf.data_ptr(), cute.AddressSpace.gmem),
            make_ptr(cutlass.Int32, t2e.data_ptr(), cute.AddressSpace.gmem),
            make_ptr(cutlass.Int32, t2lim.data_ptr(), cute.AddressSpace.gmem),
            make_ptr(cutlass.Int32, p2e_use.data_ptr(), cute.AddressSpace.gmem),
            make_ptr(cutlass.Int32, live.data_ptr(), cute.AddressSpace.gmem),
            make_ptr(cutlass.Float32, L.alpha1.data_ptr(), cute.AddressSpace.gmem),
            make_ptr(cutlass.Float32, L.alpha2.data_ptr(), cute.AddressSpace.gmem),
            ready_ptr,
            s1_ptr,
            s2_ptr,
            make_ptr(
                cutlass.Float4E2M1FN, w2_fp4.data_ptr(), cute.AddressSpace.gmem, assumed_align=32
            ),
            make_ptr(cutlass.BFloat16, out_y.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(
                cutlass.Float8E4M3FN, s2_u8.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(cutlass.Float32, self._dummy_wts.data_ptr(), cute.AddressSpace.gmem),
            cutlass.Int64(m),
            cutlass.Int64(core.hidden),
            cutlass.Int64(w1_fp4.shape[1]),
            cutlass.Int64(w1_fp4.shape[0]),
            cutlass.Int64(max_m),
            cutlass.Int64(num_tiles),
            cutlass.Int64(max_m),
            st,
        )
        if self._compiled is None:
            assert not capturing, (
                "fc12_bridge: cute.compile must run eagerly before CUDA graph capture"
            )
            self._compiled = cute.compile(self._build(), *args)
        self._compiled(*args)
        return out_y


def _get_runner(core, dev, mma_n: int = 128, tile: int = 128) -> _Sm103ContigFc12Runner:
    _ep = getattr(core, "num_experts_phys", core.num_experts)
    pdl_env = os.environ.get("TRTLLM_QWEN4_EXP_DEP_FUSED_FC12_PDL", "").strip()
    use_pdl = (pdl_env == "1") if pdl_env else bool(get_env_enable_pdl())
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    key = (id(core), dev_idx, _ep, core.topk, core.local_experts, mma_n, tile, use_pdl)
    r = _LAUNCHER_CACHE.get(key)
    if r is None:
        r = _Sm103ContigFc12Runner(
            _ep, core.topk, core.local_experts, mma_n=mma_n, tile_size=tile, use_pdl=use_pdl
        )
        _LAUNCHER_CACHE[key] = r
    return r


def run_dep_fused_fc12(
    core, L, xq, xsf, t2e, t2lim, p2e_use, live, tile: int = 128, layer_idx: int | None = None
):
    m = int(xq.shape[0])
    mma_n = int(os.environ.get("TRTLLM_QWEN4_EXP_DEP_FUSED_FC12_N", "128" if m <= 1280 else "256"))
    runner = _get_runner(core, xq.device, mma_n=mma_n, tile=tile)
    return runner.forward(core, L, xq, xsf, t2e, t2lim, p2e_use, live, layer_idx=layer_idx)
