# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host side of the ``dep_mk_front`` dense GEMM core (``gemm_core.cuh``): NVRTC build per variant,
SWIZZLE_128B tensor maps, launch.

``GemmCore(nt, halves, cluster, stages)`` is one compiled variant: ``Y[rows, N] = X[rows, K] W[N, K]^T``
for BF16 X / W / Y, ``rows <= 128 * halves``, ``K % 64 == 0``, ``N % 8 == 0``. The grid is
``ceil(N / nt)`` CTAs rounded up to the cluster size (the CTAs past N load zero-filled boxes and
store nothing). ``plan(x, w, y)`` builds the two tensor maps on the host (passed
as kernel parameters by value: a launch captured in a CUDA graph carries them); ``launch(plan)``
launches on the current stream, with PDL when ``pdl``.

Nothing here allocates or compiles inside a CUDA-graph capture: compile and plan before capture.
"""

from __future__ import annotations

import ctypes
import functools
import os
import threading
from dataclasses import dataclass
from typing import Dict, Tuple

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC_FILE = os.path.join(_HERE, "gemm_core.cuh")
_LOCK = threading.Lock()


def _check(r):
    if int(r[0]) != 0:
        raise RuntimeError(f"dep_mk_front gemm core: CUDA/NVRTC error {r!r}")
    return r[1] if len(r) == 2 else r[1:]


@functools.lru_cache(maxsize=None)
def source() -> str:
    with open(_SRC_FILE) as f:
        return f.read()


def smem_bytes(nt: int, halves: int, stages: int, pair: bool = False, ks: int = 1) -> int:
    """Dynamic shared memory of a variant: ``stages`` x (X part + W part, 1 KiB aligned) + 1 KiB alignment slack."""
    if pair:
        a = 128 * 128 * ks
        b = (nt // 2 * 128 + 1023) // 1024 * 1024 * ks
    else:
        a = halves * 128 * 128
        b = (nt * 128 + 1023) // 1024 * 1024
    return stages * (a + b) + 1024


def max_stages(
    nt: int, halves: int, device_index: int, cap: int = 12, pair: bool = False, ks: int = 1
) -> int:
    """The deepest ring that fits the device's opt-in shared memory per block (static barriers: 256 B)."""
    optin = torch.cuda.get_device_properties(device_index).shared_memory_per_block_optin
    per = smem_bytes(nt, halves, 1, pair, ks) - 1024
    return max(2, min(cap, (optin - 1024 - 256) // per))


def compile_cubin(
    src: str, defines: Tuple[str, ...], arch: str = "sm_107a", name: bytes = b"dep_mk.cu"
) -> bytes:
    from cuda.bindings import nvrtc

    prog = _check(nvrtc.nvrtcCreateProgram(src.encode(), name, 0, [], []))
    opts = [f"--gpu-architecture={arch}".encode(), b"-std=c++17", b"-default-device", b"-lineinfo"]
    opts += [f"-D{d}".encode() for d in defines]
    r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    if int(r[0]) != 0:
        size = _check(nvrtc.nvrtcGetProgramLogSize(prog))
        log = b" " * size
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError("dep_mk_front: NVRTC compile failed:\n" + log.decode(errors="replace"))
    size = _check(nvrtc.nvrtcGetCUBINSize(prog))
    cubin = b" " * size
    _check(nvrtc.nvrtcGetCUBIN(prog, cubin))
    return cubin


def load_function(cubin: bytes, name: str, smem: int, device_index: int):
    from cuda.bindings import driver as cu

    with torch.cuda.device(device_index):
        torch.zeros(1, device=torch.device("cuda", device_index))
        module = _check(cu.cuModuleLoadData(cubin))
        fn = _check(cu.cuModuleGetFunction(module, name.encode()))
        attr = cu.CUfunction_attribute
        _check(
            (
                cu.cuFuncSetAttribute(
                    fn, attr.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(smem)
                )[0],
                None,
            )
        )
        regs = int(_check(cu.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_NUM_REGS, fn)))
        local = int(_check(cu.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn)))
    return module, fn, {"regs": regs, "local": local}


class TmapParam(ctypes.Structure):
    """A CUtensorMap by value (the kernel's ``__grid_constant__`` parameter)."""

    _fields_ = [("opaque", ctypes.c_uint64 * 16)]


def tensor_map_2d(t: torch.Tensor, box_rows: int, box_cols: int = 64) -> TmapParam:
    """The SWIZZLE_128B tensor map over a row-major BF16 ``[rows, cols]`` (host only: safe under capture)."""
    from cuda.bindings import driver as cu

    assert t.dtype == torch.bfloat16 and t.dim() == 2 and t.stride(1) == 1
    rows, cols = t.shape
    err, tmap = cu.cuTensorMapEncodeTiled(
        cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        2,
        t.data_ptr(),
        [cu.cuuint64_t(cols), cu.cuuint64_t(rows)],
        [cu.cuuint64_t(t.stride(0) * 2)],
        [cu.cuuint32_t(box_cols), cu.cuuint32_t(box_rows)],
        [cu.cuuint32_t(1), cu.cuuint32_t(1)],
        cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    )
    if int(err) != 0:
        raise RuntimeError(f"dep_mk_front: cuTensorMapEncodeTiled {err!r} for {tuple(t.shape)}")
    p = TmapParam()
    for i, v in enumerate(tmap.opaque):
        p.opaque[i] = int(v)
    return p


def launch_raw(
    fn, grid: int, block: int, smem: int, cluster: int, pdl: bool, params, stream
) -> None:
    """cuLaunchKernelEx with ``params`` = ctypes objects in kernel-parameter order (void** built here)."""
    from cuda.bindings import driver as cu

    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = int(grid), 1, 1
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = int(block), 1, 1
    cfg.sharedMemBytes = int(smem)
    cfg.hStream = cu.CUstream(stream.cuda_stream)
    attrs = []
    if cluster > 1:
        a1 = cu.CUlaunchAttribute()
        a1.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        a1.value.clusterDim.x, a1.value.clusterDim.y, a1.value.clusterDim.z = int(cluster), 1, 1
        attrs.append(a1)
    if pdl:
        a2 = cu.CUlaunchAttribute()
        a2.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        a2.value.programmaticStreamSerializationAllowed = 1
        attrs.append(a2)
    cfg.attrs = attrs
    cfg.numAttrs = len(attrs)
    ptrs = (ctypes.c_void_p * len(params))(*[ctypes.addressof(p) for p in params])
    _check((cu.cuLaunchKernelEx(cfg, fn, ctypes.addressof(ptrs), 0)[0], None))


def max_active_clusters(fn, block: int, smem: int, cluster: int, grid: int) -> int:
    """How many clusters of ``cluster`` CTAs of ``fn`` the device holds at once (one wave)."""
    from cuda.bindings import driver as cu

    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = int(grid), 1, 1
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = int(block), 1, 1
    cfg.sharedMemBytes = int(smem)
    a1 = cu.CUlaunchAttribute()
    a1.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    a1.value.clusterDim.x, a1.value.clusterDim.y, a1.value.clusterDim.z = int(cluster), 1, 1
    cfg.attrs = [a1]
    cfg.numAttrs = 1
    return int(_check(cu.cuOccupancyMaxActiveClusters(fn, cfg)))


STAMP_WORDS = 16  # u64 words per CTA in a stamp buffer (gemm_core.cuh kStampWords)


class PrepParam(ctypes.Structure):
    """``depmk::PrepParam`` by value: the arguments of the elected pair kernel's prep epilogue (``prep``)."""

    _fields_ = [
        ("qkv_out", ctypes.c_void_p),
        ("gate_out", ctypes.c_void_p),
        ("q8", ctypes.c_void_p),
        ("pool", ctypes.c_void_p),
        ("block_tables", ctypes.c_void_p),
        ("seq_lens", ctypes.c_void_p),
        ("positions", ctypes.c_void_p),
        ("cos_sin", ctypes.c_void_p),
        ("orig_quant", ctypes.c_void_p),
        ("quant_orig", ctypes.c_void_p),
        ("bmm1", ctypes.c_void_p),
        ("bmm2", ctypes.c_void_p),
        ("cu_seqlens", ctypes.c_void_p),
        ("bt_stride_seq", ctypes.c_longlong),
        ("bt_stride_kv", ctypes.c_longlong),
        ("qkv_out_stride", ctypes.c_int),
        ("gate_out_stride", ctypes.c_int),
        ("num_seqs", ctypes.c_int),
        ("rows_per_seq", ctypes.c_int),
        ("log2_p", ctypes.c_int),
        ("eps", ctypes.c_float),
        ("q_scale", ctypes.c_float),
        ("bmm1_host", ctypes.c_float),
        ("o_scale", ctypes.c_float),
        ("pad", ctypes.c_int),
    ]


def prep_param(
    qkv_out: torch.Tensor,
    gate_out: torch.Tensor,
    q_fp8: torch.Tensor,
    kv_pool: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    positions,
    cos_sin,
    kv_scale_orig_quant: torch.Tensor,
    kv_scale_quant_orig: torch.Tensor,
    bmm1_scale: torch.Tensor,
    bmm2_scale: torch.Tensor,
    cu_seqlens: torch.Tensor,
    eps: float,
    q_scale: float,
    bmm1_host: float,
    o_scale: float,
    num_seqs: int,
    rows_per_seq: int,
) -> PrepParam:
    """The prep epilogue's arguments, with the TEP op ``multi_request_prep_append``'s meaning: ``qkv_out`` BF16
    ``[rows, (H + 2 G) 64]``, ``gate_out`` BF16 ``[rows, H 64]``, ``q_fp8`` E4M3 ``[rows, H, 64]`` (contiguous), the
    E4M3 pool ``[pages, G, P, 64]`` (contiguous, P a power of two), the int32 block table ``[>= B, 2, pages]``, int32
    ``seq_lens`` (lengths including this step's rows), int32 ``positions`` and the fp32 ``[positions, 2, 32]`` RoPE
    table (or both None: no RoPE), fp32 scales, ``bmm1`` (2 words), ``bmm2`` (1), int32 ``cu_seqlens`` (B + 1).
    Host only: safe under capture."""
    page = kv_pool.shape[2]
    if (
        qkv_out.dtype != torch.bfloat16
        or gate_out.dtype != torch.bfloat16
        or qkv_out.stride(-1) != 1
        or gate_out.stride(-1) != 1
        or not q_fp8.is_contiguous()
        or kv_pool.dtype != torch.float8_e4m3fn
        or kv_pool.dim() != 4
        or not kv_pool.is_contiguous()
        or page & (page - 1)
        or kv_pool.shape[3] != 64
        or block_tables.dtype != torch.int32
        or block_tables.stride(-1) != 1
        or block_tables.shape[1] != 2
        or seq_lens.dtype != torch.int32
        or cu_seqlens.dtype != torch.int32
        or (
            positions is not None
            and (positions.dtype != torch.int32 or not positions.is_contiguous())
        )
        or (cos_sin is not None and (cos_sin.dtype != torch.float32 or not cos_sin.is_contiguous()))
        or (positions is None) != (cos_sin is None)
    ):
        raise ValueError("dep_mk_front prep epilogue: argument dtypes / layouts")
    p = PrepParam()
    p.qkv_out, p.gate_out, p.q8, p.pool = (
        qkv_out.data_ptr(),
        gate_out.data_ptr(),
        q_fp8.data_ptr(),
        kv_pool.data_ptr(),
    )
    p.block_tables, p.seq_lens = block_tables.data_ptr(), seq_lens.data_ptr()
    p.positions = 0 if positions is None else positions.data_ptr()
    p.cos_sin = 0 if cos_sin is None else cos_sin.data_ptr()
    p.orig_quant, p.quant_orig = kv_scale_orig_quant.data_ptr(), kv_scale_quant_orig.data_ptr()
    p.bmm1, p.bmm2, p.cu_seqlens = (
        bmm1_scale.data_ptr(),
        bmm2_scale.data_ptr(),
        cu_seqlens.data_ptr(),
    )
    p.bt_stride_seq, p.bt_stride_kv = block_tables.stride(0), block_tables.stride(1)
    p.qkv_out_stride, p.gate_out_stride = qkv_out.stride(0), gate_out.stride(0)
    p.num_seqs, p.rows_per_seq, p.log2_p = num_seqs, rows_per_seq, page.bit_length() - 1
    p.eps, p.q_scale, p.bmm1_host, p.o_scale = eps, q_scale, bmm1_host, o_scale
    return p


@dataclass
class PackedWeight:
    """A weight ``W[N, K]`` re-laid for the pair kernel's ``wlayout`` (same values; see ``pack_weight``)."""

    t: torch.Tensor  # 2-D BF16 view [rows, 64] that the tensor map covers
    n: int
    k: int
    ld: int  # layout 1: the padded N (rows of one k-block); else 0
    layout: int
    nt: int


def pack_weight(w: torch.Tensor, nt: int, layout: int) -> PackedWeight:
    """Re-lay ``W[N, K]`` (BF16, row-major) for the pair kernel; the values and the smem stage bytes are unchanged.

    ``layout`` 1: k-blocked ``[K / 64][Npad][64]`` (all weight rows of one 64-wide k-block contiguous, Npad = the
    pair tiles' N rounded up to ``nt``); 2: CTA-tiled ``[2 * pairs][K / 64][nt / 2][64]`` (each CTA's slab one
    contiguous stream). The padding rows are zero, as the row-major path's out-of-bounds boxes are.
    """
    assert w.dtype == torch.bfloat16 and w.dim() == 2 and w.is_contiguous() and layout in (1, 2)
    n, k = w.shape
    assert k % 64 == 0 and nt % 16 == 0
    pairs = -(-n // nt)
    npad = pairs * nt
    kbs = k // 64
    wp = torch.zeros(npad, k, dtype=w.dtype, device=w.device)
    wp[:n].copy_(w)
    if layout == 1:
        t = wp.view(npad, kbs, 64).permute(1, 0, 2).contiguous().view(kbs * npad, 64)
        ld = npad
    else:
        t = wp.view(2 * pairs, nt // 2, kbs, 64).permute(0, 2, 1, 3).contiguous().view(-1, 64)
        ld = 0
    del wp
    return PackedWeight(t, n, k, ld, layout, nt)


@dataclass
class GemmPlan:
    x: torch.Tensor
    w: torch.Tensor
    y: torch.Tensor
    params: tuple  # ctypes kernel parameters, in order
    grid: int


class GemmCore:
    """One compiled variant of ``dep_mk_gemm_core``."""

    def __init__(
        self,
        nt: int,
        halves: int = 2,
        cluster: int = 2,
        stages: int = 6,
        pdl: bool = True,
        device_index: int = None,
        pair: bool = False,
        xmc: int = 1,
        probe: int = 0,
        group: int = 1,
        pf: int = 0,
        ks: int = 1,
        wlayout: int = 0,
        stamp: bool = False,
        elect: bool = False,
        prep: int = 0,
        permuted: bool = False,
        heads: Tuple[int, int] = (128, 16),
        x2: int = 0,
        stg: int = 0,
    ) -> None:
        """``pair``: the 2-CTA (cta_group::2) kernel, ``nt`` weight rows per CTA pair (halves 2, cluster 2 x ``xmc``:
        ``xmc`` pairs share each X box by multicast). ``probe`` (profiling only, wrong values): 1 = X read once per
        ring, 2 = W likewise, 4 = no MMA. ``group`` (pair): stages freed ``group`` at a time, no per-stage fence or
        descriptor build. ``pf`` (pair): W boxes requested into L2 ``pf`` k-blocks ahead of the ring.
        ``elect`` (pair): ``dep_mk_gemm_core2e``, the same GEMM with whole-warp producer and issuer loops (each TMA /
        MMA / commit issued by an ``elect.sync`` lane), the same bits. ``prep`` (elected only): the epilogue is the
        attention's decode prep (1: no RoPE, 2: RoPE) over ``heads`` = (query, key-value) heads of the projection
        layout (q / gate interleaved per head, then k, then v; ``permuted``: q, k, v, gate); ``nt`` a multiple of 64.
        ``x2`` (prep only, default 0 = off): the prep epilogue's paired instruction forms (gemm_core.cuh
        DEP_MK_FRONT_PREP_X2), the same bits: 1 = each adjacent element pair rounded to BF16 by one
        cvt.rn.bf16x2.f32, 2 = 1 plus .f32x2 multiplies / adds / FMAs. ``stg`` (prep only, default 0 = off): the
        prep's BF16 and E4M3 Q stores (2: and the K / V pool copies) staged through smem and issued
        row-contiguous (DEP_MK_FRONT_PREP_STG), the same bytes. Probes (profiling only, wrong values):
        8 = no prep epilogue work, 16 = no prep stores, 32 = no prep arithmetic."""
        if nt % 16 or not 16 <= nt <= 256:
            raise ValueError(f"dep_mk_front gemm core: nt {nt} is not a multiple of 16 in 16..256")
        if xmc not in (1, 2, 4) or (xmc > 1 and not pair):
            raise ValueError(f"dep_mk_front gemm core: X multicast over {xmc} pairs")
        if pair:
            halves, cluster = 2, 2 * xmc
        if (halves * 128 // cluster) % 8:
            raise ValueError("dep_mk_front gemm core: X rows per CTA must be a multiple of 8")
        self.device_index = torch.cuda.current_device() if device_index is None else device_index
        if group not in (1, 2, 4) or (group > 1 and not pair):
            raise ValueError(f"dep_mk_front gemm core: group {group}")
        if stages <= 0:
            stages = max_stages(nt, halves, self.device_index, pair=pair, ks=ks)
            stages -= stages % group
        if stages % group:
            raise ValueError(
                f"dep_mk_front gemm core: {stages} stages are not a multiple of group {group}"
            )
        self.nt, self.halves, self.cluster, self.stages, self.pdl, self.pair = (
            nt,
            halves,
            cluster,
            stages,
            pdl,
            pair,
        )
        self.xmc, self.probe, self.group, self.pf = xmc, probe, group, pf
        if ks not in (1, 2, 4) or (ks > 1 and not pair):
            raise ValueError(f"dep_mk_front gemm core: {ks} k-blocks per stage")
        self.ks = ks
        if wlayout not in (0, 1, 2) or (wlayout and not pair) or (stamp and not pair):
            raise ValueError(
                f"dep_mk_front gemm core: W layout {wlayout} / stamps need the pair kernel"
            )
        self.wlayout, self.stamp = wlayout, bool(stamp)
        if (
            (elect and not pair)
            or (prep and not elect)
            or prep not in (0, 1, 2)
            or (prep and nt % 64)
        ):
            raise ValueError(f"dep_mk_front gemm core: elect {elect} / prep {prep} at nt {nt}")
        self.elect, self.prep, self.permuted, self.heads = (
            bool(elect),
            prep,
            bool(permuted),
            tuple(heads),
        )
        if x2 not in (0, 1, 2) or stg not in (0, 1, 2) or ((x2 or stg) and not prep):
            raise ValueError(
                f"dep_mk_front gemm core: prep form x2 {x2} / stg {stg} at prep {prep}"
            )
        self.x2, self.stg = x2, stg
        # Threads per CTA: producer + issuer warps and 4 epilogue warps (8 with the prep: gemm_core.cuh kThreads2e).
        self.block = 64 + 32 * (8 if prep else 4)
        self.smem = smem_bytes(nt, halves, stages, pair, ks)
        defines = (
            f"DEP_MK_FRONT_NT={nt}",
            f"DEP_MK_FRONT_HALVES={halves}",
            f"DEP_MK_FRONT_CL={cluster}",
            f"DEP_MK_FRONT_STAGES={stages}",
            f"DEP_MK_FRONT_XMC={xmc}",
            f"DEP_MK_FRONT_PROBE={probe}",
            f"DEP_MK_FRONT_GROUP={group}",
            f"DEP_MK_FRONT_PF={pf}",
            f"DEP_MK_FRONT_KS={ks}",
            f"DEP_MK_FRONT_WLAYOUT={wlayout}",
            f"DEP_MK_FRONT_STAMP={int(bool(stamp))}",
            f"DEP_MK_FRONT_PREP={int(bool(prep))}",
            f"DEP_MK_FRONT_PREP_ROPE={int(prep == 2)}",
            f"DEP_MK_FRONT_PREP_PERMUTED={int(bool(permuted))}",
            f"DEP_MK_FRONT_PREP_HQ={heads[0]}",
            f"DEP_MK_FRONT_PREP_HKV={heads[1]}",
            f"DEP_MK_FRONT_PREP_X2={x2}",
            f"DEP_MK_FRONT_PREP_STG={stg}",
        )
        with _LOCK:
            cubin = compile_cubin(source(), defines)
            entry = (
                ("dep_mk_gemm_core2e" if elect else "dep_mk_gemm_core2")
                if pair
                else "dep_mk_gemm_core"
            )
            self._module, self._fn, self.attrs = load_function(
                cubin, entry, self.smem, self.device_index
            )
        if self.cluster > 1:
            self.attrs["max_clusters"] = max_active_clusters(
                self._fn, self.block, self.smem, self.cluster, 2 * self.cluster
            )
        self.name = (
            f"core2:np{nt}_s{stages}" if pair else f"core:nt{nt}_h{halves}_cl{cluster}_s{stages}"
        )
        if xmc > 1:
            self.name += f"_x{xmc}"
        if group > 1:
            self.name += f"_g{group}"
        if pf:
            self.name += f"_pf{pf}"
        if ks > 1:
            self.name += f"_k{ks}"
        if wlayout:
            self.name += f"_w{wlayout}"
        if stamp:
            self.name += "_st"
        if elect:
            self.name += "_e"
        if prep:
            self.name += f"_prep{prep}" + ("p" if permuted else "")
            if x2:
                self.name += f"_x2f{x2}"
            if stg:
                self.name += f"_stg{stg}"
        if probe:
            self.name += f"_probe{probe}"

    def grid(self, n: int) -> int:
        tiles = -(-n // self.nt)
        if self.pair:
            return -(-tiles // self.xmc) * self.xmc * 2
        return -(-tiles // self.cluster) * self.cluster

    def plan(
        self,
        x: torch.Tensor,
        w,
        y: torch.Tensor,
        stamps: torch.Tensor = None,
        prep: PrepParam = None,
    ) -> GemmPlan:
        """``w``: ``W[N, K]`` (row-major, ``wlayout`` 0) or the ``PackedWeight`` of this variant's ``wlayout``.
        ``stamps`` (stamp variants only): int64 ``[grid, STAMP_WORDS]``, or None for no stamps. ``prep`` (prep variants
        only, required there): the epilogue's ``prep_param``; ``y`` is then not written and may be None."""
        if bool(self.prep) != (prep is not None):
            raise ValueError(f"dep_mk_front gemm core: {self.name} prep argument")
        if self.prep:
            hq, hkv = self.heads
            if w.shape[0] != 2 * (hq + hkv) * 64 or x.shape[0] != prep.num_seqs * prep.rows_per_seq:
                raise ValueError(
                    f"dep_mk_front gemm core: prep over {tuple(x.shape)} x {tuple(w.shape)}"
                )
        rows, k = x.shape
        if isinstance(w, PackedWeight):
            if w.layout != self.wlayout or w.nt != self.nt or w.k != k:
                raise ValueError(
                    f"dep_mk_front gemm core: packed W layout {w.layout} / nt {w.nt} for {self.name}"
                )
            n, wt, ld = w.n, w.t, w.ld
        else:
            if self.wlayout:
                raise ValueError(f"dep_mk_front gemm core: {self.name} needs a PackedWeight")
            n, wt, ld = w.shape[0], w, 0
            if w.shape[1] != k:
                raise ValueError(f"dep_mk_front gemm core: {tuple(x.shape)} x {tuple(w.shape)}")
        if (
            rows > 128 * self.halves
            or k % 64
            or (k // 64) % (self.group * self.ks)
            or n % 8
            or (not self.prep and tuple(y.shape) != (rows, n))
        ):
            raise ValueError(
                f"dep_mk_front gemm core: {tuple(x.shape)} x [{n}, {k}] -> "
                f"{None if y is None else tuple(y.shape)}"
            )
        params = (
            tensor_map_2d(x, 128 // self.xmc if self.pair else self.halves * 128 // self.cluster),
            tensor_map_2d(wt, self.nt // 2 if self.pair else self.nt),
            ctypes.c_void_p(0 if y is None else y.data_ptr()),
            ctypes.c_int(rows),
            ctypes.c_int(n),
            ctypes.c_int(k),
            ctypes.c_int(0 if y is None else y.stride(0)),
        )
        if self.pair:
            if stamps is not None and (
                not self.stamp
                or stamps.dtype != torch.int64
                or stamps.numel() < self.grid(n) * STAMP_WORDS
            ):
                raise ValueError(f"dep_mk_front gemm core: stamp buffer for {self.name}")
            params = params + (
                ctypes.c_int(ld),
                ctypes.c_void_p(0 if stamps is None else stamps.data_ptr()),
            )
            if self.elect:
                params = params + (prep if prep is not None else PrepParam(),)
        return GemmPlan(x, wt, y, params, self.grid(n))

    def launch(self, p: GemmPlan, stream: torch.cuda.Stream = None) -> torch.Tensor:
        s = stream if stream is not None else torch.cuda.current_stream()
        launch_raw(self._fn, p.grid, self.block, self.smem, self.cluster, self.pdl, p.params, s)
        return p.y

    def __call__(self, x: torch.Tensor, w, y: torch.Tensor = None) -> torch.Tensor:
        """Plan + launch (host-only planning: safe inside a CUDA-graph capture)."""
        if y is None:
            n = w.n if isinstance(w, PackedWeight) else w.shape[0]
            y = torch.empty(x.shape[0], n, dtype=torch.bfloat16, device=x.device)
        p = self.plan(x, w, y)
        self.launch(p)
        return y


_CORES: Dict[tuple, GemmCore] = {}


def core(
    nt: int,
    halves: int = 2,
    cluster: int = 2,
    stages: int = 6,
    pdl: bool = True,
    pair: bool = False,
    xmc: int = 1,
    group: int = 1,
    pf: int = 0,
) -> GemmCore:
    key = (nt, halves, cluster, stages, pdl, pair, xmc, group, pf, torch.cuda.current_device())
    c = _CORES.get(key)
    if c is None:
        c = _CORES[key] = GemmCore(
            nt, halves, cluster, stages, pdl, pair=pair, xmc=xmc, group=group, pf=pf
        )
    return c
