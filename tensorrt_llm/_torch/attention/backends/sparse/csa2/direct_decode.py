# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Direct sparse decode attention over CSA2's persistent caches for small generation batches.

One CuTe DSL launch (or, on SM103 TP8 8-head scaled-SWA ``(128, 0|512)`` non-saturated geometry
above the 12/16-row crossover or with fused ``out_mxfp8``, the precompiled SM103 CUDA
``csa2_h8_sparse_decode`` kernel) computes the sparse attention of every query row straight from
the packed caches: the selected SWA rows (E4M3 with power-of-two scales per 32 channels, or
unit-scale E4M3) and main rows (E2M1 with E4M3 scales per 16 channels) are decoded into BF16 in
shared memory -- exactly, every format is a subset of BF16 -- and attended by the BF16 query.
Neither an FP8 staging pool nor a per-forward staging scale is involved.

Work split: one cluster of up to 8 CTAs per query row. CTA ``c`` owns an equal share of the
row's main columns and of its SWA columns, decodes those rows, and attends each share as a
part: ``S = Q K^T`` with BF16 ``mma.sync`` and FP32 accumulation (heads are the M dimension,
the 512 channels split over the warps and summed in shared memory), a softmax numerator in
FP32 (probabilities rounded to BF16 for the second product) and ``O = P V`` (V is the decoded
row). The two parts are merged in registers, then every CTA stores its partial output and its
(max, sum) per head into the CTA owning each block of ``512 / cluster`` channels (distributed
shared memory, one cluster barrier), which adds the attention sink and writes BF16. Invalid
selections (negative or out-of-range slots, unmapped or invisible logical positions) get zero
probability, and a row without valid keys outputs zeros.

When the receive buffers fit twice, a CTA instead lays its partials out per channel owner and
sends each block with one bulk copy that completes on the owner's barrier (same values).

The launch can also take the query before its RoPE and rotate it in shared memory, bit for bit
as a separate ``mla_rope_inplace`` launch does, and write its output rotated back by the same
angle, bit for bit as the small-M O-A GEMM rotates its BF16 input on load. An index-source layer
can export the cache slots its mapped main selections resolve to, which a later launch over the
same selections, owner and visible lengths attends unmapped.

Work that does not depend on the launch preceding this one on the stream happens before the
programmatic dependent wait: the query and the SWA slots when ``inputs_ready`` promises they
were final before that launch started, and the main rows (slots, page-table mapping, payload)
when ``main_ready`` promises they are final when this launch starts. With both, the head-as-M
variant computes the whole main part before the wait and leaves only the SWA rows the preceding
cache write may have produced for after it. With ``main_ready`` alone (SM100/SM103, and SM107's
keys-as-M) the main rows are loaded before the wait and decoded after it, and the launch
releases its own dependents only after the wait. ``swa_ready`` also decodes the SWA rows before it: SM107 keys-as-M
launches with ``inputs_ready``, and SM103 keys-as-M launches of six mapped rows over 512 main keys, which read the
query only after the wait.

At 8 query heads per rank (``_uses_keys_as_m``: SM100/SM103 geometries of 16 to 128 keys per
CTA, and SM107 with a 128-token SWA window and zero or 512 main keys), the key rows form the
MMA's M dimension and the query heads form its N dimension. Each CTA computes one softmax over
its keys and sends its partial outputs with ``st.async``; not bitwise to the two parts. SM107
launches of few rows over 512 main keys can split a row over 16 CTAs instead (``cluster16``).
"""

import functools

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._utils import is_blackwell_datacenter
from tensorrt_llm.math_utils import ceil_div, pad_up

from .params import q_fp8_scale_exponent, swa_fp8_scale_exponent

#: Largest query-row count per rank the generic direct decode serves (a cluster of up to 8 CTAs per row).
MAX_ROWS = 16
#: SM107 keys-as-M launches of at most this many rows (one wave) release their dependents after their own
#: dependency wait, so the O-A GEMM is resident with its weights streamed when the decode completes.
EARLY_TRIGGER_MAX_ROWS = 16
#: Largest query-row count per rank the SM103 8-head CUDA kernel serves (1-pass 8-CTA up to 32
#: rows, 2-pass 4-CTA from 33 to 64 rows at 2 CTAs/SM).
H8_MAX_ROWS = 64
#: Most query rows of a ``cluster16`` launch: the 16-CTA clusters a 212-SM SM107 GPU runs at once.
SM107_CLUSTER16_MAX_ROWS = 8
#: Query rows of the SM103 keys-as-M launches that take ``swa_ready``: one request's token and five drafts.
_SM103_SWA_READY_ROWS = 6
HEAD_DIM = 512
SWA_ROW_BYTES = 528
SWA_FP8_ROW_BYTES = 512
MAIN_ROW_BYTES = 288
_THREADS = 256
_KEY_ROW = 2 * HEAD_DIM + 16  # bytes per BF16 key row in shared memory (16 B bank shift)
_KEY_ROW_FP8 = HEAD_DIM + 16  # bytes per E4M3 key row in shared memory (16 B bank shift)
LOG2E = 1.4426950408889634


def _pow2_f16_pair(exponent: int) -> int:
    """Both halves of a 32-bit word set to ``2**exponent`` as normal FP16."""
    half = (exponent + 15) << 10
    return half | (half << 16)


def _pow2_bf16_pair(exponent: int) -> int:
    """Both halves of a 32-bit word set to ``2**exponent`` as normal BF16."""
    half = (exponent + 127) << 7
    return half | (half << 16)


def direct_decode_device_supported(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device) in ((10, 0), (10, 3), (10, 7))


def h8_sm103_geometry_fits(heads: int, swa_width: int, main_width: int) -> bool:
    """Whether ``(heads, swa_width, main_width)`` matches SM103 TP8 H8 direct decode geometry."""
    return heads == 8 and swa_width == 128 and main_width in (0, 512)


@functools.cache
def h8_sm103_supported(device_index: int) -> bool:
    """Whether the SM103 CUDA 8-head sparse decode kernel library is available on ``device_index``."""
    op = getattr(torch.ops.trtllm, "csa2_sm103_kernels_supported", None)
    if op is None or torch.cuda.get_device_capability(device_index) != (10, 3):
        return False
    with torch.cuda.device(device_index):
        return bool(op())


def h8_sm103_enabled(device_index: int) -> bool:
    """Whether SM103 CSA2 H8 and low-M MXFP8 fast paths are available and not disabled via env."""
    from .sm103_support import sm103_indexer_disabled

    return h8_sm103_supported(device_index) and not sm103_indexer_disabled()


@functools.cache
def cluster16_fits(device_index: int) -> bool:
    """Whether ``device_index`` is SM107 and places a 16-CTA cluster at one CTA per SM (MIG, MPS or a green
    context may not), from the occupancy of probe CTAs that each take a whole SM's shared memory."""
    if torch.cuda.get_device_capability(device_index) != (10, 7):
        return False
    from tensorrt_llm._torch.attention.backends.prims_ts.common.hardware import (
        query_max_active_clusters,
    )

    return query_max_active_clusters(device_index, 16) > 0


def direct_decode_max_rows(
    heads: int,
    swa_width: int,
    main_width: int,
    device: torch.device,
    *,
    swa_scaled: bool = True,
    saturate: bool = False,
) -> int:
    """Maximum query rows served by direct decode for this geometry and device."""
    if (
        not swa_scaled
        or saturate
        or device.type != "cuda"
        or not h8_sm103_geometry_fits(heads, swa_width, main_width)
    ):
        return MAX_ROWS
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return H8_MAX_ROWS if h8_sm103_enabled(idx) else MAX_ROWS


#: Conservative dynamic shared-memory budget per CTA on the supported devices.
_SMEM_LIMIT = 227 * 1024


@functools.cache
def _datacenter_blackwell(index: int) -> bool:
    """``is_blackwell_datacenter`` of device ``index`` (SM100 / SM103, not SM107): its launches take
    the keys-as-M geometry rule and carveout, the paired decode and the pre-wait and main-row
    image variants."""
    major, minor = torch.cuda.get_device_capability(index)
    return is_blackwell_datacenter(major * 10 + minor)


def plan_split(swa_width: int, main_width: int) -> int:
    """CTAs per query row (one cluster) for a selection width."""
    width = swa_width + main_width
    cluster = 8
    while cluster > 1 and width <= 16 * (cluster // 2):
        cluster //= 2
    return cluster


def cta_keys(swa_width: int, main_width: int, cluster: int) -> tuple[int, int]:
    """(main, SWA) key rows per CTA: each width split over the cluster in multiples of 16."""

    def share(width):
        return 0 if width == 0 else pad_up(ceil_div(width, cluster), 16)

    return share(main_width), share(swa_width)


def smem_layout(
    heads: int,
    main_keys: int,
    swa_keys: int,
    cluster: int,
    send_heads: int = 0,
    bulk: bool = False,
    fp8: bool = False,
) -> dict:
    """Byte offsets of one CTA's shared memory. ``recv`` holds every source CTA's partial output
    for this CTA's channels (``cluster`` blocks of ``block`` bytes: FP32 [heads, 512 / cluster]
    then (max, sum) per head at ``ml_off``). It gets its own space when that fits (``dedicated``:
    the sources store into it while this CTA may still be computing); otherwise it reuses the
    working region after a cluster barrier.

    With ``bulk`` (when the receive buffers fit twice) a block holds the ``send_heads`` heads a
    source sends; the source lays its blocks out in ``out`` and copies each to its owner's
    ``recv``, completing on the owner's barrier at ``mbar``."""
    keys = main_keys + swa_keys
    key_row = _KEY_ROW_FP8 if fp8 else _KEY_ROW
    early_main_rows = pad_up(main_keys, 32) if (fp8 and main_keys > 0) else main_keys
    k_rows = (
        max(
            pad_up(keys, 32),
            early_main_rows,
            main_keys + pad_up(swa_keys, 32) if swa_keys > 0 else 0,
        )
        if fp8
        else keys
    )
    part = max(main_keys, swa_keys, 16)
    part_p = pad_up(max(part, 32), 32) if fp8 else part
    prow = (part_p + 16) if fp8 else (2 * part + 16)
    sp = k_rows * key_row
    q = sp + (8 // (heads // 16)) * heads * part * 4
    q8 = q + heads * _KEY_ROW
    p = q8 + (heads * _KEY_ROW_FP8 if fp8 else 0)
    work = pad_up(p + heads * prow, 16)
    sent = (send_heads or heads) if bulk else heads
    ml_off = sent * (HEAD_DIM // cluster) * 4
    block = pad_up(ml_off + sent * 8, 16) if bulk else ml_off + heads * 8
    recv_bytes = cluster * block
    extras = keys * 12 + heads * 20 + 6 * 128 + 64 * 4
    if bulk and work + 2 * recv_bytes + 16 + extras > _SMEM_LIMIT:
        return smem_layout(heads, main_keys, swa_keys, cluster, fp8=fp8)
    dedicated = work + recv_bytes + extras <= _SMEM_LIMIT
    recv = work if dedicated else 0
    out = mbar = 0
    if bulk:
        out = recv + recv_bytes
        mbar = out + recv_bytes
        total_bytes = mbar + 16
    else:
        total_bytes = recv + recv_bytes if dedicated else pad_up(max(work, recv_bytes), 16)
    return {
        "k_rows": k_rows,
        "early_main_rows": early_main_rows,
        "key_row": key_row,
        "sp": sp,
        "q": q,
        "q8": q8,
        "p": p,
        "prow": prow,
        "block": block,
        "ml_off": ml_off,
        "recv": recv,
        "out": out,
        "mbar": mbar,
        "bulk": bulk,
        "bytes": total_bytes,
        "total": total_bytes + extras,
        "dedicated": dedicated,
    }


def _keys_as_m_smem_layout(keys: int, cluster: int = 8, fp8: bool = False) -> dict:
    """Byte offsets of the keys-as-M attention's shared memory (a CTA receives ``512 / cluster``
    channels of every head from each of the ``cluster`` CTAs)."""
    key_row = _KEY_ROW_FP8 if fp8 else _KEY_ROW
    k_rows = pad_up(keys, 32) if fp8 else keys
    prow = (k_rows + 16) if fp8 else (2 * keys + 16)
    q = k_rows * key_row
    q8 = q + 8 * _KEY_ROW
    p = q8 + (8 * _KEY_ROW_FP8 if fp8 else 0)
    red = pad_up(p + 8 * prow, 16)
    fac = red + 2 * 8 * 8 * 4
    recv = pad_up(fac + 8 * (cluster + 1) * 4, 128)
    ml_off = (HEAD_DIM // cluster // 16) * 32 * 16
    block = ml_off + 8 * 8
    # Three mbarriers: the partial outputs', the (max, sum) pairs', then the imported main rows'.
    mbar = recv + cluster * block
    total_bytes = mbar + 24
    extras = keys * 12 + 16 * 20 + 6 * 128 + 64 * 4
    return {
        "k_rows": k_rows,
        "key_row": key_row,
        "sp": 0,
        "q": q,
        "q8": q8,
        "p": p,
        "prow": prow,
        "red": red,
        "fac": fac,
        "recv": recv,
        "block": block,
        "ml_off": ml_off,
        "out": 0,
        "mbar": mbar,
        "bulk": False,
        "bytes": total_bytes,
        "total": total_bytes + extras,
        "dedicated": True,
    }


@functools.cache
def _uses_keys_as_m(q_heads: int, swa_width: int, main_width: int, device_index: int) -> bool:
    """Whether a launch takes the keys-as-M attention instead of the two-part one."""
    if q_heads != 8:
        return False
    if _datacenter_blackwell(device_index):
        cluster = plan_split(swa_width, main_width)
        keys = sum(cta_keys(swa_width, main_width, cluster))
        return cluster == 8 and keys % 16 == 0 and 16 <= keys <= 128
    return (
        swa_width == 128
        and main_width in (0, 512)
        and torch.cuda.get_device_capability(device_index) == (10, 7)
    )


def main_rows_bytes(
    q_heads: int, swa_width: int, main_width: int, device: torch.device, *, saturate: bool = False
) -> int:
    """Bytes per query row of the decoded main-row image ``direct_sparse_decode`` stores
    (``rows_out``) or loads (``rows_in``) for this geometry; 0 when the launch has none (only
    keys-as-M launches have one: SM100/SM103, and SM107 with BF16 key rows)."""
    if not (
        main_width
        and (_datacenter_blackwell(device.index) or not saturate)
        and _uses_keys_as_m(q_heads, swa_width, main_width, device.index)
    ):
        return 0
    cluster = plan_split(swa_width, main_width)
    return (
        cluster
        * cta_keys(swa_width, main_width, cluster)[0]
        * (_KEY_ROW_FP8 if saturate else _KEY_ROW)
    )


# 58% (132 KB) shared-memory carveout: the keys-as-M CTA starts beside the projection GEMMs' CTAs.
_ROOM_CARVEOUT = 58


def mma_heads(heads: int) -> int:
    """Heads the kernel computes for ``heads`` query heads per rank (the ``mma.sync`` M dimension
    is 16 heads: 8 query heads, e.g. at TP8, fill one tile with 8 zero heads), 0 if unsupported."""
    if heads == 8:
        return 16
    return heads if heads % 16 == 0 and heads // 16 in (1, 2, 4) else 0


def direct_decode_fits(heads: int, swa_width: int, main_width: int) -> bool:
    """Whether one CTA's shared memory holds this geometry's key rows and merge buffers for
    ``heads`` query heads per rank."""
    heads = mma_heads(heads)
    if not heads or swa_width + main_width == 0:
        return False
    cluster = plan_split(swa_width, main_width)
    keys = cta_keys(swa_width, main_width, cluster)
    return smem_layout(heads, *keys, cluster)["total"] <= _SMEM_LIMIT


@functools.lru_cache(maxsize=1)
def _kernel_type():
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, Uint8, const_expr
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op
    from cutlass.utils.smem_allocator import SmemAllocator

    from tensorrt_llm._torch.kernels.blackwell.utils import (
        griddepcontrol_launch_dependents,
        griddepcontrol_wait,
    )

    from .kernel import _cache_kernels

    numerics = _cache_kernels()
    mul_rn, fma_rn = numerics.mul_rn, numerics.fma_rn

    def asm(res, operands, text, constraints, *, side_effects=True, loc=None, ip=None):
        return llvm.inline_asm(
            res,
            operands,
            text,
            constraints,
            has_side_effects=side_effects,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def words(out, count, loc, ip):
        return tuple(
            Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(count)
        )

    def floats(out, count, loc, ip):
        return tuple(
            Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(count)
        )

    # ------------------------------------------------------------------ memory

    @dsl_user_op
    def ld_global_index(addr: Int64, wide: bool, *, loc=None, ip=None) -> Int64:
        if wide:
            return Int64(
                asm(
                    T.i64(),
                    [Int64(addr).ir_value(loc=loc, ip=ip)],
                    "ld.global.s64 $0, [$1];",
                    "=l,l,~{memory}",
                    loc=loc,
                    ip=ip,
                )
            )
        return Int64(
            asm(
                T.i64(),
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "{\n\t.reg .s32 v;\n\tld.global.s32 v, [$1];\n\tcvt.s64.s32 $0, v;\n\t}",
                "=l,l,~{memory}",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def ld_global_s32(addr: Int64, *, loc=None, ip=None) -> Int32:
        return Int32(
            asm(
                T.i32(),
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.s32 $0, [$1];",
                "=r,l,~{memory}",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def ld_global_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
        return Float32(
            asm(
                T.f32(),
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.f32 $0, [$1];",
                "=f,l,~{memory}",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def ld_global_u8(addr: Int64, *, loc=None, ip=None) -> Int32:
        return Int32(
            asm(
                T.i32(),
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.u8 $0, [$1];",
                "=r,l,~{memory}",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def ld_global_b32(addr: Int64, *, loc=None, ip=None) -> Int32:
        return Int32(
            asm(
                T.i32(),
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.b32 $0, [$1];",
                "=r,l,~{memory}",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def ld_global_v2(addr: Int64, *, loc=None, ip=None):
        out = asm(
            llvm.StructType.get_literal([T.i32()] * 2),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.v2.b32 {$0, $1}, [$2];",
            "=r,=r,l,~{memory}",
            loc=loc,
            ip=ip,
        )
        return words(out, 2, loc, ip)

    @dsl_user_op
    def ld_global_v4(addr: Int64, *, loc=None, ip=None):
        out = asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l,~{memory}",
            loc=loc,
            ip=ip,
        )
        return words(out, 4, loc, ip)

    @dsl_user_op
    def st_global_v2(addr: Int64, w0: Int32, w1: Int32, *, loc=None, ip=None) -> None:
        asm(
            None,
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Int32(w0).ir_value(loc=loc, ip=ip),
                Int32(w1).ir_value(loc=loc, ip=ip),
            ],
            "st.global.v2.b32 [$0], {$1, $2};",
            "l,r,r,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_global_s64(addr: Int64, v: Int64, *, loc=None, ip=None) -> None:
        asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip), Int64(v).ir_value(loc=loc, ip=ip)],
            "st.global.s64 [$0], $1;",
            "l,l,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cp_async16(dst: Int32, src: Int64, *, loc=None, ip=None) -> None:
        asm(
            None,
            [Int32(dst).ir_value(loc=loc, ip=ip), Int64(src).ir_value(loc=loc, ip=ip)],
            "cp.async.cg.shared.global [$0], [$1], 16;",
            "r,l,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cp_async_wait_all(*, loc=None, ip=None) -> None:
        asm(
            None,
            [],
            "cp.async.commit_group;\n\tcp.async.wait_group 0;",
            "~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_shared_v4(addr: Int32, *, loc=None, ip=None):
        out = asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,r,~{memory}",
            loc=loc,
            ip=ip,
        )
        return words(out, 4, loc, ip)

    @dsl_user_op
    def st_shared_v4(
        addr: Int32, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None
    ) -> None:
        asm(
            None,
            [Int32(addr).ir_value(loc=loc, ip=ip)]
            + [Int32(w).ir_value(loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
            "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
            "r,r,r,r,r,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_shared_f32x2(addr: Int32, a: Float32, b: Float32, *, loc=None, ip=None) -> None:
        asm(
            None,
            [
                Int32(addr).ir_value(loc=loc, ip=ip),
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "st.shared.v2.f32 [$0], {$1, $2};",
            "r,f,f,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_shared_f32(addr: Int32, a: Float32, *, loc=None, ip=None) -> None:
        asm(
            None,
            [Int32(addr).ir_value(loc=loc, ip=ip), Float32(a).ir_value(loc=loc, ip=ip)],
            "st.shared.f32 [$0], $1;",
            "r,f,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_shared_f32(addr: Int32, *, loc=None, ip=None) -> Float32:
        return Float32(
            asm(
                T.f32(),
                [Int32(addr).ir_value(loc=loc, ip=ip)],
                "ld.shared.f32 $0, [$1];",
                "=f,r,~{memory}",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_shared_b16(addr: Int32, w: Int32, *, loc=None, ip=None) -> None:
        asm(
            None,
            [Int32(addr).ir_value(loc=loc, ip=ip), Int32(w).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b16 h;\n\tcvt.u16.u32 h, $1;\n\tst.shared.b16 [$0], h;\n\t}",
            "r,r,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_shared_b8(addr: Int32, w: Int32, *, loc=None, ip=None) -> None:
        asm(
            None,
            [Int32(addr).ir_value(loc=loc, ip=ip), Int32(w).ir_value(loc=loc, ip=ip)],
            "st.shared.u8 [$0], $1;",
            "r,r,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def mapa(addr: Int32, rank: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            asm(
                T.i32(),
                [Int32(addr).ir_value(loc=loc, ip=ip), Int32(rank).ir_value(loc=loc, ip=ip)],
                "mapa.shared::cluster.u32 $0, $1, $2;",
                "=r,r,r",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def ldmatrix_x4(addr: Int32, trans: bool, *, loc=None, ip=None):
        op = (
            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"
            if trans
            else "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
        )
        out = asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            op + " {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,r,~{memory}",
            loc=loc,
            ip=ip,
        )
        return words(out, 4, loc, ip)

    @dsl_user_op
    def ldmatrix_m16n16_x2_trans_b8(addr: Int32, *, loc=None, ip=None):
        out = asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,r,~{memory}",
            loc=loc,
            ip=ip,
        )
        return words(out, 4, loc, ip)

    @dsl_user_op
    def mma_bf16(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
        out = asm(
            llvm.StructType.get_literal([T.f32()] * 4),
            [Int32(v).ir_value(loc=loc, ip=ip) for v in (a0, a1, a2, a3, b0, b1)]
            + [Float32(v).ir_value(loc=loc, ip=ip) for v in (c0, c1, c2, c3)],
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
            "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
        return floats(out, 4, loc, ip)

    @dsl_user_op
    def mma_e4m3(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
        out = asm(
            llvm.StructType.get_literal([T.f32()] * 4),
            [Int32(v).ir_value(loc=loc, ip=ip) for v in (a0, a1, a2, a3, b0, b1)]
            + [Float32(v).ir_value(loc=loc, ip=ip) for v in (c0, c1, c2, c3)],
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
            "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
        return floats(out, 4, loc, ip)

    @dsl_user_op
    def swa_scale(byte: Int32, *, loc=None, ip=None) -> Float32:
        """UE8M0 byte -> 2^(byte - 127) (byte 0 is the FP32 subnormal 2^-127)."""
        return Float32(
            asm(
                T.f32(),
                [Int32(byte).ir_value(loc=loc, ip=ip)],
                "{\n\t.reg .b32 r;\n\t.reg .pred p;\n\tsetp.eq.u32 p, $1, 0;\n\tshl.b32 r, $1, 23;\n\t"
                "selp.b32 r, 0x00400000, r, p;\n\tmov.b32 $0, r;\n\t}",
                "=f,r",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def e4m3_scale(byte: Int32, *, loc=None, ip=None) -> Float32:
        """E4M3 byte -> FP32 (exact)."""
        return Float32(
            asm(
                T.f32(),
                [Int32(byte).ir_value(loc=loc, ip=ip)],
                "{\n\t.reg .b16 b, lo, hi;\n\t.reg .b32 h;\n\tcvt.u16.u32 b, $1;\n\t"
                "cvt.rn.f16x2.e4m3x2 h, b;\n\tmov.b32 {lo, hi}, h;\n\tcvt.f32.f16 $0, lo;\n\t}",
                "=f,r",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def e4m3_scale_f16x2(
        byte: Int32, inv_scale_f16x2: int, scaled: bool, *, loc=None, ip=None
    ) -> Int32:
        """E4M3 byte broadcast to FP16x2, optionally scaled by ``2**-e`` (exact for ``e >= -4``)."""
        if scaled:
            return Int32(
                asm(
                    T.i32(),
                    [
                        Int32(byte).ir_value(loc=loc, ip=ip),
                        Int32(inv_scale_f16x2).ir_value(loc=loc, ip=ip),
                    ],
                    "{\n\t.reg .b16 b;\n\t.reg .b32 h;\n\tcvt.u16.u32 b, $1;\n\t"
                    "cvt.rn.f16x2.e4m3x2 h, b;\n\tprmt.b32 h, h, h, 0x1010;\n\t"
                    "mul.rn.f16x2 $0, h, $2;\n\t}",
                    "=r,r,r",
                    side_effects=False,
                    loc=loc,
                    ip=ip,
                )
            )
        return Int32(
            asm(
                T.i32(),
                [Int32(byte).ir_value(loc=loc, ip=ip)],
                "{\n\t.reg .b16 b;\n\t.reg .b32 h;\n\tcvt.u16.u32 b, $1;\n\t"
                "cvt.rn.f16x2.e4m3x2 h, b;\n\tprmt.b32 $0, h, h, 0x1010;\n\t}",
                "=r,r",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def swa_decode4(w: Int32, scale: Float32, *, loc=None, ip=None):
        """Four E4M3 channels (byte k = channel k) times ``scale`` -> two BF16 pairs."""
        out = asm(
            llvm.StructType.get_literal([T.i32()] * 2),
            [Int32(w).ir_value(loc=loc, ip=ip), Float32(scale).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b16 lo, hi, x0, x1, x2, x3;\n\t.reg .b32 h0, h1;\n\t.reg .f32 f0, f1, f2, f3;\n\t"
            "mov.b32 {lo, hi}, $2;\n\tcvt.rn.f16x2.e4m3x2 h0, lo;\n\tcvt.rn.f16x2.e4m3x2 h1, hi;\n\t"
            "mov.b32 {x0, x1}, h0;\n\tmov.b32 {x2, x3}, h1;\n\t"
            "cvt.f32.f16 f0, x0;\n\tcvt.f32.f16 f1, x1;\n\tcvt.f32.f16 f2, x2;\n\tcvt.f32.f16 f3, x3;\n\t"
            "mul.rn.f32 f0, f0, $3;\n\tmul.rn.f32 f1, f1, $3;\n\tmul.rn.f32 f2, f2, $3;\n\t"
            "mul.rn.f32 f3, f3, $3;\n\tcvt.rn.bf16x2.f32 $0, f1, f0;\n\tcvt.rn.bf16x2.f32 $1, f3, f2;\n\t}",
            "=r,=r,r,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
        return words(out, 2, loc, ip)

    @dsl_user_op
    def main_decode8(w: Int32, scale: Float32, *, loc=None, ip=None):
        """Eight E2M1 channels (byte k = channels 2k (low nibble), 2k + 1) times ``scale`` ->
        four BF16 pairs."""
        out = asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int32(w).ir_value(loc=loc, ip=ip), Float32(scale).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b8 b0, b1, b2, b3;\n\t.reg .b16 x0, x1, x2, x3, x4, x5, x6, x7;\n\t"
            ".reg .b32 h0, h1, h2, h3;\n\t.reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;\n\t"
            "mov.b32 {b0, b1, b2, b3}, $4;\n\t"
            "cvt.rn.f16x2.e2m1x2 h0, b0;\n\tcvt.rn.f16x2.e2m1x2 h1, b1;\n\t"
            "cvt.rn.f16x2.e2m1x2 h2, b2;\n\tcvt.rn.f16x2.e2m1x2 h3, b3;\n\t"
            "mov.b32 {x0, x1}, h0;\n\tmov.b32 {x2, x3}, h1;\n\tmov.b32 {x4, x5}, h2;\n\tmov.b32 {x6, x7}, h3;\n\t"
            "cvt.f32.f16 f0, x0;\n\tcvt.f32.f16 f1, x1;\n\tcvt.f32.f16 f2, x2;\n\tcvt.f32.f16 f3, x3;\n\t"
            "cvt.f32.f16 f4, x4;\n\tcvt.f32.f16 f5, x5;\n\tcvt.f32.f16 f6, x6;\n\tcvt.f32.f16 f7, x7;\n\t"
            "mul.rn.f32 f0, f0, $5;\n\tmul.rn.f32 f1, f1, $5;\n\tmul.rn.f32 f2, f2, $5;\n\t"
            "mul.rn.f32 f3, f3, $5;\n\tmul.rn.f32 f4, f4, $5;\n\tmul.rn.f32 f5, f5, $5;\n\t"
            "mul.rn.f32 f6, f6, $5;\n\tmul.rn.f32 f7, f7, $5;\n\t"
            "cvt.rn.bf16x2.f32 $0, f1, f0;\n\tcvt.rn.bf16x2.f32 $1, f3, f2;\n\t"
            "cvt.rn.bf16x2.f32 $2, f5, f4;\n\tcvt.rn.bf16x2.f32 $3, f7, f6;\n\t}",
            "=r,=r,=r,=r,r,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
        return words(out, 4, loc, ip)

    @dsl_user_op
    def e4m3_byte(x: Float32, *, loc=None, ip=None) -> Int32:
        """FP32 -> RN/satfinite E4M3 byte in the low 8 bits of a 32-bit word."""
        return Int32(
            asm(
                T.i32(),
                [Float32(x).ir_value(loc=loc, ip=ip)],
                "{\n\t.reg .b16 q;\n\t.reg .f32 z;\n\tmov.f32 z, 0f00000000;\n\t"
                "cvt.rn.satfinite.e4m3x2.f32 q, z, $1;\n\tcvt.u32.u16 $0, q;\n\t}",
                "=r,f",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def bf16x2_to_e4m3x2(
        w: Int32, inv_scale_bf16x2: int, scaled: bool, *, loc=None, ip=None
    ) -> Int32:
        """Two BF16 halves -> two RN/satfinite E4M3 bytes in the low 16 bits."""
        if scaled:
            return Int32(
                asm(
                    T.i32(),
                    [
                        Int32(w).ir_value(loc=loc, ip=ip),
                        Int32(inv_scale_bf16x2).ir_value(loc=loc, ip=ip),
                    ],
                    "{\n\t.reg .b32 t;\n\t.reg .b16 q;\n\tmul.rn.bf16x2 t, $1, $2;\n\t"
                    "cvt.rn.satfinite.e4m3x2.bf16x2 q, t;\n\tcvt.u32.u16 $0, q;\n\t}",
                    "=r,r,r",
                    side_effects=False,
                    loc=loc,
                    ip=ip,
                )
            )
        return Int32(
            asm(
                T.i32(),
                [Int32(w).ir_value(loc=loc, ip=ip)],
                "{\n\t.reg .b16 q;\n\tcvt.rn.satfinite.e4m3x2.bf16x2 q, $1;\n\t"
                "cvt.u32.u16 $0, q;\n\t}",
                "=r,r",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def bf16x4_to_e4m3x4(
        w0: Int32, w1: Int32, inv_scale_bf16x2: int, scaled: bool, *, loc=None, ip=None
    ) -> Int32:
        """Two BF16 pairs (4 channels) -> four RN/satfinite E4M3 bytes in one 32-bit word."""
        if scaled:
            return Int32(
                asm(
                    T.i32(),
                    [
                        Int32(w0).ir_value(loc=loc, ip=ip),
                        Int32(w1).ir_value(loc=loc, ip=ip),
                        Int32(inv_scale_bf16x2).ir_value(loc=loc, ip=ip),
                    ],
                    "{\n\t.reg .b32 t0, t1;\n\t.reg .b16 lo, hi;\n\t"
                    "mul.rn.bf16x2 t0, $1, $3;\n\tmul.rn.bf16x2 t1, $2, $3;\n\t"
                    "cvt.rn.satfinite.e4m3x2.bf16x2 lo, t0;\n\t"
                    "cvt.rn.satfinite.e4m3x2.bf16x2 hi, t1;\n\tmov.b32 $0, {lo, hi};\n\t}",
                    "=r,r,r,r",
                    side_effects=False,
                    loc=loc,
                    ip=ip,
                )
            )
        return Int32(
            asm(
                T.i32(),
                [Int32(w0).ir_value(loc=loc, ip=ip), Int32(w1).ir_value(loc=loc, ip=ip)],
                "{\n\t.reg .b16 lo, hi;\n\t"
                "cvt.rn.satfinite.e4m3x2.bf16x2 lo, $1;\n\t"
                "cvt.rn.satfinite.e4m3x2.bf16x2 hi, $2;\n\tmov.b32 $0, {lo, hi};\n\t}",
                "=r,r,r",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def main_decode8_to_e4m3_f16(w: Int32, scale_f16x2: Int32, *, loc=None, ip=None):
        """Eight E2M1 channels times ``scale_f16x2`` -> two 32-bit words of 8 E4M3 bytes.
        Exact for ``swa_scale_exponent >= -4``, where every intermediate fits in normal FP16."""
        out = asm(
            llvm.StructType.get_literal([T.i32()] * 2),
            [Int32(w).ir_value(loc=loc, ip=ip), Int32(scale_f16x2).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b8 b0, b1, b2, b3;\n\t.reg .b16 q0, q1, q2, q3;\n\t"
            ".reg .b32 h0, h1, h2, h3;\n\t"
            "mov.b32 {b0, b1, b2, b3}, $2;\n\t"
            "cvt.rn.f16x2.e2m1x2 h0, b0;\n\tcvt.rn.f16x2.e2m1x2 h1, b1;\n\t"
            "cvt.rn.f16x2.e2m1x2 h2, b2;\n\tcvt.rn.f16x2.e2m1x2 h3, b3;\n\t"
            "mul.rn.f16x2 h0, h0, $3;\n\tmul.rn.f16x2 h1, h1, $3;\n\t"
            "mul.rn.f16x2 h2, h2, $3;\n\tmul.rn.f16x2 h3, h3, $3;\n\t"
            "cvt.rn.satfinite.e4m3x2.f16x2 q0, h0;\n\tcvt.rn.satfinite.e4m3x2.f16x2 q1, h1;\n\t"
            "cvt.rn.satfinite.e4m3x2.f16x2 q2, h2;\n\tcvt.rn.satfinite.e4m3x2.f16x2 q3, h3;\n\t"
            "mov.b32 $0, {q0, q1};\n\tmov.b32 $1, {q2, q3};\n\t}",
            "=r,=r,r,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
        return words(out, 2, loc, ip)

    @dsl_user_op
    def main_decode8_to_e4m3_f32(w: Int32, scale: Float32, fmul2: bool, *, loc=None, ip=None):
        """FP32-scaled E2M1 -> E4M3 decode for ``swa_scale_exponent < -4``."""
        mul_block = (
            "mov.b64 s2, {$3, $3};\n\t"
            "mov.b64 p0, {f0, f1};\n\tmul.rn.f32x2 p0, p0, s2;\n\tmov.b64 {f0, f1}, p0;\n\t"
            "mov.b64 p1, {f2, f3};\n\tmul.rn.f32x2 p1, p1, s2;\n\tmov.b64 {f2, f3}, p1;\n\t"
            "mov.b64 p2, {f4, f5};\n\tmul.rn.f32x2 p2, p2, s2;\n\tmov.b64 {f4, f5}, p2;\n\t"
            "mov.b64 p3, {f6, f7};\n\tmul.rn.f32x2 p3, p3, s2;\n\tmov.b64 {f6, f7}, p3;\n\t"
            if fmul2
            else "mul.rn.f32 f0, f0, $3;\n\tmul.rn.f32 f1, f1, $3;\n\t"
            "mul.rn.f32 f2, f2, $3;\n\tmul.rn.f32 f3, f3, $3;\n\t"
            "mul.rn.f32 f4, f4, $3;\n\tmul.rn.f32 f5, f5, $3;\n\t"
            "mul.rn.f32 f6, f6, $3;\n\tmul.rn.f32 f7, f7, $3;\n\t"
        )
        decls = ".reg .b64 s2, p0, p1, p2, p3;\n\t" if fmul2 else ""
        out = asm(
            llvm.StructType.get_literal([T.i32()] * 2),
            [Int32(w).ir_value(loc=loc, ip=ip), Float32(scale).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
            ".reg .b16 q0, q1, q2, q3, x0, x1, x2, x3, x4, x5, x6, x7;\n\t"
            ".reg .b32 h0, h1, h2, h3;\n\t.reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;\n\t"
            + decls
            + "mov.b32 {b0, b1, b2, b3}, $2;\n\t"
            "cvt.rn.f16x2.e2m1x2 h0, b0;\n\tcvt.rn.f16x2.e2m1x2 h1, b1;\n\t"
            "cvt.rn.f16x2.e2m1x2 h2, b2;\n\tcvt.rn.f16x2.e2m1x2 h3, b3;\n\t"
            "mov.b32 {x0, x1}, h0;\n\tmov.b32 {x2, x3}, h1;\n\t"
            "mov.b32 {x4, x5}, h2;\n\tmov.b32 {x6, x7}, h3;\n\t"
            "cvt.f32.f16 f0, x0;\n\tcvt.f32.f16 f1, x1;\n\tcvt.f32.f16 f2, x2;\n\tcvt.f32.f16 f3, x3;\n\t"
            "cvt.f32.f16 f4, x4;\n\tcvt.f32.f16 f5, x5;\n\tcvt.f32.f16 f6, x6;\n\tcvt.f32.f16 f7, x7;\n\t"
            + mul_block
            + "cvt.rn.satfinite.e4m3x2.f32 q0, f1, f0;\n\tcvt.rn.satfinite.e4m3x2.f32 q1, f3, f2;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 q2, f5, f4;\n\tcvt.rn.satfinite.e4m3x2.f32 q3, f7, f6;\n\t"
            "mov.b32 $0, {q0, q1};\n\tmov.b32 $1, {q2, q3};\n\t}",
            "=r,=r,r,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
        return words(out, 2, loc, ip)

    @dsl_user_op
    def swa_decode4_to_e4m3(w: Int32, scale: Float32, fmul2: bool, *, loc=None, ip=None) -> Int32:
        """Four scaled-SWA E4M3 channels times ``scale`` -> four unit-scale E4M3 bytes."""
        mul_block = (
            "mov.b64 s2, {$2, $2};\n\t"
            "mov.b64 p0, {f0, f1};\n\tmul.rn.f32x2 p0, p0, s2;\n\tmov.b64 {f0, f1}, p0;\n\t"
            "mov.b64 p1, {f2, f3};\n\tmul.rn.f32x2 p1, p1, s2;\n\tmov.b64 {f2, f3}, p1;\n\t"
            if fmul2
            else "mul.rn.f32 f0, f0, $2;\n\tmul.rn.f32 f1, f1, $2;\n\t"
            "mul.rn.f32 f2, f2, $2;\n\tmul.rn.f32 f3, f3, $2;\n\t"
        )
        decls = ".reg .b64 s2, p0, p1;\n\t" if fmul2 else ""
        return Int32(
            asm(
                T.i32(),
                [Int32(w).ir_value(loc=loc, ip=ip), Float32(scale).ir_value(loc=loc, ip=ip)],
                "{\n\t.reg .b16 lo, hi, q0, q1, x0, x1, x2, x3;\n\t"
                ".reg .b32 h0, h1;\n\t.reg .f32 f0, f1, f2, f3;\n\t"
                + decls
                + "mov.b32 {lo, hi}, $1;\n\tcvt.rn.f16x2.e4m3x2 h0, lo;\n\tcvt.rn.f16x2.e4m3x2 h1, hi;\n\t"
                "mov.b32 {x0, x1}, h0;\n\tmov.b32 {x2, x3}, h1;\n\t"
                "cvt.f32.f16 f0, x0;\n\tcvt.f32.f16 f1, x1;\n\tcvt.f32.f16 f2, x2;\n\tcvt.f32.f16 f3, x3;\n\t"
                + mul_block
                + "cvt.rn.satfinite.e4m3x2.f32 q0, f1, f0;\n\tcvt.rn.satfinite.e4m3x2.f32 q1, f3, f2;\n\t"
                "mov.b32 $0, {q0, q1};\n\t}",
                "=r,r,f",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def swa_decode4_x2(w: Int32, scale: Float32, *, loc=None, ip=None):
        """``swa_decode4`` with its scale multiplies paired as ``mul.rn.f32x2`` (same products)."""
        out = asm(
            llvm.StructType.get_literal([T.i32()] * 2),
            [Int32(w).ir_value(loc=loc, ip=ip), Float32(scale).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b16 lo, hi, x0, x1, x2, x3;\n\t.reg .b32 h0, h1;\n\t.reg .f32 f0, f1, f2, f3;\n\t"
            ".reg .b64 s2, p0, p1;\n\t"
            "mov.b32 {lo, hi}, $2;\n\tcvt.rn.f16x2.e4m3x2 h0, lo;\n\tcvt.rn.f16x2.e4m3x2 h1, hi;\n\t"
            "mov.b32 {x0, x1}, h0;\n\tmov.b32 {x2, x3}, h1;\n\t"
            "cvt.f32.f16 f0, x0;\n\tcvt.f32.f16 f1, x1;\n\tcvt.f32.f16 f2, x2;\n\tcvt.f32.f16 f3, x3;\n\t"
            "mov.b64 s2, {$3, $3};\n\t"
            "mov.b64 p0, {f0, f1};\n\tmul.rn.f32x2 p0, p0, s2;\n\tmov.b64 {f0, f1}, p0;\n\t"
            "mov.b64 p1, {f2, f3};\n\tmul.rn.f32x2 p1, p1, s2;\n\tmov.b64 {f2, f3}, p1;\n\t"
            "cvt.rn.bf16x2.f32 $0, f1, f0;\n\tcvt.rn.bf16x2.f32 $1, f3, f2;\n\t}",
            "=r,=r,r,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
        return words(out, 2, loc, ip)

    @dsl_user_op
    def main_decode8_x2(w: Int32, scale: Float32, *, loc=None, ip=None):
        """``main_decode8`` with its scale multiplies paired as ``mul.rn.f32x2`` (same products)."""
        out = asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int32(w).ir_value(loc=loc, ip=ip), Float32(scale).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b8 b0, b1, b2, b3;\n\t.reg .b16 x0, x1, x2, x3, x4, x5, x6, x7;\n\t"
            ".reg .b32 h0, h1, h2, h3;\n\t.reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;\n\t"
            ".reg .b64 s2, p0, p1, p2, p3;\n\t"
            "mov.b32 {b0, b1, b2, b3}, $4;\n\t"
            "cvt.rn.f16x2.e2m1x2 h0, b0;\n\tcvt.rn.f16x2.e2m1x2 h1, b1;\n\t"
            "cvt.rn.f16x2.e2m1x2 h2, b2;\n\tcvt.rn.f16x2.e2m1x2 h3, b3;\n\t"
            "mov.b32 {x0, x1}, h0;\n\tmov.b32 {x2, x3}, h1;\n\tmov.b32 {x4, x5}, h2;\n\tmov.b32 {x6, x7}, h3;\n\t"
            "cvt.f32.f16 f0, x0;\n\tcvt.f32.f16 f1, x1;\n\tcvt.f32.f16 f2, x2;\n\tcvt.f32.f16 f3, x3;\n\t"
            "cvt.f32.f16 f4, x4;\n\tcvt.f32.f16 f5, x5;\n\tcvt.f32.f16 f6, x6;\n\tcvt.f32.f16 f7, x7;\n\t"
            "mov.b64 s2, {$5, $5};\n\t"
            "mov.b64 p0, {f0, f1};\n\tmul.rn.f32x2 p0, p0, s2;\n\tmov.b64 {f0, f1}, p0;\n\t"
            "mov.b64 p1, {f2, f3};\n\tmul.rn.f32x2 p1, p1, s2;\n\tmov.b64 {f2, f3}, p1;\n\t"
            "mov.b64 p2, {f4, f5};\n\tmul.rn.f32x2 p2, p2, s2;\n\tmov.b64 {f4, f5}, p2;\n\t"
            "mov.b64 p3, {f6, f7};\n\tmul.rn.f32x2 p3, p3, s2;\n\tmov.b64 {f6, f7}, p3;\n\t"
            "cvt.rn.bf16x2.f32 $0, f1, f0;\n\tcvt.rn.bf16x2.f32 $1, f3, f2;\n\t"
            "cvt.rn.bf16x2.f32 $2, f5, f4;\n\tcvt.rn.bf16x2.f32 $3, f7, f6;\n\t}",
            "=r,=r,=r,=r,r,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
        return words(out, 4, loc, ip)

    # SM107 keys-as-M row decode in BF16x2: E4M3/E2M1 values and their scales make every product exact (same bits).
    @dsl_user_op
    def swa_scale_bf16x2(byte: Int32, *, loc=None, ip=None) -> Int32:
        """UE8M0 byte -> packed BF16x2 {2^(byte-127), 2^(byte-127)} (byte 0 -> 2^-127 = 0x0040)."""
        return Int32(
            asm(
                T.i32(),
                [Int32(byte).ir_value(loc=loc, ip=ip)],
                "{\n\t.reg .b32 r;\n\t.reg .pred p;\n\t.reg .b16 s;\n\t"
                "setp.eq.u32 p, $1, 0;\n\tshl.b32 r, $1, 7;\n\t"
                "selp.b32 r, 0x0040, r, p;\n\tcvt.u16.u32 s, r;\n\tmov.b32 $0, {s, s};\n\t}",
                "=r,r",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def e4m3_scale_bf16x2(byte: Int32, *, loc=None, ip=None) -> Int32:
        """E4M3 byte -> packed BF16x2 {scale, scale} (exact, SM100+/SM107)."""
        return Int32(
            asm(
                T.i32(),
                [Int32(byte).ir_value(loc=loc, ip=ip)],
                "{\n\t.reg .b16 b, s0, s1;\n\t.reg .b32 h;\n\t"
                "cvt.u16.u32 b, $1;\n\tcvt.rn.bf16x2.e4m3x2 h, b;\n\t"
                "mov.b32 {s0, s1}, h;\n\tmov.b32 $0, {s0, s0};\n\t}",
                "=r,r",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def swa_decode4_bf16(w: Int32, scale_bf2: Int32, *, loc=None, ip=None):
        """Four E4M3 channels times UE8M0 BF16x2 scale -> two BF16 pairs (bitwise to swa_decode4)."""
        out = asm(
            llvm.StructType.get_literal([T.i32()] * 2),
            [Int32(w).ir_value(loc=loc, ip=ip), Int32(scale_bf2).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b16 lo, hi;\n\t.reg .b32 v0, v1;\n\t"
            "mov.b32 {lo, hi}, $2;\n\t"
            "cvt.rn.bf16x2.e4m3x2 v0, lo;\n\tcvt.rn.bf16x2.e4m3x2 v1, hi;\n\t"
            "mul.rn.bf16x2 $0, v0, $3;\n\tmul.rn.bf16x2 $1, v1, $3;\n\t}",
            "=r,=r,r,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
        return words(out, 2, loc, ip)

    @dsl_user_op
    def main_decode8_bf16(w: Int32, scale_bf2: Int32, *, loc=None, ip=None):
        """Eight E2M1 channels times E4M3 BF16x2 scale -> four BF16 pairs (bitwise to main_decode8)."""
        out = asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int32(w).ir_value(loc=loc, ip=ip), Int32(scale_bf2).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b8 b0, b1, b2, b3;\n\t.reg .b32 v0, v1, v2, v3;\n\t"
            "mov.b32 {b0, b1, b2, b3}, $4;\n\t"
            "cvt.rn.bf16x2.e2m1x2 v0, b0;\n\tcvt.rn.bf16x2.e2m1x2 v1, b1;\n\t"
            "cvt.rn.bf16x2.e2m1x2 v2, b2;\n\tcvt.rn.bf16x2.e2m1x2 v3, b3;\n\t"
            "mul.rn.bf16x2 $0, v0, $5;\n\tmul.rn.bf16x2 $1, v1, $5;\n\t"
            "mul.rn.bf16x2 $2, v2, $5;\n\tmul.rn.bf16x2 $3, v3, $5;\n\t}",
            "=r,=r,=r,=r,r,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
        return words(out, 4, loc, ip)

    @dsl_user_op
    def selp_i32(cond: Int32, a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            asm(
                T.i32(),
                [
                    Int32(cond).ir_value(loc=loc, ip=ip),
                    Int32(a).ir_value(loc=loc, ip=ip),
                    Int32(b).ir_value(loc=loc, ip=ip),
                ],
                "{\n\t.reg .pred p;\n\tsetp.ne.u32 p, $1, 0;\n\tselp.b32 $0, $2, $3, p;\n\t}",
                "=r,r,r,r",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def bf16_pair(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
        return Int32(
            asm(
                T.i32(),
                [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
                "cvt.rn.bf16x2.f32 $0, $2, $1;",
                "=r,f,f",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def bf16_bits(x: Float32, *, loc=None, ip=None) -> Int32:
        return Int32(
            asm(
                T.i32(),
                [Float32(x).ir_value(loc=loc, ip=ip)],
                "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.u32.u16 $0, h;\n\t}",
                "=r,f",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def exp2(x: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            asm(
                T.f32(),
                [Float32(x).ir_value(loc=loc, ip=ip)],
                "ex2.approx.ftz.f32 $0, $1;",
                "=f,f",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def shfl_max(v: Float32, mask: int, *, loc=None, ip=None) -> Float32:
        return Float32(
            asm(
                T.f32(),
                [Float32(v).ir_value(loc=loc, ip=ip)],
                "{\n\t.reg .f32 o;\n\tshfl.sync.bfly.b32 o, $1, "
                + str(mask)
                + ", 0x1f, 0xffffffff;\n\t"
                "max.f32 $0, $1, o;\n\t}",
                "=f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def shfl_xor(v: Int32, mask: int, *, loc=None, ip=None) -> Int32:
        return Int32(
            asm(
                T.i32(),
                [Int32(v).ir_value(loc=loc, ip=ip)],
                "shfl.sync.bfly.b32 $0, $1, " + str(mask) + ", 0x1f, 0xffffffff;",
                "=r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def shfl_sum(v: Float32, mask: int, *, loc=None, ip=None) -> Float32:
        return Float32(
            asm(
                T.f32(),
                [Float32(v).ir_value(loc=loc, ip=ip)],
                "{\n\t.reg .f32 o;\n\tshfl.sync.bfly.b32 o, $1, "
                + str(mask)
                + ", 0x1f, 0xffffffff;\n\t"
                "add.f32 $0, $1, o;\n\t}",
                "=f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_cluster_f32x2(addr: Int32, a: Float32, b: Float32, *, loc=None, ip=None) -> None:
        asm(
            None,
            [
                Int32(addr).ir_value(loc=loc, ip=ip),
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "st.shared::cluster.v2.f32 [$0], {$1, $2};",
            "r,f,f,~{memory}",
            loc=loc,
            ip=ip,
        )

    # ------------------------------------------------------- bulk partial exchange

    @dsl_user_op
    def mbarrier_init_tx(addr: Int32, tx: Int32, *, loc=None, ip=None) -> None:
        """One arrival (this thread's, expecting ``tx`` bytes) completes the barrier's phase 0;
        the init is released to the cluster."""
        asm(
            None,
            [Int32(addr).ir_value(loc=loc, ip=ip), Int32(tx).ir_value(loc=loc, ip=ip)],
            "mbarrier.init.shared::cta.b64 [$0], 1;\n\t"
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;\n\t"
            "fence.mbarrier_init.release.cluster;",
            "r,r,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cluster_arrive_relaxed(*, loc=None, ip=None) -> None:
        asm(None, [], "barrier.cluster.arrive.relaxed.aligned;", "~{memory}", loc=loc, ip=ip)

    @dsl_user_op
    def fence_proxy_async_shared(*, loc=None, ip=None) -> None:
        asm(None, [], "fence.proxy.async.shared::cta;", "~{memory}", loc=loc, ip=ip)

    @dsl_user_op
    def bulk_copy_cluster(dst: Int32, src: Int32, size: Int32, mbar: Int32, *, loc=None, ip=None):
        """Copy ``size`` bytes of this CTA's shared memory to a cluster address; the copy
        completes its bytes on the barrier at cluster address ``mbar``."""
        asm(
            None,
            [Int32(v).ir_value(loc=loc, ip=ip) for v in (dst, src, size, mbar)],
            "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes "
            "[$0], [$1], $2, [$3];\n\tcp.async.bulk.commit_group;",
            "r,r,r,r,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def mbarrier_wait_parity(addr: Int32, parity: Int32, *, loc=None, ip=None) -> None:
        asm(
            None,
            [Int32(addr).ir_value(loc=loc, ip=ip), Int32(parity).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .pred p;\n\tWAIT:\n\t"
            "mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1;\n\t"
            "@!p bra WAIT;\n\t}",
            "r,r,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_shared_f32x2(addr: Int32, *, loc=None, ip=None):
        out = asm(
            llvm.StructType.get_literal([T.f32()] * 2),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.v2.f32 {$0, $1}, [$2];",
            "=f,=f,r,~{memory}",
            loc=loc,
            ip=ip,
        )
        return floats(out, 2, loc, ip)

    @dsl_user_op
    def st_shared_f32x4(
        addr: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None
    ) -> None:
        asm(
            None,
            [Int32(addr).ir_value(loc=loc, ip=ip)]
            + [Float32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c, d)],
            "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
            "r,f,f,f,f,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_shared_f32x4(addr: Int32, *, loc=None, ip=None):
        out = asm(
            llvm.StructType.get_literal([T.f32()] * 4),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
            "=f,=f,=f,=f,r,~{memory}",
            loc=loc,
            ip=ip,
        )
        return floats(out, 4, loc, ip)

    # ------------------------------------------------------- keys-as-M attention

    @dsl_user_op
    def ldmatrix_x2(addr: Int32, *, loc=None, ip=None):
        out = asm(
            llvm.StructType.get_literal([T.i32()] * 2),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {$0, $1}, [$2];",
            "=r,=r,r,~{memory}",
            loc=loc,
            ip=ip,
        )
        return words(out, 2, loc, ip)

    @dsl_user_op
    def shfl_idx8(v: Float32, k: int, *, loc=None, ip=None) -> Float32:
        """Lane ``k`` of the caller's aligned group of 8 lanes."""
        return Float32(
            asm(
                T.f32(),
                [Float32(v).ir_value(loc=loc, ip=ip)],
                "shfl.sync.idx.b32 $0, $1, " + str(k) + ", 0x181f, 0xffffffff;",
                "=f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_async_f32x4(
        addr: Int32,
        mbar: Int32,
        a: Float32,
        b: Float32,
        c: Float32,
        d: Float32,
        *,
        loc=None,
        ip=None,
    ) -> None:
        asm(
            None,
            [Int32(addr).ir_value(loc=loc, ip=ip), Int32(mbar).ir_value(loc=loc, ip=ip)]
            + [Float32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c, d)],
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [$0], {$2, $3, $4, $5}, [$1];",
            "r,r,f,f,f,f,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_async_f32x2(
        addr: Int32, mbar: Int32, a: Float32, b: Float32, *, loc=None, ip=None
    ) -> None:
        asm(
            None,
            [Int32(addr).ir_value(loc=loc, ip=ip), Int32(mbar).ir_value(loc=loc, ip=ip)]
            + [Float32(v).ir_value(loc=loc, ip=ip) for v in (a, b)],
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [$0], {$2, $3}, [$1];",
            "r,r,f,f,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def mbar_init_expect(mbar: Int32, tx_bytes: int, *, loc=None, ip=None) -> None:
        """One-arrival mbarrier expecting ``tx_bytes`` (its own arrive done), released to the
        cluster (a cluster barrier must follow before others complete bytes on it)."""
        asm(
            None,
            [Int32(mbar).ir_value(loc=loc, ip=ip)],
            "mbarrier.init.shared::cta.b64 [$0], 1;\n\t"
            f"mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], {tx_bytes};\n\t"
            "fence.mbarrier_init.release.cluster;",
            "r,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def mbar_wait0(mbar: Int32, *, loc=None, ip=None) -> None:
        asm(
            None,
            [Int32(mbar).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .pred p;\n\t"
            "WAIT${:uid}:\n\t"
            "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], 0;\n\t"
            "@!p bra WAIT${:uid};\n\t}",
            "r,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cluster_wait_aligned(*, loc=None, ip=None) -> None:
        asm(None, [], "barrier.cluster.wait.aligned;", "~{memory}", loc=loc, ip=ip)

    @dsl_user_op
    def bulk_load_global(dst: Int32, src: Int64, size: int, mbar: Int32, *, loc=None, ip=None):
        """Copy ``size`` bytes of global memory into this CTA's shared memory; the copy completes
        its bytes on the barrier at ``mbar``."""
        asm(
            None,
            [
                Int32(dst).ir_value(loc=loc, ip=ip),
                Int64(src).ir_value(loc=loc, ip=ip),
                Int32(mbar).ir_value(loc=loc, ip=ip),
            ],
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
            f"[$0], [$1], {size}, [$2];",
            "r,l,r,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def bulk_store_global(dst: Int64, src: Int32, size: int, *, loc=None, ip=None) -> None:
        """Copy ``size`` bytes of this CTA's shared memory to global memory (``bulk_wait_read``
        before the CTA exits)."""
        asm(
            None,
            [Int64(dst).ir_value(loc=loc, ip=ip), Int32(src).ir_value(loc=loc, ip=ip)],
            f"cp.async.bulk.global.shared::cta.bulk_group [$0], [$1], {size};\n\t"
            "cp.async.bulk.commit_group;",
            "l,r,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def bulk_wait_read(*, loc=None, ip=None) -> None:
        """This thread's bulk copies have read their shared-memory sources."""
        asm(None, [], "cp.async.bulk.wait_group.read 0;", "~{memory}", loc=loc, ip=ip)

    @dsl_user_op
    def st_global_b16(addr: Int64, w: Int32, *, loc=None, ip=None) -> None:
        asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(w).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b16 h;\n\tcvt.u16.u32 h, $1;\n\tst.global.b16 [$0], h;\n\t}",
            "l,r,~{memory}",
            loc=loc,
            ip=ip,
        )

    # ------------------------------------------------- query RoPE, as mla_rope_inplace computes it

    @dsl_user_op
    def bf16_halves(w: Int32, *, loc=None, ip=None):
        """BF16 pair (element 0 in the low half) -> two FP32 values, exact."""
        out = asm(
            llvm.StructType.get_literal([T.f32()] * 2),
            [Int32(w).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b32 lo, hi;\n\tshl.b32 lo, $2, 16;\n\tand.b32 hi, $2, 0xffff0000;\n\t"
            "mov.b32 $0, lo;\n\tmov.b32 $1, hi;\n\t}",
            "=f,=f,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
        return floats(out, 2, loc, ip)

    @dsl_user_op
    def ld_shared_b32(addr: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            asm(
                T.i32(),
                [Int32(addr).ir_value(loc=loc, ip=ip)],
                "ld.shared.b32 $0, [$1];",
                "=r,r,~{memory}",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_shared_b32(addr: Int32, w: Int32, *, loc=None, ip=None) -> None:
        asm(
            None,
            [Int32(addr).ir_value(loc=loc, ip=ip), Int32(w).ir_value(loc=loc, ip=ip)],
            "st.shared.b32 [$0], $1;",
            "r,r,~{memory}",
            loc=loc,
            ip=ip,
        )

    NEG_INF = float("-inf")

    class DirectSparseDecode:
        """One launch per (heads, selection widths, cluster, index/mapping types, readiness).

        ``heads`` is the MMA head count (16, 32 or 64); ``q_heads`` (default ``heads``) query
        heads are read and written: with 8 of 16, the other 8 rows of the query tile are zero
        and their results are discarded, so the real heads come out as the 16-head kernel
        computes them from a zero-padded query. Only the real heads' partial outputs and
        (max, sum) pairs go to the channel owners.

        CTA ``rank`` of a row's cluster owns main columns ``[rank * main_keys, ...)`` (key rows
        ``0 .. main_keys``) and SWA columns ``[rank * swa_share, ...)`` (key rows after them). The
        head-as-M kernel attends those ranges separately and merges them in registers. When
        both readiness flags are set, it computes the main part before the dependent wait.
        """

        def __init__(
            self,
            heads: int,
            swa_width: int,
            main_width: int,
            cluster: int,
            mapped: bool,
            swa_index64: bool,
            main_index64: bool,
            inputs_ready: bool,
            main_ready: bool,
            use_pdl: bool,
            plain_edge: bool,
            swa_vec: int = 16,
            main_vec: int = 8,
            q_heads: int = 0,
            q_rope: bool = False,
            bulk_exchange: bool = False,
            export_slots: bool = False,
            fmul2: bool = False,
            keys_as_m: bool = False,
            main_prewait: bool = False,
            o_rope: bool = False,
            late_coefs: bool = False,
            rows_out: bool = False,
            rows_in: bool = False,
            swa_scaled: bool = True,
            swa_scale_exponent: int = 0,
            saturate: bool = False,
            q_scale_exponent: int = 0,
            trigger_wait: bool = False,
            swa_ready: bool = False,
            bf16x2_rows: bool = False,
        ):
            self.q_heads = q_heads or heads
            self.heads = heads
            self.head_tiles = heads // 16
            self.ksplit = 8 // self.head_tiles
            self.swa_width = swa_width
            self.main_width = main_width
            self.cluster = cluster
            assert cluster <= 8 or (keys_as_m and not saturate), "16-CTA clusters: BF16 keys-as-M"
            self.main_keys, self.swa_keys = cta_keys(swa_width, main_width, cluster)
            self.keys = self.main_keys + self.swa_keys
            # Window columns per CTA (a 16-CTA cluster spreads the window over all its CTAs).
            self.swa_share = ceil_div(swa_width, cluster) if cluster > 8 else self.swa_keys
            self.mapped = mapped
            self.swa_index64 = swa_index64
            self.main_index64 = main_index64
            # Widest load (bytes) every row's payload start is aligned to.
            self.swa_vec = swa_vec
            self.main_vec = main_vec
            # SWA rows carry UE8M0 scales per 32 channels (528 B) or are E4M3(x / 2**e) (512 B).
            self.swa_scaled = swa_scaled
            self.swa_scale_exponent = 0 if swa_scaled else swa_scale_exponent
            # ``saturate`` (PrimTS): attend directly in E4M3 via ``m16n8k32`` FP8 MMA. SWA_FP8
            # rows copy straight into shared memory with zero decode; MAIN decodes directly to
            # E4M3 at 2**e in the SWA rows' domain; scaled SWA records round at unit scale; and
            # the RoPE'd query rounds to E4M3 at 2**q_scale_exponent. Softmax probabilities store
            # as E4M3(256 * exp2(s - m)), compensated in the epilogue with 2**e / 256.
            self.fp8_mma = saturate
            self.main_f16_path = saturate and self.swa_scale_exponent >= -4
            self.main_inv_scale = 2.0**-self.swa_scale_exponent
            self.main_inv_scale_f16x2 = (
                _pow2_f16_pair(-self.swa_scale_exponent) if self.main_f16_path else 0
            )
            self.q_scale_exponent = q_scale_exponent if saturate else 0
            self.q_inv_scale_bf16x2 = _pow2_bf16_pair(-self.q_scale_exponent) if saturate else 0
            self.out_scale = (2.0**self.swa_scale_exponent / 256.0) if saturate else 1.0
            self.inputs_ready = inputs_ready
            self.main_ready = main_ready and main_width > 0
            self.keys_as_m = keys_as_m
            # The main part runs before the dependent wait when its rows and the query are final.
            self.pre_main = self.main_ready and inputs_ready and not keys_as_m
            # Main rows final but the query not: they are loaded before the dependent wait.
            self.main_prewait = main_prewait and use_pdl and self.main_ready and not self.pre_main
            # Keys-as-M: dependents launch after this launch's dependency wait, not at its start.
            self.trigger_wait = trigger_wait and keys_as_m and use_pdl and not self.main_prewait
            # Keys-as-M with ``swa_ready``: SWA rows decode before the dependency wait; main rows, and the query unless
            # ``inputs_ready``, after it.
            self.pre_swa = bool(swa_ready) and keys_as_m and swa_width > 0 and not self.main_ready
            # Keys-as-M BF16 key rows decoded with BF16x2 products and stored without bank conflicts.
            self.bf16x2_rows = bool(bf16x2_rows) and keys_as_m and not saturate and swa_scaled
            self.use_pdl = use_pdl
            self.plain_edge = plain_edge
            self.q_rope = q_rope
            self.o_rope = o_rope
            # The sinks and RoPE coefficients reach shared memory after the key resolve is issued.
            self.late_coefs = late_coefs
            self.export_slots = export_slots and mapped and main_width > 0
            # Keys-as-M: ``rows_out`` stores the decoded main rows as laid out in shared memory;
            # ``rows_in`` (main rows final at launch) copies that image in instead of decoding them.
            self.rows_out = rows_out and keys_as_m and not self.main_ready
            self.rows_in = rows_in and keys_as_m and self.main_ready
            if keys_as_m:
                self.layout = _keys_as_m_smem_layout(self.keys, cluster, fp8=saturate)
            else:
                self.layout = smem_layout(
                    heads,
                    self.main_keys,
                    self.swa_keys,
                    cluster,
                    send_heads=min(self.q_heads, heads),
                    bulk=bulk_exchange,
                    fp8=saturate,
                )
            self.bulk = self.layout["bulk"]
            self.fmul2 = fmul2

        @cute.jit
        def __call__(
            self,
            q: cute.Pointer,
            swa: cute.Pointer,
            swa_index: cute.Pointer,
            main: cute.Pointer,
            main_index: cute.Pointer,
            table: cute.Pointer,
            requests: cute.Pointer,
            visible: cute.Pointer,
            sink: cute.Pointer,
            out: cute.Pointer,
            rows: Int32,
            swa_stride: Int64,
            main_stride: Int64,
            swa_index_stride: Int64,
            main_index_stride: Int64,
            table_rows: Int32,
            table_cols: Int32,
            table_stride: Int64,
            page_size: Int64,
            max_positions: Int64,
            swa_capacity: Int64,
            main_capacity: Int64,
            scale_log2: Float32,
            q_positions: cute.Pointer,
            q_cos_sin: cute.Pointer,
            slots_out: cute.Pointer,
            main_rows: cute.Pointer,
            stream,
        ):
            self.kernel(
                q,
                swa,
                swa_index,
                main,
                main_index,
                table,
                requests,
                visible,
                sink,
                out,
                swa_stride,
                main_stride,
                swa_index_stride,
                main_index_stride,
                table_rows,
                table_cols,
                table_stride,
                page_size,
                max_positions,
                swa_capacity,
                main_capacity,
                scale_log2,
                q_positions,
                q_cos_sin,
                slots_out,
                main_rows,
            ).launch(
                grid=[self.cluster, rows, 1],
                block=[_THREADS, 1, 1],
                cluster=[self.cluster, 1, 1],
                smem=self.layout["total"],
                stream=stream,
                use_pdl=self.use_pdl and not self.plain_edge,
            )

        @cute.jit
        def _resolve(
            self,
            local,
            rank,
            row,
            swa_index,
            main_index,
            table,
            requests,
            visible,
            swa_index_stride,
            main_index_stride,
            table_rows,
            table_cols,
            table_stride,
            page_size,
            max_positions,
            swa_capacity,
            main_capacity,
            do_swa: cutlass.Constexpr,
            do_main: cutlass.Constexpr,
            sSlot,
            sKind,
            slots_out=None,
        ):
            """Slot and kind (1 SWA, 2 main, 0 none) of key row ``local``, CSA2's mapping rules;
            with ``export_slots`` the main slots also go to ``slots_out [rows, main_width]``."""
            if const_expr(do_main and self.main_keys > 0):
                column = rank * self.main_keys + local
                if (local < self.main_keys) & (column < self.main_width):
                    logical = ld_global_index(
                        Int64(main_index.toint())
                        + (Int64(row) * main_index_stride + Int64(column))
                        * (8 if self.main_index64 else 4),
                        self.main_index64,
                    )
                    slot = logical
                    if const_expr(self.mapped):
                        slot = Int64(-1)
                        request = ld_global_index(Int64(requests.toint()) + Int64(row) * 8, True)
                        seen = ld_global_index(Int64(visible.toint()) + Int64(row) * 8, True)
                        if (table_rows > 0) & (table_cols > 0) & (logical >= 0):
                            bounded = logical
                            if bounded > max_positions:
                                bounded = max_positions
                            if bounded > Int64(2**31 - 1):
                                bounded = Int64(2**31 - 1)
                            page = Int64(Int32(bounded) // Int32(page_size))
                            safe_request = request
                            if safe_request < 0:
                                safe_request = Int64(0)
                            if safe_request > Int64(table_rows) - 1:
                                safe_request = Int64(table_rows) - 1
                            safe_page = page
                            if safe_page > Int64(table_cols) - 1:
                                safe_page = Int64(table_cols) - 1
                            physical = Int64(
                                ld_global_s32(
                                    Int64(table.toint())
                                    + (safe_request * table_stride + safe_page) * 4
                                )
                            )
                            valid = (logical < max_positions) & (page < Int64(table_cols))
                            valid = valid & (request >= 0) & (request < Int64(table_rows))
                            valid = valid & (physical >= 0) & (logical < seen)
                            if valid:
                                slot = physical * page_size + Int64(
                                    Int32(bounded) % Int32(page_size)
                                )
                    kind = Int32(0)
                    if (slot >= 0) & (slot < main_capacity):
                        kind = Int32(2)
                    sSlot[local] = slot
                    sKind[local] = kind
                    if const_expr(self.export_slots and slots_out is not None):
                        st_global_s64(
                            Int64(slots_out.toint())
                            + (Int64(row) * Int64(self.main_width) + Int64(column)) * 8,
                            slot,
                        )
            if const_expr(do_swa and self.swa_keys > 0):
                column = rank * self.swa_share + (local - self.main_keys)
                valid = (local >= self.main_keys) & (column < self.swa_width)
                if const_expr(self.swa_share < self.swa_keys):
                    valid = valid & (local - self.main_keys < self.swa_share)
                if valid:
                    slot = ld_global_index(
                        Int64(swa_index.toint())
                        + (Int64(row) * swa_index_stride + Int64(column))
                        * (8 if self.swa_index64 else 4),
                        self.swa_index64,
                    )
                    kind = Int32(0)
                    if (slot >= 0) & (slot < swa_capacity):
                        kind = Int32(1)
                    sSlot[local] = slot
                    sKind[local] = kind

        @cute.jit
        def _decode_rows(
            self,
            warp,
            lane,
            k_addr,
            swa,
            main,
            swa_stride,
            main_stride,
            sSlot,
            sKind,
            first: cutlass.Constexpr,
            count: cutlass.Constexpr,
            want: cutlass.Constexpr,
        ):
            """Decode key rows ``first .. first + count`` of the wanted kinds (bit 1 SWA, bit 2
            main, bit 4 empty) into BF16 shared-memory rows; lane ``l`` owns channels
            ``16l .. 16l + 15``."""
            per_warp: cutlass.Constexpr = ceil_div(count, 8)
            data = cute.make_rmem_tensor(cute.make_layout((per_warp, 4), stride=(4, 1)), Int32)
            scale_byte = cute.make_rmem_tensor(cute.make_layout((per_warp,)), Int32)
            kinds = cute.make_rmem_tensor(cute.make_layout((per_warp,)), Int32)
            self._load_rows(
                warp,
                lane,
                swa,
                main,
                swa_stride,
                main_stride,
                sSlot,
                sKind,
                first,
                count,
                want,
                data,
                scale_byte,
                kinds,
            )
            self._store_rows(warp, lane, k_addr, first, count, want, data, scale_byte, kinds)

        @cute.jit
        def _load_rows(
            self,
            warp,
            lane,
            swa,
            main,
            swa_stride,
            main_stride,
            sSlot,
            sKind,
            first: cutlass.Constexpr,
            count: cutlass.Constexpr,
            want: cutlass.Constexpr,
            data,
            scale_byte,
            kinds,
        ):
            """The global loads of ``_decode_rows`` into registers, for ``_store_rows``."""
            per_warp: cutlass.Constexpr = ceil_div(count, 8)
            swa_base = Int64(swa.toint())
            main_base = Int64(main.toint())
            for i in cutlass.range_constexpr(per_warp):
                r = first + warp + 8 * i
                kinds[i] = Int32(-1)
                if r < first + count:
                    kind = sKind[r]
                    slot = sSlot[r]
                    if const_expr(want & 1):
                        if kind == 1:
                            row_base = swa_base + slot * swa_stride
                            src = row_base + Int64(16 * lane)
                            if const_expr(self.swa_vec == 16):
                                w0, w1, w2, w3 = ld_global_v4(src)
                                data[i, 0] = w0
                                data[i, 1] = w1
                                data[i, 2] = w2
                                data[i, 3] = w3
                            elif const_expr(self.swa_vec == 8):
                                w0, w1 = ld_global_v2(src)
                                w2, w3 = ld_global_v2(src + 8)
                                data[i, 0] = w0
                                data[i, 1] = w1
                                data[i, 2] = w2
                                data[i, 3] = w3
                            else:
                                for wi in cutlass.range_constexpr(4):
                                    data[i, wi] = ld_global_b32(src + 4 * wi)
                            if const_expr(self.swa_scaled):
                                scale_byte[i] = ld_global_u8(row_base + Int64(HEAD_DIM + lane // 2))
                            kinds[i] = Int32(1)
                    if const_expr(want & 2):
                        if kind == 2:
                            row_base = main_base + slot * main_stride
                            src = row_base + Int64(8 * lane)
                            if const_expr(self.main_vec == 8):
                                w0, w1 = ld_global_v2(src)
                                data[i, 0] = w0
                                data[i, 1] = w1
                            else:
                                data[i, 0] = ld_global_b32(src)
                                data[i, 1] = ld_global_b32(src + 4)
                            scale_byte[i] = ld_global_u8(row_base + Int64(HEAD_DIM // 2 + lane))
                            kinds[i] = Int32(2)
                    if const_expr(want & 4):
                        if kind == 0:
                            kinds[i] = Int32(0)

        @cute.jit
        def _store_rows(
            self,
            warp,
            lane,
            k_addr,
            first: cutlass.Constexpr,
            count: cutlass.Constexpr,
            want: cutlass.Constexpr,
            data,
            scale_byte,
            kinds,
        ):
            """The rows ``_load_rows`` loaded, decoded into their shared-memory rows."""
            if const_expr(self.bf16x2_rows):
                self._store_rows_bf16x2(
                    warp, lane, k_addr, first, count, want, data, scale_byte, kinds
                )
            else:
                self._store_rows_f32(
                    warp, lane, k_addr, first, count, want, data, scale_byte, kinds
                )

        @cute.jit
        def _store_rows_bf16x2(
            self,
            warp,
            lane,
            k_addr,
            first: cutlass.Constexpr,
            count: cutlass.Constexpr,
            want: cutlass.Constexpr,
            data,
            scale_byte,
            kinds,
        ):
            """``_store_rows`` with BF16x2 products; lanes with bit 2 set store their upper 16 bytes first, so
            each quarter-warp phase hits 8 distinct 16-byte bank groups."""
            per_warp: cutlass.Constexpr = ceil_div(count, 8)
            swap = lane & 4
            off0 = (lane & 4) * 4
            off1 = off0 ^ 16
            for i in cutlass.range_constexpr(per_warp):
                r = first + warp + 8 * i
                dst = k_addr + r * _KEY_ROW + 32 * lane
                if const_expr(want & 1):
                    if kinds[i] == 1:
                        d0 = selp_i32(swap, data[i, 2], data[i, 0])
                        d1 = selp_i32(swap, data[i, 3], data[i, 1])
                        d2 = selp_i32(swap, data[i, 0], data[i, 2])
                        d3 = selp_i32(swap, data[i, 1], data[i, 3])
                        sb = swa_scale_bf16x2(scale_byte[i])
                        o0, o1 = swa_decode4_bf16(d0, sb)
                        o2, o3 = swa_decode4_bf16(d1, sb)
                        o4, o5 = swa_decode4_bf16(d2, sb)
                        o6, o7 = swa_decode4_bf16(d3, sb)
                        st_shared_v4(dst + off0, o0, o1, o2, o3)
                        st_shared_v4(dst + off1, o4, o5, o6, o7)
                if const_expr(want & 2):
                    if kinds[i] == 2:
                        d0 = selp_i32(swap, data[i, 1], data[i, 0])
                        d1 = selp_i32(swap, data[i, 0], data[i, 1])
                        sb = e4m3_scale_bf16x2(scale_byte[i])
                        o0, o1, o2, o3 = main_decode8_bf16(d0, sb)
                        o4, o5, o6, o7 = main_decode8_bf16(d1, sb)
                        st_shared_v4(dst + off0, o0, o1, o2, o3)
                        st_shared_v4(dst + off1, o4, o5, o6, o7)
                if const_expr(want & 4):
                    if kinds[i] == 0:
                        st_shared_v4(dst + off0, Int32(0), Int32(0), Int32(0), Int32(0))
                        st_shared_v4(dst + off1, Int32(0), Int32(0), Int32(0), Int32(0))

        @cute.jit
        def _store_rows_f32(
            self,
            warp,
            lane,
            k_addr,
            first: cutlass.Constexpr,
            count: cutlass.Constexpr,
            want: cutlass.Constexpr,
            data,
            scale_byte,
            kinds,
        ):
            """``_store_rows`` with FP32 products (or the E4M3 rows of ``saturate``)."""
            per_warp: cutlass.Constexpr = ceil_div(count, 8)
            for i in cutlass.range_constexpr(per_warp):
                r = first + warp + 8 * i
                if const_expr(self.fp8_mma):
                    dst = k_addr + r * _KEY_ROW_FP8 + 16 * lane
                    if const_expr(want & 1):
                        if kinds[i] == 1:
                            if const_expr(self.swa_scaled):
                                s = swa_scale(scale_byte[i])
                                o0 = swa_decode4_to_e4m3(data[i, 0], s, self.fmul2)
                                o1 = swa_decode4_to_e4m3(data[i, 1], s, self.fmul2)
                                o2 = swa_decode4_to_e4m3(data[i, 2], s, self.fmul2)
                                o3 = swa_decode4_to_e4m3(data[i, 3], s, self.fmul2)
                                st_shared_v4(dst, o0, o1, o2, o3)
                            else:
                                st_shared_v4(dst, data[i, 0], data[i, 1], data[i, 2], data[i, 3])
                    if const_expr(want & 2):
                        if kinds[i] == 2:
                            if const_expr(self.main_f16_path):
                                s16 = e4m3_scale_f16x2(
                                    scale_byte[i],
                                    self.main_inv_scale_f16x2,
                                    self.swa_scale_exponent != 0,
                                )
                                o0, o1 = main_decode8_to_e4m3_f16(data[i, 0], s16)
                                o2, o3 = main_decode8_to_e4m3_f16(data[i, 1], s16)
                            else:
                                s = e4m3_scale(scale_byte[i]) * Float32(self.main_inv_scale)
                                o0, o1 = main_decode8_to_e4m3_f32(data[i, 0], s, self.fmul2)
                                o2, o3 = main_decode8_to_e4m3_f32(data[i, 1], s, self.fmul2)
                            st_shared_v4(dst, o0, o1, o2, o3)
                    if const_expr(want & 4):
                        if kinds[i] == 0:
                            st_shared_v4(dst, Int32(0), Int32(0), Int32(0), Int32(0))
                else:
                    dst = k_addr + r * _KEY_ROW + 32 * lane
                    if const_expr(want & 1):
                        if kinds[i] == 1:
                            s = Float32(2.0**self.swa_scale_exponent)
                            if const_expr(self.swa_scaled):
                                s = swa_scale(scale_byte[i])
                            o0, o1 = self._swa4(data[i, 0], s)
                            o2, o3 = self._swa4(data[i, 1], s)
                            o4, o5 = self._swa4(data[i, 2], s)
                            o6, o7 = self._swa4(data[i, 3], s)
                            st_shared_v4(dst, o0, o1, o2, o3)
                            st_shared_v4(dst + 16, o4, o5, o6, o7)
                    if const_expr(want & 2):
                        if kinds[i] == 2:
                            s = e4m3_scale(scale_byte[i])
                            o0, o1, o2, o3 = self._main8(data[i, 0], s)
                            o4, o5, o6, o7 = self._main8(data[i, 1], s)
                            st_shared_v4(dst, o0, o1, o2, o3)
                            st_shared_v4(dst + 16, o4, o5, o6, o7)
                    if const_expr(want & 4):
                        if kinds[i] == 0:
                            st_shared_v4(dst, Int32(0), Int32(0), Int32(0), Int32(0))
                            st_shared_v4(dst + 16, Int32(0), Int32(0), Int32(0), Int32(0))

        @cute.jit
        def _main8(self, w, s):
            if const_expr(self.fmul2):
                return main_decode8_x2(w, s)
            return main_decode8(w, s)

        @cute.jit
        def _swa4(self, w, s):
            if const_expr(self.fmul2):
                return swa_decode4_x2(w, s)
            return swa_decode4(w, s)

        @cute.jit
        def _part(
            self,
            tidx,
            warp,
            lane,
            q_addr,
            k_addr,
            sp_addr,
            p_addr,
            sKind,
            sML,
            oacc,
            scale_log2: Float32,
            key0: cutlass.Constexpr,
            nkeys: cutlass.Constexpr,
            part: cutlass.Constexpr,
        ):
            """Attention of every head over key rows ``key0 .. key0 + nkeys``: unnormalized
            ``O = exp2(S - m) V`` into ``oacc`` and per-head ``(m, sum exp2(S - m))`` into
            ``sML[part]``, with ``S`` in log2 units."""
            heads: cutlass.Constexpr = self.heads
            head_tiles: cutlass.Constexpr = self.head_tiles
            ksplit: cutlass.Constexpr = self.ksplit
            prow: cutlass.Constexpr = self.layout["prow"]
            g = lane // 4
            t = lane % 4
            ht = warp % head_tiles
            ks = warp // head_tiles
            a_row = 16 * ht + lane % 16
            a_col = 8 * (lane // 16)

            # S = Q K^T: every warp a (head tile, channel slice), partial sums over its slice.
            n_tiles: cutlass.Constexpr = nkeys // 8
            k_slice: cutlass.Constexpr = HEAD_DIM // ksplit
            acc = cute.make_rmem_tensor(cute.make_layout((n_tiles, 4), stride=(4, 1)), Float32)
            acc.fill(0.0)
            b_key = lane % 8 + 8 * (lane // 16)
            if const_expr(self.fp8_mma):
                a_col_b = 16 * (lane // 16)
                b_col_b = 16 * ((lane // 8) % 2)
                for kk in cutlass.range_constexpr(k_slice // 32):
                    d0 = ks * k_slice + 32 * kk
                    a0, a1, a2, a3 = ldmatrix_x4(
                        q_addr + a_row * _KEY_ROW_FP8 + d0 + a_col_b, False
                    )
                    for np in cutlass.range_constexpr(n_tiles // 2):
                        b0, b1, b2, b3 = ldmatrix_x4(
                            k_addr + (key0 + 16 * np + b_key) * _KEY_ROW_FP8 + d0 + b_col_b, False
                        )
                        c0, c1, c2, c3 = mma_e4m3(
                            a0,
                            a1,
                            a2,
                            a3,
                            b0,
                            b1,
                            acc[2 * np, 0],
                            acc[2 * np, 1],
                            acc[2 * np, 2],
                            acc[2 * np, 3],
                        )
                        acc[2 * np, 0] = c0
                        acc[2 * np, 1] = c1
                        acc[2 * np, 2] = c2
                        acc[2 * np, 3] = c3
                        e0, e1, e2, e3 = mma_e4m3(
                            a0,
                            a1,
                            a2,
                            a3,
                            b2,
                            b3,
                            acc[2 * np + 1, 0],
                            acc[2 * np + 1, 1],
                            acc[2 * np + 1, 2],
                            acc[2 * np + 1, 3],
                        )
                        acc[2 * np + 1, 0] = e0
                        acc[2 * np + 1, 1] = e1
                        acc[2 * np + 1, 2] = e2
                        acc[2 * np + 1, 3] = e3
            else:
                b_col = 8 * ((lane // 8) % 2)
                for kk in cutlass.range_constexpr(k_slice // 16):
                    d0 = ks * k_slice + 16 * kk
                    a0, a1, a2, a3 = ldmatrix_x4(
                        q_addr + a_row * _KEY_ROW + (d0 + a_col) * 2, False
                    )
                    for np in cutlass.range_constexpr(n_tiles // 2):
                        b0, b1, b2, b3 = ldmatrix_x4(
                            k_addr + (key0 + 16 * np + b_key) * _KEY_ROW + (d0 + b_col) * 2, False
                        )
                        c0, c1, c2, c3 = mma_bf16(
                            a0,
                            a1,
                            a2,
                            a3,
                            b0,
                            b1,
                            acc[2 * np, 0],
                            acc[2 * np, 1],
                            acc[2 * np, 2],
                            acc[2 * np, 3],
                        )
                        acc[2 * np, 0] = c0
                        acc[2 * np, 1] = c1
                        acc[2 * np, 2] = c2
                        acc[2 * np, 3] = c3
                        e0, e1, e2, e3 = mma_bf16(
                            a0,
                            a1,
                            a2,
                            a3,
                            b2,
                            b3,
                            acc[2 * np + 1, 0],
                            acc[2 * np + 1, 1],
                            acc[2 * np + 1, 2],
                            acc[2 * np + 1, 3],
                        )
                        acc[2 * np + 1, 0] = e0
                        acc[2 * np + 1, 1] = e1
                        acc[2 * np + 1, 2] = e2
                        acc[2 * np + 1, 3] = e3
            part_addr = sp_addr + ks * (heads * nkeys * 4)
            for n in cutlass.range_constexpr(n_tiles):
                h0 = 16 * ht + g
                st_shared_f32x2(part_addr + (h0 * nkeys + 8 * n + 2 * t) * 4, acc[n, 0], acc[n, 1])
                st_shared_f32x2(
                    part_addr + ((h0 + 8) * nkeys + 8 * n + 2 * t) * 4, acc[n, 2], acc[n, 3]
                )
            cute.arch.sync_threads()
            # Sum the channel slices into slice 0, in log2 units; invalid keys -inf.
            for i in cutlass.range_constexpr(ceil_div(heads * nkeys, _THREADS)):
                idx = tidx + _THREADS * i
                if idx < heads * nkeys:
                    total = Float32(0.0)
                    for s in cutlass.range_constexpr(ksplit):
                        total = total + ld_shared_f32(sp_addr + (s * heads * nkeys + idx) * 4)
                    value = total * scale_log2
                    if sKind[key0 + idx % nkeys] == 0:
                        value = Float32(NEG_INF)
                    st_shared_f32(sp_addr + idx * 4, value)
            cute.arch.sync_threads()

            # Softmax numerators per head (a warp per head, heads / 8 each).
            part_pad: cutlass.Constexpr = pad_up(nkeys, 32) if self.fp8_mma else nkeys
            per_lane: cutlass.Constexpr = ceil_div(part_pad, 32)
            for hh in cutlass.range_constexpr(heads // 8):
                h = warp * (heads // 8) + hh
                vals = cute.make_rmem_tensor(cute.make_layout((per_lane,)), Float32)
                m = Float32(NEG_INF)
                for i in cutlass.range_constexpr(per_lane):
                    j = lane + 32 * i
                    vals[i] = Float32(NEG_INF)
                    if j < nkeys:
                        vals[i] = ld_shared_f32(sp_addr + (h * nkeys + j) * 4)
                    m = cute.arch.fmax(m, vals[i])
                for mask in (16, 8, 4, 2, 1):
                    m = shfl_max(m, mask)
                safe = m
                if m == Float32(NEG_INF):
                    safe = Float32(0.0)
                total = Float32(0.0)
                for i in cutlass.range_constexpr(per_lane):
                    j = lane + 32 * i
                    p = exp2(vals[i] - safe)
                    total = total + p
                    if const_expr(self.fp8_mma):
                        if j < part_pad:
                            st_shared_b8(
                                p_addr + h * prow + j,
                                e4m3_byte(p * Float32(256.0)) if j < nkeys else Int32(0),
                            )
                    else:
                        if j < nkeys:
                            st_shared_b16(p_addr + h * prow + 2 * j, bf16_bits(p))
                for mask in (16, 8, 4, 2, 1):
                    total = shfl_sum(total, mask)
                if lane == 0:
                    sML[part * 2 * heads + 2 * h] = m
                    sML[part * 2 * heads + 2 * h + 1] = total
            cute.arch.sync_threads()

            # O = P V: every warp a (head tile, channel slice).
            d_slice: cutlass.Constexpr = HEAD_DIM // self.ksplit
            if const_expr(self.fp8_mma):
                a_col_b = 16 * (lane // 16)
                for kk in cutlass.range_constexpr(part_pad // 32):
                    a0, a1, a2, a3 = ldmatrix_x4(p_addr + a_row * prow + 32 * kk + a_col_b, False)
                    for np in cutlass.range_constexpr(d_slice // 16):
                        n0 = ks * d_slice + 16 * np
                        b0, b1, b2, b3 = ldmatrix_m16n16_x2_trans_b8(
                            k_addr + (key0 + 32 * kk + lane) * _KEY_ROW_FP8 + n0
                        )
                        c0, c1, c2, c3 = mma_e4m3(
                            a0,
                            a1,
                            a2,
                            a3,
                            b0,
                            b2,
                            oacc[2 * np, 0],
                            oacc[2 * np, 1],
                            oacc[2 * np, 2],
                            oacc[2 * np, 3],
                        )
                        oacc[2 * np, 0] = c0
                        oacc[2 * np, 1] = c1
                        oacc[2 * np, 2] = c2
                        oacc[2 * np, 3] = c3
                        e0, e1, e2, e3 = mma_e4m3(
                            a0,
                            a1,
                            a2,
                            a3,
                            b1,
                            b3,
                            oacc[2 * np + 1, 0],
                            oacc[2 * np + 1, 1],
                            oacc[2 * np + 1, 2],
                            oacc[2 * np + 1, 3],
                        )
                        oacc[2 * np + 1, 0] = e0
                        oacc[2 * np + 1, 1] = e1
                        oacc[2 * np + 1, 2] = e2
                        oacc[2 * np + 1, 3] = e3
            else:
                v_key = lane % 8 + 8 * ((lane // 8) % 2)
                v_col = 8 * (lane // 16)
                for kk in cutlass.range_constexpr(nkeys // 16):
                    a0, a1, a2, a3 = ldmatrix_x4(
                        p_addr + a_row * prow + (16 * kk + a_col) * 2, False
                    )
                    for np in cutlass.range_constexpr(d_slice // 16):
                        n0 = ks * d_slice + 16 * np
                        b0, b1, b2, b3 = ldmatrix_x4(
                            k_addr + (key0 + 16 * kk + v_key) * _KEY_ROW + (n0 + v_col) * 2, True
                        )
                        c0, c1, c2, c3 = mma_bf16(
                            a0,
                            a1,
                            a2,
                            a3,
                            b0,
                            b1,
                            oacc[2 * np, 0],
                            oacc[2 * np, 1],
                            oacc[2 * np, 2],
                            oacc[2 * np, 3],
                        )
                        oacc[2 * np, 0] = c0
                        oacc[2 * np, 1] = c1
                        oacc[2 * np, 2] = c2
                        oacc[2 * np, 3] = c3
                        e0, e1, e2, e3 = mma_bf16(
                            a0,
                            a1,
                            a2,
                            a3,
                            b2,
                            b3,
                            oacc[2 * np + 1, 0],
                            oacc[2 * np + 1, 1],
                            oacc[2 * np + 1, 2],
                            oacc[2 * np + 1, 3],
                        )
                        oacc[2 * np + 1, 0] = e0
                        oacc[2 * np + 1, 1] = e1
                        oacc[2 * np + 1, 2] = e2
                        oacc[2 * np + 1, 3] = e3

        @cute.kernel
        def kernel(
            self,
            q: cute.Pointer,
            swa: cute.Pointer,
            swa_index: cute.Pointer,
            main: cute.Pointer,
            main_index: cute.Pointer,
            table: cute.Pointer,
            requests: cute.Pointer,
            visible: cute.Pointer,
            sink: cute.Pointer,
            out: cute.Pointer,
            swa_stride: Int64,
            main_stride: Int64,
            swa_index_stride: Int64,
            main_index_stride: Int64,
            table_rows: Int32,
            table_cols: Int32,
            table_stride: Int64,
            page_size: Int64,
            max_positions: Int64,
            swa_capacity: Int64,
            main_capacity: Int64,
            scale_log2: Float32,
            q_positions: cute.Pointer,
            q_cos_sin: cute.Pointer,
            slots_out: cute.Pointer,
            main_rows: cute.Pointer,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            rank, row, _ = cute.arch.block_idx()
            warp = tidx // 32
            lane = tidx % 32
            g = lane // 4
            t = lane % 4

            heads: cutlass.Constexpr = self.heads
            keys: cutlass.Constexpr = self.keys
            main_keys: cutlass.Constexpr = self.main_keys
            swa_keys: cutlass.Constexpr = self.swa_keys
            head_tiles: cutlass.Constexpr = self.head_tiles
            cluster: cutlass.Constexpr = self.cluster
            lay = self.layout

            smem = SmemAllocator()
            sBase = smem.allocate_tensor(
                Uint8, cute.make_layout((lay["bytes"],)), byte_alignment=128
            )
            sSlot = smem.allocate_tensor(Int64, cute.make_layout((keys,)), byte_alignment=16)
            sKind = smem.allocate_tensor(Int32, cute.make_layout((keys,)), byte_alignment=16)
            sML = smem.allocate_tensor(Float32, cute.make_layout((4 * heads,)), byte_alignment=16)
            sSink = smem.allocate_tensor(Float32, cute.make_layout((heads,)), byte_alignment=16)
            # The query row's RoPE cos (32) then sin (32).
            sRope = smem.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)
            base = Int32(sBase.iterator.toint())
            share: cutlass.Constexpr = HEAD_DIM // cluster
            d_slice: cutlass.Constexpr = HEAD_DIM // self.ksplit
            o_tiles: cutlass.Constexpr = d_slice // 8
            k_addr = base
            sp_addr = base + lay["sp"]
            q_addr = base + lay["q"]
            q8_addr = base + lay["q8"]
            q_mma_addr = q8_addr if self.fp8_mma else q_addr
            p_addr = base + lay["p"]
            recv_addr = base + lay["recv"]
            block: cutlass.Constexpr = lay["block"]
            ml_off: cutlass.Constexpr = lay["ml_off"]
            out_addr = base + lay["out"]
            mbar_addr = base + lay["mbar"]

            if const_expr(self.bulk):
                # The barrier the sources' copies complete on; the cluster waits for every
                # CTA's before the first copy.
                if tidx == 0:
                    mbarrier_init_tx(mbar_addr, Int32(cluster * block))
                cluster_arrive_relaxed()
            if const_expr(self.keys_as_m):
                # The partial outputs and the (max, sum) pairs complete on two mbarriers, initialized
                # before any CTA stores (cluster barrier phase 1, waited before the push).
                if tidx == 0:
                    mbar_init_expect(mbar_addr, cluster * (block - 64))
                    mbar_init_expect(mbar_addr + 8, cluster * 64)
                cluster_arrive_relaxed()
            cta_image_bytes: cutlass.Constexpr = main_keys * lay["key_row"]
            image_src = Int64(main_rows.toint()) + Int64(row * cluster + rank) * Int64(
                cta_image_bytes
            )
            if const_expr(self.rows_in):
                # The main rows' image streams in while the slots resolve.
                if tidx == 0:
                    mbar_init_expect(mbar_addr + 16, cta_image_bytes)
                    fence_proxy_async_shared()
                    bulk_load_global(k_addr, image_src, cta_image_bytes, mbar_addr + 16)
            if const_expr(self.use_pdl and not self.main_prewait and not self.trigger_wait):
                griddepcontrol_launch_dependents()

            q_heads: cutlass.Constexpr = self.q_heads
            q_base = Int64(q.toint()) + Int64(row) * Int64(q_heads * HEAD_DIM * 2)
            q_chunks: cutlass.Constexpr = q_heads * HEAD_DIM // 8
            # The sinks and the row's RoPE coefficients (its position is final long before this layer);
            # with late_coefs through registers, so their loads never hold up the key rows' resolve.
            sink_v = Float32(0.0)
            rope_pos = Int32(0)
            rope_v = Float32(0.0)
            if const_expr(self.late_coefs):
                if tidx < q_heads:
                    sink_v = ld_global_f32(Int64(sink.toint()) + Int64(4 * tidx))
                if const_expr(self.q_rope):
                    if tidx < 64:
                        rope_pos = ld_global_s32(Int64(q_positions.toint()) + Int64(row) * 4)
            else:
                if tidx < q_heads:
                    sSink[tidx] = ld_global_f32(Int64(sink.toint()) + Int64(4 * tidx)) * LOG2E
                if const_expr(self.q_rope):
                    if tidx < 64:
                        sRope[tidx] = ld_global_f32(
                            Int64(q_cos_sin.toint())
                            + Int64(ld_global_s32(Int64(q_positions.toint()) + Int64(row) * 4))
                            * Int64(64 * 4)
                            + Int64(4 * tidx)
                        )
            # Main rows resolved before the dependent wait: the coefficients load right after them.
            rope_early: cutlass.Constexpr = self.pre_main or self.main_prewait
            late_rope: cutlass.Constexpr = self.late_coefs and self.q_rope
            if const_expr(q_heads < heads and not self.keys_as_m):
                # Padding heads: a zero query row (their outputs are not stored).
                if tidx >= q_heads:
                    if tidx < heads:
                        sSink[tidx] = Float32(0.0)
                for i in cutlass.range_constexpr((heads - q_heads) * HEAD_DIM // 8 // _THREADS):
                    c = q_chunks + tidx + _THREADS * i
                    st_shared_v4(
                        q_addr + (c // 64) * _KEY_ROW + (c % 64) * 16,
                        Int32(0),
                        Int32(0),
                        Int32(0),
                        Int32(0),
                    )
            oacc0 = oacc1 = None
            if const_expr(not self.keys_as_m):
                oacc0 = cute.make_rmem_tensor(
                    cute.make_layout((o_tiles, 4), stride=(4, 1)), Float32
                )
                oacc1 = cute.make_rmem_tensor(
                    cute.make_layout((o_tiles, 4), stride=(4, 1)), Float32
                )
                oacc0.fill(0.0)
                oacc1.fill(0.0)

            # ---- before the dependent wait: inputs final before the preceding launch ----
            # The SWA slots are final whenever the main rows are promised before the query, or the SWA
            # rows themselves are (``pre_swa``).
            swa_first: cutlass.Constexpr = self.inputs_ready or self.main_prewait or self.pre_swa
            if const_expr(self.inputs_ready):
                for i in cutlass.range_constexpr(q_chunks // _THREADS):
                    c = tidx + _THREADS * i
                    cp_async16(
                        q_addr + (c // 64) * _KEY_ROW + (c % 64) * 16, q_base + Int64(16 * c)
                    )
            if tidx < keys:
                sKind[tidx] = Int32(0)
                sSlot[tidx] = Int64(-1)
                self._resolve(
                    tidx,
                    rank,
                    row,
                    swa_index,
                    main_index,
                    table,
                    requests,
                    visible,
                    swa_index_stride,
                    main_index_stride,
                    table_rows,
                    table_cols,
                    table_stride,
                    page_size,
                    max_positions,
                    swa_capacity,
                    main_capacity,
                    swa_first,
                    self.main_ready,
                    sSlot,
                    sKind,
                    slots_out,
                )
            if const_expr(late_rope and rope_early):
                if tidx < 64:
                    rope_v = ld_global_f32(
                        Int64(q_cos_sin.toint()) + Int64(rope_pos) * (64 * 4) + Int64(4 * tidx)
                    )
            # main_prewait: the main rows are loaded before the dependent wait and decoded after it.
            main_loads: cutlass.Constexpr = self.main_prewait and not self.rows_in
            m_rows: cutlass.Constexpr = ceil_div(main_keys, 8) if main_loads else 1
            m_data = cute.make_rmem_tensor(cute.make_layout((m_rows, 4), stride=(4, 1)), Int32)
            m_scale = cute.make_rmem_tensor(cute.make_layout((m_rows,)), Int32)
            m_kinds = cute.make_rmem_tensor(cute.make_layout((m_rows,)), Int32)
            if const_expr(main_loads):
                cute.arch.sync_threads()
                self._load_rows(
                    warp,
                    lane,
                    swa,
                    main,
                    swa_stride,
                    main_stride,
                    sSlot,
                    sKind,
                    0,
                    main_keys,
                    6,
                    m_data,
                    m_scale,
                    m_kinds,
                )
            if const_expr(self.pre_main):
                cute.arch.sync_threads()
                self._decode_rows(
                    warp,
                    lane,
                    k_addr,
                    swa,
                    main,
                    swa_stride,
                    main_stride,
                    sSlot,
                    sKind,
                    0,
                    main_keys,
                    6,
                )
                if const_expr(self.fp8_mma and lay["early_main_rows"] > main_keys):
                    # Early MAIN PV reads full 32-row FP8 tiles before SWA rows are written;
                    # zero the tail rows [main_keys, pad_up(main_keys, 32)) so no V lane is
                    # uninitialized (SWA decode later overwrites any rows overlapping SWA).
                    pad_chunks: cutlass.Constexpr = (lay["early_main_rows"] - main_keys) * 32
                    for i in cutlass.range_constexpr(ceil_div(pad_chunks, _THREADS)):
                        c = tidx + _THREADS * i
                        if c < pad_chunks:
                            st_shared_v4(
                                k_addr + (main_keys + c // 32) * _KEY_ROW_FP8 + (c % 32) * 16,
                                Int32(0),
                                Int32(0),
                                Int32(0),
                                Int32(0),
                            )
                if const_expr(self.late_coefs):
                    self._store_coefs(tidx, sSink, sRope, sink_v, rope_v)
                cp_async_wait_all()
                cute.arch.sync_threads()
                if const_expr(self.q_rope or self.fp8_mma):
                    self._prepare_query(tidx, q_addr, q8_addr, sRope)
                    cute.arch.sync_threads()
                self._part(
                    tidx,
                    warp,
                    lane,
                    q_mma_addr,
                    k_addr,
                    sp_addr,
                    p_addr,
                    sKind,
                    sML,
                    oacc0,
                    scale_log2,
                    0,
                    main_keys,
                    0,
                )

            if const_expr(self.pre_swa):
                # The (final) SWA rows decode before the wait.
                cute.arch.sync_threads()
                self._decode_rows(
                    warp,
                    lane,
                    k_addr,
                    swa,
                    main,
                    swa_stride,
                    main_stride,
                    sSlot,
                    sKind,
                    main_keys,
                    swa_keys,
                    5,
                )
            if const_expr(self.use_pdl):
                griddepcontrol_wait()
            if const_expr(self.main_prewait or self.trigger_wait):
                # Started under its producers: the next projection launches once they completed.
                griddepcontrol_launch_dependents()

            # ---- after it: this layer's cache rows (and anything not promised ready) ----
            if const_expr(not self.inputs_ready):
                for i in cutlass.range_constexpr(q_chunks // _THREADS):
                    c = tidx + _THREADS * i
                    cp_async16(
                        q_addr + (c // 64) * _KEY_ROW + (c % 64) * 16, q_base + Int64(16 * c)
                    )
            if const_expr((not swa_first) or (not self.main_ready)):
                if tidx < keys:
                    self._resolve(
                        tidx,
                        rank,
                        row,
                        swa_index,
                        main_index,
                        table,
                        requests,
                        visible,
                        swa_index_stride,
                        main_index_stride,
                        table_rows,
                        table_cols,
                        table_stride,
                        page_size,
                        max_positions,
                        swa_capacity,
                        main_capacity,
                        not swa_first,
                        not self.main_ready,
                        sSlot,
                        sKind,
                        slots_out,
                    )
            if const_expr(late_rope and not rope_early):
                if tidx < 64:
                    rope_v = ld_global_f32(
                        Int64(q_cos_sin.toint()) + Int64(rope_pos) * (64 * 4) + Int64(4 * tidx)
                    )
            cute.arch.sync_threads()
            if const_expr(self.rows_in):
                self._decode_rows(
                    warp,
                    lane,
                    k_addr,
                    swa,
                    main,
                    swa_stride,
                    main_stride,
                    sSlot,
                    sKind,
                    main_keys,
                    swa_keys,
                    5,
                )
            elif const_expr(self.main_prewait):
                # This layer's SWA rows go out first; the main rows decode while they are in flight.
                s_rows: cutlass.Constexpr = ceil_div(swa_keys, 8)
                s_data = cute.make_rmem_tensor(cute.make_layout((s_rows, 4), stride=(4, 1)), Int32)
                s_scale = cute.make_rmem_tensor(cute.make_layout((s_rows,)), Int32)
                s_kinds = cute.make_rmem_tensor(cute.make_layout((s_rows,)), Int32)
                self._load_rows(
                    warp,
                    lane,
                    swa,
                    main,
                    swa_stride,
                    main_stride,
                    sSlot,
                    sKind,
                    main_keys,
                    swa_keys,
                    5,
                    s_data,
                    s_scale,
                    s_kinds,
                )
                self._store_rows(warp, lane, k_addr, 0, main_keys, 6, m_data, m_scale, m_kinds)
                self._store_rows(
                    warp, lane, k_addr, main_keys, swa_keys, 5, s_data, s_scale, s_kinds
                )
            elif const_expr(self.pre_main):
                self._decode_rows(
                    warp,
                    lane,
                    k_addr,
                    swa,
                    main,
                    swa_stride,
                    main_stride,
                    sSlot,
                    sKind,
                    main_keys,
                    swa_keys,
                    5,
                )
            elif const_expr(self.pre_swa):
                # The SWA rows decoded before the wait: the main rows (and empty ones) here.
                if const_expr(main_keys > 0):
                    self._decode_rows(
                        warp,
                        lane,
                        k_addr,
                        swa,
                        main,
                        swa_stride,
                        main_stride,
                        sSlot,
                        sKind,
                        0,
                        main_keys,
                        6,
                    )
            else:
                self._decode_rows(
                    warp,
                    lane,
                    k_addr,
                    swa,
                    main,
                    swa_stride,
                    main_stride,
                    sSlot,
                    sKind,
                    0,
                    keys,
                    7,
                )
            if const_expr(self.fp8_mma and lay["k_rows"] > keys):
                pad_chunks: cutlass.Constexpr = (lay["k_rows"] - keys) * 32
                for i in cutlass.range_constexpr(ceil_div(pad_chunks, _THREADS)):
                    c = tidx + _THREADS * i
                    if c < pad_chunks:
                        st_shared_v4(
                            k_addr + (keys + c // 32) * _KEY_ROW_FP8 + (c % 32) * 16,
                            Int32(0),
                            Int32(0),
                            Int32(0),
                            Int32(0),
                        )
            if const_expr(self.late_coefs and not self.pre_main):
                self._store_coefs(tidx, sSink, sRope, sink_v, rope_v)
            if const_expr(self.rows_out):
                # The main rows leave through the async proxy (one bulk copy, behind this sync).
                fence_proxy_async_shared()
            cp_async_wait_all()
            if const_expr(self.rows_in and not (self.q_rope or self.fp8_mma)):
                mbar_wait0(mbar_addr + 16)
            cute.arch.sync_threads()
            if const_expr(self.rows_out):
                if tidx == 0:
                    bulk_store_global(image_src, k_addr, cta_image_bytes)
            if const_expr((self.q_rope or self.fp8_mma) and not self.pre_main):
                self._prepare_query(tidx, q_addr, q8_addr, sRope)
                if const_expr(self.rows_in):
                    mbar_wait0(mbar_addr + 16)
                cute.arch.sync_threads()
            if const_expr(self.keys_as_m):
                self._keys_as_m_attention(
                    tidx,
                    warp,
                    lane,
                    rank,
                    row,
                    k_addr,
                    q_addr,
                    q_mma_addr,
                    base,
                    sKind,
                    sSink,
                    sRope,
                    out,
                    scale_log2,
                )
                if const_expr(self.rows_out):
                    if tidx == 0:
                        bulk_wait_read()
            else:
                if const_expr((not self.pre_main) and main_keys > 0):
                    self._part(
                        tidx,
                        warp,
                        lane,
                        q_mma_addr,
                        k_addr,
                        sp_addr,
                        p_addr,
                        sKind,
                        sML,
                        oacc0,
                        scale_log2,
                        0,
                        main_keys,
                        0,
                    )
                if const_expr(swa_keys > 0):
                    self._part(
                        tidx,
                        warp,
                        lane,
                        q_mma_addr,
                        k_addr,
                        sp_addr,
                        p_addr,
                        sKind,
                        sML,
                        oacc1,
                        scale_log2,
                        main_keys,
                        swa_keys,
                        1,
                    )
                cute.arch.sync_threads()

                # ---- merge the parts, then send this CTA's partial to the channel owners ----
                ht = warp % head_tiles
                ds = warp // head_tiles
                # This CTA's block in every destination's receive buffer.
                send_base = recv_addr + rank * block
                # Each thread holds fragment rows ``g`` and ``g + 8`` (padding at 8 query heads).
                halves: cutlass.Constexpr = 1 if q_heads < heads else 2
                for half in cutlass.range_constexpr(halves):
                    h = 16 * ht + g + 8 * half
                    f0 = Float32(0.0)
                    f1 = Float32(0.0)
                    if const_expr(main_keys > 0 and swa_keys > 0):
                        mm0 = sML[2 * h]
                        mm1 = sML[2 * heads + 2 * h]
                        mtop = cute.arch.fmax(mm0, mm1)
                        if mm0 != Float32(NEG_INF):
                            f0 = exp2(mm0 - mtop)
                        if mm1 != Float32(NEG_INF):
                            f1 = exp2(mm1 - mtop)
                    elif const_expr(main_keys > 0):
                        f0 = Float32(1.0)
                    else:
                        f1 = Float32(1.0)
                    for n in cutlass.range_constexpr(o_tiles):
                        d = ds * d_slice + 8 * n + 2 * t
                        v0 = oacc0[n, 2 * half] * f0 + oacc1[n, 2 * half] * f1
                        v1 = oacc0[n, 2 * half + 1] * f0 + oacc1[n, 2 * half + 1] * f1
                        if const_expr(self.bulk):
                            dest, offset = self._channel_owner(h, d)
                            st_shared_f32x2(out_addr + dest * block + offset * 4, v0, v1)
                        elif const_expr(lay["dedicated"]):
                            dest, offset = self._channel_owner(h, d)
                            st_cluster_f32x2(mapa(send_base + offset * 4, dest), v0, v1)
                        else:
                            oacc0[n, 2 * half] = v0
                            oacc0[n, 2 * half + 1] = v1
                # This CTA's (max, sum) per head over both parts, sent with its partial outputs.
                ml_top = Float32(NEG_INF)
                ml_total = Float32(0.0)
                pm0 = Float32(NEG_INF)
                pl0 = Float32(0.0)
                pm1 = Float32(NEG_INF)
                pl1 = Float32(0.0)
                if tidx < q_heads:
                    if const_expr(main_keys > 0):
                        pm0 = sML[2 * tidx]
                        pl0 = sML[2 * tidx + 1]
                    if const_expr(swa_keys > 0):
                        pm1 = sML[2 * heads + 2 * tidx]
                        pl1 = sML[2 * heads + 2 * tidx + 1]
                    ml_top = cute.arch.fmax(pm0, pm1)
                    if pm0 != Float32(NEG_INF):
                        ml_total = ml_total + pl0 * exp2(pm0 - ml_top)
                    if pm1 != Float32(NEG_INF):
                        ml_total = ml_total + pl1 * exp2(pm1 - ml_top)
                    if const_expr(self.bulk):
                        for dest in cutlass.range_constexpr(cluster):
                            st_shared_f32x2(
                                out_addr + dest * block + ml_off + tidx * 8, ml_top, ml_total
                            )
                    elif const_expr(lay["dedicated"]):
                        for dest in cutlass.range_constexpr(cluster):
                            st_cluster_f32x2(
                                mapa(send_base + ml_off + tidx * 8, dest), ml_top, ml_total
                            )
                if const_expr(not lay["dedicated"]):
                    # The receive buffer reuses the key rows: every CTA must be done with them.
                    cute.arch.cluster_arrive()
                    cute.arch.cluster_wait()
                    for half in cutlass.range_constexpr(halves):
                        h = 16 * ht + g + 8 * half
                        for n in cutlass.range_constexpr(o_tiles):
                            d = ds * d_slice + 8 * n + 2 * t
                            dest, offset = self._channel_owner(h, d)
                            st_cluster_f32x2(
                                mapa(send_base + offset * 4, dest),
                                oacc0[n, 2 * half],
                                oacc0[n, 2 * half + 1],
                            )
                    if tidx < q_heads:
                        for dest in cutlass.range_constexpr(cluster):
                            st_cluster_f32x2(
                                mapa(send_base + ml_off + tidx * 8, dest), ml_top, ml_total
                            )
                if const_expr(self.bulk):
                    # Each destination's block goes as one copy; every source's block is visible
                    # once this CTA's barrier completes its bytes.
                    fence_proxy_async_shared()
                    cute.arch.sync_threads()
                    cute.arch.cluster_wait()
                    if tidx < cluster:
                        bulk_copy_cluster(
                            mapa(recv_addr + rank * block, tidx),
                            out_addr + tidx * block,
                            Int32(block),
                            mapa(mbar_addr, tidx),
                        )
                    mbarrier_wait_parity(mbar_addr, Int32(0))
                    # The copies complete only on their destinations' barriers: no CTA may leave
                    # while a copy still reads its shared memory (the cluster wait at the end).
                    cluster_arrive_relaxed()
                else:
                    # Every source's block (and its arrive's release) is visible after the wait.
                    cute.arch.cluster_arrive()
                    cute.arch.cluster_wait()

                # ---- this CTA's channels of every head: sum the sources with the sink ----
                items: cutlass.Constexpr = q_heads * share // 4
                out_base = Int64(out.toint()) + Int64(row) * Int64(q_heads * HEAD_DIM * 2)
                for i in cutlass.range_constexpr(ceil_div(items, _THREADS)):
                    item = tidx + _THREADS * i
                    if item < items:
                        h = item // (share // 4)
                        dd = 4 * (item % (share // 4))
                        w01, w23 = self._merge4(recv_addr, sSink, h, h * share + dd)
                        if const_expr(self.o_rope):
                            channel = rank * share + dd
                            if channel >= HEAD_DIM - 64:
                                pair = (channel - (HEAD_DIM - 64)) // 2
                                w01 = self._rope_back(sRope, pair, w01)
                                w23 = self._rope_back(sRope, pair + 1, w23)
                        st_global_v2(
                            out_base + Int64((h * HEAD_DIM + rank * share + dd) * 2), w01, w23
                        )
                if const_expr(self.bulk):
                    cute.arch.cluster_wait()

        @cute.jit
        def _store_coefs(self, tidx, sSink, sRope, sink_v, rope_v):
            """The sinks (log2 units) and the query RoPE coefficients into shared memory."""
            if tidx < self.q_heads:
                sSink[tidx] = sink_v * LOG2E
            if const_expr(self.q_rope):
                if tidx < 64:
                    sRope[tidx] = rope_v

        @cute.jit
        def _s_chain(self, acc, slot: cutlass.Constexpr, a_row, b_row, chain):
            """Accumulator chain ``chain`` of a key tile's S^T (k steps ``chain + 4i``, in order)
            into ``acc[slot]``."""
            steps: cutlass.Constexpr = HEAD_DIM // 128 if self.fp8_mma else HEAD_DIM // 64
            for i in cutlass.range_constexpr(steps):
                j = chain + 4 * i
                qa0, qa1, qa2, qa3 = ldmatrix_x4(a_row + 32 * j, False)
                qb0, qb1 = ldmatrix_x2(b_row + 32 * j)
                if const_expr(self.fp8_mma):
                    r0, r1, r2, r3 = mma_e4m3(
                        qa0,
                        qa1,
                        qa2,
                        qa3,
                        qb0,
                        qb1,
                        acc[slot, 0],
                        acc[slot, 1],
                        acc[slot, 2],
                        acc[slot, 3],
                    )
                else:
                    r0, r1, r2, r3 = mma_bf16(
                        qa0,
                        qa1,
                        qa2,
                        qa3,
                        qb0,
                        qb1,
                        acc[slot, 0],
                        acc[slot, 1],
                        acc[slot, 2],
                        acc[slot, 3],
                    )
                acc[slot, 0] = r0
                acc[slot, 1] = r1
                acc[slot, 2] = r2
                acc[slot, 3] = r3

        @cute.jit
        def _rope_back(self, sRope, pair, w):
            """A BF16 channel pair rotated back by its RoPE angle as the small-M O-A GEMM rotates
            its input on load (FP32, one BF16 rounding)."""
            x, y = bf16_halves(w)
            c = sRope[pair]
            s = sRope[32 + pair]
            return bf16_pair(fma_rn(x, c, mul_rn(y, s)), fma_rn(y, c, -mul_rn(x, s)))

        @cute.jit
        def _rope_back_lanes(self, sRope, pair, odd, wa, wb):
            """``_rope_back`` of one channel of two heads (BF16 ``wa``, ``wb``) whose pair partners
            are lane ``^ 4``'s."""
            own = wa | (wb << 16)
            xa, xb = bf16_halves(own)
            pa, pb = bf16_halves(shfl_xor(own, 4))
            c = sRope[pair]
            s = sRope[32 + pair]
            if odd == 1:
                s = -s
            return bf16_bits(fma_rn(xa, c, mul_rn(pa, s))), bf16_bits(fma_rn(xb, c, mul_rn(pb, s)))

        @cute.jit
        def _keys_as_m_attention(
            self,
            tidx,
            warp,
            lane,
            rank,
            row,
            k_addr,
            q_addr,
            q_mma_addr,
            base,
            sKind,
            sSink,
            sRope,
            out,
            scale_log2,
        ):
            """Keys-as-M attention of the 8 query heads over this CTA's key rows, then the merge."""
            kt: cutlass.Constexpr = self.keys // 16
            cluster: cutlass.Constexpr = self.cluster
            fac_stride: cutlass.Constexpr = cluster + 1
            ch_per_cta: cutlass.Constexpr = HEAD_DIM // cluster
            lay = self.layout
            key_row: cutlass.Constexpr = lay["key_row"]
            k_rows: cutlass.Constexpr = lay["k_rows"]
            prow: cutlass.Constexpr = lay["prow"]
            block: cutlass.Constexpr = lay["block"]
            ml_off: cutlass.Constexpr = lay["ml_off"]
            p_addr = base + lay["p"]
            red_max = base + lay["red"]
            red_sum = red_max + 8 * 8 * 4
            recv_addr = base + lay["recv"]
            g = lane // 4
            t = lane % 4
            key_lo = 16 * warp + g
            key_hi = key_lo + 8
            # ---- S^T for this warp's 16 key rows (four accumulator chains) ----
            v0 = Float32(NEG_INF)
            v1 = Float32(NEG_INF)
            v2 = Float32(NEG_INF)
            v3 = Float32(NEG_INF)
            acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), Float32)
            acc.fill(0.0)
            a_lane = (lane % 16) * key_row + 16 * (lane // 16)
            b_row = q_mma_addr + (lane % 8) * key_row + 16 * ((lane // 8) % 2)
            if const_expr(kt <= 2):
                # Few tiles: chain c > 0 of tile t (v = 3t + c - 1) runs on warp (kt + v) % 8 and
                # passes its partial through the query rows once every MMA has read them.
                if warp < kt:
                    self._s_chain(acc, 0, k_addr + 16 * warp * key_row + a_lane, b_row, 0)
                v = (warp + 8 - kt) % 8
                if v < 3 * kt:
                    self._s_chain(
                        acc, 1, k_addr + 16 * (v // 3) * key_row + a_lane, b_row, 1 + v % 3
                    )
                cute.arch.sync_threads()
                if v < 3 * kt:
                    st_shared_f32x4(
                        q_addr + v * 512 + lane * 16, acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3]
                    )
                cute.arch.sync_threads()
                if warp < kt:
                    for c in cutlass.range_constexpr(1, 4):
                        p0, p1, p2, p3 = ld_shared_f32x4(
                            q_addr + (3 * warp + c - 1) * 512 + lane * 16
                        )
                        acc[c, 0] = p0
                        acc[c, 1] = p1
                        acc[c, 2] = p2
                        acc[c, 3] = p3
            elif warp < kt:
                a_row = k_addr + 16 * warp * key_row + a_lane
                k_steps: cutlass.Constexpr = HEAD_DIM // 32 if self.fp8_mma else HEAD_DIM // 16
                for j in cutlass.range_constexpr(k_steps):
                    qa0, qa1, qa2, qa3 = ldmatrix_x4(a_row + 32 * j, False)
                    qb0, qb1 = ldmatrix_x2(b_row + 32 * j)
                    c = j % 4
                    if const_expr(self.fp8_mma):
                        r0, r1, r2, r3 = mma_e4m3(
                            qa0,
                            qa1,
                            qa2,
                            qa3,
                            qb0,
                            qb1,
                            acc[c, 0],
                            acc[c, 1],
                            acc[c, 2],
                            acc[c, 3],
                        )
                    else:
                        r0, r1, r2, r3 = mma_bf16(
                            qa0,
                            qa1,
                            qa2,
                            qa3,
                            qb0,
                            qb1,
                            acc[c, 0],
                            acc[c, 1],
                            acc[c, 2],
                            acc[c, 3],
                        )
                    acc[c, 0] = r0
                    acc[c, 1] = r1
                    acc[c, 2] = r2
                    acc[c, 3] = r3
            if warp < kt:
                v0 = ((acc[0, 0] + acc[1, 0]) + (acc[2, 0] + acc[3, 0])) * scale_log2
                v1 = ((acc[0, 1] + acc[1, 1]) + (acc[2, 1] + acc[3, 1])) * scale_log2
                v2 = ((acc[0, 2] + acc[1, 2]) + (acc[2, 2] + acc[3, 2])) * scale_log2
                v3 = ((acc[0, 3] + acc[1, 3]) + (acc[2, 3] + acc[3, 3])) * scale_log2
                if sKind[key_lo] == 0:
                    v0 = Float32(NEG_INF)
                    v1 = Float32(NEG_INF)
                if sKind[key_hi] == 0:
                    v2 = Float32(NEG_INF)
                    v3 = Float32(NEG_INF)
                wm_a = cute.arch.fmax(v0, v2)
                wm_b = cute.arch.fmax(v1, v3)
                for mask in (4, 8, 16):
                    wm_a = shfl_max(wm_a, mask)
                    wm_b = shfl_max(wm_b, mask)
                if g == 0:
                    st_shared_f32(red_max + (warp * 8 + 2 * t) * 4, wm_a)
                    st_shared_f32(red_max + (warp * 8 + 2 * t + 1) * 4, wm_b)
            cute.arch.sync_threads()
            # ---- numerators against the CTA's maximum per head ----
            if warp < kt:
                cm_a = Float32(NEG_INF)
                cm_b = Float32(NEG_INF)
                for w in cutlass.range_constexpr(kt):
                    cm_a = cute.arch.fmax(cm_a, ld_shared_f32(red_max + (w * 8 + 2 * t) * 4))
                    cm_b = cute.arch.fmax(cm_b, ld_shared_f32(red_max + (w * 8 + 2 * t + 1) * 4))
                if cm_a == Float32(NEG_INF):
                    cm_a = Float32(0.0)
                if cm_b == Float32(NEG_INF):
                    cm_b = Float32(0.0)
                p0 = exp2(v0 - cm_a)
                p1 = exp2(v1 - cm_b)
                p2 = exp2(v2 - cm_a)
                p3 = exp2(v3 - cm_b)
                if const_expr(self.fp8_mma):
                    st_shared_b8(p_addr + (2 * t) * prow + key_lo, e4m3_byte(p0 * Float32(256.0)))
                    st_shared_b8(
                        p_addr + (2 * t + 1) * prow + key_lo, e4m3_byte(p1 * Float32(256.0))
                    )
                    st_shared_b8(p_addr + (2 * t) * prow + key_hi, e4m3_byte(p2 * Float32(256.0)))
                    st_shared_b8(
                        p_addr + (2 * t + 1) * prow + key_hi, e4m3_byte(p3 * Float32(256.0))
                    )
                else:
                    st_shared_b16(p_addr + (2 * t) * prow + 2 * key_lo, bf16_bits(p0))
                    st_shared_b16(p_addr + (2 * t + 1) * prow + 2 * key_lo, bf16_bits(p1))
                    st_shared_b16(p_addr + (2 * t) * prow + 2 * key_hi, bf16_bits(p2))
                    st_shared_b16(p_addr + (2 * t + 1) * prow + 2 * key_hi, bf16_bits(p3))
                ps_a = p0 + p2
                ps_b = p1 + p3
                for mask in (4, 8, 16):
                    ps_a = shfl_sum(ps_a, mask)
                    ps_b = shfl_sum(ps_b, mask)
                if g == 0:
                    st_shared_f32(red_sum + (warp * 8 + 2 * t) * 4, ps_a)
                    st_shared_f32(red_sum + (warp * 8 + 2 * t + 1) * 4, ps_b)
            if const_expr(self.fp8_mma and k_rows > self.keys):
                pad_cols: cutlass.Constexpr = k_rows - self.keys
                if tidx < 8 * pad_cols:
                    st_shared_b8(
                        p_addr + (tidx // pad_cols) * prow + self.keys + tidx % pad_cols, Int32(0)
                    )
            cute.arch.sync_threads()
            # Every CTA's mbarrier is initialized (cluster barrier phase 1): this CTA's (max, sum) per
            # head and then its partial outputs go out as soon as each is final.
            mbar = base + lay["mbar"]
            send = recv_addr + rank * block
            cluster_wait_aligned()
            if tidx < 8:
                hm = Float32(NEG_INF)
                hl = Float32(0.0)
                for w in cutlass.range_constexpr(kt):
                    hm = cute.arch.fmax(hm, ld_shared_f32(red_max + (w * 8 + tidx) * 4))
                    hl = hl + ld_shared_f32(red_sum + (w * 8 + tidx) * 4)
                for dest in cutlass.range_constexpr(cluster):
                    st_async_f32x2(
                        mapa(send + ml_off + tidx * 8, dest), mapa(mbar + 8, dest), hm, hl
                    )
            # ---- O^T for channels 64w .. 64w + 63 over every key row, to their owners ----
            oc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), Float32)
            oc.fill(0.0)
            kt_pv: cutlass.Constexpr = k_rows // 32 if self.fp8_mma else kt
            pb = cute.make_rmem_tensor(cute.make_layout((kt_pv, 2), stride=(2, 1)), Int32)
            pb_row = p_addr + (lane % 8) * prow + 16 * ((lane // 8) % 2)
            for ks in cutlass.range_constexpr(kt_pv):
                pb0, pb1 = ldmatrix_x2(pb_row + 32 * ks)
                pb[ks, 0] = pb0
                pb[ks, 1] = pb1
            # In two halves of 32 channels: the first half's bytes travel under the second's MMAs.
            if const_expr(self.fp8_mma):
                v_row = k_addr + lane * _KEY_ROW_FP8
                for half in cutlass.range_constexpr(2):
                    for ks in cutlass.range_constexpr(kt_pv):
                        for i in cutlass.range_constexpr(2 * half, 2 * half + 2):
                            pa0, pa1, pa2, pa3 = ldmatrix_m16n16_x2_trans_b8(
                                v_row + (32 * ks) * _KEY_ROW_FP8 + 64 * warp + 16 * i
                            )
                            c0, c1, c2, c3 = mma_e4m3(
                                pa0,
                                pa1,
                                pa2,
                                pa3,
                                pb[ks, 0],
                                pb[ks, 1],
                                oc[i, 0],
                                oc[i, 1],
                                oc[i, 2],
                                oc[i, 3],
                            )
                            oc[i, 0] = c0
                            oc[i, 1] = c1
                            oc[i, 2] = c2
                            oc[i, 3] = c3
                    for i in cutlass.range_constexpr(2 * half, 2 * half + 2):
                        st_async_f32x4(
                            mapa(send + (i * 32 + lane) * 16, warp),
                            mapa(mbar, warp),
                            oc[i, 0],
                            oc[i, 1],
                            oc[i, 2],
                            oc[i, 3],
                        )
            else:
                v_row = k_addr + (lane % 8 + 8 * (lane // 16)) * _KEY_ROW + 16 * ((lane // 8) % 2)
                for half in cutlass.range_constexpr(2):
                    for ks in cutlass.range_constexpr(kt_pv):
                        for i in cutlass.range_constexpr(2 * half, 2 * half + 2):
                            pa0, pa1, pa2, pa3 = ldmatrix_x4(
                                v_row + (16 * ks) * _KEY_ROW + 2 * (64 * warp + 16 * i), True
                            )
                            c0, c1, c2, c3 = mma_bf16(
                                pa0,
                                pa1,
                                pa2,
                                pa3,
                                pb[ks, 0],
                                pb[ks, 1],
                                oc[i, 0],
                                oc[i, 1],
                                oc[i, 2],
                                oc[i, 3],
                            )
                            oc[i, 0] = c0
                            oc[i, 1] = c1
                            oc[i, 2] = c2
                            oc[i, 3] = c3
                    owner = warp
                    first = 0
                    if const_expr(cluster == 16):
                        # A CTA owns 32 channels: each half of this warp's 64 has its own owner.
                        owner = 2 * warp + half
                        first = 2 * half
                    for i in cutlass.range_constexpr(2 * half, 2 * half + 2):
                        st_async_f32x4(
                            mapa(send + ((i - first) * 32 + lane) * 16, owner),
                            mapa(mbar, owner),
                            oc[i, 0],
                            oc[i, 1],
                            oc[i, 2],
                            oc[i, 3],
                        )
            # Phase 2 (waited at the end): no CTA exits while another may still store into it.
            cluster_arrive_relaxed()
            # ---- per head: the sources' weights against the cluster maximum (with the sink) ----
            mbar_wait0(mbar + 8)
            fac = base + lay["fac"]
            if const_expr(cluster == 8):
                if tidx < 64:
                    # A head's 8 sources are one lane octet.
                    fh = tidx // 8
                    fs_src = tidx % 8
                    sink_h = sSink[fh]
                    rm, rl = ld_shared_f32x2(recv_addr + fs_src * block + ml_off + fh * 8)
                    top = cute.arch.fmax(sink_h, rm)
                    for mask in (1, 2, 4):
                        top = shfl_max(top, mask)
                    fs = Float32(0.0)
                    if rm != Float32(NEG_INF):
                        fs = exp2(rm - top)
                    st_shared_f32(fac + (fh * fac_stride + fs_src) * 4, fs)
                    part = fs * rl
                    den = exp2(sink_h - top)
                    for k in cutlass.range_constexpr(8):
                        den = den + shfl_idx8(part, k)
                    if fs_src == 0:
                        st_shared_f32(
                            fac + (fh * fac_stride + cluster) * 4, Float32(self.out_scale) / den
                        )
            else:
                if tidx < 128:
                    # A head's 16 sources are one half-warp, their weighted sums added as a tree.
                    fh = tidx // 16
                    fs_src = tidx % 16
                    sink_h = sSink[fh]
                    rm, rl = ld_shared_f32x2(recv_addr + fs_src * block + ml_off + fh * 8)
                    top = cute.arch.fmax(sink_h, rm)
                    for mask in (1, 2, 4, 8):
                        top = shfl_max(top, mask)
                    fs = Float32(0.0)
                    if rm != Float32(NEG_INF):
                        fs = exp2(rm - top)
                    st_shared_f32(fac + (fh * fac_stride + fs_src) * 4, fs)
                    part = fs * rl
                    for mask in (1, 2, 4, 8):
                        part = shfl_sum(part, mask)
                    if fs_src == 0:
                        den = exp2(sink_h - top) + part
                        st_shared_f32(
                            fac + (fh * fac_stride + cluster) * 4, Float32(self.out_scale) / den
                        )
            cute.arch.sync_threads()
            mbar_wait0(mbar)
            # ---- this CTA's channels of every head, a warp per 16 of them ----
            if tidx < 2 * ch_per_cta:
                ti = tidx // 32
                ln = tidx % 32
                gg = ln // 4
                tt = ln % 4
                ha = 2 * tt
                hb = ha + 1
                x0 = Float32(0.0)
                x1 = Float32(0.0)
                x2 = Float32(0.0)
                x3 = Float32(0.0)
                for src in cutlass.range_constexpr(cluster):
                    fa = ld_shared_f32(fac + (ha * fac_stride + src) * 4)
                    fb = ld_shared_f32(fac + (hb * fac_stride + src) * 4)
                    y0, y1, y2, y3 = ld_shared_f32x4(recv_addr + src * block + (ti * 32 + ln) * 16)
                    x0 = x0 + fa * y0
                    x1 = x1 + fb * y1
                    x2 = x2 + fa * y2
                    x3 = x3 + fb * y3
                inv_a = ld_shared_f32(fac + (ha * fac_stride + cluster) * 4)
                inv_b = ld_shared_f32(fac + (hb * fac_stride + cluster) * 4)
                ch = ch_per_cta * rank + 16 * ti + gg
                w0 = bf16_bits(x0 * inv_a)
                w1 = bf16_bits(x1 * inv_b)
                w2 = bf16_bits(x2 * inv_a)
                w3 = bf16_bits(x3 * inv_b)
                if const_expr(self.o_rope and cluster == 8):
                    # The last CTA's channels 448 .. 511 are the RoPE ones.
                    if rank == 7:
                        pair = 8 * ti + gg // 2
                        w0, w1 = self._rope_back_lanes(sRope, pair, gg % 2, w0, w1)
                        w2, w3 = self._rope_back_lanes(sRope, pair + 4, gg % 2, w2, w3)
                elif const_expr(self.o_rope):
                    # The last two CTAs' channels 448 .. 479 and 480 .. 511 are the RoPE ones.
                    if rank >= 14:
                        pair = (rank - 14) * 16 + 8 * ti + gg // 2
                        w0, w1 = self._rope_back_lanes(sRope, pair, gg % 2, w0, w1)
                        w2, w3 = self._rope_back_lanes(sRope, pair + 4, gg % 2, w2, w3)
                out_row = Int64(out.toint()) + Int64(row) * Int64(8 * HEAD_DIM * 2)
                st_global_b16(out_row + Int64((ha * HEAD_DIM + ch) * 2), w0)
                st_global_b16(out_row + Int64((hb * HEAD_DIM + ch) * 2), w1)
                st_global_b16(out_row + Int64((ha * HEAD_DIM + ch + 8) * 2), w2)
                st_global_b16(out_row + Int64((hb * HEAD_DIM + ch + 8) * 2), w3)
            cluster_wait_aligned()

        @cute.jit
        def _channel_owner(self, h, d):
            """(CTA, offset in its receive block) of channel ``d`` of head ``h``: a CTA owns
            ``512 / cluster`` channels of every head."""
            share: cutlass.Constexpr = HEAD_DIM // self.cluster
            return d // share, h * share + d % share

        @cute.jit
        def _merge4(self, recv_addr, sSink, h, offset):
            """Four consecutive channels of head ``h`` (at ``offset`` of every source's receive
            block) merged over the cluster with the sink: BF16 pairs."""
            cluster: cutlass.Constexpr = self.cluster
            block: cutlass.Constexpr = self.layout["block"]
            ml_off: cutlass.Constexpr = self.layout["ml_off"]
            sink_log2 = sSink[h]
            rtop = sink_log2
            for src in cutlass.range_constexpr(cluster):
                ms, _ = ld_shared_f32x2(recv_addr + src * block + ml_off + h * 8)
                rtop = cute.arch.fmax(rtop, ms)
            denom = exp2(sink_log2 - rtop)
            v0 = Float32(0.0)
            v1 = Float32(0.0)
            v2 = Float32(0.0)
            v3 = Float32(0.0)
            for src in cutlass.range_constexpr(cluster):
                ms, ls = ld_shared_f32x2(recv_addr + src * block + ml_off + h * 8)
                f = Float32(0.0)
                if ms != Float32(NEG_INF):
                    f = exp2(ms - rtop)
                denom = denom + f * ls
                x0, x1, x2, x3 = ld_shared_f32x4(recv_addr + src * block + offset * 4)
                v0 = v0 + f * x0
                v1 = v1 + f * x1
                v2 = v2 + f * x2
                v3 = v3 + f * x3
            inv = Float32(self.out_scale) / denom
            return bf16_pair(v0 * inv, v1 * inv), bf16_pair(v2 * inv, v3 * inv)

        @cute.jit
        def _prepare_query(self, tidx, q_addr, q8_addr, sRope):
            """The query's RoPE (``q_rope``) and E4M3 packing into ``q8_addr`` (``fp8_mma``).
            With ``fp8_mma``, ``_rope_query`` writes the rotated channels' E4M3 bytes directly to
            ``q8_addr`` while the plain channels pack from ``q_addr`` to ``q8_addr``, so one
            barrier after this call orders both."""
            if const_expr(self.q_rope):
                self._rope_query(tidx, q_addr, q8_addr, sRope)
            if const_expr(self.fp8_mma):
                # Chunks of 16 channels (32 B BF16 -> 16 B E4M3), 32 per head.
                q_rows: cutlass.Constexpr = 8 if self.keys_as_m else self.heads
                plain_chunks: cutlass.Constexpr = 28 if self.q_rope else 32
                scaled: cutlass.Constexpr = self.q_scale_exponent != 0
                for i in cutlass.range_constexpr(ceil_div(q_rows * 32, _THREADS)):
                    c = tidx + _THREADS * i
                    if c < q_rows * 32:
                        h = c // 32
                        ch = c % 32
                        if ch < plain_chunks or h >= self.q_heads:
                            src = q_addr + h * _KEY_ROW + ch * 32
                            dst = q8_addr + h * _KEY_ROW_FP8 + ch * 16
                            a0, a1, a2, a3 = ld_shared_v4(src)
                            b0, b1, b2, b3 = ld_shared_v4(src + 16)
                            o0 = bf16x4_to_e4m3x4(a0, a1, self.q_inv_scale_bf16x2, scaled)
                            o1 = bf16x4_to_e4m3x4(a2, a3, self.q_inv_scale_bf16x2, scaled)
                            o2 = bf16x4_to_e4m3x4(b0, b1, self.q_inv_scale_bf16x2, scaled)
                            o3 = bf16x4_to_e4m3x4(b2, b3, self.q_inv_scale_bf16x2, scaled)
                            st_shared_v4(dst, o0, o1, o2, o3)

        @cute.jit
        def _rope_query(self, tidx, q_addr, q8_addr, sRope):
            """The query's interleaved RoPE on its last 64 channels, in shared memory, as
            mla_rope_inplace computes it (FP32, one BF16 rounding), packed into ``q8_addr`` when
            ``fp8_mma`` is set."""
            rope_n: cutlass.Constexpr = ceil_div(self.q_heads * 32, _THREADS)
            for i in cutlass.range_constexpr(rope_n):
                pair = tidx + _THREADS * i
                h = pair // 32
                p = pair % 32
                addr = q_addr + h * _KEY_ROW + (HEAD_DIM - 64 + 2 * p) * 2
                a, b = bf16_halves(ld_shared_b32(addr))
                c = sRope[p]
                sn = sRope[32 + p]
                # mla_rope_inplace's contraction (verified bitwise on 51M values).
                x = fma_rn(c, a, -mul_rn(sn, b))
                y = fma_rn(sn, a, mul_rn(c, b))
                word = bf16_pair(x, y)
                if const_expr(self.fp8_mma):
                    q8_pair = bf16x2_to_e4m3x2(
                        word, self.q_inv_scale_bf16x2, self.q_scale_exponent != 0
                    )
                    st_shared_b16(q8_addr + h * _KEY_ROW_FP8 + HEAD_DIM - 64 + 2 * p, q8_pair)
                else:
                    st_shared_b32(addr, word)

    return DirectSparseDecode


_COMPILED: dict = {}


def _allow_non_portable_cluster(compiled) -> None:
    """Let every kernel of a compiled launch take clusters of more than 8 CTAs on the current device."""
    import cuda.bindings.driver as cuda

    err, device = cuda.cuCtxGetDevice()
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuCtxGetDevice failed: {err}")
    library = cuda.CUlibrary(int(compiled.library))
    for name in compiled.kernel_info:
        err, kernel = cuda.cuLibraryGetKernel(library, name.encode())
        if err == cuda.CUresult.CUDA_SUCCESS:
            (err,) = cuda.cuKernelSetAttribute(
                cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
                1,
                kernel,
                device,
            )
        if err != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"allowing a non-portable cluster size on {name} failed: {err}")


def _pointer(tensor: torch.Tensor | None, dtype, align: int):
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr

    address = 0 if tensor is None else tensor.data_ptr()
    while align > 1 and address % align:
        align //= 2
    return make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=align)


def direct_sparse_decode(
    q: torch.Tensor,
    swa_pool: torch.Tensor,
    swa_indices: torch.Tensor,
    main_pool: torch.Tensor | None,
    main_indices: torch.Tensor | None,
    sink: torch.Tensor,
    scale: float,
    *,
    main_mapping=None,
    output: torch.Tensor | None = None,
    inputs_ready: bool = False,
    main_ready: bool = False,
    query_rope=None,
    output_rope: bool = False,
    slots_out: torch.Tensor | None = None,
    plain_edge: bool = False,
    bulk_exchange: bool = True,
    rows_out: torch.Tensor | None = None,
    rows_in: torch.Tensor | None = None,
    saturate: bool = False,
    out_mxfp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    swa_ready: bool = False,
    smem_carveout: int | None = None,
    cluster16: bool = False,
    paired_rows: bool = False,
) -> torch.Tensor:
    """Sparse attention of ``q [T, H, 512]`` (BF16) over its selected packed cache rows.

    ``swa_pool [*, 528]`` (scaled) or ``[*, 512]`` (unit-scale E4M3) / ``main_pool [*, 288]`` are
    uint8 rows (unit column stride, any row stride); ``swa_indices [T, Ws]`` are SWA slots and
    ``main_indices [T, Wm]`` main slots, or logical positions mapped in-kernel when
    ``main_mapping = (page_table, page_size,
    max_positions, requests, visible)`` is given (CSA2's owner page-table rules). ``sink [H]``
    FP32 logits, ``scale`` the softmax scale. Returns BF16 ``[T, H, 512]`` (``output`` if given),
    or E4M3 ``[1, T, 4096]`` (``out_mxfp8[0]``) when ``out_mxfp8`` is provided.
    ``inputs_ready`` means the query and SWA slots were final before the preceding launch started.
    ``swa_ready``: the SWA slots and rows were final when this launch started; keys-as-M decodes them before its wait
    (SM107 with ``inputs_ready``; SM103 six mapped rows over 512 main keys with ``slots_out``, query after the wait).
    ``main_ready`` means the main selections, their mapping metadata and the main KV rows are final
    when this launch starts (the preceding launch releases it only after its own dependency wait);
    on SM100/SM103 (and SM107's keys-as-M) it also promises the SWA slots, which the launch then
    resolves before its wait.
    ``plain_edge``: plain (not programmatic) edges from the producers; dependents still start early.

    ``query_rope = (positions, cos_sin)``: ``q`` is the projected query before its interleaved RoPE
    (int32 positions ``[T]``, FP32 table of 32 cos then 32 sin per position), rotated in the
    launch. ``output_rope`` (with ``query_rope``): the output's last 64 channels of every head are
    written rotated back by that angle, as ``fp8_grouped_lowm(inverse_rope=...)`` rotates them on
    load with the same table.

    ``slots_out`` (int64 ``[T, Wm]``, with ``main_mapping``): the launch also stores the slot every
    main selection resolves to (-1 when invalid), so a later launch over the same selections, owner
    and visible lengths can take them as ``main_indices`` unmapped. ``bulk_exchange``: the partial
    outputs go to their owners as bulk copies when shared memory allows (same values).

    ``rows_out`` (contiguous, 16-byte aligned uint8 ``[T, main_rows_bytes(...)]``, main rows not
    ``main_ready``): the launch also stores its decoded main rows; ``rows_in`` (same layout, with
    ``main_ready``): a later launch over the same main slots of the same pool takes them from there
    instead of decoding them (same values). ``out_mxfp8 = (fp8, sf)`` (SM103 ``H=8``, scaled SWA
    128, main 0 or 512, ``saturate=False``, ``query_rope`` set, ``output=None``): writes
    inverse-RoPE MXFP8 ``[1, T, 4096]`` and swizzled UE8M0 scales instead of BF16 and returns
    ``fp8``.

    ``saturate`` attends directly in E4M3 via ``m16n8k32`` FP8 MMA as PrimTS's packed kernels
    see the operands: ``swa_fp8`` rows copy straight into shared memory, MAIN decodes directly to
    E4M3 at ``2**e`` (``e`` the swa_fp8 storage exponent, 0 with scaled SWA records), scaled SWA
    records round at unit scale, the RoPE'd query rounds at ``2**e_q`` (``q_fp8_scale_exponent``),
    and softmax probabilities quantize as ``E4M3(256 * exp2(s - m))`` with ``2**e / 256`` applied
    in the epilogue, matching both saturation and underflow.

    ``smem_carveout``: a keys-as-M launch's preferred shared-memory carveout (%); the same bits.

    ``paired_rows`` (the caller's load-time choice): an SM103 keys-as-M launch of six rows over 512 main
    keys under PDL that writes or reads the main-row image decodes its cache rows with BF16x2 products; the
    same bits.

    ``cluster16``: split rows over 16 CTAs where ``cluster16_fits`` (deterministic; not bitwise to 8 CTAs).
    """
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    rows, q_heads, dim = q.shape
    if dim != HEAD_DIM or q.dtype != torch.bfloat16 or not q.is_contiguous():
        raise ValueError("CSA2 direct decode needs a contiguous BF16 query [T, H, 512]")
    heads = mma_heads(q_heads)
    if main_indices is not None and main_indices.ndim != 2:
        raise ValueError("CSA2 direct decode needs [T, W] integer selections")
    has_main = main_indices is not None and main_indices.shape[1] > 0
    swa_scaled = swa_pool.ndim != 2 or swa_pool.shape[1] != SWA_FP8_ROW_BYTES
    swa_width_check = int(swa_indices.shape[1]) if swa_indices.ndim == 2 else 0
    main_width_check = int(main_indices.shape[1]) if has_main else 0
    max_rows = direct_decode_max_rows(
        q_heads,
        swa_width_check,
        main_width_check,
        q.device,
        swa_scaled=swa_scaled,
        saturate=bool(saturate),
    )
    if not 0 < rows <= max_rows or not heads:
        raise ValueError(
            f"CSA2 direct decode serves 1-{max_rows} query rows of 8, 16, 32 or 64 heads"
        )
    for pool, width in (
        (swa_pool, SWA_ROW_BYTES if swa_scaled else SWA_FP8_ROW_BYTES),
        (main_pool if has_main else None, MAIN_ROW_BYTES),
    ):
        if pool is not None and (
            pool.dtype != torch.uint8
            or pool.ndim != 2
            or pool.shape[1] != width
            or pool.stride(1) != 1
        ):
            raise ValueError("CSA2 direct decode needs packed uint8 cache rows")
    for indices in (swa_indices, main_indices if has_main else None):
        if indices is not None and (
            indices.dtype not in (torch.int32, torch.int64)
            or indices.ndim != 2
            or indices.shape[0] != rows
            or (indices.shape[1] > 1 and indices.stride(1) != 1)
        ):
            raise ValueError("CSA2 direct decode needs [T, W] integer selections")
    if sink.dtype != torch.float32 or sink.shape != (q_heads,) or not sink.is_contiguous():
        raise ValueError("CSA2 direct decode needs FP32 sinks per head")
    if smem_carveout is not None and not 0 <= smem_carveout <= 100:
        raise ValueError("CSA2 direct decode smem_carveout is a percentage (0 to 100)")
    if output is not None and out_mxfp8 is not None:
        raise ValueError("CSA2 direct decode takes either output or out_mxfp8, not both")
    if output is None and out_mxfp8 is None:
        output = torch.empty_like(q)
    elif output is not None and (
        output.shape != q.shape or output.dtype != q.dtype or not output.is_contiguous()
    ):
        raise ValueError("CSA2 direct decode output must match the contiguous query")
    if q.data_ptr() % 16 or (output is not None and output.data_ptr() % 8):
        raise ValueError("CSA2 direct decode needs a 16-byte aligned query and 8-byte output")
    swa_width = int(swa_indices.shape[1])
    main_width = int(main_indices.shape[1]) if has_main else 0
    mapped = has_main and main_mapping is not None
    if mapped:
        table, page_size, max_positions, requests, visible = main_mapping
        if (
            table.dtype != torch.int32
            or table.ndim != 2
            or (table.shape[1] > 1 and table.stride(1) != 1)
        ):
            raise ValueError("CSA2 direct decode page table must be int32 [rows, pages]")
        requests = requests.reshape(-1).to(torch.int64).contiguous()
        visible = visible.reshape(-1).to(torch.int64).contiguous()
        if requests.numel() != rows or visible.numel() != rows:
            raise ValueError("CSA2 direct decode mapping rows must match the queries")
        table_rows, table_cols = int(table.shape[0]), int(table.shape[1])
        table_stride = int(table.stride(0)) if table_rows > 1 else table_cols
    else:
        table = requests = visible = None
        page_size, max_positions = 1, 2**62
        table_rows = table_cols = table_stride = 1

    def widest(pool, widths):
        return next((w for w in widths if pool.data_ptr() % w == 0 and pool.stride(0) % w == 0), 0)

    swa_vec = widest(swa_pool, (16, 8, 4))
    main_vec = widest(main_pool, (8, 4)) if has_main else 8
    if not swa_vec or not main_vec:
        raise ValueError("CSA2 direct decode needs 4-byte aligned cache rows")
    cluster = plan_split(swa_width, main_width)
    if not direct_decode_fits(q_heads, swa_width, main_width):
        raise ValueError("CSA2 direct decode: selection too wide for one CTA's shared memory")
    q_positions = q_table = None
    if query_rope is not None:
        q_positions, q_table = query_rope
        if (
            q_positions.dtype != torch.int32
            or q_positions.numel() != rows
            or not q_positions.is_contiguous()
            or q_table.dtype != torch.float32
            or q_table.numel() % 64
            or not q_table.is_contiguous()
        ):
            raise ValueError(
                "CSA2 direct decode query RoPE needs int32 positions and a 64-wide table"
            )
    elif output_rope:
        raise ValueError(
            "CSA2 direct decode output_rope=True needs query_rope=(positions, cos_sin)"
        )
    q_rope = query_rope is not None
    swa_index64 = swa_indices.dtype == torch.int64
    main_index64 = has_main and main_indices.dtype == torch.int64
    if slots_out is not None and (
        not mapped
        or slots_out.dtype != torch.int64
        or slots_out.shape != (rows, main_width)
        or not slots_out.is_contiguous()
    ):
        raise ValueError("CSA2 direct decode slot export needs mapped main rows and int64 [T, Wm]")
    row_image_bytes = main_rows_bytes(
        q_heads, swa_width, main_width, q.device, saturate=bool(saturate)
    )
    for name, rows_io, ready in (("rows_out", rows_out, False), ("rows_in", rows_in, True)):
        if rows_io is None:
            continue
        if not row_image_bytes:
            raise ValueError(
                f"CSA2 direct decode {name} needs a keys-as-M launch with a main-row image"
            )
        if bool(main_ready) != ready:
            raise ValueError(f"CSA2 direct decode {name} needs main_ready={ready}")
        if rows_io.dtype != torch.uint8 or rows_io.shape != (rows, row_image_bytes):
            raise ValueError(
                f"CSA2 direct decode {name} must be uint8 [{rows}, {row_image_bytes}], "
                f"got {rows_io.dtype} {list(rows_io.shape)}"
            )
        if not rows_io.is_contiguous() or rows_io.data_ptr() % 16:
            raise ValueError(f"CSA2 direct decode {name} must be contiguous and 16-byte aligned")
    use_pdl = get_env_enable_pdl()
    dev_idx = q.get_device()
    h8_geo = h8_sm103_geometry_fits(q_heads, swa_width, main_width)
    h8_take = out_mxfp8 is not None or rows > (12 if main_width else 16)
    if swa_scaled and not saturate and h8_geo and h8_take and h8_sm103_enabled(dev_idx):
        if out_mxfp8 is not None and query_rope is None:
            raise ValueError("CSA2 direct decode out_mxfp8 needs query_rope=(positions, cos_sin)")
        if out_mxfp8 is not None and out_mxfp8[0].shape != (1, rows, 4096):
            raise ValueError(
                f"CSA2 direct decode out_mxfp8[0] must have shape (1, {rows}, 4096), "
                f"got {tuple(out_mxfp8[0].shape)}"
            )
        m_a = (main_pool, main_indices) if has_main else (None, None)
        o_a = (None, *out_mxfp8) if out_mxfp8 is not None else (output, None, None)
        t_a = (table, int(page_size), int(max_positions), requests, visible)
        t_a = t_a if mapped else (None, 1, 1, None, None)
        r_a = (q_positions, q_table, bool(output_rope), slots_out, rows_out, rows_in)
        f_a = (bool(inputs_ready), bool(main_ready), bool(plain_edge), bool(use_pdl))
        torch.ops.trtllm.csa2_h8_sparse_decode(
            q, swa_pool, swa_indices, *m_a, sink, float(scale), *o_a, *t_a, *r_a, *f_a
        )
        return out_mxfp8[0] if out_mxfp8 is not None else output
    if out_mxfp8 is not None:
        raise ValueError("CSA2 direct decode out_mxfp8 requires SM103 8-head geometry")
    assert output is not None
    datacenter = _datacenter_blackwell(dev_idx)
    keys_as_m = _uses_keys_as_m(q_heads, swa_width, main_width, dev_idx)
    # Paired FP32 decode and late sink/RoPE coefficients: SM100/SM103, and SM107's keys-as-M.
    fmul2 = late_coefs = datacenter or keys_as_m
    sm107_keys_as_m = keys_as_m and not datacenter and not saturate
    main_prewait = bool(main_ready) and not inputs_ready and (datacenter or sm107_keys_as_m)
    # SM107 keys-as-M: one-wave launches release dependents after their wait; ready SWA rows decode before it.
    trigger_wait = (
        sm107_keys_as_m and use_pdl and not main_prewait and rows <= EARLY_TRIGGER_MAX_ROWS
    )
    swa_ready = (
        bool(swa_ready)
        and not main_ready
        and (
            (bool(inputs_ready) and sm107_keys_as_m)
            or (
                not inputs_ready
                and use_pdl
                and keys_as_m
                and h8_geo
                and rows == _SM103_SWA_READY_ROWS
                and main_width == 512
                and swa_scaled
                and not saturate
                and mapped
                and slots_out is not None
                and torch.cuda.get_device_capability(dev_idx) == (10, 3)
            )
        )
    )
    # The producer and its consumers can decode pairs without changing the shared row image.
    packed_cache_rows = (
        paired_rows
        and rows == 6
        and h8_geo
        and main_width == 512
        and keys_as_m
        and swa_scaled
        and not saturate
        and use_pdl
        and q_rope
        and torch.cuda.get_device_capability(dev_idx) == (10, 3)
        and (
            (rows_in is not None and main_ready and output_rope and not mapped)
            or (rows_out is not None and slots_out is not None and mapped and not main_ready)
        )
    )
    bf16x2_rows = (sm107_keys_as_m and swa_scaled) or packed_cache_rows
    if (
        cluster16
        and sm107_keys_as_m
        and main_width == 512
        and rows <= SM107_CLUSTER16_MAX_ROWS
        and cluster16_fits(dev_idx)
    ):
        cluster = 16
    swa_exp = 0 if swa_scaled else swa_fp8_scale_exponent()
    q_exp = q_fp8_scale_exponent() if saturate else 0
    config = (
        heads,
        swa_width,
        main_width,
        cluster,
        mapped,
        swa_index64,
        main_index64,
        bool(inputs_ready),
        bool(main_ready),
        use_pdl,
        bool(plain_edge) and use_pdl,
        swa_vec,
        main_vec,
        q_heads,
        q_rope,
        bool(bulk_exchange),
        slots_out is not None,
        fmul2,
        keys_as_m,
        main_prewait,
        bool(output_rope),
        late_coefs,
        rows_out is not None,
        rows_in is not None,
        swa_scaled,
        swa_exp,
        bool(saturate),
        q_exp,
        bool(trigger_wait),
        bool(swa_ready),
        bool(bf16x2_rows),
    )
    if not keys_as_m:
        smem_carveout = None
    key = (q.device.index, *config, smem_carveout)
    swa_index_type = cutlass.Int64 if swa_index64 else cutlass.Int32
    main_index_type = cutlass.Int64 if main_index64 else cutlass.Int32
    eff_scale = scale * (2.0 ** (q_exp + swa_exp)) if saturate else scale
    # Fixed pointer alignments keep one compiled signature; the kernel addresses raw bytes
    # with the vector widths derived above.
    args = (
        _pointer(q, cutlass.BFloat16, 2),
        _pointer(swa_pool, cutlass.Uint8, 1),
        _pointer(swa_indices, swa_index_type, swa_indices.element_size()),
        _pointer(main_pool if has_main else swa_pool, cutlass.Uint8, 1),
        _pointer(
            main_indices if has_main else swa_indices,
            main_index_type,
            (main_indices if has_main else swa_indices).element_size(),
        ),
        _pointer(table, cutlass.Int32, 4),
        _pointer(requests, cutlass.Int64, 8),
        _pointer(visible, cutlass.Int64, 8),
        _pointer(sink, cutlass.Float32, 4),
        _pointer(output, cutlass.BFloat16, 2),
        cutlass.Int32(rows),
        cutlass.Int64(swa_pool.stride(0)),
        cutlass.Int64(main_pool.stride(0) if has_main else SWA_ROW_BYTES),
        cutlass.Int64(swa_indices.stride(0)),
        cutlass.Int64(main_indices.stride(0) if has_main else 0),
        cutlass.Int32(table_rows),
        cutlass.Int32(table_cols),
        cutlass.Int64(table_stride),
        cutlass.Int64(page_size),
        cutlass.Int64(max_positions),
        cutlass.Int64(swa_pool.shape[0]),
        cutlass.Int64(main_pool.shape[0] if has_main else 0),
        cutlass.Float32(eff_scale * LOG2E),
        _pointer(q_positions, cutlass.Int32, 4),
        _pointer(q_table, cutlass.Float32, 4),
        _pointer(slots_out, cutlass.Int64, 8),
        _pointer(rows_out if rows_out is not None else rows_in, cutlass.Uint8, 16),
        cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream),
    )
    compiled = _COMPILED.get(key)
    if compiled is None:
        with torch.cuda.device(q.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up CSA2 direct decode before CUDA Graph capture")
            kernel = _kernel_type()(*config)
            compiled = cute.compile(kernel, *args)
            if cluster > 8:
                _allow_non_portable_cluster(compiled)
            if keys_as_m:
                from tensorrt_llm._torch.kernels.blackwell.utils import (
                    SM107_DECODE_SMEM_CARVEOUT,
                    set_smem_carveout,
                )

                carveout = _ROOM_CARVEOUT if datacenter else SM107_DECODE_SMEM_CARVEOUT
                set_smem_carveout(compiled, carveout if smem_carveout is None else smem_carveout)
        _COMPILED[key] = compiled
    if packed_cache_rows and torch.cuda.is_current_stream_capturing():
        from tensorrt_llm.logger import logger

        if rows_in is not None:
            logger.info_once(
                "CSA2 captured paired Reuse cache rows on SM103", key="sm103_packed_reuse_rows"
            )
        else:
            logger.info_once(
                "CSA2 captured paired source cache rows on SM103", key="sm103_packed_source_rows"
            )
    compiled(*args)
    return output


__all__ = [
    "H8_MAX_ROWS",
    "MAX_ROWS",
    "SM107_CLUSTER16_MAX_ROWS",
    "cluster16_fits",
    "direct_decode_device_supported",
    "direct_decode_max_rows",
    "direct_sparse_decode",
    "h8_sm103_enabled",
    "h8_sm103_geometry_fits",
    "h8_sm103_supported",
    "main_rows_bytes",
]
