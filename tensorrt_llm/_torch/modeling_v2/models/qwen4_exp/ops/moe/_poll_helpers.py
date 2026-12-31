# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass.cute as cute
from cutlass import Int32, Int64

try:
    from .dep_a2a_dispatch_fused import _DATA_SENTINEL, _clock64, _ldv_v4, _pending_s, _sel_i, _trap
except ImportError:
    from dep_a2a_dispatch_fused import _DATA_SENTINEL, _clock64, _ldv_v4, _pending_s, _sel_i, _trap


@cute.jit
def _poll_all_3(
    a0,
    a1,
    a2,
    r0,
    r1,
    r2,
    w0_0,
    w0_1,
    w0_2,
    w0_3,
    w1_0,
    w1_1,
    w1_2,
    w1_3,
    w2_0,
    w2_1,
    w2_2,
    w2_3,
    timeout_cycles: Int64,
):
    sent = Int32(_DATA_SENTINEL)
    t0 = _clock64()
    spins = Int32(0)
    while (
        _pending_s(r0, w0_0, w0_1, w0_2, w0_3, sent)
        | _pending_s(r1, w1_0, w1_1, w1_2, w1_3, sent)
        | _pending_s(r2, w2_0, w2_1, w2_2, w2_3, sent)
    ) == 1:
        p0 = _pending_s(r0, w0_0, w0_1, w0_2, w0_3, sent)
        p1 = _pending_s(r1, w1_0, w1_1, w1_2, w1_3, sent)
        p2 = _pending_s(r2, w2_0, w2_1, w2_2, w2_3, sent)
        n0_0, n0_1, n0_2, n0_3 = _ldv_v4(a0, p0)
        n1_0, n1_1, n1_2, n1_3 = _ldv_v4(a1, p1)
        n2_0, n2_1, n2_2, n2_3 = _ldv_v4(a2, p2)
        w0_0 = _sel_i(p0, n0_0, w0_0)
        w0_1 = _sel_i(p0, n0_1, w0_1)
        w0_2 = _sel_i(p0, n0_2, w0_2)
        w0_3 = _sel_i(p0, n0_3, w0_3)
        w1_0 = _sel_i(p1, n1_0, w1_0)
        w1_1 = _sel_i(p1, n1_1, w1_1)
        w1_2 = _sel_i(p1, n1_2, w1_2)
        w1_3 = _sel_i(p1, n1_3, w1_3)
        w2_0 = _sel_i(p2, n2_0, w2_0)
        w2_1 = _sel_i(p2, n2_1, w2_1)
        w2_2 = _sel_i(p2, n2_2, w2_2)
        w2_3 = _sel_i(p2, n2_3, w2_3)
        spins = spins + 1
        if (spins & Int32(1023)) == Int32(0):
            if _clock64() - t0 > timeout_cycles:
                _trap()
    return (
        w0_0,
        w0_1,
        w0_2,
        w0_3,
        w1_0,
        w1_1,
        w1_2,
        w1_3,
        w2_0,
        w2_1,
        w2_2,
        w2_3,
    )


@cute.jit
def _poll_all_7(
    a0,
    a1,
    a2,
    a3,
    a4,
    a5,
    a6,
    r0,
    r1,
    r2,
    r3,
    r4,
    r5,
    r6,
    w0_0,
    w0_1,
    w0_2,
    w0_3,
    w1_0,
    w1_1,
    w1_2,
    w1_3,
    w2_0,
    w2_1,
    w2_2,
    w2_3,
    w3_0,
    w3_1,
    w3_2,
    w3_3,
    w4_0,
    w4_1,
    w4_2,
    w4_3,
    w5_0,
    w5_1,
    w5_2,
    w5_3,
    w6_0,
    w6_1,
    w6_2,
    w6_3,
    timeout_cycles: Int64,
):
    sent = Int32(_DATA_SENTINEL)
    t0 = _clock64()
    spins = Int32(0)
    while (
        _pending_s(r0, w0_0, w0_1, w0_2, w0_3, sent)
        | _pending_s(r1, w1_0, w1_1, w1_2, w1_3, sent)
        | _pending_s(r2, w2_0, w2_1, w2_2, w2_3, sent)
        | _pending_s(r3, w3_0, w3_1, w3_2, w3_3, sent)
        | _pending_s(r4, w4_0, w4_1, w4_2, w4_3, sent)
        | _pending_s(r5, w5_0, w5_1, w5_2, w5_3, sent)
        | _pending_s(r6, w6_0, w6_1, w6_2, w6_3, sent)
    ) == 1:
        p0 = _pending_s(r0, w0_0, w0_1, w0_2, w0_3, sent)
        p1 = _pending_s(r1, w1_0, w1_1, w1_2, w1_3, sent)
        p2 = _pending_s(r2, w2_0, w2_1, w2_2, w2_3, sent)
        p3 = _pending_s(r3, w3_0, w3_1, w3_2, w3_3, sent)
        p4 = _pending_s(r4, w4_0, w4_1, w4_2, w4_3, sent)
        p5 = _pending_s(r5, w5_0, w5_1, w5_2, w5_3, sent)
        p6 = _pending_s(r6, w6_0, w6_1, w6_2, w6_3, sent)
        n0_0, n0_1, n0_2, n0_3 = _ldv_v4(a0, p0)
        n1_0, n1_1, n1_2, n1_3 = _ldv_v4(a1, p1)
        n2_0, n2_1, n2_2, n2_3 = _ldv_v4(a2, p2)
        n3_0, n3_1, n3_2, n3_3 = _ldv_v4(a3, p3)
        n4_0, n4_1, n4_2, n4_3 = _ldv_v4(a4, p4)
        n5_0, n5_1, n5_2, n5_3 = _ldv_v4(a5, p5)
        n6_0, n6_1, n6_2, n6_3 = _ldv_v4(a6, p6)
        w0_0 = _sel_i(p0, n0_0, w0_0)
        w0_1 = _sel_i(p0, n0_1, w0_1)
        w0_2 = _sel_i(p0, n0_2, w0_2)
        w0_3 = _sel_i(p0, n0_3, w0_3)
        w1_0 = _sel_i(p1, n1_0, w1_0)
        w1_1 = _sel_i(p1, n1_1, w1_1)
        w1_2 = _sel_i(p1, n1_2, w1_2)
        w1_3 = _sel_i(p1, n1_3, w1_3)
        w2_0 = _sel_i(p2, n2_0, w2_0)
        w2_1 = _sel_i(p2, n2_1, w2_1)
        w2_2 = _sel_i(p2, n2_2, w2_2)
        w2_3 = _sel_i(p2, n2_3, w2_3)
        w3_0 = _sel_i(p3, n3_0, w3_0)
        w3_1 = _sel_i(p3, n3_1, w3_1)
        w3_2 = _sel_i(p3, n3_2, w3_2)
        w3_3 = _sel_i(p3, n3_3, w3_3)
        w4_0 = _sel_i(p4, n4_0, w4_0)
        w4_1 = _sel_i(p4, n4_1, w4_1)
        w4_2 = _sel_i(p4, n4_2, w4_2)
        w4_3 = _sel_i(p4, n4_3, w4_3)
        w5_0 = _sel_i(p5, n5_0, w5_0)
        w5_1 = _sel_i(p5, n5_1, w5_1)
        w5_2 = _sel_i(p5, n5_2, w5_2)
        w5_3 = _sel_i(p5, n5_3, w5_3)
        w6_0 = _sel_i(p6, n6_0, w6_0)
        w6_1 = _sel_i(p6, n6_1, w6_1)
        w6_2 = _sel_i(p6, n6_2, w6_2)
        w6_3 = _sel_i(p6, n6_3, w6_3)
        spins = spins + 1
        if (spins & Int32(1023)) == Int32(0):
            if _clock64() - t0 > timeout_cycles:
                _trap()
    return (
        w0_0,
        w0_1,
        w0_2,
        w0_3,
        w1_0,
        w1_1,
        w1_2,
        w1_3,
        w2_0,
        w2_1,
        w2_2,
        w2_3,
        w3_0,
        w3_1,
        w3_2,
        w3_3,
        w4_0,
        w4_1,
        w4_2,
        w4_3,
        w5_0,
        w5_1,
        w5_2,
        w5_3,
        w6_0,
        w6_1,
        w6_2,
        w6_3,
    )


@cute.jit
def _poll_all_15(
    a0,
    a1,
    a2,
    a3,
    a4,
    a5,
    a6,
    a7,
    a8,
    a9,
    a10,
    a11,
    a12,
    a13,
    a14,
    r0,
    r1,
    r2,
    r3,
    r4,
    r5,
    r6,
    r7,
    r8,
    r9,
    r10,
    r11,
    r12,
    r13,
    r14,
    w0_0,
    w0_1,
    w0_2,
    w0_3,
    w1_0,
    w1_1,
    w1_2,
    w1_3,
    w2_0,
    w2_1,
    w2_2,
    w2_3,
    w3_0,
    w3_1,
    w3_2,
    w3_3,
    w4_0,
    w4_1,
    w4_2,
    w4_3,
    w5_0,
    w5_1,
    w5_2,
    w5_3,
    w6_0,
    w6_1,
    w6_2,
    w6_3,
    w7_0,
    w7_1,
    w7_2,
    w7_3,
    w8_0,
    w8_1,
    w8_2,
    w8_3,
    w9_0,
    w9_1,
    w9_2,
    w9_3,
    w10_0,
    w10_1,
    w10_2,
    w10_3,
    w11_0,
    w11_1,
    w11_2,
    w11_3,
    w12_0,
    w12_1,
    w12_2,
    w12_3,
    w13_0,
    w13_1,
    w13_2,
    w13_3,
    w14_0,
    w14_1,
    w14_2,
    w14_3,
    timeout_cycles: Int64,
):
    sent = Int32(_DATA_SENTINEL)
    t0 = _clock64()
    spins = Int32(0)
    while (
        _pending_s(r0, w0_0, w0_1, w0_2, w0_3, sent)
        | _pending_s(r1, w1_0, w1_1, w1_2, w1_3, sent)
        | _pending_s(r2, w2_0, w2_1, w2_2, w2_3, sent)
        | _pending_s(r3, w3_0, w3_1, w3_2, w3_3, sent)
        | _pending_s(r4, w4_0, w4_1, w4_2, w4_3, sent)
        | _pending_s(r5, w5_0, w5_1, w5_2, w5_3, sent)
        | _pending_s(r6, w6_0, w6_1, w6_2, w6_3, sent)
        | _pending_s(r7, w7_0, w7_1, w7_2, w7_3, sent)
        | _pending_s(r8, w8_0, w8_1, w8_2, w8_3, sent)
        | _pending_s(r9, w9_0, w9_1, w9_2, w9_3, sent)
        | _pending_s(r10, w10_0, w10_1, w10_2, w10_3, sent)
        | _pending_s(r11, w11_0, w11_1, w11_2, w11_3, sent)
        | _pending_s(r12, w12_0, w12_1, w12_2, w12_3, sent)
        | _pending_s(r13, w13_0, w13_1, w13_2, w13_3, sent)
        | _pending_s(r14, w14_0, w14_1, w14_2, w14_3, sent)
    ) == 1:
        p0 = _pending_s(r0, w0_0, w0_1, w0_2, w0_3, sent)
        p1 = _pending_s(r1, w1_0, w1_1, w1_2, w1_3, sent)
        p2 = _pending_s(r2, w2_0, w2_1, w2_2, w2_3, sent)
        p3 = _pending_s(r3, w3_0, w3_1, w3_2, w3_3, sent)
        p4 = _pending_s(r4, w4_0, w4_1, w4_2, w4_3, sent)
        p5 = _pending_s(r5, w5_0, w5_1, w5_2, w5_3, sent)
        p6 = _pending_s(r6, w6_0, w6_1, w6_2, w6_3, sent)
        p7 = _pending_s(r7, w7_0, w7_1, w7_2, w7_3, sent)
        p8 = _pending_s(r8, w8_0, w8_1, w8_2, w8_3, sent)
        p9 = _pending_s(r9, w9_0, w9_1, w9_2, w9_3, sent)
        p10 = _pending_s(r10, w10_0, w10_1, w10_2, w10_3, sent)
        p11 = _pending_s(r11, w11_0, w11_1, w11_2, w11_3, sent)
        p12 = _pending_s(r12, w12_0, w12_1, w12_2, w12_3, sent)
        p13 = _pending_s(r13, w13_0, w13_1, w13_2, w13_3, sent)
        p14 = _pending_s(r14, w14_0, w14_1, w14_2, w14_3, sent)
        n0_0, n0_1, n0_2, n0_3 = _ldv_v4(a0, p0)
        n1_0, n1_1, n1_2, n1_3 = _ldv_v4(a1, p1)
        n2_0, n2_1, n2_2, n2_3 = _ldv_v4(a2, p2)
        n3_0, n3_1, n3_2, n3_3 = _ldv_v4(a3, p3)
        n4_0, n4_1, n4_2, n4_3 = _ldv_v4(a4, p4)
        n5_0, n5_1, n5_2, n5_3 = _ldv_v4(a5, p5)
        n6_0, n6_1, n6_2, n6_3 = _ldv_v4(a6, p6)
        n7_0, n7_1, n7_2, n7_3 = _ldv_v4(a7, p7)
        n8_0, n8_1, n8_2, n8_3 = _ldv_v4(a8, p8)
        n9_0, n9_1, n9_2, n9_3 = _ldv_v4(a9, p9)
        n10_0, n10_1, n10_2, n10_3 = _ldv_v4(a10, p10)
        n11_0, n11_1, n11_2, n11_3 = _ldv_v4(a11, p11)
        n12_0, n12_1, n12_2, n12_3 = _ldv_v4(a12, p12)
        n13_0, n13_1, n13_2, n13_3 = _ldv_v4(a13, p13)
        n14_0, n14_1, n14_2, n14_3 = _ldv_v4(a14, p14)
        w0_0 = _sel_i(p0, n0_0, w0_0)
        w0_1 = _sel_i(p0, n0_1, w0_1)
        w0_2 = _sel_i(p0, n0_2, w0_2)
        w0_3 = _sel_i(p0, n0_3, w0_3)
        w1_0 = _sel_i(p1, n1_0, w1_0)
        w1_1 = _sel_i(p1, n1_1, w1_1)
        w1_2 = _sel_i(p1, n1_2, w1_2)
        w1_3 = _sel_i(p1, n1_3, w1_3)
        w2_0 = _sel_i(p2, n2_0, w2_0)
        w2_1 = _sel_i(p2, n2_1, w2_1)
        w2_2 = _sel_i(p2, n2_2, w2_2)
        w2_3 = _sel_i(p2, n2_3, w2_3)
        w3_0 = _sel_i(p3, n3_0, w3_0)
        w3_1 = _sel_i(p3, n3_1, w3_1)
        w3_2 = _sel_i(p3, n3_2, w3_2)
        w3_3 = _sel_i(p3, n3_3, w3_3)
        w4_0 = _sel_i(p4, n4_0, w4_0)
        w4_1 = _sel_i(p4, n4_1, w4_1)
        w4_2 = _sel_i(p4, n4_2, w4_2)
        w4_3 = _sel_i(p4, n4_3, w4_3)
        w5_0 = _sel_i(p5, n5_0, w5_0)
        w5_1 = _sel_i(p5, n5_1, w5_1)
        w5_2 = _sel_i(p5, n5_2, w5_2)
        w5_3 = _sel_i(p5, n5_3, w5_3)
        w6_0 = _sel_i(p6, n6_0, w6_0)
        w6_1 = _sel_i(p6, n6_1, w6_1)
        w6_2 = _sel_i(p6, n6_2, w6_2)
        w6_3 = _sel_i(p6, n6_3, w6_3)
        w7_0 = _sel_i(p7, n7_0, w7_0)
        w7_1 = _sel_i(p7, n7_1, w7_1)
        w7_2 = _sel_i(p7, n7_2, w7_2)
        w7_3 = _sel_i(p7, n7_3, w7_3)
        w8_0 = _sel_i(p8, n8_0, w8_0)
        w8_1 = _sel_i(p8, n8_1, w8_1)
        w8_2 = _sel_i(p8, n8_2, w8_2)
        w8_3 = _sel_i(p8, n8_3, w8_3)
        w9_0 = _sel_i(p9, n9_0, w9_0)
        w9_1 = _sel_i(p9, n9_1, w9_1)
        w9_2 = _sel_i(p9, n9_2, w9_2)
        w9_3 = _sel_i(p9, n9_3, w9_3)
        w10_0 = _sel_i(p10, n10_0, w10_0)
        w10_1 = _sel_i(p10, n10_1, w10_1)
        w10_2 = _sel_i(p10, n10_2, w10_2)
        w10_3 = _sel_i(p10, n10_3, w10_3)
        w11_0 = _sel_i(p11, n11_0, w11_0)
        w11_1 = _sel_i(p11, n11_1, w11_1)
        w11_2 = _sel_i(p11, n11_2, w11_2)
        w11_3 = _sel_i(p11, n11_3, w11_3)
        w12_0 = _sel_i(p12, n12_0, w12_0)
        w12_1 = _sel_i(p12, n12_1, w12_1)
        w12_2 = _sel_i(p12, n12_2, w12_2)
        w12_3 = _sel_i(p12, n12_3, w12_3)
        w13_0 = _sel_i(p13, n13_0, w13_0)
        w13_1 = _sel_i(p13, n13_1, w13_1)
        w13_2 = _sel_i(p13, n13_2, w13_2)
        w13_3 = _sel_i(p13, n13_3, w13_3)
        w14_0 = _sel_i(p14, n14_0, w14_0)
        w14_1 = _sel_i(p14, n14_1, w14_1)
        w14_2 = _sel_i(p14, n14_2, w14_2)
        w14_3 = _sel_i(p14, n14_3, w14_3)
        spins = spins + 1
        if (spins & Int32(1023)) == Int32(0):
            if _clock64() - t0 > timeout_cycles:
                _trap()
    return (
        w0_0,
        w0_1,
        w0_2,
        w0_3,
        w1_0,
        w1_1,
        w1_2,
        w1_3,
        w2_0,
        w2_1,
        w2_2,
        w2_3,
        w3_0,
        w3_1,
        w3_2,
        w3_3,
        w4_0,
        w4_1,
        w4_2,
        w4_3,
        w5_0,
        w5_1,
        w5_2,
        w5_3,
        w6_0,
        w6_1,
        w6_2,
        w6_3,
        w7_0,
        w7_1,
        w7_2,
        w7_3,
        w8_0,
        w8_1,
        w8_2,
        w8_3,
        w9_0,
        w9_1,
        w9_2,
        w9_3,
        w10_0,
        w10_1,
        w10_2,
        w10_3,
        w11_0,
        w11_1,
        w11_2,
        w11_3,
        w12_0,
        w12_1,
        w12_2,
        w12_3,
        w13_0,
        w13_1,
        w13_2,
        w13_3,
        w14_0,
        w14_1,
        w14_2,
        w14_3,
    )


@cute.jit
def _poll_all_8(
    a0,
    a1,
    a2,
    a3,
    a4,
    a5,
    a6,
    a7,
    r0,
    r1,
    r2,
    r3,
    r4,
    r5,
    r6,
    r7,
    w0_0,
    w0_1,
    w0_2,
    w0_3,
    w1_0,
    w1_1,
    w1_2,
    w1_3,
    w2_0,
    w2_1,
    w2_2,
    w2_3,
    w3_0,
    w3_1,
    w3_2,
    w3_3,
    w4_0,
    w4_1,
    w4_2,
    w4_3,
    w5_0,
    w5_1,
    w5_2,
    w5_3,
    w6_0,
    w6_1,
    w6_2,
    w6_3,
    w7_0,
    w7_1,
    w7_2,
    w7_3,
    timeout_cycles: Int64,
):
    sent = Int32(_DATA_SENTINEL)
    t0 = _clock64()
    spins = Int32(0)
    while (
        _pending_s(r0, w0_0, w0_1, w0_2, w0_3, sent)
        | _pending_s(r1, w1_0, w1_1, w1_2, w1_3, sent)
        | _pending_s(r2, w2_0, w2_1, w2_2, w2_3, sent)
        | _pending_s(r3, w3_0, w3_1, w3_2, w3_3, sent)
        | _pending_s(r4, w4_0, w4_1, w4_2, w4_3, sent)
        | _pending_s(r5, w5_0, w5_1, w5_2, w5_3, sent)
        | _pending_s(r6, w6_0, w6_1, w6_2, w6_3, sent)
        | _pending_s(r7, w7_0, w7_1, w7_2, w7_3, sent)
    ) == 1:
        p0 = _pending_s(r0, w0_0, w0_1, w0_2, w0_3, sent)
        p1 = _pending_s(r1, w1_0, w1_1, w1_2, w1_3, sent)
        p2 = _pending_s(r2, w2_0, w2_1, w2_2, w2_3, sent)
        p3 = _pending_s(r3, w3_0, w3_1, w3_2, w3_3, sent)
        p4 = _pending_s(r4, w4_0, w4_1, w4_2, w4_3, sent)
        p5 = _pending_s(r5, w5_0, w5_1, w5_2, w5_3, sent)
        p6 = _pending_s(r6, w6_0, w6_1, w6_2, w6_3, sent)
        p7 = _pending_s(r7, w7_0, w7_1, w7_2, w7_3, sent)
        n0_0, n0_1, n0_2, n0_3 = _ldv_v4(a0, p0)
        n1_0, n1_1, n1_2, n1_3 = _ldv_v4(a1, p1)
        n2_0, n2_1, n2_2, n2_3 = _ldv_v4(a2, p2)
        n3_0, n3_1, n3_2, n3_3 = _ldv_v4(a3, p3)
        n4_0, n4_1, n4_2, n4_3 = _ldv_v4(a4, p4)
        n5_0, n5_1, n5_2, n5_3 = _ldv_v4(a5, p5)
        n6_0, n6_1, n6_2, n6_3 = _ldv_v4(a6, p6)
        n7_0, n7_1, n7_2, n7_3 = _ldv_v4(a7, p7)
        w0_0 = _sel_i(p0, n0_0, w0_0)
        w0_1 = _sel_i(p0, n0_1, w0_1)
        w0_2 = _sel_i(p0, n0_2, w0_2)
        w0_3 = _sel_i(p0, n0_3, w0_3)
        w1_0 = _sel_i(p1, n1_0, w1_0)
        w1_1 = _sel_i(p1, n1_1, w1_1)
        w1_2 = _sel_i(p1, n1_2, w1_2)
        w1_3 = _sel_i(p1, n1_3, w1_3)
        w2_0 = _sel_i(p2, n2_0, w2_0)
        w2_1 = _sel_i(p2, n2_1, w2_1)
        w2_2 = _sel_i(p2, n2_2, w2_2)
        w2_3 = _sel_i(p2, n2_3, w2_3)
        w3_0 = _sel_i(p3, n3_0, w3_0)
        w3_1 = _sel_i(p3, n3_1, w3_1)
        w3_2 = _sel_i(p3, n3_2, w3_2)
        w3_3 = _sel_i(p3, n3_3, w3_3)
        w4_0 = _sel_i(p4, n4_0, w4_0)
        w4_1 = _sel_i(p4, n4_1, w4_1)
        w4_2 = _sel_i(p4, n4_2, w4_2)
        w4_3 = _sel_i(p4, n4_3, w4_3)
        w5_0 = _sel_i(p5, n5_0, w5_0)
        w5_1 = _sel_i(p5, n5_1, w5_1)
        w5_2 = _sel_i(p5, n5_2, w5_2)
        w5_3 = _sel_i(p5, n5_3, w5_3)
        w6_0 = _sel_i(p6, n6_0, w6_0)
        w6_1 = _sel_i(p6, n6_1, w6_1)
        w6_2 = _sel_i(p6, n6_2, w6_2)
        w6_3 = _sel_i(p6, n6_3, w6_3)
        w7_0 = _sel_i(p7, n7_0, w7_0)
        w7_1 = _sel_i(p7, n7_1, w7_1)
        w7_2 = _sel_i(p7, n7_2, w7_2)
        w7_3 = _sel_i(p7, n7_3, w7_3)
        spins = spins + 1
        if (spins & Int32(1023)) == Int32(0):
            if _clock64() - t0 > timeout_cycles:
                _trap()
    return (
        w0_0,
        w0_1,
        w0_2,
        w0_3,
        w1_0,
        w1_1,
        w1_2,
        w1_3,
        w2_0,
        w2_1,
        w2_2,
        w2_3,
        w3_0,
        w3_1,
        w3_2,
        w3_3,
        w4_0,
        w4_1,
        w4_2,
        w4_3,
        w5_0,
        w5_1,
        w5_2,
        w5_3,
        w6_0,
        w6_1,
        w6_2,
        w6_3,
        w7_0,
        w7_1,
        w7_2,
        w7_3,
    )
