# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""UE8M0 scale calculation shared by the CuTe and Triton expert kernels."""

# Convert a block maximum ($2) times rcp.approx.ftz(448) ($3) to a scale byte ($0).
# Match exp2f_rcp for code zero and preserve 2^-127 for code 254.
# An entirely zero block uses a zero multiplier.
MXFP8_SCALE_PTX = """
{
.reg .f32 sf;
.reg .b16 e;
.reg .b32 code, inv;
.reg .pred empty, zero, upper;
mul.rn.f32 sf, $2, $3;
cvt.rp.satfinite.ue8m0x2.f32 e, sf, sf;
cvt.u32.u16 code, e;
and.b32 code, code, 255;
setp.eq.f32 empty, $2, 0f00000000;
setp.eq.u32 zero, code, 0;
setp.eq.u32 upper, code, 254;
sub.u32 inv, 254, code;
shl.b32 inv, inv, 23;
selp.b32 inv, 0x00400000, inv, upper;
selp.b32 inv, 0x3F800000, inv, zero;
selp.b32 inv, 0, inv, empty;
mov.b32 $0, code;
mov.b32 $1, inv;
}
"""
