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
"""Packet exchange and divergence-safe barriers for the vocabulary-sharded Markov kernel."""

from __future__ import annotations

from cutlass import Int32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from .filtered_markov_ptx import _asm, _i, _l


@dsl_user_op
def cta_sync(*, loc=None, ip=None) -> None:
    """CTA barrier that counts threads, so lanes leaving a spin loop at different times are safe."""
    _asm(None, [], "barrier.sync 0;", "", True, loc, ip)


@dsl_user_op
def cluster_sync(*, loc=None, ip=None) -> None:
    """Cluster barrier that threads of a diverged warp may reach separately."""
    _asm(
        None,
        [],
        "barrier.cluster.arrive.release;\n\tbarrier.cluster.wait.acquire;",
        "",
        True,
        loc,
        ip,
    )


@dsl_user_op
def atom_add_u32(addr, value, *, loc=None, ip=None) -> Int32:
    """Relaxed GPU-scope atomic add on the global word at ``addr``; returns the old value."""
    return Int32(
        _asm(
            T.i32(),
            [_l(addr, loc, ip), _i(value, loc, ip)],
            "atom.relaxed.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def st_u32(addr, value, *, loc=None, ip=None) -> None:
    """Relaxed GPU-scope store of a global word."""
    _asm(
        None,
        [_l(addr, loc, ip), _i(value, loc, ip)],
        "st.relaxed.gpu.global.u32 [$0], $1;",
        "l,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def nctaid_x(*, loc=None, ip=None) -> Int32:
    """CTAs of the grid along x."""
    return Int32(_asm(T.i32(), [], "mov.u32 $0, %nctaid.x;", "=r", False, loc, ip))


@dsl_user_op
def st_pkt(addr, word, tag, *, loc=None, ip=None) -> None:
    """One 8-byte packet: a 32-bit word and the epoch tag that marks it valid, in one single-copy-atomic store
    (a two-element vector store is two accesses, so a poll could pair the new tag with the old word)."""
    _asm(
        None,
        [_l(addr, loc, ip), _i(word, loc, ip), _i(tag, loc, ip)],
        "{\n\t.reg .b64 v;\n\tmov.b64 v, {$1, $2};\n\tst.relaxed.sys.global.b64 [$0], v;\n\t}",
        "l,r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def poll_pkt(addr, tag, timeout_ns, *, loc=None, ip=None):
    """Spin until the packet at ``addr`` carries ``tag``; returns (word, ok)."""
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [_l(addr, loc, ip), _i(tag, loc, ip), _l(timeout_ns, loc, ip)],
        "{\n\t.reg .pred p, q;\n\t.reg .u64 t0, t1;\n\t.reg .b64 w;\n\t.reg .b32 lo, hi;\n\t"
        "mov.u64 t0, %globaltimer;\n"
        "SHARD_PPOLL:\n\t"
        "ld.volatile.global.b64 w, [$2];\n\t"
        "mov.b64 {lo, hi}, w;\n\t"
        "setp.eq.b32 p, hi, $3;\n\t"
        "@p bra SHARD_PDONE;\n\t"
        "mov.u64 t1, %globaltimer;\n\t"
        "sub.u64 t1, t1, t0;\n\t"
        "setp.lt.u64 q, t1, $4;\n\t"
        "@q bra SHARD_PPOLL;\n"
        "SHARD_PDONE:\n\t"
        "mov.b32 $0, lo;\n\t"
        "selp.s32 $1, 1, 0, p;\n\t}",
        "=r,=r,l,r,l,~{memory}",
        True,
        loc,
        ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(2))
