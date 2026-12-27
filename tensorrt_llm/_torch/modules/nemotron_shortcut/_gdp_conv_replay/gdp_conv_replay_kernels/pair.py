# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compiled host wrapper for the separate conv -> GDP path.

One TVM-FFI call checks every tensor of both kernels (dtype, shape, strides, alignment, device) before launching
either kernel on the current torch stream. The wrapper derives the conv's pointer arguments and the GDP's intermediate
tensors (q, v, log_alpha, beta) from the input tensors and one workspace. `ab` is passed only to be checked; the conv
reads the gate logits through x at ab_offset.

The wrapper launches the conv's and the GDP's own kernel objects, with the same arguments and SASS as their separate
builds.

Workspace layout (workspace_layout): q [B, T, H, 128] FP16 as the conv's q_buf [B, H, T, 128], v [B, T, H, 3, 64] FP16
as v_buf [B, H, T, 192], log_alpha [B, T, H] FP32, beta [B, T, H, 3] FP32, each region at a 256-B aligned offset.

B is a run-time value (out.shape[0]): the regions' offsets and extents are computed from it at each launch, so one build
serves every B whose kernels' compile keys (the conv's, the GDP's batch plan, the norm's) agree."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float16, Float32, Int32, Int64

from .conv_math import DK, DV, NU

WORKSPACE_ALIGN = 256


def _align_workspace_bytes(nbytes):
    return -(-nbytes // WORKSPACE_ALIGN) * WORKSPACE_ALIGN


def region_bytes(tokens, heads):
    """Bytes per request of q, v, log_alpha and beta (the workspace regions, before alignment)."""
    return (
        tokens * heads * DK * 2,
        tokens * heads * NU * DV * 2,
        tokens * heads * 4,
        tokens * heads * NU * 4,
    )


def workspace_layout(batch_size, tokens, heads):
    """Byte offsets of q, v, log_alpha and beta in the separate pair's workspace, and its total size in bytes."""
    sizes = tuple(batch_size * n for n in region_bytes(tokens, heads))
    offsets, total = [], 0
    for size in sizes:
        offsets.append(total)
        total += _align_workspace_bytes(size)
    return tuple(offsets), total


class SeparatePair:
    """conv_kernel (conv.RingConvKernel) then gdp_kernel (gdp.GdpReplayKernel) for T tokens, H heads (B: run-time,
    out.shape[0]); gate_vec: the conv's gate-prep form (a_log / dt_bias 8-B aligned vectors, else 4-B words)."""

    def __init__(self, conv_kernel, gdp_kernel, tokens, heads, gate_vec, norm_kernel=None):
        self.conv_kernel, self.gdp_kernel = conv_kernel, gdp_kernel
        # gated norm: in the GDP's epilogue (gdp_kernel built with gated_norm_eps; it takes norm_z / norm_w), or
        # norm_kernel (gated_norm.GatedNormKernel) launched after the GDP (the "standalone" placement), or neither.
        self.norm_kernel = norm_kernel
        self.tokens, self.heads = tokens, heads
        self.gate_vec = bool(gate_vec)

    def _region_offsets(self, batch_size):
        """workspace_layout's region offsets (bytes, Int64) for the run-time batch_size (host side of the launch)."""
        offsets, total = [], Int64(0)
        for size in region_bytes(self.tokens, self.heads):
            offsets.append(total)
            total = total + (
                (Int64(batch_size) * size + (WORKSPACE_ALIGN - 1)) & Int64(-WORKSPACE_ALIGN)
            )
        return offsets

    def _region(self, workspace, offset, dtype, shape, stride):
        ptr = cute.make_ptr(
            dtype, workspace.iterator.toint() + offset, cute.AddressSpace.gmem, assumed_align=16
        )
        return cute.make_tensor(ptr, cute.make_layout(shape, stride=stride))

    @cute.jit
    def __call__(
        self,
        x,
        ab,
        conv_weight,
        conv_state,
        k_ring,
        state_indices,
        conv_state_indices,
        ring_start,
        hist_len,
        valid_len,
        bank_words,
        gate_params,
        workspace,
        state,
        out,
        diagnostic_u,
        u_ring,
        g_ring,
        seed,
        scale: Float32,
        items: Int32,
        heads: Int32,
        x_pitch: Int32,
        l2_prefetch_ahead: Int32,
        ab_offset: Int32,
        gate_prep_ctas: Int32,
        flush_min: Int32,
        stream,
        norm_z=None,
        norm_w=None,
    ):
        B, T, H = out.shape[0], self.tokens, self.heads
        offsets = self._region_offsets(B)
        q = self._region(workspace, offsets[0], Float16, (B, T, H, DK), (H * T * DK, DK, T * DK, 1))
        v = self._region(
            workspace,
            offsets[1],
            Float16,
            (B, T, H, NU, DV),
            (H * T * NU * DV, NU * DV, T * NU * DV, DV, 1),
        )
        log_alpha = self._region(workspace, offsets[2], Float32, (B, T, H), (T * H, H, 1))
        beta = self._region(
            workspace, offsets[3], Float32, (B, T, H, NU), (T * H * NU, H * NU, NU, 1)
        )

        def ptr(t, dtype, align=16, offset=0):
            return cute.make_ptr(
                dtype, t.iterator.toint() + offset, cute.AddressSpace.gmem, assumed_align=align
            )

        # gate_params: FP32 [2, H] = (A_log; dt_bias), so dt_bias starts at byte offset 4 H.
        gate_align = 8 if cutlass.const_expr(self.gate_vec) else 4
        self.conv_kernel(
            ptr(x, Int32),
            ptr(conv_weight, Int32),
            ptr(conv_state, Int32),
            ptr(q, Float16),
            ptr(k_ring, Float16),
            ptr(v, Float16),
            ptr(state_indices, Int32),
            ptr(conv_state_indices, Int32),
            ptr(ring_start, Int32),
            ptr(hist_len, Int32),
            ptr(valid_len, Int32),
            ptr(bank_words, Int32),
            scale,
            items,
            heads,
            x_pitch,
            l2_prefetch_ahead,
            ab_offset,
            ptr(gate_params, Float32, gate_align),
            ptr(gate_params, Float32, gate_align, 4 * H),
            ptr(log_alpha, Float32),
            ptr(beta, Float32),
            gate_prep_ctas,
            stream,
        )
        # The GDP's `ring_start` argument takes bank_words: the op passes ring_bank there on banked rings and ring_start
        # itself on canonical rings, where the GDP reads ring_start as its ring cursor (on banked rings it reads the
        # bank word).
        if cutlass.const_expr(self.norm_kernel is None):
            self.gdp_kernel(
                q,
                v,
                log_alpha,
                beta,
                state,
                state_indices,
                out,
                diagnostic_u,
                k_ring,
                u_ring,
                g_ring,
                hist_len,
                bank_words,
                valid_len,
                seed,
                flush_min,
                stream,
                norm_z,
                norm_w,
            )
        else:
            self.gdp_kernel(
                q,
                v,
                log_alpha,
                beta,
                state,
                state_indices,
                out,
                diagnostic_u,
                k_ring,
                u_ring,
                g_ring,
                hist_len,
                bank_words,
                valid_len,
                seed,
                flush_min,
                stream,
            )
            self.norm_kernel(out, norm_z, norm_w, valid_len, state_indices, stream)


_COMPILED = {}  # (conv key, GDP key, tensor and norm layouts, gate_vec, norm key) -> compiled SeparatePair
PAIR_POOL_ARGS = (
    3,
    4,
    13,
    16,
    17,
)  # conv_state, k_ring, state, u_ring, g_ring in SeparatePair's tensors
PAIR_BATCH_ARGS = (
    5,
    6,
    7,
    8,
    9,
    10,
    14,
    15,
)  # the [B, ...] tensors (state_indices .. bank_words, out, diagnostic_u)
PAIR_ROW_ARGS = (0, 1)  # the [B*T, ...] tensors: x, ab (and the norm's z)
WORKSPACE_ARG = 12
GATE_PARAMS_ARG = 11  # gate_params in SeparatePair's tensors


def pair_view_dims(norm_count):
    """host.run_time_views dims of SeparatePair's tensors plus the norm's (z, weight) when norm_count is 2: the pool
    slot counts, B, B*T and the workspace size run-time."""
    dims = [None] * (19 + norm_count)
    for i in PAIR_POOL_ARGS:
        dims[i] = "pool"
    for i in PAIR_BATCH_ARGS:
        dims[i] = "B"
    for i in PAIR_ROW_ARGS + ((19,) if norm_count else ()):
        dims[i] = "rows"
    dims[WORKSPACE_ARG] = "workspace"
    return dims


def prepare_pair(
    conv_key,
    conv_kernel,
    gdp_key,
    gdp_kernel,
    tensors,
    tokens,
    heads,
    gate_vec,
    arch,
    norm=(),
    norm_key=None,
    norm_kernel=None,
):
    """The compiled SeparatePair (TVM-FFI, env stream) for these kernels and tensors (SeparatePair.__call__ order;
    compiled on first use). gate_params (tensors[GATE_PARAMS_ARG]) is assumed 8-B aligned with gate_vec, else 4-B;
    every other tensor 16-B. norm: the gated norm's (z, weight), passed last (after flush_min) to the epilogue norm
    or, with norm_kernel (its compile key norm_key), to the standalone norm kernel. The workspace must hold
    workspace_layout(B, T, H)'s total (the op checks it)."""
    from .host import compile_ffi, env_stream, layout_key, run_time_views

    # Every shape, stride and dtype, except the run-time extents (host.run_time_views): the pool tensors' slot count, B
    # (dim 0 of the [B, ...] and [B*T, ...] tensors) and the workspace size. The kernels' keys carry the B-derived
    # choices (the conv's configuration, the GDP's batch plan, the standalone norm's lanes).
    dims = pair_view_dims(len(norm))
    key = (
        conv_key,
        gdp_key,
        tuple(
            layout_key(t, dims[i] is not None) + (t.dtype,)
            for i, t in enumerate(tuple(tensors) + tuple(norm))
        ),
        bool(gate_vec),
        norm_key,
    )
    if key not in _COMPILED:
        aligns = [16] * len(dims)
        aligns[GATE_PARAMS_ARG] = 8 if gate_vec else 4
        views = run_time_views(tuple(tensors) + tuple(norm), dims, aligns)
        _COMPILED[key] = compile_ffi(
            SeparatePair(conv_kernel, gdp_kernel, tokens, heads, gate_vec, norm_kernel),
            # Placeholder scalars (run-time arguments; their values are not compiled in):
            # scale, the 6 Int32 scalars (items .. gate_prep_ctas), flush_min.
            arch,
            *views[: len(tensors)],
            Float32(0.0),
            *(Int32(0) for _ in range(6)),
            Int32(9),
            env_stream(),
            *views[len(tensors) :],
            cache_key=("pair", key),
        )
    return _COMPILED[key]
