# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the two-CTA FP32 KDA recurrence with the tray's fixed tensor strides."""

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import torch

from tensorrt_llm._torch.custom_ops.cute_dsl_kimi_k3_kda_mtp_ops import (
    _beta_cache_assumed_align,
    _from_dlpack_arg,
    _layout_key,
    _require_stride_layout,
    _try_flatten_args,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm.kda_mtp_decode_2cta import (
    run_kda_decode_mtp_2cta,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm.kda_mtp_decode_v2 import (
    _verify_operands_ok,
)

_compiled = {}


def try_tray_verify(*, num_spec, scale, lower_bound, onorm_eps, **tensors):
    """Specialize the strides of the projections, state and replay buffers without caching pointers."""
    q, k, v = (tensors[name] for name in ("x_q", "x_k", "x_v"))
    _, rows, heads, width = q.shape
    if (heads, width) != (96, 128) or not 48 <= rows <= 256 or not 4 <= num_spec <= 7:
        return None
    slots = tensors["ssm_state_indices"]
    if slots.numel() * (num_spec + 1) != rows:
        return None
    state = tensors["recurrent_state"]
    flat, state_view, q_view, k_view, v_view = _try_flatten_args(
        recurrent_state=state,
        x_q=q,
        x_k=k,
        x_v=v,
        T_total=rows,
        H=heads,
        HV=heads,
        K=width,
        V=width,
    )
    wq, wk, wv = (tensors[name] for name in ("w_q", "w_k", "w_v"))
    conv = tuple(tensors[name] for name in ("cs_q", "cs_k", "cs_v"))
    k_cache, g_cache, v_cache = (tensors[name] for name in ("k_cache", "g_cache", "v_cache"))
    gate, norm_gate = tensors["g"], tensors["onorm_g"]
    if not _verify_operands_ok(
        w_q=wq,
        w_k=wk,
        w_v=wv,
        state=state_view,
        projections=(q, k, v),
        rows=(q_view, k_view, v_view, gate, norm_gate, k_cache, g_cache, v_cache),
        conv_caches=conv,
        g_cache=g_cache,
    ):
        return None
    tensors["num_accepted_tokens"] = tensors["num_accepted_tokens"].to(torch.int32)
    out = torch.empty_like(v, memory_format=torch.contiguous_format)
    _require_stride_layout(
        **tensors,
        out=out,
        replay_state_indices=None,
        cu_seqlens=None,
        H=heads,
        HV=heads,
        K=width,
        V=width,
        W=4,
        num_spec=num_spec,
        T_total=rows,
        packed_token_layout=True,
        fuse_output_norm=True,
        quantize_output=False,
    )
    operands = (
        state_view,
        q_view,
        k_view,
        v_view,
        wq,
        wk,
        wv,
        *conv,
        tensors["A_log"],
        gate,
        tensors["dt_bias"],
        tensors["beta"],
        norm_gate,
        tensors["onorm_weight"],
        out,
        k_cache,
        g_cache,
        v_cache,
    )
    args = [(t, 16) for t in operands]
    beta_cache = tensors["beta_cache"]
    args.extend(
        (
            (beta_cache, _beta_cache_assumed_align(beta_cache)),
            (slots, 4),
            (tensors["num_accepted_tokens"], 4),
        )
    )
    layouts = tuple(_layout_key(t, assumed_align=align) for t, align in args)
    key = (q.device, layouts, flat, num_spec, scale, lower_bound, onorm_eps)
    views = [_from_dlpack_arg(t, assumed_align=align) for t, align in args]
    stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    if key not in _compiled:
        _compiled[key] = cute.compile(
            run_kda_decode_mtp_2cta,
            *views,
            slots.numel(),
            scale=scale,
            HV=heads,
            K=width,
            V=width,
            NUM_SPEC=num_spec,
            KERNEL_WIDTH=4,
            lower_bound=lower_bound,
            onorm_eps=onorm_eps,
            USE_FLAT_LAYOUT=flat,
            PDL=True,
            S0_EVICT_LAST=True,
            ACCEPTED_REPLAY_ONLY=True,
            stream=stream,
            options="--ptxas-options=-O1",
        )
    _compiled[key](*views, slots.numel(), stream)
    return out
