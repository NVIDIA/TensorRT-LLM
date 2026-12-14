# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Launch of the FlashInfer KDA prefill ops without re-validating what the caller already knows.

``trtllm::kda_prefill_conv`` and ``trtllm::kda_prefill_flashinfer`` check every operand on every
call (dtypes, shapes, contiguity, alignment, 32-bit offsets, storage aliasing) and derive their launch
constants from the operand layouts. Under ``TRTLLM_K3_CTX_HOST_TRIM`` (item ``KDA_LAUNCH``) the
prefill break calls the functions here instead. They run the same compiled kernels with the same
arguments, in the same order, but take the answers from verdicts that are

* computed once per (layer, operand layout signature) or once per (batch metadata plan), from the
  very expressions the ops evaluate; the signature holds every value those expressions read
  (dtype, shape, strides, device, base pointer, storage pointer), so equal signature = equal answer;
* never applied to what the break allocates itself: the Q/K/V the convolution returns are fresh,
  contiguous allocations, so the recurrence's checks on them cannot fail.

Whenever a verdict is negative, an operand falls outside what the verdict covers, or the CuTe
modules are unavailable, the function returns ``None`` before any launch and the caller runs the
unchanged op, which then raises or runs exactly as before.
"""

from __future__ import annotations

import math

import torch

_INT32_SPAN = 2**31


def _span(shape, strides) -> int:
    return sum((n - 1) * stride for n, stride in zip(shape, strides))


def _modules():
    """``(fused_prefill_conv, small-BH kernel module, flashinfer ops module)`` or ``None``."""
    mods = _MODULES.get("mods")
    if mods is None:
        try:
            import importlib

            mods = (
                importlib.import_module(
                    "tensorrt_llm._torch.cute_dsl_kernels.blackwell.kimi_k3_kda.fused_prefill_conv"
                ),
                importlib.import_module(
                    "tensorrt_llm._torch.cute_dsl_kernels.blackwell.kimi_k3_kda."
                    "kda_chunked_bt16_small_bh"
                ),
                importlib.import_module(
                    "tensorrt_llm._torch.custom_ops.cute_dsl_kimi_k3_flashinfer_ops"
                ),
            )
        except ImportError:
            mods = False
        _MODULES["mods"] = mods
    return mods or None


_MODULES: dict = {}
_DEVICE_INFO: dict = {}


def _device_info(device: torch.device) -> tuple[bool, int]:
    """``(is a supported SM, multiprocessor count)`` of ``device``; both are fixed per device."""
    info = _DEVICE_INFO.get(device)
    if info is None:
        info = (
            torch.cuda.get_device_capability(device) in ((10, 0), (10, 3), (10, 7)),
            torch.cuda.get_device_properties(device).multi_processor_count,
        )
        _DEVICE_INFO[device] = info
    return info


def convolve(mixer, src: torch.Tensor, plan, conv_state: torch.Tensor, max_seqlen):
    """``trtllm::kda_prefill_conv`` on the batch of ``plan``, or ``None`` to run the op itself."""
    mods = _modules()
    if mods is None or not plan.conv_ok or isinstance(max_seqlen, torch.Tensor):
        return None
    fpc = mods[0]
    weight = mixer._packed_conv_weight
    if src.ndim != 2 or src.device != plan.device or not src.is_cuda:
        return None
    tokens, cols = src.shape
    batch = plan.slot_indices.shape[0]
    if batch == 0 or batch > fpc.MAX_GRID_YZ or tokens == 0:
        return None
    # Everything the validation and the layout / specialization derivation read, except the token
    # count (checked arithmetically below) and the conv pool's slot count (a symbol of the kernel).
    # The weight and the conv pool are keyed on their own layout and storage as well, so a weight
    # reload or a ``.data`` swap that keeps the object invalidates the verdict.
    state_storage = conv_state.untyped_storage().data_ptr()
    key = (
        weight.dtype,
        weight.shape,
        weight.stride(),
        weight.data_ptr() & 15,
        weight.untyped_storage().data_ptr(),
        state_storage,
        src.dtype,
        cols,
        src.stride(),
        src.device,
        src.data_ptr() & 15,
        conv_state.dtype,
        conv_state.shape[1:],
        conv_state.stride(),
        conv_state.device,
        conv_state.data_ptr() & 15,
    )
    entry = mixer.__dict__.get("_k3_ctx_trim_conv")
    if entry is None or entry[0] != key or entry[1] is not weight:
        entry = (key, weight, _conv_verdict(fpc, src, weight, conv_state, plan, batch))
        mixer.__dict__["_k3_ctx_trim_conv"] = entry
    verdict = entry[2]
    if verdict is None:
        return None
    channels, heads, fn = verdict
    # The op checks these sums on every call; only the token count varies here. The outputs are
    # [1, T, H, 128] contiguous, so their largest offset is T * H * 128 - 1.
    if (tokens - 1) * src.stride(0) + (cols - 1) * src.stride(1) >= _INT32_SPAN:
        return None
    if tokens * heads * 128 - 1 >= _INT32_SPAN:
        return None
    # Disjointness of the written state from the source and the per-batch operands.
    if state_storage == src.untyped_storage().data_ptr() or state_storage in plan.conv_ptrs:
        return None
    shape = (1, tokens, heads, 128)
    q, k, v = (src.new_empty(shape) for _ in range(3))
    if (q.data_ptr() | k.data_ptr() | v.data_ptr()) & 15:
        return None  # the vector-store specialization of the verdict does not apply
    grid_y = fpc._grid_runs(tokens, batch, int(max_seqlen), channels, fpc.FORCE_L * fpc.FORCE_W)
    with torch.cuda.device(src.device):
        stream = fpc.cuda.CUstream(torch.cuda.current_stream(src.device).cuda_stream)
        fn(
            src,
            weight,
            conv_state,
            plan.cu_seqlens_conv,
            plan.slot_indices,
            plan.has_init_rows,
            q,
            k,
            v,
            grid_y,
            stream,
        )
    return q, k, v


def _conv_verdict(fpc, src, weight, conv_state, plan, batch):
    """``(channels, heads, compiled)`` when every layout check of ``fused_prefill_conv`` passes."""
    device = src.device
    if (
        weight.device != device
        or conv_state.device != device
        or src.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or conv_state.dtype != torch.bfloat16
    ):
        return None
    channels = weight.shape[0]
    if (
        weight.ndim != 2
        or weight.shape != (channels, 4)
        or channels % 384
        or channels // 384 == 0
        or src.shape[1] < channels
        or conv_state.ndim != 3
        or conv_state.shape[1:] != (channels, 3)
    ):
        return None
    if (
        weight.untyped_storage().data_ptr() == conv_state.untyped_storage().data_ptr()
        or _span(weight.shape, weight.stride()) >= _INT32_SPAN
        or _span(conv_state.shape[1:], conv_state.stride()[1:]) >= _INT32_SPAN
    ):
        return None
    heads = channels // 384
    # The outputs are fresh contiguous allocations: the same layout stands in for q, k and v.
    q = src.new_empty((1, src.shape[0], heads, 128))
    spec, _ = fpc._specialization(src, weight, conv_state, q, q, q, batch, 1)
    layouts = fpc._conv_layouts(
        src, weight, conv_state, plan.cu_seqlens_conv, plan.slot_indices, plan.has_init_rows, q, q, q
    )
    return channels, heads, fpc.compile_prefill_conv(device, layouts, *spec)


def recurrence(mixer, q, k, v, g, beta, ssm_pool, plan, a_log, dt_bias, mode, max_seqlen):
    """``trtllm::kda_prefill_flashinfer`` on the Small-BH route, or ``None`` to run the op itself.

    The caller has already established the pool verdict (dtype, strides, alignment, reset plan).
    """
    mods = _modules()
    if mods is None or not plan.fi_ok:
        return None
    sbh = mods[1]
    device = q.device
    heads = q.shape[2]
    n = plan.slot_indices.shape[0]
    tokens = q.shape[1]
    supported, sm_count = _device_info(device)
    if (
        not supported
        or mode != "auto"
        or ssm_pool.dtype != torch.bfloat16
        or tokens <= 1
        or 2 * n * heads > sm_count
        or device != plan.device
        or ssm_pool.ndim != 4
        or ssm_pool.shape[1:] != (heads, 128, 128)
    ):
        return None
    lower_bound = mixer.gate_lower_bound
    const = mixer.__dict__.get("_k3_ctx_trim_fi")
    if (
        const is None
        or const[0] is not a_log
        or const[1] is not dt_bias
        or const[2] != lower_bound
        or const[7] != a_log.data_ptr()
        or const[8] != dt_bias.data_ptr()
    ):
        ok = (
            math.isfinite(lower_bound)
            and lower_bound < 0
            and a_log.dtype == torch.float32
            and a_log.is_contiguous()
            and dt_bias.dtype == torch.float32
            and dt_bias.is_contiguous()
            and a_log.device == device
            and dt_bias.device == device
            and a_log.data_ptr() % 16 == 0
            and dt_bias.data_ptr() % 16 == 0
        )
        const = (
            a_log,
            dt_bias,
            lower_bound,
            ok,
            a_log.numel(),
            dt_bias.numel(),
            (a_log.untyped_storage().data_ptr(), dt_bias.untyped_storage().data_ptr()),
            a_log.data_ptr(),
            dt_bias.data_ptr(),
        )
        mixer.__dict__["_k3_ctx_trim_fi"] = const
    if not const[3] or const[4] != heads or const[5] != heads * 128:
        return None
    pool_storage = ssm_pool.untyped_storage().data_ptr()
    if pool_storage in plan.fi_ptrs or pool_storage in const[6]:
        return None
    if (
        q.ndim != 4
        or q.shape[0] != 1
        or q.shape[-1] != 128
        or any(
            t.shape != q.shape
            or t.dtype != torch.bfloat16
            or not t.is_contiguous()
            or t.device != device
            or t.data_ptr() % 16
            or t.untyped_storage().data_ptr() == pool_storage
            for t in (q, k, v, g)
        )
        or beta.shape != q.shape[:-1]
        or beta.dtype != torch.bfloat16
        or beta.device != device
        or beta.untyped_storage().data_ptr() == pool_storage
        or max_seqlen < 0
        or max_seqlen > tokens
    ):
        return None
    strided_beta_supported = (
        beta.stride(-1) == 1
        and beta.stride(1) >= heads
        and beta.stride(1) * beta.element_size() % 16 == 0
    )
    aligned_beta = beta if strided_beta_supported else beta.contiguous()
    if aligned_beta.data_ptr() % 16:
        aligned_beta = aligned_beta.clone(memory_format=torch.contiguous_format)
    output = torch.empty_like(q)
    with torch.cuda.device(device):
        sbh.chunk_kda_fwd(
            q[0],
            k[0],
            v[0],
            g[0],
            aligned_beta[0],
            dt_bias.reshape(heads, 128),
            a_log.reshape(heads),
            scale=mixer.head_k_dim**-0.5,
            gate_scale=lower_bound,
            gate_lower_bound=True,
            return_state=True,
            transpose_state=True,
            cu_seqlens=plan.cu_seqlens,
            max_seqlen=max_seqlen or tokens,
            output=output[0],
            state_input=ssm_pool,
            state_output=ssm_pool,
            state_indices=plan.slot_indices,
            max_active_clusters=sm_count,
        )
    return output
