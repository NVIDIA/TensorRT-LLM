# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine side of ``context_gen_fmha``: a context FMHA library with a kernel seam, and how a
layer's FMHA manager is made to hand it an armed call.

``Dep8ContextFmha`` is the engine's ``FlashInferTrtllmGenFmha`` (the paged-KV phased library
the TRTLLM backend selects on sm100 / sm103; its public availability list leaves sm107 out)
with ``run_context`` written as three steps: the kernel choice's ``prepare`` (for the
generation route, the engine's own ``thop.trtllm_gen_context_preprocess`` call, copied
argument for argument from ``FlashInferTrtllmGenFmha.run_context``), the choice's ``attend``
in place of that method's ``flashinfer.prefill.trtllm_batch_context_with_kv_cache`` call,
and ``thop.trtllm_gen_context_postprocess`` (copied likewise). Its workspace sizing, multi-CTA
counter buffer and the phase split are the engine's (inherited). It is never selected through
the public path (``_is_supported`` is False) and serves context calls only.

``Dep8FmhaManager`` is the layer's ``FmhaManager`` re-classed: ``select`` returns the library
while a call is armed (``route.LayerContextFmha.armed``) and the manager's own selection
otherwise. The re-class happens at the first armed call, on the manager the backend holds
then (the backend builds its manager when its quantization is finalized, after the target's
construct hook), and is idempotent.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Optional

import torch

from tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen import (
    FlashInferTrtllmGenFmha,
)
from tensorrt_llm._torch.attention.backends.fmha.manager import FmhaManager
from tensorrt_llm._torch.attention.backends.fmha.utils import (
    get_attention_chunk_size,
    get_bmm1_scale,
)
from tensorrt_llm.bindings.internal import thop
from tensorrt_llm.quantization.mode import QuantMode

from ...dispatch import TAG
from . import capture as _capture


@dataclasses.dataclass
class Prepared:
    """What a kernel choice's ``prepare`` hands its ``attend``: the call's queries, the
    layer's pool view and page table, the scale words and the call's lengths."""

    q: torch.Tensor
    kv_pool: torch.Tensor
    block_tables: torch.Tensor
    bmm1_scale: Optional[torch.Tensor]
    bmm2_scale: Optional[torch.Tensor]
    fmha_workspace: torch.Tensor
    cu_q_seqlens: torch.Tensor
    cu_kv_seqlens: torch.Tensor
    max_q_len: int
    max_kv_len: int
    window_left: int
    fp8_context_fmha: bool


def engine_context_preprocess(lib: "Dep8ContextFmha", params: Any) -> Prepared:
    """The engine's context preprocess of one context call: appends the call's K/V to the paged
    cache, writes the e4m3 queries and the scale words, builds the pool view and page table.
    The call is ``FlashInferTrtllmGenFmha.run_context``'s, argument for argument."""
    attention_input = params.qkv_input if params.qkv_input is not None else params.query_input
    if attention_input is None:
        raise RuntimeError("trtllm-gen context requires QKV or query input.")
    attn = params.attn
    meta = params.meta
    fwd = params.fwd
    rope_params = attn.rope_params
    bmm1_scale_static = get_bmm1_scale(attn)
    attention_chunk_size = get_attention_chunk_size(attn)
    output = fwd.output
    fp8_context_fmha = lib._use_fp8_context_fmha(output, fwd.attention_input_type)
    (
        q_processed,
        kv_pool,
        block_tables,
        kv_scale_pool,
        bmm1_scale,
        bmm2_scale,
        fmha_workspace,
        cu_q_seqlens,
        cu_kv_seqlens,
        max_q_len,
        max_kv_len,
        window_left,
    ) = thop.trtllm_gen_context_preprocess(
        attention_input,  # qkv_input (also accepts Q-only input for cached KV)
        params.workspace,  # workspace
        params.sequence_lengths,  # sequence_lengths
        params.context_lengths,  # context_lengths
        meta.kv_cache_block_offsets,  # kv_cache_block_offsets
        meta.host_kv_cache_pool_pointers,  # host_kv_cache_pool_pointers
        meta.host_kv_cache_pool_mapping,  # host_kv_cache_pool_mapping
        fwd.kv_scale_orig_quant,  # kv_scale_orig_quant
        fwd.kv_scale_quant_orig,  # kv_scale_quant_orig
        fwd.out_scale,  # attention_output_orig_quant
        attn.rotary_inv_freq,  # rotary_inv_freq
        attn.rotary_cos_sin,  # rotary_cos_sin
        fwd.mrope_rotary_cos_sin,  # mrope_rotary_cos_sin
        attn.local_layer_idx,  # layer_idx
        attn.num_heads,  # num_heads
        attn.num_kv_heads,  # num_kv_heads
        attn.head_dim,  # head_size
        params.tokens_per_block,  # tokens_per_block
        fwd.mask_type,  # mask_type
        attn.quant_mode,  # kv_cache_quant_mode
        params.max_attention_window_size,  # max_attention_window_size
        params.cyclic_attention_window_size,  # cyclic_attention_window_size
        params.num_tokens,  # num_tokens
        params.batch_size,  # batch_size
        params.input_seq_length,  # input_seq_length
        params.max_past_kv_length,  # max_past_kv_length
        rope_params.dim,  # rotary_embedding_dim
        rope_params.theta,  # rotary_embedding_base
        int(rope_params.scale_type),  # rotary_embedding_scale_type
        rope_params.scale,  # rotary_embedding_scale
        rope_params.max_positions,  # rotary_embedding_max_positions
        attn.position_embedding_type,  # position_embedding_type
        bmm1_scale_static,  # bmm1_scale
        1.0,  # bmm2_scale
        attention_chunk_size,  # attention_chunk_size
        fp8_context_fmha,  # fp8_context_fmha
        meta.use_paged_context_fmha,  # paged_context_fmha
        attn.is_mla_enable,  # is_mla_enable
        lib._multi_processor_count,  # multi_processor_count
        params.total_num_blocks,  # total_num_blocks
        params.kv_factor,  # kv_factor
        True,  # need_build_kv_cache_metadata
        fwd.cross_kv,  # cross_kv
        params.is_cross,  # is_cross
    )
    if kv_scale_pool is not None or QuantMode(attn.quant_mode).has_fp4_kv_cache():
        raise RuntimeError(
            f"{TAG} dep8 context_gen_fmha: an FP4 KV cache reached the context route"
        )
    if fp8_context_fmha:
        q_processed = (
            q_processed.view(torch.uint8)
            .flatten()[: params.num_tokens * attn.num_heads * attn.head_dim]
            .view(torch.float8_e4m3fn)
            .view(params.num_tokens, attn.num_heads, attn.head_dim)
        )
    return Prepared(
        q=q_processed,
        kv_pool=kv_pool,
        block_tables=block_tables,
        bmm1_scale=bmm1_scale,
        bmm2_scale=bmm2_scale,
        fmha_workspace=fmha_workspace,
        cu_q_seqlens=cu_q_seqlens,
        cu_kv_seqlens=cu_kv_seqlens,
        max_q_len=int(max_q_len),
        max_kv_len=int(max_kv_len),
        window_left=int(window_left),
        fp8_context_fmha=fp8_context_fmha,
    )


def engine_context_postprocess(lib: "Dep8ContextFmha", params: Any) -> None:
    """The engine's context postprocess, ``FlashInferTrtllmGenFmha.run_context``'s call."""
    attention_input = params.qkv_input if params.qkv_input is not None else params.query_input
    attn = params.attn
    meta = params.meta
    fwd = params.fwd
    rope_params = attn.rope_params
    fp8_context_fmha = lib._use_fp8_context_fmha(fwd.output, fwd.attention_input_type)
    thop.trtllm_gen_context_postprocess(
        attention_input,  # qkv_input
        params.workspace,  # workspace
        params.sequence_lengths,  # sequence_lengths
        params.context_lengths,  # context_lengths
        meta.kv_cache_block_offsets,  # kv_cache_block_offsets
        meta.host_kv_cache_pool_pointers,  # host_kv_cache_pool_pointers
        meta.host_kv_cache_pool_mapping,  # host_kv_cache_pool_mapping
        fwd.kv_scale_orig_quant,  # kv_scale_orig_quant
        fwd.kv_scale_quant_orig,  # kv_scale_quant_orig
        fwd.out_scale,  # attention_output_orig_quant
        attn.rotary_cos_sin,  # rotary_cos_sin
        fwd.mrope_rotary_cos_sin,  # mrope_rotary_cos_sin
        attn.local_layer_idx,  # layer_idx
        attn.num_heads,  # num_heads
        attn.num_kv_heads,  # num_kv_heads
        attn.head_dim,  # head_size
        params.tokens_per_block,  # tokens_per_block
        fwd.mask_type,  # mask_type
        attn.quant_mode,  # kv_cache_quant_mode
        params.max_attention_window_size,  # max_attention_window_size
        params.cyclic_attention_window_size,  # cyclic_attention_window_size
        params.num_tokens,  # num_tokens
        params.batch_size,  # batch_size
        params.input_seq_length,  # input_seq_length
        params.max_past_kv_length,  # max_past_kv_length
        rope_params.dim,  # rotary_embedding_dim
        rope_params.theta,  # rotary_embedding_base
        int(rope_params.scale_type),  # rotary_embedding_scale_type
        rope_params.scale,  # rotary_embedding_scale
        rope_params.max_positions,  # rotary_embedding_max_positions
        attn.position_embedding_type,  # position_embedding_type
        get_bmm1_scale(attn),  # bmm1_scale
        fp8_context_fmha,  # fp8_context_fmha
        meta.use_paged_context_fmha,  # paged_context_fmha
        attn.is_mla_enable,  # is_mla_enable
        get_attention_chunk_size(attn),  # attention_chunk_size
        lib._multi_processor_count,  # multi_processor_count
    )


class GenRouteKernel:
    """The generation-kernel route: the engine's context preprocess, then
    ``ops/attention/context_gen_fmha`` on its operands (the trtllm-gen generation kernel through
    flashinfer's entry) with a per-device scratch workspace for the multi-CTA-KV partials."""

    name = "gen_route"

    def __init__(self, op: Any) -> None:
        self.op = op
        #: The multi-CTA-KV scratch per device (allocated at the first call, never inside a
        #: capture: the route declines inside one).
        self._scratch: Dict[torch.device, torch.Tensor] = {}

    def scratch(self, device: torch.device) -> torch.Tensor:
        from ...ops.attention.context_gen_fmha import scratch_bytes

        buffer = self._scratch.get(device)
        if buffer is None:
            sms = torch.cuda.get_device_properties(device).multi_processor_count
            buffer = torch.empty(scratch_bytes(sms), dtype=torch.uint8, device=device)
            self._scratch[device] = buffer
        return buffer

    def prepare(self, lib: "Dep8ContextFmha", params: Any) -> Prepared:
        return engine_context_preprocess(lib, params)

    def attend(self, lib: "Dep8ContextFmha", params: Any, prepared: Prepared) -> None:
        if (
            not prepared.fp8_context_fmha
            or prepared.bmm1_scale is None
            or prepared.bmm2_scale is None
            or prepared.window_left != -1
        ):
            raise RuntimeError(
                f"{TAG} dep8 context_gen_fmha: the generation route takes FP8 context attention "
                f"without a window (fp8 {prepared.fp8_context_fmha}, window_left {prepared.window_left})"
            )
        self.op(
            prepared.q,
            prepared.kv_pool,
            prepared.block_tables,
            params.sequence_lengths,
            prepared.cu_q_seqlens,
            prepared.max_q_len,
            prepared.max_kv_len,
            prepared.bmm1_scale,
            prepared.bmm2_scale,
            self.scratch(prepared.q.device),
            lib._get_multi_ctas_kv_counter_buffer(),
            params.output,
            lib._enable_pdl,
        )


class Dep8ContextFmha(FlashInferTrtllmGenFmha):
    """The engine's flashinfer trtllm-gen library with its context FMHA call replaced by the
    armed kernel choice; context calls only; never selected through the public path."""

    #: The kernel choice of the armed call (``route.LayerContextFmha.armed``); None otherwise.
    d8_kernel: Any = None
    #: Context calls run (eager; ``armed`` checks it moved by one).
    d8_calls: int = 0

    def _is_supported(self, q, k, v, metadata, forward_args, *, phase=None) -> bool:
        return False

    def run_context(self, params) -> None:
        kernel = self.d8_kernel
        if kernel is None:
            raise RuntimeError(f"{TAG} dep8 context_gen_fmha: the context library ran unarmed")
        if params.is_cross:
            raise RuntimeError(
                f"{TAG} dep8 context_gen_fmha: cross attention reached the context route"
            )
        prepared = kernel.prepare(self, params)
        # Served-operand capture (MUSESPARK_OPEN_DEP8_ATTN_CAPTURE; off by default)
        if _capture.CAPTURE is not None:
            _capture.CAPTURE.maybe(int(params.attn.local_layer_idx), prepared)
        kernel.attend(self, params, prepared)
        engine_context_postprocess(self, params)
        self.d8_calls += 1

    def run_generation(self, params) -> None:
        raise RuntimeError(
            f"{TAG} dep8 context_gen_fmha: a generation phase reached the context route"
        )


class Dep8FmhaManager(FmhaManager):
    """A layer's FMHA manager that hands an armed call to the layer's ``Dep8ContextFmha``."""

    #: The layer's context library (set by ``arm_manager``).
    d8_lib: Optional[Dep8ContextFmha] = None
    #: The layer's verify-step generation library (``global_verify_split_kv``'s ``arm_verify``; armed while its
    #: ``d8_call`` is set).
    d8_verify_lib: Any = None

    def select(self, attn, q, k, v, metadata, forward_args):
        verify = self.d8_verify_lib
        if verify is not None and verify.d8_call is not None:
            return verify
        lib = self.d8_lib
        if lib is not None and lib.d8_kernel is not None:
            return lib
        return super().select(attn, q, k, v, metadata, forward_args)


def arm_manager(backend: Any) -> Dep8ContextFmha:
    """Re-class ``backend``'s FMHA manager (idempotent) and give it a context library; returns the
    library.

    Raises:
        RuntimeError: before the backend has a manager (weights not created).
        TypeError: if the manager is neither the engine's ``FmhaManager`` nor already this class.
    """
    manager = getattr(backend, "_fmha_manager", None)
    if manager is None:
        raise RuntimeError(
            f"{TAG} dep8 context_gen_fmha: the backend has no FMHA manager yet (its quantization is "
            "set when the weights are created)"
        )
    if type(manager) is FmhaManager:
        manager.__class__ = Dep8FmhaManager
    elif type(manager) is not Dep8FmhaManager:
        raise TypeError(
            f"{TAG} dep8 context_gen_fmha: unexpected FMHA manager {type(manager).__name__}"
        )
    lib = manager.d8_lib
    if lib is None or lib.attn is not backend:
        lib = Dep8ContextFmha(backend)
        manager.d8_lib = lib
    return lib


def missing_engine_entries() -> Optional[str]:
    """What the image lacks for this route, or None: the fused context preprocess / postprocess
    bindings and flashinfer's trtllm-gen generation entry with variable query lengths, the log2
    scale word and a caller's multi-CTA-KV counter buffer."""
    import inspect

    missing = FlashInferTrtllmGenFmha._missing_fused_nanobind_ops()
    if missing:
        return "the thop binding lacks " + ", ".join(missing)
    try:
        import flashinfer.decode as decode
    except Exception as error:  # an import error or a broken toolchain alike
        return f"flashinfer.decode does not import ({error!r})"
    entry = getattr(decode, "trtllm_batch_decode_with_kv_cache", None)
    if entry is None:
        return "flashinfer.decode has no trtllm_batch_decode_with_kv_cache"
    names = set(inspect.signature(entry).parameters)
    wanted = {
        "max_q_len",
        "cum_seq_lens_q",
        "bmm1_scale_log2",
        "multi_ctas_kv_counter_buffer",
        "uses_shared_paged_kv_idx",
        "q_len_per_req",
    }
    if not wanted <= names:
        return "flashinfer's trtllm_batch_decode_with_kv_cache lacks " + ", ".join(
            sorted(wanted - names)
        )
    return None


def warm_module() -> None:
    """Build and load flashinfer's trtllm-gen FMHA module (its JIT launcher and the cubin index),
    so the first routed call does not; idempotent (flashinfer caches it)."""
    import flashinfer.decode as decode

    decode.get_trtllm_gen_fmha_module()
