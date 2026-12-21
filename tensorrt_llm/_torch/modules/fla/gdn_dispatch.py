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
"""Kernel dispatch layer for Gated DeltaNet (GDN).

Resolves all GDN backend capabilities and environment variables once at init,
exposes explicit convention flags (``prefill_g_is_linear``), and routes the four
GDN forward stages:

  * ``conv_prefill`` — fused or unfused prefill causal conv + post-conv prep
  * ``prefill_scan`` — in-forward split, indexed direct SM100, or chunked scan
  * ``decode_recurrent`` — 32-byte alignment check + FlashInfer T=1 or Triton
  * ``verify`` — unified 5-mode speculative target verification via ``GDNVerifyMode``
"""

from __future__ import annotations

import functools
import importlib
import math
import os
import types
from typing import Any, Callable, Literal, Optional

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.modules.fla._flashinfer_compat import (
    get_bf16_state_decode_compat,
    get_current_sm_version,
    is_flashinfer_prefill_available,
    is_gdn_cute_target_compatible,
)
from tensorrt_llm._torch.modules.fla.cached_replay import (
    fused_recurrent_gated_delta_rule_cached_replay_update,
)
from tensorrt_llm._torch.modules.fla.chunk import (
    chunk_gated_delta_rule as triton_chunk_gated_delta_rule,
)
from tensorrt_llm._torch.modules.fla.flashinfer_cached_replay import flashinfer_cached_replay_update
from tensorrt_llm._torch.modules.fla.flashinfer_chunk import (
    chunk_gated_delta_rule as flashinfer_chunk_gated_delta_rule,
)
from tensorrt_llm._torch.modules.fla.flashinfer_chunk import chunk_gated_delta_rule_indexed_direct
from tensorrt_llm._torch.modules.fla.fused_recurrent import fused_recurrent_gated_delta_rule_update
from tensorrt_llm._torch.modules.fla.fused_sigmoid_gating_recurrent import (
    _FI_GDN_MAX_MTP_T,
    _flashinfer_gdn_decode,
    _flashinfer_gdn_verify,
    flashinfer_gdn_decode_t1,
    triton_fused_sigmoid_gating_delta_rule_update,
)
from tensorrt_llm._torch.modules.fla.gdn_infra import (
    _PackedPostConv,
    _prefill_scratch,
    fused_gdn_gating,
)
from tensorrt_llm._torch.modules.fla.gdn_metadata import GDNVerifyMode, InforwardSnapshotSplit
from tensorrt_llm._torch.modules.mamba.causal_conv1d import causal_conv1d_fn, causal_conv1d_update
from tensorrt_llm._torch.modules.mamba.causal_conv1d_triton import (
    causal_conv1d_update as causal_conv1d_update_triton,
)
from tensorrt_llm._torch.modules.mamba.fuse_elementwise_ops import (
    extract_transpose_prefill_slice,
    fused_gdn_post_conv,
    pack_gdn_decode_qkv,
)
from tensorrt_llm._torch.modules.mamba.fused_gdn_conv import fused_gdn_conv_post_conv
from tensorrt_llm._torch.modules.mamba.gdn_inforward_split import (
    gather_tail_tokens,
    scatter_tail,
    split_core_ok,
    split_state_rows,
)
from tensorrt_llm._torch.modules.mamba.gdn_prefill_conv import (
    gdn_prefill_conv_eligible,
    gdn_prefill_conv_post,
    gdn_prefill_conv_supported,
)
from tensorrt_llm._utils import (
    is_flashinfer_gdn_decode_supported_arch,
    is_flashinfer_gdn_prefill_supported_arch,
    is_sm_100f,
)
from tensorrt_llm.logger import logger

if IS_CUTLASS_DSL_AVAILABLE:
    from tensorrt_llm._torch.custom_ops.cute_dsl_gdn_mtp_replay import gdn_mtp_replay
else:
    gdn_mtp_replay = None


def _load_optional_blackwell_module(module_name: str) -> Optional[types.ModuleType]:
    """Import one optional Blackwell kernel module and return None on failure."""
    full_name = f"tensorrt_llm._torch.kernels.blackwell.{module_name}"
    try:
        return importlib.import_module(full_name)
    except (ImportError, RuntimeError) as exc:
        logger.warning_once(
            f"Optional Blackwell GDN kernel module {full_name!r} unavailable: {exc}",
            key=f"gdn_blackwell_mod_{module_name}",
        )
        return None


@functools.lru_cache(maxsize=1)
def _get_gdn_verify_tcgen05_mod() -> Optional[types.ModuleType]:
    return _load_optional_blackwell_module("gdn_verify_tcgen05")


@functools.lru_cache(maxsize=1)
def _get_resident_fp8_gemm_mod() -> Optional[types.ModuleType]:
    return _load_optional_blackwell_module("resident_fp8_gemm")


@functools.lru_cache(maxsize=1)
def _get_inproj_ba_splitk_mod() -> Optional[types.ModuleType]:
    return _load_optional_blackwell_module("inproj_ba_splitk")


# Upper bound for each of the two persistent FlashInfer prefill state buffers.
_PREFILL_STATE_WORKSPACE_BYTES = 32 * 2**20

# Packed prefill tokens per iteration up to which the main scan pins FlashInfer's
# plain chunked kernel (use_cp=False) on Hopper/Blackwell datacenter GPUs.
_GDN_PREFILL_CP_MIN_TOKENS = 4096


def inforward_split_prefill_core(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    split: InforwardSnapshotSplit,
    stage_ssm: torch.Tensor,
    output: Optional[torch.Tensor],
    *,
    chunk_fn: Callable[..., tuple[torch.Tensor, Optional[torch.Tensor]]],
    g_is_linear: bool,
    fused_copies: bool = False,
    use_cp: Optional[Literal["auto"] | bool] = None,
) -> torch.Tensor:
    """Run chunked GDN prefill for a context-only batch with in-forward snapshots.

    Computes the first pass up to each planned snapshot point ``P`` into live
    state slots, then recomputes the split tails from ``P`` and writes final
    prompt-end states to ``stage_ssm``.
    """
    extra_kwargs = {"use_cp": use_cp} if use_cp is not None else {}
    initial = ssm_states.index_select(0, split.gather)
    core_out, final = chunk_fn(
        q=query,
        k=key,
        v=value,
        g=g,
        beta=beta,
        initial_state=initial,
        output_final_state=True,
        cu_seqlens=split.cu,
        head_first=False,
        use_qk_l2norm_in_kernel=False,
        output=output,
        g_is_linear=g_is_linear,
        **extra_kwargs,
    )
    assert final is not None
    final = final.to(ssm_states.dtype)
    tail = split.tail_tok
    fused = fused_copies and split_core_ok(
        query, key, value, g, beta, final, ssm_states, stage_ssm, core_out
    )
    if fused:
        tail_initial = split_state_rows(final, ssm_states, split)
        tail_q, tail_k, tail_v, tail_g, tail_beta = gather_tail_tokens(
            query, key, value, g, beta, split
        )
    else:
        ssm_states.index_copy_(0, split.live, final.index_select(0, split.main_rows))
        tail_q, tail_k, tail_v, tail_g, tail_beta = (
            x.index_select(1, tail) for x in (query, key, value, g, beta)
        )
        tail_initial = final.index_select(0, split.split_rows)
    tail_out, tail_final = chunk_fn(
        q=tail_q,
        k=tail_k,
        v=tail_v,
        g=tail_g,
        beta=tail_beta,
        initial_state=tail_initial,
        output_final_state=True,
        cu_seqlens=split.cu_tail,
        head_first=False,
        use_qk_l2norm_in_kernel=False,
        g_is_linear=g_is_linear,
        **extra_kwargs,
    )
    assert tail_final is not None
    tail_final = tail_final.to(stage_ssm.dtype)
    tail_out = tail_out.to(core_out.dtype)
    if not (fused and scatter_tail(tail_final, stage_ssm, tail_out, core_out, split)):
        stage_ssm.index_copy_(0, split.stage_rows, tail_final)
        core_out[0].index_copy_(0, tail, tail_out[0])
    return core_out


class GDNKernelDispatch:
    """Single-point backend selector and forward router for ``Qwen3NextGatedDeltaNet``.

    Resolves all GDN environment variables and GPU/FlashInfer capabilities once
    at construction time so hot forward paths execute zero ``os.getenv`` calls,
    zero dynamic imports, and zero ``__module__`` introspection.
    """

    __slots__ = (
        "head_k_dim",
        "head_v_dim",
        "num_k_heads_per_tp",
        "num_v_heads_per_tp",
        "key_dim_per_tp",
        "conv_dim_per_tp",
        "conv_kernel_size",
        "activation",
        "scale",
        "use_flashinfer_prefill",
        "prefill_g_is_linear",
        "prefill_graphable",
        "prefill_needs_state_workspace",
        "prefill_indexed_state_io",
        "prefill_plain_pin_applies",
        "prefill_chunk_fn",
        "disable_flashinfer_gdn",
        "disable_flashinfer_gdn_verify",
        "flashinfer_decode_eligible",
        "flashinfer_decode_direct_eligible",
        "flashinfer_verify_eligible",
        "token_major_conv",
        "fused_conv_post_conv",
        "fused_prefill_conv",
        "fused_split_copies",
        "force_deterministic",
    )

    def __init__(
        self,
        *,
        head_k_dim: int,
        head_v_dim: int,
        num_k_heads_per_tp: int,
        num_v_heads_per_tp: int,
        conv_dim_per_tp: int,
        conv_kernel_size: int,
        activation: str,
        fused_prefill: bool = False,
    ) -> None:
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.num_k_heads_per_tp = num_k_heads_per_tp
        self.num_v_heads_per_tp = num_v_heads_per_tp
        self.key_dim_per_tp = head_k_dim * num_k_heads_per_tp
        self.conv_dim_per_tp = conv_dim_per_tp
        self.conv_kernel_size = conv_kernel_size
        self.activation = activation
        self.scale = head_k_dim**-0.5

        # Resolve all 7 GDN env vars once at init (preserving exact names and defaults).
        prefill_env = os.getenv("TLLM_USE_FLASHINFER_GDN_PREFILL", "1") == "1"
        self.force_deterministic = os.getenv("FORCE_DETERMINISTIC", "0") == "1"
        self.disable_flashinfer_gdn = (
            os.environ.get("TRTLLM_FLA_DISABLE_FLASHINFER_GDN", "0") == "1"
        )
        self.disable_flashinfer_gdn_verify = (
            os.environ.get("TRTLLM_FLA_DISABLE_FLASHINFER_GDN_VERIFY", "0") == "1"
        )
        self.token_major_conv = os.environ.get("TRTLLM_MAMBA_TOKEN_MAJOR_CONV", "1") == "1"
        self.fused_conv_post_conv = os.environ.get("TRTLLM_GDN_FUSED_CONV", "0") == "1"
        self.prefill_indexed_state_io = (
            os.environ.get("TLLM_GDN_PREFILL_INDEXED_STATE_IO", "1") == "1"
        )

        # Resolve GPU architecture and FlashInfer capabilities once for the active device.
        sm_version = get_current_sm_version()
        prefill_arch_ok = is_flashinfer_gdn_prefill_supported_arch(sm_version)
        decode_arch_ok = is_flashinfer_gdn_decode_supported_arch(sm_version)
        sm100f = is_sm_100f(sm_version)
        head_128 = head_k_dim == 128 and head_v_dim == 128

        self.use_flashinfer_prefill = (
            prefill_env
            and prefill_arch_ok
            and head_128
            and is_flashinfer_prefill_available(sm_version)
        )
        self.prefill_g_is_linear = self.use_flashinfer_prefill
        self.prefill_graphable = self.use_flashinfer_prefill
        self.prefill_needs_state_workspace = self.use_flashinfer_prefill and not sm100f
        self.prefill_plain_pin_applies = decode_arch_ok
        self.prefill_chunk_fn = (
            flashinfer_chunk_gated_delta_rule
            if self.use_flashinfer_prefill
            else triton_chunk_gated_delta_rule
        )

        fi_decode_compat = (
            get_bf16_state_decode_compat()
            if not self.disable_flashinfer_gdn
            and decode_arch_ok
            and head_128
            and is_gdn_cute_target_compatible(sm_version)
            else None
        )
        self.flashinfer_decode_eligible = (
            fi_decode_compat is not None and fi_decode_compat.available
        )
        self.flashinfer_decode_direct_eligible = self.flashinfer_decode_eligible
        self.flashinfer_verify_eligible = (
            self.flashinfer_decode_eligible and not self.disable_flashinfer_gdn_verify
        )

        self.fused_split_copies = fused_prefill
        self.fused_prefill_conv = fused_prefill and gdn_prefill_conv_supported(
            head_k_dim,
            head_v_dim,
            conv_kernel_size,
            activation,
            conv_dim_per_tp,
            num_k_heads_per_tp,
        )

        logger.info_once(
            "GDNKernelDispatch resolved: "
            f"prefill={'flashinfer' if self.use_flashinfer_prefill else 'triton'} "
            f"(g_linear={self.prefill_g_is_linear}, indexed_io={self.prefill_indexed_state_io}, "
            f"workspace={self.prefill_needs_state_workspace}), "
            f"decode_eligible={'flashinfer_bf16' if self.flashinfer_decode_eligible else 'triton'} "
            f"(wide_vec={fi_decode_compat.wide_vec_available if fi_decode_compat is not None else False}), "
            f"verify_intermediate_eligible={'flashinfer_bf16' if self.flashinfer_verify_eligible else 'triton'}, "
            f"conv=(token_major={self.token_major_conv}, "
            f"fused_conv_post={self.fused_conv_post_conv}, "
            f"fused_prefill_conv={self.fused_prefill_conv}), "
            f"deterministic={self.force_deterministic}",
            key="gdn_kernel_dispatch_config",
        )

    # ------------------------------------------------------------------
    # Optional Blackwell kernel module loaders
    # ------------------------------------------------------------------

    @staticmethod
    def verify_tcgen05_supported(tokens: int, hv: int, hk: int, *, fp8_out: bool = True) -> bool:
        mod = _get_gdn_verify_tcgen05_mod()
        if mod is None:
            return False
        return bool(mod.gdn_verify_tcgen05_supported(tokens, hv, hk, fp8_out=fp8_out))

    @staticmethod
    def compile_verify_tcgen05(tokens: int, hv: int, hk: int) -> None:
        mod = _get_gdn_verify_tcgen05_mod()
        if mod is not None:
            mod.compile_gdn_verify_tcgen05(tokens, hv, hk)

    @staticmethod
    def get_verify_tcgen05_fn() -> Optional[Callable[..., torch.Tensor]]:
        mod = _get_gdn_verify_tcgen05_mod()
        if mod is None:
            return None
        return mod.gdn_verify_tcgen05

    @staticmethod
    def get_resident_fp8_gemm_mod() -> Optional[types.ModuleType]:
        return _get_resident_fp8_gemm_mod()

    @staticmethod
    def get_inproj_ba_splitk_mod() -> Optional[types.ModuleType]:
        return _get_inproj_ba_splitk_mod()

    # ------------------------------------------------------------------
    # Workspace helpers
    # ------------------------------------------------------------------

    @staticmethod
    def prefill_state_workspace_capacity(state_tail_shape: tuple[int, ...]) -> int:
        """Return max sequence states fitting in the bounded FP32 prefill workspace."""
        state_bytes = math.prod(state_tail_shape) * torch.float32.itemsize
        return max(1, _PREFILL_STATE_WORKSPACE_BYTES // state_bytes)

    def get_prefill_state_workspace(
        self, model_config: Any, attn_metadata: Any, ssm_states: torch.Tensor
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """Reserve bounded prefill state scratch on first use and reuse across layers."""
        if not self.prefill_needs_state_workspace:
            return None
        key = (ssm_states.device, ssm_states.shape[1:])
        workspaces = model_config.extra_attrs.setdefault("gdn_state_workspaces", {})
        workspace = workspaces.get(key)
        capacity = min(
            attn_metadata.max_num_sequences or attn_metadata.max_num_requests,
            attn_metadata.max_num_tokens,
            self.prefill_state_workspace_capacity(tuple(ssm_states.shape[1:])),
        )
        if workspace is None or workspace[0].shape[0] < capacity:
            state_in = torch.empty(
                (capacity, *ssm_states.shape[1:]), dtype=torch.float32, device=ssm_states.device
            )
            workspace = workspaces[key] = (state_in, torch.empty_like(state_in))
        return workspace

    # ------------------------------------------------------------------
    # Stage 1: Convolution (prefill & standard decode)
    # ------------------------------------------------------------------

    def can_use_fused_prefill_conv(
        self,
        *,
        num_decode_tokens: int,
        mixed_qkv: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_states: torch.Tensor,
        query_start_loc: torch.Tensor,
        cache_indices: torch.Tensor,
        has_initial_states: torch.Tensor,
    ) -> bool:
        """Return whether context-only prefill can run ``gdn_prefill_conv_post``."""
        return (
            num_decode_tokens == 0
            and self.fused_prefill_conv
            and not self.force_deterministic
            and gdn_prefill_conv_eligible(
                mixed_qkv,
                conv_weight,
                conv_states,
                query_start_loc,
                cache_indices,
                has_initial_states,
            )
        )

    def _run_causal_conv_prefill(
        self,
        mixed_qkv_p: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_bias: Optional[torch.Tensor],
        conv_states: torch.Tensor,
        has_initial_state: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
    ) -> torch.Tensor:
        if self.token_major_conv and mixed_qkv_p.stride(1) == 1:
            num_tokens, width = mixed_qkv_p.shape
            out = _prefill_scratch().conv_out(
                width, num_tokens, mixed_qkv_p.dtype, mixed_qkv_p.device
            )
            return causal_conv1d_fn(
                mixed_qkv_p.t(),
                conv_weight,
                conv_bias,
                activation=self.activation,
                conv_states=conv_states,
                has_initial_state=has_initial_state,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                out=out.t(),
            )
        num_tokens, width = mixed_qkv_p.shape
        x_t_buf = _prefill_scratch().conv_input(
            width, num_tokens, mixed_qkv_p.dtype, mixed_qkv_p.device
        )
        x_t = extract_transpose_prefill_slice(
            mixed_qkv_p, num_tokens, 0, width, out=x_t_buf, check=False
        )
        return causal_conv1d_fn(
            x_t,
            conv_weight,
            conv_bias,
            activation=self.activation,
            conv_states=conv_states,
            has_initial_state=has_initial_state,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
        )

    def conv_prefill(
        self,
        *,
        mixed_qkv: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_bias: Optional[torch.Tensor],
        conv_states: torch.Tensor,
        has_initial_state: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        g_linear: bool,
        use_fused_prefill_conv: bool = False,
        beta_dtype: torch.dtype = torch.float32,
        scratch: bool = True,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[_PackedPostConv],
    ]:
        """Run prefill causal convolution and post-conv gate/L2-norm preparation."""
        num_tokens = mixed_qkv.shape[0]
        if use_fused_prefill_conv:
            if not scratch or beta_dtype != torch.float32:
                raise ValueError(
                    "Fused GDN prefill convolution requires scratch=True and FP32 beta"
                )
            shape = (
                num_tokens,
                self.num_k_heads_per_tp,
                self.head_k_dim,
                self.num_v_heads_per_tp,
                self.head_v_dim,
                mixed_qkv.dtype,
                mixed_qkv.device,
            )
            buffers = _prefill_scratch()
            log_g = (
                buffers.log_gate(num_tokens, self.num_v_heads_per_tp, mixed_qkv.device)
                if g_linear
                else None
            )
            q, k, v, g, beta = buffers.post_conv(*shape)
            packed = buffers.post_conv_packed(*shape)
            gdn_prefill_conv_post(
                mixed_qkv,
                conv_weight,
                conv_bias,
                conv_states,
                query_start_loc,
                cache_indices,
                has_initial_state,
                a,
                b,
                A_log,
                dt_bias,
                self.num_k_heads_per_tp,
                self.head_k_dim,
                self.num_v_heads_per_tp,
                self.head_v_dim,
                activation=self.activation,
                alpha_out=g if g_linear else None,
                out=(q, k, v, log_g if g_linear else g, beta),
            )
            return q, k, v, g, beta, packed

        out = packed = None
        if scratch:
            shape_with_beta = (
                num_tokens,
                self.num_k_heads_per_tp,
                self.head_k_dim,
                self.num_v_heads_per_tp,
                self.head_v_dim,
                mixed_qkv.dtype,
                mixed_qkv.device,
                beta_dtype,
            )
            buffers = _prefill_scratch()
            out = buffers.post_conv(*shape_with_beta)
            packed = buffers.post_conv_packed(*shape_with_beta)

        heads = (
            self.num_k_heads_per_tp,
            self.head_k_dim,
            self.num_v_heads_per_tp,
            self.head_v_dim,
        )
        if (
            self.fused_conv_post_conv
            and self.activation in ("silu", "swish")
            and mixed_qkv.stride(1) == 1
            and not self.force_deterministic
        ):
            q, k, v, g, beta = fused_gdn_conv_post_conv(
                mixed_qkv,
                conv_weight,
                conv_bias,
                conv_states,
                query_start_loc,
                cache_indices,
                has_initial_state,
                a,
                b,
                A_log,
                dt_bias,
                *heads,
                beta_dtype=beta_dtype,
                g_linear=g_linear,
                out=out,
                check=False,
            )
        else:
            conv_out = self._run_causal_conv_prefill(
                mixed_qkv,
                conv_weight,
                conv_bias,
                conv_states,
                has_initial_state,
                cache_indices,
                query_start_loc,
            )
            q, k, v, g, beta = fused_gdn_post_conv(
                conv_out,
                None,
                a,
                b,
                A_log,
                dt_bias,
                *heads,
                beta_dtype=beta_dtype,
                g_linear=g_linear,
                out=out,
                check=False,
            )
        return q, k, v, g, beta, packed

    def conv_decode(
        self,
        mixed_qkv: torch.Tensor,
        conv_states: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_bias: Optional[torch.Tensor],
        cache_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Run standard one-token causal conv1d update."""
        return causal_conv1d_update(
            mixed_qkv,
            conv_states,
            conv_weight,
            conv_bias,
            self.activation,
            conv_state_indices=cache_indices,
        )

    # ------------------------------------------------------------------
    # Stage 2: Prefill scan
    # ------------------------------------------------------------------

    def _prefill_use_cp(self, num_prefill_tokens: int) -> Literal["auto", False]:
        if num_prefill_tokens > _GDN_PREFILL_CP_MIN_TOKENS or not self.prefill_plain_pin_applies:
            return "auto"
        return False

    def _run_chunk_scan(
        self,
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        initial_state_indices: torch.Tensor,
        cu_seqlens: torch.Tensor,
        output: Optional[torch.Tensor],
        g_is_linear: bool,
        use_cp: Literal["auto"] | bool = "auto",
        state_workspace: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        cu_seqlens_cpu: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.use_flashinfer_prefill:
            return self.prefill_chunk_fn(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=initial_state,
                initial_state_indices=initial_state_indices,
                inplace_indexed_state_update=True,
                output_final_state=False,
                cu_seqlens=cu_seqlens,
                head_first=False,
                use_qk_l2norm_in_kernel=False,
                output=output,
                g_is_linear=g_is_linear,
                use_cp=use_cp,
                indexed_state_io=self.prefill_indexed_state_io,
                state_workspace=state_workspace,
                cu_seqlens_cpu=cu_seqlens_cpu if state_workspace is not None else None,
            )
        return self.prefill_chunk_fn(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            inplace_indexed_state_update=True,
            output_final_state=False,
            cu_seqlens=cu_seqlens,
            head_first=False,
            use_qk_l2norm_in_kernel=False,
            output=output,
            g_is_linear=g_is_linear,
        )

    def prefill_scan(
        self,
        *,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        ssm_states: torch.Tensor,
        state_indices: torch.Tensor,
        cu_seqlens: torch.Tensor,
        num_prefill_tokens: int,
        output: Optional[torch.Tensor],
        g_linear: bool,
        packed: Optional[_PackedPostConv] = None,
        state_workspace: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        cu_seqlens_cpu: Optional[torch.Tensor] = None,
        inforward_split: Optional[InforwardSnapshotSplit] = None,
        stage_ssm: Optional[torch.Tensor] = None,
        pin_plain_kernel: bool = True,
    ) -> torch.Tensor:
        """Run GDN prefill scan via in-forward split, SM100 indexed direct, or chunked path."""
        if inforward_split is not None:
            assert stage_ssm is not None
            split_use_cp = (
                False if self.force_deterministic and self.use_flashinfer_prefill else None
            )
            return inforward_split_prefill_core(
                query,
                key,
                value,
                g,
                beta,
                ssm_states,
                inforward_split,
                stage_ssm,
                output,
                g_is_linear=g_linear,
                fused_copies=self.fused_split_copies,
                chunk_fn=self.prefill_chunk_fn,
                use_cp=split_use_cp,
            )

        if self.force_deterministic:
            use_cp: Literal["auto"] | bool = False
        else:
            use_cp = self._prefill_use_cp(num_prefill_tokens) if pin_plain_kernel else "auto"
        if (
            self.use_flashinfer_prefill
            and packed is not None
            and g_linear
            and use_cp is False
            and self.prefill_indexed_state_io
            and not self.prefill_needs_state_workspace
        ):
            q3, k3, v3, g2, beta2 = packed
            if output is None:
                output = q3.new_empty(1, q3.shape[0], max(q3.shape[1], v3.shape[1]), q3.shape[2])
            if chunk_gated_delta_rule_indexed_direct(
                q3,
                k3,
                v3,
                g2,
                beta2,
                output.squeeze(0),
                cu_seqlens,
                ssm_states,
                state_indices,
                scale=self.scale,
                indexed_state_io=self.prefill_indexed_state_io,
            ):
                return output

        core_attn_out, _ = self._run_chunk_scan(
            q=query,
            k=key,
            v=value,
            g=g,
            beta=beta,
            initial_state=ssm_states,
            initial_state_indices=state_indices,
            cu_seqlens=cu_seqlens,
            output=output,
            g_is_linear=g_linear,
            use_cp=use_cp,
            state_workspace=state_workspace,
            cu_seqlens_cpu=cu_seqlens_cpu,
        )
        return core_attn_out

    # ------------------------------------------------------------------
    # Stage 3: Standard T=1 decode recurrent update
    # ------------------------------------------------------------------

    def decode_recurrent(
        self,
        *,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        state_indices: torch.Tensor,
        cu_seqlens_long: Optional[torch.Tensor],
        output: Optional[torch.Tensor] = None,
        prefer_direct_launch: bool = False,
    ) -> torch.Tensor:
        """Run one-token GDN decode update via FlashInfer direct/wrapper or Triton.

        Absorbs 32-byte alignment checks for the direct ``flashinfer_gdn_decode_t1``
        fast path and performs zero hot-path environment reads.
        """
        n = mixed_qkv.shape[0]
        kd = self.key_dim_per_tp
        hk, dk, hv, dv = (
            self.num_k_heads_per_tp,
            self.head_k_dim,
            self.num_v_heads_per_tp,
            self.head_v_dim,
        )
        eff_dtype = output.dtype if output is not None else mixed_qkv.dtype
        fi_ready = (
            self.flashinfer_decode_eligible
            and ssm_states is not None
            and ssm_states.dtype == torch.bfloat16
            and mixed_qkv.dtype == torch.bfloat16
            and eff_dtype == torch.bfloat16
            and n > 0
            and cu_seqlens_long is not None
            and (len(cu_seqlens_long) - 1) == n
        )
        if (
            prefer_direct_launch
            and fi_ready
            and self.flashinfer_decode_direct_eligible
            and output is not None
            and state_indices.dtype == torch.int32
            and a.data_ptr() % 32 == 0
            and b.data_ptr() % 32 == 0
            and state_indices.data_ptr() % 32 == 0
        ):
            flashinfer_gdn_decode_t1(
                A_log,
                dt_bias,
                mixed_qkv[:, :kd].view(n, 1, hk, dk),
                mixed_qkv[:, kd : 2 * kd].view(n, 1, hk, dk),
                mixed_qkv[:, 2 * kd :].view(n, 1, hv, dv),
                a.view(n, 1, hv),
                b.view(n, 1, hv),
                ssm_states,
                state_indices,
                output.view(n, 1, hv, dv),
                self.scale,
            )
            return output

        query = mixed_qkv[..., :kd].view(1, n, hk, dk)
        key = mixed_qkv[..., kd : 2 * kd].view(1, n, hk, dk)
        value = mixed_qkv[..., 2 * kd :].view(1, n, hv, dv)
        if fi_ready:
            return _flashinfer_gdn_decode(
                A_log=A_log,
                a=a,
                dt_bias=dt_bias,
                softplus_beta=1.0,
                softplus_threshold=20.0,
                q=query,
                k=key,
                v=value,
                b=b,
                initial_state_source=ssm_states,
                initial_state_indices=state_indices,
                scale=self.scale,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_seqlens_long,
                output=output,
            )

        return triton_fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=query,
            k=key,
            v=value,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=state_indices,
            scale=self.scale,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            cu_seqlens=cu_seqlens_long,
            output=output,
        )

    # ------------------------------------------------------------------
    # Stage 4: Unified 5-mode speculative target verification
    # ------------------------------------------------------------------

    def _can_use_flashinfer_verify(
        self,
        ssm_states: Optional[torch.Tensor],
        draft_token_num: int,
        input_dtype: torch.dtype = torch.bfloat16,
        output_dtype: Optional[torch.dtype] = None,
    ) -> bool:
        eff_out_dtype = input_dtype if output_dtype is None else output_dtype
        return (
            self.flashinfer_verify_eligible
            and ssm_states is not None
            and ssm_states.dtype == torch.bfloat16
            and input_dtype == torch.bfloat16
            and eff_out_dtype == torch.bfloat16
            and 1 <= draft_token_num <= _FI_GDN_MAX_MTP_T
        )

    def _run_mtp_replay(
        self,
        *,
        raw_x: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_bias: Optional[torch.Tensor],
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        state_indices: torch.Tensor,
        replay_indices: torch.Tensor,
        num_decodes: int,
        draft_token_num: int,
        replay_metadata: Any,
        layer_cache: Any,
        is_dummy: torch.Tensor,
        output: Optional[torch.Tensor],
    ) -> torch.Tensor:
        assert draft_token_num == replay_metadata.replay_step_width, (
            "GDN replay does not support dynamic draft length: "
            f"{draft_token_num} != {replay_metadata.replay_step_width}"
        )
        if gdn_mtp_replay is None:
            raise RuntimeError("GDN MTP replay requires CUTLASS DSL")
        if conv_bias is not None or self.activation not in ("silu", "swish"):
            raise RuntimeError("GDN MTP replay requires a bias-free SiLU Conv4")
        if output is None:
            output = raw_x.new_empty(
                num_decodes, draft_token_num, self.num_v_heads_per_tp, self.head_v_dim
            )
        row_stride = raw_x.stride(0)
        gdn_mtp_replay(
            raw_x=raw_x.as_strided(
                (num_decodes, draft_token_num, self.conv_dim_per_tp),
                (draft_token_num * row_stride, row_stride, 1),
            ),
            conv_weight=conv_weight,
            conv_state=conv_states,
            b=b,
            a=a,
            checkpoint=ssm_states,
            state_indices=state_indices[:num_decodes],
            replay_indices=replay_indices[:num_decodes],
            is_dummy=is_dummy,
            history_u=layer_cache.old_x,
            history_k=layer_cache.old_B,
            history_G=layer_cache.old_dt,
            history_len=layer_cache.prev_num_accepted_tokens,
            A_log=A_log,
            dt_bias=dt_bias,
            output=output,
            candidate_x=layer_cache.intermediate_conv_window[:num_decodes],
        )
        return output

    def _run_cached_or_ring_replay(
        self,
        *,
        verify_mode: GDNVerifyMode,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        state_indices: torch.Tensor,
        replay_indices: Optional[torch.Tensor],
        num_decodes: int,
        draft_token_num: int,
        replay_metadata: Any,
        layer_cache: Any,
        replay_work_items: Optional[torch.Tensor],
        replay_n_writes: Optional[torch.Tensor],
        output_d: Optional[torch.Tensor],
        packed_qkv: Optional[torch.Tensor],
        use_all_layer_commit: bool,
    ) -> torch.Tensor:
        if draft_token_num != replay_metadata.replay_step_width:
            raise RuntimeError(
                "GDN replay does not support dynamic draft length yet: "
                f"{draft_token_num} != {replay_metadata.replay_step_width}"
            )
        if draft_token_num > 8 or replay_metadata.replay_history_size > 16:
            raise RuntimeError(
                "GDN cached replay requires draft_token_num <= 8 and replay_history_size <= 16."
            )
        state_idx = state_indices[:num_decodes]
        replay_idx = state_idx if replay_indices is None else replay_indices[:num_decodes]
        if verify_mode is GDNVerifyMode.FLASHINFER_RING_REPLAY:
            slots = replay_idx.long()
            return flashinfer_cached_replay_update(
                q=query,
                k=key,
                v=value,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                ssm_states=ssm_states,
                state_indices=state_idx,
                k_ring=layer_cache.k_ring,
                u_ring=layer_cache.u_ring,
                g_ring=layer_cache.g_ring,
                hist_len=layer_cache.prev_num_accepted_tokens[slots],
                cache_base=layer_cache.cache_base[slots],
                history_size=replay_metadata.replay_history_size,
                output=output_d,
            )
        return fused_recurrent_gated_delta_rule_cached_replay_update(
            q=query,
            k=key,
            v=value,
            g=a,
            beta=b,
            A_log=A_log,
            dt_bias=dt_bias,
            launch_with_pdl=True,
            ssm_states=ssm_states,
            state_indices=state_idx,
            old_u=layer_cache.old_x,
            old_k=layer_cache.old_B,
            old_G=layer_cache.old_dt,
            old_beta=layer_cache.old_dA_cumsum,
            cache_buf_idx=layer_cache.cache_buf_idx,
            prev_num_accepted_tokens=layer_cache.prev_num_accepted_tokens,
            history_size=replay_metadata.replay_history_size,
            replay_work_items=replay_work_items,
            n_writes=replay_n_writes,
            use_qk_l2norm_in_kernel=True,
            packed_qkv=packed_qkv,
            use_all_layer_commit=use_all_layer_commit,
            output=output_d,
            replay_indices=replay_idx,
        )

    def verify(
        self,
        *,
        verify_mode: GDNVerifyMode,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_bias: Optional[torch.Tensor],
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        state_indices: torch.Tensor,
        num_decodes: int,
        draft_token_num: int,
        intermediate_conv_states: Optional[torch.Tensor],
        intermediate_ssm_states: Optional[torch.Tensor],
        intermediate_state_indices: Optional[torch.Tensor],
        replay_metadata: Any = None,
        layer_cache: Any = None,
        replay_indices: Optional[torch.Tensor] = None,
        replay_is_dummy: Optional[torch.Tensor] = None,
        replay_work_items: Optional[torch.Tensor] = None,
        replay_n_writes: Optional[torch.Tensor] = None,
        use_cached_replay_all_layer_commit: bool = False,
        output: Optional[torch.Tensor] = None,
        pdl_wait: bool = False,
        pack_decode_qkv: bool = False,
    ) -> torch.Tensor:
        """Route all 5 GDN speculative target-verify modes through one entry point.

        Modes covered:
          1. ``GDNVerifyMode.MTP_REPLAY`` (CUTLASS DSL fused Conv4 + replay)
          2. ``GDNVerifyMode.FLASHINFER_RING_REPLAY`` (conv1d + FlashInfer 32-row ring)
          3. ``GDNVerifyMode.CACHED_REPLAY`` (conv1d + Triton cached replay)
          4. ``GDNVerifyMode.INTERMEDIATE`` (FlashInfer MTP bf16-state kernel)
          5. ``GDNVerifyMode.INTERMEDIATE`` (Triton recurrent fallback)

        Returns ``[1, num_decodes * draft_token_num, num_v_heads_per_tp, head_v_dim]``.
        """
        num_decode_tokens = num_decodes * draft_token_num
        assert num_decodes > 0, f"GDN verify requires num_decodes > 0, got {num_decodes}"
        assert mixed_qkv.shape[0] == num_decode_tokens, (
            f"GDN verify expected {num_decode_tokens} mixed_qkv rows "
            f"(num_decodes={num_decodes}, draft_token_num={draft_token_num}), "
            f"got {mixed_qkv.shape[0]}"
        )
        assert a.shape[0] == num_decode_tokens, (
            f"GDN verify expected {num_decode_tokens} gate-a rows, got {a.shape[0]}"
        )
        assert b.shape[0] == num_decode_tokens, (
            f"GDN verify expected {num_decode_tokens} gate-b rows, got {b.shape[0]}"
        )
        assert intermediate_conv_states is not None, (
            "GDN verify requires intermediate_conv_states buffer"
        )

        hk = self.num_k_heads_per_tp
        hv = self.num_v_heads_per_tp
        dk = self.head_k_dim
        dv = self.head_v_dim
        output_d = output.view(num_decodes, draft_token_num, hv, dv) if output is not None else None

        # Mode 1: GDN MTP replay runs Conv4 + replay in one fused launch on raw_x.
        if verify_mode is GDNVerifyMode.MTP_REPLAY:
            assert replay_indices is not None and replay_is_dummy is not None
            return self._run_mtp_replay(
                raw_x=mixed_qkv,
                b=b,
                a=a,
                conv_weight=conv_weight,
                conv_bias=conv_bias,
                conv_states=conv_states,
                ssm_states=ssm_states,
                A_log=A_log,
                dt_bias=dt_bias,
                state_indices=state_indices,
                replay_indices=replay_indices,
                num_decodes=num_decodes,
                draft_token_num=draft_token_num,
                replay_metadata=replay_metadata,
                layer_cache=layer_cache,
                is_dummy=replay_is_dummy,
                output=output_d,
            ).reshape(1, num_decode_tokens, hv, dv)

        # Modes 2-5 run the verify conv1d update with intermediate window writes first.
        use_replay = verify_mode in (
            GDNVerifyMode.CACHED_REPLAY,
            GDNVerifyMode.FLASHINFER_RING_REPLAY,
        )
        state_idx = (
            state_indices if state_indices.shape[0] == num_decodes else state_indices[:num_decodes]
        )
        mixed_qkv_conv = causal_conv1d_update_triton(
            mixed_qkv.reshape(num_decodes, draft_token_num, -1).transpose(1, 2),
            conv_states,
            conv_weight,
            conv_bias,
            self.activation,
            conv_state_indices=state_idx,
            intermediate_conv_window=intermediate_conv_states,
            intermediate_state_indices=intermediate_state_indices,
            launch_dependent_kernels=use_replay,
            launch_with_pdl_wait=use_replay and pdl_wait,
            hoist_x=True,
        )
        mixed_qkv_flat = mixed_qkv_conv.transpose(1, 2).reshape(num_decode_tokens, -1)

        if pack_decode_qkv and verify_mode is not GDNVerifyMode.FLASHINFER_RING_REPLAY:
            query, key, value = pack_gdn_decode_qkv(mixed_qkv_flat, hk, dk, hv, dv)
            packed_qkv_arg = None
        else:
            kd = self.key_dim_per_tp
            query = mixed_qkv_flat[..., :kd]
            key = mixed_qkv_flat[..., kd : kd * 2]
            value = mixed_qkv_flat[..., kd * 2 :]
            packed_qkv_arg = mixed_qkv_flat if not pack_decode_qkv else None

        query = query.reshape(num_decodes, draft_token_num, hk, dk)
        key = key.reshape(num_decodes, draft_token_num, hk, dk)
        value = value.reshape(num_decodes, draft_token_num, hv, dv)
        a_bat = a.reshape(num_decodes, draft_token_num, -1)
        b_bat = b.reshape(num_decodes, draft_token_num, -1)

        # Modes 2 & 3: FlashInfer ring replay or Triton cached replay.
        if use_replay:
            return self._run_cached_or_ring_replay(
                verify_mode=verify_mode,
                query=query,
                key=key,
                value=value,
                a=a_bat,
                b=b_bat,
                A_log=A_log,
                dt_bias=dt_bias,
                ssm_states=ssm_states,
                state_indices=state_idx,
                replay_indices=replay_indices,
                num_decodes=num_decodes,
                draft_token_num=draft_token_num,
                replay_metadata=replay_metadata,
                layer_cache=layer_cache,
                replay_work_items=replay_work_items,
                replay_n_writes=replay_n_writes,
                output_d=output_d,
                packed_qkv=packed_qkv_arg,
                use_all_layer_commit=use_cached_replay_all_layer_commit,
            ).reshape(1, num_decode_tokens, hv, dv)

        # Mode 4: FlashInfer MTP bf16-state verify with intermediate states.
        assert intermediate_ssm_states is not None
        if self._can_use_flashinfer_verify(
            ssm_states,
            draft_token_num,
            input_dtype=query.dtype,
            output_dtype=output_d.dtype if output_d is not None else None,
        ):
            return _flashinfer_gdn_verify(
                A_log=A_log,
                a=a_bat,
                dt_bias=dt_bias,
                softplus_beta=1.0,
                softplus_threshold=20.0,
                q=query,
                k=key,
                v=value,
                b=b_bat,
                initial_state_source=ssm_states,
                initial_state_indices=state_idx,
                intermediate_states_buffer=intermediate_ssm_states[:num_decodes],
                scale=self.scale,
                use_qk_l2norm_in_kernel=True,
                output=output_d,
            ).reshape(1, num_decode_tokens, hv, dv)

        # Mode 5: Triton recurrent verify fallback with intermediate states.
        beta_d = b_bat.sigmoid()
        g_d = fused_gdn_gating(
            A_log,
            a_bat.view(num_decode_tokens, -1),
            dt_bias,
        ).reshape(num_decodes, draft_token_num, -1)
        recurrent_state_source = ssm_states[state_idx]
        attn_out = fused_recurrent_gated_delta_rule_update(
            q=query,
            k=key,
            v=value,
            g=g_d,
            beta=beta_d,
            initial_state_source=recurrent_state_source,
            initial_state_indices=intermediate_state_indices,
            use_qk_l2norm_in_kernel=True,
            disable_state_update=True,
            intermediate_states_buffer=intermediate_ssm_states,
            cache_steps=draft_token_num,
            output=output_d,
        )
        return attn_out.view(1, num_decode_tokens, hv, dv)
