# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import functools
import os
import weakref
from typing import Optional

import torch
from einops import rearrange, repeat
from flashinfer.mamba import selective_state_update as selective_state_update_fi
from torch import nn

from tensorrt_llm._torch.modules.mamba.mamba2_metadata import Mamba2Metadata
from tensorrt_llm._torch.modules.multi_stream_utils import \
    maybe_execute_in_parallel
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ...attention.backends import AttentionMetadata
from ...model_config import ModelConfig
from ...peft.lora.layer import LoraLayer, LoraModuleType
from ...pyexecutor.breakable_cuda_graph import (eager_on_graph,
                                                is_in_breakable_cuda_graph)
from ...speculative import SpecMetadata
from ...utils import get_model_extra_attrs, is_torch_compiling
from ..linear import Linear, TensorParallelMode
from .causal_conv1d import causal_conv1d_fn, causal_conv1d_update
from .causal_conv1d_triton import \
    causal_conv1d_update as causal_conv1d_update_triton
from .fuse_elementwise_ops import (extract_transpose_xbc_prefill,
                                   fused_split_rearrange_after_conv1d)
from .gdn_multi_snapshot import gather_conv_snapshot_windows
from .layernorm_gated import RMSNorm as RMSNormGated
from .layernorm_gated import fused_gated_rmsnorm_quant_shape_ok
from .replay_selective_state_update import replay_selective_state_update
from .selective_state_update import \
    selective_state_update as selective_state_update_native
from .selective_state_update import selective_state_update_mtp_ssm_cache_trtllm
from .ssd_combined import mamba_chunk_scan_combined


def _extract_mamba2_extra_attrs(layer_idx: str):
    extra_attrs = get_model_extra_attrs()
    assert extra_attrs is not None, "Model extra attrs is not set"

    metadata_ref = extra_attrs.get("attention_metadata", None)
    assert metadata_ref is not None, "Attention metadata is not set"
    metadata = metadata_ref()
    assert isinstance(metadata, AttentionMetadata)

    mamba2_layers = extra_attrs.get("mamba2_layers", None)
    assert mamba2_layers is not None, "Mamba2 layer is not registered"
    layer_ref = mamba2_layers.get(layer_idx, None)
    assert layer_ref is not None, \
        f"Cannot find Mamba2 layer for layer {layer_idx}"
    mamba_layer = layer_ref()
    assert isinstance(mamba_layer, Mamba2Mixer)

    return metadata, mamba_layer, extra_attrs.get("spec_metadata", None)


@torch.library.custom_op("trtllm::mamba2_custom_op_inplace",
                         mutates_args=("ssm_out", ))
def mamba2_custom_op_inplace(zxbcdt: torch.Tensor, layer_idx: str,
                             ssm_out: torch.Tensor) -> None:
    # Piecewise boundary op (mirror of trtllm::gdn_custom_op_inplace): the
    # whole conv+SSM core runs eagerly inside one opaque node, so the traced
    # graph never reads batch-composition ints (num_ctx_tokens/num_decodes
    # would otherwise specialize a dynamo variant per composition, which
    # exhausts the recompile limit and hard-fails under fullgraph=True) and
    # every surrounding piece stays uniform in the num_tokens dim.
    attn_metadata, mamba_layer, spec_metadata = _extract_mamba2_extra_attrs(
        layer_idx)
    mamba_layer.forward_core(zxbcdt, attn_metadata,
                             attn_metadata.mamba_metadata, spec_metadata,
                             ssm_out)


maybe_bcg_mamba2_custom_op_inplace = eager_on_graph(mamba2_custom_op_inplace)


@torch.library.custom_op("trtllm::flashinfer_selective_state_update",
                         mutates_args=("state", "out"),
                         device_types="cuda")
def _flashinfer_selective_state_update_op(
        state: torch.Tensor,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
        out: torch.Tensor,
        dt_bias: Optional[torch.Tensor] = None,
        dt_softplus: bool = False,
        state_batch_indices: Optional[torch.Tensor] = None,
        rand_seed: Optional[torch.Tensor] = None,
        philox_rounds: int = 10) -> None:
    # Opaque wrapper for the torch.compile path: flashinfer resolves its JIT
    # module inside the Python call (torch.cuda.device_count() and friends),
    # which dynamo cannot trace; the resulting graph break sits inside the
    # decoder-layer loop, so dynamo skips the whole forward frame and the
    # piecewise backend then fails on child frames that carry no
    # input_ids/inputs_embeds placeholder.
    # Contract notes: the op is void (remove_copy_for_mutates_args indexes
    # every getitem user into the inplace_info map, so a real return value
    # would KeyError at index 0), and `out` must be a plain intermediate,
    # not a view of the caller's preallocated buffer (mutable view args are
    # not handled by the rewrite).
    kwargs = {}
    if rand_seed is not None:
        kwargs["rand_seed"] = rand_seed
        kwargs["philox_rounds"] = philox_rounds
    selective_state_update_fi(state,
                              x,
                              dt,
                              A,
                              B,
                              C,
                              D,
                              z=None,
                              dt_bias=dt_bias,
                              dt_softplus=dt_softplus,
                              state_batch_indices=state_batch_indices,
                              out=out,
                              **kwargs)


@_flashinfer_selective_state_update_op.register_fake
def _(state,
      x,
      dt,
      A,
      B,
      C,
      D,
      out,
      dt_bias=None,
      dt_softplus=False,
      state_batch_indices=None,
      rand_seed=None,
      philox_rounds=10) -> None:
    return None


class Mamba2Mixer(nn.Module):

    def __init__(
        self,
        *,
        d_model: int,
        d_state: int,
        d_conv: int,
        nheads: int,
        n_groups: int,
        head_dim: int,
        chunk_size: int,
        layer_idx: int,
        bias: bool = False,
        conv_bias: bool = True,
        delta_rank: int = 0,
        delta_softplus: bool = True,
        remove_padding: bool = True,
        apply_silu: bool = True,
        rms_norm_eps: float = 1e-5,
        dtype: torch.dtype | None = None,
        config: ModelConfig | None = None,
        use_custom_cublas_mm: bool = False,
    ):
        super().__init__()

        # Register into the model's extra attrs so the mamba2 boundary custom
        # op can recover this module (and the live metadata) from just a
        # layer-idx string while the surrounding forward is traced.
        self.layer_idx_str = str(layer_idx)
        self.register_to_config = False
        if config is not None:
            if "mamba2_layers" not in config.extra_attrs:
                config.extra_attrs["mamba2_layers"] = {}
            suffix = 0
            while self.layer_idx_str in config.extra_attrs["mamba2_layers"]:
                self.layer_idx_str = str(layer_idx) + f"_{suffix}"
                suffix += 1
            config.extra_attrs["mamba2_layers"][self.layer_idx_str] = \
                weakref.ref(self)
            self.register_to_config = True

        config = config or ModelConfig()

        if config.mapping.enable_attention_dp:
            self.mapping = Mapping(
                world_size=config.mapping.pp_size,
                tp_size=1,
                pp_size=config.mapping.pp_size,
                rank=config.mapping.rank,
                gpus_per_node=config.mapping.gpus_per_node,
                enable_attention_dp=True,
            )
            tp_size = 1
        else:
            self.mapping = config.mapping
            tp_size = config.mapping.tp_size

        d_inner = head_dim * nheads
        d_in_proj = 2 * d_inner + 2 * n_groups * d_state + nheads
        conv_dim = d_inner + 2 * n_groups * d_state

        # TP
        self.tp_conv_dim = conv_dim // tp_size
        self.tp_d_inner = d_inner // tp_size
        self.tp_nheads = nheads // tp_size
        self.tp_ngroups = n_groups // tp_size
        self.num_heads = nheads
        self.tp_size = tp_size

        self.layer_idx = layer_idx
        self.d_conv = d_conv
        self.d_state = d_state
        self.head_dim = head_dim
        self.chunk_size = chunk_size
        self.delta_rank = delta_rank
        self.delta_softplus = delta_softplus
        self.remove_padding = remove_padding
        self.apply_silu = apply_silu

        # paged state parameters
        self.slot_mapping = None
        self.is_paged_state = False

        self.in_proj_lora = None
        if config.lora_config is not None:
            self.in_proj_lora = LoraLayer([LoraModuleType.MAMBA_IN_PROJ],
                                          [d_in_proj // tp_size])

        # in_proj
        self.in_proj = Linear(
            d_model,
            d_in_proj,
            bias=bias,
            dtype=dtype,
            mapping=self.mapping,
            tensor_parallel_mode=TensorParallelMode.COLUMN,
            quant_config=config.get_quant_config(),
            skip_create_weights_in_init=config.skip_create_weights_in_init,
            allreduce_strategy=config.allreduce_strategy,
            lora=self.in_proj_lora,
            use_custom_cublas_mm=use_custom_cublas_mm,
        )

        # conv1d, reuse Linear to store weights since it has support for TP > 1 already
        self.conv1d = Linear(
            d_conv,
            conv_dim,
            bias=conv_bias,
            dtype=dtype,
            mapping=self.mapping,
            tensor_parallel_mode=TensorParallelMode.COLUMN,
            quant_config=config.get_quant_config(),
            skip_create_weights_in_init=config.skip_create_weights_in_init,
            allreduce_strategy=config.allreduce_strategy)

        # A
        self.A = nn.Parameter(torch.empty(self.tp_nheads, dtype=torch.float32),
                              requires_grad=False)

        # Choose between flashinfer and native implementation. (default to flashinfer)
        self._mamba_ssm_cache_dtype = config.quant_config.mamba_ssm_cache_dtype
        self._stochastic_rounding_requested = (
            config.quant_config.mamba_ssm_stochastic_rounding)
        self._philox_rounds = config.quant_config.mamba_ssm_philox_rounds

        # TODO: Update head_dims once flashinfer is updated.
        # Nemotron-v2-Nano (mamba_head_dim=80) is not supported by flashinfer yet.
        supported_head_dims = [64, 128]
        # flashinfer supports some head group ratios:
        # https://github.com/flashinfer-ai/flashinfer/blob/v0.6.14/include/flashinfer/mamba/kernel_selective_state_update_stp.cuh#L1338
        supported_head_group_ratios = [1, 2, 4, 8, 16, 32, 64]
        supported_d_states = [64, 128, 256]
        head_group_ratio = (self.tp_nheads //
                            self.tp_ngroups if self.tp_ngroups > 0 else 0)
        self._use_flashinfer = (head_dim in supported_head_dims and
                                head_group_ratio in supported_head_group_ratios
                                and d_state in supported_d_states)

        self._stochastic_rounding_for_replay = (
            self._stochastic_rounding_requested
            and self._mamba_ssm_cache_dtype == torch.float16)
        self._stochastic_rounding_for_flashinfer = self._stochastic_rounding_for_replay and self._use_flashinfer

        self._use_mtp_custom_op = os.environ.get(
            "TRTLLM_MAMBA2_MTP_USE_CUSTOM_OP", "0") == "1"

        # in_proj emits token-major and the SSD consumes token-major; the two
        # transposes around the prefill conv exist only to satisfy the
        # channel-major kernel's layout. The channel-last kernel takes its
        # strides off the tensors, so feeding it a channel-last view of the
        # projection removes both transposes without adding a kernel.
        #
        # The transposes, not the convolution, are the bulk of that block: on
        # B300 at ISL 32k they cost as much as the conv itself, so dropping them
        # takes the block from 27.5ms to 12.9ms per prefill (23 layers), of which
        # only 0.8ms comes from the kernel swap itself.
        #
        # Results move by up to one bf16 ulp -- the layout change is bit-exact,
        # the accumulation order is not. Set TRTLLM_MAMBA_TOKEN_MAJOR_CONV=0 to
        # fall back to the channel-major kernel plus transposes.
        self._token_major_conv = os.environ.get("TRTLLM_MAMBA_TOKEN_MAJOR_CONV",
                                                "1") == "1"

        if self._use_flashinfer:
            logger.info_once("Using flashinfer for selective state update",
                             key="selective_state_update")
            self.selective_state_update_func = selective_state_update_fi
        else:
            logger.info_once("Using native for selective state update",
                             key="selective_state_update")
            self.selective_state_update_func = selective_state_update_native

        # Warn if stochastic rounding was requested but no path can supply it.
        if self._stochastic_rounding_requested:
            if self._mamba_ssm_cache_dtype != torch.float16:
                logger.warning_once(
                    f"Stochastic rounding needs fp16 SSM cache, "
                    f"have {self._mamba_ssm_cache_dtype}. Disabled.",
                    key="stochastic_rounding_disabled")
            elif not self._use_flashinfer:
                logger.warning_once(
                    "Stochastic rounding needs flashinfer or replay; "
                    "neither available with current configuration.",
                    key="stochastic_rounding_disabled")

        # D
        self.D = nn.Parameter(torch.empty(self.tp_nheads, dtype=torch.float32),
                              requires_grad=False)

        # dt_bias
        self.dt_bias = nn.Parameter(torch.empty(self.tp_nheads,
                                                dtype=torch.float32),
                                    requires_grad=False)

        # LoRA layers require regular bf16 tensors, not Fp4QuantizedTensor.
        # Disable fused RMSNorm+NVFP4 when LoRA is configured.
        self.is_nvfp4 = (config.lora_config is None
                         and config.quant_config is not None
                         and config.quant_config.quant_mode is not None
                         and config.quant_config.quant_mode.has_nvfp4())

        # norm
        self.norm = RMSNormGated(
            self.tp_d_inner,
            eps=rms_norm_eps,
            norm_before_gate=False,
            group_size=self.tp_d_inner // self.tp_ngroups,
            dtype=dtype,
            # Enable fused NVFP4 quantization if possible.
            # It might be overridden in `_try_attach_nvfp4_scale` function.
            is_nvfp4=self.is_nvfp4,
        )

        self.out_proj_lora = None
        if config.lora_config is not None:
            self.out_proj_lora = LoraLayer([LoraModuleType.MAMBA_OUT_PROJ],
                                           [d_model])

        # out_proj
        self.out_proj = Linear(
            d_inner,
            d_model,
            bias=bias,
            dtype=dtype,
            mapping=self.mapping,
            tensor_parallel_mode=TensorParallelMode.ROW,
            quant_config=config.get_quant_config(),
            skip_create_weights_in_init=config.skip_create_weights_in_init,
            allreduce_strategy=config.allreduce_strategy,
            lora=self.out_proj_lora,
            use_custom_cublas_mm=use_custom_cublas_mm,
        )

        self.aux_steram = torch.cuda.Stream()
        self.events = [torch.cuda.Event(), torch.cuda.Event()]

    def cache_derived_state(self) -> None:
        """Recompute state derived from loaded weights."""
        if (self.norm.is_nvfp4 and fused_gated_rmsnorm_quant_shape_ok(
                self.norm.hidden_size, self.norm.group_size)
                and self.norm.nvfp4_scale is None):
            self._try_attach_nvfp4_scale()

        # Pre-expand A, D, dt_bias for the decode path.
        # On first call: register as non-persistent buffers so the addresses are
        # stable for CUDA-graph capture.  On subsequent calls (e.g. update_weights):
        # update in-place so the captured addresses remain valid.
        a_exp = repeat(self.A, "h -> h p n", p=self.head_dim,
                       n=self.d_state).to(dtype=torch.float32)
        dt_exp = repeat(self.dt_bias, "h -> h p", p=self.head_dim)
        d_exp = repeat(self.D, "h -> h p", p=self.head_dim)
        if '_A_expanded' not in self._buffers:
            self.register_buffer('_A_expanded', a_exp, persistent=False)
            self.register_buffer('_dt_bias_expanded', dt_exp, persistent=False)
            self.register_buffer('_D_expanded', d_exp, persistent=False)
        else:
            self._A_expanded.copy_(a_exp)
            self._dt_bias_expanded.copy_(dt_exp)
            self._D_expanded.copy_(d_exp)

    def post_load_weights(self) -> None:
        self.cache_derived_state()

    def _try_attach_nvfp4_scale(self):
        """Attach input_scale from out_proj to norm for fused RMSNorm+Quant."""

        if getattr(self.out_proj, 'input_scale', None) is not None:
            self.norm.nvfp4_scale = self.out_proj.input_scale
        else:
            self.norm.is_nvfp4 = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        mamba_metadata: Mamba2Metadata,
        spec_metadata: SpecMetadata | None = None,
        lora_params: dict | None = None,
        **kwargs,
    ) -> torch.Tensor:

        # in_proj (LoRA is applied internally by Linear layer)
        zxbcdt = self.in_proj(hidden_states,
                              lora_params=lora_params,
                              layer_idx=self.layer_idx)
        z = zxbcdt[:, :self.tp_d_inner]

        # Preallocated output buffer shared by the prefill and decode
        # segments; forward_core fills the real rows and zeroes the pad tail.
        # Allocated here, not in forward_core, on every path: the boundary op
        # is void and mutates this buffer in place (mutates_args + inplace_info),
        # which is what makes it a piecewise / BCG boundary. The eager path is
        # unified on purpose; its only extra cost is zero_() of an empty pad
        # slice (a no-op). Do not move the allocation into forward_core.
        preallocated_ssm_out = torch.empty(
            [zxbcdt.shape[0], (self.tp_nheads * self.head_dim)],
            dtype=zxbcdt.dtype,
            device=zxbcdt.device,
        )

        use_breakable_cuda_graph = (not is_torch_compiling()
                                    and is_in_breakable_cuda_graph())
        if self.register_to_config and (is_torch_compiling()
                                        or use_breakable_cuda_graph):
            # Route the conv+SSM core through the opaque boundary op (see its
            # comment): under torch.compile the traced graph stays free of
            # batch-composition ints; under breakable CUDA graph capture the
            # op is the eager bridge between captured segments.
            maybe_bcg_mamba2_custom_op_inplace(zxbcdt, self.layer_idx_str,
                                               preallocated_ssm_out)
        else:
            self.forward_core(zxbcdt, attn_metadata, mamba_metadata,
                              spec_metadata, preallocated_ssm_out)

        # norm
        # Full padded length through norm/out_proj so the residual stream
        # keeps a consistent row count (pad rows are zeros; row-wise norm
        # keeps them finite). The caller trims real tokens via gather_ids.
        hidden_states = self.norm(preallocated_ssm_out, z)

        # out_proj
        out = self.out_proj(hidden_states,
                            lora_params=lora_params,
                            layer_idx=self.layer_idx)

        return out

    def forward_core(
        self,
        zxbcdt: torch.Tensor,
        attn_metadata: AttentionMetadata,
        mamba_metadata: Mamba2Metadata,
        spec_metadata: SpecMetadata | None,
        preallocated_ssm_out: torch.Tensor,
    ) -> None:

        # calculate split size
        num_prefills = attn_metadata.num_contexts
        num_decodes = attn_metadata.seq_lens.shape[0] - num_prefills
        num_prefill_tokens = attn_metadata.num_ctx_tokens
        num_decode_tokens = attn_metadata.num_tokens - num_prefill_tokens
        num_actual_tokens = attn_metadata.num_tokens
        batch_split_size = [num_prefills, num_decodes]

        state_indices = mamba_metadata.state_indices[:num_prefills +
                                                     num_decodes]
        layer_cache = attn_metadata.kv_cache_manager.mamba_layer_cache(
            self.layer_idx)
        conv_states = layer_cache.conv
        ssm_states = layer_cache.temporal

        state_indices_p, state_indices_d = torch.split(state_indices,
                                                       batch_split_size)

        # Split dt with views (z is consumed by the gated norm in forward).
        dt = zxbcdt[:, self.tp_d_inner + self.tp_conv_dim:]
        # Slice instead of exact-sum split: under piecewise CUDA graphs the
        # token dim is padded to the capture bucket, so hidden_states can
        # carry more rows than num_actual_tokens; the pad tail belongs to
        # neither the prefill nor the decode segment.
        dt_p = dt[:num_prefill_tokens]
        dt_d = dt[num_prefill_tokens:num_actual_tokens]

        # Decode path uses regular view since no transpose is needed.
        xbc_d = zxbcdt[num_prefill_tokens:num_actual_tokens,
                       self.tp_d_inner:self.tp_d_inner + self.tp_conv_dim]

        # Zero the pad tail (the buffer comes from torch.empty in forward) so
        # the full-length gated norm sees defined values in pad rows; no-op
        # slice when not padded.
        preallocated_ssm_out[num_actual_tokens:].zero_()
        preallocated_ssm_out_p = preallocated_ssm_out[:num_prefill_tokens]
        preallocated_ssm_out_d = preallocated_ssm_out[
            num_prefill_tokens:num_actual_tokens]

        if num_prefills > 0:

            cu_seqlens = mamba_metadata.cu_seqlens[:num_prefills + 1]
            seq_idx = mamba_metadata.seq_idx
            has_initial_states = mamba_metadata.has_initial_states[:
                                                                   num_prefills]
            periodic_snapshot = getattr(mamba_metadata, "periodic_snapshot",
                                        None)
            periodic_windows = None
            if periodic_snapshot is not None:
                if num_prefills != 1 or num_decodes:
                    raise RuntimeError(
                        "Periodic Mamba snapshots require a single context-only batch"
                    )
                raw_conv = zxbcdt[:num_prefill_tokens,
                                  self.tp_d_inner:self.tp_d_inner +
                                  self.tp_conv_dim]
                periodic_windows = gather_conv_snapshot_windows(
                    raw_conv, periodic_snapshot.conv_indices,
                    periodic_snapshot.slots.numel(), conv_states.shape[-1])

            if self._token_major_conv:
                # in_proj emits token-major, and the SSD wants token-major, so
                # the two transposes around the conv only exist to satisfy the
                # channel-major kernel's layout. The channel-last kernel takes
                # its strides off the tensors, so feeding it a channel-last
                # *view* of the projection and asking it to write token-major
                # removes both transposes without adding any kernel.
                #
                # `out` must not alias `x`: the kernel splits each sequence into
                # token chunks and every chunk reads a halo the previous one
                # wrote, so writing back over the input would race across blocks.
                xbc_p_t = zxbcdt[:num_prefill_tokens,
                                 self.tp_d_inner:self.tp_d_inner +
                                 self.tp_conv_dim].t()
                xbc_p_out = torch.empty(num_prefill_tokens,
                                        self.tp_conv_dim,
                                        dtype=zxbcdt.dtype,
                                        device=zxbcdt.device).t()
                causal_conv1d_fn(
                    xbc_p_t,
                    self.conv1d.weight,
                    self.conv1d.bias,
                    query_start_loc=cu_seqlens,
                    cache_indices=state_indices_p,
                    has_initial_state=has_initial_states,
                    conv_states=conv_states,
                    activation="silu",
                    out=xbc_p_out,
                )
                # Token-major result: x/B/C are plain views, no split kernel.
                xbc_p_tm = xbc_p_out.t()
                bc = self.tp_ngroups * self.d_state
                x_p = xbc_p_tm[:, :self.tp_d_inner].view(
                    num_prefill_tokens, self.tp_nheads,
                    self.head_dim).unsqueeze(0)
                B_p = xbc_p_tm[:, self.tp_d_inner:self.tp_d_inner + bc].view(
                    num_prefill_tokens, self.tp_ngroups,
                    self.d_state).unsqueeze(0)
                C_p = xbc_p_tm[:, self.tp_d_inner + bc:].view(
                    num_prefill_tokens, self.tp_ngroups,
                    self.d_state).unsqueeze(0)
            else:
                # Fused kernel to avoid expensive .contiguous() call in causal_conv1d_fn.
                xbc_p_t = extract_transpose_xbc_prefill(zxbcdt,
                                                        num_prefill_tokens,
                                                        self.tp_d_inner,
                                                        self.tp_conv_dim)
                xbc_p = causal_conv1d_fn(xbc_p_t,
                                         self.conv1d.weight,
                                         self.conv1d.bias,
                                         activation="silu",
                                         conv_states=conv_states,
                                         has_initial_state=has_initial_states,
                                         query_start_loc=cu_seqlens,
                                         cache_indices=state_indices_p)

                # Fused kernel to avoid expensive .contiguous() calls after split/rearrange.
                x_p, B_p, C_p = fused_split_rearrange_after_conv1d(
                    xbc_p,
                    self.tp_d_inner,
                    self.tp_ngroups,
                    self.d_state,
                    self.tp_nheads,
                    self.head_dim,
                )
            dt_p = dt_p.unsqueeze(0)

            initial_states = None
            if mamba_metadata.use_initial_states:
                # Rows without cached prefix state start SSM from zero.
                initial_states = torch.where(
                    has_initial_states[:, None, None, None],
                    ssm_states[state_indices_p], 0)

            if periodic_snapshot is not None:
                positions = periodic_snapshot.host_positions
                if len(positions) != periodic_snapshot.slots.numel():
                    raise ValueError(
                        "Periodic snapshot positions and slots differ")
                start = 0
                for row, end in enumerate((*positions, num_prefill_tokens)):
                    length = end - start
                    chunks = (length + self.chunk_size - 1) // self.chunk_size
                    indices = torch.arange(chunks,
                                           device=x_p.device,
                                           dtype=torch.int32)
                    current_ssm_states = mamba_chunk_scan_combined(
                        x_p[:, start:end],
                        dt_p[:, start:end],
                        self.A,
                        B_p[:, start:end],
                        C_p[:, start:end],
                        chunk_size=self.chunk_size,
                        D=self.D,
                        z=None,
                        dt_bias=self.dt_bias,
                        initial_states=initial_states,
                        chunk_indices=indices,
                        chunk_offsets=torch.zeros_like(indices),
                        dt_softplus=self.delta_softplus,
                        dt_limit=(0.0, float("inf")),
                        cu_seqlens=periodic_snapshot.segment_cu_seqlens[row],
                        seq_idx=seq_idx[:, start:end],
                        return_varlen_states=True,
                        return_final_states=False,
                        out=preallocated_ssm_out_p[start:end].view(
                            1, length, -1, self.head_dim),
                        state_dtype=self._mamba_ssm_cache_dtype,
                    )
                    if row < len(positions):
                        slot = periodic_snapshot.slots[row:row + 1].to(
                            torch.long)
                        ssm_states.index_copy_(
                            0, slot, current_ssm_states.to(ssm_states.dtype))
                        initial_states = ssm_states.index_select(0, slot)
                    start = end
                conv_states.index_copy_(0,
                                        periodic_snapshot.slots.to(torch.long),
                                        periodic_windows.to(conv_states.dtype))
            else:
                current_ssm_states = mamba_chunk_scan_combined(
                    x_p,
                    dt_p,
                    self.A,
                    B_p,
                    C_p,
                    chunk_size=self.chunk_size,
                    D=self.D,
                    z=None,
                    dt_bias=self.dt_bias,
                    initial_states=initial_states,
                    chunk_indices=mamba_metadata.chunk_indices,
                    chunk_offsets=mamba_metadata.chunk_offsets,
                    dt_softplus=self.delta_softplus,
                    dt_limit=(0.0, float("inf")),
                    cu_seqlens=cu_seqlens,
                    seq_idx=seq_idx,
                    return_varlen_states=True,
                    return_final_states=False,
                    out=preallocated_ssm_out_p.view(1, num_prefill_tokens, -1,
                                                    self.head_dim),
                    state_dtype=self._mamba_ssm_cache_dtype,
                )

            # copy new ssm state
            ssm_states[state_indices_p] = current_ssm_states

        if num_decodes > 0:
            is_target_verify = attn_metadata.kv_cache_manager.is_speculative(
            ) and spec_metadata is not None
            if is_target_verify:
                # Speculative decoding only supported with Python path
                assert layer_cache is not None, \
                    "Speculative decoding requires Python MambaCacheManager"
                intermediate_conv_states = layer_cache.intermediate_conv_window
                replay_metadata = (attn_metadata.kv_cache_manager.
                                   get_replay_state_update_metadata())
                use_replay = replay_metadata is not None
                draft_token_num = spec_metadata.runtime_draft_len + 1
                if use_replay:
                    replay_step_width = replay_metadata.replay_step_width
                    assert draft_token_num == replay_step_width, (
                        "Mamba replay state update does not support dynamic "
                        "draft length yet. Runtime token width "
                        f"{draft_token_num} must match fixed replay step "
                        f"width {replay_step_width}.")

                # Dynamic-tree verify uses per-request links; linear MTP skips it.
                is_dyn_tree = getattr(spec_metadata, 'is_spec_dec_dynamic_tree',
                                      False)
                retrieve_next_token = retrieve_next_sibling = None
                retrieve_parent_token = None
                if is_dyn_tree:
                    if use_replay:
                        raise NotImplementedError(
                            "Dynamic-tree Mamba verify is not supported with "
                            "the replay SSM-cache path (TRTLLM_USE_MAMBA_REPLAY)."
                        )
                    retrieve_next_token = spec_metadata.retrieve_next_token
                    retrieve_next_sibling = spec_metadata.retrieve_next_sibling
                    assert (retrieve_next_token is not None
                            and retrieve_next_sibling is not None), (
                                "Dynamic-tree verify requires retrieve link "
                                "tensors on spec_metadata.")
                    retrieve_next_token = retrieve_next_token[:num_decodes]
                    retrieve_next_sibling = retrieve_next_sibling[:num_decodes]
                    # conv1d fills parent links used by tree-aware SSM restore.
                    retrieve_parent_token = torch.empty(
                        (num_decodes, draft_token_num),
                        dtype=torch.int32,
                        device=state_indices_d.device)

                # Prefer the cache_manager-owned arange; cached fallback storage
                # can be recycled by CUDA graph warmup.
                _km_isi = getattr(attn_metadata.kv_cache_manager,
                                  'intermediate_state_indices', None)
                if _km_isi is not None:
                    intermediate_state_indices = _km_isi[:num_decodes]
                else:
                    intermediate_state_indices = _cached_arange(
                        attn_metadata.kv_cache_manager.get_max_resource_count(),
                        state_indices_d.device)[:num_decodes]

                # Use reshape because dynamic-tree tokens may be non-contiguous.
                xbc_d_reshaped = xbc_d.reshape(num_decodes, draft_token_num,
                                               -1).transpose(1, 2)

                def conv1d():
                    xbc_d_processed = causal_conv1d_update_triton(
                        xbc_d_reshaped,
                        conv_states,
                        self.conv1d.weight,
                        self.conv1d.bias,
                        activation="silu",
                        conv_state_indices=state_indices_d[:num_decodes],
                        intermediate_conv_window=intermediate_conv_states,
                        intermediate_state_indices=intermediate_state_indices,
                        # None on linear MTP.
                        retrieve_next_token=retrieve_next_token,
                        retrieve_next_sibling=retrieve_next_sibling,
                        retrieve_parent_token=retrieve_parent_token,
                        # PDL chain: conv1d → precompute → main (replay only)
                        launch_dependent_kernels=use_replay,
                    )

                    return xbc_d_processed.transpose(1, 2).reshape(
                        num_decode_tokens, -1)

            else:

                def conv1d():
                    return causal_conv1d_update(
                        xbc_d,
                        conv_states,
                        self.conv1d.weight,
                        self.conv1d.bias,
                        activation="silu",
                        conv_state_indices=state_indices_d)

            if is_target_verify and use_replay:
                # Replay path: kernel handles bf16 dt natively (applies bias +
                # softplus internally).  No dt conversion needed.
                xbc_d = conv1d()
            else:
                # Non-replay paths: flashinfer/native needs fp32 dt.
                def convert_dt():
                    return dt_d.to(dtype=torch.float32)

                xbc_d, dt_d = maybe_execute_in_parallel(conv1d,
                                                        convert_dt,
                                                        self.events[0],
                                                        self.events[1],
                                                        self.aux_steram,
                                                        disable_on_compile=True)

            x_d, B_d, C_d = torch.split(
                xbc_d,
                [
                    self.tp_d_inner,
                    self.tp_ngroups * self.d_state,
                    self.tp_ngroups * self.d_state,
                ],
                dim=-1,
            )
            x_d = rearrange(x_d, "b (h p) -> b h p", p=self.head_dim)
            dt_d = repeat(dt_d, "b h -> b h p", p=self.head_dim)
            B_d = rearrange(B_d, "b (g n) -> b g n", g=self.tp_ngroups)
            C_d = rearrange(C_d, "b (g n) -> b g n", g=self.tp_ngroups)

            A = self._A_expanded
            dt_bias = self._dt_bias_expanded
            D = self._D_expanded
            if is_target_verify:
                # 4D views for multi-token processing (shared by all paths).
                intermediate_ssm_states = layer_cache.intermediate_ssm
                x_d_4d = x_d.view(num_decodes, draft_token_num, self.tp_nheads,
                                  self.head_dim)
                dt_d_4d = dt_d.view(num_decodes, draft_token_num,
                                    self.tp_nheads, self.head_dim)
                B_d_4d = B_d.view(num_decodes, draft_token_num, self.tp_ngroups,
                                  -1)
                C_d_4d = C_d.view(num_decodes, draft_token_num, self.tp_ngroups,
                                  -1)
                out_4d = preallocated_ssm_out_d.view(num_decodes,
                                                     draft_token_num,
                                                     self.tp_nheads,
                                                     self.head_dim)
                state_batch_indices = state_indices_d[:num_decodes]

                use_stochastic_rounding = (
                    self._stochastic_rounding_for_replay
                    if use_replay else self._stochastic_rounding_for_flashinfer)

                philox_kwargs = {}
                if use_stochastic_rounding:
                    # Both replay and flashinfer use a single Philox seed. The
                    # cache manager owns the persistent buffer; passing a (1,)
                    # view avoids allocating CUDA tensors per forward.
                    rand_seed = layer_cache.mamba_ssm_rand_seed
                    assert rand_seed is not None, (
                        "Mamba SSM stochastic rounding is enabled but the "
                        "rand_seed buffer was not allocated; check that the "
                        "cache manager receives mamba_ssm_stochastic_rounding=True."
                    )
                    rand_seed.add_(1)
                    philox_kwargs['rand_seed'] = rand_seed[:1]
                    philox_kwargs['philox_rounds'] = self._philox_rounds

                if use_replay:
                    # replay_work_items is write-first for persistent_main and
                    # carries decode-batch position, state slot, PNAT, active
                    # cache buffer index and replay slot for replay kernels.
                    replay_batch_indices = mamba_metadata.replay_state_indices[
                        num_prefills:num_prefills + num_decodes]
                    replay_selective_state_update(
                        ssm_states,
                        layer_cache.old_x,
                        layer_cache.old_B,
                        layer_cache.old_dt,
                        layer_cache.old_dA_cumsum,
                        layer_cache.cache_buf_idx,
                        layer_cache.prev_num_accepted_tokens,
                        x_d_4d,
                        dt_d_4d,
                        A,
                        B_d_4d,
                        C_d_4d,
                        D=D,
                        dt_bias=dt_bias,
                        dt_softplus=self.delta_softplus,
                        state_batch_indices=state_batch_indices,
                        replay_batch_indices=replay_batch_indices,
                        out=out_4d,
                        n_writes=mamba_metadata.replay_n_writes,
                        replay_work_items=(
                            mamba_metadata.replay_work_items[:num_decodes]),
                        launch_with_pdl=True,
                        **philox_kwargs,
                    )
                elif self._use_mtp_custom_op and not use_stochastic_rounding:
                    # Upstream TRT-LLM CUDA custom op for MTP SSM cache update.
                    # Does not support stochastic rounding.
                    # CUDA kernel requires contiguous dense inputs.
                    x_d_4d = x_d_4d.contiguous()
                    B_d_4d = B_d_4d.contiguous()
                    C_d_4d = C_d_4d.contiguous()
                    selective_state_update_mtp_ssm_cache_trtllm(
                        ssm_states,
                        x_d_4d,
                        dt_d_4d,
                        A,
                        B_d_4d,
                        C_d_4d,
                        out_4d,
                        intermediate_ssm_states,
                        draft_token_num,
                        D=D,
                        z=None,
                        dt_bias=dt_bias,
                        dt_softplus=True,
                        state_batch_indices=state_batch_indices,
                        disable_state_update=True,
                        intermediate_state_indices=intermediate_state_indices,
                        # None for linear MTP; tree parent map for dynamic tree.
                        retrieve_parent_token=retrieve_parent_token,
                    )
                else:
                    # Triton kernel + flashinfer need contiguous for alignment.
                    x_d_4d = x_d_4d.contiguous()
                    B_d_4d = B_d_4d.contiguous()
                    C_d_4d = C_d_4d.contiguous()
                    if is_dyn_tree:
                        # flashinfer SSU cannot restore tree-parent states.
                        ssu_func = selective_state_update_native
                        ssu_extra = dict(
                            retrieve_parent_token=retrieve_parent_token)
                    else:
                        ssu_func = self.selective_state_update_func
                        ssu_extra = {}
                    ssu_func(
                        ssm_states,
                        x_d_4d,
                        dt_d_4d,
                        A,
                        B_d_4d,
                        C_d_4d,
                        D,
                        z=None,
                        dt_bias=dt_bias,
                        dt_softplus=True,
                        state_batch_indices=state_batch_indices,
                        out=out_4d,
                        disable_state_update=True,
                        intermediate_states_buffer=intermediate_ssm_states,
                        cache_steps=draft_token_num,
                        intermediate_state_indices=intermediate_state_indices,
                        **ssu_extra,
                        **philox_kwargs,
                    )
            else:
                # Non-MTP single-token decode
                # flashinfer reads x/B/C through their batch stride, so the
                # column views of zxbcdt can be passed as they are when they
                # meet its pointer and stride alignment; copy them otherwise.
                if not (self._use_flashinfer
                        and not torch.compiler.is_compiling()
                        and _flashinfer_row_views_ok(x_d, B_d, C_d)):
                    x_d = x_d.contiguous()
                    B_d = B_d.contiguous()
                    C_d = C_d.contiguous()
                ssu_kwargs = dict(
                    z=None,
                    dt_bias=dt_bias,
                    dt_softplus=self.delta_softplus,
                    state_batch_indices=state_indices_d,
                    out=preallocated_ssm_out_d.view(num_decodes, -1,
                                                    self.head_dim),
                )

                # Non-MTP decode only runs through flashinfer, no replay path.
                use_stochastic_rounding = self._stochastic_rounding_for_flashinfer
                if use_stochastic_rounding:
                    # Fetch the persistent (cache_size,) Philox seed buffer
                    # from the cache manager and pass slot 0 as a (1,) view to
                    # flashinfer.  No per-call CUDA tensor allocation; the
                    # in-place add_(1) is CUDA-graph-friendly.
                    rand_seed = (attn_metadata.kv_cache_manager.
                                 get_mamba_ssm_rand_seed())
                    assert rand_seed is not None, (
                        "Mamba SSM stochastic rounding is enabled but the "
                        "rand_seed buffer was not allocated; check that the "
                        "cache manager receives mamba_ssm_stochastic_rounding=True."
                    )
                    rand_seed.add_(1)
                    ssu_kwargs['rand_seed'] = rand_seed[:1]
                    ssu_kwargs['philox_rounds'] = self._philox_rounds

                # Only while dynamo itself traces forward_core, i.e. a mixer
                # built without a model config. Registered layers run this
                # body eagerly inside the boundary op, where the plain call is
                # the right one; the engine-level is_torch_compiling() flag
                # stays set for the whole run and is not the test here.
                if self._use_flashinfer and torch.compiler.is_compiling():
                    # Route through the opaque custom op (see its comment);
                    # `out` is a fresh intermediate copied into the
                    # preallocated view afterwards so the op itself has no
                    # mutable view args.
                    ssu_out = torch.empty_like(x_d)
                    torch.ops.trtllm.flashinfer_selective_state_update(
                        ssm_states,
                        x_d,
                        dt_d,
                        A,
                        B_d,
                        C_d,
                        D,
                        ssu_out,
                        dt_bias=dt_bias,
                        dt_softplus=self.delta_softplus,
                        state_batch_indices=state_indices_d,
                        rand_seed=ssu_kwargs.get('rand_seed'),
                        philox_rounds=self._philox_rounds)
                    ssu_kwargs['out'].copy_(ssu_out)
                else:
                    self.selective_state_update_func(
                        ssm_states,
                        x_d,
                        dt_d,
                        A,
                        B_d,
                        C_d,
                        D,
                        **ssu_kwargs,
                    )


def _flashinfer_row_views_ok(*tensors: torch.Tensor) -> bool:
    # flashinfer's single-token state update reads each row at
    # ptr + batch * stride(0) and checks 128-byte (TMA) pointer alignment and
    # 16-byte batch-stride alignment; inner dims must be dense.
    for t in tensors:
        row_bytes = t.stride(0) * t.element_size()
        if (t.data_ptr() % 128 != 0 or row_bytes % 16 != 0
                or not t[0].is_contiguous()):
            return False
    return True


# We want to cache the largest indexing vector we'd ever need and mask it, vs
# recreating it.  But we don't know the size at __init__, and it could even
# change later if the mamba cache manager changes.
@functools.cache
def _cached_arange(n: int, device: torch.device) -> torch.Tensor:
    return torch.arange(n, dtype=torch.int32, device=device)
