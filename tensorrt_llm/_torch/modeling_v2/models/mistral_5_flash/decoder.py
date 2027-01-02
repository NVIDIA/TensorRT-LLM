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
"""Mistral 5 Flash hybrid decoder with wide residuals, GDP, DSA, and latent MXFP4 MoE."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.nn import functional as F

from tensorrt_llm._torch.configs.mistral_5_flash import Mistral5FlashConfig
from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2._router_index import step_contract_enabled
from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention
from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
from tensorrt_llm._torch.modeling_v2.catalog.comm.allreduce import allreduce, allreduce_group_args
from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.modules.logits_cast import widen_logits_to_fp32
from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
from tensorrt_llm.functional import AllReduceFusionOp, AllReduceStrategy

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends import AttentionMetadata

_GDP = "linear_attention"
_MLP = "mlp"
_ATTN_MOE = "shortcut_moe_attn"
_GDP_MOE = "shortcut_moe_gdp"

_CONNECTIONS: dict[str, tuple[str, ...]] = {
    _GDP: ("res",),
    _MLP: ("res",),
    _ATTN_MOE: ("mix", "moe"),
    _GDP_MOE: ("mix", "moe"),
}

_ATTENTION_CALL_CONSTANTS: dict[str, Any] = dict(
    output_sf=None,
    k=None,
    v=None,
    is_fused_qkv=True,
    update_kv_cache=True,
    attention_input_type=0,
    is_mla_enable=False,
    mask_type=1,
    q_scaling=1.0,
    quant_mode=0,
    kv_scale_orig_quant=None,
    kv_scale_quant_orig=None,
    position_embedding_type=0,
    rotary_inv_freq=None,
    rotary_cos_sin=None,
    rope_dim=0,
    rope_base=10000.0,
    rope_scale_type=0,
    rope_scale=1.0,
    rope_short_m_scale=1.0,
    rope_long_m_scale=1.0,
    rope_max_positions=1024,
    rope_original_max_positions=1024,
    out_scale=None,
    latent_cache=None,
    q_pe=None,
    q_lora_rank=None,
    kv_lora_rank=None,
    qk_nope_head_dim=None,
    qk_rope_head_dim=None,
    v_head_dim=None,
    rope_append=None,
    chunked_prefill_buffer_batch_size=1,
    attention_chunk_size=None,
    softmax_stats_tensor=None,
    sparse_kv_indices=None,
    sparse_kv_offsets=None,
    sparse_attn_indices=None,
    sparse_attn_offsets=None,
    sparse_attn_indices_block_size=0,
    mrope_rotary_cos_sin=None,
    mrope_position_deltas=None,
    helix_position_offsets=None,
    helix_is_inactive_rank=None,
    cross_kv=None,
    relative_attention_bias=None,
    relative_attention_max_distance=0,
    kv_norm_weight=None,
    kv_norm_eps=1e-6,
    skip_correction_threshold=0.0,
    attention_sinks=None,
)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute RMSNorm in FP32 and cast back to the input dtype."""
    wide = x.float()
    normalized = wide * torch.rsqrt(wide.square().mean(dim=-1, keepdim=True) + eps)
    return normalized.to(x.dtype) * weight


def clamped_relu2(x: torch.Tensor, clamp_value: float = 16.0) -> torch.Tensor:
    """Compute clamped squared-ReLU matching Mistral 5 Flash BF16 rounding."""
    clamped = (clamp_value * torch.tanh(x.float() / clamp_value)).to(x.dtype)
    activated = F.relu(clamped)
    return activated * activated


def wide_residual_read_factors(read_logit: torch.Tensor) -> torch.Tensor:
    """Compute FP32 wide-residual read weights ``sigmoid(read_logit)``."""
    return torch.sigmoid(read_logit.float())


def wide_residual_write_factors(write_logit: torch.Tensor) -> torch.Tensor:
    """Compute FP32 wide-residual write weights ``2 * sigmoid(write_logit)``."""
    return 2.0 * torch.sigmoid(write_logit.float())


def wide_residual_retention_factors(
    retention_logit: torch.Tensor, *, max_forget: float = 0.1
) -> torch.Tensor:
    """Compute FP32 wide-residual retention weights ``1 - max_forget * sigmoid(-logit)``."""
    return 1.0 - max_forget * torch.sigmoid(-retention_logit.float())


def wide_residual_read(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    *,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Read a weighted stream combination of shape ``[T, H]`` from ``[T, S, H]`` streams."""
    factors = wide_residual_read_factors(read_logit).view(1, -1, 1)
    return (streams.float() * factors).sum(dim=1).to(out_dtype)


def wide_residual_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    *,
    max_forget: float = 0.1,
) -> torch.Tensor:
    """Apply learned-retention wide-residual update in FP32."""
    write = wide_residual_write_factors(write_logit).view(1, -1, 1)
    retain = wide_residual_retention_factors(retention_logit, max_forget=max_forget).view(1, -1, 1)
    return streams.float() * retain + update.float().unsqueeze(1) * write


def sigmoid_logit_bias_routing(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    routed_scale: float,
    *,
    bias_space: str = "logit",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select top-k experts with logit-space bias and return normalized sigmoid weights."""
    logits_f = logits.float()
    probs = torch.sigmoid(logits_f)
    if bias_space == "logit":
        selection_keys = logits_f + bias.float()
    elif bias_space == "score":
        selection_keys = probs + bias.float()
    else:
        raise ValueError(f"Unsupported router bias_space={bias_space!r}.")
    _, indices = torch.topk(selection_keys, k=topk, dim=-1)
    selected_probs = probs.gather(dim=-1, index=indices)
    denom = selected_probs.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    weights = (selected_probs / denom) * float(routed_scale)
    return indices.to(torch.int32), weights.to(torch.float32)


def transpose_gdp_head_householder(
    tensor: torch.Tensor,
    num_heads: int,
    num_householder: int,
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> torch.Tensor:
    """Transpose a GDP parameter from ``(H, M, *rest)`` checkpoint layout to ``(M, H_local, *rest)``.

    When tensor-parallel sharding is active (``tp_size > 1``), slices contiguous
    head indices for ``tp_rank`` along ``H`` before transposing ``(H_local, M)``
    to ``(M, H_local)``.
    """
    if num_heads % tp_size != 0:
        raise ValueError(f"num_heads ({num_heads}) must divide tp_size ({tp_size}).")
    total_hm = num_heads * num_householder
    if tensor.shape[0] % total_hm != 0:
        raise ValueError(f"Leading dimension {tensor.shape[0]} is not divisible by H*M={total_hm}.")
    inner_per_hm = tensor.shape[0] // total_hm
    trailing = tensor.shape[1:]
    heads_per_rank = num_heads // tp_size
    head_start = tp_rank * heads_per_rank
    head_end = head_start + heads_per_rank
    reshaped = tensor.reshape(num_heads, num_householder, inner_per_hm, *trailing)
    local = reshaped[head_start:head_end]
    transposed = local.transpose(0, 1).contiguous()
    return transposed.reshape(num_householder * heads_per_rank * inner_per_hm, *trailing)


def _linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Run BF16/FP16/FP32 matrix multiplication on CPU or CUDA."""
    if x.shape[0] == 0:
        return x.new_empty((0, weight.shape[0]), dtype=x.dtype)
    if (
        x.is_cuda
        and weight.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
    ):
        return cublas_mm(x, weight.t())
    return F.linear(x, weight)


class _TokenEmbeddings(nn.Module):
    """Expose the packed embedding table through standard ``nn.Module`` hooks."""

    def __init__(self, weights: nn.ParameterDict) -> None:
        super().__init__()
        self._get_weight = partial(weights.__getitem__, "embed")
        self.num_embeddings, self.embedding_dim = weights["embed"].shape

    @property
    def weight(self) -> nn.Parameter:
        return self._get_weight()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids.long(), self.weight)


class Fp32LogitsProcessor(LogitsProcessor):
    """Compute final unembedding logits strictly in FP32 for ``unemb_logits_in_fp32=True``."""

    def __init__(self) -> None:
        super().__init__(allow_context_logits_plan=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head: Any,
        attn_metadata: Any,
        return_context_logits: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        weight = getattr(lm_head, "weight", None)
        mapping = getattr(lm_head, "mapping", None)
        gather_output = getattr(lm_head, "gather_output", False)
        needs_tp_gather = (
            mapping is not None
            and gather_output
            and mapping.tp_size > 1
            and not mapping.enable_attention_dp
        )

        if hidden_states.shape[0] == 0:
            if weight is None:
                return widen_logits_to_fp32(lm_head(hidden_states))
            out_vocab = weight.shape[0] * mapping.tp_size if needs_tp_gather else weight.shape[0]
            return hidden_states.new_empty((0, out_vocab), dtype=torch.float32)

        if not return_context_logits and attn_metadata is not None:
            seq_lens_cuda = getattr(attn_metadata, "seq_lens_cuda", None)
            if isinstance(seq_lens_cuda, torch.Tensor) and seq_lens_cuda.numel() > 0:
                num_seqs = getattr(attn_metadata, "num_seqs", None)
                active_lens = (
                    seq_lens_cuda[: int(num_seqs)] if num_seqs is not None else seq_lens_cuda
                )
                last_tokens = torch.cumsum(active_lens, dim=0, dtype=torch.long) - 1
                hidden_states = hidden_states[last_tokens]
            else:
                num_contexts = getattr(attn_metadata, "num_contexts", 0)
                if num_contexts:
                    gather_ids = getattr(attn_metadata, "gather_ids", None)
                    if gather_ids is not None:
                        hidden_states = hidden_states[gather_ids]
                    elif hasattr(attn_metadata, "context_lens"):
                        ctx_lens = attn_metadata.context_lens
                        if ctx_lens is not None and len(ctx_lens) > 0:
                            last_indices = torch.cumsum(ctx_lens, dim=0) - 1
                            gen_start = int(ctx_lens.sum().item())
                            num_gens = hidden_states.shape[0] - gen_start
                            if num_gens > 0:
                                gen_indices = torch.arange(
                                    gen_start,
                                    hidden_states.shape[0],
                                    device=hidden_states.device,
                                )
                                select_ids = torch.cat(
                                    (last_indices.to(hidden_states.device), gen_indices)
                                )
                            else:
                                select_ids = last_indices.to(hidden_states.device)
                            hidden_states = hidden_states[select_ids]

        if weight is None:
            return widen_logits_to_fp32(lm_head(hidden_states))
        if hidden_states.shape[0] == 0:
            out_vocab = weight.shape[0] * mapping.tp_size if needs_tp_gather else weight.shape[0]
            return hidden_states.new_empty((0, out_vocab), dtype=torch.float32)

        if (
            hidden_states.is_cuda
            and weight.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
        ):
            x2d = hidden_states.reshape(-1, hidden_states.shape[-1])
            local_logits = torch.mm(x2d, weight.t(), out_dtype=torch.float32)
            if hidden_states.ndim != 2:
                local_logits = local_logits.view(*hidden_states.shape[:-1], weight.shape[0])
        else:
            local_logits = F.linear(hidden_states.float(), weight.float())
        if needs_tp_gather:
            from tensorrt_llm._utils import mpi_disabled

            process_group = mapping.tp_group_pg.boxed() if mpi_disabled() else None
            gathered = allgather(
                local_logits.transpose(-1, 0).contiguous(),
                None,
                list(mapping.tp_group),
                process_group,
            )
            return gathered.transpose(-1, 0).contiguous()
        return local_logits


# MV2-EXCEPTION(target): PrefillTarget and DecodeTarget share the 56-block execution loop and
# differ only in the load-fixed step kind (`decode`), keeping op order top-to-bottom.
class _Mistral5FlashStepTarget:
    """Executable step target running the 56 folded wide-residual decoder blocks."""

    decode: bool = False

    def __init__(self, core: Mistral5FlashDecoder) -> None:
        self.core = core

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Execute all folded wide-residual decoder blocks for one prefill or decode step."""
        del position_ids
        from .attention_metadata import attention_step_args
        from .gdp import prepare_gdp_step

        core = self.core
        if inputs_embeds is not None:
            hidden = inputs_embeds
        else:
            if input_ids is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided.")
            hidden = core.embed_tokens(input_ids)

        rows = hidden.shape[0]
        if core._validate_step_contract:
            core.validate_attention_metadata(attn_metadata, rows)

        core._ensure_indexer_warmed(attn_metadata, hidden.device)
        all_rank_num_tokens = kwargs.get("all_rank_num_tokens")
        if all_rank_num_tokens is None:
            all_rank_num_tokens = getattr(attn_metadata, "all_rank_num_tokens", None)
        dp_sizes = core._dp_sizes(all_rank_num_tokens, rows) if core.attn_dp else None
        peer_active = core.attn_dp and any(dp_sizes or ())

        # Initialize wide-residual streams in FP32 (`wide_embedding=False` -> broadcast).
        streams = hidden.float().unsqueeze(1).expand(-1, core.streams, -1).contiguous()
        out_dtype = hidden.dtype

        step_args = (
            attention_step_args(attn_metadata, decode=self.decode, n_rows=rows) if rows else None
        )
        gdp_step = prepare_gdp_step(attn_metadata, rows) if rows else None
        requests, max_kv_len = (
            core._prepare_attention_requests(attn_metadata, rows, hidden.device)
            if rows
            else (None, 0)
        )
        last_topk_indices: torch.Tensor | None = None

        for i, kind in enumerate(core.kinds):
            prefix = f"l{i}_"
            if kind == _GDP:
                if rows:
                    x = wide_residual_read(
                        streams, core.w[f"{prefix}res_read"], out_dtype=out_dtype
                    )
                    x_norm = rms_norm(x, core.w[f"{prefix}norm_in"], core.eps)
                    update = core._run_gdp(i, prefix, x_norm, gdp_step, attn_metadata)
                    streams = wide_residual_write(
                        streams,
                        update,
                        core.w[f"{prefix}res_write"],
                        core.w[f"{prefix}res_retain"],
                        max_forget=core.max_forget,
                    )
            elif kind == _MLP:
                if rows:
                    x = wide_residual_read(
                        streams, core.w[f"{prefix}res_read"], out_dtype=out_dtype
                    )
                    x_norm = rms_norm(x, core.w[f"{prefix}norm_in"], core.eps)
                    up = clamped_relu2(
                        _linear(x_norm, core.w[f"{prefix}up"]),
                        clamp_value=core.activation_clamp_value,
                    )
                    update = core.tp_reduce(_linear(up, core.w[f"{prefix}down"]))
                    streams = wide_residual_write(
                        streams,
                        update,
                        core.w[f"{prefix}res_write"],
                        core.w[f"{prefix}res_retain"],
                        max_forget=core.max_forget,
                    )
            elif kind in (_ATTN_MOE, _GDP_MOE):
                # Position-1 shortcut MoE reads pre-mixer stream state for routed experts.
                shortcut_input = (
                    rms_norm(
                        wide_residual_read(
                            streams, core.w[f"{prefix}shortcut_read"], out_dtype=out_dtype
                        ),
                        core.w[f"{prefix}shortcut_norm"],
                        core.eps,
                    )
                    if rows
                    else hidden
                )
                if rows:
                    x = wide_residual_read(
                        streams, core.w[f"{prefix}mix_read"], out_dtype=out_dtype
                    )
                    x_norm = rms_norm(x, core.w[f"{prefix}norm_in"], core.eps)
                    if kind == _ATTN_MOE:
                        shared_idx = (
                            last_topk_indices if core.index_sharing[i] == "shared" else None
                        )
                        mix_out, last_topk_indices = core._run_attention(
                            i,
                            prefix,
                            x_norm,
                            x,
                            step_args,
                            attn_metadata,
                            requests=requests,
                            max_kv_len=max_kv_len,
                            shared_topk_indices=shared_idx,
                        )
                    else:
                        mix_out = core._run_gdp(i, prefix, x_norm, gdp_step, attn_metadata)
                    streams = wide_residual_write(
                        streams,
                        mix_out,
                        core.w[f"{prefix}mix_write"],
                        core.w[f"{prefix}mix_retain"],
                        max_forget=core.max_forget,
                    )
                    post_mix = wide_residual_read(
                        streams, core.w[f"{prefix}moe_read"], out_dtype=out_dtype
                    )
                    shared_input = rms_norm(post_mix, core.w[f"{prefix}pre_moe_norm"], core.eps)
                else:
                    shared_input = hidden

                if rows or peer_active:
                    moe_out = core._run_moe(prefix, shortcut_input, shared_input, dp_sizes)
                    if rows:
                        streams = wide_residual_write(
                            streams,
                            moe_out,
                            core.w[f"{prefix}moe_write"],
                            core.w[f"{prefix}moe_retain"],
                            max_forget=core.max_forget,
                        )
            else:
                raise ValueError(f"Unsupported block kind {kind!r} at block {i}.")

        if rows == 0:
            return hidden
        readout = wide_residual_read(streams, core.w["readout"], out_dtype=out_dtype)
        return rms_norm(readout, core.w["final_norm"], core.eps)


@PrefillCudaGraph.supported(when=lambda _: False, warning_if_not_support=True)
class PrefillTarget(_Mistral5FlashStepTarget):
    """Executable step target for context and mixed prefill+decode steps."""

    decode = False


@PrefillCudaGraph.supported(when=lambda _: False, warning_if_not_support=True)
class DecodeTarget(_Mistral5FlashStepTarget):
    """Executable step target for pure decode steps."""

    decode = True


def _resolve_tp_allreduce_strategy(
    raw_strategy: Any,
    mapping: Any,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[AllReduceStrategy, bool]:
    """Resolve TP AllReduce strategy and whether to dispatch via ``MNNVLAllReduce``.

    When TP spans nodes (e.g. 2x4 GB300 NVL72), prefer ``MNNVL`` when
    ``MNNVLAllReduce.is_mnnvl(mapping, dtype)`` is true and fall back to ``NCCL`` otherwise.
    """
    raw = AllReduceStrategy.AUTO if raw_strategy is None else raw_strategy
    strategy = (
        AllReduceStrategy[raw.upper()] if isinstance(raw, str) else AllReduceStrategy(int(raw))
    )
    tp_spans_nodes = any(mapping.get_node_rank(r) != mapping.node_rank for r in mapping.tp_group)
    if tp_spans_nodes:
        if strategy in (AllReduceStrategy.AUTO, AllReduceStrategy.MNNVL):
            from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce

            if MNNVLAllReduce.is_mnnvl(mapping, dtype):
                return AllReduceStrategy.MNNVL, True
            return AllReduceStrategy.NCCL, False
        if strategy == AllReduceStrategy.NCCL_SYMMETRIC:
            return AllReduceStrategy.NCCL_SYMMETRIC, False
        return AllReduceStrategy.NCCL, False

    if strategy == AllReduceStrategy.MNNVL:
        from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce

        if MNNVLAllReduce.is_mnnvl(mapping, dtype, explicitly_requested=True):
            return AllReduceStrategy.MNNVL, True
        return AllReduceStrategy.AUTO, False
    if strategy == AllReduceStrategy.SYMM_MEM:
        return AllReduceStrategy.AUTO, False
    return strategy, False


def _resolve_step_lengths(
    attn_metadata: Any,
    num_seqs: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve per-request ``(seq_lens, kv_lens)`` ``int32`` tensors on ``device`` without host sync."""
    seq_dev = getattr(attn_metadata, "seq_lens_cuda", None)
    if not isinstance(seq_dev, torch.Tensor) or seq_dev.numel() < num_seqs:
        seq_raw = getattr(attn_metadata, "seq_lens", None)
        if seq_raw is None:
            seq_raw = getattr(attn_metadata, "prompt_lens", None)
        if seq_raw is None:
            raise ValueError("attn_metadata must provide seq_lens or seq_lens_cuda")
        seq_dev = torch.as_tensor(seq_raw[:num_seqs], dtype=torch.int32, device=device)
    else:
        seq_dev = seq_dev[:num_seqs].to(device=device, dtype=torch.int32)

    kv_dev = getattr(attn_metadata, "kv_lens_cuda_runtime", None)
    if not isinstance(kv_dev, torch.Tensor) or kv_dev.numel() < num_seqs:
        kv_dev = getattr(attn_metadata, "kv_lens_cuda", None)
    if not isinstance(kv_dev, torch.Tensor) or kv_dev.numel() < num_seqs:
        kv_raw = getattr(attn_metadata, "kv_lens_runtime", None)
        if kv_raw is None:
            kv_raw = getattr(attn_metadata, "kv_lens", None)
        if kv_raw is None:
            kv_dev = seq_dev
        else:
            kv_dev = torch.as_tensor(kv_raw[:num_seqs], dtype=torch.int32, device=device)
    else:
        kv_dev = kv_dev[:num_seqs].to(device=device, dtype=torch.int32)
    return seq_dev, kv_dev


def _resolve_host_lengths(
    attn_metadata: Any,
    num_seqs: int,
    seq_dev: torch.Tensor,
    kv_dev: torch.Tensor,
) -> tuple[list[int], list[int]]:
    """Read host-side per-request ``(seq_lens, kv_lens)`` for eager prefill/mixed steps."""
    seq_host = getattr(attn_metadata, "seq_lens", None)
    if seq_host is None:
        seq_host = getattr(attn_metadata, "prompt_lens", None)
    if (
        isinstance(seq_host, torch.Tensor)
        and seq_host.device.type == "cpu"
        and seq_host.numel() >= num_seqs
    ):
        seq_list = [int(v) for v in seq_host[:num_seqs].tolist()]
    elif (
        seq_host is not None
        and not isinstance(seq_host, torch.Tensor)
        and len(seq_host) >= num_seqs
    ):
        seq_list = [int(v) for v in seq_host[:num_seqs]]
    else:
        seq_list = [int(v) for v in seq_dev[:num_seqs].tolist()]

    kv_host = getattr(attn_metadata, "kv_lens_runtime", None)
    if kv_host is None:
        kv_host = getattr(attn_metadata, "kv_lens", None)
    if (
        isinstance(kv_host, torch.Tensor)
        and kv_host.device.type == "cpu"
        and kv_host.numel() >= num_seqs
    ):
        kv_list = [int(v) for v in kv_host[:num_seqs].tolist()]
    elif kv_host is not None and not isinstance(kv_host, torch.Tensor) and len(kv_host) >= num_seqs:
        kv_list = [int(v) for v in kv_host[:num_seqs]]
    else:
        kv_list = [int(v) for v in kv_dev[:num_seqs].tolist()]
    return seq_list, kv_list


class Mistral5FlashDecoder(DecoderModel):
    """56-block wide-residual backbone with GDP, FP8 DSA sparse MQA, and latent MXFP4 MoE."""

    supports_prefill_cuda_graph = False

    def __init__(self, model_config: Any) -> None:
        super().__init__(model_config)
        cfg: Mistral5FlashConfig = model_config.pretrained_config
        self.config = cfg
        self.model_config = model_config
        mapping = model_config.mapping
        self.mapping = mapping

        self.attn_dp = bool(mapping.enable_attention_dp)
        self.world_size = int(mapping.world_size)
        self.rank = int(mapping.rank)
        self.tp_size = 1 if self.attn_dp else int(mapping.tp_size)
        self.tp_rank = 0 if self.attn_dp else int(mapping.tp_rank)
        self.moe_ep_size = int(mapping.moe_ep_size)
        self.moe_ep_rank = int(mapping.moe_ep_rank)
        self.moe_tp_size = int(mapping.moe_tp_size)
        self.moe_tp_rank = int(mapping.moe_tp_rank)

        self.hidden = cfg.hidden_size
        self.vocab_size = cfg.vocab_size
        self.eps = cfg.rms_norm_eps
        self.activation_clamp_value = cfg.activation_clamp_value
        self.kinds = list(cfg.block_types)
        self.num_layers = len(self.kinds)
        self.streams = cfg.wide_residual_num_streams
        self.max_forget = cfg.wide_residual_retention_max_forget

        # Attention and FP8 DSA indexer dimensions
        self.heads_q = cfg.num_attention_heads // self.tp_size
        self.heads_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.index_topk = cfg.index_topk
        self.index_n_heads = cfg.index_n_heads
        self.index_head_dim = cfg.index_head_dim
        self.indexer_norm_eps = cfg.indexer_norm_eps
        self.index_sharing = list(cfg.index_sharing)

        # GDP dimensions
        self.m = cfg.gdp_num_householder
        self.gdp_heads = cfg.gdp_num_heads // self.tp_size
        self.gdp_groups = cfg.gdp_num_groups // self.tp_size
        self.gdp_dv = cfg.gdp_head_dim
        self.gdp_dk = cfg.gdp_key_head_dim
        self.gdp_eps = cfg.gdp_norm_eps
        self.gdp_g_clamp_value = cfg.gdp_g_clamp_value
        self.gdp_kernel = cfg.gdp_conv_kernel
        self.gdp_v = self.gdp_heads * self.gdp_dv
        self.gdp_k = self.gdp_groups * self.gdp_dk
        self.gdp_conv_sections = [w // self.tp_size for w in cfg.gdp_conv_section_widths]
        self.gdp_conv = sum(self.gdp_conv_sections)
        self.gdp_proj = self.gdp_v + self.gdp_conv + (self.m + 1) * self.gdp_heads

        # Dense MLP and latent shortcut MoE dimensions
        self.inter = cfg.intermediate_size // self.tp_size
        self.shared_inter = cfg.moe_shared_expert_intermediate_size // self.tp_size
        self.num_experts = cfg.n_routed_experts
        self.topk = cfg.num_experts_per_tok
        self.routed_scale = float(cfg.routed_scaling_factor)
        self.router_bias_space = cfg.moe_router_bias_space
        self.latent = cfg.moe_latent_size
        self.expert_inter = cfg.moe_intermediate_size // self.moe_tp_size
        self.local_experts = self.num_experts // self.moe_ep_size
        self.mtp_enabled = bool(
            model_config.spec_config is not None and cfg.mtp_num_hidden_layers > 0
        )
        spec_cfg = getattr(model_config, "spec_config", None)
        self.mtp_depth = (
            int(getattr(spec_cfg, "num_nextn_predict_layers", 0) or 0) if self.mtp_enabled else 0
        )

        from .ops.attention.fp8_dsa_indexer import DecodeLogitsWorkspace
        from .ops.attention.sparse_mqa_fp8 import DEFAULT_PREFILL_WORKSPACE_ROWS

        self._indexer_decode_workspace = DecodeLogitsWorkspace()
        self._indexer_warmed_key: tuple[int, int, tuple[int, ...]] | None = None
        self._fp8_prefill_bf16_ws: torch.Tensor | None = None
        self._fp8_prefill_ws_max_rows: int = DEFAULT_PREFILL_WORKSPACE_ROWS
        self._validate_step_contract: bool = step_contract_enabled()

        # Packed MXFP4 routed expert handles populated during weight loading.
        self.packed_experts: dict[str, Any] = {}
        self._moe_backends: dict[str, str] = {}
        self.mtp: dict[str, Any] = {}

        dt = model_config.torch_dtype or torch.bfloat16
        f32 = torch.float32
        H = self.hidden

        def _param(*shape: int, dtype: torch.dtype = dt) -> nn.Parameter:
            return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)

        w = nn.ParameterDict()
        for i, kind in enumerate(self.kinds):
            for conn in _CONNECTIONS[kind]:
                w[f"l{i}_{conn}_read"] = _param(self.streams, dtype=f32)
                w[f"l{i}_{conn}_write"] = _param(self.streams, dtype=f32)
                w[f"l{i}_{conn}_retain"] = _param(self.streams, dtype=f32)
            w[f"l{i}_norm_in"] = _param(H)
            if kind in (_GDP, _GDP_MOE):
                w[f"l{i}_gdp_in"] = _param(self.gdp_proj, H)
                w[f"l{i}_gdp_conv"] = _param(self.gdp_conv, self.gdp_kernel)
                w[f"l{i}_gdp_a_log"] = _param(self.gdp_heads, dtype=f32)
                w[f"l{i}_gdp_dt_bias"] = _param(self.gdp_heads, dtype=f32)
                w[f"l{i}_gdp_norm"] = _param(self.gdp_v)
                w[f"l{i}_gdp_out"] = _param(H, self.gdp_v)
            if kind == _ATTN_MOE:
                self._declare_attention(
                    w, f"l{i}_", _param, has_indexer=(self.index_sharing[i] == "full")
                )
            if kind == _MLP:
                w[f"l{i}_up"] = _param(self.inter, H)
                w[f"l{i}_down"] = _param(H, self.inter)
            if kind in (_ATTN_MOE, _GDP_MOE):
                w[f"l{i}_shortcut_read"] = _param(self.streams, dtype=f32)
                w[f"l{i}_shortcut_norm"] = _param(H)
                self._declare_moe(w, f"l{i}_", _param)

        if self.mtp_enabled:
            for name in ("enorm", "hnorm", "norm_in", "final_norm"):
                w[f"mtp_{name}"] = _param(H)
            w["mtp_eh"] = _param(H, 2 * H)
            self._declare_attention(w, "mtp_", _param, has_indexer=(self.index_topk is not None))
            self._declare_moe(w, "mtp_", _param)

        w["readout"] = _param(self.streams, dtype=f32)
        w["final_norm"] = _param(H)
        w["embed"] = _param(cfg.vocab_size, H)

        self.w = w
        self.embed_tokens = _TokenEmbeddings(self.w)
        self.prefill_target = PrefillTarget(self)
        self.decode_target = DecodeTarget(self)

        # TP/ADP communicator setup matching catalog/comm/allreduce & allgather contracts.
        self._tp_group = list(mapping.tp_group)
        self._allreduce_strategy = AllReduceStrategy.AUTO
        self._mnnvl_allreduce: Any = None
        if mapping.tp_size > 1:
            if self.tp_size > 1:
                raw_strategy = getattr(model_config, "allreduce_strategy", AllReduceStrategy.AUTO)
                strategy, use_mnnvl = _resolve_tp_allreduce_strategy(
                    raw_strategy, mapping, dtype=dt
                )
                self._allreduce_strategy = strategy
                if use_mnnvl:
                    from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce

                    self._mnnvl_allreduce = MNNVLAllReduce(mapping, dt)
                    tp_spans_nodes = any(
                        mapping.get_node_rank(r) != mapping.node_rank for r in mapping.tp_group
                    )
                    ar_strategy = int(
                        AllReduceStrategy.NCCL if tp_spans_nodes else AllReduceStrategy.AUTO
                    )
                else:
                    ar_strategy = int(strategy)
            else:
                self._allreduce_strategy = AllReduceStrategy.NCCL
                ar_strategy = int(AllReduceStrategy.NCCL)
            self._allreduce_args = allreduce_group_args(mapping, strategy=ar_strategy)
        else:
            self._allreduce_args = {}
        self._process_group = self._allreduce_args.get("process_group")

    def _declare_attention(
        self,
        w: nn.ParameterDict,
        prefix: str,
        param_fn: Any,
        *,
        has_indexer: bool,
    ) -> None:
        qkv_rows = (self.heads_q + 2 * self.heads_kv) * self.head_dim
        w[f"{prefix}qkv"] = param_fn(qkv_rows, self.hidden)
        w[f"{prefix}o"] = param_fn(self.hidden, self.heads_q * self.head_dim)
        if has_indexer and self.index_topk is not None:
            w[f"{prefix}idx_q_norm_w"] = param_fn(self.hidden)
            w[f"{prefix}idx_q_norm_b"] = param_fn(self.hidden)
            w[f"{prefix}idx_wq_b"] = param_fn(self.index_n_heads * self.index_head_dim, self.hidden)
            w[f"{prefix}idx_wk"] = param_fn(self.index_head_dim, self.hidden)
            w[f"{prefix}idx_k_norm_w"] = param_fn(self.index_head_dim)
            w[f"{prefix}idx_k_norm_b"] = param_fn(self.index_head_dim)
            w[f"{prefix}idx_weights_proj"] = param_fn(self.index_n_heads, self.hidden)

    def _declare_moe(self, w: nn.ParameterDict, prefix: str, param_fn: Any) -> None:
        H = self.hidden
        w[f"{prefix}pre_moe_norm"] = param_fn(H)
        w[f"{prefix}router"] = param_fn(self.num_experts, H)
        w[f"{prefix}router_bias"] = param_fn(self.num_experts, dtype=torch.float32)
        w[f"{prefix}fc1_latent"] = param_fn(self.latent, H)
        w[f"{prefix}fc2_norm"] = param_fn(self.latent)
        w[f"{prefix}fc2_latent"] = param_fn(H, self.latent)
        w[f"{prefix}shared_up"] = param_fn(self.shared_inter, H)
        w[f"{prefix}shared_down"] = param_fn(H, self.shared_inter)

    def mm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Matrix multiplication with column-major ``[K, N]`` weight (matches ``gdp_mixer``)."""
        if x.shape[0] == 0:
            return x.new_empty((0, weight.shape[1]), dtype=x.dtype)
        if (
            x.is_cuda
            and weight.is_cuda
            and x.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
        ):
            return cublas_mm(x, weight)
        return x @ weight

    def tp_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        """All-reduce across attention TP ranks when TP > 1 without ADP."""
        if self.tp_size <= 1:
            return tensor
        x = tensor.contiguous()
        if self._mnnvl_allreduce is not None:
            from tensorrt_llm._torch.distributed.ops import AllReduceParams

            mnnvl_out = self._mnnvl_allreduce(
                x,
                AllReduceParams(
                    fusion_op=AllReduceFusionOp.NONE,
                    trigger_completion_at_end=False,
                ),
            )
            if mnnvl_out is not None:
                return mnnvl_out
        return allreduce(
            x,
            residual=None,
            norm_weight=None,
            scale=None,
            bias=None,
            op=int(AllReduceFusionOp.NONE),
            eps=0.0,
            trigger_completion_at_end=False,
            **self._allreduce_args,
        )

    def _dp_sizes(self, all_rank_num_tokens: Sequence[int] | None, local_rows: int) -> list[int]:
        tp_group_size = len(self._tp_group)
        tp_rank = int(self.mapping.tp_rank)
        if all_rank_num_tokens is not None:
            sizes = [int(n) for n in all_rank_num_tokens]
            if len(sizes) != tp_group_size or sizes[tp_rank] != local_rows:
                raise ValueError(
                    f"rank {tp_rank} holds {local_rows} rows; all_rank_num_tokens says {sizes} "
                    f"for tp_group size {tp_group_size}"
                )
            return sizes
        sizes = [0] * tp_group_size
        sizes[tp_rank] = local_rows
        return sizes

    @staticmethod
    def _prepare_attention_requests(
        attn_metadata: Any,
        rows: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, int]:
        """Compute per-token request IDs and maximum KV length once per step."""
        num_seqs = int(attn_metadata.num_seqs)
        kv_host = getattr(attn_metadata, "kv_lens_runtime", None)
        max_kv_len = (
            int(kv_host[:num_seqs].max().item()) if kv_host is not None and num_seqs > 0 else rows
        )
        seq_cuda = getattr(attn_metadata, "seq_lens_cuda", None)
        if isinstance(seq_cuda, torch.Tensor) and seq_cuda.numel() >= num_seqs:
            active_seq = seq_cuda[:num_seqs]
            requests = torch.repeat_interleave(
                torch.arange(num_seqs, dtype=torch.int32, device=active_seq.device),
                active_seq,
                output_size=rows,
            )
        else:
            requests = torch.zeros(rows, dtype=torch.int32, device=device)
        return requests, max_kv_len

    def _build_indexer_weights(self, prefix: str) -> Any:
        from .ops.attention.fp8_dsa_indexer import M5IndexerWeights

        return M5IndexerWeights(
            q_input_norm_weight=self.w[f"{prefix}idx_q_norm_w"],
            q_input_norm_bias=self.w[f"{prefix}idx_q_norm_b"],
            wq_b=self.w[f"{prefix}idx_wq_b"],
            wk=self.w[f"{prefix}idx_wk"],
            k_norm_weight=self.w[f"{prefix}idx_k_norm_w"],
            k_norm_bias=self.w[f"{prefix}idx_k_norm_b"],
            weights_proj=self.w[f"{prefix}idx_weights_proj"],
        )

    def warmup_indexer(
        self,
        device: torch.device | int,
        *,
        max_seq_len: int | None = None,
        max_rows: int | None = None,
        next_n_values: Sequence[int] | None = None,
    ) -> dict[str, list[int]]:
        """Pre-warm CuTe-DSL radix decode top-k and shared 1M logits workspace before capture."""
        if self.index_topk is None:
            return {"radix": [], "split_radix": []}
        from .ops.attention.fp8_dsa_indexer import warmup_radix_topk_decode

        dev = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
        targets = {1}
        if self.mtp_depth > 0:
            targets.add(self.mtp_depth + 1)
        if next_n_values is not None:
            targets.update(int(n) for n in next_n_values if int(n) >= 1)
        warmed = warmup_radix_topk_decode(
            dev,
            max_seq_len=max_seq_len,
            next_n_values=sorted(targets),
            mtp_depth=self.mtp_depth,
        )
        if (
            max_seq_len is not None
            and max_seq_len > 0
            and max_rows is not None
            and max_rows > 0
            and not (
                dev.type == "cuda"
                and torch.cuda.is_available()
                and torch.cuda.is_current_stream_capturing()
            )
        ):
            self._indexer_decode_workspace.ensure_capacity(
                int(max_rows),
                int(max_seq_len),
                device=dev,
                topk=int(self.index_topk),
            )
        return warmed

    def _ensure_indexer_warmed(self, attn_metadata: Any, device: torch.device) -> None:
        """Warm radix top-k kernels and reserve the shared decode workspace on first eager CUDA step."""
        if (
            self.index_topk is None
            or device.type != "cuda"
            or not torch.cuda.is_available()
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        from .ops.attention.fp8_dsa_indexer import align_decode_context_len

        max_seq_len = int(getattr(attn_metadata, "max_seq_len", 0) or 0)
        targets = (1, self.mtp_depth + 1) if self.mtp_depth > 0 else (1,)
        device_id = 0 if device.index is None else int(device.index)
        key = (device_id, max_seq_len, targets)
        if self._indexer_warmed_key == key:
            return

        max_rows: int | None = None
        if max_seq_len > 0:
            aligned_cols = align_decode_context_len(max_seq_len)
            max_num_reqs = int(
                getattr(attn_metadata, "max_num_requests", 0)
                or getattr(attn_metadata, "num_seqs", 0)
                or 1
            )
            requested_rows = max(1, max_num_reqs * max(targets))
            # Cap upfront arena pre-reservation at 512 MiB (covers 16x4 at 1M = 256 MiB).
            max_reserve_bytes = 512 << 20
            row_bytes = aligned_cols * 4
            capped_rows = max(1, max_reserve_bytes // max(1, row_bytes))
            max_rows = min(requested_rows, capped_rows)

        self.warmup_indexer(
            device,
            max_seq_len=max_seq_len if max_seq_len > 0 else None,
            max_rows=max_rows,
            next_n_values=targets,
        )
        self._indexer_warmed_key = key

    def _get_fp8_prefill_bf16_workspace(
        self,
        query_len: int,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Return one bounded BF16 ``[cap, 1, 2*head_dim]`` gather workspace shared across layers."""
        from .ops.attention.sparse_mqa_fp8 import DEFAULT_GATHER_QUERY_THRESHOLD

        max_rows = int(self._fp8_prefill_ws_max_rows)
        if (
            seq_len <= 0
            or seq_len > max_rows
            or query_len * DEFAULT_GATHER_QUERY_THRESHOLD <= seq_len
        ):
            return self._fp8_prefill_bf16_ws

        ws = self._fp8_prefill_bf16_ws
        if (
            ws is None
            or ws.device != device
            or ws.dtype != torch.bfloat16
            or ws.shape[0] < seq_len
            or ws.shape[2] != 2 * self.head_dim
        ):
            new_rows = min(max_rows, seq_len)
            ws = torch.empty((new_rows, 1, 2 * self.head_dim), dtype=torch.bfloat16, device=device)
            self._fp8_prefill_bf16_ws = ws
        return ws

    def _run_fp8_sparse_mqa_attention(
        self,
        *,
        layer_idx: int,
        qkv: torch.Tensor,
        fp8_kv_buffer: torch.Tensor,
        step_args: dict[str, Any],
        attn_metadata: AttentionMetadata,
        topk_indices: torch.Tensor | None,
        use_sparse_attn: bool,
        max_kv_len: int,
    ) -> torch.Tensor:
        """Run 528-B FP8 sparse-MQA cache append and attention for pure decode, prefill, and mixed."""
        from .ops.attention.sparse_mqa_fp8 import (
            append_sparse_mqa_fp8_kv,
            build_sparse_mqa_slot_mapping,
            map_request_indices_to_slots,
            resolve_sparse_mqa_block_table,
            sparse_mqa_fp8_attention,
            sparse_mqa_fp8_prefill_request,
        )

        num_tokens = int(qkv.shape[0])
        q_dim = self.heads_q * self.head_dim
        kv_dim = self.heads_kv * self.head_dim
        q = qkv[:, :q_dim].reshape(num_tokens, self.heads_q, self.head_dim)
        k = qkv[:, q_dim : q_dim + kv_dim]
        v = qkv[:, q_dim + kv_dim : q_dim + 2 * kv_dim]
        sm_scale = self.head_dim**-0.5

        num_seqs = int(attn_metadata.num_seqs)
        kv_mgr = attn_metadata.kv_cache_manager
        block_table, tokens_per_block = resolve_sparse_mqa_block_table(
            attn_metadata,
            layer_idx=layer_idx,
            kv_cache_manager=kv_mgr,
            num_seqs=num_seqs,
        )
        n_ctx = int(step_args.get("num_ctx_tokens", 0))
        num_ctx_seqs = int(step_args.get("num_contexts", 0))
        is_pure_decode = n_ctx == 0
        seq_lens_dev, kv_lens_dev = _resolve_step_lengths(attn_metadata, num_seqs, q.device)

        slot_mapping, req_ids = build_sparse_mqa_slot_mapping(
            block_table,
            seq_lens_dev,
            kv_lens_dev,
            tokens_per_block=tokens_per_block,
            num_tokens=num_tokens,
            is_pure_decode=(is_pure_decode and num_tokens == num_seqs),
        )
        append_sparse_mqa_fp8_kv(k, v, fp8_kv_buffer, slot_mapping)

        num_pool_slots = int(fp8_kv_buffer.shape[0]) * int(fp8_kv_buffer.shape[1])
        out_3d = torch.empty(
            (num_tokens, self.heads_q, self.head_dim), dtype=q.dtype, device=q.device
        )

        # Pure decode path: 100% device-side, zero host syncs (CUDA-graph safe).
        if is_pure_decode:
            if use_sparse_attn and topk_indices is not None:
                gen_slots = map_request_indices_to_slots(
                    topk_indices,
                    req_ids,
                    block_table,
                    tokens_per_block=tokens_per_block,
                    num_pool_slots=num_pool_slots,
                )
                sparse_mqa_fp8_attention(
                    q,
                    fp8_kv_buffer,
                    gen_slots,
                    sm_scale=sm_scale,
                    out=out_3d,
                )
            else:
                capturing = q.is_cuda and torch.cuda.is_current_stream_capturing()
                if num_tokens == num_seqs:
                    causal_lens = kv_lens_dev[:num_seqs].to(dtype=torch.int32)
                else:
                    seq_i64 = seq_lens_dev[:num_seqs].to(torch.int64)
                    kv_i64 = kv_lens_dev[:num_seqs].to(torch.int64)
                    starts = torch.cumsum(seq_i64, dim=0) - seq_i64
                    token_rows = torch.arange(num_tokens, dtype=torch.int64, device=q.device)
                    req_i64 = req_ids.to(torch.int64)
                    causal_lens = (
                        (kv_i64 - seq_i64)[req_i64] + (token_rows - starts[req_i64]) + 1
                    ).to(torch.int32)
                k_width = (
                    max(1, int(attn_metadata.max_seq_len))
                    if capturing or max_kv_len <= 0
                    else int(max_kv_len)
                )
                cols = torch.arange(k_width, dtype=torch.int32, device=q.device).unsqueeze(0)
                dense_req_idx = torch.where(cols < causal_lens.unsqueeze(1), cols, -1)
                gen_slots = map_request_indices_to_slots(
                    dense_req_idx,
                    req_ids,
                    block_table,
                    tokens_per_block=tokens_per_block,
                    num_pool_slots=num_pool_slots,
                )
                sparse_mqa_fp8_attention(
                    q,
                    fp8_kv_buffer,
                    gen_slots,
                    sm_scale=sm_scale,
                    topk_length=causal_lens,
                    out=out_3d,
                )
            return out_3d.reshape(num_tokens, q_dim)

        # Prefill and mixed prefill+decode steps (eager): route context requests through the
        # bounded BF16 gather workspace with automatic direct-FP8 fallback past workspace cap.
        seq_host, kv_host = _resolve_host_lengths(
            attn_metadata, num_seqs, seq_lens_dev, kv_lens_dev
        )
        page_offsets = torch.arange(tokens_per_block, dtype=torch.int64, device=q.device)
        tok_offset = 0
        for req_idx in range(num_ctx_seqs):
            sl = seq_host[req_idx]
            kl = kv_host[req_idx]
            if sl <= 0:
                continue
            q_req = q[tok_offset : tok_offset + sl]
            out_req = out_3d[tok_offset : tok_offset + sl]
            num_req_pages = (kl + tokens_per_block - 1) // tokens_per_block
            req_pages = block_table[req_idx, :num_req_pages].to(torch.int64)
            seq_slot_rows = (
                req_pages.unsqueeze(1) * tokens_per_block + page_offsets.unsqueeze(0)
            ).reshape(-1)[:kl]

            bf16_ws = self._get_fp8_prefill_bf16_workspace(sl, kl, q.device)
            is_sparse_req = (
                use_sparse_attn
                and topk_indices is not None
                and (self.index_topk is None or kl > self.index_topk)
            )
            if is_sparse_req:
                req_indices = topk_indices[tok_offset : tok_offset + sl]
                sparse_mqa_fp8_prefill_request(
                    q_req,
                    fp8_kv_buffer,
                    seq_slot_rows,
                    req_indices,
                    sm_scale=sm_scale,
                    out=out_req,
                    bf16_workspace=bf16_ws,
                    max_workspace_rows=self._fp8_prefill_ws_max_rows,
                )
            else:
                start_pos = kl - sl
                tile_rows = max(1, (4 << 20) // max(1, kl))
                cols = torch.arange(kl, dtype=torch.int32, device=q.device).unsqueeze(0)
                for lo in range(0, sl, tile_rows):
                    hi = min(lo + tile_rows, sl)
                    causal_lens = torch.arange(
                        start_pos + lo + 1,
                        start_pos + hi + 1,
                        dtype=torch.int32,
                        device=q.device,
                    )
                    req_indices = torch.where(cols < causal_lens.unsqueeze(1), cols, -1)
                    sparse_mqa_fp8_prefill_request(
                        q_req[lo:hi],
                        fp8_kv_buffer,
                        seq_slot_rows,
                        req_indices,
                        sm_scale=sm_scale,
                        topk_length=causal_lens,
                        out=out_req[lo:hi],
                        bf16_workspace=bf16_ws,
                        max_workspace_rows=self._fp8_prefill_ws_max_rows,
                    )
            tok_offset += sl

        # Mixed batch decode tail [n_ctx : num_tokens].
        if n_ctx < num_tokens:
            q_gen = q[n_ctx:]
            out_gen = out_3d[n_ctx:]
            gen_req_ids = req_ids[n_ctx:]
            if use_sparse_attn and topk_indices is not None:
                gen_req_idx = topk_indices[n_ctx:]
                gen_topk_len = None
            else:
                gen_causal_parts = [
                    torch.arange(
                        kv_host[r] - seq_host[r] + 1,
                        kv_host[r] + 1,
                        dtype=torch.int32,
                        device=q.device,
                    )
                    for r in range(num_ctx_seqs, num_seqs)
                    if seq_host[r] > 0
                ]
                gen_topk_len = torch.cat(gen_causal_parts)
                gen_max_kv = max((kv_host[r] for r in range(num_ctx_seqs, num_seqs)), default=1)
                cols = torch.arange(
                    max(1, gen_max_kv), dtype=torch.int32, device=q.device
                ).unsqueeze(0)
                gen_req_idx = torch.where(cols < gen_topk_len.unsqueeze(1), cols, -1)
            gen_slots = map_request_indices_to_slots(
                gen_req_idx,
                gen_req_ids,
                block_table,
                tokens_per_block=tokens_per_block,
                num_pool_slots=num_pool_slots,
            )
            sparse_mqa_fp8_attention(
                q_gen,
                fp8_kv_buffer,
                gen_slots,
                sm_scale=sm_scale,
                topk_length=gen_topk_len,
                out=out_gen,
            )

        return out_3d.reshape(num_tokens, q_dim)

    def _run_attention(
        self,
        layer_idx: int,
        prefix: str,
        x_norm: torch.Tensor,
        raw_hidden: torch.Tensor,
        step_args: dict[str, Any],
        attn_metadata: AttentionMetadata,
        *,
        requests: torch.Tensor | None = None,
        max_kv_len: int = 0,
        shared_topk_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run sparse MQA attention via 528-B FP8 Triton kernels or BF16 ``thop_attention``."""
        verify_width = int(step_args.get("predicted_tokens_per_seq", 1))
        is_pure_decode = int(step_args.get("num_ctx_tokens", 0)) == 0
        kv_mgr = attn_metadata.kv_cache_manager
        fp8_kv_buffer = (
            kv_mgr.get_sparse_mqa_fp8_kv_buffer(layer_idx)
            if getattr(kv_mgr, "use_fp8_sparse_mqa", False)
            and hasattr(kv_mgr, "get_sparse_mqa_fp8_kv_buffer")
            else None
        )
        # SM100/SM103 TRTLLM-Gen FMHA has no dense BF16 paged-context kernel for
        # head_dim=256; route BF16 paged context through StaticTokenSparse.
        needs_bf16_paged_ctx_sparse = (
            fp8_kv_buffer is None
            and not is_pure_decode
            and bool(step_args.get("use_paged_context_fmha", False))
        )
        use_sparse_attn = self.index_topk is not None and (
            max_kv_len > self.index_topk
            or verify_width > 1
            or (is_pure_decode and int(attn_metadata.max_seq_len) > self.index_topk)
            or needs_bf16_paged_ctx_sparse
        )
        topk_indices = shared_topk_indices
        if self.index_topk is not None and f"{prefix}idx_wq_b" in self.w:
            from .ops.attention.fp8_dsa_indexer import run_fp8_dsa_indexer

            k_cache_fp8, k_cache_scales = kv_mgr.get_index_k_buffers(layer_idx)
            indexer_weights = self._build_indexer_weights(prefix)
            topk_indices = run_fp8_dsa_indexer(
                raw_hidden,
                indexer_weights,
                k_cache_fp8,
                k_cache_scales,
                attn_metadata,
                topk=self.index_topk,
                n_heads=self.index_n_heads,
                head_dim=self.index_head_dim,
                norm_eps=self.indexer_norm_eps,
                layer_idx=layer_idx,
                kv_cache_manager=kv_mgr,
                backend="auto",
                skip_select=not use_sparse_attn,
                decode_logits_workspace=self._indexer_decode_workspace,
            )

        qkv = _linear(x_norm, self.w[f"{prefix}qkv"])
        if fp8_kv_buffer is not None:
            out = self._run_fp8_sparse_mqa_attention(
                layer_idx=layer_idx,
                qkv=qkv,
                fp8_kv_buffer=fp8_kv_buffer,
                step_args=step_args,
                attn_metadata=attn_metadata,
                topk_indices=topk_indices,
                use_sparse_attn=use_sparse_attn,
                max_kv_len=max_kv_len,
            )
            proj = _linear(out, self.w[f"{prefix}o"])
            return self.tp_reduce(proj), topk_indices

        out = torch.empty(
            (x_norm.shape[0], self.heads_q * self.head_dim),
            dtype=x_norm.dtype,
            device=x_norm.device,
        )
        local_layer = kv_mgr.layer_offsets[layer_idx]
        args = {
            **_ATTENTION_CALL_CONSTANTS,
            **step_args,
            "local_layer_idx": local_layer,
            "num_heads": self.heads_q,
            "num_kv_heads": self.heads_kv,
            "head_size": self.head_dim,
            "attention_window_size": attn_metadata.max_seq_len,
        }
        if use_sparse_attn and topk_indices is not None:
            from .ops.attention.index_pool_rows import index_pool_rows

            pool, layer_in_pool = attn_metadata.host_kv_cache_pool_mapping[local_layer].tolist()
            if requests is None:
                requests, _ = self._prepare_attention_requests(
                    attn_metadata, x_norm.shape[0], x_norm.device
                )
            pool_rows = index_pool_rows(
                topk_indices.contiguous(),
                requests,
                attn_metadata.kv_cache_block_offsets[int(pool)],
                int(layer_in_pool),
                int(step_args["tokens_per_block"]),
            )
            n_ctx = int(step_args["num_ctx_tokens"])
            qkv = qkv.contiguous()
            sparse = dict(
                args,
                use_paged_context_fmha=True,
                sparse_attn_indices_block_size=1,
                num_sparse_topk=self.index_topk,
            )
            if n_ctx:
                thop_attention(
                    q=qkv[:n_ctx],
                    output=out[:n_ctx],
                    **dict(
                        sparse, attention_input_type=1, sparse_attn_indices=pool_rows[:, :n_ctx]
                    ),
                )
            if n_ctx < qkv.shape[0]:
                thop_attention(
                    q=qkv[n_ctx:],
                    output=out[n_ctx:],
                    **dict(
                        sparse, attention_input_type=2, sparse_attn_indices=pool_rows[:, n_ctx:]
                    ),
                )
        else:
            thop_attention(q=qkv, output=out, **args)
        proj = _linear(out, self.w[f"{prefix}o"])
        return self.tp_reduce(proj), topk_indices

    def _run_gdp(
        self,
        layer_idx: int,
        prefix: str,
        x_norm: torch.Tensor,
        gdp_step: Any,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        """Run GDP linear attention using local Blackwell GDP kernels."""
        from .gdp import gdp_mixer

        layer_views = {
            "gdp_in": self.w[f"{prefix}gdp_in"].t(),
            "gdp_conv": self.w[f"{prefix}gdp_conv"],
            "gdp_a_log": self.w[f"{prefix}gdp_a_log"],
            "gdp_dt_bias": self.w[f"{prefix}gdp_dt_bias"],
            "gdp_norm": self.w[f"{prefix}gdp_norm"],
        }
        mixed = gdp_mixer(
            self,
            layer_views,
            x_norm,
            attn_metadata,
            layer_idx,
            step=gdp_step,
        )
        proj = _linear(mixed, self.w[f"{prefix}gdp_out"])
        return self.tp_reduce(proj)

    def post_load_weights(self) -> None:
        """Resolve per-layer MXFP4 MoE backends once after weights are loaded."""
        from .ops.moe.mxfp4_clamped_relu2 import resolve_mxfp4_moe_backend

        self._moe_backends.clear()
        for prefix, packed in self.packed_experts.items():
            self._moe_backends[prefix] = resolve_mxfp4_moe_backend(packed.w1_weight.device, packed)

    def _moe_backend_for(self, prefix: str, device: torch.device, packed: Any) -> str:
        """Return the load-resolved MXFP4 MoE backend (fixing once on first use if uninitialized)."""
        backend = self._moe_backends.get(prefix)
        if backend is None:
            from .ops.moe.mxfp4_clamped_relu2 import resolve_mxfp4_moe_backend

            backend = resolve_mxfp4_moe_backend(device, packed)
            self._moe_backends[prefix] = backend
        return backend

    def _run_moe(
        self,
        prefix: str,
        routed_input: torch.Tensor,
        shared_input: torch.Tensor,
        dp_sizes: list[int] | None,
    ) -> torch.Tensor:
        """Run latent shortcut MoE (MXFP4 routed experts + clamped-ReLU² shared expert)."""
        from .ops.moe.mxfp4_clamped_relu2 import run_mxfp4_clamped_relu2_moe

        local_rows = routed_input.shape[0]
        router_logits = _linear(routed_input, self.w[f"{prefix}router"])
        selected_experts, final_scales = sigmoid_logit_bias_routing(
            router_logits,
            self.w[f"{prefix}router_bias"],
            self.topk,
            self.routed_scale,
            bias_space=self.router_bias_space,
        )
        latent_in = _linear(routed_input, self.w[f"{prefix}fc1_latent"])

        packed = self.packed_experts[prefix]
        moe_backend = self._moe_backend_for(prefix, latent_in.device, packed)
        if self.attn_dp and dp_sizes is not None and len(self._tp_group) > 1:
            sizes = None if len(set(dp_sizes)) == 1 else dp_sizes
            global_latent = allgather(
                latent_in.contiguous(), sizes, self._tp_group, self._process_group
            )
            global_experts = allgather(
                selected_experts.contiguous(), sizes, self._tp_group, self._process_group
            )
            global_scales = allgather(
                final_scales.contiguous(), sizes, self._tp_group, self._process_group
            )
            global_out = run_mxfp4_clamped_relu2_moe(
                global_latent,
                packed,
                global_experts,
                global_scales,
                clamp_value=self.activation_clamp_value,
                ep_rank=self.moe_ep_rank,
                ep_size=self.moe_ep_size,
                tp_rank=self.moe_tp_rank,
                tp_size=self.moe_tp_size,
                mapping=None,
                backend=moe_backend,
            )
            routed_latent = reducescatter(
                global_out.contiguous(), sizes, self._tp_group, self._process_group
            )
        else:
            local_out = run_mxfp4_clamped_relu2_moe(
                latent_in,
                packed,
                selected_experts,
                final_scales,
                clamp_value=self.activation_clamp_value,
                ep_rank=self.moe_ep_rank,
                ep_size=self.moe_ep_size,
                tp_rank=self.moe_tp_rank,
                tp_size=self.moe_tp_size,
                mapping=None,
                backend=moe_backend,
            )
            routed_latent = self.tp_reduce(local_out)

        if local_rows == 0:
            return routed_input

        routed_normed = rms_norm(routed_latent, self.w[f"{prefix}fc2_norm"], self.eps)
        routed_out = _linear(routed_normed, self.w[f"{prefix}fc2_latent"])

        shared_up = clamped_relu2(
            _linear(shared_input, self.w[f"{prefix}shared_up"]),
            clamp_value=self.activation_clamp_value,
        )
        shared_out = self.tp_reduce(_linear(shared_up, self.w[f"{prefix}shared_down"]))
        return routed_out + shared_out

    def validate_attention_metadata(self, attn_metadata: Any, rows: int) -> None:
        """Validate step attention metadata invariants when ``TRTLLM_MODELING_V2_VALIDATE=1``."""
        if attn_metadata is None:
            raise ValueError("attn_metadata must not be None")

        required = ("num_seqs", "num_contexts", "num_ctx_tokens", "max_seq_len")
        missing = [name for name in required if getattr(attn_metadata, name, None) is None]
        if missing:
            raise ValueError(f"attn_metadata missing required fields: {', '.join(missing)}")

        num_seqs = int(attn_metadata.num_seqs)
        num_contexts = int(attn_metadata.num_contexts)
        num_ctx_tokens = int(attn_metadata.num_ctx_tokens)
        max_seq_len = int(attn_metadata.max_seq_len)

        if num_seqs < 0 or num_contexts < 0 or num_contexts > num_seqs:
            raise ValueError(
                f"Invalid batch counts: num_contexts={num_contexts}, num_seqs={num_seqs}"
            )
        if num_ctx_tokens < 0 or num_ctx_tokens > rows:
            raise ValueError(
                f"Invalid context token count: num_ctx_tokens={num_ctx_tokens}, rows={rows}"
            )
        if rows > 0 and num_seqs == 0:
            raise ValueError(f"Non-empty step has rows={rows} with num_seqs=0")
        if rows > 0 and max_seq_len <= 0:
            raise ValueError(f"attn_metadata.max_seq_len must be positive; got {max_seq_len}")

        num_gens = num_seqs - num_contexts
        gen_tokens = rows - num_ctx_tokens
        if num_gens == 0 and gen_tokens != 0:
            raise ValueError(
                f"Context-only batch has rows={rows} != num_ctx_tokens={num_ctx_tokens}"
            )
        if num_gens > 0 and gen_tokens <= 0:
            raise ValueError(
                f"Batch has {num_gens} generation sequences but only {gen_tokens} generation tokens"
            )

        capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        if rows > 0 and not capturing:
            seq_raw = getattr(attn_metadata, "seq_lens", None)
            if seq_raw is None:
                seq_raw = getattr(attn_metadata, "prompt_lens", None)
            seq_list: list[int] | None = None
            if isinstance(seq_raw, torch.Tensor) and seq_raw.device.type == "cpu":
                if seq_raw.numel() < num_seqs:
                    raise ValueError(
                        f"attn_metadata.seq_lens has {seq_raw.numel()} entries for num_seqs={num_seqs}"
                    )
                seq_list = [int(v) for v in seq_raw[:num_seqs].tolist()]
            elif seq_raw is not None and not isinstance(seq_raw, torch.Tensor):
                if len(seq_raw) < num_seqs:
                    raise ValueError(
                        f"attn_metadata.seq_lens has {len(seq_raw)} entries for num_seqs={num_seqs}"
                    )
                seq_list = [int(v) for v in seq_raw[:num_seqs]]
            if seq_list is not None:
                if any(v < 0 for v in seq_list):
                    raise ValueError(f"attn_metadata.seq_lens contains negative length: {seq_list}")
                if sum(seq_list) != rows:
                    raise ValueError(
                        f"sum(attn_metadata.seq_lens[:{num_seqs}])={sum(seq_list)} != rows={rows}"
                    )

            kv_raw = getattr(attn_metadata, "kv_lens_runtime", None)
            if kv_raw is None:
                kv_raw = getattr(attn_metadata, "kv_lens", None)
            kv_list: list[int] | None = None
            if isinstance(kv_raw, torch.Tensor) and kv_raw.device.type == "cpu":
                if kv_raw.numel() < num_seqs:
                    raise ValueError(
                        f"attn_metadata.kv_lens has {kv_raw.numel()} entries for num_seqs={num_seqs}"
                    )
                kv_list = [int(v) for v in kv_raw[:num_seqs].tolist()]
            elif kv_raw is not None and not isinstance(kv_raw, torch.Tensor):
                if len(kv_raw) < num_seqs:
                    raise ValueError(
                        f"attn_metadata.kv_lens has {len(kv_raw)} entries for num_seqs={num_seqs}"
                    )
                kv_list = [int(v) for v in kv_raw[:num_seqs]]
            if kv_list is not None:
                if any(v <= 0 or v > max_seq_len for v in kv_list):
                    raise ValueError(
                        f"attn_metadata.kv_lens out of range (0, {max_seq_len}]: {kv_list}"
                    )
                if seq_list is not None and any(kv < sl for kv, sl in zip(kv_list, seq_list)):
                    raise ValueError(
                        f"attn_metadata.kv_lens {kv_list} has entry smaller than seq_lens {seq_list}"
                    )

        if self.index_topk is not None:
            if self.index_topk <= 0 or self.index_topk % 4 != 0:
                raise ValueError(
                    f"Sparse attention requires positive index_topk divisible by 4; got {self.index_topk}"
                )
            meta_topk = getattr(attn_metadata, "num_sparse_topk", None)
            if meta_topk is not None and int(meta_topk) > 0 and int(meta_topk) != self.index_topk:
                raise ValueError(
                    f"attn_metadata.num_sparse_topk ({meta_topk}) != model index_topk ({self.index_topk})"
                )

        if rows == 0:
            return

        kv_mgr = getattr(attn_metadata, "kv_cache_manager", None)
        if kv_mgr is None:
            raise ValueError("attn_metadata.kv_cache_manager must not be None for non-empty steps")

        from .ops.attention.fp8_dsa_indexer import INDEXER_CACHE_BYTES_PER_TOKEN
        from .ops.attention.sparse_mqa_fp8 import FP8_ROW_BYTES

        index_scales = getattr(kv_mgr, "index_scales", None)
        if isinstance(index_scales, Mapping):
            for layer_key, scale in index_scales.items():
                if int(scale) <= 0:
                    raise ValueError(
                        f"kv_cache_manager.index_scales[{layer_key!r}] must be positive; got {scale}"
                    )
        elif index_scales is not None:
            for idx_pos, scale in enumerate(index_scales):
                if int(scale) <= 0:
                    raise ValueError(
                        f"kv_cache_manager.index_scales[{idx_pos}] must be positive; got {scale}"
                    )

        use_fp8 = bool(getattr(kv_mgr, "use_fp8_sparse_mqa", False))
        attn_layers = [i for i, k in enumerate(self.kinds) if k == _ATTN_MOE]
        if use_fp8:
            if not hasattr(kv_mgr, "get_sparse_mqa_fp8_kv_buffer"):
                raise ValueError(
                    "FP8 sparse-MQA kv_cache_manager must provide get_sparse_mqa_fp8_kv_buffer"
                )
            for layer_idx in attn_layers:
                buf = kv_mgr.get_sparse_mqa_fp8_kv_buffer(layer_idx)
                if (
                    buf is None
                    or buf.ndim != 3
                    or buf.dtype != torch.uint8
                    or buf.shape[2] != FP8_ROW_BYTES
                ):
                    raise ValueError(
                        f"Layer {layer_idx} FP8 sparse-MQA KV buffer must be 3D uint8 "
                        f"[..., {FP8_ROW_BYTES}]; got "
                        f"{None if buf is None else (buf.dtype, tuple(buf.shape))}"
                    )
            if (
                self.mtp_enabled
                and kv_mgr.get_sparse_mqa_fp8_kv_buffer(self.num_layers) is not None
            ):
                raise ValueError(
                    f"MTP layer {self.num_layers} must use BF16 KV cache, not FP8 sparse-MQA buffer"
                )
        else:
            if getattr(kv_mgr, "layer_offsets", None) is None:
                raise ValueError("BF16 kv_cache_manager must provide layer_offsets")
            if getattr(attn_metadata, "kv_cache_block_offsets", None) is None:
                raise ValueError("BF16 attention requires attn_metadata.kv_cache_block_offsets")
            if getattr(attn_metadata, "host_kv_cache_pool_mapping", None) is None:
                raise ValueError("BF16 attention requires attn_metadata.host_kv_cache_pool_mapping")

        if self.index_topk is not None:
            full_indexer_layers = [i for i in attn_layers if self.index_sharing[i] == "full"]
            if full_indexer_layers and hasattr(kv_mgr, "get_index_k_buffers"):
                first_idx = full_indexer_layers[0]
                k_buf, k_scales = kv_mgr.get_index_k_buffers(first_idx)
                if k_buf is None:
                    raise ValueError(f"Indexer layer {first_idx} missing index K cache buffer")
                if k_scales is None:
                    if (
                        k_buf.dtype != torch.uint8
                        or k_buf.shape[-1] != INDEXER_CACHE_BYTES_PER_TOKEN
                    ):
                        raise ValueError(
                            f"Fused indexer K cache at layer {first_idx} must be uint8 with "
                            f"last dim {INDEXER_CACHE_BYTES_PER_TOKEN}; got "
                            f"{k_buf.dtype} {tuple(k_buf.shape)}"
                        )
                else:
                    if (
                        k_buf.dtype != torch.float8_e4m3fn
                        or k_buf.shape[-1] != self.index_head_dim
                        or k_scales.dtype != torch.float32
                    ):
                        raise ValueError(
                            f"Separate indexer K cache at layer {first_idx} must be "
                            f"(float8_e4m3fn [..., {self.index_head_dim}], float32); got "
                            f"({k_buf.dtype} {tuple(k_buf.shape)}, {k_scales.dtype} {tuple(k_scales.shape)})"
                        )

        if any(k in (_GDP, _GDP_MOE) for k in self.kinds):
            mamba_meta = getattr(attn_metadata, "mamba_metadata", None)
            state_indices = getattr(mamba_meta, "state_indices", None)
            if state_indices is None or len(state_indices) < num_seqs:
                raise ValueError(
                    f"GDP layers require attn_metadata.mamba_metadata.state_indices "
                    f"with at least {num_seqs} entries"
                )

    def _select_target(self, attn_metadata: AttentionMetadata) -> PrefillTarget | DecodeTarget:
        """Select ``DecodeTarget`` for pure decode steps and ``PrefillTarget`` otherwise."""
        if int(getattr(attn_metadata, "num_contexts", 0)) == 0:
            return self.decode_target
        return self.prefill_target

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Dispatch to ``DecodeTarget`` or ``PrefillTarget`` and execute the step."""
        target = self._select_target(attn_metadata)
        return target.forward(
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )


class Mistral5FlashForCausalLM(DecoderModelForCausalLM):
    """Mistral 5 Flash CausalLM shell with FP32 logits and repeated MTP drafting."""

    decoder_cls: type[Mistral5FlashDecoder] = Mistral5FlashDecoder
    step_targets = (PrefillTarget, DecodeTarget)
    moe_impls_honored: frozenset[str] = frozenset()
    draft_moe_impls_honored: frozenset[str] = frozenset()
    resets_recurrent_state_in_context = True

    @classmethod
    def get_preferred_kv_cache_manager_version(cls, pretrained_config: Any = None) -> str:
        del pretrained_config
        return "V2"

    @classmethod
    def requires_kv_cache_manager_v2(cls, pretrained_config: Any = None) -> bool:
        del pretrained_config
        return True

    @staticmethod
    def get_num_mtp_layers(pretrained_config: Any) -> int | None:
        num_layers = getattr(pretrained_config, "mtp_num_hidden_layers", None)
        if num_layers is None:
            num_layers = getattr(pretrained_config, "num_nextn_predict_layers", None)
        if (
            num_layers is not None
            and num_layers > 0
            and getattr(pretrained_config, "mtp_use_repeated_layer", False)
        ):
            return 1
        return None

    def __init__(self, model_config: Any) -> None:
        cfg = model_config.pretrained_config
        if not isinstance(cfg, Mistral5FlashConfig) and hasattr(cfg, "text_config"):
            cfg = cfg.text_config
            model_config.pretrained_config = cfg
        super().__init__(
            self.decoder_cls(model_config),
            config=model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )
        if getattr(cfg, "unemb_logits_in_fp32", True):
            self.logits_processor = Fp32LogitsProcessor()

        self.draft_model = None
        self.spec_worker = None
        if self.model.mtp_enabled:
            from tensorrt_llm._torch.speculative import (
                get_spec_worker,
                should_use_separate_draft_kv_cache,
            )

            from .mtp import DraftModel

            spec = model_config.spec_config
            self.draft_model = DraftModel(self.model, self.lm_head, self.logits_processor)
            self.spec_worker = get_spec_worker(
                spec,
                model_config,
                model_config.mapping,
                use_separate_draft_kv_cache=should_use_separate_draft_kv_cache(spec),
            )

    def set_guided_decoder(self, guided_decoder: Any) -> bool:
        return self.spec_worker is not None and self.spec_worker.set_guided_decoder(guided_decoder)

    def forward(
        self,
        attn_metadata: Any,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        return_context_logits: bool = False,
        spec_metadata: Any = None,
        lora_params: Any = None,
        raw_input_ids: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        if self.spec_worker is None:
            return super().forward(
                attn_metadata,
                input_ids,
                position_ids,
                inputs_embeds,
                return_context_logits,
                spec_metadata,
                lora_params,
                **kwargs,
            )
        if spec_metadata is None:
            raise ValueError("MTP requires speculative decoding metadata.")
        hidden = self.model(
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        gathered_hidden = hidden if hidden.shape[0] == 0 else hidden[spec_metadata.gather_ids]
        logits = self.logits_processor(gathered_hidden, self.lm_head, attn_metadata, True)
        return self.spec_worker(
            input_ids=input_ids if input_ids is not None else raw_input_ids,
            position_ids=position_ids,
            hidden_states=hidden,
            logits=logits,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            draft_model=self.draft_model,
            resource_manager=kwargs.get("resource_manager"),
        )

    def post_load_weights(self) -> None:
        self.model.post_load_weights()

    def load_weights(self, weights: Mapping[str, Any], *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        self.weight_loader(self, weights)
        self.post_load_weights()
