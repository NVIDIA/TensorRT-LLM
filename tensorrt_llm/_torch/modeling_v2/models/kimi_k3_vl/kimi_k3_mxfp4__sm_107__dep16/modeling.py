# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3 MXFP4 on Rubin (sm_107), dep16: attention DP over 16 ranks, routed experts over MoE EP16.

The checkpoint is the vision-language model's Kimi K3 MXFP4 export: routed experts MXFP4 with a UE8M0 scale per 32
values (compressed-tensors ``mxfp4-pack-quantized``), every other weight BF16, the router FP32. This ModelCore is
text only: it builds no vision tower and reads none of its checkpoint tensors (``weights.py``). The MLA latent KV
cache is BF16 in KV cache manager V2 (``kv_cache.py``). There is no speculative decoding. The same code serves an
aggregated server and a disaggregated generation or context server.

The text model (``K3TextModel``) has 93 decoder layers (``K3DecoderLayer``): 69 KDA layers (``K3KdaLayer``) and 24
MLA layers (``K3MLARuntime`` over ``mla.K3GatedMLA``), per the 1-indexed ``linear_attn_config`` lists. Layer 0 has a
dense SiTU MLP; layers 1..92 the latent MoE (``moe.K3MoE``). Before each sublayer and at the output, each token mixes
a bank of earlier sublayer inputs (the attention residual) and normalizes the mix: one CuTe DSL kernel
(``ops/norm/attn_res_mix``) that also adds the previous layer's MLP output and stores a snapshot into the bank.

``PrefillTarget`` serves steps with context rows, ``DecodeTarget`` generation-only steps (the captured decode
graphs). Their forward is the text model's. A KDA layer runs, per step:

* prefill: the [q | k | v | g] GEMM, the state reset of fresh requests (``ops/kda/reset_state_rows``), the packed
  convolution (``kda_prefill_conv``), the [f_a | b] and f_b gate GEMMs, the BT16 chunked delta rule
  (``kda_prefill``), the gated output norm (``ops/kda/gated_rmsnorm``) and o_proj;
* decode: the [q | k | v | g] GEMM beside the gate GEMMs, the fused one-token decode on the live pools
  (``ops/kda/kda_decode``) and o_proj.

Every KDA GEMM runs through ``ops/gemm/k3_cute_gemm.linear``.

Fine-grained sync (FGS, ``fgs.py``): with ``K3Mxfp4Dep16Constants.fgs``, decode kernels in a chain read their
inputs while the producer still runs and publish their outputs early. Each edge tensor is a slot armed with the BF16
-0.0 sentinel; the consumer checks each 16-byte chunk (TMA ``report_valid`` or a software poll) and the producer
never stores -0.0. The KDA chain of a decode step at 8..64 rows is: pre-attention mix -> x_norm -> qkvg GEMM and
[f_a | b] GEMM -> f_b GEMM -> decode core -> o_proj. The MLA and MoE chains are in ``mla.py`` and ``moe.py``. With
``fgs`` False the ModelCore builds no edge and every kernel runs its plain build.

Routing (``routing.py``) checks every requirement of this ModelCore and passes the FGS switch to it
(``model_config.extra_attrs``).
"""

from __future__ import annotations

import copy
import dataclasses
import math
from dataclasses import replace
from typing import Any, ClassVar, Dict, List, Literal, Optional, Tuple

import torch
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._features import KvCacheBlockReuse
from tensorrt_llm._torch.modeling_v2._router_index import disable_v2_by_default
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.nccl_window_tensor_scope import nccl_window_tensor_scoped_module
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._torch.utils import AuxStreamType
from tensorrt_llm.inputs.multimodal import MultimodalParams
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization import QuantAlgo

from ..common.multi_stream import maybe_execute_in_parallel
from ..common.weight_io import check_text_only
from ..ops.activation.sm107_mlp import GatedMlp
from ..ops.common.sm107_launch import log_constants
from ..ops.norm.sm107_norm import RMSNormWeight, rms_norm
from ..ops.ssm.kda_prefill import kda_prefill
from ..ops.ssm.kda_prefill_conv import kda_prefill_conv
from ..routing import KIMI_K3_FGS_EXTRA_ATTR
from . import fgs
from . import weights as core_weights
from .kernels.kda.fused_decode import pack_conv_weight
from .kv_cache import CountFirstAdmission, K3Dep16HybridCacheManager, KdaMetadata
from .mla import K3GatedMLA
from .moe import K3MoE
from .moe import mix_out as moe_mix_out
from .ops.gemm.k3_cute_gemm import linear
from .ops.gemm.k3_cute_gemm import reserve_scratch as reserve_gemm_scratch
from .ops.kda.gated_rmsnorm import gated_rmsnorm
from .ops.kda.kda_decode import kda_decode
from .ops.kda.reset_state_rows import reset_state_rows
from .ops.norm.attn_res_mix import attn_res_mix


@dataclasses.dataclass(frozen=True)
class K3Mxfp4Dep16Constants:
    """What this ModelCore runs. Routing sets ``fgs`` for each load; the other fields are fixed."""

    # The FGS edges of the decode KDA, MLA and MoE chains. False builds no edge on the same kernels.
    fgs: bool = True
    # Device memory, in bytes, the engine leaves outside the PyTorch memory cap
    # (``RuntimeHooks.torch_mem_safety_margin``).
    torch_mem_safety_margin: int = 4 * 1024**3


CONSTANTS = K3Mxfp4Dep16Constants()


def resolve_constants(model_config: ModelConfig) -> K3Mxfp4Dep16Constants:
    """``CONSTANTS`` with the FGS switch routing passes in ``model_config.extra_attrs`` (``TRTLLM_KIMI_K3_FGS``)."""
    return replace(
        CONSTANTS, fgs=bool(model_config.extra_attrs.get(KIMI_K3_FGS_EXTRA_ATTR, CONSTANTS.fgs))
    )


def _weight_holder(*shape: int, dtype: torch.dtype) -> nn.Module:
    """A module that holds one uninitialized ``weight`` parameter under the checkpoint's name."""
    holder = nn.Module()
    holder.weight = nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)
    return holder


def _is_kda_layer(cfg, layer_idx: int) -> bool:
    return (layer_idx + 1) in cfg.linear_attn_config["kda_layers"]


def _is_mla_layer(cfg, layer_idx: int) -> bool:
    return (layer_idx + 1) in cfg.linear_attn_config["full_attn_layers"]


X_NORM = "kda.x_norm"
BFA = "kda.bfa"
GATE = "kda.g"
QKVG = "kda.qkvg"
CORE = "kda.core_o"

#: Decode steps of up to this many rows run the [f_a | b] -> f_b gate GEMMs on the auxiliary stream beside the
#: [q | k | v | g] GEMM (outside a chain).
KDA_BFA_MULTISTREAM_MAX_ROWS = 128


def _declare_chain(layer_idx: int, hidden: int, bfa_width: int, proj_size: int) -> None:
    """Declare the chain edges of one KDA layer (``CORE`` is declared with the o_proj-input edges)."""
    if not fgs.chain() or fgs.MIN_ROWS > fgs.MAX_ROWS:
        return
    for name, width in (
        (X_NORM, hidden),
        (BFA, bfa_width),
        (GATE, proj_size),
        (QKVG, 4 * proj_size),
    ):
        fgs.declare(name, width, layer_idx)


def _chain_acquire(name: str, rows: int, readers: int = 1):
    return fgs.acquire(name, rows, readers=readers) if fgs.chain() else None


def _chain_project(
    x2d: torch.Tensor,
    bfa_weight: torch.Tensor,
    f_b_weight: torch.Tensor,
    qkvg_weight: torch.Tensor,
    head_dim: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple]]:
    """The decode projections into fresh slots on the current stream: ``(qkvg, bfa, g, leases)``, or None (and
    nothing launched) when the chain does not cover the batch. The decode core consumes the leases."""
    rows = x2d.shape[0]
    leases = []
    for name, readers in ((BFA, 2), (GATE, 1), (QKVG, 1)):
        lease = _chain_acquire(name, rows, readers)
        if lease is None:
            for held in leases:
                fgs.release(held)
            return None
        leases.append(lease)
    bfa, g, qkvg = (lease.tensor for lease in leases)
    linear(x2d, qkvg_weight, qkvg)
    linear(x2d, bfa_weight, bfa)
    linear(bfa[:, :head_dim], f_b_weight, g)
    return qkvg, bfa, g, tuple(leases)


class K3KdaLayer(nn.Module):
    """Kimi K3's KDA layer at attention DP: 96 heads x 128, a width-4 short convolution, the full-rank sigmoid output
    gate, a negative gate lower bound and the FP32 recurrent state of the cache manager (module docstring)."""

    def __init__(self, cfg, layer_idx: int, aux_stream: Optional[torch.cuda.Stream]) -> None:
        super().__init__()
        lin = cfg.linear_attn_config
        self.hidden_size = cfg.hidden_size
        self.layer_idx = layer_idx
        self.head_dim = lin["head_dim"]
        self.conv_size = lin["short_conv_kernel_size"]
        self.gate_lower_bound = lin.get("gate_lower_bound", None)
        lower_bound = self.gate_lower_bound
        if (
            self.head_dim != 128
            or self.conv_size != 4
            or not lin.get("use_full_rank_gate", True)
            or lower_bound is None
            or not math.isfinite(lower_bound)
            or lower_bound >= 0
        ):
            raise ValueError(
                "the Kimi K3 KDA layer runs head_dim 128, a width-4 convolution, the full-rank output gate and a "
                f"finite negative gate_lower_bound (got {lin})"
            )
        self.num_heads = lin["num_heads"]
        d = self.proj_size = self.num_heads * self.head_dim
        hidden = self.hidden_size
        bf16 = torch.bfloat16

        self.q_proj = _weight_holder(d, hidden, dtype=bf16)
        self.k_proj = _weight_holder(d, hidden, dtype=bf16)
        self.v_proj = _weight_holder(d, hidden, dtype=bf16)
        self.g_proj = _weight_holder(d, hidden, dtype=bf16)
        self.q_conv1d = _weight_holder(d, 1, self.conv_size, dtype=bf16)
        self.k_conv1d = _weight_holder(d, 1, self.conv_size, dtype=bf16)
        self.v_conv1d = _weight_holder(d, 1, self.conv_size, dtype=bf16)
        self.f_a_proj = _weight_holder(self.head_dim, hidden, dtype=bf16)
        self.f_b_proj = _weight_holder(d, self.head_dim, dtype=bf16)
        self.b_proj = _weight_holder(self.num_heads, hidden, dtype=bf16)
        self.o_proj = _weight_holder(hidden, d, dtype=bf16)
        self.o_norm = RMSNormWeight(self.head_dim, cfg.rms_norm_eps, dtype=bf16)
        # A_log and dt_bias keep the checkpoint's FP32. Initialized: uninitialized memory can hold NaN patterns, and a
        # dummy load keeps these values.
        self.A_log = nn.Parameter(
            torch.log(torch.empty(self.num_heads, dtype=torch.float32).uniform_(1, 16)),
            requires_grad=False,
        )
        self.dt_bias = nn.Parameter(
            torch.empty(d, dtype=torch.float32).uniform_(math.log(1e-3), math.log(1e-1)),
            requires_grad=False,
        )

        # Built by post_load_weights: the fused [q | k | v | g] and [f_a | b] weights (the projections keep row views
        # of them), the FP32 [3, 4, D] decode and BF16 [3 D, 4] prefill convolution weights, and the FP32 A_log,
        # dt_bias and o_norm weight.
        self._qkvg_proj_weight: Optional[torch.Tensor] = None
        self._bfa_proj_weight: Optional[torch.Tensor] = None
        self._decode_conv_weight: Optional[torch.Tensor] = None
        self._prefill_conv_weight: Optional[torch.Tensor] = None
        self._A_log_f32 = self._dt_bias_f32 = self._onorm_w_f32 = None
        self._projection_aux_stream = aux_stream
        self._projection_fork_event = torch.cuda.Event()
        self._projection_join_event = torch.cuda.Event()
        # The decode core's output buffer, allocated by the first (eager) decode; its address stays fixed for the
        # captured graphs.
        self._o_dense: Optional[torch.Tensor] = None
        self._o_proj_out: Optional[torch.Tensor] = None

        fgs.declare(CORE, d, layer_idx)
        _declare_chain(layer_idx, hidden, self.head_dim + self.num_heads, d)

    def post_load_weights(self) -> None:
        """Fuse the projection weights and build the kernels' constant weights, once the weight values are in."""
        if self._qkvg_proj_weight is not None or self.q_proj.weight.device.type != "cuda":
            return
        with torch.no_grad():
            self._qkvg_proj_weight = self._merge_projection_weights(
                (self.q_proj, self.k_proj, self.v_proj, self.g_proj)
            )
            self._bfa_proj_weight = self._merge_projection_weights(
                (self.f_a_proj, self.b_proj), pad_rows_to=8
            )
            convs = (self.q_conv1d, self.k_conv1d, self.v_conv1d)
            self._decode_conv_weight = pack_conv_weight(
                *(
                    conv.weight.detach().squeeze(1).transpose(0, 1).to(torch.bfloat16).contiguous()
                    for conv in convs
                )
            )
            self._prefill_conv_weight = (
                torch.cat([conv.weight.detach().squeeze(1) for conv in convs], dim=0)
                .to(torch.bfloat16)
                .contiguous()
            )
            self._A_log_f32 = self.A_log.detach().float().contiguous()
            self._dt_bias_f32 = self.dt_bias.detach().float().contiguous()
            self._onorm_w_f32 = self.o_norm.weight.detach().float().contiguous()

    @staticmethod
    def _merge_projection_weights(modules, pad_rows_to: int = 1) -> torch.Tensor:
        """Concatenate the modules' weights (zero rows up to a multiple of ``pad_rows_to``) and repoint each module
        to its row view of the result."""
        weights = [module.weight.data for module in modules]
        padding = (-sum(weight.shape[0] for weight in weights)) % pad_rows_to
        if padding:
            weights.append(weights[0].new_zeros((padding, weights[0].shape[1])))
        fused = torch.cat(weights, dim=0).contiguous()
        offset = 0
        for module in modules:
            rows = module.weight.shape[0]
            module.weight.data = fused[offset : offset + rows]
            offset += rows
        return fused

    def forward(
        self, hidden_states: torch.Tensor, attn_metadata: AttentionMetadata
    ) -> torch.Tensor:
        """The core of the step's prefill rows, then of its decode rows, projected by o_proj; padding rows (a padded
        step run eagerly) come out as zeros."""
        core = self._forward_impl(hidden_states, attn_metadata)
        num_padding_rows = hidden_states.shape[0] - attn_metadata.num_tokens
        if num_padding_rows > 0:
            padded = torch.cat([core, core.new_zeros((num_padding_rows,) + core.shape[1:])])
            # The concatenation is the CORE slot's reader; o_proj then reads the padded copy.
            lease = fgs.lease_containing(core)
            if lease is not None:
                fgs.consumed(lease)
            core = padded
        core = core.reshape(-1, self.proj_size)
        if fgs.lease_containing(core) is None:
            return linear(core, self.o_proj.weight)
        # A decode core in a CORE slot makes this GEMM its FGS consumer, which starts before earlier grids end: its
        # output is a persistent buffer, not an allocator block they may still read.
        rows = core.shape[0]
        if self._o_proj_out is None:
            assert not torch.cuda.is_current_stream_capturing(), (
                "KDA o_proj captured before an eager decode allocated its output buffer"
            )
            self._o_proj_out = core.new_empty(self._o_dense.shape[0], self.o_proj.weight.shape[0])
        assert self._o_proj_out.shape[0] >= rows, (
            f"KDA o_proj output buffer holds {self._o_proj_out.shape[0]} rows but the decode batch is {rows}"
        )
        return linear(core, self.o_proj.weight, self._o_proj_out[:rows])

    def _forward_impl(
        self, hidden_states: torch.Tensor, attn_metadata: AttentionMetadata
    ) -> torch.Tensor:
        mamba_metadata = attn_metadata.mamba_metadata
        num_prefills = attn_metadata.num_contexts
        num_ctx_tokens = attn_metadata.num_ctx_tokens
        num_tokens = attn_metadata.num_tokens
        batch_size = attn_metadata.seq_lens.shape[0]
        num_decodes = batch_size - num_prefills
        layer_cache = attn_metadata.kv_cache_manager.mamba_layer_cache(self.layer_idx)
        conv_pool = layer_cache.conv  # [slots, 3D, W - 1] bf16
        ssm_pool = layer_cache.temporal  # [slots, H, V, K] fp32
        cores: List[torch.Tensor] = []
        if num_prefills > 0:
            cores.append(
                self.forward_prefill(
                    hidden_states[:num_ctx_tokens],
                    mamba_metadata,
                    num_prefills,
                    conv_pool,
                    ssm_pool,
                )
            )
        if num_decodes > 0:
            assert num_tokens - num_ctx_tokens == num_decodes, (
                f"one token per generation request: {num_tokens - num_ctx_tokens} rows for {num_decodes} requests"
            )
            cores.append(
                self.forward_decode(
                    hidden_states[num_ctx_tokens:num_tokens],
                    conv_pool,
                    ssm_pool,
                    mamba_metadata.state_indices[num_prefills:batch_size],
                    # The core slot must reach o_proj as is, which a mixed step's concatenation breaks.
                    fgs_slot=num_prefills == 0,
                )
            )
        return cores[0] if len(cores) == 1 else torch.cat(cores, dim=0)

    def _project_gate_inputs(self, x2d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(beta, forget_gate)`` from the fused [f_a | b] GEMM and f_b; beta stays a column view."""
        hd, H = self.head_dim, self.num_heads
        bfa = linear(x2d, self._bfa_proj_weight)
        return bfa[:, hd : hd + H], linear(bfa[:, :hd], self.f_b_proj.weight)

    def forward_prefill(
        self,
        x2d: torch.Tensor,
        mamba_metadata: KdaMetadata,
        num_prefills: int,
        conv_pool: torch.Tensor,
        ssm_pool: torch.Tensor,
    ) -> torch.Tensor:
        """Packed convolution, BT16 chunked delta rule on the indexed state pool, gated output norm."""
        d, hd, H = self.proj_size, self.head_dim, self.num_heads
        tokens = x2d.shape[0]
        slot_indices = mamba_metadata.state_indices[:num_prefills]
        has_init = mamba_metadata.has_initial_states[:num_prefills]
        qkvg = linear(x2d, self._qkvg_proj_weight)
        # Fresh requests start from a zero state; the packed convolution clears their conv rows itself.
        reset_state_rows(ssm_pool, slot_indices, has_init)
        q, k, v = kda_prefill_conv(
            qkvg,
            self._prefill_conv_weight,
            conv_pool,
            mamba_metadata.query_start_loc[: num_prefills + 1],
            slot_indices,
            has_init,
            mamba_metadata.kda_max_seqlen,
        )
        beta, g = self._project_gate_inputs(x2d)
        o = kda_prefill(
            q,
            k,
            v,
            g.view(1, tokens, H, hd),
            beta.unsqueeze(0),
            ssm_pool,
            slot_indices,
            mamba_metadata.query_start_loc_long[: num_prefills + 1],
            self._A_log_f32,
            self._dt_bias_f32,
            hd**-0.5,
            self.gate_lower_bound,
            "bt16",
            mamba_metadata.kda_max_seqlen,
            mamba_metadata.kda_seq_order,
            mamba_metadata.kda_cu_chunks,
        )
        core = gated_rmsnorm(
            o.reshape(-1, hd),
            qkvg[:, 3 * d : 4 * d].view(tokens, H, hd),
            self.o_norm.weight,
            self.o_norm.variance_epsilon,
        )
        return core.view(tokens, H, hd)

    def forward_decode(
        self,
        x2d: torch.Tensor,
        conv_pool: torch.Tensor,
        ssm_pool: torch.Tensor,
        slot_indices: torch.Tensor,
        fgs_slot: bool,
    ) -> torch.Tensor:
        """One-token decode: the projections, then the fused decode on the live pools by slot (output norm in the
        kernel). In a decode-only step it is the KDA chain's core (module docstring)."""
        d, hd, H, B = self.proj_size, self.head_dim, self.num_heads, x2d.shape[0]
        if self._o_dense is None:
            assert not torch.cuda.is_current_stream_capturing(), (
                "KDA decode captured before an eager decode allocated its output buffer"
            )
            self._o_dense = torch.empty(
                max(conv_pool.shape[0], B), H, hd, dtype=torch.bfloat16, device=x2d.device
            )
        assert self._o_dense.shape[0] >= B, (
            f"KDA decode output buffer holds {self._o_dense.shape[0]} rows but the decode batch is {B}; "
            "reallocating would corrupt previously captured CUDA graphs"
        )
        output = self._o_dense[:B]

        chain_proj = (
            _chain_project(
                x2d, self._bfa_proj_weight, self.f_b_proj.weight, self._qkvg_proj_weight, hd
            )
            if fgs_slot
            else None
        )
        if chain_proj is not None:
            qkvg, bfa, g, leases = chain_proj
            beta = bfa[:, hd : hd + H]
        else:
            qkvg, (beta, g) = maybe_execute_in_parallel(
                lambda: linear(x2d, self._qkvg_proj_weight),
                lambda: self._project_gate_inputs(x2d),
                self._projection_fork_event,
                self._projection_join_event,
                self._projection_aux_stream if B <= KDA_BFA_MULTISTREAM_MAX_ROWS else None,
                disable_on_compile=True,
            )

        producer = fgs.producer_early(B)
        if producer and chain_proj is not None:
            lease = fgs.acquire(CORE, B)
            if lease is not None:
                output = lease.tensor.view(B, H, hd)
        kda_decode(
            qkvg[:, : 3 * d],
            self._decode_conv_weight,
            conv_pool,
            g,
            beta,
            self._A_log_f32,
            self._dt_bias_f32,
            slot_indices,
            ssm_pool,
            qkvg[:, 3 * d : 4 * d].unflatten(-1, (H, hd)),
            self._onorm_w_f32,
            output,
            lower_bound=self.gate_lower_bound,
            norm_eps=self.o_norm.variance_epsilon,
            scale=hd**-0.5,
            fgs_producer=producer,
            fgs_consumer=chain_proj is not None,
        )
        if chain_proj is not None:
            for lease in chain_proj[3]:
                fgs.consumed(lease)
        return output


def _attn_res(
    prefix: torch.Tensor,
    bank: torch.Tensor,
    proj: nn.Module,
    norm: RMSNormWeight,
    output_norm: RMSNormWeight,
    **kwargs,
):
    """The attention-residual mix of ``prefix`` (``+ addend``) over ``bank`` and the RMSNorm of ``output_norm``."""
    return attn_res_mix(
        prefix,
        bank,
        proj.weight.reshape(-1),
        norm.weight,
        norm.variance_epsilon,
        out_norm_weight=output_norm.weight,
        out_norm_eps=output_norm.variance_epsilon,
        **kwargs,
    )


def resolve_attention_quant_config(
    config: Optional[ModelConfig], layer_idx: int, projection: str
) -> QuantConfig:
    """The quant config of one MLA projection, with the checkpoint's exclusions; routing admits only BF16 ones."""
    if config is None:
        return QuantConfig()
    global_config = config.quant_config or QuantConfig()
    names = [
        f"{prefix}layers.{layer_idx}.self_attn.{projection}"
        for prefix in ("language_model.model.", "model.", "")
    ]
    if any(global_config.is_module_excluded_from_quantization(name) for name in names):
        return QuantConfig(kv_cache_quant_algo=global_config.kv_cache_quant_algo)
    declarations = config.quant_config_dict or {}
    matches = [declarations[name] for name in names if name in declarations]
    if matches:
        selected = matches[0]
        if any(match.quant_algo != selected.quant_algo for match in matches[1:]):
            raise ValueError(f"Conflicting Kimi K3 quantization aliases for {names[0]}")
    elif global_config.quant_algo == QuantAlgo.MIXED_PRECISION:
        selected = QuantConfig()
    else:
        selected = global_config
    if selected.quant_algo is not None:
        raise ValueError(
            f"Kimi K3 attention projection {names[0]} is quantized as {selected.quant_algo}; "
            "this ModelCore loads BF16 attention projections"
        )
    result = copy.copy(selected)
    result.kv_cache_quant_algo = global_config.kv_cache_quant_algo
    return result


class K3MLARuntime(nn.Module):
    """One MLA layer (``mixer``, ``mla.K3GatedMLA``) built on its BF16 projection quant configs."""

    def __init__(
        self,
        cfg: PretrainedConfig,
        layer_idx: int,
        model_config: ModelConfig,
        aux_stream_dict: Dict[AuxStreamType, torch.cuda.Stream],
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        attention_config = copy.copy(model_config)
        attention_config._frozen = False
        attention_config.quant_config_dict = {
            name: resolve_attention_quant_config(model_config, layer_idx, name)
            for name in (
                "q_a_proj",
                "kv_a_proj_with_mqa",
                "q_b_proj",
                "kv_b_proj",
                "g_proj",
                "o_proj",
            )
        }
        kv_quant_algo = (
            model_config.quant_config.kv_cache_quant_algo
            if model_config.quant_config is not None
            else None
        )
        attention_config.quant_config = QuantConfig(kv_cache_quant_algo=kv_quant_algo)
        attention_config._frozen = model_config._frozen
        self.mixer = K3GatedMLA(
            hidden_size=cfg.hidden_size,
            num_heads=cfg.num_attention_heads,
            q_lora_rank=cfg.q_lora_rank,
            kv_lora_rank=cfg.kv_lora_rank,
            qk_nope_head_dim=cfg.qk_nope_head_dim,
            qk_rope_head_dim=cfg.qk_rope_head_dim,
            v_head_dim=cfg.v_head_dim,
            rms_norm_eps=cfg.rms_norm_eps,
            dtype=torch.bfloat16,
            layer_idx=layer_idx,
            use_output_gate=cfg.mla_use_output_gate,
            max_position_embeddings=int(cfg.max_position_embeddings),
            model_config=attention_config,
            aux_stream_dict=aux_stream_dict,
        )

    def k3_chain_begin(self, rows: int, attn_metadata: AttentionMetadata):
        """Arm this decode step's MLA chain; returns the x_norm slot lease the pre-attention mix writes, or None."""
        return self.mixer.k3_chain_begin(rows, attn_metadata)

    def forward(
        self, hidden_states: torch.Tensor, attn_metadata: AttentionMetadata
    ) -> torch.Tensor:
        # K3 is NoPE: no position ids.
        return self.mixer(None, hidden_states, attn_metadata)


@nccl_window_tensor_scoped_module
class K3DecoderLayer(nn.Module):
    """One Kimi K3 decoder layer: before each sublayer the attention-residual mix of the earlier sublayer inputs and
    an RMSNorm, then the token mixer (KDA or MLA) and the MLP (dense on layer 0, the latent MoE elsewhere).

    The layer leaves its closing ``prefix + MLP output`` add to the next layer's pre-attention mix, which also writes
    a snapshot layer's prefix straight into the bank (one rounding of the FP32 sum, as the add).
    """

    def __init__(
        self,
        model_config: ModelConfig,
        cfg,
        layer_idx: int,
        aux_stream_dict: Dict[AuxStreamType, torch.cuda.Stream],
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = cfg.hidden_size
        dtype = torch.bfloat16
        self.is_moe = (
            cfg.num_experts is not None
            and layer_idx >= cfg.first_k_dense_replace
            and layer_idx % getattr(cfg, "moe_layer_freq", 1) == 0
        )
        self.is_kda = _is_kda_layer(cfg, layer_idx)
        if self.is_kda == _is_mla_layer(cfg, layer_idx):
            raise ValueError(f"Kimi K3 layer {layer_idx} must be exactly one of KDA / MLA")
        if self.is_kda:
            self.linear_attn = K3KdaLayer(cfg, layer_idx, aux_stream_dict[AuxStreamType.Attention])
        else:
            self.self_attn = K3MLARuntime(cfg, layer_idx, model_config, aux_stream_dict)

        if self.is_moe:
            self.block_sparse_moe = K3MoE(model_config, cfg, layer_idx, aux_stream_dict)
        else:
            # Attention DP replicates the dense MLP: every rank owns its tokens.
            self.mlp = GatedMlp(
                cfg.hidden_size,
                cfg.intermediate_size,
                activation="situ",
                beta=getattr(cfg, "activation_situ_beta", None) or 1.0,
                linear_beta=cfg.activation_situ_linear_beta,
                dtype=dtype,
                mapping=Mapping(),
                reduce_output=False,
            )

        self.input_layernorm = RMSNormWeight(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype)
        self.post_attention_layernorm = RMSNormWeight(
            cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype
        )
        self.attn_res_block_size = cfg.attn_res_block_size
        # The pre-MoE mix as an ``mla.attn_o`` consumer reads the bank and the prefix sum from slots.
        attn_o_window = fgs.span((fgs.MLA_ATTN_O,))
        if attn_o_window is not None:
            if layer_idx % self.attn_res_block_size == 0:
                name = fgs.ATTN_RES_BANK
            elif not self.is_kda:
                name = fgs.ATTN_RES_PREFIX
            else:
                name = None
            if name is not None:
                fgs.declare(
                    name,
                    cfg.hidden_size,
                    layer_idx,
                    max_rows=attn_o_window[1],
                    min_rows=attn_o_window[0],
                )
        self.self_attention_res_norm = RMSNormWeight(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype)
        self.mlp_res_norm = RMSNormWeight(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype)
        self.self_attention_res_proj = nn.Linear(cfg.hidden_size, 1, bias=False, dtype=dtype)
        self.mlp_res_proj = nn.Linear(cfg.hidden_size, 1, bias=False, dtype=dtype)
        # Persistent outputs of the pre-MoE mix as an FGS consumer, by name and shape (``_buffer``).
        self._chain_buffers: Dict[tuple, torch.Tensor] = {}

    def _buffer(self, name: str, like: torch.Tensor) -> torch.Tensor:
        """A persistent tensor shaped like ``like``. An FGS consumer may run while its producers still read their
        inputs, so its outputs must not be blocks the caching allocator could hand back."""
        key = (name, tuple(like.shape), like.dtype, like.device)
        if key not in self._chain_buffers:
            self._chain_buffers[key] = torch.empty_like(like, memory_format=torch.contiguous_format)
        return self._chain_buffers[key]

    def _mix_counters(self, device: torch.device) -> torch.Tensor:
        """The int32 [4] re-read counters of the pre-MoE mix as an FGS consumer."""
        key = ("mix_counters", (4,), torch.int32, device)
        if key not in self._chain_buffers:
            self._chain_buffers[key] = torch.zeros(4, dtype=torch.int32, device=device)
        return self._chain_buffers[key]

    def forward(
        self,
        hidden_states: torch.Tensor,
        block_residual: torch.Tensor,
        num_snapshots: int,
        attn_metadata: AttentionMetadata,
        residual_addend: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, int, torch.Tensor]:
        """Returns ``(prefix_sum, num_snapshots, mlp_output)``; the next consumer adds the last two.

        ``block_residual`` is the snapshot bank ``[K_max, M, H]``; ``residual_addend`` is the previous layer's MLP
        output (None on the first layer), so the incoming prefix sum is ``hidden_states + residual_addend``.
        """
        rows = hidden_states.shape[0]
        valid_block_residual = block_residual[:num_snapshots]
        prefix_sum = hidden_states
        snapshot_layer = self.layer_idx % self.attn_res_block_size == 0

        # With the bank in slots, the prefix sum this layer's pre-MoE mix reads is a slot too, and both are stored
        # without -0.0.
        rows_in_slots = fgs.lease_containing(block_residual) is not None
        prefix_lease = None
        if rows_in_slots and not snapshot_layer and not self.is_kda:
            prefix_lease = fgs.acquire(
                fgs.ATTN_RES_PREFIX, rows, window=fgs.span((fgs.MLA_ATTN_O,))
            )
            if prefix_lease is None:
                raise RuntimeError(
                    f"Kimi K3 layer {self.layer_idx}: no prefix slot for the slot bank"
                )
        updated_kw = {}
        if rows_in_slots and (snapshot_layer or prefix_lease is not None):
            updated_kw = dict(fgs_pzo_updated=True)

        # The pre-attention mix publishes x_norm into a slot the attention chain consumes (both KDA GEMMs, or the
        # MLA fused-A and g_proj GEMMs).
        x_norm_lease = None
        if attn_metadata.num_contexts == 0 and num_snapshots > 0 and fgs.chain():
            if self.is_kda:
                x_norm_lease = _chain_acquire(X_NORM, rows, readers=2)
            else:
                x_norm_lease = self.self_attn.k3_chain_begin(rows, attn_metadata)
        x_norm_fgs = (
            {} if x_norm_lease is None else dict(out=x_norm_lease.tensor, fgs_producer=True)
        )

        if residual_addend is not None:
            prefix_sum, hidden_states = _attn_res(
                prefix_sum,
                valid_block_residual,
                self.self_attention_res_proj,
                self.self_attention_res_norm,
                self.input_layernorm,
                addend=residual_addend,
                updated=block_residual[num_snapshots]
                if snapshot_layer
                else (None if prefix_lease is None else prefix_lease.tensor),
                **x_norm_fgs,
                **updated_kw,
            )
        elif num_snapshots > 0:
            hidden_states = _attn_res(
                prefix_sum,
                valid_block_residual,
                self.self_attention_res_proj,
                self.self_attention_res_norm,
                self.input_layernorm,
                **x_norm_fgs,
            )
        else:
            hidden_states = rms_norm(
                hidden_states, self.input_layernorm.weight, self.input_layernorm.variance_epsilon
            )

        if snapshot_layer:
            if residual_addend is None and rows_in_slots:
                # x + 0.0 is x, except -0.0 becomes +0.0.
                torch.add(prefix_sum, 0.0, out=block_residual[num_snapshots])
            elif residual_addend is None:
                block_residual[num_snapshots].copy_(prefix_sum)
            num_snapshots += 1
            valid_block_residual = block_residual[:num_snapshots]
            prefix_sum = None

        if self.is_kda:
            hidden_states = self.linear_attn(hidden_states, attn_metadata)
        else:
            hidden_states = self.self_attn(hidden_states, attn_metadata)

        # An attention output in a slot (the MLA chain's o_proj): this mix consumes it and releases it.
        attn_o_lease = fgs.lease_containing(hidden_states) if fgs.chain() else None
        # The MoE input into a -0.0 armed slot, the mix as its FGS producer.
        mix_lease = moe_mix_out(self.block_sparse_moe, rows) if self.is_moe else None
        if attn_o_lease is not None:
            mix_fgs = dict(
                fgs_consumer=True,
                fgs_counters=self._mix_counters(hidden_states.device),
                fgs_check_rows=rows_in_slots,
            )
            if mix_lease is not None:
                mix_fgs.update(fgs_producer=True, rearm_prev=mix_lease.rearm_prev)
            if prefix_sum is None:
                attn_out = hidden_states
                hidden_states = _attn_res(
                    attn_out,
                    valid_block_residual,
                    self.mlp_res_proj,
                    self.mlp_res_norm,
                    self.post_attention_layernorm,
                    out=self._buffer("mix_out", attn_out)
                    if mix_lease is None
                    else mix_lease.tensor,
                    **mix_fgs,
                )
                # The residual add reads the attention output after its slot is re-armed.
                prefix_sum = self._buffer("attn_out", attn_out).copy_(attn_out)
            else:
                prefix_sum, hidden_states = _attn_res(
                    prefix_sum,
                    valid_block_residual,
                    self.mlp_res_proj,
                    self.mlp_res_norm,
                    self.post_attention_layernorm,
                    addend=hidden_states,
                    updated=self._buffer("mix_updated", prefix_sum),
                    out=self._buffer("mix_out", prefix_sum)
                    if mix_lease is None
                    else mix_lease.tensor,
                    **mix_fgs,
                )
            fgs.consumed(attn_o_lease)
        else:
            mix_out_kw = (
                {}
                if mix_lease is None
                else dict(out=mix_lease.tensor, fgs_producer=True, rearm_prev=mix_lease.rearm_prev)
            )
            if prefix_sum is None:
                prefix_sum = hidden_states
                hidden_states = _attn_res(
                    prefix_sum,
                    valid_block_residual,
                    self.mlp_res_proj,
                    self.mlp_res_norm,
                    self.post_attention_layernorm,
                    **mix_out_kw,
                )
            else:
                prefix_sum, hidden_states = _attn_res(
                    prefix_sum,
                    valid_block_residual,
                    self.mlp_res_proj,
                    self.mlp_res_norm,
                    self.post_attention_layernorm,
                    addend=hidden_states,
                    **mix_out_kw,
                )
        if prefix_lease is not None:
            fgs.consumed(prefix_lease)

        if self.is_moe:
            hidden_states = self.block_sparse_moe(
                hidden_states, getattr(attn_metadata, "all_rank_num_tokens", None)
            )
        else:
            hidden_states = self.mlp(hidden_states)
        # prefix_sum is the attention output on snapshot layers.
        return prefix_sum, num_snapshots, hidden_states

    def skip_forward(
        self,
        hidden_states: torch.Tensor,
        block_residual: torch.Tensor,
        num_snapshots: int,
        attn_metadata: AttentionMetadata,
        residual_addend: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, int, Optional[torch.Tensor]]:
        """No-op stand-in for ``forward`` (``modeling_utils.skip_forward`` drops a module's weights only when it finds
        this attribute)."""
        return hidden_states, num_snapshots, residual_addend


class K3TextModel(DecoderModel):
    """The Kimi K3 text model: the token embedding, the decoder layers with their attention-residual bank, and the
    output mix with the final RMSNorm."""

    def __init__(self, model_config: ModelConfig):
        super().__init__(model_config)
        cfg = model_config.pretrained_config
        dtype = torch.bfloat16
        # The layers declare their FGS edges at construction.
        fgs.install(resolve_constants(model_config).fgs)
        # Attention and MoE phases are sequential, so their branch-overlap roles share one stream.
        aux_stream_list = [torch.cuda.Stream() for _ in range(2)]
        self.aux_stream_dict = {
            AuxStreamType.Attention: aux_stream_list[0],
            AuxStreamType.MoeShared: aux_stream_list[0],
            AuxStreamType.MoeChunkingOverlap: aux_stream_list[1],
        }
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                K3DecoderLayer(model_config, cfg, layer_idx, self.aux_stream_dict)
                for layer_idx in range(cfg.num_hidden_layers)
            ]
        )
        self.norm = RMSNormWeight(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype)
        self.output_attn_res_norm = RMSNormWeight(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype)
        self.output_attn_res_proj = nn.Linear(cfg.hidden_size, 1, bias=False, dtype=dtype)
        self.num_attn_res_snapshots = (
            cfg.num_hidden_layers + cfg.attn_res_block_size - 1
        ) // cfg.attn_res_block_size

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        hidden_states = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        rows = hidden_states.shape[0]
        num_snapshots = 0
        residual_addend = None
        with fgs.model_scope(rows=rows):
            # The pre-MoE mix as an mla.attn_o consumer reads the bank while earlier grids may still write it, so a
            # decode step at those rows keeps the bank in slots.
            bank = None
            window = fgs.span((fgs.MLA_ATTN_O,))
            if (
                window is not None
                and attn_metadata.num_contexts == 0
                and fgs.slot_allowed(fgs.MLA_ATTN_O, rows)
            ):
                bank = fgs.acquire_stack(
                    fgs.ATTN_RES_BANK, self.num_attn_res_snapshots, rows, window=window
                )
            if bank is None:
                block_residual = hidden_states.new_empty(
                    self.num_attn_res_snapshots, rows, hidden_states.shape[1]
                )
                bank_leases = []
            else:
                block_residual, bank_leases = bank
            for layer in self.layers:
                hidden_states, num_snapshots, residual_addend = layer(
                    hidden_states,
                    block_residual,
                    num_snapshots,
                    attn_metadata,
                    residual_addend=residual_addend,
                )
            if bank_leases:
                # The bank stays held until the output mix has read it: re-arm the other slots now.
                fgs.flush()
            output = _attn_res(
                hidden_states,
                block_residual[:num_snapshots],
                self.output_attn_res_proj,
                self.output_attn_res_norm,
                self.norm,
                addend=residual_addend,
            )[1]
            for lease in bank_leases:
                fgs.release(lease)
        return output


class K3ForCausalLM(DecoderModelForCausalLM[K3TextModel, Any]):
    """The Kimi K3 text model with its LM head: the ``llm`` of ``ModelingV2KimiK3Mxfp4Sm107Dep16``."""

    mamba_metadata_cls = KdaMetadata

    def __init__(self, model_config: ModelConfig):
        cfg = model_config.pretrained_config
        super().__init__(
            K3TextModel(model_config),
            config=model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )
        self.draft_config = None
        self.draft_model = None

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        return_context_logits: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        hidden_states = self.model(
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
        )
        if attn_metadata.padded_num_tokens is not None:
            hidden_states = hidden_states[: attn_metadata.num_tokens]
        return self.logits_processor.forward(
            hidden_states, self.lm_head, attn_metadata, return_context_logits
        )


@KvCacheBlockReuse.unsupported()
class PrefillTarget:
    """Steps with context rows: the text model on the step's tokens."""

    def __init__(self, llm: K3ForCausalLM):
        self.llm = llm

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor],
        position_ids: Optional[torch.IntTensor],
        return_context_logits: bool,
        **kwargs,
    ) -> torch.Tensor:
        return self.llm.forward(
            attn_metadata, input_ids, position_ids, None, return_context_logits, **kwargs
        )


@KvCacheBlockReuse.unsupported()
class DecodeTarget:
    """Generation-only steps (every captured decode graph): the text model on one token per request."""

    def __init__(self, llm: K3ForCausalLM):
        self.llm = llm

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor],
        position_ids: Optional[torch.IntTensor],
        return_context_logits: bool,
        **kwargs,
    ) -> torch.Tensor:
        return self.llm.forward(
            attn_metadata, input_ids, position_ids, None, return_context_logits, **kwargs
        )


@disable_v2_by_default
class ModelingV2KimiK3Mxfp4Sm107Dep16(PreTrainedModel):
    """Kimi K3 MXFP4 on sm_107, dep16 (module docstring).

    The text model ``K3ForCausalLM`` as ``llm`` behind the vision-language model's interface: text only, no vision
    tower, and a step that carries multimodal input is refused. Weight loading is ``weights.py``.
    """

    # The default constants; ``constants`` holds the ones this load runs with (routing's FGS switch).
    K3_CONSTANTS: ClassVar[K3Mxfp4Dep16Constants] = CONSTANTS

    _LANG_PREFIX = "language_model."
    mamba_metadata_cls = K3ForCausalLM.mamba_metadata_cls
    step_targets = (PrefillTarget, DecodeTarget)

    @classmethod
    def get_preferred_kv_cache_manager_version(cls, pretrained_config: Any = None) -> Literal["V2"]:
        return "V2"

    @classmethod
    def requires_kv_cache_manager_v2(cls, pretrained_config: Any = None) -> bool:
        return True

    @classmethod
    def get_preferred_transceiver_runtime(cls, pretrained_config: Any = None) -> Literal["PYTHON"]:
        """Only the Python NIXL transceiver moves the KDA recurrent state; routing declines another runtime."""
        return "PYTHON"

    def __init__(self, model_config: ModelConfig[PretrainedConfig], *args, **kwargs) -> None:
        config = model_config.pretrained_config
        # PreTrainedModel.__init__ rejects the default "sdpa" unless the class declares it; this class runs no HF
        # attention.
        self._supports_sdpa = True
        PreTrainedModel.__init__(self, config)
        # Re-entry guard: the tail of __init__ repoints model_config.pretrained_config at the text config.
        if hasattr(self, "llm"):
            return

        self.model_config = model_config
        self.constants = resolve_constants(model_config)
        log_constants(type(self).__module__, self.constants)
        self._vlm_pretrained_config = config
        self.mm_encoder = None

        text_model_config = copy.copy(model_config)
        assert hasattr(config, "text_config"), "Kimi K3 config must have text_config"
        text_model_config._frozen = False
        text_model_config.pretrained_config = config.text_config
        # language_model.X -> model.X in the quant exclusions.
        if text_model_config.quant_config.exclude_modules:
            text_model_config.quant_config = copy.copy(text_model_config.quant_config)
            mapped = []
            for module in text_model_config.quant_config.exclude_modules:
                if module.startswith(self._LANG_PREFIX):
                    module = module[len(self._LANG_PREFIX) :]
                    if module.startswith("layers."):
                        module = "model." + module
                mapped.append(module)
            text_model_config.quant_config.exclude_modules = mapped
        text_model_config.skip_create_weights_in_init = True
        text_model_config._frozen = True

        self.llm = K3ForCausalLM(text_model_config)
        self._weights_loaded = False
        self._prefill = PrefillTarget(self.llm)
        self._decode = DecodeTarget(self.llm)

        # The executor reads generation parameters (eos_token_id, ...) from the text config.
        self.config = self.llm.config
        model_config._frozen = False
        model_config.pretrained_config = self.llm.config
        model_config._frozen = True
        self.model_config.disable_mm_encoder = True

    @property
    def draft_config(self):
        return None

    @property
    def draft_model(self):
        return None

    @property
    def model(self):
        return self.llm.model

    @property
    def lm_head(self):
        return self.llm.lm_head

    @property
    def vocab_size_padded(self) -> int:
        return self.llm.vocab_size_padded

    @property
    def runtime_hooks(self) -> RuntimeHooks:
        """The KV cache manager, 4 GiB of device memory outside the PyTorch cap, and the count-first KV-balanced
        admission planner (active with ``attention_dp_config.enable_kv_balanced_admission``)."""
        return RuntimeHooks(
            kv_cache_manager_cls=K3Dep16HybridCacheManager,
            torch_mem_safety_margin=self.constants.torch_mem_safety_margin,
            kv_balanced_admission_planner=CountFirstAdmission(),
        )

    def set_guided_decoder(self, *args, **kwargs) -> bool:
        return self.llm.set_guided_decoder(*args, **kwargs)

    def infer_max_seq_len(self) -> int:
        return self.llm.infer_max_seq_len()

    def load_weights(self, weights, weight_mapper=None, **kwargs) -> None:
        """The checkpoint's ``language_model.*`` keys into ``llm``; the vision tower keys are not read.

        Weights load once: the packed experts and the derived KDA copies are not rebuilt, so a second load raises.
        """
        if self._weights_loaded:
            raise RuntimeError(
                "Kimi K3 MXFP4 dep16 ModelCore: weights load once; reloading or refitting them is not supported"
            )
        core_weights.load(self, weights)
        self._weights_loaded = True
        reserve_gemm_scratch(torch.device("cuda", torch.cuda.current_device()))

    @torch.inference_mode()
    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        return_context_logits: Optional[bool] = False,
        multimodal_params: Optional[List[MultimodalParams]] = None,
        **kwargs,
    ) -> torch.Tensor:
        check_text_only(multimodal_params)
        target = self._prefill if attn_metadata.num_contexts > 0 else self._decode
        return target.forward(
            attn_metadata, input_ids, position_ids, return_context_logits, **kwargs
        )


__all__ = ["CONSTANTS", "K3Mxfp4Dep16Constants", "ModelingV2KimiK3Mxfp4Sm107Dep16"]
