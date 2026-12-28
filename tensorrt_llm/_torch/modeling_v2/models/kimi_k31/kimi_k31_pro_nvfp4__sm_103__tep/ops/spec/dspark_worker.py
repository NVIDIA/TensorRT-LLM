# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 SM103 TEP NVFP4 GQA DSpark drafter and speculative worker."""

import os
from dataclasses import replace
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_metadata import (
    K31DSAtrtllmAttentionMetadata,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm.allreduce_module import (
    mnnvl_group,
    tp_allreduce,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.common.multi_stream import do_multi_stream
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_linear import (
    k31_low_m_linear,
    low_m_choice,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_plans import (
    k31_low_m_draft_plan,
    k31_low_m_plan,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_step_bookkeeping import (
    MAX_REQUESTS as K31_BOOKKEEPING_MAX_REQUESTS,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_step_bookkeeping import (
    k31_dflash2_accept_record,
    k31_dflash2_draft_tail,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.unified_draft_cache_worker import (
    UnifiedDraftCacheWorkerMixin,
)
from tensorrt_llm._torch.models.modeling_dspark import GQADSparkForCausalLM
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import (
    KDAReplayState,
    KimiK3HybridCacheManager,
)
from tensorrt_llm._torch.modules.linear import TensorParallelMode
from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from tensorrt_llm._torch.speculative import interface as _spec_interface
from tensorrt_llm._torch.speculative.dflash import (
    DFlashSpecMetadata,
    dflash_allocated_ctx_limit,
    dflash_noise_block_embedding,
    dflash_rebased_ctx_view,
)
from tensorrt_llm._torch.speculative.dspark import DSparkSpecMetadata
from tensorrt_llm._torch.speculative.dspark import DSparkWorker as _EngineDSparkWorker
from tensorrt_llm._torch.speculative.interface import _RNG_SLOT_SPAN
from tensorrt_llm._torch.speculative.vocab_parallel import (
    _MAX_VOCAB,
    VocabParallelHead,
    VocabShardedLogits,
)
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode
from tensorrt_llm.mapping import Mapping

from ....kernels.common.bf16_embed_gather import bf16_embed_gather, can_use_bf16_embed_gather
from ....kernels.gemm.splitk_chunked import (
    dspark_fused_gate_up_silu_enabled,
    dspark_gate_up_swiglu_config,
    permute_gate_up_weight,
    run_chunked_splitk_swiglu,
)
from ....kernels.spec.dspark_lamport_add_rmsnorm import HIDDEN_SIZE as DSPARK_LAMPORT_NORM_HIDDEN
from ....kernels.spec.dspark_lamport_add_rmsnorm import MAX_ROWS as DSPARK_LAMPORT_NORM_MAX_ROWS
from ....kernels.spec.dspark_lamport_add_rmsnorm import dspark_lamport_add_rmsnorm
from ....ops.comm.lamport_vocab_gather import lamport_vocab_gather, lamport_vocab_gather_serves
from ....ops.comm.oproj_allreduce_push import (
    DEFAULT_ONE_SHOT_MAX_BYTES,
    lamport_workspace,
    oproj_allreduce_push,
    push_serves,
)
from ....ops.spec import dflash2_push_conv_add_rmsnorm as _k31_dflash2_push_mod
from ....ops.spec.k31_dspark_gqa_ops import (
    DSPARK_PUSH_MAX_M,
    DSPARK_SWA_MAX_BLOCK_SIZE,
    DSPARK_SWA_MAX_M,
    DSPARK_SWA_MAX_WINDOW,
    K31DSparkSwaScratch,
    K31GqaBlockPlacement,
    build_layer_pool_ptrs,
    dspark_swa_attn_enabled,
    k31_dspark_linear_ar_add_rmsnorm,
    k31_dspark_post_verify_prepare,
    k31_dspark_swa_attn,
    k31_gqa_ctx_kv_norm_rope_scatter,
    k31_gqa_qk_norm_rope_append,
    resolve_swa_tactic,
)
from ....ops.spec.tp_dspark_block_verify import k31_tp_dspark_block_verify
from ....ops.spec.tp_markov_sampled_chain import (
    gather_vocab_fp32,
    k31_tp_markov_sampled_chain,
    try_greedy_markov_chain,
)


class _K31SideStream:
    """A worker side stream and its fork / join events."""

    def __init__(self):
        self.stream = torch.cuda.Stream()
        self.fork = torch.cuda.Event()
        self.join = torch.cuda.Event()


class _K31LocalFeatureFC:
    """One captured rank-local projection. Its destination is joined before sampling or fallback."""

    def __init__(self, tap: int, source: torch.Tensor, weight: torch.Tensor, side: _K31SideStream):
        self.tap = tap
        self.source = source
        self.weight = weight
        self.output = source.new_empty((source.shape[0], weight.shape[0]))
        self.side = side
        self.started = False

    def publish(self) -> None:
        from ....kernels.comm.bf16_ar_push_gemm import run_bf16_gemm_local

        self.side.fork.record(torch.cuda.current_stream(self.source.device))
        with torch.cuda.stream(self.side.stream):
            self.side.fork.wait(self.side.stream)
            try:
                run_bf16_gemm_local(self.source, self.weight, self.output)
            finally:
                self.side.join.record(self.side.stream)
                self.started = True

    def join(self) -> Optional[torch.Tensor]:
        if self.started:
            self.side.join.wait(torch.cuda.current_stream(self.source.device))
            return self.output
        return None


def _k31_decode_plan(mapping) -> Optional[dict]:
    """The measured low-M GEMM plan of this generation layout."""
    if mapping is None:
        return None
    return k31_low_m_plan(mapping.tp_size, mapping.enable_attention_dp)


def _k31_draft_plan(mapping) -> Optional[dict]:
    """The DFlash2 drafter low-M GEMM plan for this generation layout."""
    if mapping is None:
        return None
    plan = k31_low_m_draft_plan(mapping.tp_size, mapping.enable_attention_dp)
    if mapping.tp_size == 8 and not mapping.enable_attention_dp and plan is not None:
        # The drafter processes five rows per request. Preserve the four K partitions.
        qkv = (1024, 7168)
        plan = {
            **plan,
            qkv: (
                *plan[qkv][:2],
                (19, ("splitkc", 64, 32, 4, 7)),
                (20, ("splitkc", 64, 24, 4, 8)),
                (24, ("splitkc", 64, 32, 4, 7)),
                (25, ("splitkc", 64, 32, 4, 8)),
                (32, ("splitkc", 64, 32, 4, 7)),
            ),
        }
    return plan


def _k31_planned_linear(x: torch.Tensor, weight: torch.Tensor, plan) -> Optional[torch.Tensor]:
    """``x @ weight.T`` on the layout low-M plan where it names the shape and row count, else None."""
    if plan is None or not x.is_cuda or not weight.is_cuda or low_m_choice(plan, x, weight) is None:
        return None
    return k31_low_m_linear(x, weight, plan, True)


#: Opt-out switches (all default on; AR_ONESHOT defaults to auto by world size): toggle to 0 at
#: load time to bisect fused GQA DSpark, Lamport one-shot transport, fused draft bookkeeping, or
#: vectorized BF16 embedding gather against their stock equivalents.
_K31_DSPARK_FUSED_GQA_ENV = "TRTLLM_K31_DSPARK_FUSED_GQA"
_K31_DSPARK_AR_ONESHOT_ENV = "TRTLLM_K31_DSPARK_AR_ONESHOT"
_K31_DSPARK_AR_ONESHOT_FORCE_MAX_BYTES = 4 * 1024 * 1024
_K31_DSPARK_FUSED_BOOKKEEPING_ENV = "TRTLLM_K31_DSPARK_FUSED_BOOKKEEPING"
_K31_FAST_EMBED_ENV = "TRTLLM_K31_FAST_EMBED"


def _k31_env_flag_enabled(name: str, default: bool = True) -> bool:
    """Return whether opt-out environment toggle ``name`` is enabled."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def _k31_dspark_fused_gqa_enabled() -> bool:
    return _k31_env_flag_enabled(_K31_DSPARK_FUSED_GQA_ENV, default=True)


def _k31_dspark_fused_bookkeeping_enabled() -> bool:
    return _k31_env_flag_enabled(_K31_DSPARK_FUSED_BOOKKEEPING_ENV, default=True)


def _k31_fast_embed_enabled() -> bool:
    return _k31_env_flag_enabled(_K31_FAST_EMBED_ENV, default=True)


def _k31_embed_tokens(embed_tokens: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Vectorized 128-bit BF16 row-gather for low-M lookups, else ``embed_tokens(input_ids)``."""
    if (
        _k31_fast_embed_enabled()
        and type(embed_tokens) is nn.Embedding
        and embed_tokens.padding_idx is None
        and embed_tokens.max_norm is None
        and can_use_bf16_embed_gather(embed_tokens.weight, input_ids)
    ):
        return bf16_embed_gather(embed_tokens.weight, input_ids)
    return embed_tokens(input_ids)


def _k31_dspark_ar_use_one_shot(rows: int, hidden: int, world: int) -> bool:
    """Select one-shot vs two-shot Lamport transport for DSpark drafter row-parallel projections.

    Defaults to two-shot for ``world >= 16`` (real 4-tray 16xGB300 MNNVL avoids the 1.835 MB
    one-shot broadcast penalty) and one-shot for ``world <= 8`` at ``rows <= 15`` or within
    ``DEFAULT_ONE_SHOT_MAX_BYTES``. ``TRTLLM_K31_DSPARK_AR_ONESHOT`` overrides the default
    (bounded to ``_K31_DSPARK_AR_ONESHOT_FORCE_MAX_BYTES`` when forced on).
    """
    raw = os.environ.get(_K31_DSPARK_AR_ONESHOT_ENV)
    if raw is not None and raw.strip() != "":
        forced = raw.strip().lower() not in ("0", "false", "no", "off")
        if not forced:
            return False
        return rows * hidden * world * 2 <= _K31_DSPARK_AR_ONESHOT_FORCE_MAX_BYTES
    if world >= 16:
        return False
    return rows <= 15 or _k31_dflash2_push_mod._lam.one_shot_for(
        rows, hidden, world, DEFAULT_ONE_SHOT_MAX_BYTES
    )


def _k31_is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _k31_norm_eps(norm: Optional[nn.Module]) -> Optional[float]:
    if norm is None:
        return None
    eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", None))
    return None if eps is None else float(eps)


def _k31_linear_is_unquantized(linear: Optional[nn.Module]) -> bool:
    if linear is None:
        return False
    quant_config = getattr(linear, "quant_config", None)
    if quant_config is not None:
        layer_quant_mode = getattr(quant_config, "layer_quant_mode", None)
        if layer_quant_mode is not None and layer_quant_mode.has_any_quant(exclude_kv_cache=True):
            return False
    if getattr(linear, "_weights_created", False) and getattr(linear, "has_any_quant", False):
        return False
    return True


def _k31_norm_can_fuse_rmsnorm(
    norm: Optional[nn.Module], hidden_size: int, dtype: torch.dtype
) -> bool:
    if norm is None:
        return False
    if (
        getattr(norm, "use_gemma", False)
        or getattr(norm, "is_nvfp4", False)
        or getattr(norm, "quantize_type", None) is not None
        or getattr(norm, "nvfp4_input_scale", None) is not None
        or getattr(norm, "fp8_input_scale", None) is not None
    ):
        return False
    weight = getattr(norm, "weight", None)
    return (
        isinstance(weight, torch.Tensor)
        and weight.shape == (hidden_size,)
        and weight.dtype == dtype
        and weight.stride(0) == 1
        and _k31_norm_eps(norm) is not None
    )


def _k31_row_parallel_linear_can_fuse_meta(
    linear: Optional[nn.Module],
    residual: torch.Tensor,
    norm: Optional[nn.Module],
) -> bool:
    if not _k31_linear_is_unquantized(linear):
        return False
    weight = getattr(linear, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        return False
    tp_mode = getattr(linear, "tp_mode", None)
    if tp_mode is not None and tp_mode != TensorParallelMode.ROW:
        return False
    hidden_size = weight.shape[0]
    if residual.ndim != 2 or residual.shape[1] != hidden_size:
        return False
    if weight.dtype != residual.dtype or weight.dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        return False
    bias = getattr(linear, "bias", None)
    if bias is not None and (
        not isinstance(bias, torch.Tensor)
        or bias.shape != (hidden_size,)
        or bias.dtype != weight.dtype
    ):
        return False
    if not _k31_norm_can_fuse_rmsnorm(norm, hidden_size, residual.dtype):
        return False
    reduce_output = getattr(linear, "reduce_output", True)
    all_reduce = getattr(linear, "all_reduce", None) if reduce_output else None
    tp_size = getattr(linear, "tp_size", 1)
    if reduce_output and tp_size > 1 and all_reduce is None:
        return False
    ar_mapping = getattr(all_reduce, "mapping", None) if all_reduce is not None else None
    ar_tp_size = int(getattr(ar_mapping, "tp_size", 1)) if ar_mapping is not None else 1
    if (
        ar_tp_size > 1
        and residual.is_cuda
        and residual.dtype not in (torch.bfloat16, torch.float16)
    ):
        return False
    return True


def _k31_row_parallel_linear_can_fuse(
    linear: Optional[nn.Module],
    x: torch.Tensor,
    residual: torch.Tensor,
    norm: Optional[nn.Module],
) -> bool:
    if not _k31_row_parallel_linear_can_fuse_meta(linear, residual, norm):
        return False
    weight = linear.weight
    return (
        x.ndim == 2
        and x.shape[0] == residual.shape[0]
        and x.shape[1] == weight.shape[1]
        and x.dtype == weight.dtype
    )


def _k31_planned_column_linear(
    linear: Optional[nn.Module], x: torch.Tensor, plan
) -> Optional[torch.Tensor]:
    """Run an unquantized bias-free non-gathering linear projection on ``plan``, else None."""
    if (
        plan is None
        or not _k31_linear_is_unquantized(linear)
        or getattr(linear, "bias", None) is not None
        or getattr(linear, "gather_output", False)
    ):
        return None
    tp_mode = getattr(linear, "tp_mode", None)
    if tp_mode is not None and tp_mode == TensorParallelMode.ROW:
        return None
    weight = getattr(linear, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        return None
    return _k31_planned_linear(x, weight, plan)


def _k31_planned_lm_head_local(lm_head, hidden_states: torch.Tensor, plan) -> torch.Tensor:
    """Compute local LM-head shard logits through ``plan`` when eligible, else ``apply_linear``."""
    writes_out_dtype = getattr(lm_head, "_writes_output_dtype", None)
    if (
        plan is not None
        and _k31_linear_is_unquantized(lm_head)
        and getattr(lm_head, "bias", None) is None
        and not (callable(writes_out_dtype) and writes_out_dtype())
    ):
        weight = getattr(lm_head, "weight", None)
        if isinstance(weight, torch.Tensor) and weight.ndim == 2:
            out = _k31_planned_linear(hidden_states, weight, plan)
            if out is not None:
                return out
    return lm_head.apply_linear(hidden_states, lm_head.bias)


def _k31_gated_mlp_down_input(mlp: nn.Module, x: torch.Tensor, plan=None) -> Optional[torch.Tensor]:
    if not hasattr(mlp, "down_proj") or not _k31_linear_is_unquantized(mlp.down_proj):
        return None
    if getattr(mlp, "split_gate_up", False):
        split_fn = getattr(mlp, "_split_gate_up_forward", None)
        return split_fn(x) if callable(split_fn) else None
    if not (hasattr(mlp, "gate_up_proj") and callable(getattr(mlp, "_apply_activation", None))):
        return None
    can_fuse_bf16 = getattr(mlp, "_can_fuse_gate_up_swiglu_bf16", None)
    if callable(can_fuse_bf16) and can_fuse_bf16(x):
        return mlp._fused_gate_up_swiglu_bf16(x)
    gate_up = _k31_planned_column_linear(mlp.gate_up_proj, x, plan)
    if gate_up is None:
        gate_up = mlp.gate_up_proj(x)
    return mlp._apply_activation(gate_up)


def _k31_normalize_hnd_layer_caches(layer_kv_caches) -> Optional[tuple[torch.Tensor, ...]]:
    if layer_kv_caches is None:
        return None
    if isinstance(layer_kv_caches, torch.Tensor):
        if layer_kv_caches.ndim != 6:
            return None
        return tuple(layer_kv_caches[i] for i in range(layer_kv_caches.shape[0]))
    caches = tuple(layer_kv_caches)
    return caches if caches else None


def _k31_is_cuda_stream_capturing(is_cuda: bool) -> bool:
    return bool(is_cuda and torch.cuda.is_current_stream_capturing())


def _k31_dspark_push_add_rmsnorm_serves(
    x: torch.Tensor,
    weight: torch.Tensor,
    all_reduce,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
) -> bool:
    """Whether the 2-kernel push GEMM + multi-CTA Lamport finish / residual add / RMSNorm serves."""
    max_rows = min(DSPARK_PUSH_MAX_M, DSPARK_LAMPORT_NORM_MAX_ROWS)
    if (
        not push_serves(x, weight, all_reduce)
        or x.shape[0] > max_rows
        or weight.shape[0] != DSPARK_LAMPORT_NORM_HIDDEN
        or not residual.is_cuda
        or not residual.is_contiguous()
        or residual.dtype != torch.bfloat16
        or not norm_weight.is_cuda
        or not norm_weight.is_contiguous()
        or norm_weight.dtype != torch.bfloat16
    ):
        return False
    group = mnnvl_group(all_reduce)
    return group is not None and 2 <= group[0].tp_size <= 64


def _k31_dspark_push_add_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    all_reduce,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    res_out: Optional[torch.Tensor] = None,
    write_residual: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """2-kernel row-parallel push GEMM + multi-CTA Lamport finish, residual add, and RMSNorm."""
    rows, hidden = x.shape[0], weight.shape[0]
    world = mnnvl_group(all_reduce)[0].tp_size
    one_shot = _k31_dspark_ar_use_one_shot(rows, hidden, world)
    two_shot_bits = one_shot and not _k31_dflash2_push_mod._lam.one_shot_for(
        rows, hidden, world, DEFAULT_ONE_SHOT_MAX_BYTES
    )
    ws = lamport_workspace(all_reduce, rows, hidden, one_shot)
    use_pdl = get_env_enable_pdl()
    out = torch.empty_like(residual)
    updated_res = residual if res_out is None else res_out
    _k31_dflash2_push_mod._push_gemm.run_bf16_gemm_ar_push(
        x, weight, ws, one_shot, out, use_pdl=use_pdl
    )
    dspark_lamport_add_rmsnorm(
        ws,
        rows,
        residual,
        norm_weight,
        float(eps),
        out,
        one_shot=one_shot,
        use_pdl=use_pdl,
        two_shot_bits=two_shot_bits,
        res_out=updated_res,
        write_residual=write_residual,
        # The next BF16 projection can load weights while the reduction reads peer slots.
        early_trigger=True if world == 8 and rows in (20, 25) and not one_shot else None,
    )
    return out, updated_res


_K31_DSPARK_PUSH_ADD_RMSNORM_IMPL = _k31_dspark_push_add_rmsnorm


def _k31_dspark_push_rmsnorm_serves(
    x: torch.Tensor,
    weight: torch.Tensor,
    all_reduce,
    norm_weight: torch.Tensor,
) -> bool:
    """Whether the 2-kernel push GEMM + multi-CTA Lamport finish / RMSNorm (no residual) serves."""
    max_rows = min(DSPARK_PUSH_MAX_M, DSPARK_LAMPORT_NORM_MAX_ROWS)
    if (
        not push_serves(x, weight, all_reduce)
        or x.shape[0] > max_rows
        or weight.shape[0] != DSPARK_LAMPORT_NORM_HIDDEN
        or not norm_weight.is_cuda
        or not norm_weight.is_contiguous()
        or norm_weight.dtype != torch.bfloat16
    ):
        return False
    group = mnnvl_group(all_reduce)
    return group is not None and 2 <= group[0].tp_size <= 64


def _k31_dspark_push_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    all_reduce,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """2-kernel row-parallel push GEMM + multi-CTA Lamport finish and RMSNorm (no residual)."""
    rows, hidden = x.shape[0], weight.shape[0]
    world = mnnvl_group(all_reduce)[0].tp_size
    one_shot = _k31_dspark_ar_use_one_shot(rows, hidden, world)
    two_shot_bits = one_shot and not _k31_dflash2_push_mod._lam.one_shot_for(
        rows, hidden, world, DEFAULT_ONE_SHOT_MAX_BYTES
    )
    ws = lamport_workspace(all_reduce, rows, hidden, one_shot)
    use_pdl = get_env_enable_pdl()
    out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=x.device)
    _k31_dflash2_push_mod._push_gemm.run_bf16_gemm_ar_push(
        x, weight, ws, one_shot, out, use_pdl=use_pdl
    )
    dspark_lamport_add_rmsnorm(
        ws,
        rows,
        None,
        norm_weight,
        float(eps),
        out,
        one_shot=one_shot,
        use_pdl=use_pdl,
        two_shot_bits=two_shot_bits,
    )
    return out


class K31GqaDSparkForCausalLM(GQADSparkForCausalLM):
    """Standalone GQA DSpark drafter on SM103 TEP with TP-sharded ``fc`` and PDL-enabled TRTLLM decode.

    Setting ``_tp_fusions = True`` opts into ``DFlashForCausalLM``'s TP-sharded target projection
    (each rank holds ``1 / tp_size`` of the 512 MiB ``fc`` weight and sums partials with
    ``hidden_norm`` fused in one all-reduce). Enabling ``enable_pdl`` on ``_dflash_trtllm_gen_ops``
    lets the TRTLLM-Gen block decode overlap adjacent kernels when ``TRTLLM_ENABLE_PDL`` is active.
    """

    _tp_fusions = True
    _k31_layer_pool_ptrs: Optional[torch.Tensor] = None
    _k31_layer_pool_ptrs_key: Optional[tuple[torch.device, tuple[int, ...]]] = None
    _k31_fused_layers_enabled: bool = True
    _k31_swa_attn_enabled: bool = True

    def __init__(
        self,
        draft_config,
        *,
        dflash_attention_backend: str = "AUTO",
        spec_mask_token_id: Optional[int] = None,
        prepare_markov_transition: bool = False,
    ):
        super().__init__(
            draft_config,
            dflash_attention_backend=dflash_attention_backend,
            spec_mask_token_id=spec_mask_token_id,
        )
        self._k31_low_m_plan = _k31_draft_plan(getattr(draft_config, "mapping", None))
        self._k31_single_request_markov = prepare_markov_transition
        self._k31_markov_rank = getattr(getattr(draft_config, "mapping", None), "tp_rank", 0)
        self.register_buffer("_k31_transition_bias", None, persistent=False)
        self._k31_token_projection_table = None
        self._k31_markov_w2_shard: Optional[torch.Tensor] = None
        self._k31_markov_w2_shard_key: Optional[tuple[int, int, int]] = None
        self._k31_layer_pool_ptrs: Optional[torch.Tensor] = None
        self._k31_layer_pool_ptrs_key: Optional[tuple[torch.device, tuple[int, ...]]] = None
        self._k31_swa_scratch: Optional[K31DSparkSwaScratch] = None
        self._k31_gate_up_perm_weights: dict[tuple[int, int, int], torch.Tensor] = {}
        # Load-time switch (CODE_RULES ModelCore): default on; set TRTLLM_K31_DSPARK_FUSED_LAYERS=0
        # or TRTLLM_K31_DSPARK_FUSED_GQA=0 to bisect fused 5-layer GQA DSpark vs stock forward.
        self._k31_fused_layers_enabled = (
            _k31_dspark_fused_gqa_enabled()
            and os.environ.get("TRTLLM_K31_DSPARK_FUSED_LAYERS", "1") != "0"
        )
        # Load-time switch (CODE_RULES ModelCore): default on; set TRTLLM_K31_DSPARK_SWA_ATTN=0 to disable.
        self._k31_swa_attn_enabled = dspark_swa_attn_enabled()
        ops = self._dflash_trtllm_gen_ops
        if ops is not None and get_env_enable_pdl():
            base_decode = ops.batch_decode_with_kv_cache

            def _decode_with_pdl(*args, **kwargs):
                kwargs["enable_pdl"] = True
                return base_decode(*args, **kwargs)

            self._dflash_trtllm_gen_ops = replace(ops, batch_decode_with_kv_cache=_decode_with_pdl)

    def load_weights(self, weights: Dict, weight_mapper=None, **kwargs):
        loaded = super().load_weights(weights, weight_mapper=weight_mapper, **kwargs)
        if self.markov_w1 is not None and not self.markov_w1.is_contiguous():
            self.markov_w1 = self.markov_w1.contiguous()
        if self.markov_w2 is not None and not self.markov_w2.is_contiguous():
            self.markov_w2 = self.markov_w2.contiguous()
        self._k31_token_projection_table = None
        self._k31_transition_bias = None
        if (
            self._k31_single_request_markov
            and self.markov_w1 is not None
            and self.markov_w2 is not None
            and self.markov_w1.device == self.markov_w2.device
            and self.markov_w1.is_cuda
            and self.markov_w1.dtype == self.markov_w2.dtype == torch.bfloat16
            and self.markov_w1.shape == self.markov_w2.shape == (163840, 512)
            and torch.cuda.get_device_capability(self.markov_w1.device) == (10, 3)
        ):
            from tensorrt_llm.logger import logger

            from ....kernels.spec.lookup_markov import materialize_transition

            shard = self.markov_w2.narrow(0, self._k31_markov_rank * 10240, 10240)
            self._k31_transition_bias = materialize_transition(self.markov_w1, shard)
            logger.info_once(
                "Prepared the single-request DSpark BF16 transition table",
                key="k31_tp16_draft_transition",
            )
        self._k31_markov_w2_shard = None
        self._k31_markov_w2_shard_key = None
        self._k31_layer_pool_ptrs = None
        self._k31_layer_pool_ptrs_key = None
        self._k31_swa_scratch = None
        self._k31_gate_up_perm_weights = {}
        return loaded

    def _resolve_k31_swa_scratch(
        self,
        max_reqs: int,
        num_heads: int,
        head_dim: int,
        hpc: int,
        m_pad: int,
        nsplit: int,
        device: torch.device,
    ) -> Optional[K31DSparkSwaScratch]:
        """Return a shared SWA scratch buffer without allocating during CUDA-graph capture."""
        if nsplit <= 1:
            return None
        scratch = getattr(self, "_k31_swa_scratch", None)
        if (
            scratch is not None
            and scratch.device == device
            and scratch.supports(max_reqs, num_heads, head_dim, hpc, m_pad, nsplit)
        ):
            return scratch
        if _k31_is_cuda_stream_capturing(device.type == "cuda"):
            return None
        alloc_reqs = max(max_reqs, scratch.max_reqs if scratch is not None else 0)
        alloc_splits = max(nsplit, scratch.max_nsplit if scratch is not None else 0)
        alloc_m = max(DSPARK_SWA_MAX_M, m_pad, scratch.max_m if scratch is not None else 0)
        scratch = K31DSparkSwaScratch(
            alloc_reqs, num_heads, head_dim, alloc_splits, device, max_m=alloc_m
        )
        self._k31_swa_scratch = scratch
        return scratch

    def _resolve_k31_gate_up_perm_weight(
        self, layer_idx: int, weight: torch.Tensor, cta_m: int
    ) -> Optional[torch.Tensor]:
        """Return a cached per-``cta_m`` interleaved ``gate_up`` weight without allocating during capture."""
        cache = getattr(self, "_k31_gate_up_perm_weights", None)
        if cache is None:
            cache = {}
            self._k31_gate_up_perm_weights = cache
        key = (layer_idx, int(weight.data_ptr()), cta_m)
        cached = cache.get(key)
        if cached is not None:
            return cached
        if _k31_is_cuda_stream_capturing(weight.is_cuda):
            return None
        perm = permute_gate_up_weight(weight.detach(), cta_m)
        cache[key] = perm
        return perm

    @staticmethod
    def _k31_mlp_can_fuse_gate_up_silu(mlp: nn.Module, x: torch.Tensor) -> bool:
        if (
            not dspark_fused_gate_up_silu_enabled()
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or x.ndim != 2
            or not x.is_contiguous()
            or x.data_ptr() % 32 != 0
            or getattr(mlp, "split_gate_up", False)
        ):
            return False
        gate_up = getattr(mlp, "gate_up_proj", None)
        down_proj = getattr(mlp, "down_proj", None)
        if (
            not _k31_linear_is_unquantized(gate_up)
            or getattr(gate_up, "bias", None) is not None
            or getattr(gate_up, "gather_output", False)
            or getattr(down_proj, "has_fp8_qdq", False)
            or getattr(down_proj, "has_w4a8_nvfp4_fp8", False)
        ):
            return False
        weight = getattr(gate_up, "weight", None)
        if (
            not isinstance(weight, torch.Tensor)
            or weight.ndim != 2
            or not weight.is_cuda
            or weight.dtype != torch.bfloat16
        ):
            return False
        if getattr(mlp, "activation", F.silu) != F.silu:
            return False
        if getattr(mlp, "swiglu_limit", None) not in (None, float("inf")):
            return False
        if getattr(mlp, "swiglu_alpha", None) not in (None, 1.0):
            return False
        if getattr(mlp, "swiglu_beta", None) not in (None, 0.0):
            return False
        return True

    def markov_w2_shard(self, col_base: int, shard_width: int) -> torch.Tensor:
        """Contiguous ``[shard_width, rank]`` row view of ``markov_w2`` for this TP rank."""
        key = (col_base, shard_width, self.markov_w2.data_ptr())
        if self._k31_markov_w2_shard is not None and self._k31_markov_w2_shard_key == key:
            return self._k31_markov_w2_shard
        shard = self.markov_w2[col_base : col_base + shard_width]
        if not shard.is_contiguous():
            shard = shard.contiguous()
        self._k31_markov_w2_shard = shard
        self._k31_markov_w2_shard_key = key
        return shard

    def _resolve_k31_layer_pool_ptrs(
        self,
        caches: tuple[torch.Tensor, ...],
        layer_pool_ptrs: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Return a valid ``[L]`` int64 pointer table without allocating during CUDA-graph capture."""
        device = caches[0].device
        if device.type != "cuda":
            return None
        num_layers = len(caches)
        key = (device, tuple(int(c.data_ptr()) for c in caches))
        if (
            layer_pool_ptrs is not None
            and layer_pool_ptrs.ndim == 1
            and layer_pool_ptrs.shape[0] == num_layers
            and layer_pool_ptrs.dtype == torch.int64
            and layer_pool_ptrs.is_contiguous()
            and layer_pool_ptrs.device == device
        ):
            if not _k31_is_cuda_stream_capturing(True):
                self._k31_layer_pool_ptrs = layer_pool_ptrs
                self._k31_layer_pool_ptrs_key = key
            return layer_pool_ptrs
        if self._k31_layer_pool_ptrs is not None and self._k31_layer_pool_ptrs_key == key:
            return self._k31_layer_pool_ptrs
        if _k31_is_cuda_stream_capturing(True):
            return None
        ptrs = build_layer_pool_ptrs(caches)
        self._k31_layer_pool_ptrs = ptrs
        self._k31_layer_pool_ptrs_key = key
        return ptrs

    def _can_use_k31_ctx_kv_scatter(
        self,
        layer_kv_caches,
        *,
        layer_pool_ptrs: Optional[torch.Tensor] = None,
    ) -> bool:
        if not _k31_dspark_fused_gqa_enabled():
            return False
        caches = _k31_normalize_hnd_layer_caches(layer_kv_caches)
        if caches is None:
            return False
        if self._fused_kv_weight is None:
            if _k31_is_cuda_stream_capturing(caches[0].is_cuda):
                return False
            self._build_fused_kv_buffers()
        if self._fused_kv_weight is None:
            return False
        num_layers = self._num_attn_layers
        num_kv_heads = self._num_kv_heads
        head_dim = self._head_dim
        if (
            num_layers <= 0
            or num_kv_heads <= 0
            or head_dim % 2 != 0
            or not _k31_is_power_of_two(head_dim)
            or len(caches) != num_layers
        ):
            return False
        weight_dtype = self._fused_kv_weight.dtype
        pool0 = caches[0]
        for cache in caches:
            if (
                cache.ndim != 5
                or cache.shape[1] != 2
                or cache.shape[2] != num_kv_heads
                or cache.shape[4] != head_dim
                or cache.stride(4) != 1
                or cache.stride() != pool0.stride()
                or cache.dtype != weight_dtype
            ):
                return False
        if self._k_norm_stacked is not None and (
            self._k_norm_stacked.shape != (num_layers, head_dim)
            or self._k_norm_stacked.stride(1) != 1
        ):
            return False
        if self._cos_sin_cache_fp32 is None and _k31_is_cuda_stream_capturing(pool0.is_cuda):
            return False
        cos_sin_cache = self._get_cos_sin_cache()
        if (
            not self._is_neox
            or cos_sin_cache is None
            or cos_sin_cache.ndim != 2
            or cos_sin_cache.shape[1] != head_dim
            or cos_sin_cache.dtype != torch.float32
            or cos_sin_cache.stride(1) != 1
        ):
            return False
        if pool0.is_cuda and (
            self._resolve_k31_layer_pool_ptrs(caches, layer_pool_ptrs=layer_pool_ptrs) is None
        ):
            return False
        return True

    def _k31_project_context_kv(self, projected_hidden: torch.Tensor) -> torch.Tensor:
        """Project all five context K/V pairs before applying position or acceptance metadata."""
        weight_dtype = self._fused_kv_weight.dtype
        x = projected_hidden
        input_ln_eps = getattr(self, "_input_ln_eps", None)
        if input_ln_eps is not None:
            ph = x.float()
            ph = ph * torch.rsqrt(ph.pow(2).mean(-1, keepdim=True) + input_ln_eps)
            x = ph.to(weight_dtype)
        elif x.dtype != weight_dtype:
            x = x.to(weight_dtype)

        num_tokens = x.shape[0]
        kv_proj = (
            _k31_planned_linear(x, self._fused_kv_weight, getattr(self, "_k31_low_m_plan", None))
            if self._fused_kv_bias is None
            else None
        )
        if kv_proj is None:
            kv_proj = F.linear(x, self._fused_kv_weight, self._fused_kv_bias)
        return kv_proj.view(
            num_tokens, self._num_attn_layers, 2, self._num_kv_heads, self._head_dim
        )

    def k31_precompute_and_scatter_context_kv(
        self,
        projected_hidden: torch.Tensor,
        positions: torch.Tensor,
        store_pages: torch.Tensor,
        store_offsets: torch.Tensor,
        store_mask: torch.Tensor,
        layer_kv_caches,
        *,
        layer_pool_ptrs: Optional[torch.Tensor] = None,
    ) -> bool:
        """Project context K/V for all drafter layers and fuse K-norm + NeoX RoPE + HND paged scatter.

        Returns ``True`` when the fused kernel ran, or ``False`` when preconditions are not met so
        the caller can fall back to ``precompute_context_kv`` + ``_store_context_kv_paged``.
        """
        if not self._can_use_k31_ctx_kv_scatter(layer_kv_caches, layer_pool_ptrs=layer_pool_ptrs):
            return False
        caches = _k31_normalize_hnd_layer_caches(layer_kv_caches)
        assert caches is not None
        pool_ptrs = self._resolve_k31_layer_pool_ptrs(caches, layer_pool_ptrs=layer_pool_ptrs)
        if caches[0].is_cuda and pool_ptrs is None:
            return False

        kv_raw = self._k31_project_context_kv(projected_hidden)
        self._k31_scatter_projected_context(
            kv_raw, positions, store_pages, store_offsets, store_mask, caches, pool_ptrs
        )
        return True

    def _k31_scatter_projected_context(
        self,
        kv_raw: torch.Tensor,
        positions: torch.Tensor,
        store_pages: torch.Tensor,
        store_offsets: torch.Tensor,
        store_mask: torch.Tensor,
        caches: tuple[torch.Tensor, ...],
        pool_ptrs: Optional[torch.Tensor],
    ) -> None:
        eps = 1e-6 if self._k_norm_eps is None else float(self._k_norm_eps)
        k31_gqa_ctx_kv_norm_rope_scatter(
            kv_raw,
            self._k_norm_stacked,
            self._get_cos_sin_cache(),
            positions,
            store_pages,
            store_offsets,
            store_mask,
            caches,
            eps=eps,
            layer_pool_ptrs=pool_ptrs,
        )

    def _can_use_fused_dflash_forward(
        self,
        noise_embedding: torch.Tensor,
        ctx_kv_cache,
        ctx_page_table,
    ) -> bool:
        if (
            not self._k31_fused_layers_enabled
            or self.dflash_attention_backend != "TRTLLM"
            or ctx_kv_cache is None
            or ctx_page_table is None
            or self.has_block_conv
            or not self._is_neox
            or self._dflash_trtllm_gen_ops is None
            or not noise_embedding.is_cuda
            or noise_embedding.dtype != torch.bfloat16
            or not self.model.layers
        ):
            return False
        if self._fused_kv_weight is None:
            if _k31_is_cuda_stream_capturing(noise_embedding.is_cuda):
                return False
            self._build_fused_kv_buffers()
        if not self._rope_initialized:
            if _k31_is_cuda_stream_capturing(noise_embedding.is_cuda):
                return False
            self._init_rope()
        if self._cos_sin_cache_fp32 is None and _k31_is_cuda_stream_capturing(
            noise_embedding.is_cuda
        ):
            return False
        layer0 = self.model.layers[0]
        attn0 = layer0.self_attn
        if (
            attn0.head_dim not in (64, 128)
            or not hasattr(layer0.mlp, "gate_up_proj")
            or not hasattr(layer0.mlp, "down_proj")
            or getattr(layer0.mlp, "split_gate_up", False)
            or getattr(attn0.o_proj, "weight", None) is None
            or getattr(layer0.mlp.down_proj, "weight", None) is None
            or attn0.o_proj.weight.dtype != torch.bfloat16
            or layer0.mlp.down_proj.weight.dtype != torch.bfloat16
            or self._post_attention_gate.__func__ is not GQADSparkForCausalLM._post_attention_gate
        ):
            return False
        for layer_idx in range(len(self.model.layers)):
            causal, _ = self._resolve_block_attention(layer_idx)
            if not causal:
                return False
        return True

    def _project_features(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            self._fc_input_slice is not None
            and self._fc_all_reduce is not None
            and _k31_linear_is_unquantized(self.fc)
            and getattr(self.fc, "bias", None) is None
            and _k31_norm_can_fuse_rmsnorm(
                self.hidden_norm, self.fc.weight.shape[0], self.fc.weight.dtype
            )
        ):
            x_slice = hidden_states[:, self._fc_input_slice]
            if _k31_dspark_push_rmsnorm_serves(
                x_slice, self.fc.weight, self._fc_all_reduce, self.hidden_norm.weight
            ):
                return _k31_dspark_push_rmsnorm(
                    x_slice,
                    self.fc.weight,
                    self._fc_all_reduce,
                    self.hidden_norm.weight,
                    _k31_norm_eps(self.hidden_norm),
                )
        return super()._project_features(hidden_states)

    def _k31_row_parallel_epilogue(
        self,
        linear: nn.Module,
        x: torch.Tensor,
        residual: torch.Tensor,
        norm: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if _k31_row_parallel_linear_can_fuse(linear, x, residual, norm):
            all_reduce = linear.all_reduce if getattr(linear, "reduce_output", True) else None
            return k31_dspark_linear_ar_add_rmsnorm(
                x,
                linear.weight,
                residual,
                norm.weight,
                _k31_norm_eps(norm),
                all_reduce,
                bias=getattr(linear, "bias", None),
                push_allreduce=oproj_allreduce_push,
                push_serves=push_serves,
                push_add_rmsnorm=_k31_dspark_push_add_rmsnorm,
                push_add_rmsnorm_serves=_k31_dspark_push_add_rmsnorm_serves,
            )
        hidden_out = linear(x)
        return norm(hidden_out, residual)

    def _k31_mlp_epilogue(
        self,
        mlp: nn.Module,
        x: torch.Tensor,
        residual: torch.Tensor,
        norm: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        down_proj = getattr(mlp, "down_proj", None)
        if _k31_row_parallel_linear_can_fuse_meta(down_proj, residual, norm):
            down_in = _k31_gated_mlp_down_input(mlp, x, plan=getattr(self, "_k31_low_m_plan", None))
            if down_in is not None:
                return self._k31_row_parallel_epilogue(down_proj, down_in, residual, norm)
        hidden_out = mlp(x)
        return norm(hidden_out, residual)

    def dflash_forward(
        self,
        noise_embedding: torch.Tensor,
        query_positions: torch.Tensor,
        num_ctx_per_req: torch.Tensor,
        ctx_k_cache=None,
        ctx_v_cache=None,
        ctx_cache_batch_idx: Optional[torch.Tensor] = None,
        ctx_kv_cache=None,
        ctx_page_table=None,
        block_placement=None,
        **kwargs,
    ) -> torch.Tensor:
        from ....kernels.spec.draft_token_projection import ProjectedDraftBlock

        input_projection = None
        if isinstance(block_placement, ProjectedDraftBlock):
            block_placement, input_projection = block_placement
        if not self._can_use_fused_dflash_forward(noise_embedding, ctx_kv_cache, ctx_page_table):
            return super().dflash_forward(
                noise_embedding=noise_embedding,
                query_positions=query_positions,
                num_ctx_per_req=num_ctx_per_req,
                ctx_k_cache=ctx_k_cache,
                ctx_v_cache=ctx_v_cache,
                ctx_cache_batch_idx=ctx_cache_batch_idx,
                ctx_kv_cache=ctx_kv_cache,
                ctx_page_table=ctx_page_table,
                block_placement=block_placement,
                **kwargs,
            )

        B, block_size, hidden_dim = noise_embedding.shape
        num_tokens = B * block_size
        layer0 = self.model.layers[0]
        attn0 = layer0.self_attn
        q_size = attn0.q_size
        head_dim = attn0.head_dim
        num_heads_per_rank = attn0.num_heads
        num_kv_heads_per_rank = attn0.num_key_value_heads

        max_batch_size = ctx_page_table.size(0)
        self._prepare_dflash_trtllm_gen_buffers(
            noise_embedding.dtype,
            noise_embedding.device,
            max_batch_size,
            block_size,
            num_heads_per_rank,
            num_kv_heads_per_rank,
            head_dim,
        )
        if (
            isinstance(block_placement, K31GqaBlockPlacement)
            and block_placement.seq_lens_after.shape[0] == B
            and block_placement.block_pages.shape[0] == num_tokens
            and block_placement.block_offsets.shape[0] == num_tokens
            and block_placement.query_positions_i32.shape[0] == num_tokens
        ):
            seq_lens_after = block_placement.seq_lens_after
            block_tables = (
                ctx_page_table[:B]
                if block_placement.direct_block_tables
                else ctx_page_table.index_select(0, ctx_cache_batch_idx.to(torch.long))
            )
            pages_per_slot = block_tables.size(1)
            page_size = ctx_kv_cache[0].size(-2)
            max_seq_len = pages_per_slot * page_size
            block_pages = block_placement.block_pages
            block_offsets = block_placement.block_offsets
            query_positions_i32 = block_placement.query_positions_i32
        else:
            cache_seqlens_i32 = num_ctx_per_req[:B].to(torch.int32)
            cache_batch_idx_i32 = ctx_cache_batch_idx.to(torch.int32)
            seq_lens_after = cache_seqlens_i32 + block_size
            block_tables = ctx_page_table.index_select(0, cache_batch_idx_i32.long())
            pages_per_slot = block_tables.size(1)
            page_size = ctx_kv_cache[0].size(-2)
            max_seq_len = pages_per_slot * page_size

            append_positions = (cache_seqlens_i32.view(-1, 1) + self._dflash_block_offsets).to(
                torch.int32
            )
            block_page_idx = torch.div(append_positions, page_size, rounding_mode="floor").long()
            block_pages = (
                block_tables.gather(1, block_page_idx).reshape(-1).to(torch.int32).contiguous()
            )
            block_offsets = (append_positions % page_size).reshape(-1).to(torch.int32).contiguous()
            query_positions_i32 = query_positions.reshape(-1).to(torch.int32).contiguous()
        cos_sin_cache = self._get_cos_sin_cache()

        out_flat = noise_embedding.new_empty((B * block_size, num_heads_per_rank, head_dim))
        res_view = noise_embedding.reshape(B * block_size, hidden_dim)
        # Skip the noise_embedding.clone() kernel when layer 0's o_proj runs the 2-kernel
        # Lamport add+RMSNorm path (which supports distinct res_in / res_out buffers).
        _supports_res_ctrl = _k31_dspark_push_add_rmsnorm is _K31_DSPARK_PUSH_ADD_RMSNORM_IMPL
        _layer0_out_of_place = (
            _supports_res_ctrl
            and res_view.is_contiguous()
            and B * block_size <= DSPARK_PUSH_MAX_M
            and attn0.o_proj.bias is None
            and _k31_dspark_push_add_rmsnorm_serves(
                out_flat.view(B * block_size, q_size),
                attn0.o_proj.weight,
                getattr(attn0.o_proj, "all_reduce", None),
                res_view,
                layer0.post_attention_layernorm.weight,
            )
        )
        res_flat = res_view if _layer0_out_of_place else res_view.clone()
        hs_normed_flat = None if input_projection is not None else layer0.input_layernorm(res_flat)
        trtllm_gen_ops = self._dflash_trtllm_gen_ops
        bmm1_scale = head_dim**-0.5
        num_layers = len(self.model.layers)

        plan = getattr(self, "_k31_low_m_plan", None)
        use_swa_attn = (
            self._k31_swa_attn_enabled
            and noise_embedding.is_cuda
            and block_size <= DSPARK_SWA_MAX_BLOCK_SIZE
            and _k31_is_power_of_two(page_size)
            and (head_dim == 64 or (head_dim == 128 and B == 1 and num_heads_per_rank >= 4))
        )
        use_pdl = get_env_enable_pdl()
        for layer_idx, layer in enumerate(self.model.layers):
            attn_mod = layer.self_attn
            qkv_query = (
                input_projection
                if layer_idx == 0 and input_projection is not None
                else _k31_planned_column_linear(attn_mod.qkv_proj, hs_normed_flat, plan)
            )
            if qkv_query is None:
                qkv_query = attn_mod.qkv_proj(hs_normed_flat)
            if qkv_query.stride(-1) != 1:
                qkv_query = qkv_query.contiguous()
            q_norm_w = attn_mod.q_norm.weight if self._has_qk_norm else None
            k_norm_w = attn_mod.k_norm.weight if self._has_qk_norm else None
            q_norm_eps = float(attn_mod.q_norm.variance_epsilon) if self._has_qk_norm else 1e-6
            k_norm_eps = (
                float(attn_mod.k_norm.variance_epsilon) if self._has_qk_norm else q_norm_eps
            )
            layer_cache = ctx_kv_cache[layer_idx]
            _, window_size = self._resolve_block_attention(layer_idx)
            window_left = window_size[0]
            ran_fused_swa = False
            if (
                use_swa_attn
                and 0 <= window_left < DSPARK_SWA_MAX_WINDOW
                and layer_cache.is_cuda
                and layer_cache.dtype == torch.bfloat16
                and block_tables.stride(-1) == 1
            ):
                hpc_v, m_pad, _, bn_v, tiles_v, nsplit, warps_v = resolve_swa_tactic(
                    num_heads_per_rank,
                    num_kv_heads_per_rank,
                    head_dim,
                    B,
                    block_size,
                    window_left + 1,
                )
                if m_pad <= DSPARK_SWA_MAX_M:
                    swa_scratch = self._resolve_k31_swa_scratch(
                        max(max_batch_size, B),
                        num_heads_per_rank,
                        head_dim,
                        hpc_v,
                        m_pad,
                        nsplit,
                        noise_embedding.device,
                    )
                    if nsplit == 1 or swa_scratch is not None:
                        k31_dspark_swa_attn(
                            qkv_query,
                            q_norm_w,
                            k_norm_w,
                            cos_sin_cache,
                            query_positions_i32,
                            layer_cache,
                            block_tables,
                            seq_lens_after,
                            block_pages,
                            block_offsets,
                            num_heads=num_heads_per_rank,
                            num_kv_heads=num_kv_heads_per_rank,
                            head_dim=head_dim,
                            block_size=block_size,
                            window_left=window_left,
                            eps=q_norm_eps,
                            k_eps=k_norm_eps,
                            scale=bmm1_scale,
                            out=out_flat,
                            scratch=swa_scratch,
                            use_pdl=use_pdl,
                            block_n=bn_v,
                            tiles=tiles_v,
                            hpc=hpc_v,
                            num_warps=warps_v,
                        )
                        ran_fused_swa = True
            if not ran_fused_swa:
                q_flat = k31_gqa_qk_norm_rope_append(
                    qkv_query,
                    q_norm_w,
                    k_norm_w,
                    cos_sin_cache,
                    query_positions_i32,
                    block_pages,
                    block_offsets,
                    layer_cache,
                    num_heads=num_heads_per_rank,
                    num_kv_heads=num_kv_heads_per_rank,
                    head_dim=head_dim,
                    eps=q_norm_eps,
                    folded_layout=False,
                )
                trtllm_gen_ops.batch_decode_with_kv_cache(
                    query=q_flat,
                    kv_cache=(layer_cache[:, 0], layer_cache[:, 1]),
                    workspace_buffer=self._dflash_trtllm_gen_workspace,
                    block_tables=block_tables,
                    seq_lens=seq_lens_after,
                    max_seq_len=max_seq_len,
                    bmm1_scale=bmm1_scale,
                    bmm2_scale=1.0,
                    window_left=window_left,
                    out=out_flat,
                    sinks=None,
                    enable_pdl=use_pdl,
                    kv_layout="HND",
                    backend="trtllm-gen",
                    q_len_per_req=block_size,
                    max_q_len=None,
                    cum_seq_lens_q=None,
                    kv_cache_sf=None,
                    uses_shared_paged_kv_idx=True,
                    bmm1_scale_log2=None,
                    return_lse=False,
                    multi_ctas_kv_counter_buffer=self._dflash_trtllm_gen_counters,
                )
            attn_output = out_flat.view(B * block_size, q_size)

            post_ln = layer.post_attention_layernorm
            o_res_out = (
                torch.empty_like(res_flat) if (_layer0_out_of_place and layer_idx == 0) else None
            )
            mlp_in, res_flat = k31_dspark_linear_ar_add_rmsnorm(
                attn_output,
                attn_mod.o_proj.weight,
                res_flat,
                post_ln.weight,
                float(post_ln.variance_epsilon),
                getattr(attn_mod.o_proj, "all_reduce", None),
                bias=attn_mod.o_proj.bias,
                push_allreduce=oproj_allreduce_push,
                push_serves=push_serves,
                push_add_rmsnorm=_k31_dspark_push_add_rmsnorm,
                push_add_rmsnorm_serves=_k31_dspark_push_add_rmsnorm_serves,
                res_out=o_res_out,
            )
            mlp_act = None
            if self._k31_mlp_can_fuse_gate_up_silu(layer.mlp, mlp_in):
                gu_w = layer.mlp.gate_up_proj.weight
                swiglu_cfg = dspark_gate_up_swiglu_config(
                    mlp_in.shape[0], gu_w.shape[0], gu_w.shape[1]
                )
                if num_tokens in (20, 25) and gu_w.shape == (3584, 7168):
                    swiglu_cfg = (64, 24 if num_tokens == 20 else 32, 2, 9)
                if swiglu_cfg is not None:
                    w_perm = self._resolve_k31_gate_up_perm_weight(layer_idx, gu_w, swiglu_cfg[0])
                    if w_perm is not None:
                        mlp_act = torch.empty(
                            (mlp_in.shape[0], gu_w.shape[0] // 2),
                            dtype=torch.bfloat16,
                            device=mlp_in.device,
                        )
                        run_chunked_splitk_swiglu(
                            mlp_in.detach(), w_perm.t(), mlp_act, use_pdl, swiglu_cfg
                        )
            if mlp_act is None:
                gate_up_out = _k31_planned_column_linear(layer.mlp.gate_up_proj, mlp_in, plan)
                if gate_up_out is None:
                    gate_up_out = layer.mlp.gate_up_proj(mlp_in)
                mlp_act = layer.mlp._apply_activation(gate_up_out)
            next_ln = (
                self.model.layers[layer_idx + 1].input_layernorm
                if layer_idx + 1 < num_layers
                else self.model.norm
            )
            hs_normed_flat, res_flat = k31_dspark_linear_ar_add_rmsnorm(
                mlp_act,
                layer.mlp.down_proj.weight,
                res_flat,
                next_ln.weight,
                float(next_ln.variance_epsilon),
                getattr(layer.mlp.down_proj, "all_reduce", None),
                bias=layer.mlp.down_proj.bias,
                push_allreduce=oproj_allreduce_push,
                push_serves=push_serves,
                push_add_rmsnorm=_k31_dspark_push_add_rmsnorm,
                push_add_rmsnorm_serves=_k31_dspark_push_add_rmsnorm_serves,
                write_residual=(not _supports_res_ctrl or layer_idx + 1 < num_layers),
            )

        return hs_normed_flat


class _K31VocabShardedLogits(VocabShardedLogits):
    """Vocab-sharded target logits whose full-vocab gather uses ``lamport_vocab_gather``."""

    def __init__(self, head: VocabParallelHead, local: torch.Tensor, pair_allreduce):
        super().__init__(head, local)
        self._pair_allreduce = pair_allreduce

    def gather(self) -> torch.Tensor:
        if self._pair_allreduce is not None and lamport_vocab_gather_serves(
            self.local, self.head.lm_head.mapping, self._pair_allreduce
        ):
            return lamport_vocab_gather(self.local, self.head.lm_head.mapping, self._pair_allreduce)
        return super().gather()


class _K31ShardedDraftLogitsProcessor(nn.Module):
    """Temporary draft logits processor returning this rank's ungathered LM-head vocab shard."""

    def __init__(self, inner: LogitsProcessor, plan=None):
        super().__init__()
        self._inner = inner
        self._plan = plan

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head,
        attn_metadata,
        return_context_logits: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        if return_context_logits and not kwargs:
            return _k31_planned_lm_head_local(lm_head, hidden_states, self._plan)
        return self._inner(
            hidden_states,
            lm_head,
            attn_metadata,
            return_context_logits=return_context_logits,
            **kwargs,
        )


class K31DSparkWorker(UnifiedDraftCacheWorkerMixin, _EngineDSparkWorker):
    """Standalone DSpark worker on SM103 TEP with unified V2 draft KV cache, TP-sharded Markov
    sampling, vocab-sharded block verification, and fused GQA post-verify / context KV scatter.
    """

    _draft_reads_no_attn_metadata = True
    _k31_ctx_kv_ptrs: Optional[torch.Tensor] = None
    _k31_ctx_kv_ptrs_key: Optional[tuple[torch.device, tuple[int, ...]]] = None
    _draft_probs_sharded: bool = False
    _sharded_draft_probs_width: int = 0
    _k31_draft_slot_ids_cache: Optional[
        dict[tuple[int, int, int, bool, torch.device], torch.Tensor]
    ] = None
    _k31_rng_shifts_cache: Optional[dict[tuple[int, int, torch.device], torch.Tensor]] = None
    _k31_defer_post_draft: bool = False
    _k31_deferred_rewind: Optional[tuple[Optional[torch.Tensor], Optional[torch.Tensor], bool]] = (
        None
    )
    _k31_deferred_accept_record: Optional[tuple] = None

    def __init__(
        self,
        spec_config,
        mapping: Mapping,
        use_separate_draft_kv_cache: bool = False,
    ):
        super().__init__(spec_config, mapping, use_separate_draft_kv_cache)
        self._greedy_markov_push = os.environ.get("TRTLLM_K31_NV_GREEDY_MARKOV", "0") == "1"
        self._pair_allreduce = (
            tp_allreduce(mapping)
            if mapping is not None and mapping.tp_size > 1 and not mapping.enable_attention_dp
            else None
        )
        self._k31_low_m_plan = _k31_decode_plan(mapping)
        self._k31_ctx_kv_ptrs: Optional[torch.Tensor] = None
        self._k31_ctx_kv_ptrs_key: Optional[tuple[torch.device, tuple[int, ...]]] = None
        # Tracks whether any slot in spec_metadata.draft_probs holds sharded-only probabilities
        # (valid in [col_base, col_base + shard) on each rank) written without a full-vocab gather.
        self._draft_probs_sharded: bool = False
        self._sharded_draft_probs_width: int = 0
        self._k31_draft_slot_ids_cache: dict[
            tuple[int, int, int, bool, torch.device], torch.Tensor
        ] = {}
        self._k31_rng_shifts_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}
        self._k31_defer_post_draft: bool = False
        self._k31_deferred_rewind: Optional[
            tuple[Optional[torch.Tensor], Optional[torch.Tensor], bool]
        ] = None
        self._k31_deferred_accept_record: Optional[tuple] = None

    def _lazy_init_ctx_buffers(
        self, draft_model, spec_metadata, attn_metadata, draft_kv_cache_manager=None
    ):
        super()._lazy_init_ctx_buffers(
            draft_model, spec_metadata, attn_metadata, draft_kv_cache_manager
        )
        if self._ctx_paged and self._ctx_kv_buf is not None:
            caches = _k31_normalize_hnd_layer_caches(self._ctx_kv_buf)
            if caches is not None and all(
                c.is_cuda and c.ndim == 5 and c.shape[1] == 2 for c in caches
            ):
                key = (caches[0].device, tuple(int(c.data_ptr()) for c in caches))
                if self._k31_ctx_kv_ptrs is None or self._k31_ctx_kv_ptrs_key != key:
                    if not _k31_is_cuda_stream_capturing(True):
                        self._k31_ctx_kv_ptrs = build_layer_pool_ptrs(caches)
                        self._k31_ctx_kv_ptrs_key = key
                    else:
                        self._k31_ctx_kv_ptrs = None
                        self._k31_ctx_kv_ptrs_key = None
                if not _k31_is_cuda_stream_capturing(True):
                    if (
                        getattr(draft_model, "_cos_sin_cache_fp32", None) is None
                        and hasattr(draft_model, "_get_cos_sin_cache")
                        and getattr(getattr(draft_model, "model", None), "layers", None)
                    ):
                        draft_model._get_cos_sin_cache()
                return
        self._k31_ctx_kv_ptrs = None
        self._k31_ctx_kv_ptrs_key = None

    def _k31_head_context_group(self) -> bool:
        mapping = self.mapping
        return (
            mapping is not None
            and mapping.tp_size == mapping.world_size == 16
            and not mapping.enable_attention_dp
            and not torch.compiler.is_compiling()
            and not is_in_breakable_cuda_graph()
        )

    @staticmethod
    def _k31_head_context_window(metadata, spec) -> bool:
        return (
            metadata is not None
            and spec is not None
            and metadata.num_contexts == 0
            and metadata.num_seqs == 1
            and spec.runtime_draft_len == 7
            and getattr(spec, "is_cuda_graph", False)
        )

    def _k31_can_fuse_bookkeeping(self, num_contexts, accepted_tokens, page_table):
        return (
            num_contexts == 0
            and not self._ctx_unified_cache
            and accepted_tokens.stride(-1) == 1
            and page_table is not None
            and page_table.ndim == 2
            and page_table.shape[1] >= 1
            and page_table.stride(-1) == 1
            and (
                self._ctx_block_tables is None
                or (
                    self._ctx_block_tables_read is not None
                    and self._ctx_block_tables_read.shape[1] == page_table.shape[1]
                    and self._ctx_block_tables_read.stride(-1) == 1
                    and self._ctx_block_counts is not None
                    and self._ctx_base_pages is not None
                )
            )
            and (not self._has_unified_draft_cache() or self._ctx_position_offset is not None)
        )

    def _k31_take_verified_context(self, metadata, spec, drafter, accepted_tokens, total_rows):
        pending = getattr(self, "_k31_pending_head_context", None)
        self._k31_pending_head_context = None
        if not self._k31_head_context_group() or not torch.cuda.is_current_stream_capturing():
            return None
        table = (
            self._ctx_block_tables if self._ctx_block_tables is not None else self._ctx_page_table
        )
        ready = (
            self._k31_head_context_window(metadata, spec)
            and pending is not None
            and pending[0] is spec
            and total_rows == self._draft_tokens_per_req == 8
            and self._can_use_fused_gqa_ctx_scatter(drafter, spec, 1)
            and spec.get_hidden_states(total_rows) is not None
            and self._k31_can_fuse_bookkeeping(0, accepted_tokens, table)
        )
        # Falling back on any worker requires the ordinary projection and reduction on all workers.
        if self._k31_common_head_context_path(ready):
            return pending[1]
        return None

    def _k31_common_head_context_path(self, ready: bool) -> bool:
        from tensorrt_llm._torch.distributed.ops import _mnnvl_workspace_all_succeeded
        from tensorrt_llm._utils import mpi_comm, mpi_disabled

        comm = self.mapping.tp_group_pg if mpi_disabled() else mpi_comm()
        if not mpi_disabled() and comm.Get_size() != self.mapping.tp_size:
            return False
        with torch.device("cpu"):
            return _mnnvl_workspace_all_succeeded(comm, bool(ready))

    def _k31_local_feature_projection(self, hidden, metadata, spec, drafter):
        if (
            not self._k31_head_context_group()
            or not torch.cuda.is_current_stream_capturing()
            or not self._k31_head_context_window(metadata, spec)
            or not isinstance(drafter, K31GqaDSparkForCausalLM)
            or not do_multi_stream()
            or self._ctx_unified_cache
            or getattr(self, "guided_decoder", None) is not None
            or self._pair_allreduce is None
            or not self._can_use_fused_gqa_ctx_scatter(drafter, spec, 1)
            or getattr(type(spec), "maybe_capture_hidden_states", None)
            not in (
                DSparkSpecMetadata.maybe_capture_hidden_states,
                DFlashSpecMetadata.maybe_capture_hidden_states,
            )
            or getattr(spec, "_layer_to_idx", None) != {75: 0, 79: 1, 83: 2, 87: 3, 91: 4}
            or hidden.shape != (8, 7168)
        ):
            return None
        side = getattr(self, "_k31_feature_fc_stream", None)
        x = spec.get_hidden_states(8)
        shard = getattr(drafter, "_fc_input_slice", None)
        if (
            side is None
            or side[1] != hidden.device
            or x is None
            or x.shape != (8, 35840)
            or x.device != hidden.device
            or x.dtype != torch.bfloat16
            or not isinstance(shard, slice)
            or (shard.start, shard.stop, shard.step)
            != (self.mapping.tp_rank * 2240, (self.mapping.tp_rank + 1) * 2240, None)
            or (x.data_ptr() | drafter.fc.weight.data_ptr()) % 32 != 0
            or not _k31_linear_is_unquantized(drafter.fc)
            or getattr(drafter.fc, "bias", None) is not None
            or not _k31_norm_can_fuse_rmsnorm(drafter.hidden_norm, 7168, torch.bfloat16)
            or drafter._fc_all_reduce is None
            or not _k31_dspark_push_rmsnorm_serves(
                x[:, shard], drafter.fc.weight, drafter._fc_all_reduce, drafter.hidden_norm.weight
            )
        ):
            return None
        return _K31LocalFeatureFC(91, x[:, shard], drafter.fc.weight, side[0])

    def _k31_context_before_verify(
        self, hidden, head, attn_metadata, spec_metadata, drafter, projected_shard=None
    ):
        if not self._k31_head_context_group():
            return None
        import cutlass.cute as cute
        from cuda.bindings import driver as cuda

        from ....kernels.spec.draft_context_dependency import K31DraftContextBoundary

        # Capture participation is group-wide. Request metadata, prepared weights and cached results
        # are individual workers' inputs to the decision.
        capturing = torch.cuda.is_current_stream_capturing()
        window = self._k31_head_context_window(attn_metadata, spec_metadata)
        if not capturing and not window:
            return None
        plan = getattr(self, "_k31_low_m_plan", None)
        linear = head.lm_head if head is not None else None
        weight = getattr(linear, "weight", None)
        output_dtype = getattr(linear, "_writes_output_dtype", None)
        local_gemm = (
            window
            and plan is not None
            and hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and hidden.shape == (8, 7168)
            and isinstance(weight, torch.Tensor)
            and weight.device == hidden.device
            and weight.dtype == hidden.dtype
            and weight.shape == (10240, 7168)
            and _k31_linear_is_unquantized(linear)
            and getattr(linear, "bias", None) is None
            and not (callable(output_dtype) and output_dtype())
            and low_m_choice(plan, hidden, weight) is not None
        )
        prepared = getattr(self, "_k31_head_context_stream", None)
        if not capturing:
            if (
                local_gemm
                and do_multi_stream()
                and (prepared is None or prepared[2] != hidden.device)
            ):
                with torch.cuda.device(hidden.device):
                    side = _K31SideStream()
                    boundary = cute.compile(
                        K31DraftContextBoundary(),
                        cuda.CUstream(torch.cuda.current_stream(hidden.device).cuda_stream),
                    )
                    feature_side = _K31SideStream()
                self._k31_head_context_stream = (side, boundary, hidden.device)
                self._k31_feature_fc_stream = (feature_side, hidden.device)
                if (
                    isinstance(drafter, K31GqaDSparkForCausalLM)
                    and drafter._fc_input_slice is not None
                ):
                    from ....kernels.comm import bf16_ar_push_gemm, rubin_lamport_ar

                    warm_features = spec_metadata.get_hidden_states(8)
                    if warm_features is not None and warm_features.shape == (8, 35840):
                        warm_shard = warm_features[:, drafter._fc_input_slice]
                        if (
                            bf16_ar_push_gemm.can_push(warm_shard, drafter.fc.weight)
                            and (warm_shard.data_ptr() | drafter.fc.weight.data_ptr()) % 32 == 0
                        ):
                            bf16_ar_push_gemm.run_bf16_gemm_local(
                                warm_shard, drafter.fc.weight, torch.empty_like(hidden)
                            )
                            rubin_lamport_ar._compiled_push(
                                16, 7168, _k31_dspark_ar_use_one_shot(8, 7168, 16), False
                            )
            return None
        ready = (
            local_gemm
            and prepared is not None
            and prepared[2] == hidden.device
            and getattr(self, "guided_decoder", None) is None
            and self._pair_allreduce is not None
            and do_multi_stream()
            and isinstance(drafter, K31GqaDSparkForCausalLM)
            and not self._ctx_unified_cache
            and self._can_use_fused_gqa_ctx_scatter(drafter, spec_metadata, 1)
            and getattr(drafter, "_fused_kv_weight", None) is not None
            and getattr(drafter, "_k31_fused_layers_enabled", False)
        )
        features = spec_metadata.get_hidden_states(8) if ready else None
        ready = (
            ready
            and features is not None
            and features.shape == (8, 35840)
            and features.dtype == torch.bfloat16
            and features.device == hidden.device
        )
        if not self._k31_common_head_context_path(ready):
            return None
        side, boundary, _ = prepared
        execution = torch.cuda.current_stream(hidden.device)
        stream = cuda.CUstream(execution.cuda_stream)
        boundary(stream)
        side.fork.record(execution)
        with torch.cuda.stream(side.stream):
            side.fork.wait(side.stream)
            local = k31_low_m_linear(hidden, weight, plan, True)
            side.join.record(side.stream)
        try:
            if projected_shard is None:
                projected = drafter.project_target_hidden(features)
            else:
                from ....kernels.comm.rubin_lamport_ar import run_lamport_push

                # Both sender forms use the same Lamport representation and exactly one receiver.
                one_shot = _k31_dspark_ar_use_one_shot(8, 7168, 16)
                workspace = lamport_workspace(drafter._fc_all_reduce, 8, 7168, one_shot)
                run_lamport_push(workspace, projected_shard, one_shot, use_pdl=False)
                projected = torch.empty_like(projected_shard)
                dspark_lamport_add_rmsnorm(
                    workspace,
                    8,
                    None,
                    drafter.hidden_norm.weight,
                    _k31_norm_eps(drafter.hidden_norm),
                    projected,
                    one_shot=one_shot,
                    use_pdl=get_env_enable_pdl(),
                    two_shot_bits=one_shot
                    and not _k31_dflash2_push_mod._lam.one_shot_for(
                        8, 7168, 16, DEFAULT_ONE_SHOT_MAX_BYTES
                    ),
                )
            boundary(stream)
            raw = drafter._k31_project_context_kv(projected)
        finally:
            side.join.wait(execution)
        self._k31_pending_head_context = (spec_metadata, raw)
        return local

    def target_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head,
        logits_processor,
        attn_metadata,
        spec_metadata,
        draft_model,
        projected_shard=None,
    ):
        self._k31_pending_head_context = None
        head = self.target_vocab_parallel_head
        local = self._k31_context_before_verify(
            hidden_states, head, attn_metadata, spec_metadata, draft_model, projected_shard
        )
        if head is not None and self._pair_allreduce is not None:
            if local is None:
                local = _k31_planned_lm_head_local(
                    head.lm_head, hidden_states, getattr(self, "_k31_low_m_plan", None)
                )
            return _K31VocabShardedLogits(head, local, self._pair_allreduce)
        return super().target_logits(
            hidden_states, lm_head, logits_processor, attn_metadata, spec_metadata, draft_model
        )

    def _markov_block_tokens(self, draft_model, local_block, inputs):
        if self._greedy_markov_push and self._pair_allreduce is not None:
            tokens = try_greedy_markov_chain(
                local_block,
                inputs["first_prev_tokens"],
                draft_model.markov_w1,
                draft_model.markov_w2,
                self.mapping,
                self._pair_allreduce,
            )
            if tokens is not None:
                return tokens
        return super()._markov_block_tokens(draft_model, local_block, inputs)

    def _can_use_tp_markov_sampled_chain(
        self, draft_model, spec_metadata, num_gens: int, K: int
    ) -> bool:
        mapping = self.mapping
        if (
            K <= 0
            or num_gens <= 0
            or mapping is None
            or mapping.tp_size <= 1
            or mapping.enable_attention_dp
            or self._d2t is not None
            or not spec_metadata.wants_advanced_draft_sampling
            or spec_metadata.advanced_sampling_mode is not AdvancedSamplingMode.NO_TOPK_NO_TOPP
            or not getattr(draft_model, "has_markov_head", False)
            or getattr(draft_model, "lilicorr", None) is not None
            or getattr(draft_model, "has_candidate_selector", False)
            or type(getattr(draft_model, "logits_processor", None)) is not LogitsProcessor
        ):
            return False
        lm_head = getattr(draft_model, "lm_head", None)
        if not VocabParallelHead.supports(lm_head):
            return False
        if lm_head.mapping.tp_size != mapping.tp_size or lm_head.mapping.tp_rank != mapping.tp_rank:
            return False
        markov_w1 = getattr(draft_model, "markov_w1", None)
        markov_w2 = getattr(draft_model, "markov_w2", None)
        if (
            markov_w1 is None
            or markov_w2 is None
            or not markov_w1.is_cuda
            or not markov_w2.is_cuda
            or not markov_w1.is_contiguous()
        ):
            return False
        full_vocab = lm_head.num_embeddings
        return (
            markov_w1.shape[0] == full_vocab
            and markov_w2.shape[0] == full_vocab
            and lm_head.out_features * mapping.tp_size == full_vocab
        )

    def _can_keep_sharded_draft_probs(self, spec_metadata, full_vocab: int) -> bool:
        draft_probs = spec_metadata.draft_probs
        return (
            draft_probs is not None
            and draft_probs.is_cuda
            and draft_probs.dtype == torch.float32
            and draft_probs.dim() == 3
            and draft_probs.stride(-1) == 1
            and draft_probs.shape[-1] >= full_vocab
            and self.target_vocab_parallel_head is not None
            and self._pair_allreduce is not None
            and self._d2t is None
            and self.guided_decoder is None
            and spec_metadata.use_rejection_sampling
            and getattr(spec_metadata, "rejection_sample_method", "standard") == "block"
            and spec_metadata.advanced_sampling_mode is AdvancedSamplingMode.NO_TOPK_NO_TOPP
            and not getattr(spec_metadata, "is_ragged_verify", False)
            and not getattr(spec_metadata, "enable_penalty", False)
            and getattr(spec_metadata, "watermark_ready", False) is not True
        )

    def _can_use_tp_dspark_block_verify(self, logits, attn_metadata, spec_metadata) -> bool:
        mapping = self.mapping
        if (
            not isinstance(logits, VocabShardedLogits)
            or mapping is None
            or mapping.tp_size <= 1
            or mapping.enable_attention_dp
            or self._pair_allreduce is None
            or self.guided_decoder is not None
            or self._d2t is not None
            or attn_metadata.num_contexts != 0
        ):
            return False
        num_gens = attn_metadata.num_seqs - attn_metadata.num_contexts
        K = spec_metadata.runtime_draft_len
        if (
            num_gens <= 0
            or K <= 0
            or not self._can_use_rejection_sampling(spec_metadata)
            or getattr(spec_metadata, "rejection_sample_method", "standard") != "block"
            or spec_metadata.advanced_sampling_mode is not AdvancedSamplingMode.NO_TOPK_NO_TOPP
            or getattr(spec_metadata, "is_ragged_verify", False)
            or getattr(spec_metadata, "enable_penalty", False)
            or getattr(spec_metadata, "watermark_ready", False) is True
        ):
            return False
        head_mapping = logits.head.lm_head.mapping
        if head_mapping.tp_size != mapping.tp_size or head_mapping.tp_rank != mapping.tp_rank:
            return False
        local = logits.local
        if (
            not local.is_cuda
            or local.dim() != 2
            or local.stride(-1) != 1
            or local.dtype not in (torch.bfloat16, torch.float32)
        ):
            return False
        shard_width = local.shape[-1]
        full_vocab = logits.head.vocab_size
        if (
            shard_width % 2 != 0
            or shard_width * mapping.tp_size != full_vocab
            or full_vocab >= _MAX_VOCAB
            or local.shape[0] < num_gens * (K + 1)
        ):
            return False
        draft_probs = spec_metadata.draft_probs
        batch_slot_ids = spec_metadata.batch_slot_ids
        if draft_probs is None or batch_slot_ids is None:
            return False
        stored_vocab = (
            spec_metadata.draft_probs_last_dim
            if spec_metadata.draft_probs_last_dim > 0
            else spec_metadata.draft_probs_vocab_size
        )
        if (
            stored_vocab != full_vocab
            or not draft_probs.is_cuda
            or draft_probs.dtype != torch.float32
            or draft_probs.dim() != 3
            or draft_probs.stride(-1) != 1
            or draft_probs.shape[1] < K
            or draft_probs.shape[2] < full_vocab
            or batch_slot_ids.shape[0] < num_gens
        ):
            return False
        draft_tokens = spec_metadata.draft_tokens
        if draft_tokens is not None and draft_tokens.numel() != num_gens * K:
            return False
        req_temps = spec_metadata.request_temperatures
        req_seeds = spec_metadata.request_seeds
        req_offsets = spec_metadata.request_offsets
        return (
            req_temps is not None
            and req_seeds is not None
            and req_offsets is not None
            and req_temps.shape[0] >= num_gens
            and req_seeds.shape[0] >= num_gens
            and req_offsets.shape[0] >= num_gens
        )

    def _materialize_sharded_draft_probs(
        self, spec_metadata, num_contexts: int, batch_size: int
    ) -> None:
        """All-gather sharded draft probability rows for ``gen`` slots before full-vocab fallback."""
        if not self._draft_probs_sharded:
            return
        num_gens = batch_size - num_contexts
        draft_probs = spec_metadata.draft_probs
        batch_slot_ids = spec_metadata.batch_slot_ids
        K = spec_metadata.runtime_draft_len
        mapping = self.mapping
        shard_w = self._sharded_draft_probs_width
        if (
            num_gens <= 0
            or K <= 0
            or draft_probs is None
            or batch_slot_ids is None
            or mapping is None
            or mapping.tp_size <= 1
            or mapping.enable_attention_dp
            or shard_w <= 0
        ):
            return
        full_v = shard_w * mapping.tp_size
        if draft_probs.shape[1] < K or draft_probs.shape[2] < full_v:
            return
        col_base = mapping.tp_rank * shard_w
        gen_slots = batch_slot_ids[num_contexts:batch_size]
        local_q = draft_probs[gen_slots, :K, col_base : col_base + shard_w].contiguous()
        full_q = gather_vocab_fp32(
            local_q.view(num_gens * K, shard_w), mapping, self._pair_allreduce
        ).view(num_gens, K, full_v)
        draft_probs[gen_slots, :K, :full_v] = full_q

    def sample_and_accept_draft_tokens(self, logits, attn_metadata, spec_metadata):
        if self._can_use_tp_dspark_block_verify(logits, attn_metadata, spec_metadata):
            batch_size = attn_metadata.num_seqs
            num_gens = batch_size
            K = spec_metadata.runtime_draft_len
            local = logits.local
            shard_width = local.shape[-1]
            col_base = self.mapping.tp_rank * shard_width
            draft_tokens = self._reshape_draft_tokens_for_accept(
                spec_metadata, num_gens, local.device
            )
            slots = spec_metadata.batch_slot_ids[:num_gens]
            temperatures = spec_metadata.request_temperatures[:num_gens]
            local_draft_probs = spec_metadata.draft_probs[:, :, col_base : col_base + shard_width]
            single = num_gens == 1 and K == 7 and self.mapping.tp_size == 16
            batched = (
                3 <= num_gens <= 8
                and K in (5, 7)
                and self.mapping.tp_size in (8, 16)
                and _k31_dspark_fused_bookkeeping_enabled()
                and get_env_enable_pdl()
                and not _spec_interface._CHEAP_PADDING_ROWS
                and _spec_interface._PADDING_FILL_OVERRIDE is None
            )
            fused = (
                (single or batched)
                and draft_tokens.is_contiguous()
                and spec_metadata.request_offsets.dtype == torch.int64
                and self.force_num_accepted_tokens >= 0.0
            )
            if fused:
                seed = spec_metadata.request_seeds[:num_gens]
                from ....kernels.spec.pdl_verify_bookkeeping import prepare

                gen_local_logits, draft_tokens_i32, offset = prepare(
                    local,
                    draft_tokens,
                    slots,
                    spec_metadata.request_offsets[:num_gens],
                    getattr(spec_metadata, "dummy_slot_row", 0),
                    spec_metadata.rng_accept_slot * _RNG_SLOT_SPAN,
                )
            else:
                gen_local_logits = self._zero_padding_rows(
                    local[: num_gens * (K + 1)],
                    spec_metadata,
                    0,
                    batch_size,
                    K + 1,
                    packed_verify=True,
                ).reshape(num_gens, K + 1, shard_width)
                seed, offset = self._rng_state_per_request(
                    spec_metadata, 0, batch_size, slot=spec_metadata.rng_accept_slot
                )
                draft_tokens_i32 = draft_tokens.to(torch.int32).contiguous()
            accepted_tokens, num_accepted_tokens = k31_tp_dspark_block_verify(
                gen_local_logits,
                draft_tokens_i32,
                local_draft_probs,
                temperatures,
                seed,
                offset,
                slots,
                mapping=self.mapping,
                all_reduce=self._pair_allreduce,
            )
            if fused:
                if self.force_num_accepted_tokens != 0.0:
                    from ....kernels.spec.pdl_verify_bookkeeping import finish

                    force = self._fused_force_params(K, spec_metadata, local.device)
                    args = (accepted_tokens, num_accepted_tokens, draft_tokens_i32, force)
                    if getattr(self, "_k31_can_join_finish", False):
                        self._k31_pending_finish = args
                    else:
                        finish(*args)
                return accepted_tokens, num_accepted_tokens
            if self.force_num_accepted_tokens != 0.0:
                accepted_tokens[:, 1 : K + 1].copy_(draft_tokens_i32)
            num_accepted_tokens = self._apply_force_accepted_tokens(
                num_accepted_tokens, 0, K, spec_metadata=spec_metadata
            )
            return accepted_tokens, num_accepted_tokens

        batch_size = attn_metadata.num_seqs
        num_contexts = attn_metadata.num_contexts
        num_gens = batch_size - num_contexts
        if isinstance(logits, VocabShardedLogits) and (
            spec_metadata.use_rejection_sampling and not spec_metadata.is_all_greedy_sample
        ):
            logits = logits.gather()
        if num_gens > 0 and self._can_use_rejection_sampling(spec_metadata):
            self._materialize_sharded_draft_probs(spec_metadata, num_contexts, batch_size)
        return super().sample_and_accept_draft_tokens(logits, attn_metadata, spec_metadata)

    def _k31_finish_pending(self, record=None):
        args = getattr(self, "_k31_pending_finish", None)
        if args is None:
            return None
        self._k31_pending_finish = None
        from ....kernels.spec.pdl_verify_bookkeeping import finish

        return finish(*args, record=record)

    def _k31_can_defer_accept_record(self, attn_metadata, num_contexts: int, batch_size: int):
        """Return ``(manager, replay, is_dummy)`` when post-verify KDA replay + KV-len setup can
        fuse into ``k31_dflash2_accept_record``, else ``None``.
        """
        num_gens = batch_size - num_contexts
        manager = getattr(attn_metadata, "kv_cache_manager", None)
        if (
            num_contexts != 0
            or not 0 < num_gens <= K31_BOOKKEEPING_MAX_REQUESTS
            or not isinstance(manager, KimiK3HybridCacheManager)
            or "update_mamba_states" in vars(manager)
            or type(manager).update_mamba_states is not KimiK3HybridCacheManager.update_mamba_states
            or getattr(manager, "replay_layer_group_id", None) is not None
            or type(self)._prepare_kv_for_draft_forward
            is not K31DSparkWorker._prepare_kv_for_draft_forward
            or not hasattr(attn_metadata, "kv_lens_cuda")
            or not isinstance(attn_metadata.kv_lens_cuda, torch.Tensor)
            or not attn_metadata.kv_lens_cuda.is_cuda
            or attn_metadata.kv_lens_cuda.dtype != torch.int32
            or not attn_metadata.kv_lens_cuda[:num_gens].is_contiguous()
        ):
            return None
        replay = getattr(manager, "_speculative_state", None)
        mamba_meta = getattr(attn_metadata, "mamba_metadata", None)
        state_indices = getattr(mamba_meta, "state_indices", None)
        is_dummy = getattr(manager, "_dummy_request_mask", None)
        if (
            manager.kda_context_only
            or manager.local_num_mamba_layers == 0
            or not isinstance(replay, KDAReplayState)
            or not getattr(replay, "fused_accept_record", False)
            or replay.prev_num_accepted_tokens is None
            or not replay.prev_num_accepted_tokens.is_cuda
            or replay.prev_num_accepted_tokens.dtype != torch.int32
            or replay.prev_num_accepted_tokens.dim() != 1
            or not isinstance(state_indices, torch.Tensor)
            or not state_indices.is_cuda
            or state_indices.dtype not in (torch.int32, torch.int64)
            or not state_indices[:num_gens].is_contiguous()
            or not isinstance(is_dummy, torch.Tensor)
            or not is_dummy.is_cuda
            or not is_dummy[:num_gens].is_contiguous()
        ):
            return None
        return manager, replay, is_dummy

    _score_side: Optional[_K31SideStream] = None
    _step_stream: Optional[torch.cuda.Stream] = None
    _tokens_ready = False

    def run_with_logprobs(self, **kwargs):
        """Capture target log probabilities on a side stream while the next draft runs.

        The engine worker publishes the scores after its speculative step returns. The scorer reads
        the target shard and accepted tokens. It can start as soon as verification commits them.
        """
        spec = kwargs["spec_metadata"]
        attn = kwargs["attn_metadata"]
        logits = kwargs["logits"]
        if not (
            spec is not None
            and attn is not None
            and attn.num_seqs in (4, 5)
            and self.mapping is not None
            and spec.runtime_draft_len == 5
            and self.mapping.tp_size == 8
            and spec.is_cuda_graph
            and not torch.compiler.is_compiling()
            and spec.can_hold_logprob_request
            and spec.request_logprob_divisors is not None
            and do_multi_stream()
            and not is_in_breakable_cuda_graph()
            and self._can_use_tp_dspark_block_verify(logits, attn, spec)
        ):
            return self(**kwargs)
        if self._score_side is None:
            self._score_side = _K31SideStream()
        if not torch.cuda.is_current_stream_capturing():
            return self(**kwargs)

        side = self._score_side
        caller = torch.cuda.current_stream()
        self._step_stream = caller
        self._tokens_ready = False
        try:
            # SpecWorkerBase.forward checks the target's hidden states for non-finite rows on this stream first.
            side.stream.wait_stream(caller)
            with torch.cuda.stream(side.stream):
                return self(**kwargs)
        finally:
            self._step_stream = None
            self._tokens_ready = False
            side.join.record(side.stream)
            side.join.wait(caller)

    def _record_verified_tokens(self) -> None:
        """Record the dependency after the last write to the accepted IDs and counts."""
        if self._step_stream is not None and self._k31_pending_finish is None:
            assert self._score_side is not None
            self._score_side.fork.record(self._step_stream)
            self._tokens_ready = True

    def _forward_impl(self, *args, **kwargs):
        caller = self._step_stream
        if caller is None:
            return self._verify_and_draft(*args, **kwargs)

        # Keep verification and drafting on the caller stream. The engine scores on the side stream.
        side = self._score_side
        assert side is not None
        with torch.cuda.stream(caller):
            completed = False
            try:
                outputs = self._verify_and_draft(*args, **kwargs)
                completed = True
                return outputs
            finally:
                # Order fallback scoring and failure cleanup after the complete step.
                if not completed or not self._tokens_ready:
                    side.fork.record(caller)
                side.fork.wait(side.stream)

    def _verify_and_draft(
        self,
        input_ids,
        position_ids,
        hidden_states,
        logits,
        attn_metadata,
        spec_metadata,
        draft_model,
        resource_manager=None,
    ):
        num_contexts = attn_metadata.num_contexts
        batch_size = attn_metadata.num_seqs
        num_gens = batch_size - num_contexts
        K = spec_metadata.runtime_draft_len
        use_sharded_draft = self._can_use_tp_markov_sampled_chain(
            draft_model, spec_metadata, num_gens, K
        )
        use_sharded_verify = self._can_use_tp_dspark_block_verify(
            logits, attn_metadata, spec_metadata
        )
        fused_bookkeeping = _k31_dspark_fused_bookkeeping_enabled() and K > 0
        defer_accept = (
            self._k31_can_defer_accept_record(attn_metadata, num_contexts, batch_size)
            if fused_bookkeeping
            else None
        )
        if not use_sharded_draft and not use_sharded_verify and not fused_bookkeeping:
            return super()._forward_impl(
                input_ids,
                position_ids,
                hidden_states,
                logits,
                attn_metadata,
                spec_metadata,
                draft_model,
                resource_manager=resource_manager,
            )
        inner_processor = draft_model.logits_processor if use_sharded_draft else None
        if use_sharded_draft:
            draft_model.logits_processor = _K31ShardedDraftLogitsProcessor(
                inner_processor, plan=getattr(self, "_k31_low_m_plan", None)
            )
        vp = self._vocab_parallel if use_sharded_verify else None
        prev_vp_samples = vp.samples if vp is not None else False
        if vp is not None:
            vp.samples = True
        shadowed_manager = None
        if defer_accept is not None:
            manager, replay, is_dummy = defer_accept
            shadowed_manager = manager

            def _defer_update_mamba_states(
                attn_metadata=None,
                num_accepted_tokens=None,
                state_indices=None,
                accepted_leaf_positions=None,
            ):
                if (
                    accepted_leaf_positions is None
                    and isinstance(num_accepted_tokens, torch.Tensor)
                    and num_accepted_tokens.is_cuda
                    and num_accepted_tokens.dtype == torch.int32
                    and num_accepted_tokens[:batch_size].is_contiguous()
                    and isinstance(state_indices, torch.Tensor)
                    and state_indices.is_cuda
                    and state_indices.dtype in (torch.int32, torch.int64)
                    and state_indices[:batch_size].is_contiguous()
                ):
                    self._k31_deferred_accept_record = (
                        manager,
                        attn_metadata,
                        num_accepted_tokens,
                        state_indices,
                        is_dummy,
                        replay.prev_num_accepted_tokens,
                    )
                    return
                self._k31_finish_pending()
                KimiK3HybridCacheManager.update_mamba_states(
                    manager,
                    attn_metadata=attn_metadata,
                    num_accepted_tokens=num_accepted_tokens,
                    state_indices=state_indices,
                    accepted_leaf_positions=accepted_leaf_positions,
                )

            manager.update_mamba_states = _defer_update_mamba_states

        self._k31_pending_finish = None
        self._k31_can_join_finish = (
            defer_accept is not None
            and use_sharded_verify
            and (
                self._accept_stats is None
                or spec_metadata.is_cuda_graph
                or torch.cuda.is_current_stream_capturing()
            )
            and type(self)._prepare_kv_for_draft_forward
            is K31DSparkWorker._prepare_kv_for_draft_forward
        )
        prev_defer_post_draft = self._k31_defer_post_draft
        self._k31_defer_post_draft = fused_bookkeeping
        self._k31_deferred_rewind = None
        self._k31_deferred_accept_record = None
        try:
            outputs = super()._forward_impl(
                input_ids,
                position_ids,
                hidden_states,
                logits,
                attn_metadata,
                spec_metadata,
                draft_model,
                resource_manager=resource_manager,
            )
            step_fold = getattr(self, "_k31_drafter_step_fold", None)
            if step_fold is not None:
                step_fold.tag_outputs(outputs)
            return outputs
        finally:
            step_fold = getattr(self, "_k31_drafter_step_fold", None)
            if step_fold is not None:
                step_fold.completed = None
            self._k31_finish_pending()
            self._k31_can_join_finish = False
            self._k31_defer_post_draft = prev_defer_post_draft
            self._k31_deferred_rewind = None
            self._k31_deferred_accept_record = None
            if shadowed_manager is not None:
                shadowed_manager.__dict__.pop("update_mamba_states", None)
            if use_sharded_draft:
                draft_model.logits_processor = inner_processor
            if vp is not None:
                vp.samples = prev_vp_samples

    def _draft_slot_ids(
        self, draft_model, num_gens: int, block_size: int, num_draft_tokens: int
    ) -> torch.Tensor:
        shift_label = bool(getattr(draft_model, "shift_label", True))
        device = self._ctx_len.device if self._ctx_len is not None else torch.device("cuda")
        key = (num_gens, block_size, num_draft_tokens, shift_label, device)
        cache = self._k31_draft_slot_ids_cache
        if cache is None:
            cache = {}
            self._k31_draft_slot_ids_cache = cache
        cached = cache.get(key)
        if cached is not None:
            return cached
        ids = super()._draft_slot_ids(draft_model, num_gens, block_size, num_draft_tokens)
        if not _k31_is_cuda_stream_capturing(ids.is_cuda):
            cache[key] = ids
        return ids

    def _can_use_fused_gqa_ctx_scatter(self, draft_model, spec_metadata, num_gens: int) -> bool:
        return (
            _k31_dspark_fused_gqa_enabled()
            and num_gens > 0
            and not self._fused_gen_prepare_applies(spec_metadata)
            and self._ctx_paged
            and self._ctx_kv_buf is not None
            and getattr(draft_model, "lilicorr", None) is None
            and hasattr(draft_model, "k31_precompute_and_scatter_context_kv")
            and hasattr(draft_model, "_can_use_k31_ctx_kv_scatter")
            and hasattr(draft_model, "fc")
            and hasattr(draft_model, "hidden_norm")
            and getattr(draft_model, "_kv_factor", 2) == 2
            and spec_metadata.captured_hidden_states is not None
            and spec_metadata.runtime_draft_len + 1 == self._draft_tokens_per_req
            and draft_model._can_use_k31_ctx_kv_scatter(
                self._ctx_kv_buf, layer_pool_ptrs=self._k31_ctx_kv_ptrs
            )
        )

    def prepare_1st_drafter_inputs(
        self,
        input_ids: torch.LongTensor,
        position_ids: torch.LongTensor,
        hidden_states: torch.Tensor,
        accepted_tokens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        attn_metadata,
        spec_metadata: DFlashSpecMetadata,
        draft_model: nn.Module,
        total_target_tokens: int = 0,
    ):
        self._record_verified_tokens()
        early_context = self._k31_take_verified_context(
            attn_metadata, spec_metadata, draft_model, accepted_tokens, total_target_tokens
        )
        num_contexts = attn_metadata.num_contexts
        batch_size = attn_metadata.num_seqs
        num_gens = batch_size - num_contexts
        if not self._can_use_fused_gqa_ctx_scatter(draft_model, spec_metadata, num_gens):
            return super().prepare_1st_drafter_inputs(
                input_ids=input_ids,
                position_ids=position_ids,
                hidden_states=hidden_states,
                accepted_tokens=accepted_tokens,
                num_accepted_tokens=num_accepted_tokens,
                attn_metadata=attn_metadata,
                spec_metadata=spec_metadata,
                draft_model=draft_model,
                total_target_tokens=total_target_tokens,
            )

        captured_hs = spec_metadata.get_hidden_states(total_target_tokens)
        if captured_hs is None:
            return super().prepare_1st_drafter_inputs(
                input_ids=input_ids,
                position_ids=position_ids,
                hidden_states=hidden_states,
                accepted_tokens=accepted_tokens,
                num_accepted_tokens=num_accepted_tokens,
                attn_metadata=attn_metadata,
                spec_metadata=spec_metadata,
                draft_model=draft_model,
                total_target_tokens=total_target_tokens,
            )

        if self._resolved_mask_token_id is None:
            if (
                hasattr(self.spec_config, "mask_token_id")
                and self.spec_config.mask_token_id is not None
            ):
                self._resolved_mask_token_id = self.spec_config.mask_token_id
            elif hasattr(draft_model, "mask_token_id"):
                self._resolved_mask_token_id = draft_model.mask_token_id
            elif hasattr(draft_model.model, "mask_token_id"):
                self._resolved_mask_token_id = draft_model.model.mask_token_id
            else:
                raise ValueError(
                    "DFlash requires mask_token_id to be set. Please set it in DFlashDecodingConfig "
                    "or ensure the draft model config has 'dflash_config.mask_token_id' or 'mask_token_id'."
                )
        mask_token_id = self._resolved_mask_token_id
        embed_tokens = draft_model.draft_model_full.model.embed_tokens
        trained_mask_embedding = (
            getattr(draft_model, "mask_token_embedding", None)
            if mask_token_id == getattr(draft_model, "mask_token_id", None)
            else None
        )

        gen_num_accepted = num_accepted_tokens[num_contexts : num_contexts + num_gens]
        gen_accepted_tokens = accepted_tokens[num_contexts : num_contexts + num_gens, :]
        total_tokens_per_req = self._draft_tokens_per_req
        K = spec_metadata.runtime_draft_len
        K_plus_1 = K + 1
        block_size = self._compute_block_size

        slots = self._batch_to_slot_buffer.tensor[num_contexts : num_contexts + num_gens]
        device = slots.device
        page_table = (
            self._ctx_block_tables if self._ctx_block_tables is not None else self._ctx_page_table
        )
        if self._k31_can_fuse_bookkeeping(num_contexts, gen_accepted_tokens, page_table):
            embed_weight = None
            mask_row = None
            if (
                type(embed_tokens) is nn.Embedding
                and embed_tokens.padding_idx is None
                and embed_tokens.weight.ndim == 2
                and embed_tokens.weight.stride(1) == 1
                and embed_tokens.weight.device == device
            ):
                if trained_mask_embedding is not None:
                    if (
                        trained_mask_embedding.ndim == 1
                        and trained_mask_embedding.stride(0) == 1
                        and trained_mask_embedding.shape[0] == embed_tokens.weight.shape[1]
                        and trained_mask_embedding.dtype == embed_tokens.weight.dtype
                        and trained_mask_embedding.device == device
                    ):
                        embed_weight = embed_tokens.weight
                        mask_row = trained_mask_embedding
                elif 0 <= int(mask_token_id) < embed_tokens.weight.shape[0]:
                    embed_weight = embed_tokens.weight
                    mask_row = embed_tokens.weight[int(mask_token_id)]

            from ....kernels.spec.draft_token_projection import (
                ProjectedDraftBlock,
                token_projection_rows,
            )

            rows = None
            if (
                num_gens == 1
                and isinstance(draft_model, K31GqaDSparkForCausalLM)
                and embed_weight is not None
                and _k31_linear_is_unquantized(draft_model.model.layers[0].self_attn.qkv_proj)
            ):
                rows = token_projection_rows(draft_model, embed_weight, mask_row, block_size)
            token_projection = None
            if rows is not None:
                table, mask_projection = rows
                token_projection = (
                    table,
                    mask_projection,
                    table.new_empty((block_size, table.size(1))),
                )
            prep = k31_dspark_post_verify_prepare(
                gen_num_accepted,
                gen_accepted_tokens,
                slots,
                self._ctx_len,
                page_table,
                attn_metadata._seq_lens_cuda,
                page_size=self._ctx_page_size,
                block_size=block_size,
                width=K_plus_1,
                max_ctx=self._max_ctx,
                dummy_slot=self._dummy_slot,
                block_counts=self._ctx_block_counts if self._ctx_block_tables is not None else None,
                base_pages=self._ctx_base_pages if self._ctx_block_tables is not None else None,
                page_table_read=(
                    self._ctx_block_tables_read if self._ctx_block_tables is not None else None
                ),
                ctx_position_offset=(
                    self._ctx_position_offset if self._has_unified_draft_cache() else None
                ),
                embed_weight=embed_weight,
                mask_row=mask_row,
                token_projection=token_projection,
            )
            attn_metadata._seq_lens[:num_gens] = total_tokens_per_req
            noise_embed_2d = (
                prep.noise_embedding
                if prep.noise_embedding is not None
                else dflash_noise_block_embedding(
                    embed_tokens, prep.bonus, mask_token_id, block_size, trained_mask_embedding
                )
            )

            if early_context is not None:
                caches = _k31_normalize_hnd_layer_caches(self._ctx_kv_buf)
                drafter_kv = early_context
                draft_model._k31_scatter_projected_context(
                    drafter_kv,
                    prep.ctx_positions_i32,
                    prep.store_pages_i32,
                    prep.store_offsets_i32,
                    prep.store_mask,
                    caches,
                    self._k31_ctx_kv_ptrs,
                )
            else:
                gen_start = attn_metadata.num_ctx_tokens
                gen_hs = captured_hs[gen_start : gen_start + num_gens * total_tokens_per_req]
                proj_flat = draft_model.project_target_hidden(gen_hs.reshape(-1, gen_hs.shape[-1]))
                draft_model.k31_precompute_and_scatter_context_kv(
                    proj_flat,
                    prep.ctx_positions_i32,
                    prep.store_pages_i32,
                    prep.store_offsets_i32,
                    prep.store_mask,
                    self._ctx_kv_buf,
                    layer_pool_ptrs=self._k31_ctx_kv_ptrs,
                )
            return {
                "lilicorr_anchor": None,
                "noise_embedding": noise_embed_2d,
                "query_positions": prep.query_positions,
                "num_ctx_per_req": prep.num_ctx,
                "ctx_k_cache": self._ctx_k_buf,
                "ctx_v_cache": self._ctx_v_buf,
                "ctx_cache_batch_idx": (
                    prep.gen_rows if self._ctx_block_tables is not None else slots
                ),
                "target_input_tokens": input_ids,
                "first_prev_tokens": prep.bonus,
                "ctx_kv_cache": self._ctx_kv_buf,
                "ctx_page_table": (
                    self._ctx_block_tables_read
                    if self._ctx_block_tables is not None
                    else self._ctx_page_table
                ),
                "block_placement": (
                    ProjectedDraftBlock(prep.block_placement, token_projection[2])
                    if token_projection is not None
                    else prep.block_placement
                ),
            }

        gen_rows_out = torch.arange(
            num_contexts, num_contexts + num_gens, dtype=torch.long, device=device
        )
        bonus_idx = (gen_num_accepted - 1).clamp_min(0).long().unsqueeze(1)
        bonus = gen_accepted_tokens.gather(1, bonus_idx).squeeze(1).long()

        ctx_len_gen = self._ctx_len[slots]
        j_block = torch.arange(block_size, dtype=torch.long, device=device)
        offsets_kp1 = torch.arange(K_plus_1, dtype=torch.long, device=device)
        ctx_len_now = (ctx_len_gen + gen_num_accepted.long()).clamp_(max=self._max_ctx)
        query_position_ids = ctx_len_now.unsqueeze(1) + j_block.unsqueeze(0)
        ctx_position_ids = ctx_len_gen.unsqueeze(1) + offsets_kp1.unsqueeze(0)

        noise_embed_2d = dflash_noise_block_embedding(
            embed_tokens, bonus, mask_token_id, block_size, trained_mask_embedding
        )

        gen_start = attn_metadata.num_ctx_tokens
        gen_hs = captured_hs[gen_start : gen_start + num_gens * total_tokens_per_req]
        proj_flat = draft_model.project_target_hidden(gen_hs.reshape(-1, gen_hs.shape[-1]))

        gen_num_accepted_long = gen_num_accepted.long()
        col_idx = ctx_len_gen.unsqueeze(1) + offsets_kp1.unsqueeze(0)
        write_mask = offsets_kp1.unsqueeze(0) < gen_num_accepted_long.unsqueeze(1)
        if self._ctx_block_tables is not None:
            gen_capacity = self._ctx_block_counts[gen_rows_out] * self._ctx_page_size
            write_mask = write_mask & (col_idx < gen_capacity.unsqueeze(1))
            col_idx = torch.minimum(col_idx, (gen_capacity - 1).unsqueeze(1)).clamp_(min=0)
            rows_long = gen_rows_out.unsqueeze(1).expand(-1, K_plus_1).reshape(-1)
            page_table = self._ctx_block_tables
        else:
            write_mask = write_mask & (col_idx < self._max_ctx)
            col_idx = col_idx.clamp(min=0, max=max(self._max_ctx - 1, 0))
            rows_long = slots.unsqueeze(1).expand(-1, K_plus_1).reshape(-1)
            page_table = self._ctx_page_table

        col_flat = col_idx.reshape(-1)
        page_size = self._ctx_page_size
        max_pages = page_table.shape[1]
        page_pos = (col_flat // page_size).clamp(0, max(max_pages - 1, 0))
        store_pages = page_table[rows_long, page_pos].to(torch.int32)
        store_offsets = (col_flat % page_size).to(torch.int32)
        store_mask = write_mask.reshape(-1)
        pos_flat = ctx_position_ids.reshape(-1).to(torch.int32)

        if not draft_model.k31_precompute_and_scatter_context_kv(
            proj_flat,
            pos_flat,
            store_pages,
            store_offsets,
            store_mask,
            self._ctx_kv_buf,
            layer_pool_ptrs=self._k31_ctx_kv_ptrs,
        ):
            return super().prepare_1st_drafter_inputs(
                input_ids=input_ids,
                position_ids=position_ids,
                hidden_states=hidden_states,
                accepted_tokens=accepted_tokens,
                num_accepted_tokens=num_accepted_tokens,
                attn_metadata=attn_metadata,
                spec_metadata=spec_metadata,
                draft_model=draft_model,
                total_target_tokens=total_target_tokens,
            )

        self._advance_ctx_len(slots, gen_num_accepted_long)

        num_ctx_per_req_t = self._ctx_len[slots]
        ctx_page_table = self._ctx_page_table
        if self._ctx_block_tables is not None:
            allocated = dflash_allocated_ctx_limit(
                self._ctx_block_counts, self._ctx_page_size, block_size
            )
            if self._ctx_unified_cache:
                self._check_block_within_allocation(
                    num_ctx_per_req_t, allocated[gen_rows_out], block_size
                )
            num_ctx_per_req_t = torch.minimum(num_ctx_per_req_t, allocated[gen_rows_out])
            self._ctx_block_tables_read[gen_rows_out], num_ctx_per_req_t = dflash_rebased_ctx_view(
                self._ctx_block_tables[gen_rows_out],
                self._ctx_base_pages[slots],
                num_ctx_per_req_t,
                self._ctx_page_size,
            )
            ctx_page_table = self._ctx_block_tables_read

        attn_metadata._seq_lens_cuda[num_contexts : num_contexts + num_gens] = total_tokens_per_req
        attn_metadata._seq_lens[num_contexts : num_contexts + num_gens] = total_tokens_per_req

        return {
            "lilicorr_anchor": None,
            "noise_embedding": noise_embed_2d,
            "query_positions": query_position_ids.long(),
            "num_ctx_per_req": num_ctx_per_req_t,
            "ctx_k_cache": self._ctx_k_buf,
            "ctx_v_cache": self._ctx_v_buf,
            "ctx_cache_batch_idx": gen_rows_out if self._ctx_block_tables is not None else slots,
            "target_input_tokens": input_ids,
            "first_prev_tokens": bonus,
            "ctx_kv_cache": self._ctx_kv_buf,
            "ctx_page_table": ctx_page_table,
            "block_placement": None,
        }

    def _sample_block_draft_tokens(
        self,
        draft_model: nn.Module,
        gen_logits: torch.Tensor,
        gen_hidden_states: torch.Tensor,
        inputs: dict,
        spec_metadata,
        num_contexts: int,
        batch_size: int,
        logits_refined: bool = False,
    ) -> tuple[torch.Tensor, int]:
        mapping = self.mapping
        tp_size = mapping.tp_size if mapping is not None else 1
        markov_w1 = getattr(draft_model, "markov_w1", None)
        markov_w2 = getattr(draft_model, "markov_w2", None)
        if (
            not logits_refined
            and tp_size > 1
            and not mapping.enable_attention_dp
            and gen_logits.is_cuda
            and getattr(draft_model, "has_markov_head", False)
            and markov_w1 is not None
            and markov_w2 is not None
            and markov_w1.is_contiguous()
            and markov_w1.shape[0] == markov_w2.shape[0]
            and spec_metadata.wants_advanced_draft_sampling
            and spec_metadata.advanced_sampling_mode is AdvancedSamplingMode.NO_TOPK_NO_TOPP
            and getattr(draft_model, "lilicorr", None) is None
            and not getattr(draft_model, "has_candidate_selector", False)
            and gen_logits.shape[-1] % 2 == 0
            and gen_logits.shape[-1] * tp_size == markov_w2.shape[0]
        ):
            num_gens, num_drafts, shard_width = gen_logits.shape
            full_vocab = markov_w2.shape[0]
            col_base = mapping.tp_rank * shard_width
            batch_slot_ids = getattr(spec_metadata, "batch_slot_ids", None)
            dummy_slot_row = int(getattr(spec_metadata, "dummy_slot_row", 0))
            if dummy_slot_row > 0 and batch_slot_ids is not None:
                pad_slots = batch_slot_ids[num_contexts:batch_size]
            else:
                pad_slots = None
                gen_logits = self._zero_padding_rows(
                    gen_logits.reshape(num_gens * num_drafts, shard_width),
                    spec_metadata,
                    num_contexts,
                    batch_size,
                    num_drafts,
                ).reshape(num_gens, num_drafts, shard_width)
            sampling_params = self._draft_sampling_params(spec_metadata, num_contexts, batch_size)
            draft_probs = spec_metadata.draft_probs
            slots = (
                None
                if draft_probs is None
                else spec_metadata.batch_slot_ids[num_contexts:batch_size]
            )
            seed = spec_metadata.request_seeds[num_contexts:batch_size]
            draft_slot0 = spec_metadata.rng_draft_slot(0)
            req_offsets = spec_metadata.request_offsets
            if req_offsets is not None:
                offsets = req_offsets[num_contexts:batch_size]
                offset_base_delta = draft_slot0 * _RNG_SLOT_SPAN
                offset_step_span = _RNG_SLOT_SPAN
            else:
                offsets = self._rng_state_per_request(
                    spec_metadata,
                    num_contexts,
                    batch_size,
                    repeat=num_drafts,
                    slot=draft_slot0,
                )[1]
                offsets = offsets.view(num_gens, num_drafts).t().contiguous()
                offset_base_delta = 0
                offset_step_span = 0
            if hasattr(draft_model, "markov_w2_shard"):
                markov_w2_shard = draft_model.markov_w2_shard(col_base, shard_width)
            else:
                markov_w2_shard = markov_w2[col_base : col_base + shard_width]
            keep_sharded = self._can_keep_sharded_draft_probs(spec_metadata, full_vocab)
            probs_target = (
                draft_probs[:, :, col_base : col_base + shard_width]
                if keep_sharded
                else draft_probs
            )
            tokens = k31_tp_markov_sampled_chain(
                gen_logits,
                inputs["first_prev_tokens"],
                draft_model.markov_w1,
                markov_w2_shard,
                sampling_params[0],
                seed,
                offsets,
                probs_target,
                slots,
                mapping=mapping,
                all_reduce=self._pair_allreduce,
                keep_sharded_probs=keep_sharded,
                dummy_slot_row=dummy_slot_row,
                pad_slots=pad_slots,
                offset_base_delta=offset_base_delta,
                offset_step_span=offset_step_span,
                transition_bias=getattr(draft_model, "_k31_transition_bias", None),
                parent_input=inputs.get("target_input_tokens"),
            )
            if draft_probs is not None:
                spec_metadata.draft_probs_last_dim = full_vocab
                if keep_sharded:
                    self._draft_probs_sharded = True
                    self._sharded_draft_probs_width = shard_width
            return tokens, full_vocab
        return super()._sample_block_draft_tokens(
            draft_model,
            gen_logits,
            gen_hidden_states,
            inputs,
            spec_metadata,
            num_contexts,
            batch_size,
            logits_refined=logits_refined,
        )

    def _prepare_kv_for_draft_forward(
        self,
        attn_metadata,
        num_accepted_tokens: torch.Tensor,
        num_contexts: int,
        batch_size: int,
    ):
        deferred = self._k31_deferred_accept_record
        self._k31_deferred_accept_record = None
        if deferred is not None:
            manager, saved_meta, saved_num_acc, state_indices, is_dummy, prev_num_acc = deferred
            num_gens = batch_size - num_contexts
            if (
                num_contexts == 0
                and 0 < num_gens <= K31_BOOKKEEPING_MAX_REQUESTS
                and hasattr(attn_metadata, "kv_lens_cuda")
                and isinstance(attn_metadata.kv_lens_cuda, torch.Tensor)
                and attn_metadata.kv_lens_cuda.is_cuda
                and attn_metadata.kv_lens_cuda.dtype == torch.int32
                and attn_metadata.kv_lens_cuda[:num_gens].is_contiguous()
            ):
                self._kv_rewind_nc = num_contexts
                self._kv_rewind_bs = batch_size
                registered = getattr(self, "_k31_pending_finish", None)
                if registered is not None and registered[1].data_ptr() == saved_num_acc.data_ptr():
                    self._kv_rewind_amount = self._k31_finish_pending(
                        record=(
                            state_indices[:num_gens],
                            is_dummy[:num_gens],
                            prev_num_acc,
                            attn_metadata.kv_lens_cuda[:num_gens],
                        )
                    )
                else:
                    self._k31_finish_pending()
                    self._kv_rewind_amount = k31_dflash2_accept_record(
                        saved_num_acc[:num_gens],
                        state_indices[:num_gens],
                        is_dummy[:num_gens],
                        prev_num_acc,
                        attn_metadata.kv_lens_cuda[:num_gens],
                    )
                self._kv_rewind_pending = True
                self._update_metadata_for_draft(attn_metadata)
                return
            self._k31_finish_pending()
            KimiK3HybridCacheManager.update_mamba_states(
                manager,
                attn_metadata=saved_meta,
                num_accepted_tokens=saved_num_acc,
                state_indices=state_indices,
            )
        self._k31_finish_pending()
        if hasattr(attn_metadata, "kv_lens_cuda"):
            self._kv_rewind_nc = num_contexts
            self._kv_rewind_bs = batch_size
            self._kv_rewind_amount = 1 - num_accepted_tokens[num_contexts:batch_size]
            if batch_size > num_contexts:
                attn_metadata.kv_lens_cuda[num_contexts:batch_size] += 1
            self._kv_rewind_pending = True
            self._update_metadata_for_draft(attn_metadata)

    def _apply_kv_rewind_after_draft(self, attn_metadata, spec_metadata):
        if (
            self._k31_defer_post_draft
            and getattr(self, "guided_decoder", None) is None
            and type(self)._prepare_next_new_tokens is K31DSparkWorker._prepare_next_new_tokens
        ):
            is_warmup = spec_metadata.is_cuda_graph and not torch.cuda.is_current_stream_capturing()
            rewind = self._kv_rewind_amount
            apply_rewind = (
                not is_warmup and rewind is not None and hasattr(attn_metadata, "kv_lens_cuda")
            )
            if apply_rewind:
                kv_lens = attn_metadata.kv_lens_cuda[self._kv_rewind_nc : self._kv_rewind_bs]
                if (
                    isinstance(kv_lens, torch.Tensor)
                    and isinstance(rewind, torch.Tensor)
                    and kv_lens.is_cuda
                    and rewind.is_cuda
                    and kv_lens.dtype == torch.int32
                    and rewind.dtype == torch.int32
                    and kv_lens.shape == rewind.shape
                    and kv_lens.is_contiguous()
                    and rewind.is_contiguous()
                    and kv_lens.shape[0] <= K31_BOOKKEEPING_MAX_REQUESTS
                ):
                    self._kv_rewind_pending = False
                    self._k31_deferred_rewind = (kv_lens, rewind, True)
                    return
            else:
                self._kv_rewind_pending = False
                self._k31_deferred_rewind = (None, None, False)
                return
        super()._apply_kv_rewind_after_draft(attn_metadata, spec_metadata)

    def _prepare_next_new_tokens(
        self,
        accepted_tokens,
        next_draft_tokens,
        batch_indices_cuda,
        batch_size,
        num_accepted_tokens,
    ):
        deferred = self._k31_deferred_rewind
        self._k31_deferred_rewind = None
        if (
            _k31_dspark_fused_bookkeeping_enabled()
            and 0 <= batch_size <= K31_BOOKKEEPING_MAX_REQUESTS
            and batch_indices_cuda is not None
            and batch_indices_cuda.is_cuda
            and batch_indices_cuda.dtype in (torch.int32, torch.int64)
            and batch_indices_cuda[:batch_size].is_contiguous()
            and accepted_tokens.is_cuda
            and next_draft_tokens.is_cuda
            and num_accepted_tokens.is_cuda
            and accepted_tokens.dtype == torch.int32
            and next_draft_tokens.dtype == torch.int32
            and num_accepted_tokens.dtype == torch.int32
            and accepted_tokens.is_contiguous()
            and next_draft_tokens.is_contiguous()
            and num_accepted_tokens.is_contiguous()
            and next_draft_tokens.shape[0] == batch_size
            and num_accepted_tokens.shape[0] == batch_size
        ):
            if deferred is not None and deferred[2]:
                kv_lens, rewind, apply_rewind = deferred
            else:
                kv_lens = rewind = num_accepted_tokens.new_empty((0,))
                apply_rewind = False
            step_fold = getattr(self, "_k31_drafter_step_fold", None)
            if step_fold is not None and batch_size == 1:
                result = step_fold.finish(
                    kv_lens,
                    rewind,
                    accepted_tokens,
                    batch_indices_cuda[:batch_size],
                    num_accepted_tokens,
                    next_draft_tokens,
                    apply_rewind,
                )
                if result is not None:
                    return result
            return k31_dflash2_draft_tail(
                kv_lens,
                rewind,
                accepted_tokens,
                batch_indices_cuda[:batch_size],
                num_accepted_tokens,
                next_draft_tokens,
                apply_rewind,
            )
        if deferred is not None and deferred[2]:
            kv_lens, rewind, _ = deferred
            kv_lens -= rewind
            kv_lens.clamp_(min=0)
        return super()._prepare_next_new_tokens(
            accepted_tokens,
            next_draft_tokens,
            batch_indices_cuda,
            batch_size,
            num_accepted_tokens,
        )

    def _update_metadata_for_draft(self, attn_metadata) -> None:
        if isinstance(attn_metadata, K31DSAtrtllmAttentionMetadata):
            attn_metadata.update_for_spec_dec(refresh_device_metadata=False)
            return
        attn_metadata.update_for_spec_dec()
