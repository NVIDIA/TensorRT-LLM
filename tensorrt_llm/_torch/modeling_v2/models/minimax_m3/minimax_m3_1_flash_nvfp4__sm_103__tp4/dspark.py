# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-model standalone DSpark on this target: the engine's DSpark drafter and worker, with this target's fused paths.

The target keeps its own forward; the shell hands the step to `M3DSparkWorker`, the engine's `DSparkWorker` plus
the calls the shell makes on its worker (`capture_hidden_states`, `arm_capture_norm`, `tail_eligible`,
`prebuild`, `target_logits`, `__call__`). `prebuild` (at load, before the warmup, on every rank in the same
order) arms the worker's drafter hooks and sets up:

* the drafter glue in one launch each: the context K / V store, the step inputs, the context advance + read view, the
  block-table refresh, the paged decode's index prelude, the q / k norm + RoPE with the block's K / V append; the
  drafter attention and these kernels launch with PDL;
* the drafter's qkv / o / gate_up / down projections on this target's MXFP8 GEMV (`mxdraft`; drafter-only
  precision) and each boundary's all-reduce + add + RMSNorm in one launch (`ops/comm/m31_draft_ar_norm`);
* the drafter fc as column shards + a tagged-word all-gather (`ops/gemm/m31_fc_shard`), run on a side stream beside
  the verify together with hidden_norm and the context K / V GEMM (`PrepOverlap`);
* the greedy draft's one-launch Markov chain (`dspark_s4`); sampled drafts are drawn ancestrally, temperature only,
  through the engine's ancestral block override (`_draw_block`): on the vocab shard (`dspark_sharded_draw`), else
  by the family's replicated block draw;
* the verify: both LM heads on pinned cuBLASLt configs (`ops/gemm/m31_head_pin`), the verify logits' all-gather +
  cast in one multicast launch, the strict acceptance and the next-step input tokens in one launch each, the block
  verification in four launches (the family's `ops/m31_block_verify_fast`, which the TP8 target installs too), and
  the post-verify bookkeeping (the forced acceptance and the draft-forward KV rewind) in one launch
  (`ops/m3_verify_bookkeep`);
* in a captured step, the layer captures as a copy kernel.

Every other item computes the bits of the engine's lines it stands in for, except the MXFP8 drafter projections
(drafter-only precision) and the boundary all-reduce fold, which sums the ranks' partials in rank order as the one-shot
all-reduce does. Each set-up that involves the other ranks is agreed across the TP group, so every rank takes the same
paths.

The drafter is the engine's standalone DSpark drafter for the checkpoint's architecture, built through the draft model
registry. Its context K/V lives in the separate draft KV cache in the drafter's projection dtype (BF16): the drafter
takes neither the target's FP8 draft-KV override nor its NVFP4 KV algo (`draft_kv_override_applies`,
`keep_drafter_kv_dtype`).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn

from tensorrt_llm._torch.distributed import allgather
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import m31_dspark_norms as _dspark_norms
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import gumbel_draft
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import (
    m31_block_verify_fast as _fast_block_verify,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.comm import (
    allgather_cast as _allgather_cast,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import (
    dspark_ctx_store as _ctx_store,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import (
    dspark_qkv_epilogue as _qkv_epilogue,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import (
    strict_accept as _strict_accept,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark.dspark_block_tables import (
    enable_parallel_refresh,
    refresh_block_tables,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark.dspark_drafter_inputs import (
    drafter_inputs as _drafter_inputs,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark.dspark_forward_indices import (
    forward_indices,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark.dspark_qk_norm_rope import (
    qk_norm_rope,
    qk_norm_rope_append,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.step_copy import pdl_clone, rows_copy
from tensorrt_llm._torch.models.modeling_speculative import (
    external_drafter_config_kwargs,
    get_draft_model,
)
from tensorrt_llm._torch.speculative.dspark import DSparkWorker, set_ancestral_block_override
from tensorrt_llm._torch.speculative.interface import (
    _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
    _FORCE_ACCEPT_RNG_POOL_SIZE,
    _FORCE_ACCEPT_RNG_SLOT_STRIDE,
    _RNG_SLOT_SPAN,
    _force_accept_params,
    _real_draft_rows,
    should_use_separate_draft_kv_cache,
)
from tensorrt_llm.logger import logger

from .dspark_s4 import MAX_FAST_BATCH, S4WorkerMixin
from .dspark_sharded_draw import KMAX, ShardedMarkovDraw
from .mxdraft import route_mx_linears
from .ops import m3_step_nodes as _step_nodes
from .ops import m3_verify_bookkeep as _vbk
from .ops.activation.m31_drafter_mlp import drafter_mlp
from .ops.comm.m31_draft_ar_norm import DraftArNorm, stock_norm_applies
from .ops.dspark.dspark_ctx_advance import advance_ctx_and_read_view
from .ops.embedding.m3_embedding import m3_embedding
from .ops.gemm import m31_head_pin
from .ops.gemm.m31_fc_shard import FcShard
from .ops.mx_gemv import op as _mx_gemv

# capacity: fixed: allgather_cast.MAX_ROWS, the verify rows of 8 requests at draft length 7.
A1_MAX_ROWS = 64

# The engine DSpark worker's optional drafter hooks that prebuild arms; without any of them prebuild arms nothing
# and the engine's DSpark paths run.
_WORKER_HOOKS = (
    "enable_lean_glue",
    "enable_fused_drafter_inputs",
    "enable_fused_ctx_advance",
    "enable_fused_block_refresh",
    "enable_fused_forward_indices",
    "enable_fused_qk_norm_rope",
    "enable_fused_qk_norm_rope_append",
    "enable_attention_pdl",
    "enable_fused_ar_norm",
    "enable_fused_ar_norm_op",
    "enable_fused_kv_rewind",
    "enable_fused_ctx_store",
    "enable_ancestral_override",
    "enable_target_rows_projection",
    "enable_fused_qkv_norm_rope_append",
    "enable_residual_clone",
    "enable_drafter_mlp",
    "enable_block_verify_override",
)


def is_standalone_dspark(spec_config) -> bool:
    """Whether the deployment runs a standalone DSpark drafter (its own checkpoint, `decoding_type: DSpark`)."""
    return bool(
        spec_config is not None
        and spec_config.spec_dec_mode.use_one_engine()
        and spec_config.spec_dec_mode.is_dspark()
        and not getattr(spec_config, "draft_is_embedded_in_target", False)
    )


class M3EmbedTokens(nn.Module):
    """The target's token embedding as the module the drafter borrows (`load_weights_from_target_model`).

    The drafter embeds the bonus and mask tokens through `embed_tokens(ids)`; the target keeps its replicated
    table as a raw tensor and gathers it with `m3_embedding`, so this module calls the same gather on the same
    table (an exact gather, so the drafter sees the rows the target embeds)."""

    def __init__(self, core: nn.Module) -> None:
        super().__init__()
        self._core = [core]  # not a submodule: the table belongs to the target

    @property
    def weight(self) -> torch.Tensor:
        return self._core[0].w["embed"]

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return m3_embedding(ids, self.weight)


def fused_drafter_inputs(
    embed_tokens,
    accepted,
    num_accepted,
    slots,
    ctx_len,
    max_ctx,
    mask_token_id,
    trained_mask_embedding,
    block_size,
    tokens_per_request,
):
    """The drafter's step inputs in one launch (the family's `dspark_drafter_inputs`), for this target's embedding
    only: `M3EmbedTokens` is an exact gather of the replicated table, so the noise block is table rows (the trained
    mask row if the drafter keeps one). None for any other embedding: the stock path runs."""
    if not isinstance(embed_tokens, M3EmbedTokens):
        return None
    table = embed_tokens.weight
    mask_row = (
        trained_mask_embedding if trained_mask_embedding is not None else table[int(mask_token_id)]
    )
    return _drafter_inputs(
        accepted,
        num_accepted,
        slots,
        ctx_len,
        max_ctx,
        table,
        mask_row,
        block_size,
        tokens_per_request,
    )


def _capture_copy(spec_metadata, layer_id: int, hidden_states) -> bool:
    """`DFlashSpecMetadata.maybe_capture_hidden_states` for a residual-free [tokens, hidden] tap of the buffer's
    dtype (its copy into the layer's column slice of the capture buffer) as one copy kernel; False (the stock capture
    runs) for anything else."""
    buf = getattr(spec_metadata, "captured_hidden_states", None)
    layer_to_idx = getattr(spec_metadata, "_layer_to_idx", None)
    hidden_size = getattr(spec_metadata, "hidden_size", None)
    if buf is None or layer_to_idx is None or hidden_size is None:
        return False
    i = layer_to_idx.get(layer_id)
    if (
        i is None
        or not isinstance(hidden_states, torch.Tensor)
        or hidden_states.dim() != 2
        or hidden_states.shape[-1] != hidden_size
        or hidden_states.dtype != buf.dtype
        or buf.dim() != 2
        or hidden_states.shape[0] > buf.shape[0]
    ):
        return False
    dst = buf[: hidden_states.shape[0], i * hidden_size : (i + 1) * hidden_size]
    # No PDL on the kernel's own launch: its edge from the boundary all-reduce stays a full one, as a memcpy node's.
    return bool(rows_copy(dst, hidden_states, pdl=False))


class PrepOverlap:
    """One step's drafter prep on the side stream `side`: `start` (the fc column GEMM, at the step's start),
    `finish` (after the verify, once: the all-gather, hidden_norm, and with `kv` the context K / V GEMM + k_norm),
    `take` (join; the projected rows and their K / V, or None for rows it did not compute). Every launch is the stock
    call's: `project_target_hidden`'s `hidden_norm(shard.gather(shard.partial(rows)))` and the store's K / V GEMM +
    k_norm (the family's `ctx_kv_project`). No two kernels that wait on other CTAs share the GPU at once: stage 1 is
    a finite GEMM beside the verify draw, stage 2 (whose gather polls the peers) starts after the verify's last
    kernel."""

    def __init__(self, side, draft_model, shard, rows: torch.Tensor, kv: bool) -> None:
        self.side = side
        self.main = torch.cuda.current_stream()
        self.draft_model = draft_model
        self.shard = shard
        self.rows = rows
        self.kv_on = kv
        self.partial = None
        self.out = None  # (projected, (kv_flat, k) or None)
        self.joined = False

    def start(self) -> "PrepOverlap":
        self.side.wait_stream(self.main)
        with torch.cuda.stream(self.side):
            self.partial = self.shard.partial(self.rows.to(self.draft_model.fc.weight.dtype))
        return self

    def finish(self) -> None:
        if self.out is not None or self.joined:
            return
        dm = self.draft_model
        self.side.wait_stream(self.main)
        with torch.cuda.stream(self.side):
            projected = dm.hidden_norm(self.shard.gather(self.partial))
            kv = _ctx_store.ctx_kv_project(dm, projected) if self.kv_on else None
        self.partial = None
        for t in (projected, *(kv or ())):
            if t is not None:
                t.record_stream(self.main)
        self.out = (projected, kv)

    def join(self) -> None:
        if not self.joined:
            self.finish()
            self.main.wait_stream(self.side)
            self.joined = True

    def cancel(self) -> None:
        """Join without `finish`: on a rank unwinding from an exception, whose peers may not enter the gather, the
        main stream waits for the side-stream work already queued and no gather starts."""
        if not self.joined:
            self.main.wait_stream(self.side)
            self.partial = None
            self.joined = True

    def take(self, rows: torch.Tensor):
        self.join()
        if (
            self.out is None
            or rows.data_ptr() != self.rows.data_ptr()
            or tuple(rows.shape) != tuple(self.rows.shape)
            or rows.stride() != self.rows.stride()
            or rows.dtype != self.rows.dtype
        ):
            return None
        out, self.out = self.out, None
        return out


def _draw_block(worker, draft_model, gen_logits, inputs, spec_metadata, num_contexts, batch_size):
    """The engine's ancestral block override: `M3DSparkWorker`'s draw on this rank's vocab shard where it takes the
    step, else the family's replicated block draw over the gathered logits (`gumbel_draft.draw_block`: the same
    temperature-only Gumbel-max draw and stored proposals); None (the engine's loop) where neither takes it."""
    sharded = getattr(worker, "_sharded_block_draw", None)
    if sharded is not None:
        drawn = sharded(draft_model, gen_logits, inputs, spec_metadata, num_contexts, batch_size)
        if drawn is not None:
            return drawn
    return gumbel_draft.draw_block(
        worker, draft_model, gen_logits, inputs, spec_metadata, num_contexts, batch_size
    )


class M3DSparkWorker(S4WorkerMixin, DSparkWorker):
    """The engine's `DSparkWorker` with the calls this target's shell makes on its worker and this target's fused
    paths (see the module docstring). Each override takes only the calls it reproduces bit for bit and hands every
    other call to the engine's method."""

    # Set up by prebuild: the verify logits' multicast all-gather workspace (allgather_cast's arguments), the sharded
    # draw, the persistent rewind amounts of the one-launch KV rewind, whether the one-launch post-verify bookkeeping is
    # compiled, PrepOverlap's stream.
    _a1 = None
    _sdraw: Optional[ShardedMarkovDraw] = None
    _n3a_kv_buf: Optional[torch.Tensor] = None
    _vbk_ready = False
    _overlap_side: Optional[torch.cuda.Stream] = None
    # One step's state (cleared at its start and end): the deferred forced acceptance (num_contexts, draft length,
    # spec_metadata), the step's PrepOverlap until the drafter inputs, and (projected, (kv_flat, k)) of the joined
    # PrepOverlap for the store of that projected.
    _vbk_force = None
    _overlap: Optional[PrepOverlap] = None
    _overlap_kv = None

    # ------------------------------------------------------------------------------------------------ shell calls

    def capture_hidden_states(
        self, spec_metadata, layer_id: int, hidden_states, residual=None
    ) -> None:
        """The DFlash capture: layer output (hidden + residual) into the static capture buffer; in a captured step a
        residual-free tap is the same bytes by a copy kernel."""
        if (
            residual is None
            and torch.cuda.is_current_stream_capturing()
            and _capture_copy(spec_metadata, layer_id, hidden_states)
        ):
            return
        spec_metadata.maybe_capture_hidden_states(layer_id, hidden_states, residual)

    def arm_capture_norm(
        self, attn_metadata, spec_metadata, lm_head: nn.Module, draft_model
    ) -> None:
        """No capture norm: DSpark's fc reads the raw captured layers."""
        return None

    def tail_eligible(self, attn_metadata, spec_metadata, lm_head: nn.Module) -> bool:
        """Never: the target logits always reach the worker's verify."""
        return False

    def target_logits(self, hidden_states, attn_metadata, spec_metadata, lm_head: nn.Module):
        """The verify rows' gathered fp32 target logits, or None for the logits processor.

        On a decode-only, non-ragged step every row is a verify row and `gather_ids` is `arange(num_tokens)` (each
        generation request extends it with the next `1 + D` row indices), so the rows are a slice, not a gather.
        The processor's head is the column-parallel BF16 GEMM, an all-gather along the vocab and `.float()`; here
        the head runs on its pinned config and the all-gather, the rank-major concat and the fp32 cast are one
        multicast launch (`allgather_cast`) for the compiled row counts, else the NCCL all-gather along dim 0 and one
        strided copy: the same bytes, an exact widening. Shapes and host state only, so the decision is fixed per
        captured graph and the same on every rank."""
        from tensorrt_llm._torch.modules.linear import TensorParallelMode

        if spec_metadata is None or getattr(spec_metadata, "is_ragged_verify", False):
            return None
        if attn_metadata.num_contexts != 0 or spec_metadata.gather_ids is None:
            return None
        rows = hidden_states.shape[0]
        if spec_metadata.gather_ids.shape[0] != rows or rows == 0:
            return None
        if (
            getattr(lm_head, "tp_mode", None) != TensorParallelMode.COLUMN
            or not getattr(lm_head, "gather_output", False)
            or getattr(lm_head, "padding_size", 0) != 0
            or getattr(lm_head, "bias", None) is not None
        ):
            return None
        shard = m31_head_pin.head(lm_head, hidden_states)
        tp = lm_head.tp_size
        if tp == 1:
            return shard.float()
        if (
            self._a1 is not None
            and rows <= A1_MAX_ROWS
            and _allgather_cast.is_compiled(
                rows, shard.shape[-1], tp, 0, shard.device, peer_ilp=True
            )
        ):
            return _allgather_cast.allgather_cast(shard, **self._a1, peer_ilp=True)
        gathered = allgather(shard, lm_head.mapping, dim=0)
        vocab_shard = shard.shape[-1]
        out = torch.empty((rows, tp * vocab_shard), dtype=torch.float32, device=shard.device)
        out.view(rows, tp, vocab_shard).copy_(gathered.view(tp, rows, vocab_shard).transpose(0, 1))
        return out

    # --------------------------------------------------------------------------------------------------- prebuild

    def _all_ranks(self, local: bool) -> bool:
        """Whether `local` holds on every rank of the TP group (collective under TP without attention DP, else
        `local`)."""
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _mnnvl_workspace_all_succeeded,
        )

        mapping = self.mapping
        if mapping.tp_size <= 1 or mapping.enable_attention_dp:
            return bool(local)
        return _mnnvl_workspace_all_succeeded(_get_mnnvl_workspace_comm(mapping), bool(local))

    def prebuild(self, lm_head: nn.Module, draft_model) -> None:
        """Arm the drafter hooks and set up every fused path (see the module docstring), outside capture, on every rank
        in this order (the set-ups that agree across ranks are collective)."""
        missing = [name for name in _WORKER_HOOKS if not hasattr(self, name)]
        if missing:
            logger.info(
                f"M3.1 DSpark: prebuild skipped: the DSpark worker has no {missing[0]} hook "
                f"({len(missing)} of {len(_WORKER_HOOKS)} missing); the engine's DSpark paths run"
            )
            return
        device = lm_head.weight.device
        k = int(self.max_draft_len)
        _step_nodes.warm_up(device, int(lm_head.weight.shape[-1]), 1)
        # The drafter glue, one launch each.
        self.enable_lean_glue(draft_model, True)
        self.enable_fused_drafter_inputs(fused_drafter_inputs)
        self.enable_fused_ctx_advance(advance_ctx_and_read_view)
        enable_parallel_refresh(self.enable_fused_block_refresh(refresh_block_tables))
        self.enable_fused_forward_indices(draft_model, forward_indices)
        if self.enable_fused_qk_norm_rope(draft_model, qk_norm_rope):
            self.enable_fused_qk_norm_rope_append(draft_model, qk_norm_rope_append)
        self.enable_attention_pdl(draft_model, True)
        # The first draft layer's residual clone in a captured step as a PDL copy kernel, and each drafter MLP's
        # silu_and_mul launched with PDL.
        self.enable_residual_clone(draft_model, pdl_clone)
        self.enable_drafter_mlp(draft_model, drafter_mlp)
        _allgather_cast.LAUNCH_PDL = True
        route_mx_linears(draft_model, [b * k for b in range(1, MAX_FAST_BATCH + 1)])
        # The drafter qkv GEMV with the q / k norm + RoPE + K / V append in its epilogue, where it reproduces the GEMV.
        if _qkv_epilogue.route_mx_qk_norm_rope(draft_model, _mx_gemv):
            self.enable_fused_qkv_norm_rope_append(draft_model, _qkv_epilogue.qkv_norm_rope_append)
        self._prebuild_ar_norm_fold(draft_model)
        self.prebuild_s4(lm_head, draft_model)
        # The verify.
        _strict_accept.precompile((k,), device)
        self._a1 = self._prebuild_a1(lm_head)
        self._sdraw = self._prebuild_sharded_draw(draft_model)
        _strict_accept.precompile_kv_rewind(device)
        self._n3a_kv_buf = torch.empty(
            _strict_accept.max_requests(), dtype=torch.int32, device=device
        )
        self.enable_fused_kv_rewind(self._n3a_kv_rewind)
        _vbk.warm_up(device)
        self._vbk_ready = True
        verify = _fast_block_verify.install(self)
        logger.info(
            f"M3.1 DSpark: four-launch block verification {'on' if verify else 'off'} on rank "
            f"{self.mapping.tp_rank}"
        )
        m31_head_pin.install(m31_head_pin.HeadPin.build(lm_head, self.mapping.tp_rank))
        # The drafter prep: the fc shard, its gather and the side stream; the context store that takes the K / V the
        # side stream computed.
        self._prebuild_fc_shard(draft_model)
        self._prebuild_prep_overlap(draft_model)
        self.enable_target_rows_projection(self._project_target_rows)
        self.enable_fused_ctx_store(self._ctx_store)
        # Sampled drafts: drawn ancestrally through the block override.
        set_ancestral_block_override(_draw_block)
        self.enable_ancestral_override(True)

    def _prebuild_ar_norm_fold(self, draft_model) -> bool:
        """Each drafter boundary's all-reduce + add + RMSNorm in one launch (`DraftArNorm`) as the drafter's fused AR
        + norm op. Eligibility is decided by the model and the mapping alone (the same on every rank); then the
        collective build. `DraftArNorm` runs the stock pair for any call it does not serve, so the fused AR + norm's
        own fallback (the Linear's fused all-reduce) never runs. The outcome is logged once, with the reason when
        off."""
        on, why = self._build_ar_norm_fold(draft_model)
        logger.info(
            "M3.1 DSpark: drafter all-reduce + add + RMSNorm in one launch "
            f"{'on' if on else f'off ({why})'} on rank {self.mapping.tp_rank}"
        )
        return on

    def _build_ar_norm_fold(self, draft_model) -> Tuple[bool, str]:
        """`_prebuild_ar_norm_fold`'s work: (installed, why not)."""
        model = getattr(draft_model, "model", None)
        layers = list(getattr(model, "layers", []) or [])
        if not layers or getattr(draft_model, "has_block_conv", False):
            return False, "the drafter has no plain decoder layers"
        norms = [getattr(model, "norm", None)] + [
            n for layer in layers for n in (layer.input_layernorm, layer.post_attention_layernorm)
        ]
        linears = [m for layer in layers for m in (layer.self_attn.o_proj, layer.mlp.down_proj)]
        ars = [getattr(m, "all_reduce", None) for m in linears]
        if not all(stock_norm_applies(n) for n in norms):
            return False, "a drafter norm is not flashinfer's plain bf16 add + RMSNorm"
        if not (
            ars[0] is not None
            and all(
                a is not None
                and type(a) is type(ars[0])
                and getattr(a, "strategy", None) == getattr(ars[0], "strategy", None)
                and getattr(a, "mapping", None) is not None
                and list(a.mapping.tp_group) == list(ars[0].mapping.tp_group)
                for a in ars
            )
            and all(getattr(m, "reduce_output", False) for m in linears)
        ):
            return False, "the drafter's row-parallel projections do not share one all-reduce"
        if not self.enable_fused_ar_norm(draft_model):
            return False, "the DSpark worker declined the fused all-reduce + norm"
        fold = DraftArNorm.build(self.mapping, ars[0], True)
        if fold is None:
            self.enable_fused_ar_norm(draft_model, False)
            return False, "no TP4 group"
        return self.enable_fused_ar_norm_op(
            draft_model, fold
        ), "the draft model takes no fused AR + norm op"

    def _prebuild_a1(self, lm_head: nn.Module):
        """The verify logits' multicast all-gather workspace and its verify-row compiles, or None on every rank: without
        a column-parallel bf16 head over a TP group, or when a compile fails on any rank. The gather runs the kernel's
        `peer_ilp` form (its ready flag raised off the poll path, every peer slot's load issued before the stores;
        the same bits)."""
        from tensorrt_llm._torch.modules.linear import TensorParallelMode

        mapping = self.mapping
        if mapping.tp_size <= 1 or mapping.enable_attention_dp:
            return None
        cols = int(getattr(lm_head, "out_features", 0))
        sms = torch.cuda.get_device_properties(lm_head.weight.device).multi_processor_count
        k1 = int(self.max_draft_len) + 1
        # The grid is a function of the rows and the SM count: requiring every SM up to the workspace's MAX_GRID makes
        # it a function of the rows alone, the same on every rank.
        eligible = not (
            k1 > A1_MAX_ROWS
            or getattr(lm_head, "tp_mode", None) != TensorParallelMode.COLUMN
            or not getattr(lm_head, "gather_output", False)
            or getattr(lm_head, "padding_size", 0) != 0
            or getattr(lm_head, "bias", None) is not None
            or lm_head.weight.dtype != torch.bfloat16
            or cols <= 0
            or cols % 8 != 0
            or sms < _allgather_cast.MAX_GRID
        )
        if not self._all_ranks(eligible):
            return None
        rows = tuple(b * k1 for b in range(1, A1_MAX_ROWS // k1 + 1))
        if not _allgather_cast.precompile(
            lm_head.mapping, cols, rows, lm_head.weight.device, agree=self._all_ranks, peer_ilp=True
        ):
            logger.warning(
                "[M3 prebuild] verify logits multicast all-gather: a compile failed on some rank; every rank keeps "
                "the NCCL all-gather"
            )
            return None
        return _allgather_cast.workspace_args(lm_head.mapping, cols)

    def _prebuild_sharded_draw(self, draft_model) -> Optional[ShardedMarkovDraw]:
        """The sampled Markov draw on this rank's vocab shard, set up and compiled on every rank or on none
        (collective); None when it does not apply. Its logits are the draft head's vocab shard, so it needs the
        one-launch chain's set-up (`prebuild_s4`)."""
        mapping = self.mapping
        w1 = getattr(draft_model, "markov_w1", None)
        w2 = getattr(draft_model, "markov_w2", None)
        k = int(self.max_draft_len)
        tp = mapping.tp_size
        eligible = (
            w1 is not None
            and w2 is not None
            and tp > 1
            and not mapping.enable_attention_dp
            and w1.dtype == torch.bfloat16
            and w2.dtype == torch.bfloat16
            and tuple(w1.shape) == tuple(w2.shape)
            and w1.shape[1] == 256
            and w1.shape[0] % tp == 0
            and 1 <= k <= KMAX
            and self._s4 is not None
        )
        if not self._all_ranks(eligible):
            return None
        vocab = int(w1.shape[0])
        shard = vocab // tp
        dev = w1.device
        # The q-push staging holds the rows of two requests.
        draw = ShardedMarkovDraw.create(mapping, vocab, int(w1.shape[1]), dev, push_rows=2 * KMAX)
        # Compile and run once on every rank together (outside capture): no rank waits on a peer's compile later.
        one = torch.ones(1, dtype=torch.int64, device=dev)
        probs = torch.zeros(2, k, vocab, dtype=torch.float32, device=dev)
        draw(
            torch.zeros(1, k, shard, dtype=torch.bfloat16, device=dev), one.clone(), w1, w2,
            torch.ones(1, dtype=torch.float32, device=dev), one.clone(), one.clone(), _RNG_SLOT_SPAN, probs,
            one.clone(), -1,
        )  # fmt: skip
        torch.cuda.synchronize()
        return draw

    def _prebuild_fc_shard(self, draft_model) -> None:
        """The drafter fc as column shards with the tagged-word gather (collective: every rank builds or every rank
        declines; the gather's set-up is collective too)."""
        shard = None
        if getattr(draft_model, "_dflash_fc_split", None) is None:
            shard = FcShard.build(draft_model.fc, self.mapping)
        if shard is not None:
            shard.set_ll_gather()
        draft_model._dflash_fc_shard = shard

    def _prebuild_prep_overlap(self, draft_model) -> None:
        """PrepOverlap's stream, where its prep is exactly the drafter's projection: the fc shard with the tagged-word
        gather, the engine's `project_target_hidden` with the unsplit fc. Decided by the set-ups above (agreed across
        ranks), so no collective here."""
        from tensorrt_llm._torch.models.modeling_dflash import DFlashForCausalLM

        shard = getattr(draft_model, "_dflash_fc_shard", None)
        if (
            shard is not None
            and shard._ll is not None
            and getattr(draft_model, "_dflash_fc_split", None) is None
            and getattr(draft_model, "_fc_input_slice", None) is None
            and type(draft_model).project_target_hidden is DFlashForCausalLM.project_target_hidden
            and getattr(draft_model, "hidden_norm", None) is not None
        ):
            self._overlap_side = torch.cuda.Stream(device=torch.cuda.current_device())

    # ----------------------------------------------------------------------------------------- per-step hooks

    def _forward_impl(self, input_ids, position_ids, hidden_states, logits, attn_metadata, spec_metadata, draft_model,
                      resource_manager=None):  # fmt: skip
        """The step's PrepOverlap begun at its start and joined at its end (if the drafter inputs did not already);
        the per-step state cleared at the step's start and end."""
        self._vbk_force = None
        self._overlap_kv = None
        self._overlap = self._overlap_begin(input_ids, attn_metadata, spec_metadata, draft_model)
        done = False
        try:
            out = super()._forward_impl(input_ids, position_ids, hidden_states, logits, attn_metadata,
                                        spec_metadata, draft_model, resource_manager)  # fmt: skip
            done = True
            return out
        finally:
            ov, self._overlap = self._overlap, None
            self._overlap_kv = None
            self._vbk_force = None
            if ov is not None and done:
                ov.join()
            elif ov is not None:
                ov.cancel()

    def _overlap_begin(self, input_ids, attn_metadata, spec_metadata, draft_model):
        """This step's PrepOverlap, stage 1 launched, when the step is decode-only and non-ragged and the drafter inputs
        will project exactly these rows on the fc shard; else None. Host state only (the same on every rank)."""
        side = self._overlap_side
        if (
            side is None
            or input_ids is None
            or attn_metadata is None
            or spec_metadata is None
            or draft_model is None
            or attn_metadata.num_contexts != 0
            or attn_metadata.num_seqs <= 0
            or getattr(spec_metadata, "is_ragged_verify", False)
            or (getattr(spec_metadata, "runtime_draft_len", 0) or 0) <= 0
        ):
            return None
        captured = spec_metadata.get_hidden_states(input_ids.shape[0])
        if captured is None:
            return None
        n = attn_metadata.num_seqs * self._draft_tokens_per_req
        start = attn_metadata.num_ctx_tokens
        rows = captured[start : start + n]
        rows = rows.reshape(-1, rows.shape[-1])
        shard = draft_model._dflash_fc_shard
        if rows.shape[0] != n or shard is None or not shard.applies(draft_model.fc, n):
            return None
        buf = getattr(self, "_ctx_kv_buf", None)
        kv = (
            bool(getattr(self, "_ctx_paged", False))
            and buf is not None
            and buf[0].dtype == draft_model.fc.weight.dtype
            and getattr(draft_model, "_fused_kv_weight", None) is not None
            and _ctx_store.ctx_store_supported(draft_model, buf)
        )
        return PrepOverlap(side, draft_model, shard, rows, kv=kv).start()

    def sample_and_accept_draft_tokens(self, logits, attn_metadata, spec_metadata):
        """The engine's verify; then PrepOverlap's stage 2 (after the verify's last kernel)."""
        out = super().sample_and_accept_draft_tokens(logits, attn_metadata, spec_metadata)
        if self._overlap is not None:
            self._overlap.finish()
        return out

    def _project_target_rows(self, draft_model, rows):
        """The drafter's `project_target_hidden(rows)` from this step's PrepOverlap when it computed exactly these
        rows (`enable_target_rows_projection`); the K / V it also computed go to the store of that projection. None:
        the stock projection runs."""
        ov = self._overlap
        if ov is None:
            return None
        got = ov.take(rows)
        if got is None:
            return None
        projected, kv = got
        self._overlap_kv = (projected, kv) if kv is not None else None
        return projected

    def prepare_1st_drafter_inputs(self, *args, **kwargs):
        """The engine's drafter inputs (which take PrepOverlap's rows through `_project_target_rows`); the side
        stream is joined before the inputs return (before any drafter collective), whether or not they took its
        rows; on an exception it is cancelled (no gather starts)."""
        done = False
        try:
            out = super().prepare_1st_drafter_inputs(*args, **kwargs)
            done = True
            return out
        finally:
            if self._overlap is not None and done:
                self._overlap.join()
            elif self._overlap is not None:
                self._overlap.cancel()
            self._overlap_kv = None

    def _ctx_store(
        self,
        draft_model,
        projected,
        positions,
        num_accepted,
        request_rows,
        cols,
        block_table,
        kv_buf,
        tokens_per_request,
        *,
        capacity_counts=None,
        max_col=None,
    ):
        """The family's one-launch context store; with the K / V PrepOverlap already computed for this very
        `projected` (`ctx_kv_project`'s output), only its store launch."""
        rec, self._overlap_kv = self._overlap_kv, None
        return _ctx_store.fused_ctx_store(
            draft_model,
            projected,
            positions,
            num_accepted,
            request_rows,
            cols,
            block_table,
            kv_buf,
            tokens_per_request,
            capacity_counts=capacity_counts,
            max_col=max_col,
            kv=rec[1] if rec is not None and rec[0] is projected else None,
        )

    def _sharded_block_draw(
        self, draft_model, gen_logits, inputs, spec_metadata, num_contexts, batch_size
    ):
        """The ancestral block on this rank's vocab shard of the draft logits: (int32 tokens [rows, K], vocab), the
        replicated draw's tokens and proposal bits; None for a step it does not take (shapes and host state only, the
        same on every rank)."""
        draw = self._sdraw
        if (
            draw is None
            or spec_metadata is None
            or spec_metadata.is_all_greedy_sample
            or not self._draft_logits_are_sharded(gen_logits, spec_metadata)
            or not draw.supports(gen_logits, int(self.max_draft_len), spec_metadata.draft_probs)
        ):
            return None
        seed, offset = self._rng_state_per_request(
            spec_metadata, num_contexts, batch_size, slot=spec_metadata.rng_draft_slot(0)
        )
        # A dummy_slot_row of 0 is not published yet: row 0 is then a live request's, not padding.
        padding_slot = getattr(spec_metadata, "dummy_slot_row", 0)
        tokens = draw(
            gen_logits,
            inputs["first_prev_tokens"],
            draft_model.markov_w1,
            draft_model.markov_w2,
            spec_metadata.request_temperatures[num_contexts:batch_size],
            seed,
            offset,
            _RNG_SLOT_SPAN,
            spec_metadata.draft_probs,
            spec_metadata.batch_slot_ids[num_contexts:batch_size],
            padding_slot if padding_slot > 0 else -1,
        )
        spec_metadata.draft_probs_last_dim = draw.vocab
        return tokens, draw.vocab

    def _n3a_eligible(
        self, logits, draft_tokens, num_contexts: int, batch_size: int, spec_metadata
    ) -> bool:
        """Whether this step's strict acceptance takes the one-launch op: a decode-only, non-ragged, unwatermarked step
        whose logits hold exactly batch_size x (D + 1) verify rows and whose drafts the op takes. Host state and shapes
        only, so it is fixed per captured graph and the same on every rank. Decided before the target tokens are
        sampled, so the sampler runs exactly once either way."""
        if (
            spec_metadata is None
            or spec_metadata.is_ragged_verify
            or getattr(spec_metadata, "watermark_ready", False) is True
            or not isinstance(logits, torch.Tensor)
        ):
            return False
        if num_contexts != 0 or batch_size <= 0 or draft_tokens.dim() != 2:
            return False
        n_req, draft_len = draft_tokens.shape
        if n_req != batch_size or draft_len <= 0 or n_req > _strict_accept.max_requests():
            return False
        rows = logits.shape[0] if logits.dim() > 1 else 1
        return rows == batch_size * (draft_len + 1) and draft_tokens.is_contiguous()

    def _sample_and_accept_draft_tokens_base(
        self, logits, draft_tokens, num_contexts, batch_size, spec_metadata
    ):
        """The engine's strict acceptance with its epilogue in one launch: the same target tokens (the engine's
        sampler, called once), the same accepted tokens and counts, then the forced-acceptance override (its RNG pool
        and counter advance as on an engine step)."""
        if not self._n3a_eligible(logits, draft_tokens, num_contexts, batch_size, spec_metadata):
            return super()._sample_and_accept_draft_tokens_base(
                logits, draft_tokens, num_contexts, batch_size, spec_metadata
            )
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        target_tokens = self._sample_tokens_for_batch(
            logits, spec_metadata, num_contexts, batch_size
        )
        if _strict_accept.supports_strict_accept(
            target_tokens, draft_tokens
        ) and _strict_accept.is_compiled_strict_accept(target_tokens, draft_tokens):
            accepted, num_accepted = _strict_accept.spec_strict_accept(target_tokens, draft_tokens)
        else:
            # The sampler already ran: finish with the stock epilogue (the op's reference is that code).
            accepted, num_accepted = _strict_accept.spec_strict_accept.reference(
                target_tokens, draft_tokens
            )
        num_accepted = self._apply_force_accepted_tokens(
            num_accepted, num_contexts, draft_tokens.shape[-1], spec_metadata=spec_metadata
        )
        return accepted, num_accepted

    def _prepare_next_new_tokens(
        self,
        accepted_tokens,
        next_draft_tokens,
        batch_indices_cuda,
        batch_size,
        num_accepted_tokens,
    ):
        """The next step's input tokens in one launch, else the engine's index + concat."""
        batch_idx = batch_indices_cuda[:batch_size]
        if (
            next_draft_tokens.dim() == 2
            and next_draft_tokens.shape[0] == batch_size
            and _strict_accept.supports_next_new_tokens(
                accepted_tokens, num_accepted_tokens, batch_idx, next_draft_tokens
            )
            and _strict_accept.is_compiled_next_new_tokens(
                accepted_tokens, num_accepted_tokens, batch_idx, next_draft_tokens
            )
        ):
            return _strict_accept.spec_next_new_tokens(
                accepted_tokens, num_accepted_tokens, batch_idx, next_draft_tokens
            )
        return super()._prepare_next_new_tokens(
            accepted_tokens, next_draft_tokens, batch_indices_cuda, batch_size, num_accepted_tokens
        )

    def _n3a_kv_rewind(self, num_accepted, kv_lens, nc: int, bs: int):
        """The DFlash hook's draft-forward KV bookkeeping in one launch: `1 - num_accepted[nc:bs]` (a view of the
        persistent buffer) with `kv_lens[nc:bs] += 1`, or None (the stock lines) for operands or a variant it does
        not take."""
        n = bs - nc
        buf = self._n3a_kv_buf
        if buf is None or not _strict_accept.supports_kv_rewind(num_accepted, kv_lens, buf, nc, n):
            return None
        if not _strict_accept.is_compiled_kv_rewind(num_accepted, kv_lens):
            return None
        return _strict_accept.spec_kv_rewind(num_accepted, kv_lens, buf, nc, n)

    def _apply_force_accepted_tokens(
        self, num_accepted_tokens, num_contexts, runtime_draft_len: int, spec_metadata=None
    ):
        """In a captured decode-only step the forced-acceptance override is deferred to the one-launch post-verify
        bookkeeping (`_prepare_kv_for_draft_forward`), which writes the same counts into the same tensor before
        anything reads them; any other step runs the engine's override. The deferral declines where the counts are read
        in between: occurrence penalties and logit edits (updated from the counts right after the acceptance), a
        watermark (committed from them), ragged verification (the forced counts are clamped to verify_lens)."""
        if (
            self._vbk_ready
            and self.force_num_accepted_tokens != 0.0
            and spec_metadata is not None
            and not getattr(spec_metadata, "enable_penalty", False)
            and not getattr(spec_metadata, "is_ragged_verify", False)
            and getattr(spec_metadata, "watermark_ready", False) is not True
            and num_contexts == 0
            and torch.cuda.is_current_stream_capturing()
            and num_accepted_tokens.dtype == torch.int32
            and num_accepted_tokens.dim() == 1
            and num_accepted_tokens.is_contiguous()
            and 0 < num_accepted_tokens.numel() <= _vbk.MAX_ROWS
        ):
            self._vbk_force = (num_contexts, runtime_draft_len, spec_metadata)
            return num_accepted_tokens
        return super()._apply_force_accepted_tokens(
            num_accepted_tokens, num_contexts, runtime_draft_len, spec_metadata=spec_metadata
        )

    def _vbk_force_args(self, runtime_draft_len: int, spec_metadata, device):
        """The one-launch bookkeeping's forced-acceptance arguments, drawn as `_apply_force_accepted_tokens` draws, or
        None where that method leaves the counts unchanged."""
        params = _force_accept_params(self, runtime_draft_len, spec_metadata, device)
        if params is None:
            return None
        base_total, max_total, frac_part = params
        if frac_part > 0.0:
            return (
                _vbk.FORCE_FRAC,
                self._force_accept_rng_pool,
                self._force_accept_rng_counter,
                base_total,
                max_total,
                float(frac_part),
                _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
                _FORCE_ACCEPT_RNG_SLOT_STRIDE,
                _FORCE_ACCEPT_RNG_POOL_SIZE - 1,
            )
        return (_vbk.FORCE_INT, base_total)

    @staticmethod
    def _aligned16(*tensors) -> bool:
        return all(t.data_ptr() % 16 == 0 for t in tensors)

    def _prepare_kv_for_draft_forward(
        self, attn_metadata, num_accepted_tokens, num_contexts: int, batch_size: int
    ):
        """In a captured decode-only step, the deferred forced acceptance and the draft-forward KV rewind amount and
        kv_lens increment in one launch; the bookkeeping after them is the engine's. Any other step (or operands the
        launch does not take) runs the engine's lines, the deferred override first."""
        force, self._vbk_force = self._vbk_force, None
        kv_lens = getattr(attn_metadata, "kv_lens_cuda", None)
        buf = self._n3a_kv_buf
        n = batch_size - num_contexts
        real = _real_draft_rows(force[2], n) if force is not None else None
        if (
            self._vbk_ready
            and kv_lens is not None
            and kv_lens.dtype == torch.int32
            and buf is not None
            and self._fused_kv_rewind is not None
            and num_contexts == 0
            and n > 0
            and torch.cuda.is_current_stream_capturing()
            and _vbk.supports(num_accepted_tokens, kv_lens, buf, 0, n, real_rows=real)
            and self._aligned16(num_accepted_tokens, kv_lens, buf)
        ):
            fargs = (
                self._vbk_force_args(force[1], force[2], num_accepted_tokens.device)
                if force is not None
                else None
            )
            self._kv_rewind_amount = _vbk.verify_bookkeep(
                num_accepted_tokens, kv_lens, buf, 0, n, force=fargs, real_rows=real
            )
            self._kv_rewind_nc = 0
            self._kv_rewind_bs = batch_size
            self._kv_rewind_pending = True
            attn_metadata.update_for_spec_dec()
            return
        if force is not None:
            super()._apply_force_accepted_tokens(
                num_accepted_tokens, force[0], force[1], spec_metadata=force[2]
            )
        return super()._prepare_kv_for_draft_forward(
            attn_metadata, num_accepted_tokens, num_contexts, batch_size
        )


def build_dspark(
    shell, model_config: ModelConfig
) -> Tuple[ModelConfig, nn.Module, M3DSparkWorker, bool]:
    """The drafter config, the drafter and the worker of one-model standalone DSpark (mirrors
    `SpecDecOneEngineForCausalLM` for an external drafter)."""
    spec = model_config.spec_config
    if not is_standalone_dspark(spec):
        raise ValueError("build_dspark serves the standalone DSpark drafter only")
    draft_config = ModelConfig.from_pretrained(
        spec.speculative_model, **external_drafter_config_kwargs(model_config, spec)
    )
    # The drop is safe only because draft_config owns its QuantConfig: from_pretrained reads the drafter checkpoint
    # and takes no quant_config from the target. Never pass the target's quant_config in here.
    keep_drafter_kv_dtype(draft_config)
    draft_config.extra_attrs = model_config.extra_attrs
    use_separate = should_use_separate_draft_kv_cache(spec)
    draft = get_draft_model(model_config, draft_config, shell.lm_head, shell.model)
    # The drafter's backbone norms run plain, their checkpoint weights folded at load (`load_dspark_draft_weights`).
    _dspark_norms.build_backbone_norms_plain(draft)
    # A parallel drafter (DSpark) projects its block rows through the target's logits processor, as the one-engine
    # construction sets it.
    draft.logits_processor = shell.logits_processor
    worker = M3DSparkWorker(spec, model_config.mapping, use_separate_draft_kv_cache=use_separate)
    worker.set_draft_model(draft)
    shell.epilogue.append(draft)
    shell.epilogue.append(worker)
    return draft_config, draft, worker, use_separate


def load_dspark_draft_weights(shell, weights, weight_mapper=None) -> None:
    """The drafter's own checkpoint, then the target's embedding and head (mirrors
    `SpecDecOneEngineForCausalLM.load_draft_weights` for DSpark).

    The drafter borrows the target's embedding and head (`M3EmbedTokens.weight` is the target's table), so a drafter
    checkpoint that ships either is refused: it would load into a module the target owns or be shadowed by it."""
    borrowed = sorted(
        k for k in weights.keys() if "embed_tokens." in k or k.split(".")[-2:-1] == ["lm_head"]
    )
    if borrowed:
        raise ValueError(
            f"the DSpark drafter checkpoint ships tensors this target lends it (embedding / head): {borrowed[:4]}"
        )
    shell.draft_model.load_weights(
        weights=_dspark_norms.fold_backbone_norm_weights(weights), weight_mapper=weight_mapper
    )
    shell.draft_model.load_weights_from_target_model(shell)
    if shell.draft_model.lm_head is not shell.lm_head or (
        shell.draft_model.draft_model_full.model.embed_tokens is not shell.model.embed_tokens
    ):
        raise RuntimeError("the DSpark drafter does not borrow this target's embedding and head")


def keep_drafter_kv_dtype(draft_config: ModelConfig) -> None:
    """Drop any KV quantization from the drafter's config, so its context pool is allocated in its projection dtype.

    The one-engine construction copies the target's KV algo onto the drafter; on this target that is NVFP4, whose
    packed int8 pool the worker does not bind (it falls back to a private arena sized by the served sequence length,
    and a reused prefix's drafter K/V is lost). The cached quant modes are dropped with it, as the draft KV budget
    does."""
    for quant in [draft_config.quant_config, *(draft_config.quant_config_dict or {}).values()]:
        quant.kv_cache_quant_algo = None
        quant.__dict__.pop("quant_mode", None)
        quant.__dict__.pop("layer_quant_mode", None)


def draft_kv_override_applies(spec_config) -> bool:
    """The target's FP8 draft-KV override is an Eagle3 need; a DSpark drafter keeps its BF16 context pool."""
    return not is_standalone_dspark(spec_config)


__all__ = [
    "M3DSparkWorker",
    "M3EmbedTokens",
    "build_dspark",
    "draft_kv_override_applies",
    "is_standalone_dspark",
    "keep_drafter_kv_dtype",
    "load_dspark_draft_weights",
]
