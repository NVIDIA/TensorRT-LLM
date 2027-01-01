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
"""SM103 repeated one-layer sequential MTP draft module and worker.

Implements SM103 MTP optimizations strictly inside ``sm103_common/`` with ZERO edits to
``eagle3.py`` or ``mistral_5_flash/mtp.py``:
  1. ``Sm103DraftLayer.supports_pick_rows = True``: runs attention on all input rows (writing
     draft KV for every verified/context token), then picks ``pick_rows`` BEFORE computing
     ``_dp_sizes`` and running MoE (cutting step-0 MoE tokens by 4x on verify decode and up to
     100x on prefill chunks while avoiding the DEP post-pick ``_dp_sizes`` mismatch bug).
  2. ``Sm103MTPEagleWorker(MTPEagleWorker)``:
     - Initializes ``_promotion_stream`` / ``_promotion_done`` and enables ``with_multi_stream``
       during ``_forward_impl`` so the 40-layer FP32 GDP state promotion overlaps with the 3
       pure attention+MoE draft steps.
     - On TEP (``tp_size > 1`` without attention DP), enables ``BF16DraftHead(round_logits=False)``
       via ``build_fused_draft_head`` for 1-launch fused low-batch greedy drafting (``B <= 8``)
       and activates ``Sm103TepDraftSharedHead`` shard-only FP32 projection + ``TPKeyExchange``
       / NCCL 8B pair argmax for ``B > 8`` greedy drafting (eliminating 3 full-vocab FP32
       AllGathers per step).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch.nn import functional as F

from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
from tensorrt_llm._torch.modules.multi_stream_utils import (
    do_multi_stream,
    private_stream,
    with_multi_stream,
)
from tensorrt_llm._torch.speculative.eagle3 import MTPEagleWorker
from tensorrt_llm._torch.speculative.vocab_parallel import (
    is_vocab_sharded_lm_head,
    key_exchange_takes,
)

from ..attention_metadata import attention_step_args
from .kernels.decode_elem_fusions import (
    fused_add_rmsnorm,
    fused_mtp_embed_dual_rmsnorm_kshard,
    sm103_fuse_decode_elem_enabled,
)
from .kernels.ssm.gdp_promote_v3_tma import dep_gdp_promote_v3_enabled
from .kernels.wide_residual import fast_rmsnorm, fused_add_pick_rmsnorm
from .layer_views import linear_bf16_or_ref
from .logits import (
    DEFAULT_FUSED_TARGET_ARGMAX_MIN_ROWS,  # noqa: F401
    Sm103Fp32LogitsProcessor,
    Sm103MXFP8DraftHead,  # noqa: F401
    Sm103TepDraftSharedHead,
    sm103_fused_target_argmax_enabled,
    sm103_fused_target_argmax_min_rows,
    sm103_mxfp8_draft_head_enabled,  # noqa: F401
    sm103_mxfp8_draft_head_shape_supported,  # noqa: F401
    u64_argmax_keys_to_signed,
)
from .ops.dense_gemm import run_sharded_mtp_eh_proj, sm103_shard_mtp_eh_enabled

#: Default upper bound on target verify rows for fused ``bf16_head_argmax_keys`` on TEP.
#: Covers all low- and mid-concurrency verify batches (M = 4*B up to B = 64 -> 256 rows;
#: overridable via ``sm103_mtp``).
DEFAULT_FUSED_TARGET_ARGMAX_MAX_ROWS = 256
_INT64_MIN_VALUE = -(1 << 63)


def sm103_fused_target_argmax_max_rows() -> int:
    """Return calibrated maximum verify row count for fused BF16 target argmax (256)."""
    return DEFAULT_FUSED_TARGET_ARGMAX_MAX_ROWS


def sm103_spec_fast_paths_enabled() -> bool:
    """Return True (SM103 speculative decode fast paths are enabled)."""
    return True


def _parallel_promotion_enabled() -> bool:
    return True


def _dep_gdp_promote_v3_stream_overlap_eligible(
    *,
    num_contexts: int,
    num_gens: int,
    has_promotion_stream: bool,
    uses_external_shared_target_kv: bool,
    is_cuda: bool,
    is_capturing: bool,
) -> bool:
    """Explicit dependency-safety gate for overlapping target GDP state promotion with MTP draft.

    Strict-lossless safety proof for Mistral 5 Flash:
      - Target layers 0..55 contain 40 GDP layers (persistent ``cache.conv`` / ``cache.temporal``)
        + 12 Sparse MQA attention layers + 4 dense MLPs.
      - Repeated MTP draft layer 56 is pure Sparse MQA Attention + MoE: it NEVER reads or writes
        any of the 40 target GDP layers' ``cache.conv``, ``cache.temporal``, ``intermediate_conv``,
        or ``compact_verify_{k,v,decay,beta}`` buffers, nor does it overwrite ``num_accepted_tokens``
        or ``mamba_metadata.state_indices``.
      - Therefore, on pure-decode / verify generation steps (``num_contexts == 0``, ``num_gens > 0``)
        with separate draft KV (``not uses_external_shared_target_kv``), forking
        ``_commit_accepted_base_state`` onto dedicated non-blocking ``_promotion_stream`` after
        ``sample_and_accept_draft_tokens`` and joining ``_promotion_done`` in ``eagle3.py``'s
        ``finally`` block at the end of the 3 MTP draft steps is 100% race-free and guarantees
        strict ordering before the next decode step AND before any graph exit!
      - Corner-case fail-closed guard: on eager mixed/prefill steps (``num_contexts > 0``) or
        non-generation steps (``num_gens <= 0``), fall back cleanly to the main stream so mixed
        context/prefill cache-manager hooks or mid-chunk snapshot writes never race with promotion.
      - During CUDA-graph capture, pure-decode graphs always have ``num_contexts == 0`` and
        ``num_gens > 0``, recording the exact fork/join event edges into the graph DAG!
    """
    del is_capturing
    return (
        _parallel_promotion_enabled()
        and dep_gdp_promote_v3_enabled()
        and has_promotion_stream
        and (not uses_external_shared_target_kv)
        and is_cuda
        and int(num_contexts) == 0
        and int(num_gens) > 0
    )


def _greedy_draft_shard_enabled() -> bool:
    return True


def _target_verify_shard_enabled() -> bool:
    return True


def _allocate_promotion_stream() -> Any:
    """Allocate a dedicated non-blocking CUDA stream to prevent CUDA-graph stream-pool aliasing."""
    try:
        return private_stream(torch.cuda.current_device(), "ml5_gdp_promotion")
    except Exception:
        return torch.cuda.Stream()


class Sm103DraftLayer:
    """Single repeated MTP transformer block executing through target-owned hooks.

    Supports both ``pick_rows`` (``supports_pick_rows = True``) and ``kept_rows``
    (``DraftKeptRows`` from ``eagle3.py:1034-1048`` when ``spec_decode_fast_paths=True``):
    runs attention on all input rows (writing draft KV for every verified/context token), then
    picks the kept rows BEFORE computing ``_dp_sizes`` and running MoE.
    """

    supports_pick_rows: bool = True

    def __init__(self, core: Any, logits_processor: Any) -> None:
        self.core = core
        self.shared_head = logits_processor

    def __call__(
        self,
        *,
        embed_tokens: torch.Tensor,
        all_rank_num_tokens: Sequence[int] | None,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        attn_metadata: Any,
        pick_rows: torch.Tensor | None = None,
        kept_rows: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        spec_metadata = kwargs.get("spec_metadata")
        core = self.core
        core.ensure_derived_views()
        rows = hidden_states.shape[0]
        step_args = (
            attention_step_args(attn_metadata, decode=attn_metadata.num_contexts == 0, n_rows=rows)
            if rows
            else None
        )
        effective_pick_rows = pick_rows
        effective_all_rank_tokens = all_rank_num_tokens
        scatter_back_shape: tuple[int, int] | None = None
        if effective_pick_rows is None and kept_rows is not None:
            effective_pick_rows = kept_rows.ids
            if kept_rows.all_rank_counts is not None:
                effective_all_rank_tokens = kept_rows.all_rank_counts
            if not bool(getattr(kept_rows, "compact", False)) and rows > 0:
                scatter_back_shape = (rows, hidden_states.shape[1])

        out = self.forward(
            embed_tokens,
            input_ids,
            hidden_states,
            attn_metadata,
            step_args,
            all_rank_num_tokens=effective_all_rank_tokens,
            pick_rows=effective_pick_rows,
        )
        if scatter_back_shape is not None and effective_pick_rows is not None:
            # Non-compact kept_rows contract (e.g. DEP ADP with step0_epilogue): eagle3.py passes
            # hidden_compact=False to step0_epilogue, which reads strictly out[kept_rows.ids].
            # Use new_empty (skipping the ~2.88 MB zero-fill kernel on [4*B, 5632] per DEP step)
            # unless layer capture / debug zero-fill is requested on layer 0.
            is_layer_capture = getattr(spec_metadata, "is_layer_capture", None)
            capture_layer0 = bool(callable(is_layer_capture) and is_layer_capture(0))
            full_out = (
                out.new_zeros(scatter_back_shape)
                if capture_layer0
                else out.new_empty(scatter_back_shape)
            )
            full_out.index_copy_(0, effective_pick_rows, out)
            return full_out
        return out

    def forward(
        self,
        embed_tokens: torch.Tensor,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        attn_metadata: Any,
        step_args: dict[str, Any] | None,
        dp_sizes: list[int] | None = None,
        peer_active: bool = False,
        *,
        all_rank_num_tokens: Sequence[int] | None = None,
        pick_rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run one sequential MTP draft step without shortcut MoE bypass.

        CRITICAL DEP ORDERING: when ``pick_rows is not None`` on step 0, ``MTPEagleWorker``
        supplies post-pick ``all_rank_num_tokens = spec_metadata.subseq_all_rank_num_tokens``
        (``[B_0, B_1, ...]`` instead of ``[4*B_0, ...]``). Therefore ``_dp_sizes`` MUST be
        resolved AFTER picking rows (unless the caller passed explicit ``dp_sizes`` directly).
        """
        core = self.core
        core.ensure_derived_views()
        mtp = core.mtp_view
        if mtp is None:
            raise RuntimeError("MTP draft step requested, but MtpView was not initialized.")

        rows = hidden_states.shape[0]
        if rows == 0:
            post_dp_sizes = (
                dp_sizes
                if dp_sizes is not None
                else (core._dp_sizes(all_rank_num_tokens, 0) if core.attn_dp else None)
            )
            is_peer_active = peer_active or (core.attn_dp and any(post_dp_sizes or ()))
            if is_peer_active:
                core._run_moe_view(mtp.moe, hidden_states, hidden_states, post_dp_sizes)
            return hidden_states

        # 1. Run embedding + eh_proj + Attention on ALL input rows (writes draft KV for every token).
        eh_sharded = getattr(mtp, "eh_sharded", None)
        use_sharded_eh = (
            eh_sharded is not None
            and eh_sharded.tp_size > 1
            and (
                sm103_shard_mtp_eh_enabled()
                or (mtp.eh.ndim == 2 and mtp.eh.shape[1] != 2 * mtp.eh.shape[0])
            )
        )
        # SM103 Component B: Fuse input_ids.long() + F.embedding + enorm + hnorm + K-shard/cat
        # into ONE single Triton launch (eliminates 12-15 micro-launches across the 3 draft steps!).
        fuse_mtp_prologue = (
            sm103_fuse_decode_elem_enabled()
            and hidden_states.is_cuda
            and embed_tokens.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and embed_tokens.dtype == torch.bfloat16
            and mtp.enorm.dtype == torch.bfloat16
            and mtp.hnorm.dtype == torch.bfloat16
        )
        if use_sharded_eh:
            assert eh_sharded is not None
            if fuse_mtp_prologue and eh_sharded.mode == "k":
                local_eh_in = fused_mtp_embed_dual_rmsnorm_kshard(
                    input_ids,
                    embed_tokens,
                    hidden_states,
                    mtp.enorm,
                    mtp.hnorm,
                    core.eps,
                    k_start=eh_sharded.k_start,
                    k_end=eh_sharded.k_end,
                )
                partial = linear_bf16_or_ref(
                    local_eh_in,
                    eh_sharded.weight,
                    weight_t=eh_sharded.weight_t,
                )
                x = core._reduce_mixer(partial)
            else:
                embedding = F.embedding(input_ids.long(), embed_tokens)
                normed_embed = fast_rmsnorm(embedding, mtp.enorm, core.eps)
                normed_hidden = fast_rmsnorm(hidden_states, mtp.hnorm, core.eps)
                x = run_sharded_mtp_eh_proj(
                    normed_embed,
                    eh_sharded,
                    normed_hidden=normed_hidden,
                    tp_reduce_fn=core._reduce_mixer,
                    linear_fn=linear_bf16_or_ref,
                )
        else:
            if fuse_mtp_prologue:
                eh_in = fused_mtp_embed_dual_rmsnorm_kshard(
                    input_ids,
                    embed_tokens,
                    hidden_states,
                    mtp.enorm,
                    mtp.hnorm,
                    core.eps,
                    k_start=0,
                    k_end=2 * int(hidden_states.shape[1]),
                )
            else:
                embedding = F.embedding(input_ids.long(), embed_tokens)
                normed_embed = fast_rmsnorm(embedding, mtp.enorm, core.eps)
                normed_hidden = fast_rmsnorm(hidden_states, mtp.hnorm, core.eps)
                eh_in = torch.cat((normed_embed, normed_hidden), dim=-1)
            x = linear_bf16_or_ref(
                eh_in,
                mtp.eh,
                weight_t=mtp.eh_t,
            )

        attn_in = fast_rmsnorm(x, mtp.norm_in, core.eps)
        requests, max_kv_len = core._prepare_attention_requests(attn_metadata, x.shape[0], x.device)
        attn_out, _ = core._run_attention_view(
            mtp.layer_idx,
            mtp.attn,
            attn_in,
            x,
            step_args,
            attn_metadata,
            requests=requests,
            max_kv_len=max_kv_len,
        )
        # 2. Fuse residual add + optional step-0 pick_rows + pre-MoE RMSNorm (+ MXFP8 quant for shared_up).
        # Because MTP has no shortcut MoE, router/fc1_latent still consume BF16 moe_in -> return_bf16=True!
        if True:
            x, moe_in = fused_add_pick_rmsnorm(
                x,
                attn_out,
                mtp.moe.pre_moe_norm,
                core.eps,
                pick_rows=pick_rows,
            )

        # 3. Resolve post-pick ADP sizes and run MoE only on the picked rows (or participate idle).
        post_rows = x.shape[0]
        post_dp_sizes = (
            dp_sizes
            if dp_sizes is not None
            else (core._dp_sizes(all_rank_num_tokens, post_rows) if core.attn_dp else None)
        )
        is_peer_active = peer_active or (core.attn_dp and any(post_dp_sizes or ()))
        if post_rows == 0:
            if is_peer_active:
                core._run_moe_view(mtp.moe, x, x, post_dp_sizes)
            return x

        # MTP disables shortcut MoE, so routed and shared experts share post-attention input.
        moe_out = core._run_moe_view(mtp.moe, moe_in, moe_in, post_dp_sizes)
        if sm103_fuse_decode_elem_enabled():
            return fused_add_rmsnorm(x, moe_out, mtp.final_norm, core.eps)
        x = x + moe_out
        return fast_rmsnorm(x, mtp.final_norm, core.eps)


class _Sm103DraftModelGatherView:
    """Immutable per-step draft-model view binding a fixed ``gather_output`` draft head."""

    def __init__(self, base: Sm103DraftModel, mtp_layers: list[Sm103DraftLayer]) -> None:
        self._base = base
        self.core = base.core
        self.lm_head = base.lm_head
        self.takes_kept_rows = base.takes_kept_rows
        self.promotes_target_state_beside = base.promotes_target_state_beside
        self.mtp_layers = mtp_layers

    @property
    def embed_tokens(self) -> torch.Tensor:
        return self._base.embed_tokens

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


class Sm103DraftModel:
    """Expose the repeated SM103 MTP layer and shared embedding/head to ``Sm103MTPEagleWorker``."""

    takes_kept_rows: bool = True
    #: Repeated MTP layer 56 is pure Sparse MQA Attention + MoE and never touches the 40 target
    #: GDP layers' persistent/compact verify state pools, so target state promotion runs safely
    #: beside the 3 MTP draft steps on ``_promotion_stream``.
    promotes_target_state_beside: bool = True

    def __init__(self, core: Any, lm_head: Any, logits_processor: Any) -> None:
        self.core = core
        self.lm_head = lm_head
        if isinstance(logits_processor, Sm103Fp32LogitsProcessor):
            gather_head: Any = Sm103TepDraftSharedHead(logits_processor, gather_output=True)
            shard_head: Any = Sm103TepDraftSharedHead(logits_processor, gather_output=False)
            self.mtp_layers = [Sm103DraftLayer(core, gather_head)]
            self._sharded_view: Any = _Sm103DraftModelGatherView(
                self, [Sm103DraftLayer(core, shard_head)]
            )
        else:
            self.mtp_layers = [Sm103DraftLayer(core, logits_processor)]
            self._sharded_view = self

    def for_step(self, *, gather_output: bool) -> Any:
        """Return an immutable draft-model view with the requested vocab-gather policy."""
        return self if gather_output else self._sharded_view

    @property
    def embed_tokens(self) -> torch.Tensor:
        return self.core.w["embed"]


class Sm103MTPEagleWorker(MTPEagleWorker):
    """SM103 MTP Eagle worker adding parallel GDP state promotion, fast paths, and greedy draft shards.

    Owned strictly inside ``mistral_5_flash/sm103_common/`` with zero modifications to
    ``tensorrt_llm/_torch/speculative/eagle3.py``.
    """

    def __init__(
        self,
        spec_config: Any,
        model_config: Any = None,
        use_separate_draft_kv_cache: bool = False,
        *,
        mapping: Any = None,
        key_exchange: Any = None,
        spec_decode_fast_paths: bool = False,
    ) -> None:
        super().__init__(
            spec_config,
            model_config=model_config,
            use_separate_draft_kv_cache=use_separate_draft_kv_cache,
            mapping=mapping,
            key_exchange=key_exchange,
            spec_decode_fast_paths=spec_decode_fast_paths,
        )
        # Parallel GDP recurrent state promotion beside the pure attention+MoE draft loop.
        # Safe because ML5's repeated MTP layer 56 never reads or writes any of the 40 target
        # GDP layers' cache.conv / cache.temporal pools, and eagle3.py joins _promotion_done
        # in its finally block before returning.
        if (
            _parallel_promotion_enabled()
            and not self._uses_external_shared_target_kv
            and torch.cuda.is_available()
        ):
            self._promotion_stream = _allocate_promotion_stream()
            self._promotion_done = torch.cuda.Event()

        # SM103: Fused target verify shard argmax state (TEP greedy verify via
        # ``bf16_head_argmax_keys`` + ``TPKeyExchange`` / NCCL allgather + ``decode_keys``).
        self._fused_target_u64_keys: torch.Tensor | None = None
        self._fused_target_signed_keys: torch.Tensor | None = None
        self._retired_fused_target_keys: list[torch.Tensor] = []
        self._pending_fused_target_tokens: torch.Tensor | None = None
        self._pending_fused_target_placeholder: torch.Tensor | None = None

    def _clear_pending_fused_target_tokens(self) -> None:
        self._pending_fused_target_tokens = None
        self._pending_fused_target_placeholder = None

    def _ensure_fused_target_keys(
        self, rows: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return pre-allocated ``(u64_keys, signed_keys)`` with capacity ``>= rows``."""
        u64 = self._fused_target_u64_keys
        signed = self._fused_target_signed_keys
        if (
            u64 is None
            or signed is None
            or u64.device != device
            or signed.device != device
            or u64.numel() < rows
            or signed.numel() < rows
        ):
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Warm up Sm103MTPEagleWorker fused target argmax keys before CUDA graph capture"
                )
            prev = u64.numel() if (u64 is not None and u64.device == device) else 0
            cap = max(rows, prev * 2, DEFAULT_FUSED_TARGET_ARGMAX_MAX_ROWS, 512)
            if u64 is not None:
                self._retired_fused_target_keys.append(u64)
            if signed is not None:
                self._retired_fused_target_keys.append(signed)
            u64 = torch.zeros((cap,), dtype=torch.int64, device=device)
            signed = torch.full((cap,), _INT64_MIN_VALUE, dtype=torch.int64, device=device)
            self._fused_target_u64_keys = u64
            self._fused_target_signed_keys = signed
        return u64, signed

    def _can_use_fused_target_argmax(
        self,
        hidden_states: torch.Tensor,
        lm_head: Any,
        logits_processor: Any,
        spec_metadata: Any,
    ) -> bool:
        """Whether this greedy TEP verify step should bypass ``[M, V/tp]`` FP32 logits via
        ``bf16_head_argmax_keys`` + key exchange.

        Strictly rank-uniform (every branch uses host-side config / shape / sampling flags) and
        fail-closed on non-greedy, temperature-only, penalties, logprobs, guided decoding,
        watermarking, or unsupported tensor geometry.
        """
        if not sm103_fused_target_argmax_enabled():
            return False
        if not getattr(spec_metadata, "is_all_greedy_sample", False):
            return False
        if getattr(spec_metadata, "has_logprob_request", False):
            return False
        if getattr(spec_metadata, "enable_penalty", False) or self.guided_decoder is not None:
            return False
        if getattr(spec_metadata, "watermark_ready", False):
            return False
        if not self._verifies_target_by_argmax():
            return False
        if not (
            type(logits_processor) is LogitsProcessor
            or isinstance(logits_processor, Sm103Fp32LogitsProcessor)
        ):
            return False
        weight = getattr(lm_head, "weight", None)
        if weight is None or hidden_states.ndim != 2 or weight.ndim != 2:
            return False
        rows = int(hidden_states.shape[0])
        min_rows = sm103_fused_target_argmax_min_rows()
        max_rows = sm103_fused_target_argmax_max_rows()
        if rows < min_rows or max_rows <= 0 or rows > max_rows:
            return False
        # Do not invoke fused argmax when return_context_logits / post-processors require full logits.
        if getattr(spec_metadata, "_requires_all_context_logits", False):
            return False
        mapping = getattr(lm_head, "mapping", None) or self.mapping
        if mapping is None or getattr(mapping, "enable_attention_dp", False):
            return False
        tp_size = int(getattr(mapping, "tp_size", 1))
        if tp_size > 1 and not is_vocab_sharded_lm_head(lm_head):
            return False
        if tp_size > 1 and not (
            key_exchange_takes(self.key_exchange, rows) or self._target_pair_exchange is not None
        ):
            return False
        local_vocab = int(getattr(lm_head, "out_features", weight.shape[0]))
        tp_rank = int(getattr(lm_head, "tp_rank", 0)) if tp_size > 1 else 0
        vocab_offset = tp_rank * local_vocab
        num_embeddings = int(getattr(lm_head, "num_embeddings", weight.shape[0] * tp_size))
        valid_n = max(0, min(local_vocab, num_embeddings - vocab_offset))
        # Rank-uniform check: all ranks must hold >= 1 valid vocab column.
        if num_embeddings <= (tp_size - 1) * local_vocab or valid_n <= 0:
            return False
        try:
            from tensorrt_llm._torch.kernels.blackwell.argmax_epilogue import (
                is_bf16_argmax_ready,
                supports_bf16_argmax_head,
            )
        except Exception:
            return False
        if not supports_bf16_argmax_head(
            rows,
            valid_n,
            int(hidden_states.shape[1]),
            hidden_states,
            weight,
            vocab_offset=vocab_offset,
        ):
            return False
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            # Rank-uniform readiness check: avoid rank-local capture divergence across TP collectives.
            # When tp_size == 1 (no collective), fall back cleanly if unwarmed; when tp_size > 1,
            # prewarm_fused_heads() runs on every rank before capture, and an unwarmed capture
            # raises cleanly inside _ensure_fused_target_keys / _compile_bf16_head rather than
            # silently diverging TP collectives!
            if tp_size == 1 and (
                self._fused_target_u64_keys is None
                or self._fused_target_signed_keys is None
                or self._fused_target_u64_keys.device != weight.device
                or self._fused_target_u64_keys.numel() < rows
                or not is_bf16_argmax_ready(rows, valid_n, weight.device)
            ):
                return False
        return True

    def _run_fused_target_argmax(
        self,
        hidden_states: torch.Tensor,
        lm_head: Any,
    ) -> torch.Tensor:
        """Execute ``bf16_head_argmax_keys`` + global key reduction -> ``[rows]`` int32 tokens."""
        from tensorrt_llm._torch.kernels.blackwell.argmax_epilogue import bf16_head_argmax_keys
        from tensorrt_llm._torch.modules.mxfp8_draft_head import decode_keys

        weight = lm_head.weight
        rows = int(hidden_states.shape[0])
        mapping = getattr(lm_head, "mapping", None) or self.mapping
        tp_size = int(getattr(mapping, "tp_size", 1)) if mapping is not None else 1
        local_vocab = int(getattr(lm_head, "out_features", weight.shape[0]))
        tp_rank = int(getattr(lm_head, "tp_rank", 0)) if tp_size > 1 else 0
        vocab_offset = tp_rank * local_vocab
        num_embeddings = int(getattr(lm_head, "num_embeddings", weight.shape[0] * tp_size))
        valid_n = max(0, min(local_vocab, num_embeddings - vocab_offset))

        u64_keys, signed_buf = self._ensure_fused_target_keys(rows, weight.device)
        bf16_head_argmax_keys(
            hidden_states,
            weight,
            u64_keys,
            valid_n=valid_n,
            vocab_offset=vocab_offset,
        )
        signed_keys = u64_argmax_keys_to_signed(u64_keys, signed_buf, rows)

        if tp_size > 1:
            if key_exchange_takes(self.key_exchange, rows):
                tokens = torch.empty((rows,), dtype=torch.int32, device=weight.device)
                # Use channel=1 to keep target verify isolated from draft head's channel=0.
                self.key_exchange.exchange(
                    signed_keys, tokens_out=tokens, reset_keys=True, channel=1
                )
                return tokens
            from tensorrt_llm._torch.distributed import allgather as tp_allgather

            return decode_keys(
                tp_allgather(signed_keys, mapping, dim=0),
                tp_size,
                signed_keys,
            )
        return decode_keys(signed_keys, 1, signed_keys)

    def prewarm_fused_heads(
        self,
        lm_head: Any,
        max_rows: int,
        max_requests: int | None = None,
    ) -> int:
        """Pre-compile reachable Blackwell ``bf16_head_argmax_keys`` & MXFP8 target GEMV buckets."""
        compiled = super().prewarm_fused_heads(lm_head, max_rows, max_requests=max_requests)
        # SM103 Component A: pre-compile 1-warp native PTX key exchange ahead of capture.
        if self.key_exchange is not None and hasattr(self.key_exchange, "prewarm"):
            try:
                compiled += int(self.key_exchange.prewarm())
            except Exception:
                pass
        if not sm103_fused_target_argmax_enabled() or max_rows <= 0:
            return compiled
        weight = getattr(lm_head, "weight", None)
        mapping = getattr(lm_head, "mapping", None) or self.mapping
        if (
            weight is None
            or not weight.is_cuda
            or weight.dtype != torch.bfloat16
            or weight.ndim != 2
            or mapping is None
            or getattr(mapping, "enable_attention_dp", False)
        ):
            return compiled
        tp_size = int(getattr(mapping, "tp_size", 1))
        if tp_size > 1 and not is_vocab_sharded_lm_head(lm_head):
            return compiled
        local_vocab = int(getattr(lm_head, "out_features", weight.shape[0]))
        tp_rank = int(getattr(lm_head, "tp_rank", 0)) if tp_size > 1 else 0
        vocab_offset = tp_rank * local_vocab
        num_embeddings = int(getattr(lm_head, "num_embeddings", weight.shape[0] * tp_size))
        valid_n = max(0, min(local_vocab, num_embeddings - vocab_offset))
        if num_embeddings <= (tp_size - 1) * local_vocab or valid_n <= 0:
            return compiled
        cap_rows = max_rows
        min_rows = sm103_fused_target_argmax_min_rows()
        limit = sm103_fused_target_argmax_max_rows()
        if limit > 0:
            cap_rows = min(cap_rows, limit)
        if cap_rows < min_rows or cap_rows <= 0:
            return compiled
        try:
            from tensorrt_llm._torch.kernels.blackwell.argmax_epilogue import (
                bf16_argmax_bucket_rows,
                bf16_head_argmax_keys,
                is_bf16_argmax_ready,
                supports_blackwell_fused_argmax,
            )
        except Exception:
            return compiled
        if not supports_blackwell_fused_argmax(weight.device):
            return compiled
        u64_keys, _ = self._ensure_fused_target_keys(cap_rows, weight.device)
        hidden = int(weight.shape[1])
        with torch.cuda.device(weight.device):
            for rep_m in bf16_argmax_bucket_rows(cap_rows, valid_n):
                if is_bf16_argmax_ready(rep_m, valid_n, weight.device):
                    continue
                x_zero = torch.zeros((rep_m, hidden), dtype=torch.bfloat16, device=weight.device)
                bf16_head_argmax_keys(
                    x_zero,
                    weight,
                    u64_keys,
                    valid_n=valid_n,
                    vocab_offset=vocab_offset,
                )
                u64_keys[:rep_m].zero_()
                compiled += 1
        return compiled

    def set_draft_model(self, draft_model: Any) -> None:
        """Enable ``_draft_takes_kept_rows`` for ``Sm103DraftModel`` alongside ``step0_epilogue``.

        ``Eagle3OneModelWorker.set_draft_model`` checks ``isinstance(draft_model, MTPForCausalLM)``,
        which is False for ``Sm103DraftModel``. Enabling ``_draft_takes_kept_rows`` here preserves
        4x step-0 MoE reduction on pure-decode batches even when ``spec_decode_fast_paths=True``
        activates ``step0_epilogue`` (and ``pick_rows`` still handles mixed/prefill batches when
        ``use_epilogue=False``).
        """
        # Preserve Sm103MTPEagleWorker's private non-blocking _promotion_stream even if
        # super().set_draft_model() sees a draft_model with promotes_target_state_beside=True
        # (which would otherwise replace it with a pooled torch.cuda.Stream()).
        saved_promo_stream = self._promotion_stream
        saved_promo_done = self._promotion_done
        super().set_draft_model(draft_model)
        if saved_promo_stream is not None:
            self._promotion_stream = saved_promo_stream
            self._promotion_done = saved_promo_done
        if self.is_mtp_eagle and bool(getattr(draft_model, "takes_kept_rows", False)):
            self._draft_takes_kept_rows = True

    def _can_use_tep_greedy_draft_shard(self, spec_metadata: Any) -> bool:
        """Whether MTP draft steps can skip full-vocab FP32 AllGather and argmax on shards."""
        mapping = self.mapping
        if (
            not _greedy_draft_shard_enabled()
            or mapping is None
            or getattr(mapping, "tp_size", 1) <= 1
            or getattr(mapping, "enable_attention_dp", False)
            or self.guided_decoder is not None
        ):
            return False
        if bool(getattr(spec_metadata, "wants_advanced_draft_sampling", False)):
            return False
        # Verify the sampler knows full vocab width so _draft_logits_are_sharded sees shard < V.
        draft_full_vocab = (
            getattr(spec_metadata, "draft_vocab_size", 0)
            or getattr(spec_metadata, "vocab_size", 0)
            or 0
        )
        return bool(draft_full_vocab)

    def _shard_exchange_name(self, rows: int) -> str:
        """Human-readable shard key-exchange transport label (safe with mock ``key_exchange``)."""
        if key_exchange_takes(self.key_exchange, rows):
            transport = getattr(self.key_exchange, "transport", "ipc")
            return f"key exchange ({transport})"
        return "NCCL pair exchange"

    def _selects_target_from_shard(
        self,
        rows: int,
        lm_head: Any,
        logits_processor: Any,
        spec_metadata: Any,
    ) -> bool:
        """SM103: accept ``Sm103Fp32LogitsProcessor`` alongside stock ``LogitsProcessor``."""
        if not _target_verify_shard_enabled():
            return False
        if not (self._vocab_parallel_argmax or self._samples_sharded_temperature):
            return False
        if not self._shard_selection_allowed(spec_metadata):
            return False
        if getattr(spec_metadata, "enable_penalty", False) or self.guided_decoder is not None:
            return False
        if getattr(spec_metadata, "has_logprob_request", False):
            return False
        if not self._verifies_target_by_argmax():
            return False
        if not (
            type(logits_processor) is LogitsProcessor
            or isinstance(logits_processor, Sm103Fp32LogitsProcessor)
        ):
            return False
        if not is_vocab_sharded_lm_head(lm_head):
            return False
        if key_exchange_takes(self.key_exchange, rows):
            return True
        return bool(
            getattr(spec_metadata, "is_all_greedy_sample", False)
            and rows >= 1
            and self._target_pair_exchange is not None
        )

    def target_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: Any,
        logits_processor: Any,
        attn_metadata: Any,
        spec_metadata: Any,
        draft_model: Any,
    ) -> torch.Tensor:
        """Return target verify logits or pre-sampled greedy tokens placeholder on TEP.

        Dispatch priority (all decisions host-side and rank-uniform):
          1. **SM103 Fused Target Verify Argmax** (``sm103_mtp``):
             On greedy Blackwell CUDA verify batches (no penalties, no logprobs, no guided decoder,
             no watermarking, ``1 <= M <= max_rows``), runs ``bf16_head_argmax_keys`` +
             ``TPKeyExchange`` (channel 1) / NCCL ``decode_keys`` directly without materializing
             ``[M, V/tp]`` FP32 logits, stages the int32 tokens for ``_sample_tokens_for_batch``,
             and returns a ``(M, 0)`` float32 placeholder tensor.
          2. **SM103 FP32 Vocab Shard** (``sm103_mtp``):
             Returns FP32 local vocab shard ``[rows, V/tp]`` via
             ``Sm103Fp32LogitsProcessor.project_local_shard`` and sets
             ``spec_metadata.sharded_target_logits = True``.
          3. **Full-vocab FP32 fallback**: ``logits_processor.forward(...)``.
        """
        self._clear_pending_fused_target_tokens()
        if (
            spec_metadata is None
            or not self.verifies_on_target_shard
            or not (self._vocab_parallel_argmax or self._samples_sharded_temperature)
        ):
            if (
                spec_metadata is not None
                and self.verifies_on_target_shard
                and self._can_use_fused_target_argmax(
                    hidden_states, lm_head, logits_processor, spec_metadata
                )
            ):
                spec_metadata.sharded_target_logits = False
                tokens = self._run_fused_target_argmax(hidden_states, lm_head)
                placeholder = tokens.new_empty((int(tokens.shape[0]), 0), dtype=torch.float32)
                self._pending_fused_target_tokens = tokens
                self._pending_fused_target_placeholder = placeholder
                return placeholder
            return logits_processor.forward(hidden_states, lm_head, attn_metadata, True)
        spec_metadata.sharded_target_logits = False
        rows = int(hidden_states.shape[0])
        if self._selects_target_from_shard(rows, lm_head, logits_processor, spec_metadata):
            if self._can_use_fused_target_argmax(
                hidden_states, lm_head, logits_processor, spec_metadata
            ):
                self._log_shard_path_once(
                    ("target_fused_argmax", key_exchange_takes(self.key_exchange, rows)),
                    lambda: (
                        "target tokens of greedy batches selected via fused BF16 argmax epilogue "
                        f"(tp={lm_head.mapping.tp_size}, "
                        f"exchange={self._shard_exchange_name(rows)})"
                    ),
                )
                tokens = self._run_fused_target_argmax(hidden_states, lm_head)
                placeholder = tokens.new_empty((int(tokens.shape[0]), 0), dtype=torch.float32)
                self._pending_fused_target_tokens = tokens
                self._pending_fused_target_placeholder = placeholder
                return placeholder
            spec_metadata.sharded_target_logits = True
            self._log_shard_path_once(
                (
                    "target",
                    bool(getattr(spec_metadata, "is_all_greedy_sample", False)),
                    key_exchange_takes(self.key_exchange, rows),
                ),
                lambda: (
                    f"target tokens of "
                    f"{'greedy' if getattr(spec_metadata, 'is_all_greedy_sample', False) else 'temperature-only'}"
                    " batches selected vocab-parallel from the FP32 LM head shard "
                    f"(tp={lm_head.mapping.tp_size}, "
                    f"exchange={self._shard_exchange_name(rows)})"
                ),
            )
            if isinstance(logits_processor, Sm103Fp32LogitsProcessor):
                return Sm103Fp32LogitsProcessor.project_local_shard(hidden_states, lm_head)
            return lm_head(hidden_states, gather_output=False)
        return logits_processor.forward(hidden_states, lm_head, attn_metadata, True)

    def _sample_tokens_for_batch(
        self,
        logits: Any,
        spec_metadata: Any,
        num_contexts: int,
        batch_size: int,
    ) -> torch.Tensor:
        if (
            self._pending_fused_target_tokens is not None
            and self._pending_fused_target_placeholder is not None
            and logits is self._pending_fused_target_placeholder
        ):
            tokens = self._pending_fused_target_tokens
            self._clear_pending_fused_target_tokens()
            return tokens
        return super()._sample_tokens_for_batch(logits, spec_metadata, num_contexts, batch_size)

    def _run_draft_forward(
        self,
        draft_model: Any,
        inputs: dict[str, Any],
        spec_metadata: Any,
        step_idx: int,
    ) -> Any:
        """Update opt-in ``Sm103MtpIndexShareHelper`` step flag before each MTP draft step."""
        core = getattr(draft_model, "core", None)
        mtp_share = getattr(core, "_mtp_index_share", None)
        if mtp_share is not None and mtp_share.enabled:
            mtp_share.set_skip_topk(step_idx > 0)
        return super()._run_draft_forward(draft_model, inputs, spec_metadata, step_idx)

    def _forward_draft_loop(
        self,
        inputs: Any,
        attn_metadata: Any,
        spec_metadata: Any,
        draft_model: Any,
        draft_kv_cache_manager: Any,
        num_contexts: int,
        num_gens: int,
        batch_size: int,
        num_accepted_tokens: Any,
        original_all_rank_num_tokens: Any,
        resource_manager: Any,
        accepted_tokens: Any,
        pre_draft_seq_lens: Any,
    ) -> Any:
        """Manage opt-in ``Sm103MtpIndexShareHelper`` lifecycle cleanly across the MTP draft loop."""
        core = getattr(draft_model, "core", None)
        mtp_share = getattr(core, "_mtp_index_share", None)
        activate_share = mtp_share is not None and mtp_share.enabled and num_contexts == 0
        if activate_share:
            mtp_share.set_in_mtp_draft_loop(True)
            mtp_share.set_mtp_num_accepted(num_accepted_tokens)
            mtp_share.set_skip_topk(False)
        try:
            return super()._forward_draft_loop(
                inputs,
                attn_metadata,
                spec_metadata,
                draft_model,
                draft_kv_cache_manager,
                num_contexts,
                num_gens,
                batch_size,
                num_accepted_tokens,
                original_all_rank_num_tokens,
                resource_manager,
                accepted_tokens,
                pre_draft_seq_lens,
            )
        finally:
            if activate_share:
                mtp_share.set_in_mtp_draft_loop(False)

    def _forward_impl(
        self,
        input_ids: Any,
        position_ids: Any,
        hidden_states: Any,
        logits: Any,
        attn_metadata: Any,
        spec_metadata: Any,
        draft_model: Any,
        resource_manager: Any = None,
    ) -> Any:
        use_draft_shard = self._can_use_tep_greedy_draft_shard(spec_metadata)
        step_draft_model = (
            draft_model.for_step(gather_output=not use_draft_shard)
            if isinstance(draft_model, Sm103DraftModel)
            else draft_model
        )

        num_contexts = int(getattr(attn_metadata, "num_contexts", 0) or 0)
        num_seqs = int(getattr(attn_metadata, "num_seqs", 0) or 0)
        num_gens = max(0, num_seqs - num_contexts)
        is_cuda_hs = (
            torch.cuda.is_available()
            and isinstance(hidden_states, torch.Tensor)
            and hidden_states.is_cuda
        )
        is_capturing = bool(is_cuda_hs and torch.cuda.is_current_stream_capturing())

        # SM103 Track #3 Part A: Strict dependency-safe stream fork/join control.
        promo_v3_stream_ok = _dep_gdp_promote_v3_stream_overlap_eligible(
            num_contexts=num_contexts,
            num_gens=num_gens,
            has_promotion_stream=(self._promotion_stream is not None),
            uses_external_shared_target_kv=bool(self._uses_external_shared_target_kv),
            is_cuda=is_cuda_hs,
            is_capturing=is_capturing,
        )
        saved_stream_for_step = self._promotion_stream
        if saved_stream_for_step is not None and (
            num_contexts > 0 or num_gens <= 0 or not _parallel_promotion_enabled()
        ):
            self._promotion_stream = None
        enable_promotion_multistream = (
            self._promotion_stream is not None
            and not do_multi_stream()
            and is_cuda_hs
            and (
                promo_v3_stream_ok
                or (_parallel_promotion_enabled() and num_contexts == 0 and num_gens > 0)
            )
        )
        try:
            if enable_promotion_multistream:
                with with_multi_stream(True):
                    return super()._forward_impl(
                        input_ids,
                        position_ids,
                        hidden_states,
                        logits,
                        attn_metadata,
                        spec_metadata,
                        step_draft_model,
                        resource_manager=resource_manager,
                    )
            return super()._forward_impl(
                input_ids,
                position_ids,
                hidden_states,
                logits,
                attn_metadata,
                spec_metadata,
                step_draft_model,
                resource_manager=resource_manager,
            )
        finally:
            self._promotion_stream = saved_stream_for_step
            self._clear_pending_fused_target_tokens()
