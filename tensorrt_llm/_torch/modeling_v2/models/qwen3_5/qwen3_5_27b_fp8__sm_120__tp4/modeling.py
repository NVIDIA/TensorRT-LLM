# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: Qwen3.5/3.6-27B-FP8 / sm_120 / tp4.

A dense Qwen3.5 Gated-DeltaNet hybrid (64 layers, every fourth a gated full-attention layer,
the rest Gated-DeltaNet, each followed by a SwiGLU MLP) over four tensor-parallel ranks. Per rank:
6 of 24 query heads and 1 of 4 KV heads, 4 of 16 key and 12 of 48 value heads of the linear
attention, 4352 of 17408 MLP columns, and a vocab shard of the LM head. Projections are FP8
block-scaled (`ops/gemm/fp8_block_scale_mm`); the paged KV cache is bf16 and the recurrent state
fp32, on the V2 hybrid cache manager (`cache_manager.py`).

Each layer ends in a row-parallel projection (attention `o_proj`, Gated-DeltaNet `out_proj`, MLP
`down`) whose partial sums are all-reduced across the TP group, then fused with the residual add
and the next RMSNorm (`gemma_add_rmsnorm`, applied as `1 + w` in fp32).

The weights are loaded per rank by `weights.py`. The options (`options.py`) are on by default, except
`ba_kernel` and `reduced_draft_head`.
"""

from __future__ import annotations

import copy
import functools

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata, RopeParams
from tensorrt_llm._torch.distributed.ops import allgather
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import disable_v2_by_default
from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._utils import mpi_barrier, mpi_broadcast
from tensorrt_llm.logger import logger

from . import weights as _weights
from .cache_manager import Qwen3527BSm120Tp4CacheManager
from .drafter.config import DrafterDims
from .drafter.model import Qwen3DFlashDrafter
from .drafter.worker import Qwen3DFlashWorker
from .mtp import (
    MtpEmbedTokens,
    MtpHostServices,
    Qwen3527BMtpLayer,
    build_attention_step,
    install_reduced_draft_head,
)
from .ops.activation.fused_sigmoid_mul_inplace import fused_sigmoid_mul_inplace
from .ops.activation.silu_mul import silu_mul
from .ops.attention.attention_bf16 import AttentionBatch, attention_bf16, make_spec_decode_params
from .ops.attention.qkv_gemma_rmsnorm_rope_gate import qkv_gemma_rmsnorm_rope_gate
from .ops.comm.host_mailbox_allreduce import host_mailbox_allreduce
from .ops.comm.tp_allreduce import NONE as _AR_NONE
from .ops.comm.tp_allreduce import allreduce_group_args, tp_allreduce
from .ops.gemm.fp8_block_scale_mm import fp8_block_scale_mm
from .ops.gemm.sm120_inproj_ba import sm120_inproj_ba
from .ops.norm.gemma_add_rmsnorm import gemma_add_rmsnorm
from .ops.norm.rms_norm_gated import rms_norm_gated
from .ops.ssm._fla.index import seed_chunk_plan
from .ops.ssm.cached_replay import cached_replay
from .ops.ssm.causal_conv1d_fwd import causal_conv1d_fwd
from .ops.ssm.causal_conv1d_update import causal_conv1d_update
from .ops.ssm.causal_conv1d_verify import causal_conv1d_verify
from .ops.ssm.gdn_decode import gdn_decode
from .ops.ssm.gdn_post_conv import gdn_post_conv
from .ops.ssm.gdn_prefill import gdn_prefill
from .ops.ssm.gdn_prefill_flashinfer import (
    gdn_prefill_flashinfer,
    make_state_workspace,
    state_workspace_capacity,
)
from .options import Sm120Tp4Options, options_of, resolve_options
from .runtime_options import Sm120Tp4Runtime, build_runtime, use_flashinfer_gdn_prefill

_TEXT_ONLY = (
    "the qwen3_5 modeling_v2 target serves text only; image and video requests need "
    "modeling_v2='off'"
)

_RUNTIME_HOOKS = RuntimeHooks(kv_cache_manager_cls=Qwen3527BSm120Tp4CacheManager)

#: Recurrent-state slot id the conv kernels skip.
_PAD_SLOT_ID = -1


def _carries_media(data) -> bool:
    """A request's multimodal data holds pixels or encoder embeddings, not only the mRoPE
    bookkeeping a text request of a vision-language checkpoint can carry."""
    data = data or {}
    return (
        data.get("image", {}).get("pixel_values") is not None
        or data.get("video", {}).get("pixel_values_videos") is not None
        or data.get("multimodal_embedding") is not None
    )


def _rope_params(cfg) -> RopeParams:
    """The rope constants the built-in Qwen3.5 attention builds: `RopeParams.from_config`
    on the text config with its scaling marked mRoPE (as the composite model does)."""
    text = copy.deepcopy(cfg)
    scaling = dict(getattr(text, "rope_scaling", None) or getattr(text, "rope_parameters", {}))
    scaling["type"] = "mrope"
    text.rope_scaling = scaling
    return RopeParams.from_config(text)


class _EngineReader:
    """`weights.Reader` over the engine's checkpoint mapping (lazy safetensors slices or
    tensors, keyed by the checkpoint's own names)."""

    def __init__(self, weights) -> None:
        self._w = weights

    def keys(self):
        return self._w.keys()

    def read(self, key, rows=None, cols=None):
        entry = self._w[key]
        if hasattr(entry, "get_shape"):  # lazy safetensors slice
            shape = entry.get_shape()
            if not shape:
                return entry[...]
            if rows is None and cols is None:
                return entry[:]
            if len(shape) == 1:
                return entry[rows]
            if len(shape) == 2:
                return entry[
                    rows if rows is not None else slice(None),
                    cols if cols is not None else slice(None),
                ]
            return entry[rows]
        t = entry
        if rows is not None:
            t = t[rows]
        if cols is not None:
            t = t[:, cols]
        return t.clone() if (rows is not None or cols is not None) else t


class _Step:
    """One step's host-side state, built by `Qwen3527BTp4ModelingV2.prepare`."""

    __slots__ = (
        "rows",
        "num_contexts",
        "num_ctx_tokens",
        "num_gen_seqs",
        "gen_rows_per_seq",
        "batch",
        "si_p",
        "si_d",
        "hi_p",
        "all_initial",
        "qsl_p",
        "qsl_long_p",
        "verify",
        "replay_meta",
        "replay_idx",
        "prefill_kwargs",
    )


class Qwen3527BTp4ModelingV2(DecoderModel):
    """The decoder core (embedding, 64 layers, final norm; the LM head is the shell's)."""

    def __init__(self, model_config: ModelConfig):
        super().__init__(model_config)
        cfg = model_config.pretrained_config
        assert torch.cuda.get_device_capability() == (12, 0), "target certified on sm_120"
        mapping = model_config.mapping
        assert mapping.tp_size == 4 and mapping.pp_size == 1 and mapping.cp_size == 1, "tp4 target"
        assert not mapping.enable_attention_dp, "tp4 target"
        assert model_config.torch_dtype == torch.bfloat16, model_config.torch_dtype
        assert not cfg.tie_word_embeddings, "untied lm_head"
        assert not cfg.attention_bias, "no q/k/v/o bias"
        assert cfg.hidden_act == "silu", "SwiGLU over a silu gate"
        assert getattr(cfg, "attn_output_gate", True), "the gated-attention assembly"

        self.mapping = mapping
        self.hidden = cfg.hidden_size
        self.vocab = cfg.vocab_size
        self.eps = cfg.rms_norm_eps
        self.spec_config = getattr(model_config, "spec_config", None)
        self.dims = _weights.Qwen35Dims.from_config(cfg, mapping.tp_size)
        # A default option that cannot run here is turned off with one warning; an explicit one was
        # already refused by the claim.
        self.options: Sm120Tp4Options = self._resolve_options(options_of(cfg))
        # The fused projection has no separate b/a or FP8 q/k/v/z weight, which these two options need.
        self._fuse_projections = self.options.fuse_projections
        d = self.dims
        self.num_layers = d.num_layers
        self.is_attn = list(d.is_attn)
        self.attn_layers = [i for i, a in enumerate(self.is_attn) if a]
        self.gdn_layers = [i for i, a in enumerate(self.is_attn) if not a]
        self.heads_q = d.q_heads // d.tp
        self.heads_kv = d.kv_heads // d.tp
        self.head_dim = d.head_dim
        self.q_width = self.heads_q * self.head_dim
        self.num_k_heads = d.lin_k_heads // d.tp
        self.num_v_heads = d.vheads
        self.head_k_dim = d.lin_k_dim
        self.head_v_dim = d.lin_v_dim
        assert self.head_k_dim == self.head_v_dim == 128, "the GDN kernels' head width"
        self.key_dim = d.lk
        self.value_dim = d.lv
        self.conv_dim = d.conv_rows
        assert d.conv_kernel == 4, "the conv kernels' width"

        rope = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None)
        assert isinstance(rope, dict) and rope.get("mrope_interleaved", False), rope
        self.mrope_section = tuple(rope["mrope_section"])
        partial = float(
            rope.get("partial_rotary_factor", getattr(cfg, "partial_rotary_factor", 1.0))
        )
        self.rotary_dim = int(self.head_dim * partial)
        assert sum(self.mrope_section) * 2 == self.rotary_dim, (self.mrope_section, self.rotary_dim)
        self._rope_params = _rope_params(cfg)

        # Placeholder so `parameters()` is non-empty; the weights live in `self.w`.
        self._anchor = nn.Parameter(torch.zeros(1), requires_grad=False)
        self.w: dict[str, torch.Tensor] = {}
        self.runtime: Sm120Tp4Runtime | None = None
        self._cos_sin: torch.Tensor | None = None
        self._ar_args: dict | None = None
        self._allreduce_sum = self._nccl_sum
        self._bound = None
        self._binds = 0
        self._step: _Step | None = None
        self._spec_params = None
        self._in_proj_cols: tuple[int, int, int] | None = None
        spec = self.spec_config
        self.draft_len = 0
        if spec is not None:
            assert spec.spec_dec_mode.is_mtp_eagle_one_model() or spec.spec_dec_mode.is_dflash(), (
                spec.spec_dec_mode
            )
            self.draft_len = int(spec.max_draft_len)
            assert 1 <= self.draft_len <= 7, self.draft_len
        # The drafter (`MTPForCausalLM`) reads these from its target.
        self.aux_stream_dict: dict = {}
        self.embed_tokens = MtpEmbedTokens(
            lambda: self.w.get("embed_tokens.weight"),
            self.mapping.tp_rank * d.vocab_r,
            self._allreduce,
        )
        self._layer_caches: dict | None = None
        self._arange: torch.Tensor | None = None
        # The GDN context-row sequence; `finalize_load` fixes it (FlashInfer or Triton) before the first step.
        self._gdn_context = self._context_triton
        self._gdn_prefill_flashinfer = False
        self._gdn_state_workspace: tuple[torch.Tensor, torch.Tensor] | None = None

    def _resolve_options(self, options: Sm120Tp4Options | None) -> Sm120Tp4Options:
        sm_count = (
            torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
            if torch.cuda.is_available()
            else None
        )
        resolved, messages = resolve_options(options, dims=self.dims, sm_count=sm_count)
        if self.mapping.tp_rank == 0:
            for message in messages:
                logger.warning(
                    f"qwen3_5 fp8 sm120 tp4 default option {message}; using the unoptimized path"
                )
        return resolved

    @property
    def mtp_layer_cls(self):
        return Qwen3527BMtpLayer

    # ------------------------------------------------------------- loading ---

    def load_weights(self, weights) -> None:
        include_mtp = (
            self.spec_config is not None and self.spec_config.spec_dec_mode.is_mtp_eagle_one_model()
        )
        reader = _EngineReader(weights)
        device = torch.device("cuda", torch.cuda.current_device())
        self.w = _weights.load_rank_weights(
            reader,
            self.dims,
            self.mapping.tp_rank,
            self.options,
            device,
            include_mtp=include_mtp,
        )

    def attach_drafter(self, draft_model, spec_worker) -> None:
        """Hand the drafter layer its services (once, after `finalize_load`)."""
        services = MtpHostServices(
            weights=self.w,
            eps=self.eps,
            tp_size=self.mapping.tp_size,
            tp_rank=self.mapping.tp_rank,
            heads_q=self.heads_q,
            heads_kv=self.heads_kv,
            head_dim=self.head_dim,
            rotary_dim=self.rotary_dim,
            mrope_section=self.mrope_section,
            cos_sin=self._cos_sin,
            fp8=self._fp8,
            allreduce=self._allreduce,
            attention_step=lambda md: build_attention_step(md, self._spec_params),
            pool_row=lambda md: md.kv_cache_manager.layer_offsets[self.num_layers],
        )
        for layer in draft_model.mtp_layers:
            layer.attach(services)
        install_reduced_draft_head(spec_worker, self.runtime.draft_head)

    def _fuse_in_proj(self) -> None:
        """One ``[qkvz | b | pad | a | pad]`` bf16 weight per Gated-DeltaNet layer for its two input projections.

        The ``b`` and ``a`` gate rows start at 32-byte-aligned columns of the projection, so the GDN kernels read
        them in place. The separate ``in_proj_qkvz`` / ``in_proj_ba`` tensors are dropped: ``in_proj_qkvz`` is not
        kept as a view, as nothing reads it separately.
        """
        align = 16  # columns per 32 bytes of bf16
        up = lambda n: -(-n // align) * align  # noqa: E731
        n_gate = self.num_v_heads
        for i in self.gdn_layers:
            p = f"layers.{i}.linear_attn"
            wq, wba = self.w.pop(f"{p}.in_proj_qkvz.weight"), self.w.pop(f"{p}.in_proj_ba.weight")
            rows = wq.shape[0]
            b_col = up(rows)
            a_col = b_col + up(n_gate)
            fused = torch.zeros(a_col + up(n_gate), wq.shape[1], dtype=wq.dtype, device=wq.device)
            fused[:rows] = wq
            fused[b_col : b_col + n_gate] = wba[:n_gate]
            fused[a_col : a_col + n_gate] = wba[n_gate:]
            self.w[f"{p}.in_proj.weight"] = fused
            del wq, wba
        self._in_proj_cols = (self.conv_dim + self.value_dim, b_col, a_col)

    def finalize_load(self, *, broadcast=None, barrier=None, all_gather=None) -> None:
        """Collective, once, after the weights are loaded and before CUDA-graph capture."""
        if self._fuse_projections:
            self._fuse_in_proj()
        device = self.w["embed_tokens.weight"].device
        self._cos_sin = (
            self._rope_params.create_rope_const_params(interleave=False)[1]
            .reshape(self._rope_params.max_positions, 2, -1)
            .to(device)
        )
        self._ar_args = allreduce_group_args(self.mapping)
        self._gdn_prefill_flashinfer = use_flashinfer_gdn_prefill()
        self._gdn_context = (
            self._context_flashinfer if self._gdn_prefill_flashinfer else self._context_triton
        )
        if self.mapping.tp_rank == 0:
            backend = "FlashInfer" if self._gdn_prefill_flashinfer else "Triton"
            logger.info(f"qwen3_5 fp8 sm120 tp4: GDN prefill backend: {backend}")
        self.runtime = build_runtime(
            self.options,
            mapping=self.mapping,
            hidden_size=self.hidden,
            vocab_size=self.vocab,
            device=device,
            lm_head_weight=self.w["lm_head.weight"],
            speculative=self.spec_config is not None,
            broadcast=broadcast,
            barrier=barrier,
            all_gather=all_gather,
            allreduce_fallback=self._nccl_sum,
            enable_attention_dp=bool(getattr(self.model_config, "enable_attention_dp", False)),
        )
        mailbox = self.runtime.host_allreduce
        self._allreduce_sum = (
            self._nccl_sum
            if mailbox is None
            else functools.partial(host_mailbox_allreduce, mailbox=mailbox)
        )

    def release_runtime(self) -> None:
        """Release what `finalize_load` registered (the host mailbox's pinned mapping). Idempotent; call it when
        a load fails after `finalize_load` and once the GPU work that uses the runtime has finished."""
        runtime, self.runtime = getattr(self, "runtime", None), None
        if runtime is not None:
            runtime.close()

    # ------------------------------------------------------------- binding ---

    def _bind_cache_manager(self, md) -> None:
        """Take the pool views of one KV cache manager (capacity estimation builds a
        throwaway manager and then the real one on the same module)."""
        cm = md.kv_cache_manager
        assert cm is not None, "a paged KV cache is required"
        assert not (self._binds and torch.cuda.is_current_stream_capturing()), (
            "the KV cache manager changed during CUDA graph capture"
        )
        self._binds += 1
        mm = md.mamba_metadata
        assert mm is not None and mm is not False, (
            "attn_metadata.mamba_metadata is absent: no recurrent-state pool was allocated"
        )
        assert getattr(cm, "inforward_snapshot_rows", 0) == 0, (
            f"{type(cm).__name__} plans in-forward recurrent-state snapshots, which this "
            "target does not implement"
        )
        pool_idx = {i: cm.layer_offsets[i] for i in self.attn_layers}
        conv = {i: cm.get_conv_states(i) for i in self.gdn_layers}
        ssm = {i: cm.get_ssm_states(i) for i in self.gdn_layers}
        g0 = self.gdn_layers[0]
        assert ssm[g0].dtype == torch.float32 and tuple(ssm[g0].shape[1:]) == (
            self.num_v_heads,
            self.head_v_dim,
            self.head_k_dim,
        ), (ssm[g0].dtype, tuple(ssm[g0].shape))
        assert conv[g0].dtype == torch.bfloat16 and tuple(conv[g0].shape[1:]) == (
            self.conv_dim,
            3,
        ), (conv[g0].dtype, tuple(conv[g0].shape))
        assert md.effective_beam_width == 1 and md.cache_indirection is None
        self._bound = (cm, pool_idx, conv, ssm)
        if self._gdn_prefill_flashinfer:
            # Built at the first bind (warmup) and kept; a later manager of the same state shape reuses it.
            state_shape = tuple(ssm[g0].shape[1:])
            capacity = state_workspace_capacity(
                state_shape, md.max_num_sequences or md.max_num_requests, md.max_num_tokens
            )
            ws = self._gdn_state_workspace
            if ws is None or ws[0].shape[1:] != state_shape or ws[0].shape[0] < capacity:
                self._gdn_state_workspace = make_state_workspace(
                    state_shape, ssm[g0].device, capacity
                )
        if self.draft_len:
            assert cm.is_speculative(), "the KV cache manager holds no speculative-decoding state"
            self._layer_caches = {i: cm.mamba_layer_cache(i) for i in self.gdn_layers}
            lc = self._layer_caches[g0]
            assert lc.intermediate_conv_window is not None and lc.old_x is not None, (
                "the cache manager built no replay history for the Gated-DeltaNet layers"
            )
            self._spec_params = make_spec_decode_params(md.max_num_requests, self.draft_len)
            self._arange = torch.arange(
                md.max_num_requests, dtype=torch.int32, device=conv[g0].device
            )

    # ------------------------------------------------------------- prepare ---

    def prepare(self, md) -> None:
        """Bind the cache manager and build the step's host-side state."""
        assert self.w, "load_weights must run before forward"
        if self._bound is None or md.kv_cache_manager is not self._bound[0]:
            self._bind_cache_manager(md)
        mm = md.mamba_metadata
        st = _Step()
        st.rows = md.num_tokens
        st.num_contexts = md.num_contexts
        st.num_ctx_tokens = md.num_ctx_tokens
        batch = md.num_seqs
        st.num_gen_seqs = batch - md.num_contexts
        st.gen_rows_per_seq = (st.rows - st.num_ctx_tokens) // max(st.num_gen_seqs, 1)
        si_all = mm.state_indices[:batch]
        P = md.num_contexts
        st.si_p, st.si_d = torch.split(si_all, [P, st.num_gen_seqs], 0)
        st.hi_p = mm.has_initial_states[:P]
        st.all_initial = P == 0 or bool(mm.has_initial_states_cpu[:P].all())
        st.qsl_p = mm.query_start_loc[: P + 1] if P else None
        st.qsl_long_p = mm.query_start_loc_long[: P + 1] if P else None
        st.prefill_kwargs = {}
        if P and self._gdn_prefill_flashinfer:
            ws = self._gdn_state_workspace
            st.prefill_kwargs["state_workspace"] = ws
            if P > ws[0].shape[0]:
                # More context sequences than the workspace holds: the op runs them in groups from host offsets.
                cu_cpu = torch.zeros(P + 1, dtype=torch.int64)
                cu_cpu[1:] = torch.cumsum(md.seq_lens[:P], dim=0)
                st.prefill_kwargs["cu_seqlens_cpu"] = cu_cpu
        elif P:
            # The Triton chunked scan plans its chunks from the sequence lengths. Hand it the scheduler's host
            # lengths now: left to itself it reads cu_seqlens back from the device (two blocking copies per step).
            seed_chunk_plan(st.qsl_long_p, md.seq_lens[:P].tolist())
        st.batch = AttentionBatch(
            kv_lens=md.kv_lens_cuda_runtime,
            host_kv_lens=md.kv_lens_runtime,
            host_total_kv_lens=md.host_total_kv_lens,
            context_lengths=md.prompt_lens_cuda_runtime,
            host_context_lengths=md.prompt_lens_cpu_runtime,
            request_types=md.host_request_types,
            block_offsets=md.kv_cache_block_offsets,
            pool_pointers=md.host_kv_cache_pool_pointers,
            pool_mapping=md.host_kv_cache_pool_mapping,
            workspace=md.effective_workspace,
            max_num_requests=md.max_num_requests,
            max_seq_len=md.max_seq_len,
            tokens_per_block=md.tokens_per_block,
            spec=self._spec_params,
        )
        st.verify = st.num_gen_seqs > 0 and st.gen_rows_per_seq > 1
        st.replay_meta = None
        st.replay_idx = None
        if st.verify:
            assert self.draft_len and st.gen_rows_per_seq == self.draft_len + 1, (
                st.gen_rows_per_seq,
                self.draft_len,
            )
            st.replay_meta = self._bound[0].get_replay_state_update_metadata()
            assert st.replay_meta is not None, "the cache manager keeps no replay history"
            assert st.replay_meta.replay_step_width == st.gen_rows_per_seq
            assert not self._bound[0].gdn_replay_partitioned(st.num_gen_seqs), (
                "large-batch partitioned replay is not implemented by this target"
            )
            ridx = getattr(mm, "replay_state_indices", mm.state_indices)
            st.replay_idx = ridx[P : P + st.num_gen_seqs]
        self._step = st

    # ---------------------------------------------------------- projections ---

    def _fp8(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return fp8_block_scale_mm(x, self.w[f"{name}.weight"], self.w[f"{name}.weight_scale"])

    def _allreduce(self, x: torch.Tensor) -> torch.Tensor:
        # The sum is fixed at load: the NCCL op, or the host mailbox op (which runs the NCCL sum itself
        # above its row limit).
        return self._allreduce_sum(x)

    def _nccl_sum(self, x: torch.Tensor) -> torch.Tensor:
        return tp_allreduce(
            x,
            None,
            None,
            None,
            None,
            op=_AR_NONE,
            eps=self.eps,
            trigger_completion_at_end=False,
            **self._ar_args,
        )

    # ------------------------------------------------------------- layers ---

    def _attention(self, i: int, x, positions, st: _Step):
        w = self.w
        p = f"layers.{i}.self_attn"
        qkv = self._fp8(x, f"{p}.qkv_proj")
        qkv, gate = qkv_gemma_rmsnorm_rope_gate(
            qkv,
            w[f"{p}.q_norm.weight"],
            w[f"{p}.k_norm.weight"],
            self._cos_sin,
            positions,
            self.eps,
            self.heads_q,
            self.heads_kv,
            self.head_dim,
            self.rotary_dim,
            self.mrope_section,
        )
        rows = x.shape[0]
        attn_out = torch.empty([rows, self.q_width], dtype=x.dtype, device=x.device)
        attention_bf16(
            qkv,
            attn_out,
            st.batch,
            layer_idx=self._bound[1][i],
            num_contexts=st.num_contexts,
            num_ctx_tokens=st.num_ctx_tokens,
            predicted_tokens_per_seq=max(st.gen_rows_per_seq, 1),
            num_heads=self.heads_q,
            num_kv_heads=self.heads_kv,
            head_size=self.head_dim,
        )
        fused_sigmoid_mul_inplace(attn_out, gate)
        return self._fp8(attn_out, f"{p}.o_proj")

    def _in_proj(self, x, i: int):
        """The Gated-DeltaNet input projections of layer ``i``: ``(mixed, z, b, a)`` of ``x``.

        Fused (the default): one GEMM, with ``b`` and ``a`` read in place. Unfused (``keep_fp8_qkvz`` or
        ``ba_kernel``): the q/k/v/z projection (FP8 or bf16) and the b/a projection (with ``ba_kernel`` the op runs its
        split-K kernel up to its row cutoff and a bf16 GEMM above it, otherwise a bf16 GEMM).
        """
        p = f"layers.{i}.linear_attn"
        rows = x.shape[0]
        if self._fuse_projections:
            proj = F.linear(x, self.w[f"{p}.in_proj.weight"])
            qkvz_cols, b_col, a_col = self._in_proj_cols
            z = proj[:, self.conv_dim : qkvz_cols]
            b = proj[:, b_col : b_col + self.num_v_heads]
            a = proj[:, a_col : a_col + self.num_v_heads]
        else:
            name = f"{p}.in_proj_qkvz"
            if self.options.keep_fp8_qkvz:
                proj = self._fp8(x, name)
            else:
                proj = F.linear(x, self.w[f"{name}.weight"])
            w_ba = self.w[f"{p}.in_proj_ba.weight"]
            rt = self.runtime
            if (
                rt.ba_workspace is not None
            ):  # the op runs its kernel up to its row cutoff, a GEMM above it
                ba = sm120_inproj_ba(x, w_ba, rt.ba_workspace)
            else:
                ba = F.linear(x, w_ba)
            z = proj[:, self.conv_dim :]
            b = ba[:, : self.num_v_heads]
            a = ba[:, self.num_v_heads :]
        z = z.reshape(rows, self.num_v_heads, self.head_v_dim)
        return proj[:, : self.conv_dim], z, b, a

    def _gdn(self, i: int, x, st: _Step):
        w = self.w
        p = f"layers.{i}.linear_attn"
        cm, _, conv_pools, ssm_pools = self._bound
        conv, ssm = conv_pools[i], ssm_pools[i]
        rows = x.shape[0]
        mixed, z, b, a = self._in_proj(x, i)
        conv_w = w[f"{p}.conv1d.weight"].squeeze(1)
        A_log, dt_bias = w[f"{p}.A_log"], w[f"{p}.dt_bias"]
        P = st.num_ctx_tokens
        out = torch.empty(rows, self.num_v_heads, self.head_v_dim, dtype=x.dtype, device=x.device)
        if st.num_contexts > 0:
            if not st.all_initial:
                # A context carrying nothing starts from a zeroed slot.
                keep = st.hi_p.view(-1, 1, 1, 1)
                ssm[st.si_p.long()] = torch.where(keep, ssm[st.si_p.long()], 0.0)
            # The scan writes straight into the layer output rows, as the legacy build does.
            self._gdn_context(
                mixed[:P], a[:P], b[:P], conv, conv_w, A_log, dt_bias, ssm, st, out[:P]
            )
        if st.num_gen_seqs > 0:
            n, t = st.num_gen_seqs, st.gen_rows_per_seq
            mq = mixed[P:]
            if t == 1:
                causal_conv1d_update(mq, conv, conv_w, None, True, None, st.si_d, _PAD_SLOT_ID)
                q, k, v = self._split_qkv(mq, n, 1)
                gdn_decode(
                    A_log,
                    a[P:].reshape(n, 1, -1),
                    dt_bias,
                    q,
                    k,
                    v,
                    b[P:].reshape(n, 1, -1),
                    ssm,
                    st.si_d,
                    output=out[P:],
                )
            else:
                self._gdn_verify(
                    i, mq, a[P:], b[P:], conv, ssm, conv_w, A_log, dt_bias, st, out[P:]
                )
        y = rms_norm_gated(
            out.reshape(-1, self.head_v_dim),
            z,
            w[f"{p}.norm.weight"],
            self.eps,
        )
        return self._fp8(y.reshape(rows, self.value_dim), f"{p}.out_proj")

    def _context_triton(self, mixed, a, b, conv, conv_w, A_log, dt_bias, ssm, st: _Step, out):
        """The context rows on the Triton chunk kernels: conv, then the scan, which gates and normalizes itself.
        The scan writes into `out` `[P, HV, V]`."""
        P = mixed.shape[0]
        conv_buf = torch.empty(P, self.conv_dim, dtype=mixed.dtype, device=mixed.device)
        causal_conv1d_fwd(
            mixed.contiguous().t(),
            conv_w,
            None,
            conv,
            st.qsl_p,
            st.si_p,
            st.hi_p,
            True,
            _PAD_SLOT_ID,
            conv_buf.t(),
        )
        q, k, v = self._split_qkv(conv_buf, 1, P)
        return gdn_prefill(
            A_log,
            a.unsqueeze(0),
            dt_bias,
            q,
            k,
            v,
            b.unsqueeze(0),
            ssm,
            st.si_p,
            st.qsl_long_p,
            output=out.unsqueeze(0),
            **st.prefill_kwargs,
        )

    def _context_flashinfer(self, mixed, a, b, conv, conv_w, A_log, dt_bias, ssm, st: _Step, out):
        """The context rows on FlashInfer, as Modeling V1 runs them: the conv reads the strided projection and writes
        token-major, one launch splits the output and prepares q, k, alpha and beta, then the scan, which writes into
        `out` `[P, HV, V]`."""
        conv_buf = torch.empty(
            mixed.shape[0], self.conv_dim, dtype=mixed.dtype, device=mixed.device
        )
        causal_conv1d_fwd(
            mixed.t(),
            conv_w,
            None,
            conv,
            st.qsl_p,
            st.si_p,
            st.hi_p,
            True,
            _PAD_SLOT_ID,
            conv_buf.t(),
        )
        q, k, v, alpha, beta = gdn_post_conv(
            conv_buf.t(),
            a,
            b,
            A_log,
            dt_bias,
            self.num_k_heads,
            self.head_k_dim,
            self.num_v_heads,
            self.head_v_dim,
        )
        return gdn_prefill_flashinfer(
            q, k, v, alpha, beta, ssm, st.si_p, st.qsl_long_p, output=out, **st.prefill_kwargs
        )

    def _gdn_verify(self, i: int, mq, a, b, conv, ssm, conv_w, A_log, dt_bias, st: _Step, out):
        """MTP verify rows (`t = draft_len + 1` per request): the conv over all rows with the per-row
        windows saved, then the replay of the cached accepted history plus this step's rows.

        The cache manager's `update_mamba_states` runs after acceptance: it restores the conv window of the
        last accepted row and advances the replay bookkeeping. The replay writes into `out` `[n * t, HV, V]`.
        """
        n, t = st.num_gen_seqs, st.gen_rows_per_seq
        lc = self._layer_caches[i]
        x = mq.reshape(n, t, self.conv_dim).transpose(1, 2)
        # PDL chain: the in-projection -> this conv (reads x after the wait, lets the replay launch at its start)
        # -> the replay below (reads the conv output after its own wait).
        y = causal_conv1d_verify(
            x,
            conv,
            conv_w,
            st.si_d,
            lc.intermediate_conv_window,
            self._arange[:n],
            launch_dependent_kernels=True,
            launch_with_pdl_wait=True,
        )
        packed = y.transpose(1, 2).reshape(n * t, self.conv_dim)
        q, k, v = self._split_qkv(packed, n, t)
        return cached_replay(
            q,
            k,
            v,
            a.reshape(n, t, self.num_v_heads),
            b.reshape(n, t, self.num_v_heads),
            ssm,
            st.si_d,
            lc.old_x,
            lc.old_B,
            lc.old_dt,
            lc.cache_buf_idx,
            lc.prev_num_accepted_tokens,
            st.replay_meta.replay_history_size,
            replay_value_tile=self.options.replay_value_tile,
            launch_with_pdl=True,
            A_log=A_log,
            dt_bias=dt_bias,
            use_qk_l2norm_in_kernel=True,
            packed_qkv=packed,
            replay_indices=st.replay_idx,
            output=out.view(n, t, self.num_v_heads, self.head_v_dim),
        )

    def _split_qkv(self, mixed, n: int, t: int):
        """q, k `[n, t, H, K]` and v `[n, t, HV, V]` from `[n*t, conv_dim]` conv output."""
        q, k, v = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], 1)
        return (
            q.reshape(n, t, self.num_k_heads, self.head_k_dim),
            k.reshape(n, t, self.num_k_heads, self.head_k_dim),
            v.reshape(n, t, self.num_v_heads, self.head_v_dim),
        )

    def _mlp(self, i: int, x):
        p = f"layers.{i}.mlp"
        return self._fp8(silu_mul(self._fp8(x, f"{p}.gate_up")), f"{p}.down")

    # ------------------------------------------------------------- forward ---

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids=None,
        position_ids=None,
        inputs_embeds=None,
        spec_metadata=None,
        **kwargs,
    ):
        assert (input_ids is None) != (inputs_embeds is None), (
            "exactly one of input_ids and inputs_embeds"
        )
        assert position_ids is not None and position_ids.dim() == 3, (
            "the mRoPE position layout [3, 1, T] is required"
        )
        st = self._step
        w = self.w
        positions = position_ids.reshape(3, -1)
        h = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        # Layer 0's input norm: x = h, residual = 0 gives norm(h) and residual = h.
        residual = torch.zeros_like(h)
        x = h.clone()
        x, residual = gemma_add_rmsnorm(
            x, residual, w["layers.0.input_layernorm.weight"], self.eps, False
        )
        for i in range(self.num_layers):
            if self.is_attn[i]:
                x = self._attention(i, x, positions, st)
            else:
                x = self._gdn(i, x, st)
            x = self._allreduce(x)
            x, residual = gemma_add_rmsnorm(
                x, residual, w[f"layers.{i}.post_attention_layernorm.weight"], self.eps, False
            )
            x = self._allreduce(self._mlp(i, x))
            nxt = (
                w[f"layers.{i + 1}.input_layernorm.weight"]
                if i + 1 < self.num_layers
                else w["norm.weight"]
            )
            x, residual = gemma_add_rmsnorm(x, residual, nxt, self.eps, False)
            if spec_metadata is not None and spec_metadata.is_layer_capture(i):
                # DFlash taps the stream after layer i (already summed, so no residual argument).
                spec_metadata.maybe_capture_hidden_states(i, residual)
        return x


class _Qwen3527BShell:
    """What both shells share: the cache and runtime declarations, the request checks and the weight entry."""

    # The recurrent state is the plain fp32 pool: no `transform_recurrent_state_spec` to declare.

    @classmethod
    def get_preferred_kv_cache_manager_version(cls, pretrained_config=None) -> str:
        return "V2"

    # A class attribute: the model loader reads the hooks off the routed class before the model exists.
    runtime_hooks: RuntimeHooks = _RUNTIME_HOOKS

    @staticmethod
    def _text_config(model_config: ModelConfig) -> PretrainedConfig:
        cfg = model_config.pretrained_config
        text = getattr(cfg, "text_config", None)
        assert text is not None, (
            "this target is the text tower of the composite Qwen3.5 checkpoint; "
            "pretrained_config carries no text_config"
        )
        # Options set by `model_kwargs` live on the composite config; keep them reachable
        # once the engine's pretrained_config is swapped for the text tower.
        raw = getattr(cfg, "sm120_tp4_options", None)
        model_config.pretrained_config = text
        if raw is not None:
            text.sm120_tp4_options = raw
        return text

    def validate_request(self, request) -> None:
        if _carries_media(getattr(request, "py_multimodal_data", None)):
            raise ValueError(_TEXT_ONLY)

    def _check_text_only(self, lora_params, kwargs) -> None:
        assert lora_params is None, "LoRA is not implemented by this target"
        if any(
            _carries_media(getattr(p, "multimodal_data", None))
            for p in kwargs.get("multimodal_params") or ()
        ):
            raise ValueError(_TEXT_ONLY)

    def _release_head_storage(self) -> None:
        """The engine's LM head allocates its own weight shard; this target's weights live in the core, so that
        allocation is released until `_alias_head_weight` points the head at the core's shard."""
        self.lm_head.weight = nn.Parameter(
            torch.empty(
                0, self.lm_head.weight.shape[1], dtype=self.lm_head.weight.dtype, device="cuda"
            ),
            requires_grad=False,
        )

    def _alias_head_weight(self) -> None:
        """Give the engine's LM head the core's vocab shard (no copy). The head stays the engine's `LMHead`, which
        the spec workers' vocab-parallel selection (token selection on the shard, no logits all-gather) recognizes."""
        self.lm_head.weight = nn.Parameter(self.model.w["lm_head.weight"], requires_grad=False)

    def _finalize_core(self) -> None:
        """Build what the options need, collectively on every TP rank. The gating of the options keeps the TP
        group the whole MPI world (TP4, one node), so the world-wide object collectives are the group's."""
        mapping = self.model.mapping
        self.model.finalize_load(
            broadcast=mpi_broadcast,
            barrier=mpi_barrier,
            all_gather=lambda t: allgather(t, mapping, dim=0),
        )

    def _finalize_and_attach(self, attach) -> None:
        """`_finalize_core`, then ``attach()`` (the drafter steps). A failure in either releases the runtime."""
        try:
            self._finalize_core()
            attach()
        except BaseException:
            self.model.release_runtime()  # a failed load must not leave the host registration behind
            raise

    def load_weights(self, weights, *args, **kwargs):
        self.model.load_weights(weights)


@disable_v2_by_default
class ModelingV2Qwen3527BFp8Sm120Tp4(
    _Qwen3527BShell, SpecDecOneEngineForCausalLM[Qwen3527BTp4ModelingV2, PretrainedConfig]
):
    """Without speculation or with one-model MTP. Built only when `modeling_v2` is set explicitly."""

    def __init__(self, model_config: ModelConfig):
        text = self._text_config(model_config)
        if model_config.spec_config is not None:
            # One MTP layer, run `max_draft_len` times by the MTP-Eagle worker.
            text.num_nextn_predict_layers = 1
        super().__init__(
            Qwen3527BTp4ModelingV2(model_config),
            model_config,
            hidden_size=text.hidden_size,
            vocab_size=text.vocab_size,
        )
        self._release_head_storage()

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        return_context_logits: bool = False,
        spec_metadata=None,
        lora_params: dict | None = None,
        **kwargs,
    ):
        self._check_text_only(lora_params, kwargs)
        self.model.prepare(attn_metadata)
        return super().forward(
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            return_context_logits=return_context_logits,
            spec_metadata=spec_metadata,
            **kwargs,
        )

    def post_load_weights(self):
        self._alias_head_weight()
        super().post_load_weights()
        self._finalize_and_attach(
            lambda: (
                self.model.attach_drafter(self.draft_model, self.spec_worker)
                if self.spec_worker is not None
                else None
            )
        )


@disable_v2_by_default
class ModelingV2Qwen3527BFp8Sm120Tp4DFlash(
    _Qwen3527BShell, DecoderModelForCausalLM[Qwen3527BTp4ModelingV2, PretrainedConfig]
):
    """One-model DFlash: the Qwen3.6-27B drafter (`drafter/`) and the engine's DFlash worker over the same core.

    Built on `DecoderModelForCausalLM` and not on `SpecDecOneEngineForCausalLM`, which would build the
    built-in drafter and worker for this mode. The drafter is loaded from `speculative_model` through
    `load_draft_weights`; it drafts through this target's embedding and LM head.
    """

    def __init__(self, model_config: ModelConfig):
        text = self._text_config(model_config)
        spec_config = model_config.spec_config
        super().__init__(
            Qwen3527BTp4ModelingV2(model_config),
            config=model_config,
            hidden_size=text.hidden_size,
            vocab_size=text.vocab_size,
        )
        self._release_head_storage()
        self.spec_config = spec_config
        self.draft_config = None
        self.use_separate_draft_kv_cache = False
        # The capture slot of the final hidden states in the spec metadata.
        self.layer_idx = -1
        mapping = model_config.mapping
        draft_hf_config, _ = PretrainedConfig.get_config_dict(spec_config.speculative_model)
        self.draft_model = Qwen3DFlashDrafter(
            DrafterDims.from_config(draft_hf_config, mapping.tp_size),
            rank=mapping.tp_rank,
            allreduce=self.model._allreduce,
            embed_tokens=self.model.embed_tokens,
        )
        self.spec_worker = Qwen3DFlashWorker(
            spec_config, mapping.mapping_for_full_rows(), self.use_separate_draft_kv_cache
        )
        self.spec_worker.set_draft_model(self.draft_model)
        self.spec_worker.set_target_model(self)
        self.epilogue.append(self.draft_model)
        self.epilogue.append(self.spec_worker)

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        return_context_logits: bool = False,
        spec_metadata=None,
        lora_params: dict | None = None,
        resource_manager=None,
        **kwargs,
    ):
        self._check_text_only(lora_params, kwargs)
        self.model.prepare(attn_metadata)
        hidden_states = self.model(
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            spec_metadata=spec_metadata,
        )
        if attn_metadata.padded_num_tokens is not None:
            hidden_states = hidden_states[: attn_metadata.num_tokens]
            if input_ids is not None:
                input_ids = input_ids[: attn_metadata.num_tokens]
            if position_ids is not None:
                position_ids = position_ids[..., : attn_metadata.num_tokens]
        if spec_metadata is None:
            return self.logits_processor.forward(
                hidden_states, self.lm_head, attn_metadata, return_context_logits
            )
        logits = self.spec_worker.target_logits(
            hidden_states[spec_metadata.gather_ids],
            self.lm_head,
            self.logits_processor,
            attn_metadata,
            spec_metadata,
            self.draft_model,
        )
        return self.spec_worker(
            input_ids=input_ids,
            position_ids=position_ids,
            hidden_states=hidden_states,
            logits=logits,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            draft_model=self.draft_model,
            resource_manager=resource_manager,
        )

    def load_draft_weights(self, weights, weight_mapper=None) -> None:
        """The drafter checkpoint into the drafter, then this target's LM head shared with it."""
        self.draft_model.load_weights(weights, weight_mapper=weight_mapper)
        self.draft_model.load_weights_from_target_model(self)

    def post_load_weights(self):
        self._alias_head_weight()
        super().post_load_weights()
        self._finalize_and_attach(
            lambda: self.spec_worker.install_reduced_draft_head(self.model.runtime.draft_head)
        )
