# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inkling-2-Small, NVFP4/MXFP8 experts / sm_103 / attention TP4 + MoE EP4: token ids to logits.

One engine step through the 48 decoder layers of the text model. Per layer, with `P` the
partial residual block (bf16 between layers) and `blocks` the normalized completed blocks:

    attention inputs   mix(blocks, P) through the input norm(s): one input on a sliding layer,
                       q, k and v inputs on a global layer (layer 0 reads the embedding block)
    projections        q, r (16 per head), gate, sink, k and v; a global layer's k and v also
                       give their convolution's per-token taps
    k, v               short convolution (dynamic on a global layer), then the prologue: q and r
                       scaled and clipped (times tau on a global layer), k clipped, v normalized
    attention          paged, relative bias from r, sink and output gate (window 1024 on a
                       sliding layer); output projection; all-reduce over TP; short convolution
    residual           a block boundary (layer % 6 == 0) closes P into blocks and restarts the
                       partial block from the attention output; otherwise P' = P + a
    MoE                mix(blocks, P') through the MLP norm; fp32 sigmoid router, top-8 of 384;
                       this rank's 96 experts (NVFP4 or MXFP8); all-reduce over EP; short conv
    output             P'' = P' + m, rounded to bf16

then the final mix over the 8 blocks and the last partial block through the final norm. The
shell's vocab-parallel lm_head GEMM writes bf16 logits, which the shell upcasts to fp32 (as the
Hugging Face implementation does); they are soft-capped in fp32 (30 tanh(x / 30)) and cut to
the tokenizer's 200058 entries (the padded rows are set to -inf).

The KV cache (`Inkling2KVCacheManager`, `cache.py`) is the engine's `MambaHybridCacheManagerV2`:
BF16 attention pages (2 KV heads of 128 per rank, a 1024-token window on the 40 sliding layers),
and each request's short-convolution windows as recurrent state. A context may arrive in chunks,
or after a prefix the KV cache reuses: such a step's requests have cached tokens, so it reads
their convolution windows and the KV pages before them, as a decode step does. A decode step
plans on the device, from the engine's KV lengths and the manager's step buffers, so the engine
may capture it in a CUDA graph. The engine runs a final one-token context (a one-token prompt or
last chunk) as a decode row, which a graph may replay too. Any other step with context requests
runs eagerly. Every step may run under the overlap scheduler. Routing refuses speculative
decoding.

Images: the shell runs the vision tower (`vision.py`) on a step's images before the decoder, and
the core writes its rows over the normalized embeddings of their placeholder tokens, before the
first layer reads them. The tower is replicated, so no rank exchanges rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Optional

import torch
from transformers import PretrainedConfig

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.comm.allreduce import allreduce, allreduce_group_args
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm.functional import AllReduceFusionOp

from ..config import (
    ExpertFormat,
    InklingDims,
    InklingVisionDims,
    read_hf_quant_config,
    text_config_of,
)
from ..kernels.paged_attention import block_tokens, tile_plan
from ..ops.attention.inkling2_attention_prologue import inkling2_attention_prologue, log_scaling
from ..ops.attention.inkling2_paged_attention import SM_SCALE, inkling2_paged_attention
from ..ops.conv.inkling2_short_conv import inkling2_dynamic_short_conv, inkling2_short_conv
from ..ops.moe.inkling2_mxfp8_experts import inkling2_mxfp8_experts
from ..ops.moe.inkling2_nvfp4_experts import fc2_input_scale, inkling2_nvfp4_experts
from ..ops.moe.inkling2_router import inkling2_router
from ..ops.residual.inkling2_residual_mix import (
    inkling2_residual_mix,
    normalize_block,
    rmsnorm_to_bf16,
)
from ..routing import MAX_SEQ_LEN
from . import vision as _vision
from . import weights as _weights
from .cache import Inkling2KVCacheManager

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner, KeyType
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

_NO_FUSION = int(AllReduceFusionOp.NONE)


def capturing() -> bool:
    """Whether the current stream is being captured into a CUDA graph."""
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


@dataclass
class _Step:
    """Per-step views of the attention metadata, shared by every layer."""

    num_tokens: int
    query_start: torch.Tensor  # [R + 1] int32
    kv_len: torch.Tensor  # [R] int32, cached + new
    token_request: torch.Tensor  # [T] int32
    has_state: torch.Tensor  # [R] int32: the request has convolution history
    conv_slots: torch.Tensor  # [R] int32
    tile_request: torch.Tensor
    tile_start: torch.Tensor
    block_t: int
    page_tables: dict  # layer -> [R, W] int32
    tau: torch.Tensor  # [T] fp32


class Inkling2SmallCore(DecoderModel):
    """The 48-layer text decoder on one rank of attention TP4 + MoE EP4."""

    def __init__(self, model_config: ModelConfig):
        super().__init__(model_config)
        text = text_config_of(model_config.pretrained_config)
        checkpoint_dir = getattr(model_config.pretrained_config, "_name_or_path", None)
        hf_quant_config = read_hf_quant_config(checkpoint_dir)
        if hf_quant_config is None:
            # Without it every layer would read as BF16 experts, which this target does not serve.
            raise ValueError(
                f"Inkling2: found no hf_quant_config.json in {checkpoint_dir!r}, the directory the "
                "config was loaded from (`_name_or_path`); this target reads each layer's expert "
                "format from that file, so load the config from the checkpoint directory"
            )
        self.dims = InklingDims.from_config(text, hf_quant_config)
        vision_config = getattr(model_config.pretrained_config, "vision_config", None)
        self.vision_dims = (
            None
            if vision_config is None or model_config.disable_mm_encoder
            else InklingVisionDims.from_config(vision_config, self.dims.hidden_size)
        )
        self.shares = _weights.shares_of(self.dims, model_config.mapping, self.vision_dims)
        self.eps = self.dims.rms_norm_eps
        self.w = _weights.declare(self.shares)
        self._layers: Optional[list] = None
        self._allreduce: Optional[dict] = None
        self._fc2_scale: Optional[torch.Tensor] = None
        self._final_norms: Optional[torch.Tensor] = None
        #: The step's image rows and the token rows they replace, set by the shell before the
        #: forward and consumed by it.
        self.pending_vision: Optional[tuple[torch.Tensor, torch.Tensor]] = None

    def post_load_weights(self) -> None:
        """Per-layer weight views and the TP communicator, once the weights are real. A layer's
        view also holds the norm weights of its residual mixes stacked `[Q, H]`, as the mix takes
        them: `attn_norms` (q, k and v on a global layer) and `mlp_norms`."""
        self._layers = [_weights.layer_view(self.w, layer) for layer in range(self.dims.num_layers)]
        for layer, lw in enumerate(self._layers):
            if self.dims.is_global(layer):
                lw.attn_norms = torch.stack((lw.q_norm, lw.k_norm, lw.v_norm))
            else:
                lw.attn_norms = lw.attn_norm.unsqueeze(0)
            lw.mlp_norms = lw.mlp_norm.unsqueeze(0)
        self._final_norms = self.w["final_norm"].unsqueeze(0)
        self._allreduce = allreduce_group_args(self.model_config.mapping)
        self._fc2_scale = fc2_input_scale(self.w["embed"].device)

    # ------------------------------------------------------------------------------- step plan

    def _plan(self, md: AttentionMetadata, position_ids: torch.Tensor, num_tokens: int) -> _Step:
        """The step's views of the attention metadata.

        A decode step (one token per request) derives everything on the device, from the engine's
        KV lengths and the manager's step buffers. A captured CUDA graph can therefore replay it.
        `stage_step` writes the step's slots and page tables before the forward. On an eager step,
        this method calls it. Before a replay, the pre-replay hook calls it
        (`register_cuda_graph_pre_replay_hooks`). A step with context requests runs eagerly and
        plans its tiles on the host.
        """
        manager: Inkling2KVCacheManager = md.kv_cache_manager
        num_seqs = md.num_seqs
        tau = log_scaling(
            position_ids.reshape(-1), self.dims.log_scaling_alpha, self.dims.log_scaling_n_floor
        )
        page_tables = {
            layer: manager.step_tables[int(self.dims.is_global(layer)), :num_seqs]
            for layer in range(self.dims.num_layers)
        }
        cached = md.kv_cache_params.num_cached_tokens_per_seq
        if md.num_contexts == 0:
            assert num_tokens == num_seqs, (num_tokens, num_seqs)
            if not capturing():
                manager.stage_step(
                    list(md.request_ids[:num_seqs]), list(cached[:num_seqs]), [1] * num_seqs
                )
            iota = manager.step_iota
            kv_len = md.kv_lens_cuda[:num_seqs]
            return _Step(
                num_tokens=num_tokens,
                query_start=iota[: num_seqs + 1],
                kv_len=kv_len,
                token_request=iota[:num_seqs],
                has_state=(kv_len > 1).to(torch.int32),
                conv_slots=manager.step_slots[:num_seqs],
                tile_request=iota[:num_seqs],
                tile_start=iota[:num_seqs],
                block_t=block_tokens(1),
                page_tables=page_tables,
                tau=tau,
            )
        lengths = [int(n) for n in md.seq_lens[:num_seqs].tolist()]
        cached = [int(c) for c in cached[:num_seqs]]
        assert sum(lengths) == num_tokens, (lengths, num_tokens)
        manager.stage_step(list(md.request_ids[:num_seqs]), cached, lengths)
        bounds = [0]
        for n in lengths:
            bounds.append(bounds[-1] + n)
        device = position_ids.device

        def i32(values):
            return torch.tensor(values, dtype=torch.int32).to(device, non_blocking=True)

        block_t = block_tokens(max(lengths))
        tile_request, tile_start = tile_plan(lengths, block_t, device)
        return _Step(
            num_tokens=num_tokens,
            query_start=i32(bounds),
            kv_len=i32([c + n for c, n in zip(cached, lengths)]),
            token_request=i32([r for r, n in enumerate(lengths) for _ in range(n)]),
            has_state=i32([int(c > 0) for c in cached]),
            conv_slots=manager.step_slots[:num_seqs],
            tile_request=tile_request,
            tile_start=tile_start,
            block_t=block_t,
            page_tables=page_tables,
            tau=tau,
        )

    # ------------------------------------------------------------------------------- forward

    def _all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.model_config.mapping.tp_size == 1:
            return x
        return allreduce(
            x,
            None,
            None,
            None,
            None,
            op=_NO_FUSION,
            eps=self.eps,
            trigger_completion_at_end=True,
            **self._allreduce,
        )

    def _conv(self, x, taps, state, step: _Step):
        return inkling2_short_conv(
            x, taps, state, step.conv_slots, step.query_start, step.has_state, step.token_request
        )

    def _attention(
        self, layer: int, inputs: torch.Tensor, step: _Step, md: AttentionMetadata
    ) -> torch.Tensor:
        d, s, w = self.dims, self.shares, self._layers[layer]
        manager: Inkling2KVCacheManager = md.kv_cache_manager
        state = manager.conv_state(layer)
        t = step.num_tokens
        if d.is_global(layer):
            yq = cublas_mm(inputs[0], w.w_q.t())
            q, r, gate, sink = yq.split([s.q_width, s.r_width, s.q_width, s.heads], dim=1)
            yk = cublas_mm(inputs[1], w.w_k.t())
            yv = cublas_mm(inputs[2], w.w_v.t())
            k_lin, k_taps = yk.split([s.kv_width, s.kv_heads * 4], dim=1)
            v_lin, v_taps = yv.split([s.kv_width, s.kv_heads * 4], dim=1)
            conv_args = (
                step.conv_slots,
                step.query_start,
                step.has_state,
                step.token_request,
                d.head_dim,
            )
            k = inkling2_dynamic_short_conv(
                k_lin.contiguous(), w.k_conv, k_taps.contiguous(), state["k"], *conv_args
            )
            v = inkling2_dynamic_short_conv(
                v_lin.contiguous(), w.v_conv, v_taps.contiguous(), state["v"], *conv_args
            )
            tau, window = step.tau, 0
        else:
            y = cublas_mm(inputs[0], w.w_in.t())
            q, r, gate, sink, k_lin, v_lin = y.split(
                [s.q_width, s.r_width, s.q_width, s.heads, s.kv_width, s.kv_width], dim=1
            )
            k = self._conv(k_lin.contiguous(), w.k_conv, state["k"], step)
            v = self._conv(v_lin.contiguous(), w.v_conv, state["v"], step)
            tau, window = None, d.sliding_window
        q, k, v, r = inkling2_attention_prologue(
            q.reshape(t, s.heads, d.head_dim),
            k.view(t, s.kv_heads, d.head_dim),
            v.view(t, s.kv_heads, d.head_dim),
            r.reshape(t, s.heads, d.d_rel),
            w.q_scale,
            w.r_scale,
            tau,
            d.qk_clip_threshold,
            d.rel_clip_threshold,
            d.rms_norm_eps,
        )
        # The bias profiles mix 16 values per head; TF32 would round them, so a true fp32 product.
        with true_fp32_matmul():
            rel_logits = torch.matmul(r.float(), w.rel_proj.float())  # [T, heads, rel_extent]
        o = inkling2_paged_attention(
            q,
            k,
            v,
            manager.get_buffers(layer, kv_layout="HND"),
            step.page_tables[layer],
            step.query_start,
            step.kv_len,
            step.token_request,
            step.tile_request,
            step.tile_start,
            step.block_t,
            rel_logits,
            sink.contiguous(),
            gate.reshape(t, s.heads, d.head_dim),
            window,
            SM_SCALE,
        )
        a = self._all_reduce(cublas_mm(o.view(t, s.q_width), w.wo.t()))
        return self._conv(a, w.attn_conv, state["attn"], step)

    def _moe(self, layer: int, x: torch.Tensor, step: _Step, md: AttentionMetadata) -> torch.Tensor:
        d, s, w = self.dims, self.shares, self._layers[layer]
        ids, weights = inkling2_router(x, w.router, w.router_bias, d.top_k, d.route_scale)
        if d.expert_formats[layer] is ExpertFormat.NVFP4:
            m = inkling2_nvfp4_experts(
                x, ids, weights, w.w13, w.w13_sf, w.w13_alpha, w.w2, w.w2_sf, w.w2_alpha, self._fc2_scale,
                d.num_experts, s.expert_offset, d.gate_softcap, d.up_softcap,
            )  # fmt: skip
        else:
            m = inkling2_mxfp8_experts(
                x,
                ids,
                weights,
                w.w13,
                w.w13_s,
                w.w2,
                w.w2_s,
                s.expert_offset,
                d.gate_softcap,
                d.up_softcap,
            )
        m = self._all_reduce(m)
        return self._conv(m, w.mlp_conv, md.kv_cache_manager.conv_state(layer)["mlp"], step)

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        assert inputs_embeds is None, "the text-only target embeds token ids itself"
        d, w = self.dims, self.w
        ids = input_ids.reshape(-1)
        num_tokens = ids.shape[0]
        step = self._plan(attn_metadata, position_ids, num_tokens)

        partial = rmsnorm_to_bf16(
            torch.nn.functional.embedding(ids, w.embed), w.embed_norm, self.eps
        )
        vision, self.pending_vision = self.pending_vision, None
        if vision is not None:
            rows, mm_token_indices = vision
            partial.index_copy_(0, mm_token_indices, rows)
        blocks = torch.empty(
            d.num_block_states, num_tokens, d.hidden_size, dtype=torch.float32, device=ids.device
        )
        num_blocks = 0
        for layer in range(d.num_layers):
            lw = self._layers[layer]
            if layer == 0:
                inputs = [rmsnorm_to_bf16(partial, n, self.eps) for n in lw.attn_norms]
            else:
                inputs = inkling2_residual_mix(
                    blocks[:num_blocks], partial, lw.attn_query, lw.attn_norms, self.eps
                )
            a = self._attention(layer, inputs, step, attn_metadata)
            if d.is_block_boundary(layer):
                blocks[num_blocks] = normalize_block(partial)
                num_blocks += 1
                residual = a.float()
            else:
                residual = partial.float() + a.float()
            x = inkling2_residual_mix(
                blocks[:num_blocks], residual, lw.mlp_query, lw.mlp_norms, self.eps
            )[0]
            m = self._moe(layer, x, step, attn_metadata)
            partial = (residual + m.float()).to(torch.bfloat16)
        assert num_blocks == d.num_block_states
        return inkling2_residual_mix(blocks, partial, w.final_query, self._final_norms, self.eps)[0]


class ModelingV2Inkling2SmallNvfp4Sm103Tep4(
    DecoderModelForCausalLM[Inkling2SmallCore, PretrainedConfig]
):
    """Inkling-2-Small on GB300 with attention TP4 and MoE EP4: the engine-facing shell."""

    def __init__(self, model_config: ModelConfig):
        cfg = model_config.pretrained_config
        text = text_config_of(cfg)
        # lm_head is built in the config's dtype, which `ModelConfig.from_pretrained` takes from
        # the text config when config.json declares none at the top level.
        if getattr(cfg, "torch_dtype", None) is None:
            raise ValueError(
                "Inkling2: the config declares no dtype (`torch_dtype`, or `dtype` in its text "
                "config) to build lm_head in"
            )
        super().__init__(
            Inkling2SmallCore(model_config),
            config=model_config,
            hidden_size=text.hidden_size,
            vocab_size=text.vocab_size,
        )
        dims = self.model.dims
        self.logit_softcap = dims.logit_softcap
        self.unpadded_vocab_size = dims.unpadded_vocab_size
        self._image_token_id = int(cfg.image_token_id)
        self._mm_token_ids: Optional[torch.Tensor] = None
        # Built once the weights are real (`post_load_weights`); None without the tower.
        self.vision_tower: Optional[_vision.VisionTower] = None

    #: The engine builds the KV cache manager with the short-convolution windows.
    runtime_hooks = RuntimeHooks(kv_cache_manager_cls=Inkling2KVCacheManager)

    @classmethod
    def get_model_defaults(cls, llm_args: TorchLlmArgs) -> dict:
        # For a deployment that leaves them unset:
        # - block reuse off, since it is opt-in: with it on, the cache manager also keeps the
        #   convolution windows at the snapshot points (`kv_cache_config.mamba_state_config`) and
        #   their partial attention pages, a cost only workloads with shared prefixes pay back;
        # - a `max_seq_len` of `MAX_SEQ_LEN`, the longest context routing admits. An explicit
        #   `None` keeps this default out; `infer_max_seq_len` then caps the inferred length.
        return {"kv_cache_config": {"enable_block_reuse": False}, "max_seq_len": MAX_SEQ_LEN}

    def infer_max_seq_len(self) -> int:
        """The config's context, capped at the one-tray limit routing admits."""
        return min(super().infer_max_seq_len(), MAX_SEQ_LEN)

    @classmethod
    def requires_kv_cache_manager_v2(cls, pretrained_config: Any = None) -> bool:
        """The convolution windows live in a `KVCacheManagerV2` subclass."""
        return True

    @classmethod
    def get_preferred_transceiver_runtime(cls, pretrained_config: Any = None) -> str:
        """Only the Python transceiver moves the convolution windows with the KV pages; a
        deployment that leaves `transceiver_runtime` at `auto` adopts it."""
        return "PYTHON"

    def register_cuda_graph_pre_replay_hooks(self, runner: CUDAGraphRunner) -> None:
        """Stage every replayed decode step's slots and page tables (`stage_step`): a replay runs
        no Python, and the captured forward reads them from the KV cache manager's step buffers.
        Padded rows repeat the engine's padding request, which holds a slot and pages too."""

        def stage(
            key: KeyType,
            num_tokens: int,
            static_tensors: Dict[str, Any],
            current_inputs: Dict[str, Any],
        ) -> None:
            md = current_inputs["attn_metadata"]
            rows = md.num_seqs
            md.kv_cache_manager.stage_step(
                list(md.request_ids[:rows]),
                list(md.kv_cache_params.num_cached_tokens_per_seq[:rows]),
                [1] * rows,
            )

        runner.register_pre_replay_hook(stage)

    def load_weights(self, weights, *args, **kwargs):
        _weights.load(self, weights, self.model.shares)

    def post_load_weights(self):
        super().post_load_weights()
        self.model.post_load_weights()
        if self.model.vision_dims is not None:
            self.vision_tower = _vision.VisionTower(self.model.w, self.model.vision_dims)

    @property
    def multimodal_token_ids(self) -> torch.Tensor:
        """The image placeholder, whose rows the vision tower's replace; it is in the
        vocabulary, so the executor's out-of-vocabulary fallback would find no row."""
        if self._mm_token_ids is None:
            self._mm_token_ids = torch.tensor([self._image_token_id], dtype=torch.int32)
        return self._mm_token_ids

    @property
    def multimodal_data_device_paths(self) -> list[str]:
        """The payload tensors the executor moves to the device; see `vision.DEVICE_PATHS`."""
        return list(_vision.DEVICE_PATHS)

    def validate_request(self, request) -> None:
        """Admission check, run by the executor on every new request (`vision.validate_request`)."""
        _vision.validate_request(self.vision_tower, request)

    def forward(self, attn_metadata: AttentionMetadata, *args, **kwargs) -> torch.Tensor:
        # The inherited forward drops `multimodal_params`; the core reads the rows from here.
        self.model.pending_vision = _vision.multimodal_embeds(self.vision_tower, kwargs)
        logits = super().forward(attn_metadata, *args, **kwargs)
        logits = torch.tanh(logits / self.logit_softcap) * self.logit_softcap
        if logits.shape[-1] > self.unpadded_vocab_size:
            logits[..., self.unpadded_vocab_size :] = float("-inf")
        return logits


__all__ = ["Inkling2SmallCore", "ModelingV2Inkling2SmallNvfp4Sm103Tep4"]
