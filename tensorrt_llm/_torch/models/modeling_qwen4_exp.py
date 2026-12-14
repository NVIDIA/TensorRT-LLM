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
"""TensorRT-LLM text implementation for Qwen3.8-Flash-Next checkpoints."""

import inspect
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple

import torch
from torch import nn
from transformers import PretrainedConfig

if TYPE_CHECKING:
    from ...models.modeling_utils import QuantConfig
    from ..modules.qwen4_exp.cache_manager import Qwen4ExpHybridCacheManager

from ..._errors import UnsupportedError
from ...inputs import (
    BaseMultimodalInputProcessor,
    ContentFormat,
    ExtraProcessedInputs,
    MultimodalPlaceholderMetadata,
    MultimodalPlaceholderPlacement,
    TextPrompt,
    register_input_processor,
)
from ...sampling_params import SamplingParams
from ..attention.backends import AttentionMetadata
from ..attention.backends.sparse.qsa.indexer import QSAIndexer
from ..attention.backends.sparse.qsa.params import QSASparseParams
from ..distributed import AllReduce, AllReduceParams, allgather
from ..model_config import ModelConfig
from ..modules.decoder_layer import DecoderLayer
from ..modules.embedding import Embedding
from ..modules.fla.cache_manager import get_gdn_cache_params
from ..modules.fla.gdn_metadata import GDNMambaMetadata, gdn_metadata_for_batch
from ..modules.linear import Linear, TensorParallelMode
from ..modules.mamba.gdn_mixer import Qwen3NextGatedDeltaNet
from ..modules.mamba.layernorm_gated import rms_norm_gated_token_major
from ..modules.mamba.mamba2_metadata import Mamba2Metadata
from ..modules.multi_stream_utils import maybe_execute_in_parallel
from ..modules.qwen4_exp.cache_manager import (
    PLE_CONV_STATE,
    PLE_NGRAM_CONTEXT,
    extract_qwen4_exp_ple_cache_params,
    get_qwen4_exp_ple_layer_mask,
)
from ..modules.qwen4_exp.hyper_connection import HCResidual, Qwen4ExpHyperConnection
from ..modules.qwen4_exp.ple import PLEMetadata, PLESpeculativeRecord, Qwen4ExpPLE
from ..modules.rms_norm import RMSNorm
from ..pyexecutor.config_utils import get_qwen3_hybrid_layer_types
from ..recurrent_state_spec import (
    RecurrentStateSpec,
    StatePlaneSpec,
    recurrent_state_spec_from_mamba_params,
)
from ..speculative import SpecMetadata
from ..utils import AuxStreamType, EventType, create_lm_head_tp_mapping
from .checkpoints.base_weight_mapper import BaseWeightMapper
from .modeling_qwen3 import Qwen3Attention
from .modeling_qwen3_5 import _normalize_qwen35_exclude_modules, _normalize_qwen35_quant_config_dict
from .modeling_qwen3_next import Qwen3NextSparseMoeBlock, _DeferredSharedExpertFinalize
from .modeling_qwen3vl import (
    Qwen3VisionModel,
    Qwen3VisionModelBase,
    Qwen3VLInputProcessorBase,
    Qwen3VLModelBase,
)
from .modeling_speculative import SpecDecOneEngineForCausalLM
from .modeling_utils import (
    DecoderModel,
    register_auto_model,
    register_vision_encoder,
    remove_weights,
    resolve_text_recurrent_state_dtype,
)

_PendingBlockOutput = torch.Tensor | _DeferredSharedExpertFinalize
_PendingCombine = tuple[_PendingBlockOutput, HCResidual]


def _qwen4_exp_tp_output_reduction_enabled(mapping) -> bool:
    """Return whether decoder outputs require a tensor-parallel reduction."""
    return mapping.tp_size > 1 and not mapping.enable_attention_dp


def _validate_qwen4_exp_runtime_config(
    config: PretrainedConfig,
    layer_types: List[str],
    ple_layer_mask: List[bool],
) -> None:
    """Reject checkpoint variants whose semantics this model cannot preserve."""
    output_gate_type = getattr(config, "output_gate_type", "sigmoid")
    if output_gate_type != "sigmoid":
        raise ValueError(
            "Qwen4-Exp Gated DeltaNet requires output_gate_type='sigmoid', "
            f"got {output_gate_type!r}"
        )
    if config.tie_word_embeddings:
        raise ValueError("Qwen4-Exp requires an untied language-model head")
    invalid_ple_layers = [
        layer_idx + 1
        for layer_idx, enabled in enumerate(ple_layer_mask)
        if enabled and layer_types[layer_idx] != "linear_attention"
    ]
    if invalid_ple_layers:
        raise ValueError(
            "PLE state must be attached to a linear-attention decoder layer, "
            f"got one-based layer IDs {invalid_ple_layers}"
        )


class Qwen4ExpGatedDeltaNet(Qwen3NextGatedDeltaNet):
    """Gated DeltaNet mixer with the Qwen4-Exp **sigmoid** output gate.

    Reuses the production ``Qwen3NextGatedDeltaNet`` kernel path (causal conv1d,
    ``chunk_gated_delta_rule`` prefill, carried-state decode, in-proj / out-proj)
    unchanged, and only replaces the gated output RMSNorm: Qwen4-Exp sets
    ``output_gate_type="sigmoid"`` so the gate is ``sigmoid(z)`` rather than the
    ``silu(z)`` used by Qwen3-Next. The shared token-major gated RMSNorm kernel
    selects its sigmoid-gate variant, retaining fp32 accumulation without
    packing the row-strided gate projection.
    """

    def _postprocess_gdn_output(
        self,
        attn_out: torch.Tensor,
        z: torch.Tensor,
        all_reduce_params: Optional[AllReduceParams] = None,
    ) -> torch.Tensor:
        out = rms_norm_gated_token_major(
            attn_out.reshape(-1, self.head_v_dim),
            z,
            self.norm.weight,
            self.norm.eps,
            gate_activation="sigmoid",
        ).reshape(-1, self.value_dim_per_tp)
        return self.out_proj(out, all_reduce_params=all_reduce_params)


class Qwen4ExpAttention(Qwen3Attention):
    """Qwen4-Exp full-attention (QSA) module.

    Reuses the Qwen3 QK-norm attention stack for projection, partial RoPE,
    output gating, and output projection. This module owns the QSA indexer
    (a checkpoint-defined submodule); the registered QSA sparse hook drives
    the compressed index cache and exact paged sparse-GQA path.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        layer_idx: int,
        *,
        reduce_output: bool = False,
    ) -> None:
        super().__init__(
            model_config,
            layer_idx=layer_idx,
            fuse_qk_norm_rope=True,
            attn_output_gate=True,
            use_gemma_rms_norm=True,
            reduce_output=reduce_output,
        )
        # Enable the fused split-gate + Gemma qk-norm + RoPE kernel (matches
        # Qwen3Next's full-attention path).
        self._fuse_qk_norm_rope_gate = True

        # The indexer carries checkpoint weights, so it has to be a submodule
        # of this nn.Module rather than of the (plain-object) attention
        # backend.  Building it here keeps `skip_create_weights_in_init`
        # sourced from the model config instead of an extra Attention field.
        # Layers configured without sparse attention stay dense and simply
        # never get an indexer (see `is_qsa`).
        if self.sparse_attn_hooks is not None:
            params = self.sparse_params
            if not isinstance(params, QSASparseParams):
                raise TypeError(
                    f"Qwen4ExpAttention requires QSASparseParams, got {type(params).__name__}"
                )
            self.indexer = QSAIndexer(
                self,
                params,
                skip_create_weights_in_init=model_config.skip_create_weights_in_init,
            )

    def forward(
        self,
        position_ids: Optional[torch.IntTensor],
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs,
    ) -> torch.Tensor:
        """Forward the pre-projection inputs required by the QSA indexer."""
        return super().forward(
            position_ids=position_ids,
            hidden_states=hidden_states,
            attn_metadata=attn_metadata,
            qsa_index_hidden_states=hidden_states,
            qsa_position_ids=position_ids,
            **kwargs,
        )

    @property
    def is_qsa(self) -> bool:
        """Whether this layer carries a QSA compressed sparse indexer."""
        return getattr(self, "indexer", None) is not None


class Qwen4ExpDecoderLayer(DecoderLayer):
    """A single Qwen4-Exp decoder layer (linear GDN **or** full QSA attention).

    The mixer is selected by ``layer_type``; everything else — the two
    Hyper-Connection blocks, the routed+shared MoE, and (at the PLE layer) the
    n-gram short-conv side path — is shared. The residual bundle is threaded as
    ``[num_tokens, hc_count * hidden_size]`` and the block's tensor-parallel
    all-reduce is placed **between the mixer and ``combine``**, so the
    replicated Hyper-Connection weights see the reduced block output.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        layer_idx: int,
        aux_stream: torch.cuda.Stream,
        layer_type: str,
        is_ple_layer: bool,
        ple_layer_index: int = 0,
    ):
        super().__init__()
        config = model_config.pretrained_config
        dtype = config.torch_dtype
        self.model_config = model_config
        self.mapping = model_config.mapping
        self.layer_idx = layer_idx
        self.layer_type = layer_type
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.hc_dim = self.hc_count * self.hidden_size

        if layer_type == "linear_attention":
            self.linear_attn = Qwen4ExpGatedDeltaNet(model_config, aux_stream, layer_idx)
        elif layer_type == "full_attention":
            # reduce_output=False: the layer's attn_tp_all_reduce (below) owns the
            # tensor-parallel reduction before the Hyper-Connection combine.
            self.self_attn = Qwen4ExpAttention(
                model_config,
                layer_idx=layer_idx,
                reduce_output=False,
            )
        else:
            raise ValueError(f"Unsupported Qwen4-Exp layer type: {layer_type!r}")

        # Reuse the Qwen3-Next routed and shared-expert implementation; the
        # selected MoE backend and routing dimensions come from ModelConfig.
        self.mlp = Qwen3NextSparseMoeBlock(model_config, aux_stream, layer_idx=layer_idx)

        self.attn_hyper_connection = Qwen4ExpHyperConnection.from_config(
            config,
            use_mix=True,
            use_combine=True,
            dtype=dtype,
            mapping=model_config.mapping,
            use_cute_dsl_bf16_gemm=model_config.use_cute_dsl_bf16_gemm,
        )
        self.mlp_hyper_connection = Qwen4ExpHyperConnection.from_config(
            config,
            use_mix=True,
            use_combine=True,
            dtype=dtype,
            mapping=model_config.mapping,
            use_cute_dsl_bf16_gemm=model_config.use_cute_dsl_bf16_gemm,
        )

        self.ple: Optional[Qwen4ExpPLE] = None
        if is_ple_layer:
            self.ple = Qwen4ExpPLE(
                config,
                dtype=dtype,
                ple_layer_index=ple_layer_index,
                layer_id=layer_idx,
                mapping=model_config.mapping,
            )

        self.enable_tp_output_reduction = _qwen4_exp_tp_output_reduction_enabled(self.mapping)
        self.attn_allreduce = (
            AllReduce(
                mapping=model_config.mapping, strategy=model_config.allreduce_strategy, dtype=dtype
            )
            if self.enable_tp_output_reduction
            else None
        )

    def forward(
        self,
        position_ids: torch.IntTensor,
        hidden_states: Optional[torch.Tensor],
        attn_metadata: AttentionMetadata,
        mamba_metadata: Optional[Mamba2Metadata] = None,
        ple_state: Optional[tuple] = None,
        spec_metadata=None,
        lora_params: Optional[dict] = None,
        pending_combine: Optional[_PendingCombine] = None,
        defer_combine: bool = False,
        **kwargs,
    ) -> tuple[Optional[torch.Tensor], Optional[_PendingCombine]]:
        """Run one decoder layer, returning ``(bundle, pending_combine)``.

        ``pending_combine`` carries a preceding layer's MoE output and residual
        state whose Hyper-Connection combine has been deferred so it can be
        fused with this layer's grouped norm; exactly one of the two returned
        values is ``None``. A layer that defers does not materialize the
        residual bundle, so its caller must feed the pending state to the next
        layer rather than reading ``hidden_states``.
        """
        if pending_combine is not None:
            # The preceding layer's MoE combine and this layer's grouped norm
            # form one exact fusion boundary, the same one combine_and_mix
            # already exploits between attention and MLP.
            block_output, previous_residual = pending_combine
            if isinstance(block_output, _DeferredSharedExpertFinalize):
                hidden_states, mixed, residual = (
                    self.attn_hyper_connection.combine_deferred_moe_and_mix(
                        block_output.routed_output,
                        block_output.shared_output,
                        block_output.shared_gate_logits,
                        previous_residual,
                    )
                )
            else:
                hidden_states, mixed, residual = self.attn_hyper_connection.combine_and_mix(
                    block_output,
                    previous_residual,
                )
        else:
            # Expand a token embedding into the configured Hyper-Connection
            # residual streams. Later layers already receive the widened bundle.
            if hidden_states.shape[-1] != self.hc_dim:
                if hidden_states.shape[-1] != self.hidden_size:
                    raise ValueError(
                        f"Qwen4-Exp layer {self.layer_idx} expected a "
                        f"{self.hidden_size}-wide embedding or {self.hc_dim}-wide "
                        f"bundle, got {hidden_states.shape[-1]}"
                    )
                hidden_states = torch.cat([hidden_states] * self.hc_count, dim=-1)

            # PLE n-gram short-conv side path, injected into the bundle before mix.
            if self.ple is not None and ple_state is not None:
                ple_meta, conv_state, ngram_context, speculative_record = ple_state
                hidden_states = hidden_states + self.ple(
                    hidden_states, ple_meta, conv_state, ngram_context, speculative_record
                )

            # Attention block: mix -> mixer -> attn_tp_all_reduce -> combine.
            mixed, residual = self.attn_hyper_connection.mix(hidden_states)
        no_reduce = AllReduceParams(enable_allreduce=False)
        if self.layer_type == "linear_attention":
            attn_out = self.linear_attn(
                mixed,
                attn_metadata,
                mamba_metadata,
                spec_metadata=spec_metadata,
                all_reduce_params=no_reduce,
            )
        else:
            attn_out = self.self_attn(
                position_ids=position_ids,
                hidden_states=mixed,
                attn_metadata=attn_metadata,
                all_reduce_params=no_reduce,
                lora_params=lora_params,
            )
        if self.attn_allreduce is not None:
            attn_out = self.attn_allreduce(attn_out)
        # The attention combine and MLP grouped norm form one exact fusion
        # boundary: no PLE update or collective intervenes between them.
        hidden_states, mixed, residual = self.mlp_hyper_connection.combine_and_mix(
            attn_out, residual
        )

        # Materialize the routed plus gated shared-expert result before the HC
        # combine injects it into the residual streams.
        moe_out = self.mlp(
            mixed,
            attn_metadata,
            all_reduce_params=AllReduceParams(enable_allreduce=self.enable_tp_output_reduction),
            lora_params=lora_params,
            # The next layer's attn_hyper_connection consumes these operands;
            # it re-checks eligibility and falls back on its own.
            defer_shared_expert_finalize=(
                defer_combine and self.mlp_hyper_connection.can_fuse_deferred_moe(mixed)
            ),
        )
        if defer_combine:
            return None, (moe_out, residual)
        return self.mlp_hyper_connection.combine(moe_out, residual), None

    def skip_forward(
        self,
        position_ids: torch.IntTensor,
        hidden_states: Optional[torch.Tensor],
        attn_metadata: AttentionMetadata,
        pending_combine: Optional[_PendingCombine] = None,
        **kwargs,
    ) -> tuple[Optional[torch.Tensor], Optional[_PendingCombine]]:
        """Pipeline-parallel no-op, in this layer's two-value return contract."""
        return hidden_states, pending_combine


class Qwen4ExpModel(DecoderModel):
    """Qwen4-Exp hybrid text decoder stack.

    Carries the 4-stream Hyper-Connection residual bundle across a hybrid stack
    of Gated-DeltaNet linear layers and QSA full-attention layers and injects the
    PLE side path at its configured layer. The widened bundle is returned so a
    recurrent MTP layer can consume the target state; the logits processor owns
    the final ``hyper_connection_mixer.mix`` before the untied ``lm_head``.
    """

    def __init__(self, model_config: ModelConfig[PretrainedConfig]):
        super().__init__(model_config)
        config = model_config.pretrained_config
        dtype = config.torch_dtype

        aux_stream_list = [torch.cuda.Stream() for _ in range(4)]
        self.aux_stream_dict = {
            AuxStreamType.Attention: aux_stream_list[0],
            AuxStreamType.MoeShared: aux_stream_list[0],
            AuxStreamType.MoeChunkingOverlap: aux_stream_list[1],
            AuxStreamType.MoeBalancer: aux_stream_list[2],
            AuxStreamType.MoeOutputMemset: aux_stream_list[3],
        }
        self.aux_stream = self.aux_stream_dict[AuxStreamType.Attention]
        self.preload_weight_modules = []
        if model_config.moe_backend == "TRTLLM":
            self.preload_weight_modules = ["experts", "routing_method", "all_reduce"]

        # Replicate embeddings for attention-DP; otherwise use the normal
        # vocabulary-parallel embedding path.
        if model_config.mapping.enable_attention_dp:
            self.embed_tokens = Embedding(config.vocab_size, config.hidden_size, dtype=dtype)
        else:
            self.embed_tokens = Embedding(
                config.vocab_size,
                config.hidden_size,
                dtype=dtype,
                mapping=model_config.mapping,
                tensor_parallel_mode=TensorParallelMode.COLUMN,
                gather_output=True,
            )

        layer_types = get_qwen3_hybrid_layer_types(config)
        ple_layer_mask = get_qwen4_exp_ple_layer_mask(config)
        _validate_qwen4_exp_runtime_config(config, layer_types, ple_layer_mask)
        # PLE embedding tables are indexed by a per-PLE-layer index (0-based over
        # the sorted ple_layer_ids), matching the checkpoint hashing seed.
        ple_layer_ids_sorted = sorted(set(getattr(config, "ple_layer_ids", None) or []))
        ple_layer_index_of = {(abs_id - 1): idx for idx, abs_id in enumerate(ple_layer_ids_sorted)}
        self.layers = nn.ModuleList(
            [
                Qwen4ExpDecoderLayer(
                    model_config,
                    layer_idx,
                    self.aux_stream,
                    layer_types[layer_idx],
                    is_ple_layer=ple_layer_mask[layer_idx],
                    ple_layer_index=ple_layer_index_of.get(layer_idx, 0),
                )
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.num_hidden_layers = config.num_hidden_layers
        self.hc_dim = config.hc_count * config.hidden_size
        self.ple_layer_mask = ple_layer_mask
        self.ple_layer_index = next(
            (layer_idx for layer_idx, enabled in enumerate(ple_layer_mask) if enabled), None
        )
        self.has_ple = self.ple_layer_index is not None
        # A layer defers its MoE Hyper-Connection combine to the next layer's
        # grouped norm, which fuses the two into one kernel. The last layer must
        # materialize the bundle for the caller, and a PLE layer injects its side
        # path into the bundle before norming, so neither can consume a deferral.
        # Under pipeline parallelism the layers between stage boundaries are
        # replaced by no-ops, which leaves no successor to consume a deferral.
        can_defer = not model_config.mapping.has_pp()
        self.defer_combine_mask = [
            can_defer
            and layer_idx + 1 < self.num_hidden_layers
            and not ple_layer_mask[layer_idx + 1]
            for layer_idx in range(self.num_hidden_layers)
        ]
        # `eos_token_id` is not a declared `PretrainedConfig` field and
        # `Qwen3NextConfig` leaves it None, so both the probe and the `or 0`
        # are load-bearing. It only seeds the n-gram context padding.
        self.eos_token_id = int(getattr(config, "eos_token_id", 0) or 0)

        # Fallback per-slot PLE recurrent state (short-conv state + n-gram
        # context) for harnesses WITHOUT a cache manager. At checkpoint scale the
        # authoritative pools are owned by **KVCacheManagerV2** and read via
        # ``kv_cache_manager.ple_layer_cache``; these model-owned
        # tensors are only the no-cache-manager fallback (unit tests). Lazily
        # allocated to the cache slot count and carried in place across the
        # prefill->decode boundary, mirroring the GDN conv/ssm per-slot pools and
        # indexed by the SAME mamba ``state_indices`` (see ``_prepare_ple_state``).
        # Shapes match the model-owned ``extract_qwen4_exp_ple_cache_params``.
        # (conv_state_shape / ngram_context_len).
        self._ple_conv_state: Optional[torch.Tensor] = None
        self._ple_ngram_context: Optional[torch.Tensor] = None
        # Verification candidates of pools the model does not get from a cache manager.
        self._ple_speculative_record = PLESpeculativeRecord()

        # The final Hyper-Connection mixer IS the last norm (use_combine=False);
        # there is no separate final RMSNorm.
        self.hyper_connection_mixer = Qwen4ExpHyperConnection.from_config(
            config,
            use_mix=True,
            use_combine=False,
            dtype=dtype,
            mapping=model_config.mapping,
            use_cute_dsl_bf16_gemm=model_config.use_cute_dsl_bf16_gemm,
        )

    def __pp_init__(self) -> None:
        """Assign the checkpoint-defined final mixer to the last PP stage."""
        super().__pp_init__()
        if self.model_config.mapping.has_pp():
            if not self.model_config.mapping.is_last_pp_rank():
                remove_weights(self.hyper_connection_mixer)
            self.ple_layer_index = next(
                (
                    layer_idx
                    for layer_idx, layer in enumerate(self.layers[: self.num_hidden_layers])
                    if layer.ple is not None and not getattr(layer.ple, "_weights_removed", False)
                ),
                None,
            )
            self.has_ple = self.ple_layer_index is not None

    def _ensure_ple_pools(self, ple_module, num_slots: int, device: torch.device) -> tuple:
        """Lazily allocate / grow the persistent per-slot PLE recurrent-state
        pools so they cover ``num_slots`` cache slots, preserving existing state
        on growth. Returns ``(conv_state, ngram_context)``.

        conv_state: ``[num_slots, conv_channels, short_conv_state_len]`` (init 0);
        ngram_context: ``[num_slots, ngram_size - 1]`` int64 (init eos). Both are
        indexed in place by the mamba ``state_indices`` (mamba-style), so the PLE
        short conv + n-gram context carry across the prefill->decode boundary.
        """
        conv = self._ple_conv_state
        ctx = self._ple_ngram_context
        have = 0 if conv is None else conv.shape[0]
        if conv is not None and have >= num_slots and conv.device == device:
            return conv, ctx
        new_conv = torch.zeros(
            (num_slots, *ple_module.conv_state_shape), device=device, dtype=self.dtype
        )
        new_ctx = torch.full(
            (num_slots, ple_module.ngram_context_len),
            self.eos_token_id,
            device=device,
            dtype=torch.long,
        )
        # Preserve carried state for slots that already existed (growth path).
        if conv is not None and have:
            keep = min(have, num_slots)
            new_conv[:keep] = conv[:keep].to(device=device)
            new_ctx[:keep] = ctx[:keep].to(device=device)
        self._ple_conv_state = new_conv
        self._ple_ngram_context = new_ctx
        return new_conv, new_ctx

    def _prepare_ple_state(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.Tensor,
        mamba_metadata: Optional[Mamba2Metadata],
        spec_metadata: Optional[SpecMetadata],
    ) -> Optional[tuple]:
        """Build the PLE per-forward metadata + advance its recurrent-state pools.

        The n-gram context and short-conv state persist across the prefill->decode
        boundary, indexed by the SAME per-sequence mamba ``state_indices`` as the
        GDN conv/ssm state, and are advanced in place by :meth:`Qwen4ExpPLE.forward`.
        At checkpoint scale the pools are owned by **KVCacheManagerV2** and read via
        ``attn_metadata.kv_cache_manager.ple_layer_cache``; a
        harness without a cache manager falls back to persistent model-owned pools
        (``_ple_conv_state`` / ``_ple_ngram_context``). Both paths are **host-sync
        free** on the decode path (no ``int(state_indices.max().item())``) so the
        overlap scheduler and CUDA-graph capture see no host-device sync.

        A newly-starting sequence's slot is reset to the fresh state (conv 0,
        n-gram context eos) before the PLE module reads it — exactly as the mamba
        cache treats a reused conv/ssm slot as empty via ``has_initial_states`` —
        so a reused slot never leaks a prior sequence's state.
        """
        if not self.has_ple:
            return None
        ple_layer_idx = self.ple_layer_index
        if ple_layer_idx is None:
            raise RuntimeError("PLE state preparation requires a local PLE layer")
        ple_module = self.layers[ple_layer_idx].ple

        input_ids = input_ids.reshape(-1)
        device = input_ids.device
        num_contexts = attn_metadata.num_contexts
        num_seq = attn_metadata.num_seqs
        use_spec_decoding = (
            spec_metadata is not None and getattr(spec_metadata, "runtime_draft_len", 0) > 0
        )
        is_decode = num_contexts == 0 and not use_spec_decoding

        # ``num_seq`` (one new token per sequence on decode) is derived from the
        # device-side, static-shape ``input_ids`` on the decode path rather than
        # copying ``attn_metadata.seq_lens`` host->device. ``PLEMetadata.build``
        # ignores ``seq_lens`` on decode (it reconstructs the layout from
        # ``input_ids``), so no decode information is lost. Prefill reuses the
        # device mirror already owned by attention metadata below.
        uniform_row_width = None
        sequence_lengths = None
        if is_decode:
            input_ids = input_ids[:num_seq]
            seq_lens = None
        elif use_spec_decoding and num_contexts == 0:
            # A target verification row contains one golden token followed by
            # ``runtime_draft_len`` proposals. Use this static layout during
            # CUDA graph capture instead of reading lengths back to the host.
            uniform_row_width = int(spec_metadata.runtime_draft_len) + 1
            semantic_tokens = num_seq * uniform_row_width
            input_ids = input_ids[:semantic_tokens]
            seq_lens = torch.full((num_seq,), uniform_row_width, device=device, dtype=torch.long)
        else:
            sequence_lengths = [int(length) for length in attn_metadata.seq_lens[:num_seq]]
            semantic_tokens = sum(sequence_lengths)
            input_ids = input_ids[:semantic_tokens]
            # Attention metadata already staged these query lengths in pinned
            # memory and copied them asynchronously. Reuse its device mirror:
            # rebuilding a CUDA tensor from the Python list here introduces a
            # pageable H2D copy and synchronizes every mixed-IFB prefill step.
            seq_lens_cuda = attn_metadata.seq_lens_cuda
            if seq_lens_cuda is None:
                seq_lens = torch.tensor(sequence_lengths, device=device, dtype=torch.long)
            else:
                seq_lens = seq_lens_cuda[:num_seq]

        state_indices = None
        if (
            mamba_metadata is not None
            and getattr(mamba_metadata, "state_indices", None) is not None
        ):
            # Mamba metadata refreshes this int64 mirror once per step for
            # consumers that index recurrent-state pools. Reusing it avoids a
            # redundant int32-to-int64 conversion in the PLE side path.
            state_indices_long = getattr(mamba_metadata, "state_indices_long", None)
            if state_indices_long is not None and state_indices_long.shape[0] >= num_seq:
                state_indices = state_indices_long[:num_seq]
            else:
                state_indices = mamba_metadata.state_indices[:num_seq].to(
                    device=device, dtype=torch.long
                )
        if state_indices is None:
            state_indices = torch.arange(num_seq, device=device, dtype=torch.long)

        if seq_lens is None:
            # Decode placeholder: ``PLEMetadata.build`` never reads ``seq_lens`` on
            # the decode path (each sequence contributes exactly one token). A
            # device-side ones tensor keeps the call host-sync free.
            seq_lens = state_indices.new_ones(num_seq)

        ple_meta = PLEMetadata.build(
            input_ids,
            seq_lens,
            state_indices,
            is_decode=is_decode,
            eos_token_id=self.eos_token_id,
            physical_tokens=attn_metadata.num_tokens,
            num_contexts=num_contexts,
            use_spec_decoding=use_spec_decoding,
            uniform_row_width=uniform_row_width,
            host_seq_lens=sequence_lengths if not is_decode and uniform_row_width is None else None,
            all_rank_num_tokens=attn_metadata.all_rank_num_tokens,
            is_cuda_graph=attn_metadata.is_cuda_graph,
        )

        conv_state, ngram_context, speculative_record = self._resolve_ple_pools(
            attn_metadata, ple_module, ple_layer_idx, num_seq, device
        )

        # Reset the slots of sequences STARTING this forward (fresh prefill, no
        # prior recurrent state); this is a no-op on the decode path
        # (num_contexts == 0). Context requests are the first ``num_contexts``
        # sequences; honour ``has_initial_states`` when the mamba metadata
        # exposes it (chunked-prefill continuations keep their state), else reset
        # every context slot (no chunked prefill here).
        if num_contexts > 0:
            ctx_slots = state_indices[:num_contexts]
            has_init = getattr(mamba_metadata, "has_initial_states", None)
            if has_init is not None:
                has_init = has_init[:num_contexts].to(device=device, dtype=torch.bool)
                # Keep the update fixed-shape. Boolean-indexing ``ctx_slots``
                # launches ``nonzero`` to determine a dynamic result size and
                # synchronizes the host once per mixed-IFB prefill iteration.
                conv_rows = conv_state.index_select(0, ctx_slots)
                conv_rows.masked_fill_((~has_init).view(-1, *([1] * (conv_rows.ndim - 1))), 0)
                conv_state.index_copy_(0, ctx_slots, conv_rows)

                context_rows = ngram_context.index_select(0, ctx_slots)
                context_rows.masked_fill_(
                    (~has_init).view(-1, *([1] * (context_rows.ndim - 1))),
                    self.eos_token_id,
                )
                ngram_context.index_copy_(0, ctx_slots, context_rows)
            else:
                conv_state.index_fill_(0, ctx_slots, 0)
                ngram_context.index_fill_(0, ctx_slots, self.eos_token_id)

        # Surface the resolved pools on metadata so graph capture and the
        # decoder layer observe the same tensors.
        # The cache-manager branch below is checked first each forward, so this
        # write never shadows the authoritative KVCacheManagerV2-owned pools.
        attn_metadata.qwen4_exp_ple_state = {ple_layer_idx: (conv_state, ngram_context)}
        return ple_meta, conv_state, ngram_context, speculative_record

    def _resolve_ple_pools(
        self,
        attn_metadata: AttentionMetadata,
        ple_module,
        ple_layer_idx: int,
        num_seq: int,
        device: torch.device,
    ) -> tuple:
        """Resolve the PLE (short-conv-state, n-gram-context) pools for a forward.

        The third value is the record verification candidates go to: the cache
        manager's for its pools, the model's own for the other two. Only the
        cache manager's is committed on acceptance, and it is None when that
        manager's acceptance commits no PLE state. Nothing in the runtime
        commits the model's own: a harness that owns the other pools commits
        the record ``_prepare_ple_state`` returns.

        Priority (all host-sync-free):
          1. **KVCacheManagerV2-owned pools** (serving runtime) —
             exposed via ``attn_metadata.kv_cache_manager.ple_layer_cache``.
          2. **Explicitly-provided pools** — ``attn_metadata.qwen4_exp_ple_state``
             set by a unit-test harness that owns its own state tensors.
          3. **Persistent model-owned pools** — no cache manager present; sized to
             the cache slot capacity exposed by ``attn_metadata`` (never
             ``int(state_indices.max().item())``, so no host-device sync).
        """
        kv_cache_manager: "Qwen4ExpHybridCacheManager | None" = attn_metadata.kv_cache_manager
        if kv_cache_manager is not None:
            if not hasattr(kv_cache_manager, "ple_layer_cache"):
                raise RuntimeError("Qwen4-Exp PLE requires cache-manager-owned recurrent pools")
            pools = kv_cache_manager.ple_layer_cache(ple_layer_idx)
            if pools is None:
                raise RuntimeError(f"PLE cache pools are unavailable for layer {ple_layer_idx}")
            conv_state, ngram_context = pools
            self._assert_ple_pool_shape(conv_state, ngram_context, ple_module)
            record = kv_cache_manager.ple_speculative_record(ple_layer_idx)
            return conv_state, ngram_context, record

        provided = getattr(attn_metadata, "qwen4_exp_ple_state", None)
        if isinstance(provided, dict) and ple_layer_idx in provided:
            conv_state, ngram_context = provided[ple_layer_idx]
            self._assert_ple_pool_shape(conv_state, ngram_context, ple_module)
            return conv_state, ngram_context, self._ple_speculative_record

        max_slots = int(attn_metadata.max_num_requests or 0)
        needed = max(max_slots, num_seq, 1)
        conv_state, ngram_context = self._ensure_ple_pools(ple_module, needed, device)
        return conv_state, ngram_context, self._ple_speculative_record

    @staticmethod
    def _assert_ple_pool_shape(
        conv_state: torch.Tensor, ngram_context: torch.Tensor, ple_module
    ) -> None:
        """Static shape guard (no host sync) so a config/module drift between the
        cache-manager pool and the PLE module is a loud error, not silent-wrong."""
        expected_conv = tuple(ple_module.conv_state_shape)
        if tuple(conv_state.shape[1:]) != expected_conv:
            raise ValueError(
                f"PLE short-conv pool per-slot shape {tuple(conv_state.shape[1:])}"
                f" != module.conv_state_shape {expected_conv}"
            )
        if ngram_context.shape[1] != ple_module.ngram_context_len:
            raise ValueError(
                f"PLE n-gram-context width {ngram_context.shape[1]} != "
                f"module.ngram_context_len {ple_module.ngram_context_len}"
            )
        if conv_state.shape[0] != ngram_context.shape[0]:
            raise ValueError(
                f"PLE pool slot counts differ: conv {conv_state.shape[0]} vs "
                f"n-gram {ngram_context.shape[0]}"
            )

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        orig_input_ids: Optional[torch.IntTensor] = None,
        spec_metadata=None,
        lora_params: Optional[dict] = None,
        **kwargs,
    ) -> torch.Tensor:
        """Run the text stack while preserving token IDs for PLE state updates."""
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the "
                "same time, and must specify either one"
            )

        mamba_metadata = gdn_metadata_for_batch(attn_metadata)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        mapping = self.model_config.mapping
        if mapping.has_pp() and not mapping.is_first_pp_rank():
            # The preceding stage sends the widened Hyper-Connection bundle.
            hidden_states = inputs_embeds.new_empty(inputs_embeds.shape[0], self.hc_dim)
        else:
            hidden_states = inputs_embeds

        # Multimodal wrappers replace input_ids with fused inputs_embeds but
        # preserve the original token IDs for token-dependent side paths.
        ple_input_ids = input_ids if input_ids is not None else orig_input_ids
        if self.has_ple and ple_input_ids is None:
            raise ValueError(
                "Qwen4-Exp PLE requires original token IDs when inputs_embeds are provided"
            )
        ple_state = (
            self._prepare_ple_state(attn_metadata, ple_input_ids, mamba_metadata, spec_metadata)
            if ple_input_ids is not None
            else None
        )
        prefetched_ple_module = None
        if ple_state is not None:
            ple_layer_idx = self.ple_layer_index
            if ple_layer_idx is None:
                raise RuntimeError("PLE state was prepared on a rank without a PLE layer")
            ple_meta, _, ngram_context, _ = ple_state
            ple_module = self.layers[ple_layer_idx].ple
            if ple_module is None:
                raise RuntimeError("PLE layer mask resolved to a layer without a PLE module")
            ple_module.start_prefetch(ple_meta, ngram_context)
            prefetched_ple_module = ple_module
        pending_combine = None
        try:
            for layer_idx, decoder_layer in enumerate(self.layers[: self.num_hidden_layers]):
                hidden_states, pending_combine = decoder_layer(
                    position_ids=position_ids,
                    hidden_states=hidden_states,
                    attn_metadata=attn_metadata,
                    mamba_metadata=mamba_metadata,
                    ple_state=ple_state if self.ple_layer_mask[layer_idx] else None,
                    spec_metadata=spec_metadata,
                    lora_params=lora_params,
                    pending_combine=pending_combine,
                    defer_combine=self.defer_combine_mask[layer_idx],
                )
        except Exception:
            # `start_prefetch` leaves an async host->device copy in flight that
            # only the PLE layer consumes. If any layer raises before that
            # layer runs, the copy would still be pending on the next forward
            # and would land in a reused buffer. The handler is broad because
            # the failure mode is the same whatever went wrong; it releases the
            # prefetch and re-raises without swallowing the error.
            if prefetched_ple_module is not None:
                prefetched_ple_module.abort_prefetch()
            raise
        if pending_combine is not None:
            raise RuntimeError("the last decoder layer must materialize the residual bundle")

        # Preserve the widened bundle for both the next PP stage and the
        # optional recurrent MTP layer. Qwen4ExpLogitsProcessor owns the final
        # Hyper-Connection collapse on the last PP stage.
        return hidden_states


class Qwen4ExpLogitsProcessor(nn.Module):
    """Collapse the target residual bundle before the language head."""

    def __init__(
        self,
        model_config: ModelConfig[PretrainedConfig],
        hyper_connection_mixer: Qwen4ExpHyperConnection,
        *,
        owns_mixer: bool = False,
    ) -> None:
        """Wrap the final Hyper-Connection mixer used before the language head.

        `owns_mixer` distinguishes the two callers. The target head is handed
        the decoder's own mixer and must only borrow it: assigning through
        `nn.Module.__setattr__` would register the same module a second time,
        so its parameters would appear twice in `named_parameters()` and the
        weight loader would visit them under two names. `object.__setattr__`
        stores a plain reference that stays out of `_modules` while keeping a
        single attribute name for both cases. The MTP head instead builds its
        own mixer from its own checkpoint tensors, so there it is registered
        normally.
        """
        super().__init__()
        self.model_config = model_config
        self.hc_count = model_config.pretrained_config.hc_count
        self.hidden_size = model_config.pretrained_config.hidden_size
        if owns_mixer:
            self.hyper_connection_mixer = hyper_connection_mixer
        else:
            object.__setattr__(self, "hyper_connection_mixer", hyper_connection_mixer)

    def _collapse(self, hidden_states: torch.Tensor) -> torch.Tensor:
        expected = self.hc_count * self.hidden_size
        if hidden_states.shape[-1] != expected:
            raise ValueError(
                "Qwen4-Exp logits processor received an invalid residual width: "
                f"expected {expected}, got {hidden_states.shape[-1]}"
            )
        return self.hyper_connection_mixer.mix(hidden_states)[0]

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head: nn.Module,
        attn_metadata: AttentionMetadata,
        return_context_logits: bool = False,
        *,
        keep_lm_head_dtype: bool = False,
    ) -> torch.Tensor:
        """Logits as fp32, or in the LM head's dtype with ``keep_lm_head_dtype``."""
        if not self.model_config.mapping.is_last_pp_rank():
            logits = lm_head(hidden_states)
            return logits if keep_lm_head_dtype else logits.float()
        if not return_context_logits:
            if attn_metadata is not None:
                last_tokens = torch.cumsum(attn_metadata.seq_lens_cuda, dim=0, dtype=torch.long) - 1
                hidden_states = hidden_states[last_tokens]
            else:
                hidden_states = hidden_states[-1]
        logits = lm_head(self._collapse(hidden_states))
        return logits if keep_lm_head_dtype else logits.float()


class Qwen4ExpMTPHead(Qwen4ExpLogitsProcessor):
    """Draft language head with its own checkpoint-defined final mixer."""

    def __init__(self, model_config: ModelConfig[PretrainedConfig]) -> None:
        config = model_config.pretrained_config
        hyper_connection_mixer = Qwen4ExpHyperConnection.from_config(
            config,
            use_mix=True,
            use_combine=False,
            dtype=config.torch_dtype,
            mapping=model_config.mapping,
            use_cute_dsl_bf16_gemm=model_config.use_cute_dsl_bf16_gemm,
        )
        super().__init__(model_config, hyper_connection_mixer, owns_mixer=True)
        self.mapping_lm_head_tp = None

    def _prepare_hidden_states(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        return_context_logits: bool,
    ) -> torch.Tensor:
        """Select request rows and collapse the Hyper-Connection streams."""
        if not return_context_logits:
            if attn_metadata is not None:
                last_tokens = torch.cumsum(attn_metadata.seq_lens_cuda, dim=0, dtype=torch.long) - 1
                hidden_states = hidden_states[last_tokens]
            else:
                hidden_states = hidden_states[-1].unsqueeze(0)
        return self._collapse(hidden_states)

    def forward_local_full_vocab(
        self,
        hidden_states: torch.Tensor,
        lm_head: nn.Module,
        attn_metadata: AttentionMetadata,
        return_context_logits: bool = False,
    ) -> torch.Tensor:
        """Produce local full-vocabulary logits for advanced MTP sampling.

        ADP rejection sampling cannot use the row-stacked, vocabulary-sharded
        LM-head-TP fast path.  The dense LM-head weight is replicated in ADP,
        but Qwen4-Exp must still apply its checkpoint-defined final
        Hyper-Connection mixer before that local projection.
        """
        hidden_states = self._prepare_hidden_states(
            hidden_states, attn_metadata, return_context_logits
        )
        return lm_head(hidden_states)

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head: nn.Module,
        attn_metadata: AttentionMetadata,
        return_context_logits: bool = False,
    ) -> torch.Tensor:
        hidden_states = self._prepare_hidden_states(
            hidden_states, attn_metadata, return_context_logits
        )
        mapping = self.model_config.mapping
        enable_lm_head_tp_in_adp = mapping.enable_attention_dp and mapping.enable_lm_head_tp_in_adp
        mapping_lm_head_tp = None
        if enable_lm_head_tp_in_adp:
            mapping_lm_head_tp = create_lm_head_tp_mapping(mapping, hidden_states.shape[0])
            hidden_states = allgather(hidden_states, mapping_lm_head_tp, dim=0)
        # The sampler reads this immediately after the forward. Reset it on
        # every call so a non-ADP request cannot observe an earlier mapping.
        self.mapping_lm_head_tp = mapping_lm_head_tp

        override_gather_output = not mapping.enable_attention_dp or enable_lm_head_tp_in_adp
        previous_gather_output = lm_head.gather_output if override_gather_output else None
        if override_gather_output:
            lm_head.gather_output = False
        try:
            return lm_head(
                hidden_states,
                mapping_lm_head_tp=mapping_lm_head_tp,
                is_spec_decoding_head=True,
            )
        finally:
            if override_gather_output:
                lm_head.gather_output = previous_gather_output


class Qwen4ExpMTP(Qwen4ExpDecoderLayer):
    """One checkpoint MTP layer, replayed recurrently for each draft token."""

    def __init__(
        self,
        model_config: ModelConfig[PretrainedConfig],
        layer_idx: int,
        aux_stream_dict: Dict[AuxStreamType, torch.cuda.Stream],
    ) -> None:
        super().__init__(
            model_config,
            layer_idx,
            aux_stream_dict[AuxStreamType.Attention],
            "full_attention",
            False,
        )
        config = model_config.pretrained_config
        self.pre_fc_norm_embedding = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
            use_gemma=True,
        )
        self.pre_fc_norm_hidden = RMSNorm(
            hidden_size=config.hc_count * config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
            use_gemma=True,
        )
        linear_kwargs = {
            "bias": False,
            "dtype": config.torch_dtype,
            "skip_create_weights_in_init": model_config.skip_create_weights_in_init,
        }
        if model_config.mapping.enable_attention_dp:
            self.fc_embedding = Linear(config.hidden_size, config.hidden_size, **linear_kwargs)
            self.fc_hidden = Linear(config.hidden_size, config.hidden_size, **linear_kwargs)
        else:
            self.fc_embedding = Linear(
                config.hidden_size,
                config.hidden_size,
                tensor_parallel_mode=TensorParallelMode.ROW,
                mapping=model_config.mapping,
                reduce_output=True,
                **linear_kwargs,
            )
            self.fc_hidden = Linear(
                config.hidden_size,
                config.hidden_size,
                tensor_parallel_mode=TensorParallelMode.ROW,
                mapping=model_config.mapping,
                reduce_output=True,
                **linear_kwargs,
            )
        self.aux_stream = aux_stream_dict[AuxStreamType.MoeShared]
        self.event_dict = {
            event_type: torch.cuda.Event() for event_type in (EventType.Main, EventType.MoeShared)
        }
        self.shared_head = Qwen4ExpMTPHead(model_config)

    def forward(
        self,
        input_ids: torch.IntTensor,
        position_ids: torch.IntTensor,
        hidden_states: torch.Tensor,
        embed_tokens: Embedding,
        attn_metadata: AttentionMetadata,
        all_rank_num_tokens: Optional[List[int]] = None,
        spec_metadata: Optional[SpecMetadata] = None,
        **kwargs,
    ) -> torch.Tensor:
        config = self.model_config.pretrained_config

        def norm_embeds() -> torch.Tensor:
            return self.pre_fc_norm_embedding(embed_tokens(input_ids))

        def norm_hidden() -> torch.Tensor:
            return self.pre_fc_norm_hidden(hidden_states)

        inputs_embeds, hidden_states = maybe_execute_in_parallel(
            norm_embeds,
            norm_hidden,
            self.event_dict[EventType.Main],
            self.event_dict[EventType.MoeShared],
            self.aux_stream,
            disable_on_compile=True,
        )
        hidden_states = hidden_states.unflatten(-1, (config.hc_count, config.hidden_size))

        mapping = self.model_config.mapping
        if mapping.tp_size > 1 and not mapping.enable_attention_dp:
            inputs_embeds = torch.chunk(inputs_embeds, mapping.tp_size, dim=-1)[
                mapping.tp_rank
            ].contiguous()
            hidden_states = torch.chunk(hidden_states, mapping.tp_size, dim=-1)[
                mapping.tp_rank
            ].contiguous()

        hidden_states = self.fc_hidden(hidden_states)
        hidden_states = hidden_states + self.fc_embedding(inputs_embeds).unsqueeze(-2)

        previous_all_rank_num_tokens = attn_metadata.all_rank_num_tokens
        if all_rank_num_tokens is not None:
            attn_metadata.all_rank_num_tokens = all_rank_num_tokens
        try:
            # A replayed MTP layer has no successor to defer its combine to.
            hidden_states, _ = super().forward(
                position_ids=position_ids,
                hidden_states=hidden_states.flatten(start_dim=-2),
                attn_metadata=attn_metadata,
                mamba_metadata=attn_metadata.mamba_metadata,
                spec_metadata=spec_metadata,
                **kwargs,
            )
            return hidden_states
        finally:
            attn_metadata.all_rank_num_tokens = previous_all_rank_num_tokens


@register_auto_model("Qwen4ExpForCausalLM")
class Qwen4ExpForCausalLM(SpecDecOneEngineForCausalLM[Qwen4ExpModel, PretrainedConfig]):
    """Qwen4-Exp hybrid text core (arch ``Qwen4ExpForCausalLM``).

    Assembles the :class:`Qwen4ExpModel` decoder stack under an **untied**
    ``lm_head`` (``tie_word_embeddings=False``). Selects **KVCacheManagerV2** for
    the hybrid recurrent-state layout and supports the checkpoint's single
    recurrent one-model MTP layer.
    """

    # The GDN layers' Mamba metadata, whichever cache manager serves the model.
    mamba_metadata_cls = GDNMambaMetadata
    # The context path resets the GDN state for a fresh request.
    resets_recurrent_state_in_context = True

    supports_prompt_embeds = True

    def prompt_embeds_model_inputs(
        self, input_ids: torch.Tensor, embed_rows: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Per-layer n-gram embeddings read ids; embedding rows use their placeholder id."""
        return {"orig_input_ids": input_ids}

    def __init__(self, model_config: ModelConfig[PretrainedConfig]):
        _normalize_qwen35_exclude_modules(model_config)
        _normalize_qwen35_quant_config_dict(model_config)
        spec_config = getattr(model_config, "spec_config", None)
        if spec_config is not None:
            mode = spec_config.spec_dec_mode
            if mode.is_mtp_one_model() and not spec_config.use_dynamic_tree:
                # The checkpoint contains one trained layer, replayed for each draft token.
                setattr(model_config.pretrained_config, "num_nextn_predict_layers", 1)
            elif mode.use_one_engine() or mode.has_spec_drafter():
                if mode.is_mtp_vanilla():
                    reason = (
                        "does not support dynamic trees with vanilla MTP (use_dynamic_tree=True)"
                    )
                else:
                    name = spec_config.decoding_type
                    if mode.is_mtp_eagle_one_model():
                        name = "MTP-Eagle (use_dynamic_tree=True)"
                    reason = f"cannot roll back PLE and QSA state with {name}"
                raise UnsupportedError(
                    f"Qwen4-Exp {reason}. "
                    "Use vanilla MTP or linear MTP-Eagle with use_dynamic_tree=False."
                )
        SpecDecOneEngineForCausalLM.__init__(
            self,
            Qwen4ExpModel(model_config),
            model_config,
        )
        self.logits_processor = Qwen4ExpLogitsProcessor(
            model_config, self.model.hyper_connection_mixer
        )
        self.preload_weight_modules = self.model.preload_weight_modules
        if spec_config is not None and spec_config.spec_dec_mode.is_mtp_one_model():
            self.model.layers.extend(self.draft_model.mtp_layers)

    @classmethod
    def get_model_defaults(cls, llm_args) -> dict:
        """Return defaults for hybrid state and QSA."""
        return {
            # Reuse is safe only with an explicit recurrent-state snapshot
            # policy; leave it opt-in instead of silently using KV-only reuse.
            "kv_cache_config": {"enable_block_reuse": False},
            "sparse_attention_config": {"algorithm": "qsa"},
            # Graph sizes are workload-specific and are provided by deployment
            # recipes. Eager execution remains the safe construction default.
            "cuda_graph_config": None,
        }

    @classmethod
    def get_preferred_kv_cache_manager_version(
        cls, pretrained_config: object | None = None
    ) -> Literal["V2"]:
        """Prefer KV cache manager V2 for the hybrid recurrent-state layout."""
        return "V2"

    @staticmethod
    def get_recurrent_state_spec(
        pretrained_config: Any,
        *,
        quant_config: Optional["QuantConfig"] = None,
    ) -> RecurrentStateSpec:
        """Declare the GDN state of the linear-attention layers and the PLE state.

        The PLE planes belong to the decoder layer that runs PLE; every rank holds them whole.
        """
        params = get_gdn_cache_params(pretrained_config, quant_config=quant_config)
        ple = extract_qwen4_exp_ple_cache_params(pretrained_config)
        extra_planes: dict[int, tuple[StatePlaneSpec, ...]] = {}
        if any(ple.ple_layer_mask):
            ple_planes = (
                StatePlaneSpec(
                    role=PLE_CONV_STATE,
                    shape=(ple.short_conv_channels, ple.short_conv_state_len),
                    dtype=ple.conv_state_dtype,
                ),
                StatePlaneSpec(
                    role=PLE_NGRAM_CONTEXT,
                    shape=(ple.ngram_context_len,),
                    dtype=torch.int64,
                ),
            )
            extra_planes = {
                layer_idx: ple_planes
                for layer_idx, has_ple in enumerate(ple.ple_layer_mask)
                if has_ple
            }
        return recurrent_state_spec_from_mamba_params(
            params,
            conv_sections="q_k_v",
            extra_planes=extra_planes,
        )

    @staticmethod
    def get_recurrent_kv_cache_manager_cls(pretrained_config: Any) -> type:
        """Return the cache manager that holds the GDN state and the PLE state."""
        from ..modules.qwen4_exp.cache_manager import Qwen4ExpHybridCacheManager

        return Qwen4ExpHybridCacheManager

    @staticmethod
    def get_mtp_hidden_size(pretrained_config: Any) -> Optional[int]:
        """Return the flattened hyper-connection hidden width passed to MTP."""
        hidden_size = getattr(pretrained_config, "hidden_size", None)
        if hidden_size is None:
            return None
        return hidden_size * getattr(pretrained_config, "hc_count", 1)

    def load_weights(
        self,
        weights: dict,
        weight_mapper: BaseWeightMapper,
        params_map: Optional[Dict[str, str]] = None,
        allow_partial_loading: bool = False,
    ):
        """Load a Qwen3.8-Flash-Next checkpoint through its text mapper.

        ``Qwen4ExpHfWeightMapper.preprocess_weights`` rewrites the composite
        checkpoint's ``model.language_model.*`` text tensors into this model's
        ``model.*`` tree, including the Gated-DeltaNet, MoE, PLE, and
        Hyper-Connection transformations.
        """
        new_weights = weight_mapper.preprocess_weights(
            weights, allow_partial_loading=allow_partial_loading
        )
        # ``new_weights`` aliases every source tensor ``preprocess_weights`` did
        # not rewrite; releasing the source dict makes those aliases the last
        # reference so the loader can free weights module by module (mirrors
        # Qwen3Next). The PLE n-gram shards were already streamed into the model
        # during preprocessing, so dropping them here releases the source
        # checkpoint shards promptly.
        if hasattr(weights, "clear"):
            weights.clear()
        super().load_weights(
            new_weights,
            weight_mapper=weight_mapper,
            params_map=params_map,
            allow_partial_loading=allow_partial_loading,
        )


_QWEN4_EXP_VL_PLACEHOLDER_METADATA = MultimodalPlaceholderMetadata(
    placeholder_map={
        "image": "<|vision_start|><|image_pad|><|vision_end|>",
        "video": "<|vision_start|><|video_pad|><|vision_end|>",
    },
    placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT,
    placeholders_separator="",
    content_format=ContentFormat.STRING,
)


def _processor_process_images(self: Any, images: Any, **kwargs: Any):
    """Fallback for transformers 5.10 ``ProcessorMixin._process_images``."""
    from transformers.image_utils import make_flat_list_of_images

    processed = self.image_processor(images, **kwargs)
    replacements = (
        [
            self.replace_image_token(processed, image_idx=idx, **kwargs)
            for idx in range(len(make_flat_list_of_images(images)))
        ]
        if getattr(self, "image_token", None) is not None
        else []
    )
    return processed, replacements


def _processor_process_videos(self: Any, videos: Any, **kwargs: Any):
    """Fallback for transformers 5.10 ``ProcessorMixin._process_videos``."""
    from transformers.video_utils import make_batched_videos

    # Keep video_metadata for replace_video_token; the outer processor strips it if requested.
    processed = self.video_processor(videos, **{**kwargs, "return_metadata": True})
    replacements = (
        [
            self.replace_video_token(processed, video_idx=idx, **kwargs)
            for idx in range(len(make_batched_videos(videos)))
        ]
        if getattr(self, "video_token", None) is not None
        else []
    )
    return processed, replacements


# ``ProcessorMixin`` members added in transformers 5.10 that remote checkpoint processors
# (e.g. Qwen4-35B-A3B) call on older releases (repo currently pins transformers==5.5.4).
# Safe to remove once transformers>=5.10 is required.
_PROCESSOR_MIXIN_FALLBACKS: Dict[str, Any] = {
    "skip_tensor_conversion": ["video_metadata", "text_replacement_offsets"],
    "unused_input_names": property(lambda self: []),
    "_process_images": _processor_process_images,
    "_process_videos": _processor_process_videos,
}


def _add_processor_mixin_helpers(processor_cls: type) -> None:
    """Backfill missing transformers 5.10 ``ProcessorMixin`` helpers on a remote processor class.

    Only classes loaded from checkpoint remote code (``transformers_modules.*``) are modified,
    and existing attributes are never overwritten.
    """
    if not processor_cls.__module__.startswith("transformers_modules."):
        return
    for name, member in _PROCESSOR_MIXIN_FALLBACKS.items():
        if not hasattr(processor_cls, name):
            setattr(processor_cls, name, list(member) if isinstance(member, list) else member)


def _has_media_items(value: Any) -> bool:
    """Return whether a multimodal modality payload carries at least one item without truth-testing tensors."""
    if value is None:
        return False
    if isinstance(value, (list, tuple)):
        return len(value) > 0
    return True


class Qwen4ExpInputProcessor(Qwen3VLInputProcessorBase):
    """Qwen3-VL input processor with compatibility shims and native input_ids multimodal support."""

    # Not checked with the multimodal preprocessor cache, so its items are
    # not cached: restore the default of the base.
    split_mm_item_fields = BaseMultimodalInputProcessor.split_mm_item_fields

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _add_processor_mixin_helpers(type(self.processor))
        processor_call = getattr(self.processor, "__call__", None)
        try:
            self._supports_token_id_mm_expansion = (
                callable(processor_call)
                and "input_ids" in inspect.signature(processor_call).parameters
            )
        except (TypeError, ValueError):
            self._supports_token_id_mm_expansion = False

    @property
    def supports_token_id_mm_expansion(self) -> bool:
        return self._supports_token_id_mm_expansion

    @property
    def prefers_native_mm_token_ids(self) -> bool:
        return self._supports_token_id_mm_expansion

    @torch.inference_mode()
    def call_with_token_ids(
        self,
        inputs: TextPrompt,
        sampling_params: SamplingParams,
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        if not self.supports_token_id_mm_expansion:
            return super().call_with_token_ids(inputs, sampling_params)
        prompt_token_ids = list(inputs["prompt_token_ids"])
        mm_data = inputs.get("multi_modal_data") or {}
        if not _has_media_items(mm_data.get("image")) and not _has_media_items(
            mm_data.get("video")
        ):
            if sampling_params is not None and sampling_params.truncate_prompt_tokens is not None:
                prompt_token_ids = prompt_token_ids[-sampling_params.truncate_prompt_tokens :]
            for modality, token_id in (
                ("image", getattr(self.config, "image_token_id", None)),
                ("video", getattr(self.config, "video_token_id", None)),
            ):
                if token_id is not None and token_id in prompt_token_ids:
                    count = prompt_token_ids.count(token_id)
                    raise ValueError(
                        f"got 0 {modality}(s) but input_ids carry {count} {modality} placeholder(s)"
                    )
            return prompt_token_ids, None
        processed = self._preprocess(
            None, mm_data, inputs.get("mm_processor_kwargs") or {}, input_ids=prompt_token_ids
        )
        return self._package_processed_inputs(processed)

    def _attach_multimodal_embeddings_impl(
        self,
        inputs: TextPrompt,
        multimodal_embedding: Dict[str, Any],
        sampling_params: SamplingParams,
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        if inputs.get("prompt_token_ids") is not None and inputs.get("prompt") is None:
            inputs = self._detokenize_to_text_prompt(inputs, sampling_params)
        return super()._attach_multimodal_embeddings_impl(
            inputs, multimodal_embedding, sampling_params
        )


@register_vision_encoder(Qwen3VisionModelBase, vlm_base_model=Qwen3VisionModel)
@register_auto_model("Qwen4ExpForConditionalGeneration")
@register_input_processor(
    Qwen4ExpInputProcessor,
    model_type="qwen4_exp",
    placeholder_metadata=_QWEN4_EXP_VL_PLACEHOLDER_METADATA,
)
@register_input_processor(
    Qwen4ExpInputProcessor,
    model_type="qwen4_moe",
    placeholder_metadata=_QWEN4_EXP_VL_PLACEHOLDER_METADATA,
)
class Qwen4ExpForConditionalGeneration(Qwen3VLModelBase):
    """Composite model using the production Qwen3-VL vision stack."""

    supported_encoder_attention_backends = Qwen3VLModelBase.supported_encoder_attention_backends

    supports_encoder_cache = True
    # The inner decoder's GDN layers read it.
    mamba_metadata_cls = Qwen4ExpForCausalLM.mamba_metadata_cls
    get_recurrent_state_dtype = staticmethod(resolve_text_recurrent_state_dtype)

    @classmethod
    def get_model_defaults(cls, llm_args) -> dict:
        return Qwen4ExpForCausalLM.get_model_defaults(llm_args)

    @classmethod
    def get_preferred_kv_cache_manager_version(
        cls, pretrained_config: object | None = None
    ) -> Literal["V2"]:
        return "V2"

    @staticmethod
    def get_language_model_config(pretrained_config: Any) -> Any:
        """Return the Qwen4-Exp text config nested under ``text_config``."""
        return getattr(pretrained_config, "text_config", None) or pretrained_config

    @staticmethod
    def get_recurrent_state_spec(
        pretrained_config: Any,
        *,
        quant_config: Optional["QuantConfig"] = None,
    ) -> RecurrentStateSpec:
        """Return the text core's declaration, read from ``text_config``."""
        text_config = Qwen4ExpForConditionalGeneration.get_language_model_config(pretrained_config)
        return Qwen4ExpForCausalLM.get_recurrent_state_spec(text_config, quant_config=quant_config)

    @staticmethod
    def get_recurrent_kv_cache_manager_cls(pretrained_config: Any) -> type:
        """Return the text core's cache manager class."""
        text_config = Qwen4ExpForConditionalGeneration.get_language_model_config(pretrained_config)
        return Qwen4ExpForCausalLM.get_recurrent_kv_cache_manager_cls(text_config)

    @staticmethod
    def get_mtp_hidden_size(pretrained_config: Any) -> Optional[int]:
        """Return the text core's MTP hidden width, read from ``text_config``."""
        text_config = Qwen4ExpForConditionalGeneration.get_language_model_config(pretrained_config)
        return Qwen4ExpForCausalLM.get_mtp_hidden_size(text_config)

    def __init__(self, model_config: ModelConfig[PretrainedConfig], *args, **kwargs) -> None:
        kwargs["vision_model_class"] = Qwen3VisionModel
        kwargs["disable_fuse_rope"] = kwargs.get("disable_fuse_rope", False)
        super().__init__(model_config, *args, **kwargs)

    @property
    def multimodal_data_device_paths(self) -> List[str]:
        return [
            "image.pixel_values",
            "video.pixel_values_videos",
            "multimodal_embedding",
            "mrope_config.mrope_position_ids",
            "mrope_config.mrope_position_deltas",
        ]

    @property
    def embedding_dim(self) -> int:
        # PP ranks without the token embedding still need the encoder-output
        # capacity calculation during engine initialization.
        text_config = self.llm.model_config.pretrained_config
        return text_config.hidden_size * (self.deepstack_num_level + 1)

    @property
    def embedding_dtype(self) -> torch.dtype:
        return self.llm.model_config.pretrained_config.torch_dtype

    def load_weights(
        self,
        weights: Dict[str, torch.Tensor],
        weight_mapper: BaseWeightMapper,
        allow_partial_loading: bool = False,
    ) -> None:
        from .checkpoints.hf.qwen4_exp_weight_mapper import Qwen4ExpHfWeightMapper

        if self.mm_encoder is not None:
            self.mm_encoder.load_weights(weights, allow_partial_loading=allow_partial_loading)
        if not isinstance(weight_mapper, Qwen4ExpHfWeightMapper):
            raise TypeError(
                "Qwen4ExpForConditionalGeneration requires "
                f"Qwen4ExpHfWeightMapper, got {type(weight_mapper).__name__}"
            )
        if weight_mapper.model is not self.llm:
            weight_mapper.init_model_and_config(self.llm, self.llm.model_config)
        self.llm.load_weights(
            weights,
            weight_mapper,
            allow_partial_loading=allow_partial_loading,
        )
