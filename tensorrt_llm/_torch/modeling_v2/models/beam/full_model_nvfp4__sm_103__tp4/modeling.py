# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routed ModelingV2 target: the Beam NVFP4 full model on the native PyTorch runtime.

``ModelingV2BeamFullModelNvfp4Sm103Tp4`` is what ``AutoModelForCausalLM`` builds for a
``BeamForCausalLM`` NVFP4 checkpoint on four sm_103 ranks (attention TP4, MoE TP4/EP1, PP1, no
attention DP), without speculative decoding or with a DFlash 2 drafter, when ``modeling_v2``
routes it. It owns exactly one target parameter set: the full-model component
(``model.BeamFullModelNvfp4Sm103Tp4``), constructed from the checkpoint's own ``config.json``
and filled by ``load_checkpoint`` through the component's transactional
``load``; there is no second embedding, head or expert copy.

Each engine step is the native runtime's batch of one or more requests (up to the engine's
``max_batch_size``), context requests first, dispatched once on the phase:

* ``PrefillTarget``: a step with at least one context request (its prompt tokens, after any
  reused prefix), possibly followed by generation requests; the logits of each request's
  last row, or of every row when the engine asks for context logits;
* ``DecodeTarget``: a step of generation requests, one token each; their next-token logits.

Both return FP32 softcapped logits ``[rows, 151936]`` in request order; the engine's
TorchSampler selects tokens from them. The KV cache is the engine's ``KVCacheManagerV2``; the
component validates its layers, windows and the step's metadata before any kernel runs.
Decode CUDA graphs and overlap use admitted token ids and device-corrected KV lengths.

With a DFlash speculative config (``routing.route`` admits only the DFlash 2 drafter on the
TRTLLM draft-attention backend) the target composes the native one-model pieces rather than a
second scheduler, verifier or cache: the drafter ``get_draft_model`` builds from the drafter
checkpoint (``modeling_dflash.DFlashForCausalLM``), the ``DFlashWorker`` ``get_spec_worker``
builds, and the drafter's layers of the engine's ``KVCacheManagerV2`` (one manager for the
target and draft layers, with one page table per request). Every step is then a
``VerifyTarget`` step: one target forward over the context rows and each generation request's
``P = runtime_draft_len + 1`` rows (the pending token and its proposals), with the completed
block outputs of the drafter's capture layers copied into the step's DFlash capture buffer and
the FP32 softcapped logits of the verification rows (each context's last row, every generation
row) handed to the worker, which accepts the proposals equal to the target's argmax, drafts the
next block and returns the native result dictionary. The worker applies the drafter checkpoint's
``final_logit_softcapping`` once to the plain head output before candidate selection. Its
embedding and vocabulary-parallel head are views of the target's own TP vocabulary slices.
"""

from __future__ import annotations

import os
import types
from typing import TYPE_CHECKING, Optional

import torch
from torch import nn

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.mode import QuantAlgo

from .._tp4.component_bf16 import capturing
from .layout import (
    EMBED,
    HEAD,
    check_checkpoint,
    check_drafter_config,
    checkpoint_dir_of,
    read_config,
)
from .model import MAX_NUM_TOKENS, NUM_LAYERS, BeamFullModelNvfp4Sm103Tp4, LogitRows

if TYPE_CHECKING:
    from typing import Literal, overload

    from transformers import PretrainedConfig

    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
    from tensorrt_llm._torch.models.checkpoints.base_weight_mapper import BaseWeightMapper
    from tensorrt_llm._torch.pyexecutor.guided_decoder import CapturableGuidedDecoder
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager
    from tensorrt_llm._torch.speculative.interface import SpecMetadata, SpecWorkerBase


def _checkpoint_config(pretrained_config: PretrainedConfig | None) -> tuple:
    """The checkpoint directory and its ``config.json`` mapping, read as stored and validated.

    ``layout.check_checkpoint`` is the validator routing applies too, so a checkpoint routing
    accepted is never refused here and one it would refuse never reaches construction.
    """
    checkpoint_dir = checkpoint_dir_of(pretrained_config)
    if not checkpoint_dir:
        raise ValueError(
            "the Beam NVFP4 target is built from the checkpoint's own config.json; the "
            "configuration names no checkpoint directory"
        )
    return checkpoint_dir, check_checkpoint(checkpoint_dir)


def _draft_position_capacity(served: int, advertised: int, spec_config) -> int:
    """Cover the executor's speculative rows and the drafter's final lookahead block."""
    from tensorrt_llm._torch.speculative import get_num_extra_kv_tokens
    from tensorrt_llm._torch.speculative.dflash import dflash_position_ceiling

    if advertised < served:
        raise ValueError(
            f"Beam DFlash drafter supports {advertised} positions, but max_seq_len is {served}. "
            "Lower max_seq_len or use the matching Beam drafter."
        )
    # Bound both eager and overlap execution. Only the drafter's internal position
    # table needs this padding. It never raises the target's request limit.
    width = spec_config.tokens_per_gen_step
    runtime = served + 2 * (width - 1) + get_num_extra_kv_tokens(spec_config)
    return max(advertised, dflash_position_ceiling(runtime, width, spec_config.max_draft_len))


def _log_trace(phase: str, trace: list) -> None:
    """Record the stages a traced step executed, in what order, and its requests' spans."""
    layers = [r["layer"] for r in trace if r["stage"] == "layer"]
    stages = [r["stage"] for r in trace]
    spans = trace[0].get("requests", [])
    logger.info(
        f"[modeling_v2] first {phase} step: {len(spans)} requests (past, new tokens) {spans}, "
        f"stages {stages[0]}..{stages[-1]}, {len(layers)} logical "
        f"layers in order 0..{NUM_LAYERS - 1}: {layers == list(range(NUM_LAYERS))}, "
        f"{sum(r.get('mlp') == 'sparse' for r in trace)} sparse, "
        f"{sum(r.get('attention') == 'full' for r in trace)} full-attention"
    )


class _Target:
    """One engine step through all 52 layers; traces the first single- and multi-request step."""

    phase = ""

    def __init__(self, model: BeamFullModelNvfp4Sm103Tp4) -> None:
        self.model = model
        self.traced: set[str] = set()

    if TYPE_CHECKING:

        @overload
        def _run(
            self,
            attn_metadata: TrtllmAttentionMetadata,
            input_ids: torch.Tensor,
            position_ids: torch.Tensor | None,
            logit_rows: LogitRows,
            *,
            return_hidden: Literal[False] = False,
            **kwargs: object,
        ) -> torch.Tensor: ...

        @overload
        def _run(
            self,
            attn_metadata: TrtllmAttentionMetadata,
            input_ids: torch.Tensor,
            position_ids: torch.Tensor | None,
            logit_rows: LogitRows,
            *,
            return_hidden: Literal[True],
            **kwargs: object,
        ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def _run(
        self,
        attn_metadata: TrtllmAttentionMetadata,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None,
        logit_rows: LogitRows,
        **kwargs: object,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        kind = "batched" if attn_metadata.num_seqs > 1 else "single-request"
        trace = None if kind in self.traced or capturing() else []
        out = self.model(
            input_ids,
            position_ids,
            attn_metadata,
            logit_rows=logit_rows,
            trace=trace,
            ids_admitted=True,
            **kwargs,
        )
        if trace is not None:
            self.traced.add(kind)
            _log_trace(f"{kind} {self.phase}", trace)
        return out


class PrefillTarget(_Target):
    """A step with a context request, possibly followed by generation requests."""

    phase = "context"

    def forward(
        self,
        attn_metadata: TrtllmAttentionMetadata,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None,
        *,
        return_context_logits: bool,
    ) -> torch.Tensor:
        rows: LogitRows = "all" if return_context_logits else None
        return self._run(attn_metadata, input_ids, position_ids, rows)


class DecodeTarget(_Target):
    """A step of generation requests: one token each."""

    phase = "generation"

    def forward(
        self,
        attn_metadata: TrtllmAttentionMetadata,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None,
        *,
        return_context_logits: bool,
    ) -> torch.Tensor:
        return self._run(attn_metadata, input_ids, position_ids, None)


class VerifyTarget(_Target):
    """A speculative step: contexts first, then ``P`` verification rows per generation request.

    Copies the completed block output of every capture layer into the step's DFlash capture
    buffer (``maybe_capture_hidden_states`` keeps only its own layers) and returns the logits
    of the verification rows, which must be the engine's ``gather_ids``, with the last block's
    output.
    """

    phase = "verification"

    def forward(
        self,
        attn_metadata: TrtllmAttentionMetadata,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        spec_metadata: SpecMetadata,
        *,
        extra_kv_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows_per_generation = spec_metadata.runtime_draft_len + 1
        if spec_metadata.runtime_tokens_per_gen_step != rows_per_generation:
            raise ValueError(
                f"the step verifies {spec_metadata.runtime_tokens_per_gen_step} rows per "
                f"generation request but drafts {spec_metadata.runtime_draft_len}; a linear "
                "draft verifies its proposals and the pending token"
            )
        return self._run(
            attn_metadata,
            input_ids,
            position_ids,
            "verification",
            generation_rows=rows_per_generation,
            extra_kv_tokens=extra_kv_tokens,
            block_output=spec_metadata.maybe_capture_hidden_states,
            gather_ids=spec_metadata.gather_ids,
            return_hidden=True,
        )


def kv_cache_quant_algo(model_config: ModelConfig) -> Optional[QuantAlgo]:
    """The configured KV-cache algorithm: None (BF16) or FP8; raise ValueError on any other."""
    algo = getattr(model_config.quant_config, "kv_cache_quant_algo", None)
    if algo is None:
        return None
    if QuantAlgo(algo) != QuantAlgo.FP8:
        raise ValueError(f"the Beam NVFP4 target keeps a BF16 or FP8 KV cache, not {algo}")
    return QuantAlgo.FP8


class ModelingV2BeamFullModelNvfp4Sm103Tp4(nn.Module):
    """The engine-facing Beam NVFP4 full model (one rank of four).

    The KV cache is BF16, or FP8 when the configuration's ``kv_cache_quant_algo`` is FP8
    (``kv_cache_config.dtype="fp8"``): then the target's and the drafter's caches both hold E4M3
    codes, each layer with its own FP32 scale from the calibration file.
    """

    # A non-speculative prefill requesting context logits projects every packed token.
    returns_full_context_logits = True

    @staticmethod
    def requires_kv_cache_manager_v2(pretrained_config: PretrainedConfig | None = None) -> bool:
        """Beam attention uses the V2 layer layout for both target and draft KV."""
        return True

    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__()
        self.model_config = model_config
        mapping = model_config.mapping
        self.checkpoint_dir, checkpoint_config = _checkpoint_config(model_config.pretrained_config)
        self.kv_cache_quant_algo = kv_cache_quant_algo(model_config)
        self.model = BeamFullModelNvfp4Sm103Tp4(
            checkpoint_config,
            mapping,
            torch.device("cuda", torch.cuda.current_device()),
            max_tokens=MAX_NUM_TOKENS,
        )
        self.model.require_grouped_experts = model_config.use_cuda_graph
        self._prefill = PrefillTarget(self.model)
        self._decode = DecodeTarget(self.model)
        self.load_record: Optional[dict] = None
        self.kv_cache_record: Optional[dict] = None
        # The native one-model pieces, built only for a speculative config.
        self.spec_config = getattr(model_config, "spec_config", None)
        self.draft_config: Optional[ModelConfig] = None
        self.draft_model: Optional[nn.Module] = None
        self.spec_worker: Optional[SpecWorkerBase] = None
        self.use_separate_draft_kv_cache = False
        self.extra_kv_tokens = 0
        self.draft_load_record: Optional[dict] = None
        if self.spec_config is not None:
            self._build_dflash(model_config, checkpoint_config)
        logger.info(
            f"[modeling_v2] {type(self).__name__}: {NUM_LAYERS} layers, rank {mapping.rank} of "
            f"{mapping.world_size}, max {MAX_NUM_TOKENS} tokens per call, speculative decoding "
            f"{'DFlash' if self.spec_worker is not None else 'off'}, KV cache "
            f"{'FP8' if self.kv_cache_quant_algo == QuantAlgo.FP8 else 'BF16'}"
        )

    def _build_dflash(self, model_config: ModelConfig, checkpoint_config: dict) -> None:
        """Compose the native DFlash drafter, worker and draft-cache choice on this target."""
        from tensorrt_llm._torch.models.modeling_speculative import (
            _set_draft_kv_cache_quant_algo,
            external_drafter_config_kwargs,
            get_draft_model,
        )
        from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
        from tensorrt_llm._torch.speculative import (
            get_num_extra_kv_tokens,
            get_spec_worker,
            should_use_separate_draft_kv_cache,
        )

        spec_config = self.spec_config
        if not spec_config.spec_dec_mode.is_dflash():
            raise ValueError(
                f"the Beam NVFP4 target composes a DFlash drafter only, got "
                f"{type(spec_config).__name__}"
            )
        self._verify = VerifyTarget(self.model)
        self.draft_config = ModelConfig.from_pretrained(
            spec_config.speculative_model,
            **external_drafter_config_kwargs(model_config, spec_config),
        )
        _set_draft_kv_cache_quant_algo(self.draft_config, model_config)
        self.draft_config.extra_attrs = model_config.extra_attrs
        check_drafter_config(
            read_config(spec_config.speculative_model),
            checkpoint_config,
            spec_config.target_layer_ids,
        )
        # The external drafter has its own config. Size RoPE before its layers are built.
        draft = self.draft_config.pretrained_config
        draft.max_position_embeddings = _draft_position_capacity(
            model_config.max_seq_len or model_config.pretrained_config.max_position_embeddings,
            draft.max_position_embeddings,
            spec_config,
        )
        draft_algo = self.draft_config.quant_config.kv_cache_quant_algo
        if (None if draft_algo is None else QuantAlgo(draft_algo)) != self.kv_cache_quant_algo:
            raise ValueError(
                f"the drafter's KV cache would be {draft_algo or 'BF16'} and the target's "
                f"{self.kv_cache_quant_algo or 'BF16'}; the Beam DFlash deployment keeps both "
                "caches in one precision"
            )
        # The draft pages live in a KV cache manager apart from the drafter (the target's,
        # when it owns the draft layers), which the worker reads through its own pool views
        # (TRTLLM draft attention).
        self.use_separate_draft_kv_cache = should_use_separate_draft_kv_cache(spec_config)
        self.draft_model = get_draft_model(model_config, self.draft_config, None, self)
        self.draft_model.logits_processor = LogitsProcessor()
        if self.kv_cache_quant_algo == QuantAlgo.FP8:
            reason = self.draft_model.fp8_kv_cache_unsupported_reason()
            if reason is not None:
                raise ValueError(f"the drafter cannot keep an FP8 KV cache: {reason}")
        self.spec_worker = get_spec_worker(
            spec_config,
            model_config,
            model_config.mapping,
            use_separate_draft_kv_cache=self.use_separate_draft_kv_cache,
        )
        if self.spec_worker is None:
            raise ValueError(f"no speculative worker serves {spec_config.spec_dec_mode!r}")
        self.spec_worker.set_draft_model(self.draft_model)
        self.extra_kv_tokens = get_num_extra_kv_tokens(spec_config)

    def set_guided_decoder(self, guided_decoder: CapturableGuidedDecoder) -> bool:
        if self.spec_worker is None:
            return False
        return self.spec_worker.set_guided_decoder(guided_decoder)

    @property
    def config(self) -> PretrainedConfig | None:
        return self.model_config.pretrained_config

    @property
    def embedding_bias_vocab_size(self) -> int:
        """Number of output token IDs addressable by a sampling bias."""
        return self.model.vocab_size

    @property
    def vocab_size_padded(self) -> int:
        return self.model.vocab_size

    def load_checkpoint(self, checkpoint_dir: str) -> dict:
        """Stream packed target weights and install the scales validated during routing.

        The runtime loads the separate DFlash checkpoint through its HF loader afterwards.
        """
        kv_cache_scales = self.model_config.extra_attrs.get("beam_kv_cache_scales")
        if os.path.realpath(checkpoint_dir) != os.path.realpath(self.checkpoint_dir):
            raise ValueError(
                f"weights from {checkpoint_dir!r} do not belong to the configuration of "
                f"{self.checkpoint_dir!r}"
            )
        self._check_kv_cache_scales(kv_cache_scales)
        self.load_record = self.model.load(checkpoint_dir, record_digests=self.model.diagnostics)
        self._apply_kv_cache_scales(kv_cache_scales)
        return self.load_record

    def validate_request(self, request: LlmRequest) -> None:
        """Reject invalid requests at admission, before they can fail a shared batch."""
        vocab_size = self.model.vocab_size
        end_id = request.py_end_id
        if end_id is not None and not -1 <= end_id < vocab_size:
            raise ValueError(f"EndId ({end_id}) is not within acceptable range [-1, {vocab_size}).")
        if not request.check_token_id_range(vocab_size):
            raise ValueError("Token ID out of range")
        if getattr(request, "lora_task_id", None) is not None:
            raise ValueError("LoRA requests are not supported by this Beam target")

    def load_weights(self, weights: dict) -> None:
        raise ValueError("Beam requires load_checkpoint with the packed target directory")

    def _check_kv_cache_scales(self, table: Optional[dict]) -> None:
        from tensorrt_llm._torch.distributed import Distributed

        from .weights import table_identity, validate_scale_count, validate_scale_selection

        # Agree before entering the component's collective weight load.
        identities = Distributed.get(self.model_config.mapping).allgather(table_identity(table))
        if any(identity != identities[0] for identity in identities):
            digests = [None if i is None else i[0] for i in identities]
            raise ValueError(
                f"the ranks hold different FP8 KV-cache scale tables (sha256 per rank: {digests})"
            )
        validate_scale_selection(
            table,
            fp8=self.kv_cache_quant_algo == QuantAlgo.FP8,
            has_drafter=self.draft_model is not None,
        )
        if table is not None and self.draft_model is not None:
            validate_scale_count(table, "draft", self.draft_model.config.num_hidden_layers)

    def _apply_kv_cache_scales(self, table: Optional[dict]) -> None:
        if self.kv_cache_quant_algo != QuantAlgo.FP8:
            self.kv_cache_record = {"dtype": "bf16"}
            return
        self.model.set_kv_cache_fp8(table["target"])
        if self.draft_model is not None:
            self.draft_model.set_kv_cache_scales(table["draft"])
        self.kv_cache_record = {
            "dtype": "fp8",
            "format": "float8_e4m3fn, one FP32 scale per logical layer shared by K and V",
            "source": table.get("source"),
            "source_sha256": table.get("sha256"),
            "target_scales": list(self.model.kv_cache_scales),
            "draft_scales": (
                list(self.draft_model.kv_cache_scales) if self.draft_model is not None else None
            ),
        }
        logger.info(f"[modeling_v2] FP8 KV cache: {self.kv_cache_record}")

    def shared_vocabulary_modules(self) -> tuple:
        """Native ``Embedding`` and vocabulary-parallel ``LMHead`` over the target's own slices.

        Each module's weight is the component's registered rank-local parameter itself
        (``model.embed_tokens.weight`` / ``lm_head.weight``, rows ``[rank * V/4, (rank + 1) *
        V/4)``), not a copy: the embedding masks ids outside the slice and all-reduces, the
        head projects to the rank's vocabulary shard without gathering or capping. Requires a
        completed target load.
        """
        from tensorrt_llm._torch.modules.embedding import Embedding, LMHead
        from tensorrt_llm._torch.modules.linear import TensorParallelMode

        if not self.model.usable:
            raise RuntimeError("the target's embedding and head are shared after its load")
        mapping = self.model_config.mapping
        vocab, hidden = self.model.vocab_size, self.model.hidden
        with torch.device("meta"):
            modules = (
                Embedding(
                    vocab,
                    hidden,
                    dtype=torch.bfloat16,
                    mapping=mapping,
                    tensor_parallel_mode=TensorParallelMode.COLUMN,
                    gather_output=False,
                ),
                LMHead(
                    vocab,
                    hidden,
                    dtype=torch.bfloat16,
                    mapping=mapping,
                    tensor_parallel_mode=TensorParallelMode.COLUMN,
                    gather_output=False,
                ),
            )
        lo, hi = self.model.vocab_interval
        for module, name in zip(modules, (EMBED, HEAD)):
            weight = self.model.tensor(name)
            if tuple(module.weight.shape) != tuple(weight.shape):
                raise ValueError(
                    f"{type(module).__name__} holds {tuple(module.weight.shape)} rows per rank; "
                    f"the target's {name} slice is {tuple(weight.shape)}"
                )
            module.weight = weight
        embed, head = modules
        if (embed.vocab_start_index, embed.vocab_end_index) != (lo, hi):
            raise ValueError(
                f"the embedding owns ids [{embed.vocab_start_index}, {embed.vocab_end_index}) on "
                f"this rank; the target's slice is [{lo}, {hi})"
            )
        return embed, head

    def load_draft_weights(
        self, weights: dict, weight_mapper: BaseWeightMapper | None = None
    ) -> None:
        """Load the drafter's own tensors, then give it the target's embedding and head.

        The drafter checkpoint carries neither (``DFlashForCausalLM.WEIGHTS_SHARED_WITH_TARGET``)
        and its own loader rejects every other missing tensor; the shared modules are views of
        the target's slices (``shared_vocabulary_modules``), handed over through the drafter's
        native ``load_weights_from_target_model``.
        """
        if self.draft_model is None:
            raise RuntimeError("this target was built without a drafter")
        self.draft_model.load_weights(weights=weights, weight_mapper=weight_mapper)
        embed, head = self.shared_vocabulary_modules()
        self.draft_model.load_weights_from_target_model(
            types.SimpleNamespace(model=types.SimpleNamespace(embed_tokens=embed), lm_head=head)
        )
        draft_embed = self.draft_model.draft_model_full.model.embed_tokens
        self.draft_load_record = {
            "tensors": len(weights),
            "embed_shares_target_storage": draft_embed.weight.data_ptr()
            == self.model.tensor(EMBED).data_ptr(),
            "head_shares_target_storage": self.draft_model.lm_head.weight.data_ptr()
            == self.model.tensor(HEAD).data_ptr(),
            "vocab_interval": list(self.model.vocab_interval),
        }
        logger.info(f"[modeling_v2] DFlash drafter loaded: {self.draft_load_record}")

    def forward(
        self,
        attn_metadata: TrtllmAttentionMetadata,
        input_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        return_context_logits: bool = False,
        spec_metadata: SpecMetadata | None = None,
        resource_manager: ResourceManager | None = None,
        **kwargs: object,
    ) -> torch.Tensor | dict:
        if inputs_embeds is not None or input_ids is None:
            raise ValueError("the Beam NVFP4 target takes token ids, not input embeddings")
        if kwargs.get("lora_params") is not None:
            raise ValueError("LoRA is not supported by this target")
        ids = input_ids.reshape(-1).to(torch.int64)
        if self.spec_worker is None:
            if spec_metadata is not None:
                raise ValueError(
                    "speculative metadata reached a Beam target built without a speculative config"
                )
            target = self._decode if attn_metadata.num_contexts == 0 else self._prefill
            return target.forward(
                attn_metadata, ids, position_ids, return_context_logits=return_context_logits
            )
        if spec_metadata is None:
            raise ValueError(
                "the DFlash target verifies every step; the engine passed no speculative metadata"
            )
        logits, hidden = self._verify.forward(
            attn_metadata, ids, position_ids, spec_metadata, extra_kv_tokens=self.extra_kv_tokens
        )
        return self.spec_worker(
            input_ids=ids,
            position_ids=position_ids,
            hidden_states=hidden,
            logits=logits,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            draft_model=self.draft_model,
            resource_manager=resource_manager,
        )


__all__ = [
    "DecodeTarget",
    "ModelingV2BeamFullModelNvfp4Sm103Tp4",
    "PrefillTarget",
    "VerifyTarget",
]
