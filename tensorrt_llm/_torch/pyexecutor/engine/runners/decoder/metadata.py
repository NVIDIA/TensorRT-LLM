# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decoder attention and speculative metadata."""

from __future__ import annotations

import os
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.attention.metadata.base import attention_metadata_version
from tensorrt_llm._torch.attention.metadata.core import TrtllmCoreMetadata
from tensorrt_llm._torch.modules.mamba.mamba2_metadata import Mamba2Metadata
from tensorrt_llm._torch.pyexecutor.config_utils import is_mla
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.resource_manager import (
    BaseResourceManager,
    KVCacheManager,
    ResourceManagerType,
)
from tensorrt_llm._torch.pyexecutor.runtime_hooks import (
    DEFAULT_RUNTIME_HOOKS,
    MsaRuntimePolicy,
    QsaRuntimePolicy,
    RuntimeHooks,
    runtime_hooks_of,
)
from tensorrt_llm._torch.speculative import SpecMetadata, get_spec_metadata, graph_conditional
from tensorrt_llm._torch.speculative.interface import supports_sharded_target_sampling
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ...metadata import build_attention_metadata, build_attention_metadata_v2
from ..common import get_speculative_model
from .config import DecoderRunnerConfig

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import (
        AttentionMetadata,
        AttentionRuntimeFeatures,
    )
    from tensorrt_llm._torch.distributed import Distributed
    from tensorrt_llm._torch.host_staging import HostUploader
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner
    from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
    from tensorrt_llm._torch.speculative.spec_tree_manager import SpecTreeManager
    from tensorrt_llm.llmapi.llm_args import DecodingBaseConfig

    from .inputs import DecoderInputBuffers


def resolve_mamba_metadata_cls(
    model: torch.nn.Module, kv_cache_manager: object | None = None
) -> type[Mamba2Metadata]:
    """Resolve the Mamba metadata class: the model's, else the cache manager's, else the default."""
    return (
        getattr(model, "mamba_metadata_cls", None)
        or getattr(kv_cache_manager, "mamba_metadata_cls", None)
        or Mamba2Metadata
    )


class DecoderMetadata:
    """Attention and speculative metadata reused across decoder iterations."""

    # Step-loop behaviour the model opted into (RuntimeHooks); all off unless it declares otherwise.
    runtime_hooks: RuntimeHooks = DEFAULT_RUNTIME_HOOKS
    _host_uploader: HostUploader | None = None
    keep_steady_growth_blocks: bool = False

    def __init__(
        self,
        *,
        config: DecoderRunnerConfig,
        mapping: Mapping,
        model: torch.nn.Module,
        buffers: DecoderInputBuffers,
        attention_runtime_features: AttentionRuntimeFeatures,
        host_uploader: HostUploader | None = None,
    ) -> None:
        self._config = config
        self.mapping = mapping
        self.model = model
        self.runtime_hooks = runtime_hooks_of(model)
        self._buffers = buffers
        self._attention_runtime_features = attention_runtime_features
        # Uploads the per-step metadata between decode replays.
        self._host_uploader = host_uploader
        # This field is initialized lazily on the first forward pass.
        # This is convenient because:
        # 1) The attention metadata depends on the KV cache manager.
        # 2) The KV cache manager depends on the model configuration.
        # 3) The model configuration is not loaded until the model engine
        # is initialized.
        #
        # NOTE: This can be simplified by decoupling the model config loading and
        # the model engine.
        self.attn_metadata = None
        self.spec_metadata = None

    def setup_attention(
        self,
        kv_cache_manager: KVCacheManager | KVCacheManagerV2,
        draft_kv_cache_manager: KVCacheManager | KVCacheManagerV2 | None = None,
    ) -> AttentionMetadata:
        if self.attn_metadata is not None:
            # This assertion can be relaxed if needed: just create a new metadata
            # object if it changes.
            assert self.attn_metadata.kv_cache_manager is kv_cache_manager
            return self.attn_metadata

        if attention_metadata_version() == "v2":
            spec_config = self._config.spec_config
            draft_is_mla = False
            if spec_config is not None and spec_config.spec_dec_mode.is_eagle3_one_model():
                draft_config = getattr(get_speculative_model(self.model), "draft_config", None)
                draft_is_mla = draft_config is not None and is_mla(draft_config.pretrained_config)
            self.attn_metadata = build_attention_metadata_v2(
                self.model.model_config,
                max_batch_size=self._config.max_batch_size,
                max_num_tokens=self._config.max_num_tokens,
                max_beam_width=self._config.max_beam_width,
                attention_backend=self._config.attention_backend,
                attention_runtime_features=self._attention_runtime_features,
                mapping=self.mapping,
                kv_cache_manager=kv_cache_manager,
                draft_kv_cache_manager=draft_kv_cache_manager,
                spec_config=spec_config,
                mamba_metadata_cls=resolve_mamba_metadata_cls(self.model, kv_cache_manager),
                is_disagg=self._config.is_disagg,
                draft_is_mla=draft_is_mla,
            )
            logger.info(
                "Attention metadata v2 ("
                + ", ".join(t.__name__ for t in self.attn_metadata.attached_types())
                + ")"
            )
            self._arm_msa_policy(kv_cache_manager)
            return self.attn_metadata

        config = self.model.model_config.pretrained_config
        self.attn_metadata = build_attention_metadata(
            self.model.model_config,
            max_batch_size=self._config.max_batch_size,
            max_num_tokens=self._config.max_num_tokens,
            max_beam_width=self._config.max_beam_width,
            attention_backend=self._config.attention_backend,
            attention_runtime_features=self._attention_runtime_features,
            mapping=self.mapping,
            cache_indirection=self._buffers.cache_indirection
            if self._config.attention_backend.Metadata is TrtllmAttentionMetadata
            else None,
            kv_cache_manager=kv_cache_manager,
            draft_kv_cache_manager=draft_kv_cache_manager,
            max_total_draft_tokens=self._config.max_total_draft_tokens,
            enable_ragged_verification=self._ragged_verification_enabled,
        )
        if kv_cache_manager is not None and getattr(
            kv_cache_manager, "keeps_recurrent_state", False
        ):
            self.attn_metadata.mamba_chunk_size = getattr(
                config, "chunk_size", self.attn_metadata.mamba_chunk_size
            )
        self.attn_metadata.mamba_metadata_cls = resolve_mamba_metadata_cls(
            self.model, kv_cache_manager
        )
        if isinstance(self.attn_metadata, TrtllmAttentionMetadata):
            self.attn_metadata.host_uploader = self._host_uploader
        try:
            self._arm_msa_policy(kv_cache_manager)
            self._arm_qsa_policy()
            self._arm_draft_block_offset_guard(draft_kv_cache_manager)
        except Exception:
            # Not kept: a retry must not get the unarmed metadata back from the early return.
            self.attn_metadata = None
            raise
        if self.keep_steady_growth_blocks and isinstance(kv_cache_manager, KVCacheManagerV2):
            # The steady decode prepare re-reads a page table whenever its pages change.
            kv_cache_manager.keep_growth_blocks()

        return self.attn_metadata

    def _arm_qsa_policy(self) -> None:
        """Hand the model's QSA preparation choices to the metadata (its CUDA-graph copies inherit them)."""
        qsa = self.runtime_hooks.qsa
        if qsa == QsaRuntimePolicy():
            return
        # Imported here: only a model that armed a QSA policy needs the sparse backend.
        from tensorrt_llm._torch.attention.backends.sparse.qsa.metadata import QSAAttentionMetadata

        if not isinstance(self.attn_metadata, QSAAttentionMetadata):
            raise ValueError(
                "RuntimeHooks.qsa requires the QSA sparse attention backend, got "
                f"{type(self.attn_metadata).__name__}"
            )
        # Skipping eager _refresh_qsa_token_mapping() under steady_replay_gap requires either a
        # forward decode_prologue or the overlap scheduler's on_update_kv_lens() to rewrite the
        # four token-mapping outputs before any reader.
        if (
            qsa.steady_replay_gap
            and self.runtime_hooks.decode_prologue is None
            and getattr(self._config, "disable_overlap_scheduler", False)
        ):
            logger.warning(
                "Disabling QsaRuntimePolicy.steady_replay_gap because both decode_prologue is "
                "None and disable_overlap_scheduler is True."
            )
            qsa = replace(qsa, steady_replay_gap=False)
        self.attn_metadata.qsa_policy = qsa

    def _arm_draft_block_offset_guard(
        self, draft_kv_cache_manager: KVCacheManager | KVCacheManagerV2 | None
    ) -> None:
        """Turn on the separate draft KV cache's unchanged block-table skip the model opted into."""
        if not self.runtime_hooks.skip_unchanged_draft_block_offsets:
            return
        if not isinstance(draft_kv_cache_manager, KVCacheManagerV2) or not hasattr(
            draft_kv_cache_manager, "skip_unchanged_draft_block_offsets"
        ):
            return
        if draft_kv_cache_manager.mixed_precision_high_layers and getattr(
            self.attn_metadata, "mixed_precision_block_offsets_redirect", False
        ):
            # The cold-page window rewrites the draft block offsets in place, so a skipped copy
            # would leave redirected offsets behind.
            logger.warning(
                "The unchanged draft block-offset skip stays off: mixed-precision attention "
                "redirects the draft block offsets in place."
            )
            return
        draft_kv_cache_manager.skip_unchanged_draft_block_offsets = True
        if self.runtime_hooks.patch_unchanged_draft_block_offsets:
            draft_kv_cache_manager.patch_unchanged_draft_block_offsets = True

    def _arm_msa_policy(self, kv_cache_manager: KVCacheManager | KVCacheManagerV2 | None) -> None:
        """Hand the model's MiniMax-M3 MSA preparation choices to the metadata and the KV cache."""
        msa = self.runtime_hooks.msa
        if msa == MsaRuntimePolicy():
            return
        # Imported here: only a model that armed an MSA policy needs the sparse backend.
        from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.cache_manager import (
            MiniMaxM3KVCacheManagerV2,
        )
        from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.msa_backend import (
            MiniMaxM3MsaSparseAttentionMetadata,
        )
        from tensorrt_llm._torch.attention.metadata.minimax_m3 import MiniMaxM3MsaMetadata

        if isinstance(self.attn_metadata, TrtllmCoreMetadata):
            msa_metadata = self.attn_metadata.get_metadata(MiniMaxM3MsaMetadata)
            if msa_metadata is None or not isinstance(kv_cache_manager, MiniMaxM3KVCacheManagerV2):
                raise ValueError(
                    "RuntimeHooks.msa requires the MiniMax-M3 MSA sparse attention backend and KV cache, "
                    f"got {type(self.attn_metadata).__name__} and {type(kv_cache_manager).__name__}"
                )
            msa_metadata.msa_policy = msa
        else:
            if not isinstance(
                self.attn_metadata, MiniMaxM3MsaSparseAttentionMetadata
            ) or not isinstance(kv_cache_manager, MiniMaxM3KVCacheManagerV2):
                raise ValueError(
                    "RuntimeHooks.msa requires the MiniMax-M3 MSA sparse attention backend and KV cache, "
                    f"got {type(self.attn_metadata).__name__} and {type(kv_cache_manager).__name__}"
                )
            self.attn_metadata.msa_policy = msa
        kv_cache_manager.configure_decode_shortcuts(
            skip_unchanged_block_offsets=msa.skip_unchanged_block_offsets,
            reuse_pool_views=msa.reuse_pool_views,
        )

    def setup_speculative(
        self, spec_resource_manager: BaseResourceManager | None
    ) -> SpecMetadata | None:
        if self.spec_metadata is not None:
            return self.spec_metadata
        self.spec_metadata = create_spec_metadata(
            self._config, self.model.config, spec_resource_manager, self.mapping
        )
        self.spec_metadata.skip_greedy_rng_upload = self.runtime_hooks.skip_greedy_rng_upload
        self.spec_metadata.pack_rng_uploads = self.runtime_hooks.pack_spec_rng_uploads
        self.spec_metadata.skip_verify_row_gather = self.runtime_hooks.skip_verify_row_gather
        self.spec_metadata.tail_bookkeep = self.runtime_hooks.spec_tail_bookkeep
        # Per-model opt-ins: set on this model's metadata and spec worker, never process-wide.
        self.spec_metadata.context_onehot_index_fill = self.runtime_hooks.context_onehot_index_fill
        if self.runtime_hooks.dspark_ancestral_override:
            enable = getattr(
                getattr(self.model, "spec_worker", None), "enable_ancestral_override", None
            )
            if enable is not None:
                enable()
        if self.runtime_hooks.pack_spec_rng_uploads:
            logger.info(
                "Sampled-step Philox uploads: written by the steady MTP stager on its steps, "
                "else staged into the step-input pack when one is open"
            )
        if self.runtime_hooks.spec_small_h2d:
            logger.info(
                "[M3 host] spec step small uploads off the boundary (accepted counts packed, static slot ids)"
            )
        return self.spec_metadata

    @property
    def _ragged_verification_enabled(self) -> bool:
        spec_config = self._config.spec_config
        return bool(
            spec_config is not None and getattr(spec_config, "enable_confidence_scheduling", False)
        )

    @torch.inference_mode()
    def _warmup_dspark_ragged_compressor_metadata(self) -> None:
        """Compile the DSv4 compressor metadata helpers before the hang detector starts.

        ``_compute_gen_compressed_position_ids`` and ``_compute_compressed_mask``
        read the batch composition from device tensors, so each compiles once and
        that graph serves every batch mix. The one compile must not land on the
        first mixed attention-DP iteration: it runs right before a TP collective,
        and ranks without generation work reach the collective first and can trip
        the executor hang detector while their peers compile.

        This probe calls both helpers once during engine warmup, with a number of
        generation requests outside the CUDA-graph batch sizes. It uses the
        metadata's real persistent buffers so the tensor shape and stride guards
        match serving, and restores them afterwards. Those buffers are created
        under inference mode, so all probe and cleanup mutations must run under
        the same mode.
        """
        if not self._ragged_verification_enabled:
            return

        metadata = getattr(self, "attn_metadata", None)
        if not getattr(metadata, "needs_ragged_compressor_warmup", True):
            # Dense metadata has no KV compressor, so no such helpers to compile. Metadata
            # that does not say so is held to the contract below.
            return
        required_attributes = (
            "_compute_compressed_mask",
            "_compute_gen_compressed_position_ids",
            "_compress_ratios_sorted",
            "compressed_mask_cuda",
            "compressed_position_ids_cuda",
            "cu_new_comp_kv_cuda",
            "batch_size_cuda",
            "gen_position_params_cuda",
            "max_draft_tokens",
            "new_comp_kv_lens_cuda",
            "past_kv_lens_cuda",
        )
        missing_attributes = [
            name for name in required_attributes if metadata is None or not hasattr(metadata, name)
        ]
        if missing_attributes:
            raise RuntimeError(
                "DSpark ragged metadata warmup requires the DSv4 compressor "
                "contract; missing " + ", ".join(missing_attributes)
            )

        graph_batch_sizes = {int(batch_size) for batch_size in self._config.cuda_graph_batch_sizes}
        num_generations = next(
            (
                candidate
                for candidate in range(int(self._config.max_batch_size) - 1, 0, -1)
                if candidate not in graph_batch_sizes
            ),
            None,
        )
        if num_generations is None:
            return

        compress_ratios = [int(ratio) for ratio in metadata._compress_ratios_sorted]
        tokens_per_generation = 1 + int(metadata.max_draft_tokens)
        total_compressed_tokens = {}
        prepared_ratios = []
        original_batch_size = metadata.batch_size_cuda.clone()
        original_gen_params = metadata.gen_position_params_cuda.clone()
        try:
            for ratio in compress_ratios:
                compressed_tokens_per_generation = (tokens_per_generation + ratio - 1) // ratio
                total_tokens = num_generations * compressed_tokens_per_generation
                past_kv_lens = metadata.past_kv_lens_cuda[ratio]
                cu_new_comp = metadata.cu_new_comp_kv_cuda[ratio]
                new_comp = metadata.new_comp_kv_lens_cuda[ratio]
                compressed_positions = metadata.compressed_position_ids_cuda[ratio]
                compressed_mask = metadata.compressed_mask_cuda[ratio]
                if (
                    past_kv_lens.numel() < num_generations
                    or cu_new_comp.numel() < num_generations + 1
                    or new_comp.numel() < num_generations
                    or compressed_positions.numel() < total_tokens
                    or compressed_mask.numel() < total_tokens
                ):
                    raise RuntimeError(
                        "DSpark ragged compressor metadata buffers cannot "
                        f"hold the compile probe with {num_generations} "
                        "generation requests and compression ratio "
                        f"{ratio}"
                    )

                total_compressed_tokens[ratio] = total_tokens
                prepared_ratios.append(ratio)
                past_kv_lens[:num_generations].zero_()
                new_comp[:num_generations].fill_(compressed_tokens_per_generation)
                cu_new_comp[: num_generations + 1].copy_(
                    torch.arange(
                        num_generations + 1, dtype=cu_new_comp.dtype, device=cu_new_comp.device
                    )
                )
                cu_new_comp[: num_generations + 1].mul_(compressed_tokens_per_generation)

            logger.info(
                "DSpark ragged metadata warmup: compiling the compressor metadata "
                f"helpers with {num_generations} generation requests"
            )
            gen_params = metadata.gen_position_params_cuda
            gen_params[0].fill_(0)
            gen_params[1].fill_(num_generations)
            gen_params[2].fill_(tokens_per_generation)
            metadata._compute_gen_compressed_position_ids(
                metadata.past_kv_lens_cuda,
                metadata.cu_new_comp_kv_cuda,
                metadata.compressed_position_ids_cuda,
                gen_params,
                compress_ratios,
            )
            metadata.batch_size_cuda.fill_(num_generations)
            metadata._compute_compressed_mask(
                metadata.new_comp_kv_lens_cuda,
                metadata.cu_new_comp_kv_cuda,
                metadata.compressed_mask_cuda,
                metadata.batch_size_cuda,
                compress_ratios,
            )
            torch.cuda.synchronize()
        finally:
            metadata.batch_size_cuda.copy_(original_batch_size)
            metadata.gen_position_params_cuda.copy_(original_gen_params)
            for ratio in prepared_ratios:
                total_tokens = total_compressed_tokens[ratio]
                metadata.past_kv_lens_cuda[ratio][:num_generations].zero_()
                metadata.new_comp_kv_lens_cuda[ratio][:num_generations].zero_()
                metadata.cu_new_comp_kv_cuda[ratio][: num_generations + 1].zero_()
                metadata.compressed_position_ids_cuda[ratio][:total_tokens].zero_()
                metadata.compressed_mask_cuda[ratio][:total_tokens].zero_()
            torch.cuda.synchronize()
        logger.info("DSpark ragged metadata warmup complete")


def get_spec_managers(
    resource_manager: ResourceManager,
) -> tuple[BaseResourceManager | None, SpecTreeManager | None]:
    """Return the speculative resource manager and its tree manager, if any."""
    spec_resource_manager = resource_manager.get_resource_manager(
        ResourceManagerType.SPEC_RESOURCE_MANAGER
    )
    return spec_resource_manager, getattr(spec_resource_manager, "spec_tree_manager", None)


def supports_temperature_only_graphs(config: DecoderRunnerConfig, mapping: Mapping | None) -> bool:
    """Whether the decode CUDA graphs can capture the temperature-only variant: the spec worker
    draws temperature-only target tokens on the LM head's vocabulary shard, on the MTP-Eagle fast
    paths or through the stock workers' vocab-parallel selection."""
    # It draws the sampled rows on vocabulary-sharded logits without the watermark, so a
    # watermark configuration keeps the ordinary sampler. With rejection sampling or penalties
    # (deploy-time switches of the spec config) no batch selects it (_temperature_only), so
    # capturing it would only add a warmup pass per shape.
    spec_config = config.spec_config
    return (
        config.cuda_graph_config is not None
        and config.watermark_config is None
        and not config.guided_decoding_enabled
        and spec_config is not None
        and not spec_config.use_rejection_sampling
        and not spec_config.enable_penalty
        and (
            config.spec_samples_sharded_temperature
            or (
                config.spec_decode_fast_paths
                and supports_sharded_target_sampling(config.spec_config, mapping)
            )
        )
    )


def captures_temperature_only_graphs(config: DecoderRunnerConfig, mapping: Mapping | None) -> bool:
    """Whether temperature-only batches get graphs of their own rather than the advanced ones."""
    listed = getattr(config.cuda_graph_config, "sampling_variants", None)
    return supports_temperature_only_graphs(config, mapping) and (
        listed is None or "temperature_only" in listed
    )


def merged_sampling_graphs_blocker(
    metadata: SpecMetadata, config: DecoderRunnerConfig
) -> str | None:
    """Why this engine cannot merge its greedy and sampling graphs, or None when it can.

    Merged graphs record greedy and sampling acceptance under conditional nodes
    (``graph_conditional``). Guided decoding uses generic acceptance.
    """
    listed = getattr(config.cuda_graph_config, "sampling_variants", None)
    if listed is not None and len(listed) == 1:
        return f"only the {listed[0]!r} sampling variant is configured"

    from tensorrt_llm._torch.speculative.dspark import DSparkSpecMetadata

    if not graph_conditional.conditional_nodes_available():
        return "this torch cannot capture CUDA graph conditional nodes"
    if type(metadata) is not DSparkSpecMetadata:
        return f"{type(metadata).__name__} has no conditional sampling sites"
    # The branches are rank-local launches with no collective, so ranks may take different ones.
    if os.environ.get("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", "0") not in ("", "0", "0.0"):
        return "forced acceptance mutates host RNG state per traced branch"
    if getattr(config.spec_config, "enable_penalty", False):
        return "occurrence penalties are applied per variant outside the conditional sites"
    if metadata.use_rejection_sampling:
        return "rejection sampling takes the unmerged acceptance path"
    if config.samples_from_vocab_shards:
        return "vocabulary-sharded sampling takes the unmerged acceptance path"
    return None


def create_spec_metadata(
    config: DecoderRunnerConfig,
    pretrained_config: object,
    spec_resource_manager: BaseResourceManager | None,
    mapping: Mapping | None = None,
) -> SpecMetadata | None:
    """Create speculative metadata sized by the runner capacities."""
    metadata = get_spec_metadata(
        config.spec_config,
        pretrained_config,
        config.max_batch_size,
        max_num_tokens=config.max_num_tokens,
        spec_resource_manager=spec_resource_manager,
        max_seq_len=config.max_seq_len,
        num_seq_slots=config.num_seq_slots,
        # The decode CUDA graphs then capture the temperature-only variant.
        temperature_only_graphs=captures_temperature_only_graphs(config, mapping),
        watermark_config=config.watermark_config,
    )
    if metadata is not None:
        metadata.samples_from_vocab_shards = config.samples_from_vocab_shards
        metadata.samples_greedy_from_vocab_shards = config.samples_greedy_from_vocab_shards
        listed = getattr(config.cuda_graph_config, "sampling_variants", None)
        metadata.greedy_graphs = listed is None or "greedy" in listed
        metadata.shard_temperature_only_graphs = listed is None or "temperature_only" in listed
        if graph_conditional.merge_sampling_graphs_requested():
            blocker = merged_sampling_graphs_blocker(metadata, config)
            if blocker is None:
                metadata.merged_sampling_graph = True
                logger.info(
                    "Merged greedy/sampling CUDA graphs: one graph per key, selected by a "
                    "device-side predicate"
                )
            else:
                logger.warning(
                    f"{graph_conditional.MERGE_SAMPLING_GRAPHS_ENV}=1 ignored, using configured "
                    f"sampling variants: {blocker}"
                )
    return metadata


def update_spec_metadata(
    spec_metadata: SpecMetadata,
    config: DecoderRunnerConfig,
    scheduled_requests: ScheduledRequests,
    attn_metadata: AttentionMetadata,
    spec_tree_manager: SpecTreeManager | None,
    *,
    runtime_draft_len: int,
) -> None:
    """Update speculative and attention metadata for one scheduled batch."""
    spec_metadata.runtime_draft_len = runtime_draft_len
    spec_metadata.runtime_tokens_per_gen_step = config.spec_config.get_runtime_tokens_per_gen_step(
        runtime_draft_len
    )

    is_spec_dec_mode = spec_metadata.spec_dec_mode.attention_need_spec_dec_mode(
        config.attention_backend
    )
    # Parallel-draft modes advertise their full generation width rather than a
    # conventional draft length, so attention needs the total-token capacity.
    if spec_metadata.spec_dec_mode.is_parallel_draft():
        max_draft_len = config.original_max_total_draft_tokens
        max_total_draft_tokens = config.original_max_total_draft_tokens
    else:
        max_draft_len = config.original_max_draft_len
        max_total_draft_tokens = config.spec_dec_max_total_draft_tokens

    if isinstance(attn_metadata, TrtllmCoreMetadata):
        # Metadata v2 reads the speculative state from the step inputs.
        return

    if spec_tree_manager is not None:
        spec_tree_manager.slot_storage.fill_all_slot_ids(
            scheduled_requests.context_requests,
            scheduled_requests.generation_requests,
        )

    attn_metadata.update_spec_dec_param(
        batch_size=scheduled_requests.batch_size,
        is_spec_decoding_enabled=is_spec_dec_mode,
        is_spec_dec_tree=spec_metadata.is_spec_dec_tree,
        is_spec_dec_dynamic_tree=spec_metadata.is_spec_dec_dynamic_tree,
        max_draft_len=max_draft_len,
        max_total_draft_tokens=max_total_draft_tokens,
        spec_metadata=spec_metadata,
        spec_tree_manager=spec_tree_manager,
        num_contexts=scheduled_requests.num_context_requests,
    )


def samples_from_adp_head_shards(spec_metadata: SpecMetadata | None, mapping: Mapping) -> bool:
    """Whether attention-DP ranks sample target or draft rows from shards of a shared LM head."""
    return (
        mapping.enable_attention_dp
        and spec_metadata is not None
        and (
            spec_metadata.samples_from_vocab_shards
            or getattr(spec_metadata, "samples_greedy_from_vocab_shards", False)
        )
    )


def sync_group_all_greedy_sample(
    spec_metadata: SpecMetadata,
    mapping: Mapping,
    dist: Distributed | None,
    *,
    cuda_graph_runner: CUDAGraphRunner | None = None,
    batch: ScheduledRequests | None = None,
    confidence_enabled: bool = False,
) -> None:
    """All-gather the per-rank greedy flags and store the group AND.

    Why the sampling-path choice must be group-uniform under
    ADP + LM-head TP is documented on the anchor,
    ``SpecMetadata.group_all_greedy_sample``. Local contract: called once
    per iteration, right after ``update_is_all_greedy_sample`` and BEFORE
    the CUDA graph key is built. The gate is pure config (identical on
    every rank), so ranks also agree on whether the exchange happens; the
    gather spans the whole TP group, a superset of any LM-head-TP
    subgroup. A dedicated host all-gather rather than a piggyback on the
    ``all_rank_num_tokens`` exchange, which runs in ``prepare_inputs`` --
    after the graph key, too late for the key to see the synced value.

    Ranks that sample target rows from shards of a shared head also agree on
    the temperature-only variant, whose kernels exchange data across the
    group. Their flags ride the padding exchange of ``batch``'s forward
    (``one_model_sampling_mode``), which every rank runs before the key;
    only without one (CUDA graphs off) do they take the exchange here.
    """
    shard_sampling = samples_from_adp_head_shards(spec_metadata, mapping)
    # enable_lm_head_tp_in_adp implies enable_attention_dp (asserted in
    # Mapping.__init__), so ADP needs no separate check here. Confidence needs the
    # same group-uniform rejection decision even without LM-head TP.
    if not (
        (
            spec_metadata.use_rejection_sampling
            and (mapping.enable_lm_head_tp_in_adp or confidence_enabled)
        )
        or shard_sampling
    ):
        return
    local = (
        int(spec_metadata.is_all_greedy_sample) | int(spec_metadata.local_all_temperature_only) << 1
    )
    modes = (
        cuda_graph_runner.take_sampling_modes(batch)
        if shard_sampling and cuda_graph_runner is not None
        else None
    )
    if modes is None:
        modes = dist.tp_allgather_int64([local])[:, 0].tolist() if mapping.tp_size > 1 else [local]
    elif modes[mapping.tp_rank] != local:
        raise RuntimeError(
            f"rank {mapping.tp_rank} sent sampling mode {modes[mapping.tp_rank]} "
            f"for a batch whose scan gives {local}"
        )
    spec_metadata.group_all_greedy_sample = all(mode & 1 for mode in modes)
    # Also overwrite the live flag directly: this iteration's scan already
    # ran (update_is_all_greedy_sample just returned) and the CUDA graph
    # key reads the flag next -- the stored override only takes effect on
    # the NEXT rescan (populate), which is after key selection.
    spec_metadata.is_all_greedy_sample = spec_metadata.group_all_greedy_sample
    if shard_sampling and spec_metadata.samples_from_vocab_shards:
        spec_metadata.group_all_temperature_only = all(mode & 2 for mode in modes)
        spec_metadata.is_all_temperature_only = (
            spec_metadata.group_all_temperature_only and not spec_metadata.is_all_greedy_sample
        )


def supports_advanced_draft_sampling(spec_config: DecodingBaseConfig | None) -> bool:
    """Whether the engine may capture an advanced draft-sampling variant."""
    return not (
        getattr(spec_config, "enable_confidence_scheduling", False)
        and spec_config.use_rejection_sampling
    )


def validate_dspark_draft_sampling(
    spec_metadata: SpecMetadata,
    *,
    confidence_enabled: bool,
) -> None:
    """Reject unsupported group-uniform sampling before graph lookup."""
    if confidence_enabled and spec_metadata.wants_advanced_draft_sampling:
        raise ValueError(
            "DSpark confidence scheduling does not support advanced rejection "
            "draft sampling: confidence is conditioned on the greedy proposal prefix"
        )


def set_spec_metadata_all_rank_num_tokens(
    spec_metadata: SpecMetadata,
    spec_all_rank_num_tokens: list[int],
    all_rank_num_seqs: list[int],
    all_rank_num_gens: list[int] | None = None,
    all_rank_draft_lens: list[int] | None = None,
) -> None:
    # Eagle3 / MTP-eagle one-model use subseq_all_rank_num_tokens for
    # draft loop iterations i>0 (per-sequence counts, since each
    # sequence contributes one token per iteration).
    spec_metadata.all_rank_num_tokens = spec_all_rank_num_tokens
    spec_metadata.all_rank_num_seqs = all_rank_num_seqs
    # DSpark can draft only after the target processes the current bonus token,
    # because it consumes captured target-layer hidden states for that token.
    # Prefill computes hidden states for prompt tokens; the first generated token
    # is sampled from the last prompt logits and has not itself passed through the
    # target layers. Thus context requests seed the rolling window but do not run
    # the draft. On mixed steps, num_seqs therefore over-counts the draft MoE
    # workload; gen-only per-rank counts keep the FUSED_COMM (DeepGEMM MegaMoE)
    # chunk loop identical across EP ranks.
    if all_rank_num_gens is not None:
        spec_metadata.all_rank_num_gens = all_rank_num_gens
    # Each rank picks its draft length from its own batch, so a rank whose
    # schedule turned speculation off still has to know whether a peer drafts.
    if all_rank_draft_lens is not None:
        spec_metadata.all_rank_draft_lens = all_rank_draft_lens
    if (
        spec_metadata.spec_dec_mode.is_mtp_eagle_one_model()
        or spec_metadata.spec_dec_mode.is_eagle3_one_model()
    ):
        spec_metadata.subseq_all_rank_num_tokens = all_rank_num_seqs
