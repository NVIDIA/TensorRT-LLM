# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolved settings for scheduled decoder execution."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from tensorrt_llm.llmapi.llm_args import CudaGraphConfig, PrefillCudaGraphBackend, SpeculativeConfig

from ..interface import RunnerConfig

if TYPE_CHECKING:
    from tensorrt_llm.watermark.config import WatermarkConfig


@dataclass(frozen=True)
class DecoderRunnerConfig(RunnerConfig):
    """Capacities and graph/compile settings resolved by the engine."""

    dtype: torch.dtype
    enable_attention_dp: bool
    disable_overlap_scheduler: bool
    is_spec_decode: bool
    spec_config: SpeculativeConfig | None
    max_draft_len: int
    max_total_draft_tokens: int
    max_draft_loop_tokens: int
    original_max_draft_len: int
    original_max_total_draft_tokens: int
    spec_dec_max_total_draft_tokens: int
    num_seq_slots: int
    cuda_graph_config: CudaGraphConfig | None
    cuda_graph_batch_sizes: list[int]
    cuda_graph_padding_enabled: bool
    max_cuda_graph_batch_size: int
    prefill_cuda_graph_backend: PrefillCudaGraphBackend
    prefill_cuda_graph_num_tokens: list[int]
    enable_in_graph_sampling: bool
    torch_compile_enabled: bool
    torch_compile_piecewise_cuda_graph: bool
    torch_compile_prefill_only: bool
    compile_only_piecewise_graphs: bool
    use_mrope: bool
    is_multimodal: bool
    mm_encoder_cache_enabled: bool
    enable_autotuner: bool
    cuda_graph_specialize_lora: bool
    # The one-engine worker samples greedy and temperature-only target rows from vocabulary shards.
    samples_from_vocab_shards: bool
    # The one-engine worker samples greedy target or draft rows from vocabulary shards without
    # capturing a sharded temperature-only graph variant.
    samples_greedy_from_vocab_shards: bool = field(default=False, kw_only=True)
    # Require attention-DP ranks to agree on exact CUDA graph capture keys before replay.
    agree_adp_capture_keys: bool = field(default=False, kw_only=True)
    # The model takes the one-engine speculative fast paths
    # (SpecDecOneEngineForCausalLM.spec_decode_fast_paths); False for a config
    # built without it. Keyword-only, so subclasses may still add required fields.
    spec_decode_fast_paths: bool = field(default=False, kw_only=True)
    # The one-engine spec worker draws the target tokens of temperature-only
    # batches on the LM head's vocab shard
    # (SpecDecOneEngineForCausalLM.spec_samples_sharded_temperature), so the
    # decode CUDA graphs capture the temperature-only variant.
    spec_samples_sharded_temperature: bool = field(default=False, kw_only=True)
    # Bad words a temperature-only request may carry when the worker bans only those on its
    # vocabulary shards (SpecMetadata.shard_max_bad_words); None when it applies every edit.
    spec_shard_max_bad_words: int | None = field(default=None, kw_only=True)
    guided_decoding_enabled: bool = field(default=False, kw_only=True)
    watermark_config: "WatermarkConfig | None" = field(default=None, kw_only=True)
    # The executor serves disaggregated (a cache transceiver is configured).
    is_disagg: bool = field(kw_only=True)
    # The model opts into loads-first MTP staging, CUDA graph padding and admissions.
    steady_decode_prepare: bool = field(default=False, kw_only=True)
