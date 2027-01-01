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
"""KV splits of the trtllm-gen GQA generation, chosen from the KV lengths of the step.

The kernel selection divides the SMs of the GPU evenly among the (request, KV head) pairs of a
generation launch. Each pair gets that number of CTAs, and at least one, and each CTA reads an equal
part of the pair's KV cache. This keeps the GPU busy when the requests have equal lengths. In a
batch with mixed lengths, the CTAs of the longest request still read after all others are done.

``TRTLLM_GQA_KV_SPLITS_BY_LENGTH=1`` lets a launch use more CTAs for each pair when its lengths call
for them, on SM100 and SM103. ``KvSplitRule`` makes the choice, and ``FmhaParams.min_kv_splits``
carries it to the kernel selection. An eager step makes the choice when it runs. A CUDA graph keeps
the split it was captured with, so the decode graphs are also keyed by the split
(``resolve_kv_splits_variants``). The query of a request is one token, or one token and its draft
tokens.
"""

from __future__ import annotations

import math
import os
from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, Optional

import torch

from tensorrt_llm._torch.attention.backends.interface import GraphVariant
from tensorrt_llm._torch.attention.metadata.core import GQA_KV_SPLITS_VARIANT
from tensorrt_llm._utils import env_switch, is_blackwell_datacenter
from tensorrt_llm.logger import logger

from .utils import get_multi_processor_count_for_device

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.mapping import Mapping

    from .phased import FmhaParams

GQA_KV_SPLITS_BY_LENGTH_ENV = "TRTLLM_GQA_KV_SPLITS_BY_LENGTH"
# With one of these at 1, the kernels give each (request, KV head) pair one CTA.
_DETERMINISTIC_ENVS = ("FORCE_DETERMINISTIC", "FORCE_ATTENTION_KERNEL_DETERMINISTIC")

# The FmhaParams.min_kv_splits that keeps the split of the kernel selection.
KERNEL_SELECTION_SPLITS = 0

# Splits per (request, KV head) of a launch with more splits. They give each SM about
# _TARGET_CTAS_PER_SM CTAs.
_MIN_SPLITS = 2
_MAX_SPLITS = 8
_TARGET_CTAS_PER_SM = 7
# Each CTA needs scratch for its partial result (68 KB at head dim 128). This limit bounds it.
_MAX_CTAS_PER_SM = 14
# Scratch rows of a CTA. A row holds head dim BF16 values and two FP32 softmax statistics.
_SCRATCH_ROWS_PER_CTA = 256
# KV bytes that the last CTA of a launch reads in the time that one more CTA per SM costs.
# Fitted on SM103 (B300) sweeps of forced splits and checked on SM100 (B200): the launch time of the
# rule is within 3% of the best split on average.
_CTA_OVERHEAD_BYTES = 450_000
# Query rows (heads per KV head x query tokens) of a pair that one CTA can process.
_MAX_QUERY_ROWS = 128

# Key of the last choice of an eager call in ``fmha_step_caches`` of the metadata.
_STEP_CACHE_KEY = "gqa_kv_splits"


class KvSplitRule(NamedTuple):
    """Chooses the KV splits per (request, KV head) of a GQA launch from its KV lengths."""

    num_heads: int
    num_kv_heads: int
    # Bytes of K and V that one KV head stores for a token.
    kv_bytes_per_token: int
    sm_count: int

    def own_splits(self, batch_size: int) -> int:
        """The splits that the kernel selection chooses for ``batch_size`` requests."""
        return max(1, self.sm_count // (batch_size * self.num_kv_heads))

    def split_budget(self, batch_size: int, query_len: int) -> Optional[int]:
        """The larger split of ``batch_size`` requests with ``query_len`` query tokens each.

        None when the launch keeps the split of the kernel selection.
        """
        if self.num_heads // self.num_kv_heads * query_len > _MAX_QUERY_ROWS:
            return None
        pairs_per_sm = batch_size * self.num_kv_heads / self.sm_count
        splits = min(_MAX_SPLITS, max(_MIN_SPLITS, int(_TARGET_CTAS_PER_SM / pairs_per_sm)))
        if splits <= self.own_splits(batch_size) or splits * pairs_per_sm > _MAX_CTAS_PER_SM:
            return None
        return splits

    def min_kv_splits(self, batch_size: int, query_len: int, longest: int, total: int) -> int:
        """``FmhaParams.min_kv_splits`` of a launch: the split budget if it makes the launch faster.

        The launch ends with its longest request. After a request of mean length is done, the CTAs
        of the longest one read the KV that it has beyond the mean. More splits divide this rest
        among more CTAs, but each added CTA costs time on its SM.

        Args:
            batch_size: Requests of the launch.
            query_len: Query tokens of each request, which are one token and the draft tokens.
            longest: KV length of its longest request, in tokens.
            total: Sum of the KV lengths of its requests, in tokens.
        """
        budget = self.split_budget(batch_size, query_len)
        if budget is None:
            return KERNEL_SELECTION_SPLITS
        own = self.own_splits(batch_size)
        rest_bytes = (longest - total / batch_size) * self.kv_bytes_per_token
        saved_bytes = rest_bytes * (1 / own - 1 / budget)
        # An SM runs whole CTAs.
        pairs = batch_size * self.num_kv_heads
        added_ctas_per_sm = math.ceil(budget * pairs / self.sm_count) - math.ceil(
            own * pairs / self.sm_count
        )
        if saved_bytes > _CTA_OVERHEAD_BYTES * added_ctas_per_sm:
            return budget
        return KERNEL_SELECTION_SPLITS


def _kv_splits_by_length_enabled() -> bool:
    if env_switch(GQA_KV_SPLITS_BY_LENGTH_ENV) is not True:
        return False
    if any(os.environ.get(name) == "1" for name in _DETERMINISTIC_ENVS):
        return False
    # The constants of the rule fit these GPUs only.
    if is_blackwell_datacenter():
        return True
    logger.warning_once(
        f"{GQA_KV_SPLITS_BY_LENGTH_ENV} is supported only on SM100 and SM103; ignoring it.",
        key="gqa_kv_splits_unsupported_sm",
    )
    return False


def split_scratch_reserve(model_config: "ModelConfig", max_batch_size: int) -> int:
    """Bytes of the largest scratch that a launch with more splits needs.

    The first launch that needs it can be an eager step after the KV cache took the free memory, so
    the KV cache sizing reserves it (``AttentionBackend.runtime_workspace_fixed_bytes``). A GQA
    drafter of an MLA or sparse target has no reserve. It uses the memory that the KV cache leaves.

    A launch with one request never gets more splits, because its longest KV length is also the mean.
    Thus, a ``max_batch_size`` of 1 needs no reserve.
    """
    from tensorrt_llm._torch.model_config import _get_kv_cache_layer_specs
    from tensorrt_llm._torch.pyexecutor.config_utils import is_mla

    if max_batch_size <= 1 or not _kv_splits_by_length_enabled():
        return 0
    config = model_config.pretrained_config
    if is_mla(config):
        return 0
    layer_specs = _get_kv_cache_layer_specs(model_config)
    if layer_specs:
        head_dim = max(spec.head_dim for spec in layer_specs)
    else:
        head_dim = getattr(config, "head_dim", None)
        if not isinstance(head_dim, int):
            head_dim = config.hidden_size // config.num_attention_heads
    ctas = _MAX_CTAS_PER_SM * get_multi_processor_count_for_device(torch.cuda.current_device())
    row_bytes = head_dim * torch.bfloat16.itemsize + 2 * torch.float32.itemsize
    return ctas * _SCRATCH_ROWS_PER_CTA * row_bytes


def resolve_kv_split_rule(attn: "TrtllmAttention") -> Optional[KvSplitRule]:
    """The rule of a layer that splits its KV by length; None keeps the kernel selection's split.

    MLA, sparse attention and the layers with GQA decode libraries (``fmha/gqa_decode.py``) have no
    rule.
    """
    if not _kv_splits_by_length_enabled():
        return None
    if attn.is_mla_enable or attn.sparse_params is not None or attn.gqa_decode is not None:
        return None
    if attn.has_fp4_kv_cache:
        return None
    kv_bytes = 1 if attn.has_fp8_kv_cache else 2
    return KvSplitRule(
        num_heads=attn.num_heads,
        num_kv_heads=attn.num_kv_heads,
        kv_bytes_per_token=2 * attn.head_dim * kv_bytes,
        sm_count=get_multi_processor_count_for_device(torch.cuda.current_device()),
    )


def generation_min_kv_splits(rule: KvSplitRule, params: "FmhaParams") -> int:
    """``FmhaParams.min_kv_splits`` of a generation call of a layer with ``rule``."""
    meta = params.meta
    if (
        # The metadata of these calls does not hold the lengths of their KV.
        params.is_prepared_query
        or params.is_cross
        or meta.enable_helix
        # The rule is not fitted for these calls.
        or meta.beam_width != 1
        or (params.use_spec_decoding and meta.is_spec_dec_tree)
    ):
        return KERNEL_SELECTION_SPLITS
    longest = params.max_past_kv_length
    if 0 < params.cyclic_attention_window_size < longest:
        # The sliding window bounds what each request reads, so the lengths do not differ much.
        return KERNEL_SELECTION_SPLITS
    if meta.is_cuda_graph:
        if not meta.decode_graph_variant(GQA_KV_SPLITS_VARIANT):
            return KERNEL_SELECTION_SPLITS
        # The value is the split of the rule that chose the graph. This layer can have another rule.
        budget = rule.split_budget(params.batch_size, params.input_seq_length)
        return KERNEL_SELECTION_SPLITS if budget is None else budget
    # The layers of a step share the choice, because each layer would add up the same lengths again.
    # Some decode steps do not empty the step caches, so the cache holds only the last launch.
    launch = (rule, params.batch_size, params.input_seq_length, longest)
    splits = meta.fmha_step_caches.get(_STEP_CACHE_KEY, {}).get(launch)
    if splits is None:
        # The metadata's total KV length is that of the step. A draft pass after the first one also
        # generates for the context requests of the step, so add up the rows of this call.
        rows = slice(params.seq_offset, params.seq_offset + params.batch_size)
        total = int(meta.kv_lens_runtime[rows].sum())
        splits = rule.min_kv_splits(params.batch_size, params.input_seq_length, longest, total)
        meta.fmha_step_caches[_STEP_CACHE_KEY] = {launch: splits}
    return splits


def _replayable_splits(splits: int, captured: Sequence[int]) -> int:
    """The captured split nearest to ``splits``. Any graph of a shape serves all of its steps."""
    return min(captured, key=lambda other: abs(other - splits), default=splits)


def kv_splits_variant(rule: KvSplitRule, max_seq_len: int) -> GraphVariant:
    """The KV splits as a graph variant. The value is ``min_kv_splits`` of a layer with ``rule``.

    A shape has a second value only when its requests can be uneven enough for more splits. The most
    uneven batch has one request of ``max_seq_len`` tokens and no KV in the others.
    """

    def values(batch_size: int, draft_len: int) -> tuple[int, ...]:
        most = rule.min_kv_splits(batch_size, 1 + draft_len, longest=max_seq_len, total=max_seq_len)
        if most == KERNEL_SELECTION_SPLITS:
            return (KERNEL_SELECTION_SPLITS,)
        return (KERNEL_SELECTION_SPLITS, most)

    def of_step(batch_size: int, draft_len: int, kv_lens: list[int]) -> int:
        return rule.min_kv_splits(batch_size, 1 + draft_len, max(kv_lens, default=0), sum(kv_lens))

    return GraphVariant(
        name=GQA_KV_SPLITS_VARIANT, values=values, of_step=of_step, replayable=_replayable_splits
    )


def _target_layer_rules(model: torch.nn.Module, max_seq_len: int) -> Counter[KvSplitRule]:
    """The rules of the target layers that can read KV of ``max_seq_len`` tokens."""
    from tensorrt_llm._torch.attention.attention import Attention
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

    from .trtllm_gen import TrtllmGenFmha

    # The encoders of a multimodal model do not decode.
    decoder = getattr(model, "llm", model)
    # Some models also have the MTP layers of the drafter in the layer list of the target.
    drafter = getattr(decoder, "draft_model", None)
    draft_modules = set() if drafter is None else set(drafter.modules())
    rules: Counter[KvSplitRule] = Counter()
    for module in decoder.modules():
        if not isinstance(module, Attention) or module in draft_modules:
            continue
        # Models use one of these names for the sliding window of a layer.
        window = getattr(module, "attention_window_size", getattr(module, "sliding_window", None))
        if window is not None and 0 < window < max_seq_len:
            continue
        if isinstance(module.attn, TrtllmAttention):
            rules.update(
                fmha.kv_split_rule
                for fmha in module.attn._fmha_manager.fmha_libs
                if isinstance(fmha, TrtllmGenFmha) and fmha.kv_split_rule is not None
            )
    return rules


def resolve_kv_splits_variants(
    *, kv_cache_manager: Any, model: torch.nn.Module, mapping: Mapping
) -> list[GraphVariant]:
    """The KV splits variant of the model; none when no target layer has a rule.

    One graph serves all layers, so the rule that most target layers have chooses the graph of a
    step. In a graph with more splits, each layer takes the split budget of its own rule. Layers
    with a sliding window, beam search and Helix keep the split of the kernel selection
    (``generation_min_kv_splits``), so they do not call for a variant.
    """
    if not _kv_splits_by_length_enabled():
        return []
    max_seq_len = kv_cache_manager.max_seq_len
    rules = _target_layer_rules(model, max_seq_len)
    # The deprecated KV cache manager V1 has no such field. Its beam search captures spare graphs.
    beam_search = getattr(kv_cache_manager, "max_beam_width", 1) > 1
    if not rules or beam_search or mapping.has_cp_helix():
        logger.warning_once(
            f"{GQA_KV_SPLITS_BY_LENGTH_ENV}=1 has no effect on the decode CUDA graphs of this "
            "model.",
            key="gqa_kv_splits_without_graphs",
        )
        return []
    most_common_rule = rules.most_common(1)[0][0]
    return [kv_splits_variant(most_common_rule, max_seq_len)]


__all__ = [
    "GQA_KV_SPLITS_BY_LENGTH_ENV",
    "KERNEL_SELECTION_SPLITS",
    "KvSplitRule",
    "generation_min_kv_splits",
    "kv_splits_variant",
    "resolve_kv_split_rule",
    "resolve_kv_splits_variants",
    "split_scratch_reserve",
]
