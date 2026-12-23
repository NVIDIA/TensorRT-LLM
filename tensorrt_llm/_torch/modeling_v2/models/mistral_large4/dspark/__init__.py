# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-level DSpark worker and vocab-parallel soft-cap RNN-Markov head orchestration."""

from .vp_markov import (
    SoftcapVocabParallelHead,
    VocabShardedLogits,
    rnn_markov_chain_tokens,
    shard_argmax_softcap,
    tp_pair_exchange,
)
from .worker import MistralLarge4DSparkWorker

__all__ = [
    "MistralLarge4DSparkWorker",
    "SoftcapVocabParallelHead",
    "VocabShardedLogits",
    "rnn_markov_chain_tokens",
    "shard_argmax_softcap",
    "tp_pair_exchange",
]
