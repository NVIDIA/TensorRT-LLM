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
"""
Engram module implementation for TensorRT-LLM PyTorch backend.

The Engram module provides n-gram based hash embeddings that augment
transformer hidden states with local context information.

All operations run on device:
  - Hash IDs (GPU) → embedding → flatten → linear projections (GEMMs)
    → normed keys + projected value
  - GPU main stream forward: SDP gating + short conv
"""

import ctypes
import hashlib
import math
import os
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from cuda.bindings import runtime as cudart
from tokenizers import Regex, normalizers
from torch import nn
from transformers import AutoTokenizer

from tensorrt_llm._torch.host_staging import copy_host_to_device
from tensorrt_llm._torch.kernels.blackwell.engram.decode_hash import (
    DECODE_REFRESH_MAX_ROWS,
    compile_engram_decode_hash,
    compile_engram_decode_refresh,
)
from tensorrt_llm._torch.kernels.blackwell.engram.lookup import (
    check_lookup_geometry,
    compile_engram_lookup,
    packed_row_bytes,
)
from tensorrt_llm._utils import CUASSERT, is_blackwell_datacenter, prefer_pinned
from tensorrt_llm.logger import logger

from ._fabric import FabricShard
from ._host_memory import (
    HostNumaMem,
    HostNumaOutOfMemoryError,
    HostRegisteredMem,
    ImportedFabricMem,
    ImportedHostMem,
    host_numa_mem,
    host_numa_node,
    node_gpu_numa_nodes,
)
from ._node_share import NodeShare
from .functional import engram_history_scatter

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import KeyType
    from tensorrt_llm.llmapi.llm_args import EngramFabricConfig

# Default Engram embedding vocabulary size per n-gram level.
# Derived from the DeepSeek-V3 tokenizer vocab size (129280) scaled by 5.
_DEFAULT_ENGRAM_VOCAB_SIZE = 129280 * 5
_HistorySeed = tuple[int, tuple[int, ...], tuple[bool, ...] | None]


@dataclass(frozen=True)
class EngramPreReplayHook:
    """A graph hook whose Engram refresh can be staged with the decode inputs."""

    provider: "EngramHashProvider"
    refresh: Callable[["KeyType", int, dict[str, Any], dict[str, Any]], None]

    def __call__(
        self,
        key: "KeyType",
        num_tokens: int,
        static_tensors: dict[str, Any],
        current_inputs: dict[str, Any],
    ) -> None:
        self.refresh(key, num_tokens, static_tensors, current_inputs)


@dataclass(frozen=True)
class DecodeRefreshPlan:
    """Buffers of a one-launch decode refresh that later steps of the batch repeat: ``moduli``
    ``[layers, max_ngram - 1, heads]``, ``hashes`` ``[layers, tokens, (max_ngram - 1) * heads]``."""

    rows: torch.Tensor
    lookup: torch.Tensor
    history: torch.Tensor
    multipliers: torch.Tensor
    moduli: torch.Tensor
    hashes: torch.Tensor
    pad_id: int
    dead: int
    n_head: int
    max_ngram: int
    request_ids: Tuple[int, ...]
    request_rows: Tuple[int, ...]
    row_record: tuple
    shape_key: tuple
    cached: Dict[int, torch.Tensor]
    pending_seeds: tuple[tuple[int, _HistorySeed], ...] = ()


@dataclass
class EngramConfig:
    """Configuration for the Engram module.

    Attributes:
        tokenizer_name_or_path: Path or name of the HuggingFace tokenizer.
        engram_vocab_size: List of vocabulary sizes for each n-gram level (2-gram, 3-gram, etc.).
        max_ngram_size: Maximum n-gram size to compute hashes for.
        n_embed_per_ngram: Embedding dimension for each n-gram.
        n_head_per_ngram: Number of attention heads per n-gram.
        layer_ids: List of layer indices where Engram modules are applied.
        pad_id: Token ID used for padding.
        seed: Random seed for hash multiplier generation.
        kernel_size: Kernel size for the short convolution.
        hidden_size: Hidden dimension of the backbone model.
        hc_mult: Hyper-connection multiplier (number of residual streams).
        norm_eps: Epsilon for RMSNorm.
        dtype: Data type for model parameters (e.g., torch.float32, torch.bfloat16).
    """

    tokenizer_name_or_path: str = "deepseek-ai/DeepSeek-V3"
    engram_vocab_size: List[int] = field(
        default_factory=lambda: [_DEFAULT_ENGRAM_VOCAB_SIZE, _DEFAULT_ENGRAM_VOCAB_SIZE]
    )
    max_ngram_size: int = 3
    n_embed_per_ngram: int = 512
    n_head_per_ngram: int = 8
    layer_ids: List[int] = field(default_factory=lambda: [1, 15])
    pad_id: int = 2
    seed: int = 0
    kernel_size: int = 4
    hidden_size: int = 1024
    hc_mult: int = 4
    norm_eps: float = 1e-5
    dtype: Optional[torch.dtype] = None


class CompressedTokenizer:
    """Tokenizer wrapper that normalizes and compresses tokens.

    This class builds a lookup table mapping original token IDs to
    normalized/compressed token IDs, reducing vocabulary size for
    more efficient n-gram hashing.

    If a pre-built ``lookup_table`` (torch.Tensor of shape [vocab_size])
    and ``num_new_token`` count are provided, the tokenizer download is
    skipped entirely — useful to avoid cold-start network fetches.
    """

    def __init__(
        self,
        tokenizer_name_or_path: str,
        lookup_table: Optional[torch.Tensor] = None,
        num_new_token: Optional[int] = None,
    ):
        if lookup_table is not None and num_new_token is not None:
            self.lookup_table = lookup_table
            self.num_new_token = num_new_token
            return

        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name_or_path, trust_remote_code=True
        )

        SENTINEL = "\ue000"
        self.normalizer = normalizers.Sequence(
            [
                normalizers.NFKC(),
                normalizers.NFD(),
                normalizers.StripAccents(),
                normalizers.Lowercase(),
                normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
                normalizers.Replace(Regex(r"^ $"), SENTINEL),
                normalizers.Strip(),
                normalizers.Replace(SENTINEL, " "),
            ]
        )

        self.lookup_table, self.num_new_token = self._build_lookup_table()

    def __len__(self) -> int:
        return self.num_new_token

    def _build_lookup_table(self):
        old2new = {}
        key2new = {}
        new_tokens = []

        vocab_size = len(self.tokenizer)
        for tid in range(vocab_size):
            text = self.tokenizer.decode([tid], skip_special_tokens=False)

            if "\ufffd" in text:
                key = self.tokenizer.convert_ids_to_tokens(tid)
            else:
                norm = self.normalizer.normalize_str(text)
                key = norm if norm else text

            nid = key2new.get(key)
            if nid is None:
                nid = len(new_tokens)
                key2new[key] = nid
                new_tokens.append(key)
            old2new[tid] = nid

        lookup = torch.tensor([old2new[tid] for tid in range(vocab_size)], dtype=torch.long)

        return lookup, len(new_tokens)

    def _compress(self, input_ids: torch.Tensor) -> torch.Tensor:
        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.tensor(input_ids, dtype=torch.long)
        ids = input_ids.long()
        # Preserve negative padding IDs while compressing valid token IDs.
        vocab_size = len(self.lookup_table)
        compressed = self.lookup_table[ids.clamp(0, vocab_size - 1)]
        return torch.where(ids < 0, ids, compressed)

    def __call__(self, input_ids):
        return self._compress(input_ids)


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin primality test for n < 3.3e24."""
    if n < 2:
        return False
    if n < 4:
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    # Write n-1 as 2^r * d
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    # Witnesses sufficient for n < 3.3e24
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _find_next_prime(start: int, seen_primes: set) -> int:
    """Find the next prime number greater than start that is not in seen_primes."""
    candidate = start + 1
    while True:
        if _is_prime(candidate) and candidate not in seen_primes:
            return candidate
        candidate += 1


class NgramHashMapping:
    """Computes n-gram hash indices for embedding lookup.

    This class generates per-layer, per-head hash mappings for n-grams,
    using prime moduli to reduce hash collisions across heads.
    """

    def __init__(
        self,
        engram_vocab_size: List[int],
        max_ngram_size: int,
        n_embed_per_ngram: int,
        n_head_per_ngram: int,
        layer_ids: List[int],
        tokenizer_name_or_path: str,
        pad_id: int,
        seed: int,
    ):
        self.vocab_size_per_ngram = engram_vocab_size
        self.max_ngram_size = max_ngram_size
        self.n_embed_per_ngram = n_embed_per_ngram
        self.n_head_per_ngram = n_head_per_ngram
        self.pad_id = pad_id
        self.layer_ids = layer_ids

        self.compressed_tokenizer = CompressedTokenizer(
            tokenizer_name_or_path=tokenizer_name_or_path
        )
        self.tokenizer_vocab_size = len(self.compressed_tokenizer)
        if self.pad_id is not None:
            self.pad_id = int(self.compressed_tokenizer.lookup_table[self.pad_id].item())

        max_long = torch.iinfo(torch.long).max
        M_max = int(max_long // self.tokenizer_vocab_size)
        half_bound = max(1, M_max // 2)
        PRIME_1 = 10007

        self.layer_multipliers: Dict[int, torch.Tensor] = {}

        for layer_id in self.layer_ids:
            base_seed = int(seed + PRIME_1 * int(layer_id))
            # Use numpy RNG for deterministic reproducibility with existing
            # checkpoints — torch.Generator uses a different algorithm and
            # would produce incompatible multipliers for the same seed.
            g = np.random.default_rng(base_seed)
            r = g.integers(low=0, high=half_bound, size=(self.max_ngram_size,), dtype=np.int64)
            multipliers = torch.tensor(r * 2 + 1, dtype=torch.long)
            self.layer_multipliers[layer_id] = multipliers

        self.vocab_size_across_layers = self._calculate_vocab_size_across_layers()

    def _calculate_vocab_size_across_layers(self) -> Dict[int, List[List[int]]]:
        seen_primes = set()
        vocab_size_across_layers = {}

        for layer_id in self.layer_ids:
            all_ngram_vocab_sizes = []
            for ngram in range(2, self.max_ngram_size + 1):
                current_ngram_heads_sizes = []

                vocab_size = self.vocab_size_per_ngram[ngram - 2]
                num_head = self.n_head_per_ngram
                current_prime_search_start = vocab_size - 1

                for _ in range(num_head):
                    found_prime = _find_next_prime(current_prime_search_start, seen_primes)
                    seen_primes.add(found_prime)
                    current_ngram_heads_sizes.append(found_prime)
                    current_prime_search_start = found_prime

                all_ngram_vocab_sizes.append(current_ngram_heads_sizes)
            vocab_size_across_layers[layer_id] = all_ngram_vocab_sizes

        return vocab_size_across_layers

    def _get_ngram_hashes(
        self,
        input_ids: torch.Tensor,
        layer_id: int,
    ) -> torch.Tensor:
        x = input_ids.long()
        (T,) = x.shape

        multipliers = self.layer_multipliers[layer_id]

        def shift_k(k: int) -> torch.Tensor:
            if k == 0:
                return x
            return torch.nn.functional.pad(x, (k, 0), value=self.pad_id)[:T]

        base_shifts = [shift_k(k) for k in range(self.max_ngram_size)]

        all_hashes: List[torch.Tensor] = []

        for n in range(2, self.max_ngram_size + 1):
            n_gram_index = n - 2
            tokens = base_shifts[:n]
            mix = tokens[0] * multipliers[0]
            for k in range(1, n):
                mix = torch.bitwise_xor(mix, tokens[k] * multipliers[k])
            head_vocab_sizes = self.vocab_size_across_layers[layer_id][n_gram_index]

            for j in range(self.n_head_per_ngram):
                mod = int(head_vocab_sizes[j])
                all_hashes.append(mix % mod)

        return torch.stack(all_hashes, dim=1)

    def hash(self, input_ids) -> Dict[int, torch.Tensor]:
        """Compute hash indices for all configured layers.

        Args:
            input_ids: Token IDs of shape ``[T]``.

        Returns:
            Dictionary mapping layer_id to hash indices of shape ``[T, num_heads]``.
        """
        input_ids = self.compressed_tokenizer(input_ids)
        hash_ids_for_all_layers = {}
        for layer_id in self.layer_ids:
            hash_ids_for_all_layers[layer_id] = self._get_ngram_hashes(input_ids, layer_id=layer_id)
        return hash_ids_for_all_layers

    def hash_single_layer(self, input_ids, layer_id: int) -> torch.Tensor:
        """Compute hash indices for a single layer.

        Args:
            input_ids: Token IDs of shape ``[T]`` (already compressed or raw).
            layer_id: The layer to compute hashes for.

        Returns:
            Hash indices of shape ``[T, num_heads]``.
        """
        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.tensor(input_ids, dtype=torch.long)
        return self._get_ngram_hashes(input_ids, layer_id=layer_id)


class EngramHashProvider:
    """Computes and caches n-gram hash indices for all Engram layers.

    Hash computation runs on GPU using PyTorch and fused decode kernels. CPU-side
    ``NgramHashMapping`` is used only at init to derive constants
    (lookup table, multipliers, moduli) and then discarded.

    With ``use_ring_history``, consecutive tokens and their n-gram prefix must fit in one ring.
    Call ``seed_context_history`` before resuming a context outside the retained window.

    Usage:
        # At model initialization
        hash_provider = EngramHashProvider(config)

        # At each forward pass
        hash_cache = hash_provider.compute_hashes(input_ids)

        # In each Engram layer
        precomputed = engram_layer.precompute(hash_cache[layer_id])
        output = engram_layer(hidden_states, precomputed=precomputed)
    """

    # Limit automatic selection to validated budgets. Retain rollback depth independently.
    RING_TOKEN_BUDGET = 4096
    MIN_RING_COLUMNS = 4096

    @classmethod
    def for_model(
        cls,
        config: EngramConfig,
        *,
        attention_dp: bool,
        max_num_tokens: int,
        max_seq_len: int | None,
    ) -> "EngramHashProvider":
        """Select the history layout before the first allocation.

        Args:
            config: Engram parameters, including the n-gram prefix length.
            attention_dp: Attention DP bypasses dense-only TP staging.
            max_num_tokens: Upper bound on tokens per forward.
            max_seq_len: Dense row length before power-of-two rounding, if known.
        """
        columns = max(cls.MIN_RING_COLUMNS, max_num_tokens + config.max_ngram_size - 1)
        width = 1 << (columns - 1).bit_length()
        # Dense rows round up to a power of two and use half the bytes per cell.
        use_ring = (
            attention_dp
            and 0 < max_num_tokens <= cls.RING_TOKEN_BUDGET
            and (max_seq_len is None or max_seq_len > width)
        )
        provider = cls(config, use_ring_history=use_ring)
        provider._ring_columns = width
        return provider

    def __init__(self, config: EngramConfig, *, use_ring_history: bool = False) -> None:
        self.config = config
        self._use_ring_history = use_ring_history
        self._ring_columns = self.MIN_RING_COLUMNS

        # Use NgramHashMapping only to derive constants, then discard it.
        hash_mapping = NgramHashMapping(
            engram_vocab_size=config.engram_vocab_size,
            max_ngram_size=config.max_ngram_size,
            n_embed_per_ngram=config.n_embed_per_ngram,
            n_head_per_ngram=config.n_head_per_ngram,
            layer_ids=config.layer_ids,
            tokenizer_name_or_path=config.tokenizer_name_or_path,
            pad_id=config.pad_id,
            seed=config.seed,
        )

        # Store vocab sizes directly (needed by Engram layer init).
        self._vocab_size_across_layers = hash_mapping.vocab_size_across_layers

        # GPU tensors for on-device hash computation.
        # Created on CPU and lazily moved to GPU on first use.
        self._lookup_table = hash_mapping.compressed_tokenizer.lookup_table.clone()
        self._pad_id = hash_mapping.pad_id

        self._multipliers: Dict[int, torch.Tensor] = {}
        self._modules: Dict[int, List[torch.Tensor]] = {}
        # The same moduli as plain Python ints. They are static, so reading them
        # out of the device tensors above with `.item()` inside the per-head hash
        # loop costs one host sync per (layer, n-gram, head) -- 48 per forward on
        # V4.1-Flash -- for values known at construction time.
        self._moduli_ints: Dict[int, List[List[int]]] = {}
        for layer_id in config.layer_ids:
            self._multipliers[layer_id] = hash_mapping.layer_multipliers[layer_id].clone()
            self._modules[layer_id] = [
                torch.tensor(ngram_head_sizes, dtype=torch.long)
                for ngram_head_sizes in hash_mapping.vocab_size_across_layers[layer_id]
            ]
            self._moduli_ints[layer_id] = [
                [int(size) for size in ngram_head_sizes]
                for ngram_head_sizes in hash_mapping.vocab_size_across_layers[layer_id]
            ]
        self._moduli_keys = {
            layer_id: tuple(tuple(moduli) for moduli in self._moduli_ints[layer_id])
            for layer_id in config.layer_ids
        }

        self._device: Optional[torch.device] = None

        # Per-shape output buffers: a CUDA graph reads its shape's buffers by address, so the shapes
        # of CUDA graphs (captured, or hashed by a graph shape's eager forward) keep theirs for good;
        # of the other shapes only the latest is retained, as eager passes (context steps) come in
        # arbitrary token counts. _cached_hashes selects the most recently computed shape.
        self._cached_hashes: Optional[Dict[int, torch.Tensor]] = None
        self._cached_hashes_store: Dict[tuple, Dict[int, torch.Tensor]] = {}
        self._captured_shapes: set = set()
        # Per shape: ``[layers, rows, heads]`` whose layer views are that shape's cached buffers.
        self._cached_hash_stacks: Dict[tuple, torch.Tensor] = {}
        self._multiplier_stack: Optional[torch.Tensor] = None
        self._moduli_stack = tuple(self._moduli_keys[layer_id] for layer_id in config.layer_ids)
        self._decode_refresh_moduli: Optional[torch.Tensor] = None

        # Per-request history of compressed token ids, so that an n-gram at a
        # decode step can reach the tokens that preceded it. Without this the
        # look-back can only see the tokens inside the current forward, which is
        # correct for a prefill and wrong for every generation step: a decode
        # forward carries exactly one token per sequence, so every n-gram would
        # degenerate to (pad, ..., pad, tok). Mirrors ``NgramHashState.cache`` in
        # the reference implementation, which keeps the same per-sequence buffer
        # for the same reason.
        #
        # Slot = position & (width - 1). Negative positions never write ring cells.
        # Dense rows store int32 IDs. Ring cells store the absolute position in the high
        # 32 bits and the same signed int32 ID in the low bits. A stale tag means a gap.
        self._history: Optional[torch.Tensor] = None
        self._history_row_of: Dict[int, int] = {}
        self._history_free_rows: List[int] = []
        self._pending_history_seeds: dict[int, _HistorySeed] = {}
        self._history_host_staging: dict = {}
        self._decode_row_map: tuple[tuple, torch.Tensor] | None = None

    def _ensure_on_device(self, device: torch.device):
        """Move hash tensors to the specified device (lazy, once)."""
        if self._device == device:
            return
        self._lookup_table = self._lookup_table.to(device)
        for layer_id in list(self._multipliers.keys()):
            self._multipliers[layer_id] = self._multipliers[layer_id].to(device)
            self._modules[layer_id] = [m.to(device) for m in self._modules[layer_id]]
        self._device = device

    # Excluded image tokens and unwritten history stop n-grams across forwards.
    _DEAD = -1

    def queue_history_seed(
        self,
        request_id: int,
        start_position: int,
        token_ids: list[int],
        token_mask: list[bool] | None = None,
    ) -> None:
        """Stage a new request's raw-token lookback before its first GEN forward.

        Only the final ``max_ngram_size - 1`` prompt tokens are needed. Delay
        device writes until the complete forward batch has reserved its rows.
        False ``token_mask`` entries mark image boundaries.
        """
        if start_position < 0 or len(token_ids) >= self.config.max_ngram_size:
            raise ValueError("Engram history seeds must be a nonnegative, bounded lookback")
        if token_mask is not None and len(token_mask) != len(token_ids):
            raise ValueError("Engram history token_mask must have one entry per token")
        self.release_request_state(request_id)
        self._pending_history_seeds[request_id] = (
            start_position,
            tuple(token_ids),
            tuple(token_mask) if token_mask is not None else None,
        )

    def release_request_state(self, request_id: int) -> None:
        """Discard pending and resident history ownership on completion or cancellation."""
        self._pending_history_seeds.pop(request_id, None)
        row = self._history_row_of.pop(request_id, None)
        if row is not None:
            self._history_free_rows.append(row)

    @torch.inference_mode()
    def reset_drained_history(self) -> int | None:
        """Clear released rows without changing the storage used by CUDA graphs."""
        if self._history_row_of or self._pending_history_seeds:
            raise RuntimeError("Engram requests or pending history seeds remain.")
        self._decode_row_map = None
        if self._history is None:
            return None
        self._history.fill_(self._DEAD)
        return self._history.data_ptr()

    def _upload_history_tensor(self, key: str, value: torch.Tensor) -> torch.Tensor:
        result = torch.empty_like(value, device=self._history.device)
        copy_host_to_device(self._history_host_staging, (key, result.device), result, value)
        return result

    def _write_history(
        self,
        slots: list[int],
        positions: list[int],
        raw: list[int],
        text_mask: list[bool],
    ) -> None:
        if not raw:
            return
        # Upload the small lookback batch once. The pinned ring retains each
        # source until its DMA completes, including when the host runs ahead.
        fields = [slots, positions, raw]
        if text_mask:
            fields.append(text_mask)
        packed = self._upload_history_tensor(
            "lookback", torch.tensor(fields, dtype=torch.long, device="cpu")
        )
        row_ids, position_ids, raw_ids = packed[:3].unbind(0)
        compressed = self._lookup_table[raw_ids]
        if text_mask:
            compressed = torch.where(packed[3].bool(), compressed, self._DEAD)
        self._scatter_history(row_ids, position_ids, compressed)

    def _scatter_history(
        self, rows: torch.Tensor, positions: torch.Tensor, compressed: torch.Tensor
    ) -> None:
        if self._use_ring_history and compressed.is_cuda:
            engram_history_scatter(
                compressed.contiguous(),
                positions.contiguous(),
                rows.contiguous(),
                token_mask=None,
                lookup_table=None,
                history=self._history,
                dead=self._DEAD,
            )
        elif self._use_ring_history:
            live = positions >= 0
            rows, positions, compressed = rows[live], positions[live], compressed[live]
            cells = (positions.long() << 32) | (compressed.long() & 0xFFFFFFFF)
            self._history[rows, positions & (self._history.shape[1] - 1)] = cells
        else:
            self._history[rows, positions] = compressed.to(torch.int32)

    def _consume_history_seeds(
        self, request_ids: list[int], rows: list[int], max_seq_len: int
    ) -> None:
        if not self._pending_history_seeds:
            return
        slots, positions, raw, text_mask, consumed = [], [], [], [], []
        for request_id, row in zip(request_ids, rows, strict=True):
            seed = self._pending_history_seeds.get(request_id)
            if seed is None:
                continue
            start, token_ids, token_mask = seed
            end = start + len(token_ids)
            if end > (max_seq_len if self._use_ring_history else self._history.shape[1]):
                raise ValueError("Engram history seed exceeds the configured sequence length")
            slots.extend([row] * len(token_ids))
            positions.extend(range(start, end))
            raw.extend(max(0, min(token, self._lookup_table.shape[0] - 1)) for token in token_ids)
            text_mask.extend(token_mask if token_mask is not None else [True] * len(token_ids))
            consumed.append(request_id)
        self._write_history(slots, positions, raw, text_mask)
        for request_id in consumed:
            del self._pending_history_seeds[request_id]

    def _reserve_history_rows(
        self,
        request_ids: List[int],
        min_columns: int,
        device: torch.device,
        num_tokens: int = 0,
    ) -> List[int]:
        """Reserve rows without discarding requests absent from this forward.

        Dense rows cover min_columns. Ring rows ignore that limit and cover the configured
        window and num_tokens plus the entire n-gram prefix.
        Deferred requests retain their history until ``release_request_state``.
        Recycled rows start with ``_DEAD`` cells so a completed request's tokens
        cannot enter another request's hash.
        """
        if self._use_ring_history:
            # Scatter can write the entire chunk before the first token reads its prefix.
            min_columns = max(self._ring_columns, num_tokens + self.config.max_ngram_size - 1)
        history = self._history
        if history is not None and history.device == device and history.shape[1] >= min_columns:
            try:
                return [self._history_row_of[request_id] for request_id in request_ids]
            except KeyError:
                pass
        rows = self._history.shape[0] if self._history is not None else 0
        columns = self._history.shape[1] if self._history is not None else 0
        num_required_rows = len(self._history_row_of) + len(
            set(request_ids).difference(self._history_row_of)
        )
        needed_rows = max(rows, 1)
        while needed_rows < num_required_rows:
            needed_rows *= 2
        needed_columns = max(columns, 1)
        while needed_columns < min_columns:
            needed_columns *= 2

        if (
            history is None
            or history.device != device
            or needed_rows > rows
            or needed_columns > columns
        ):
            grown = torch.full(
                (needed_rows, needed_columns),
                self._DEAD,
                dtype=torch.int64 if self._use_ring_history else torch.int32,
                device=device,
            )
            if history is not None and history.device == device:
                if self._use_ring_history and needed_columns > columns:
                    # A wider mask preserves each old slot's low bits. Empty slots use
                    # their old indices so all scatter destinations remain distinct.
                    tags = history >> 32
                    slots = torch.arange(columns, device=device)
                    targets = torch.where(tags < 0, slots, tags & (needed_columns - 1))
                    grown[:rows].scatter_(1, targets, history)
                else:
                    grown[:rows, :columns] = history
            else:
                # A device change invalidates the row map along with the buffer.
                self._history_row_of = {}
            self._history = grown
            self._history_free_rows = [
                row for row in range(needed_rows) if row not in set(self._history_row_of.values())
            ]

        assigned: List[int] = []
        for request_id in request_ids:
            row = self._history_row_of.get(request_id)
            if row is None:
                row = self._history_free_rows.pop()
                # A recycled row still holds the previous request's tokens, which
                # would otherwise be hashed into this one's first n-grams.
                self._history[row].fill_(self._DEAD)
                self._history_row_of[request_id] = row
            assigned.append(row)
        return assigned

    def seed_context_history(
        self,
        request_ids: List[int],
        context_prefixes: Dict[int, Tuple[int, List[int]]],
        *,
        max_seq_len: int,
        device: torch.device,
        token_masks: dict[int, list[bool]] | None = None,
    ) -> None:
        """Restore bounded raw-token lookback before a context chunk is hashed.

        Each entry is ``request_id: (first_query_position, preceding_raw_ids)``.
        These tokens populate history only and never add attention/query rows.
        Generation peers retain their owned rows across context-only forwards.
        Optional per-request text masks preserve image boundaries.
        """
        if not context_prefixes:
            return
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Seed Engram context history before CUDA Graph capture")
        if len(set(request_ids)) != len(request_ids):
            raise ValueError("Engram history requires unique active request IDs")
        lookback = self.config.max_ngram_size - 1
        for request_id, (start, tokens) in context_prefixes.items():
            if request_id not in request_ids or not 0 <= start < max_seq_len:
                raise ValueError("Engram lookback does not belong to the active context")
            if len(tokens) != min(start, lookback):
                raise ValueError("Engram lookback must contain every available preceding token")
            token_mask = token_masks.get(request_id) if token_masks is not None else None
            if token_mask is not None and len(token_mask) != len(tokens):
                raise ValueError("Engram history token_mask must have one entry per token")
            if any(token < 0 or token >= self._lookup_table.numel() for token in tokens):
                raise ValueError("Engram lookback token is outside the tokenizer vocabulary")
        # An unindexed CUDA device refers to the current GPU. Compare concrete devices
        # so a partial context restore keeps the rows of deferred requests.
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self._ensure_on_device(device)
        rows = dict(zip(request_ids, self._reserve_history_rows(request_ids, max_seq_len, device)))
        slots, positions, raw, text_mask = [], [], [], []
        for request_id, (start, tokens) in context_prefixes.items():
            slots.extend([rows[request_id]] * len(tokens))
            positions.extend(range(start - len(tokens), start))
            raw.extend(tokens)
            if token_masks is not None:
                text_mask.extend(token_masks.get(request_id, [True] * len(tokens)))
        self._write_history(slots, positions, raw, text_mask)

    def _lookback_from_history(
        self,
        compressed: torch.Tensor,
        position_ids: torch.Tensor,
        seq_lens_host: torch.Tensor,
        request_ids: List[int],
        max_seq_len: Optional[int],
    ) -> List[torch.Tensor]:
        """Return the shifted n-gram inputs, reading across forward boundaries.

        Writes this forward's compressed ids into each request's row at their
        absolute positions, then gathers the ``max_ngram_size`` look-back slots
        out of the row. This replaces left-padding the current forward's token
        window, which silently substitutes ``pad_id`` for real history.
        """
        device = compressed.device
        positions = position_ids.view(-1).long()
        num_tokens = compressed.shape[0]

        # Sizing from the runtime's sequence-length ceiling keeps this off the
        # critical path: reading the true maximum off `positions` would mean a
        # device-to-host sync on every forward, and the ceiling is known up
        # front. Only a caller that cannot supply it pays for the sync.
        min_columns = max_seq_len
        if min_columns is None:
            min_columns = int(positions.max().item()) + 1 if num_tokens else 1
        rows = self._reserve_history_rows(request_ids, min_columns, device, num_tokens)
        self._consume_history_seeds(request_ids, rows, min_columns)
        # Expanded on the host and copied once, rather than by a device-side
        # `repeat_interleave`: the latter has to read the counts back to size its
        # output, which is a full sync on the critical path.
        row_of_token = self._upload_history_tensor(
            "token_rows",
            torch.repeat_interleave(
                torch.tensor(rows, dtype=torch.long, device="cpu"),
                seq_lens_host[: len(rows)].to(torch.long),
            ),
        )
        assert row_of_token.shape[0] == num_tokens, (
            f"engram history: seq_lens sum to {row_of_token.shape[0]} tokens but the "
            f"forward carries {num_tokens}"
        )

        self._scatter_history(row_of_token, positions, compressed)

        shifts: List[torch.Tensor] = []
        # `blocked` accumulates: once a shorter look-back is unusable every longer
        # one is too, so a single dead cell truncates the n-gram rather than
        # leaving a hole in the middle of it. This is the reference's rule.
        blocked = torch.zeros(num_tokens, dtype=torch.bool, device=device)
        for shift in range(self.config.max_ngram_size):
            previous = (positions - shift).clamp_min(0)
            if self._use_ring_history:
                cells = self._history[row_of_token, previous & (self._history.shape[1] - 1)]
                source = torch.where((cells >> 32) == previous, cells.int(), self._DEAD)
            else:
                source = self._history[row_of_token, previous]
            blocked = blocked | (positions < shift) | (source == self._DEAD)
            shifts.append(
                torch.where(
                    blocked,
                    torch.full_like(source, self._pad_id),
                    source,
                ).to(compressed.dtype)
            )
        return shifts

    def _decode_history_rows(
        self, rows: list[int], lengths: tuple[int, ...], device: torch.device
    ) -> torch.Tensor:
        # A stable batch needs no per-step DMA or host-buffer reuse wait. The
        # immutable map only runs on its allocation stream; a changed key gets
        # a new allocation, so pending readers cannot observe an overwrite.
        index = device.index if device.index is not None else torch.cuda.current_device()
        key = (device, torch._C._cuda_getCurrentRawStream(index), tuple(rows), lengths)
        if self._decode_row_map is not None and self._decode_row_map[0] == key:
            return self._decode_row_map[1]
        row_map = self._upload_history_tensor(
            "decode_rows",
            torch.tensor(rows, dtype=torch.long, device="cpu").repeat_interleave(
                torch.tensor(lengths)
            ),
        )
        self._decode_row_map = (key, row_map)
        return row_map

    def decode_refresh_plan(
        self,
        request_ids: List[int],
        seq_lens_host: torch.Tensor,
        num_tokens: int,
        max_seq_len: int,
    ) -> Optional[DecodeRefreshPlan]:
        """This batch's last one-launch refresh for a caller to repeat; None if host work is due."""
        request_ids = tuple(request_ids)
        history = self._history
        record = self._decode_row_map
        multipliers = self._multiplier_stack
        if (
            not is_blackwell_datacenter()
            or history is None
            or record is None
            or multipliers is None
            or self._pad_id is None
            or not request_ids
            or len(set(request_ids)) != len(request_ids)
            or len(request_ids) == num_tokens
            or num_tokens > DECODE_REFRESH_MAX_ROWS
            or type(max_seq_len) is not int
            or self._use_ring_history  # The fused TP staging kernel requires dense int32 rows.
            or history.shape[1] < max_seq_len
            or self._pending_history_seeds.keys() & set(request_ids)
        ):
            return None
        device = history.device
        rows = tuple(self._history_row_of.get(request_id) for request_id in request_ids)
        lengths = tuple(seq_lens_host[: len(request_ids)].tolist())
        stream = torch._C._cuda_getCurrentRawStream(
            device.index if device.index is not None else torch.cuda.current_device()
        )
        if record[0] != (device, stream, rows, lengths) or sum(lengths) != num_tokens:
            return None
        num_heads = (self.config.max_ngram_size - 1) * self.config.n_head_per_ngram
        shape_key = ((num_tokens, num_heads),) * len(self.config.layer_ids)
        cached = self._cached_hashes_store.get(shape_key)
        hashes = self._cached_hash_stacks.get(shape_key)
        if (
            cached is None
            or hashes is None
            or any(t.device != device for t in (multipliers, self._lookup_table, hashes))
        ):
            return None
        return DecodeRefreshPlan(
            rows=record[1],
            lookup=self._lookup_table,
            history=history,
            multipliers=multipliers,
            moduli=self._get_decode_refresh_moduli(device),
            hashes=hashes,
            pad_id=self._pad_id,
            dead=self._DEAD,
            n_head=self.config.n_head_per_ngram,
            max_ngram=self.config.max_ngram_size,
            request_ids=request_ids,
            request_rows=rows,
            row_record=record,
            shape_key=shape_key,
            cached=cached,
        )

    def admission_refresh_plan(
        self,
        request_ids: List[int],
        seq_lens_host: torch.Tensor,
        num_tokens: int,
        max_seq_len: int,
        max_seed_cells: int,
    ) -> Optional[
        Tuple[DecodeRefreshPlan, List[int], Tuple[list[int], list[int], list[int], list[bool]]]
    ]:
        """Reserve rows and collect the pending seeds of requests that join this forward:
        (plan, history rows, seed cells as rows / positions / ids / text flags) for one launch."""
        request_ids = tuple(request_ids)
        history = self._history
        multipliers = self._multiplier_stack
        if (
            history is None
            or multipliers is None
            or self._pad_id is None
            or num_tokens > DECODE_REFRESH_MAX_ROWS
            or type(max_seq_len) is not int
            or self._use_ring_history  # The fused TP staging kernel requires dense int32 rows.
            or history.shape[1] < max_seq_len
        ):
            return None
        lengths = tuple(seq_lens_host[: len(request_ids)].tolist())
        num_heads = (self.config.max_ngram_size - 1) * self.config.n_head_per_ngram
        shape_key = ((num_tokens, num_heads),) * len(self.config.layer_ids)
        cached = self._cached_hashes_store.get(shape_key)
        hashes = self._cached_hash_stacks.get(shape_key)
        device = history.device
        seeds = [self._pending_history_seeds.get(request_id) for request_id in request_ids]
        if (
            sum(lengths) != num_tokens
            or cached is None
            or hashes is None
            or any(t.device != device for t in (multipliers, self._lookup_table, hashes))
            or sum(len(seed[1]) for seed in seeds if seed is not None) > max_seed_cells
        ):
            return None
        if any(seed is not None and seed[0] + len(seed[1]) > history.shape[1] for seed in seeds):
            raise ValueError("Engram history seed exceeds the configured sequence length")
        rows = self._reserve_history_rows(list(request_ids), max_seq_len, device)
        cells = ([], [], [], [])
        pending_seeds = []
        top = self._lookup_table.shape[0] - 1
        for request_id, row, seed in zip(request_ids, rows, seeds):
            if seed is None:
                continue
            start, token_ids, token_mask = seed
            cells[0].extend([row] * len(token_ids))
            cells[1].extend(range(start, start + len(token_ids)))
            cells[2].extend(max(0, min(token, top)) for token in token_ids)
            cells[3].extend(token_mask if token_mask is not None else [True] * len(token_ids))
            pending_seeds.append((request_id, seed))
        stream = torch._C._cuda_getCurrentRawStream(
            device.index if device.index is not None else torch.cuda.current_device()
        )
        row_map = torch.empty(num_tokens, dtype=torch.long, device=device)
        row_record = ((device, stream, tuple(rows), lengths), row_map)
        plan = DecodeRefreshPlan(
            rows=row_map,
            lookup=self._lookup_table,
            history=self._history,
            multipliers=multipliers,
            moduli=self._get_decode_refresh_moduli(device),
            hashes=hashes,
            pad_id=self._pad_id,
            dead=self._DEAD,
            n_head=self.config.n_head_per_ngram,
            max_ngram=self.config.max_ngram_size,
            request_ids=request_ids,
            request_rows=tuple(rows),
            row_record=row_record,
            shape_key=shape_key,
            cached=cached,
            pending_seeds=tuple(pending_seeds),
        )
        return plan, rows, cells

    def _get_decode_refresh_moduli(self, device: torch.device) -> torch.Tensor:
        """Materialize the hash moduli for the fused staging kernel on first use."""
        moduli = self._decode_refresh_moduli
        if moduli is None or moduli.device != device:
            moduli = torch.tensor(self._moduli_stack, dtype=torch.long, device=device)
            self._decode_refresh_moduli = moduli
        return moduli

    def decode_refresh_plan_current(self, plan: DecodeRefreshPlan) -> bool:
        """Whether ``plan`` still describes this provider's refresh of its batch."""
        if (
            self._history is not plan.history
            or self._decode_row_map is not plan.row_record
            or self._cached_hashes_store.get(plan.shape_key) is not plan.cached
            or self._cached_hash_stacks.get(plan.shape_key) is not plan.hashes
        ):
            return False
        pending = self._pending_history_seeds
        if pending and any(request_id in pending for request_id in plan.request_ids):
            return False
        row_of = self._history_row_of
        return all(
            row_of.get(request_id) == row
            for request_id, row in zip(plan.request_ids, plan.request_rows)
        )

    def adopt_decode_refresh(self, plan: DecodeRefreshPlan) -> None:
        """Publish the row map and consume the seeds after the caller queues the refresh."""
        self._decode_row_map = plan.row_record
        for request_id, seed in plan.pending_seeds:
            if self._pending_history_seeds.get(request_id) is seed:
                del self._pending_history_seeds[request_id]
        self._cached_hashes = plan.cached

    def _compute_decode_hashes(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None,
        request_ids: list[int] | None,
        seq_lens_host: torch.Tensor | None,
        max_seq_len: int | None,
        token_mask: torch.Tensor | None,
        padded_num_tokens: int | None,
    ) -> dict[int, torch.Tensor] | None:
        # Incomplete host metadata keeps the general path. Capture already
        # returned its buffers. Single-token unique rows fuse the
        # scatter too. Multi-token requests, whose tokens read each other's
        # cells, and repeated CUDA graph dummy requests scatter in one launch
        # before any hash reads.
        if (
            not input_ids.is_cuda
            or input_ids.ndim != 1
            or not input_ids.is_contiguous()
            or input_ids.dtype not in (torch.int32, torch.int64)
            or position_ids is None
            or position_ids.device != input_ids.device
            or not position_ids.is_contiguous()
            or position_ids.numel() != input_ids.numel()
            or position_ids.dtype not in (torch.int32, torch.int64)
            or request_ids is None
            or not request_ids
            or seq_lens_host is None
            or seq_lens_host.device.type != "cpu"
            or seq_lens_host.ndim != 1
            or seq_lens_host.numel() < len(request_ids)
            or seq_lens_host.dtype not in (torch.int32, torch.int64)
            or type(max_seq_len) is not int
            or max_seq_len <= 0
            or self.config.max_ngram_size < 2
            or self.config.n_head_per_ngram < 1
            or not self.config.layer_ids
            or self._pad_id is None
            or (token_mask is not None and not token_mask.is_contiguous())
        ):
            return None
        lengths = tuple(seq_lens_host[: len(request_ids)].tolist())
        if min(lengths) < 1 or sum(lengths) != input_ids.numel():
            return None

        # Constants can move independently of retained history and captured
        # outputs. Keep cross-device calls on the general path instead of
        # passing another device's storage to a raw CuTe kernel.
        if self._history is not None and self._history.device != input_ids.device:
            return None
        num_tokens = input_ids.numel()
        num_output_tokens = padded_num_tokens if padded_num_tokens is not None else num_tokens
        num_heads = (self.config.max_ngram_size - 1) * self.config.n_head_per_ngram
        shape_key = ((num_output_tokens, num_heads),) * len(self.config.layer_ids)
        cached = self._cached_hashes_store.get(shape_key)
        if cached is not None and any(
            value.device != input_ids.device for value in cached.values()
        ):
            return None

        # Repeated IDs (CUDA graph padding) share one row; each distinct ID needs a row of its own.
        unique_ids = len(set(request_ids))
        scatter_first = unique_ids != len(request_ids) or len(request_ids) != input_ids.numel()
        # Off SM100/SM103 repeated IDs in dense rows keep the Torch scatter.
        torch_scatter = (
            unique_ids != len(request_ids)
            and not is_blackwell_datacenter()
            and not self._use_ring_history
        )
        rows = self._reserve_history_rows(request_ids, max_seq_len, input_ids.device, num_tokens)
        if len(set(rows)) != unique_ids:
            return None
        # Row assignment and seed consumption must happen even on a map hit:
        # a released request can immediately reuse the same physical row.
        self._consume_history_seeds(request_ids, rows, max_seq_len)
        row_map = self._decode_history_rows(rows, lengths, input_ids.device)
        if token_mask is not None:
            token_mask = token_mask.to(device=input_ids.device)
        if cached is None:
            stack = torch.empty(
                (len(self.config.layer_ids), num_output_tokens, num_heads),
                dtype=torch.long,
                device=input_ids.device,
            )
            cached = {layer_id: stack[i] for i, layer_id in enumerate(self.config.layer_ids)}
            self._retain_hashes(shape_key, cached)
            self._cached_hash_stacks[shape_key] = stack
        stack = self._cached_hash_stacks.get(shape_key)
        # Keep each request in one CTA. For example, 21 three-token drafts use 63 threads.
        tokens_per_cta = DECODE_REFRESH_MAX_ROWS
        if (
            self._use_ring_history
            and unique_ids == len(request_ids)
            and lengths.count(lengths[0]) == len(lengths)
        ):
            tokens_per_cta -= tokens_per_cta % lengths[0]
        elif not scatter_first or num_output_tokens > DECODE_REFRESH_MAX_ROWS:
            tokens_per_cta = 0
        if tokens_per_cta and stack is not None and is_blackwell_datacenter():
            if self._multiplier_stack is None or self._multiplier_stack.device != input_ids.device:
                self._multiplier_stack = torch.stack(
                    [self._multipliers[layer_id] for layer_id in self.config.layer_ids]
                ).to(input_ids.device)
            compile_engram_decode_refresh(
                self._moduli_stack,
                self._pad_id,
                self._DEAD,
                token_mask is not None,
                input_ids.dtype,
                position_ids.dtype,
                use_ring_history=self._use_ring_history,
                single_token=not scatter_first,
            )(
                input_ids.view(-1),
                position_ids.view(-1),
                row_map,
                None if token_mask is None else token_mask.view(-1).view(torch.uint8),
                self._lookup_table,
                self._history,
                self._multiplier_stack,
                stack,
                num_tokens,
                tokens_per_cta,
            )
            self._cached_hashes = cached
            return cached
        if torch_scatter:
            ids = input_ids.long().view(-1)
            compressed = self._lookup_table[ids.clamp(0, self._lookup_table.shape[0] - 1)]
            if token_mask is not None:
                compressed = torch.where(token_mask, compressed, self._DEAD)
            self._history[row_map, position_ids.view(-1).long()] = compressed.to(torch.int32)
        elif scatter_first:
            engram_history_scatter(
                input_ids,
                position_ids.view(-1),
                row_map,
                token_mask,
                self._lookup_table,
                self._history,
                self._DEAD,
            )
        mask = (
            None if scatter_first or token_mask is None else token_mask.view(-1).view(torch.uint8)
        )
        for index, layer_id in enumerate(self.config.layer_ids):
            compile_engram_decode_hash(
                self._moduli_keys[layer_id],
                self._pad_id,
                self._DEAD,
                index == 0 and not scatter_first,
                scatter_first,
                mask is not None,
                input_ids.dtype,
                position_ids.dtype,
                use_ring_history=self._use_ring_history,
            )(
                input_ids.view(-1),
                position_ids.view(-1),
                row_map,
                mask,
                self._lookup_table,
                self._history,
                self._multipliers[layer_id],
                cached[layer_id],
                num_tokens,
            )
        self._cached_hashes = cached
        return cached

    def compute_hashes(
        self,
        input_ids: torch.Tensor,
        seq_lens: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        request_ids: Optional[List[int]] = None,
        seq_lens_host: Optional[torch.Tensor] = None,
        max_seq_len: Optional[int] = None,
        token_mask: torch.Tensor | None = None,
        padded_num_tokens: Optional[int] = None,
        graph_shape: bool = False,
    ) -> Dict[int, torch.Tensor]:
        """Compute hash indices on GPU.

        Runs the compressed-tokenizer lookup, n-gram mixing, and modular
        hashing entirely on the device where ``input_ids`` resides.

        During CUDA graph capture, returns the buffers of the batch's shape and
        computes nothing: a replay runs no Python, so ``refresh_captured_hashes``
        fills them before every replay.

        Args:
            input_ids: Flattened token IDs of shape ``[T]`` on GPU.
                When the tensor contains multiple packed sequences, pass
                ``seq_lens`` so that n-gram hashing does not cross
                sequence boundaries.
            seq_lens: Optional 1-D tensor of per-sequence lengths.  When
                provided, shifted n-gram windows that would cross a
                sequence boundary are replaced with ``pad_id``.
            position_ids: Optional absolute position of each token, shape
                ``[T]``.  Together with ``request_ids`` this enables the
                per-request history buffer, which is what lets a generation
                step's n-grams reach the tokens that came before it.  Without
                both, the look-back is confined to this forward's tokens --
                correct for a whole-prompt prefill, wrong for decode.
            request_ids: Optional per-sequence request ids in the same order as
                ``seq_lens``, used to key the history buffer.
            token_mask: Optional ``[T]`` bool tensor, true for text. Image
                positions hash padding and block subsequent n-gram look-back.
            padded_num_tokens: Optional output row count for graph or collective
                padding. Only real input tokens update the request history.
            graph_shape: Whether this eager forward has a CUDA graph's shape (the
                graph's warmup). That shape keeps its buffers for good, so the
                graph's capture reads them even after other shapes' forwards.

        Returns:
            Dictionary mapping layer_id to hash indices as torch.Tensor
            of shape ``[T, num_heads]`` on the same device as input_ids.
        """
        if torch.cuda.is_current_stream_capturing():
            num_rows = padded_num_tokens if padded_num_tokens is not None else input_ids.numel()
            return self._captured_hash_buffers(num_rows, input_ids.device)

        device = input_ids.device
        self._ensure_on_device(device)

        T = input_ids.numel()
        if token_mask is not None and (token_mask.dtype != torch.bool or token_mask.shape != (T,)):
            raise ValueError("token_mask must be a bool tensor with one entry per token")
        if padded_num_tokens is not None and (
            type(padded_num_tokens) is not int or padded_num_tokens < T
        ):
            raise ValueError(
                "Engram padded_num_tokens must be an integer >= the input token count."
            )
        if graph_shape:
            # The capture may run with no eager forward of its shape right before it.
            num_heads = (self.config.max_ngram_size - 1) * self.config.n_head_per_ngram
            num_rows = padded_num_tokens if padded_num_tokens is not None else T
            self._captured_shapes.add(((num_rows, num_heads),) * len(self.config.layer_ids))

        decoded = self._compute_decode_hashes(
            input_ids,
            position_ids,
            request_ids,
            seq_lens_host,
            max_seq_len,
            token_mask,
            padded_num_tokens,
        )
        if decoded is not None:
            return decoded

        # 1. Compress token ids via lookup table (1-D)
        ids = input_ids.long().view(-1)
        vocab_size = self._lookup_table.shape[0]
        compressed = self._lookup_table[ids.clamp(0, vocab_size - 1)]
        if token_mask is not None:
            compressed = torch.where(token_mask.to(device=device), compressed, self._DEAD)

        use_history = (
            position_ids is not None and request_ids is not None and seq_lens_host is not None
        )
        if use_history:
            # 2. Shifted versions read out of the per-request history, which
            # spans forwards. Absolute positions and per-request rows make the
            # sequence-boundary masking below unnecessary: each sequence owns a
            # row and its own position origin, so a look-back cannot reach
            # another sequence's tokens in the first place.
            shifts = self._lookback_from_history(
                compressed, position_ids, seq_lens_host, list(request_ids), max_seq_len
            )
        else:
            # 2. Pre-compute shifted versions (left-padded with pad_id)
            shifts = [compressed]
            for k in range(1, self.config.max_ngram_size):
                padded = torch.nn.functional.pad(compressed, (k, 0), value=self._pad_id)
                shifts.append(padded[:T])

        # 2b. When input_ids is a packed/flattened tensor containing multiple
        # sequences, mask out shifted positions that cross sequence boundaries
        # so n-gram hashes stay within each sequence.
        if not use_history and seq_lens is not None and seq_lens.numel() > 1:
            cum_lens = torch.cumsum(seq_lens, dim=0)
            seq_starts = torch.cat(
                [
                    torch.zeros(1, device=device, dtype=cum_lens.dtype),
                    cum_lens[:-1],
                ]
            )
            positions = torch.arange(T, device=device)
            # Map each position to its owning sequence
            seq_idx = torch.searchsorted(cum_lens, positions, right=True)
            seq_idx = seq_idx.clamp(max=seq_lens.numel() - 1)
            pos_in_seq = positions - seq_starts[seq_idx]

            for k in range(1, self.config.max_ngram_size):
                boundary_mask = pos_in_seq < k  # [T]
                shifts[k][boundary_mask] = self._pad_id

        if not use_history and token_mask is not None:
            # Apply sequence boundaries first, so an image in the preceding
            # packed sequence cannot block this sequence's look-back.
            blocked = torch.zeros(T, dtype=torch.bool, device=device)
            for k, source in enumerate(shifts):
                blocked = blocked | (source == self._DEAD)
                shifts[k] = torch.where(blocked, self._pad_id, source)

        # 3. Compute hashes per layer
        result: Dict[int, torch.Tensor] = {}
        for layer_id in self.config.layer_ids:
            multipliers = self._multipliers[layer_id]
            all_hashes: List[torch.Tensor] = []

            for n in range(2, self.config.max_ngram_size + 1):
                n_gram_index = n - 2
                mix = shifts[0] * multipliers[0]
                for k in range(1, n):
                    mix = torch.bitwise_xor(mix, shifts[k] * multipliers[k])

                moduli = self._moduli_ints[layer_id][n_gram_index]
                for j in range(self.config.n_head_per_ngram):
                    head_hash = mix % moduli[j]
                    all_hashes.append(head_hash)

            result[layer_id] = torch.stack(all_hashes, dim=1)
            if padded_num_tokens is not None and padded_num_tokens > T:
                result[layer_id] = torch.nn.functional.pad(
                    result[layer_id], (0, 0, 0, padded_num_tokens - T)
                )

        # Update retained per-shape buffers in place to preserve captured addresses.
        shape_key = tuple(tuple(v.shape) for v in result.values())
        if shape_key in self._cached_hashes_store:
            cached = self._cached_hashes_store[shape_key]
            for layer_id, hashes in result.items():
                cached[layer_id].copy_(hashes)
            self._cached_hashes = cached
        else:
            self._retain_hashes(shape_key, result)
            self._cached_hashes = result
        return self._cached_hashes

    def _captured_hash_buffers(
        self, num_rows: int, device: torch.device
    ) -> Dict[int, torch.Tensor]:
        """The hash buffers of ``num_rows`` rows that a graph being captured reads.

        Retains them for as long as the provider lives. A shape no eager forward
        hashed as a graph shape (``graph_shape``), and none since another shape
        took its place, gets new buffers here, in the graph's memory pool,
        allocated without a kernel the graph would record.
        """
        num_heads = (self.config.max_ngram_size - 1) * self.config.n_head_per_ngram
        shape_key = ((num_rows, num_heads),) * len(self.config.layer_ids)
        cached = self._cached_hashes_store.get(shape_key)
        if cached is None:
            stack = torch.empty(
                (len(self.config.layer_ids), num_rows, num_heads), dtype=torch.long, device=device
            )
            cached = {layer_id: stack[i] for i, layer_id in enumerate(self.config.layer_ids)}
            self._cached_hashes_store[shape_key] = cached
            self._cached_hash_stacks[shape_key] = stack
        self._captured_shapes.add(shape_key)
        self._cached_hashes = cached
        return cached

    def _retain_hashes(self, shape_key: tuple, buffers: Dict[int, torch.Tensor]) -> None:
        """Retain a new shape's buffers, dropping the other shapes no captured graph reads."""
        for key in [k for k in self._cached_hashes_store if k not in self._captured_shapes]:
            del self._cached_hashes_store[key]
            self._cached_hash_stacks.pop(key, None)
        self._cached_hashes_store[shape_key] = buffers

    def refresh_captured_hashes(
        self,
        input_ids: torch.Tensor,
        *,
        seq_lens: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        request_ids: Optional[List[int]] = None,
        seq_lens_host: Optional[torch.Tensor] = None,
        max_seq_len: Optional[int] = None,
        token_mask: torch.Tensor | None = None,
        padded_num_tokens: Optional[int] = None,
    ) -> Dict[int, torch.Tensor]:
        """Refresh captured hash buffers before replay, after filling static inputs.

        Call outside capture: replay does not run Python or ``compute_hashes``.
        Reject new shapes, which allocate buffers while the graph reads old addresses.
        """
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "EngramHashProvider.refresh_captured_hashes() must not be called while the "
                "stream is capturing. It is the replay-path counterpart of the capture "
                "short-circuit in compute_hashes(), not a way around it."
            )

        known_shapes = set(self._cached_hashes_store)
        result = self.compute_hashes(
            input_ids,
            seq_lens=seq_lens,
            position_ids=position_ids,
            request_ids=request_ids,
            seq_lens_host=seq_lens_host,
            max_seq_len=max_seq_len,
            token_mask=token_mask,
            padded_num_tokens=padded_num_tokens,
        )
        shape_key = tuple(tuple(v.shape) for v in result.values())
        if shape_key not in known_shapes:
            raise RuntimeError(
                f"EngramHashProvider.refresh_captured_hashes() computed hashes of shape "
                f"{shape_key}, for which no captured graph is reading a buffer (known "
                f"shapes: {sorted(known_shapes)}). The recomputed values went into a fresh "
                "allocation, so the graph about to replay would still read stale hashes."
            )
        return result

    @property
    def layer_ids(self) -> List[int]:
        """Return the list of layer IDs that have Engram modules."""
        return self.config.layer_ids

    @property
    def vocab_size_across_layers(self) -> Dict[int, List[List[int]]]:
        """Return the vocabulary sizes for each layer and head."""
        return self._vocab_size_across_layers


def _bucket_offsets(list_of_N: List[int]) -> torch.Tensor:
    """Return per-head base rows shared by the dense and FP8 table layouts."""
    offsets = [0]
    for n in list_of_N[:-1]:
        offsets.append(offsets[-1] + n)
    return torch.tensor(offsets, dtype=torch.long)


class _CudaArrayInterfaceView:
    """Expose a device pointer as bytes; NumPy typestr has no FP8 spelling."""

    def __init__(
        self, ptr: int, shape: Tuple[int, ...], owner: ImportedFabricMem | None = None
    ) -> None:
        # PyTorch keeps the interface object until the last tensor view disappears.
        self.owner = owner
        self.__cuda_array_interface__ = {
            "shape": tuple(shape),
            "typestr": "|u1",
            "data": (int(ptr), False),
            "strides": None,
            "version": 3,
        }


def _uva_device_view(host_tensor: torch.Tensor) -> torch.Tensor:
    """Return a zero-copy CUDA view with the pinned tensor's shape and dtype.

    CUDA-allocated pinned memory shares its host and device address under UVA.
    The byte view requires contiguous single-byte storage to preserve strides.
    """
    if host_tensor.device.type != "cpu":
        raise ValueError(
            f"A UVA device view requires a pinned CPU tensor, got {host_tensor.device}."
        )
    if not host_tensor.is_pinned():
        raise ValueError(
            "A UVA device view requires page-locked host memory; this tensor is "
            "ordinary pageable memory, whose host address is not valid on the device."
        )
    if not host_tensor.is_contiguous():
        raise ValueError("A UVA device view requires a contiguous tensor.")
    if host_tensor.element_size() != 1:
        raise ValueError(
            f"A UVA device view is restricted to single-byte dtypes, got "
            f"{host_tensor.dtype} ({host_tensor.element_size()} bytes)."
        )
    view = torch.as_tensor(
        _CudaArrayInterfaceView(host_tensor.data_ptr(), host_tensor.shape),
        device=torch.device("cuda", torch.cuda.current_device()),
    )
    return view.view(host_tensor.dtype)


def _host_numa_table(shape: Tuple[int, ...], dtype: torch.dtype) -> Optional[torch.Tensor]:
    """Prefer host-NUMA VMM, with a registered host mapping if its node is full; None (the
    default pinned allocator) if VMM is unavailable or fails otherwise."""
    device = torch.cuda.current_device()
    numa_node = host_numa_node(device)
    if numa_node is None:
        return None
    nbytes = math.prod(shape) * dtype.itemsize
    # The driver API maps memory in the context current on this thread.
    CUASSERT(cudart.cudaSetDevice(device))
    try:
        host = host_numa_mem(nbytes, device, numa_node)
    except HostNumaOutOfMemoryError as error:
        if not _can_use_host_pointer(device):
            logger.warning(f"Engram: {error}; retrying with the default pinned allocator")
            return None
        logger.warning(
            f"Engram: {error}; retrying with CUDA-registered host memory under the process NUMA "
            "policy. Pages may span NUMA nodes; lookup performance may be lower."
        )
        host = HostRegisteredMem(nbytes, device)
    except RuntimeError as error:
        logger.warning(f"Engram: {error}; retrying with the default pinned allocator")
        return None
    return _host_bytes(host, nbytes).view(dtype).view(shape)


def _can_use_host_pointer(device: int) -> bool:
    """``device`` reads registered host memory at its host address."""
    (supported,) = CUASSERT(
        cudart.cudaDeviceGetAttribute(
            cudart.cudaDeviceAttr.cudaDevAttrCanUseHostPointerForRegisteredMem, device
        )
    )
    return bool(supported)


def _host_bytes(host: object, nbytes: int) -> torch.Tensor:
    """The first ``nbytes`` of a host mapping as a CPU tensor that keeps the mapping alive."""
    raw = (ctypes.c_uint8 * nbytes).from_address(host.address)
    # The tensor's storage keeps ``raw``, and so the mapping, alive.
    setattr(raw, "host_mem", host)
    return torch.frombuffer(raw, dtype=torch.uint8)


# Bound staging memory when context workers compare a shard against the checkpoint.
_FABRIC_VERIFY_CHUNK_BYTES = 16 << 20


# A node's workers reach a table seconds apart; one off the home node waits for home owners this long
# in all, so a node without one costs the wait once per process.
_OFF_HOME_CLAIM_WAIT_S = 120  # 2 min
_off_home_waited_s = 0.0


def _join_off_home(share: NodeShare) -> tuple[list[int], dict] | None:
    """``share.join`` for a worker off the table's home node, out of this process's wait budget."""
    global _off_home_waited_s
    start = time.monotonic()
    try:
        return share.join(max(0.0, _OFF_HOME_CLAIM_WAIT_S - _off_home_waited_s))
    finally:
        _off_home_waited_s += time.monotonic() - start


def _shared_table_home_node(
    own: Optional[int], tp_rank: int, tp_size: int, *, group_size: int = 1, layer: int | None = None
) -> Optional[int]:
    """Host NUMA node a node-shared table belongs on: the owner's own (``own``) if the split has one
    shard, which has nothing to spread, or a shard per GPU, else the ``tp_rank``-th GPU host node
    (modulo), as workers on several may share it. When one export group spans the
    tray, distribute tables by layer across the host NUMA nodes."""
    if own is None or (tp_size == 1 and layer is None):
        return own
    gpu_nodes = node_gpu_numa_nodes()
    homes = sorted({node for node in gpu_nodes if node >= 0})
    if len(homes) < 2 or tp_size >= len(gpu_nodes):
        return own
    if layer is not None and group_size >= len(gpu_nodes):
        # An entire tray owns one shard. Distribute its layers across NUMA nodes.
        return homes[(layer - 1) % len(homes)]
    return homes[tp_rank % len(homes)]


def _shareable_host_mem(nbytes: int, device: int) -> Union[HostNumaMem, HostRegisteredMem]:
    """Host memory other processes can map: VMM on the device's host NUMA node, else a memfd."""
    numa_node = host_numa_node(device)
    if numa_node is not None:
        try:
            return host_numa_mem(nbytes, device, numa_node, shareable=True)
        except (HostNumaOutOfMemoryError, RuntimeError) as error:
            logger.warning(
                f"Engram: {error}; sharing CUDA-registered host memory under the process NUMA "
                "policy instead. Pages may span NUMA nodes; lookup performance may be lower."
            )
    if not _can_use_host_pointer(device):
        raise RuntimeError(f"device {device} cannot read registered host memory in place")
    return HostRegisteredMem(nbytes, device, shareable=True)


def _import_host_mem(
    fds: List[int], meta: Dict, nbytes: int, device: int
) -> Union[ImportedHostMem, HostRegisteredMem]:
    """Map the memory a node-share owner published, which must hold ``nbytes``."""
    try:
        if len(fds) != 1 or meta["size"] < nbytes:
            raise RuntimeError(f"its owner published {len(fds)} handles of {meta['size']} bytes")
        if meta["granularity"] is not None:
            return ImportedHostMem(fds[0], meta["size"], meta["granularity"], device)
        if not _can_use_host_pointer(device):
            raise RuntimeError(f"device {device} cannot read registered host memory in place")
        return HostRegisteredMem(meta["size"], device, fd=fds[0])
    finally:
        for fd in fds:
            os.close(fd)


def _pinned_host_table(shape: Tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Allocate a page-locked host table for random-row UVA gathers.

    With base pages, nearly every row of a multi-GB table misses the GPU's
    address-translation caches, capping the gather far below the host-link
    bandwidth, so tables are mapped in large pages with ``HostNumaMem``. If that
    NUMA node cannot satisfy the allocation, a CUDA-registered anonymous mapping
    uses the process NUMA policy and requests transparent huge pages. Devices
    without host-NUMA virtual memory management use the default pinned allocator,
    as does construction under an init mode that defers host allocations to the
    meta device; such tables are materialized later through this function.
    """
    if not torch.empty(0, dtype=dtype, device="cpu").is_meta:
        table = _host_numa_table(shape, dtype)
        if table is not None:
            return table
    return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=prefer_pinned())


class MultiHeadEmbedding(nn.Module):
    """Multi-head embedding layer with per-head offset handling.

    Each head has its own embedding space, indexed by applying offsets
    to the input indices before a single embedding lookup.
    """

    def __init__(self, list_of_N: List[int], D: int, dtype: Optional[torch.dtype] = None):
        super().__init__()
        self.num_heads = len(list_of_N)
        self.embedding_dim = D

        self.register_buffer("offsets", _bucket_offsets(list_of_N))

        total_N = sum(list_of_N)
        self.embedding = nn.Embedding(num_embeddings=total_N, embedding_dim=D, dtype=dtype)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Look up embeddings for multi-head input indices.

        Args:
            input_ids: Indices of shape ``[T, num_heads]``.

        Returns:
            Embeddings of shape ``[T, num_heads, D]``.
        """
        shifted_input_ids = input_ids + self.offsets
        # Clamp to valid embedding range to prevent CUDA kernel OOB assertion.
        # head_hash values should be in [0, prime-1] by construction, but this
        # acts as a defensive guard in case of unexpected inputs.
        shifted_input_ids = shifted_input_ids.clamp(0, self.embedding.num_embeddings - 1)
        output = self.embedding(shifted_input_ids)
        return output


class ShortConv(nn.Module):
    """Short depthwise convolution with RMSNorm and SiLU activation.

    Applies a causal depthwise convolution across the sequence dimension
    with per-hyper-connection-stream normalization.

    Note: During token-by-token autoregressive generation (seq_len=1),
    the Conv1d sees only the current token plus zero padding — no ring
    buffer or conv state carries over from previous steps.  This means
    the short-range context capture is limited to prefill.  A proper
    conv state cache for generation is left as a future enhancement.
    """

    def __init__(
        self,
        hidden_size: int,
        kernel_size: int = 4,
        dilation: int = 1,
        norm_eps: float = 1e-5,
        hc_mult: int = 4,
        activation: bool = True,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        self.hc_mult = hc_mult
        self.activation = activation

        self.hidden_size = hidden_size
        self.norm_eps = norm_eps

        total_channels = hidden_size * hc_mult
        self.conv = nn.Conv1d(
            in_channels=total_channels,
            out_channels=total_channels,
            kernel_size=kernel_size,
            groups=total_channels,
            bias=False,
            padding=(kernel_size - 1) * dilation,
            dilation=dilation,
            dtype=dtype,
        )

        # Stacked RMSNorm weight [hc_mult, D] — single vectorised norm
        # instead of hc_mult separate kernel launches.
        self.norm_weight = nn.Parameter(torch.ones(hc_mult, hidden_size, dtype=dtype))

        if self.activation:
            self.act_fn = nn.SiLU()

    def load_weights(self, weights):
        """Load weights, handling legacy ``norms.{i}.weight`` checkpoint keys.

        Legacy checkpoints store per-stream RMSNorm weights as
        ``norms.0.weight``, ``norms.1.weight``, …  This method stacks
        them into the single ``norm_weight`` parameter.
        """
        w = weights[0] if isinstance(weights, list) else weights
        # Check for legacy per-stream norm keys
        legacy_keys = [f"norms.{i}.weight" for i in range(self.hc_mult)]
        if legacy_keys[0] in w:
            stacked = torch.stack([w[k][:] for k in legacy_keys], dim=0)
            self.norm_weight.data.copy_(stacked)
            # Load remaining keys (e.g. conv.weight) via the generic path
            for n, p in self.named_parameters():
                if n == "norm_weight":
                    continue
                if n in w:
                    p.data.copy_(w[n][:])
        else:
            for n, p in self.named_parameters():
                if n in w:
                    p.data.copy_(w[n][:])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply short convolution with normalization.

        Args:
            x: Input tensor of shape ``[T, HC_MULT, D]``.

        Returns:
            Output tensor of shape ``[T, HC_MULT, D]``.
        """
        T, G, C = x.shape

        assert G == self.hc_mult, f"Input groups {G} != hc_mult {self.hc_mult}"

        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.norm_eps).rsqrt()
        x_normed = x * rms * self.norm_weight  # [hc_mult, D] broadcasts over [T, G, D]

        x_norm = x_normed.reshape(T, G * C)
        # Conv1d expects [N, C, L]; use N=1 so that L=T is the sequence dim.
        x_nct = x_norm.unsqueeze(0).transpose(1, 2)  # [1, G*C, T]
        y_nct = self.conv(x_nct)
        # Truncate to maintain causal masking
        y_nct = y_nct[..., :T]

        if self.activation:
            y_nct = self.act_fn(y_nct)
        y = y_nct.transpose(1, 2).squeeze(0).view(T, G, C).contiguous()

        return y


class Engram(nn.Module):
    """Engram module for n-gram based context augmentation.

    The Engram module computes n-gram hash embeddings from input tokens
    and uses gated attention to augment the hidden states of the model.

    All operations run on device. ``precompute()`` is called on a separate
    CUDA stream to overlap with other layers; the main stream performs
    only SDP gating + short conv.

    Known limitations:
      - **No TP sharding**: The embedding table is replicated on every rank.
        For large-scale deployments with TP > 1 this means redundant memory.
      - **No conv state for generation**: See ``ShortConv`` docstring.
    """

    def _make_multi_head_embedding(self, list_of_N: List[int], D: int) -> nn.Module:
        """Build the n-gram table.

        A hook rather than a class attribute because the alternative
        implementation (:class:`ShardedFp8MultiHeadEmbedding`) takes different
        constructor arguments, and because the table has to be built *instead of*
        the dense one, never alongside it: DeepSeek-V4.1's tables are 384 M rows,
        so materializing an ``nn.Embedding`` for them would try to allocate
        ~197 GiB before the subclass got a chance to replace it.
        """
        return MultiHeadEmbedding(list_of_N=list_of_N, D=D, dtype=self.config.dtype)

    def _make_short_conv(self) -> Optional[nn.Module]:
        """Build the depthwise convolution, or return None if there isn't one.

        DeepSeek-V4.1's Engram has no convolution at all (its checkpoint ships no
        conv weights), so its subclass returns None and overrides ``forward``.
        """
        config = self.config
        return ShortConv(
            hidden_size=config.hidden_size,
            kernel_size=config.kernel_size,
            dilation=config.max_ngram_size,
            hc_mult=config.hc_mult,
            norm_eps=config.norm_eps,
            dtype=config.dtype,
        )

    def _make_kv_projection(self, in_features: int, out_features: int) -> nn.Module:
        """Construct WKV without first allocating a replaced full-precision weight."""
        return nn.Linear(in_features, out_features, bias=False, dtype=self.config.dtype)

    def __init__(
        self,
        layer_id: int,
        config: EngramConfig,
        vocab_sizes_flat: Optional[List[int]] = None,
        stream: Optional[torch.cuda.Stream] = None,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.config = config
        self.stream = stream
        self.sync_event: Optional[torch.cuda.Event] = (
            torch.cuda.Event() if stream is not None else None
        )

        # If vocab_sizes not provided, compute them (for standalone usage)
        if vocab_sizes_flat is None:
            hash_mapping = NgramHashMapping(
                engram_vocab_size=config.engram_vocab_size,
                max_ngram_size=config.max_ngram_size,
                n_embed_per_ngram=config.n_embed_per_ngram,
                n_head_per_ngram=config.n_head_per_ngram,
                layer_ids=config.layer_ids,
                tokenizer_name_or_path=config.tokenizer_name_or_path,
                pad_id=config.pad_id,
                seed=config.seed,
            )
            vocab_sizes_flat = [
                x for y in hash_mapping.vocab_size_across_layers[layer_id] for x in y
            ]
            self.hash_mapping = hash_mapping
        else:
            self.hash_mapping = None

        embed_dim_per_head = config.n_embed_per_ngram // config.n_head_per_ngram

        dtype = config.dtype

        # Kept so subclasses (and weight-loading checks) can see the per-head
        # bucket sizes without re-deriving them from the table's offsets.
        self.vocab_sizes_flat = list(vocab_sizes_flat)
        self.embed_dim_per_head = embed_dim_per_head

        self.multi_head_embedding = self._make_multi_head_embedding(
            vocab_sizes_flat, embed_dim_per_head
        )

        self.short_conv = self._make_short_conv()

        engram_hidden_size = (config.max_ngram_size - 1) * config.n_embed_per_ngram
        hc = config.hc_mult
        D = config.hidden_size

        # Fused projection: one GEMM produces value (1 head) + all keys (hc_mult heads).
        # Output layout: [value (D) | key_0 (D) | key_1 (D) | ... | key_{hc-1} (D)]
        self.kv_proj = self._make_kv_projection(engram_hidden_size, (1 + hc) * D)

        # Per-HC-stream RMSNorm weights for keys and queries, stored as
        # stacked parameters so we can apply a single vectorised norm
        # instead of hc_mult separate kernel launches.
        self.key_norm_weight = nn.Parameter(torch.ones(hc, D, dtype=dtype))
        self.query_norm_weight = nn.Parameter(torch.ones(hc, D, dtype=dtype))
        self.norm_eps = config.norm_eps

        # CUDA graph capture cache
        self._cached_embeddings: Optional[torch.Tensor] = None

    def precompute(
        self,
        hash_indices: torch.Tensor,
        dtype: Optional[torch.dtype] = None,
        all_rank_num_tokens: Optional[List[int]] = None,
    ) -> torch.Tensor:
        """Pre-compute embeddings from hash indices.

        With an auxiliary stream, the caller must wait on ``sync_event`` before
        consuming the result. Otherwise, lookup runs on the current stream.

        Args:
            hash_indices: Hash indices of shape ``[T, num_heads]`` on GPU.
            dtype: Cast embeddings to this dtype after lookup.
                If None, uses the embedding's native dtype.
            all_rank_num_tokens: Unused for replicated tables; accepted for subclasses.

        Returns:
            Embedding tensor of shape ``[T, num_heads * embed_dim_per_head]``.
        """
        if self.stream is not None:
            # Wait for caller-stream hash production before lookup.
            caller_stream = torch.cuda.current_stream()
            self.stream.wait_stream(caller_stream)
            # Ordering does not prevent allocator reuse after the caller drops
            # its reference; keep the input alive through the side-stream read.
            hash_indices.record_stream(self.stream)
            with torch.cuda.stream(self.stream):
                embeddings = self.multi_head_embedding(hash_indices)
                embeddings = embeddings.flatten(start_dim=-2)
                if dtype is not None:
                    embeddings = embeddings.to(dtype)
                self.sync_event.record()
            # Keep side-stream output alive through the caller's pending reads.
            embeddings.record_stream(caller_stream)
        else:
            embeddings = self.multi_head_embedding(hash_indices)
            embeddings = embeddings.flatten(start_dim=-2)
            if dtype is not None:
                embeddings = embeddings.to(dtype)

        return embeddings

    def forward(
        self,
        hidden_states: torch.Tensor,
        embeddings: torch.Tensor,
        conv_state: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass of the Engram module.

        Args:
            hidden_states: Hidden states of shape ``[T, HC_MULT, D]``.
            embeddings: Pre-computed embeddings from ``precompute()``.
            conv_state: Optional conv state from a previous decode step
                (shape ``[1, C_total, conv_state_size]``).
            use_cache: When ``True``, return ``(output, new_conv_state)``.

        Returns:
            Output tensor of shape ``[T, HC_MULT, D]`` to be added as
            residual, and optionally the updated conv state.
        """
        # Fused key/value projection: single GEMM replaces hc_mult + 1 separate GEMMs.
        # kv_proj output: [T, (1 + HC) * D]
        D = self.config.hidden_size
        HC = self.config.hc_mult
        kv = self.kv_proj(embeddings)
        value_raw, keys = kv.split([D, HC * D], dim=-1)
        keys = keys.view(*keys.shape[:-1], HC, D)  # [T, HC, D]

        # Vectorised RMSNorm for keys and queries (no per-HC kernel launches).
        # rms_norm(x, w) = x / rms(x) * w  where rms(x) = sqrt(mean(x^2) + eps)
        key_rms = keys.pow(2).mean(dim=-1, keepdim=True).add(self.norm_eps).rsqrt()
        normed_keys = keys * key_rms * self.key_norm_weight  # [HC, D] broadcasts

        queries = hidden_states  # [T, HC, D]
        query_rms = queries.pow(2).mean(dim=-1, keepdim=True).add(self.norm_eps).rsqrt()
        normed_queries = queries * query_rms * self.query_norm_weight

        # Gating: per-HC dot product between normed keys and queries.
        gates = (normed_keys * normed_queries).sum(dim=-1) / math.sqrt(D)  # [T, HC]
        gates = gates.abs().clamp_min(1e-6).sqrt() * gates.sign()
        gates = gates.sigmoid().unsqueeze(-1)  # [T, HC, 1]

        value = gates * value_raw.unsqueeze(-2)  # [T, HC, D]

        if use_cache:
            conv_out, new_conv_state = self.short_conv(value, conv_state=conv_state, use_cache=True)
            return value + conv_out, new_conv_state

        output = value + self.short_conv(value)
        return output


@lru_cache(maxsize=None)
def _multi_processor_count(device_index: int) -> int:
    """Cache the fixed per-device SM count to avoid repeated property queries."""
    return torch.cuda.get_device_properties(device_index).multi_processor_count


class ShardedFp8MultiHeadEmbedding(nn.Module):
    """Sharded E4M3 (MXFP8) or, with ``mxfp4``, packed E2M1 (MXFP4) n-gram rows with one E8M0 scale
    per ``block_size`` lanes; lookups return the same values and packed rows for both formats.

    With TP > 1 and ``num_heads % tp_size == 0``, each rank owns contiguous heads
    and their buckets. Lookup returns local heads for the caller's all-gather.
    Otherwise, ranks own contiguous row ranges, return zero for unowned rows,
    and the caller combines full-width contributions with a sum all-reduce.
    ``shard_heads`` selects the collective in ``DeepseekV41Engram.precompute``.

    Local lookups use UVA views of pinned host memory. Context ranks can instead
    read the generation group's tables through read-only device mappings.
    The default scale block size is 32 lanes. Processes of one node and user that pass
    the same ``share_key`` map one copy, which ``load_weights`` elects an owner to load;
    the others' copy is complete after ``post_load_weights``.
    """

    def __init__(
        self,
        list_of_N: List[int],
        D: int,
        block_size: int = 32,
        dtype: Optional[torch.dtype] = None,
        tp_size: int = 1,
        tp_rank: int = 0,
        share_key: Optional[str] = None,
        mxfp4: bool = False,
        fabric_config: Optional["EngramFabricConfig"] = None,
        replica: int = 0,
    ):
        super().__init__()
        if D % block_size != 0:
            raise ValueError(
                f"Engram embedding dim {D} is not a multiple of the block size "
                f"{block_size}; the checkpoint stores one exponent per block, so a "
                "partial trailing block has no scale to dequantize it with."
            )
        check_lookup_geometry(D, block_size)
        self.num_heads = len(list_of_N)
        self.embedding_dim = D
        self.block_size = block_size
        self.mxfp4 = mxfp4
        self._row_bytes = D // 2 if mxfp4 else D
        self._weight_dtype = torch.uint8 if mxfp4 else torch.float8_e4m3fn
        self.dtype = dtype if dtype is not None else torch.bfloat16
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        # Regular checkpoint loading fills pinned allocations in place; other loaders may
        # replace them.
        self._requires_regular_checkpoint_loading = True
        # Rebuild UVA views when host addresses change to avoid stale pointers.
        self._views: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._views_src: Optional[Tuple[int, int]] = None

        self.num_embeddings = sum(list_of_N)
        # Head all-gather requires equal widths; use row shards for uneven splits.
        self.shard_heads = tp_size > 1 and self.num_heads % tp_size == 0
        offsets = _bucket_offsets(list_of_N)

        if self.shard_heads:
            heads_per_rank = self.num_heads // tp_size
            self.head_start = tp_rank * heads_per_rank
            head_end = self.head_start + heads_per_rank
            self.num_local_heads = heads_per_rank
            self.vocab_start_idx = int(offsets[self.head_start])
            self.vocab_end_idx = self.vocab_start_idx + sum(list_of_N[self.head_start : head_end])
            self.part_num_embeddings = self.vocab_end_idx - self.vocab_start_idx
            # Owned heads use local row offsets; both layouts register the same buffer.
            offsets = offsets[self.head_start : head_end] - self.vocab_start_idx
        else:
            self.head_start = 0
            self.num_local_heads = self.num_heads
            # Match the reference's ceil-divided row ranges, with a short final shard.
            self.part_num_embeddings = (self.num_embeddings + tp_size - 1) // tp_size
            self.vocab_start_idx = tp_rank * self.part_num_embeddings
            self.vocab_end_idx = min(
                self.vocab_start_idx + self.part_num_embeddings, self.num_embeddings
            )

        self.register_buffer("offsets", offsets)

        self._share_name: Optional[str] = None
        self._share_spec = ""
        # The owner of a node-shared table serves it while this module lives.
        self._share: Optional[NodeShare] = None
        # Keep the group decision available while the per-rank share serves local rows.
        self._export_fallback: NodeShare | None = None
        # Keep the original share geometry in case this peer must take over publication.
        self._share_source: tuple[Dict, FabricShard | None] | None = None
        if os.environ.get("TRTLLM_ENGRAM_DISABLE_NODE_SHARE", "0") == "1":
            share_key = None
        if share_key is not None:
            self._share_spec = (
                f"{share_key} heads {self.num_heads} rows {self.num_embeddings} "
                f"tp {tp_rank}/{tp_size} dim {D} block {block_size} {'e2m1' if mxfp4 else 'e4m3'}"
            )
            digest = hashlib.blake2b(f"{os.getuid()} {self._share_spec}".encode(), digest_size=16)
            self._share_name = f"trtllm-engram-{digest.hexdigest()}"

        self._share_key = share_key
        self._fabric_config = fabric_config
        self._replica = replica
        self._fabric: FabricShard | None = None
        self._fabric_source: dict | None = None
        self._fabric_views: tuple[torch.Tensor, torch.Tensor] | None = None
        if fabric_config is not None and share_key is None:
            logger.warning(
                "Engram: fabric sharing requires a checkpoint index entry and node sharing "
                "(check TRTLLM_ENGRAM_DISABLE_NODE_SHARE). Loading privately."
            )
        elif fabric_config is not None and share_key is not None:
            self._fabric = self._fabric_shard(share_key, list_of_N, fabric_config)

        # Override the model's CUDA construction context for table storage.
        if not prefer_pinned():
            raise RuntimeError("Engram tables require the pinned-memory runtime policy")
        weight_shape = (self.part_num_embeddings, self._row_bytes)
        scale_shape = (self.part_num_embeddings, D // block_size)
        if share_key is None:
            weight = _pinned_host_table(weight_shape, self._weight_dtype)
            scale = _pinned_host_table(scale_shape, torch.float8_e8m0fnu)
        else:
            # load_weights places a node-shared table once its owner is elected.
            weight = torch.empty(weight_shape, dtype=self._weight_dtype, device="meta")
            scale = torch.empty(scale_shape, dtype=torch.float8_e8m0fnu, device="meta")
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.scale = nn.Parameter(scale, requires_grad=False)

    def _materialize_pinned(self) -> None:
        """Materialize meta shards directly on the host, without an HBM staging copy."""
        for name in ("weight", "scale"):
            param = self._parameters[name]
            if param.device.type == "cpu" and param.is_pinned():
                continue
            if param.device.type != "meta":
                raise RuntimeError(
                    f"Engram {name} must be meta or pinned CPU memory, got {param.device}"
                )
            if not prefer_pinned():
                raise RuntimeError("Engram tables require the pinned-memory runtime policy")
            pinned = nn.Parameter(
                _pinned_host_table(tuple(param.shape), param.dtype), requires_grad=False
            )
            if not pinned.is_pinned():
                raise RuntimeError(f"Engram {name} allocation is not pinned")
            self.register_parameter(name, pinned)

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> "ShardedFp8MultiHeadEmbedding":
        """Preserve table dtypes and pinned host addresses across model transforms."""
        # Materialization and model.to("cuda") must preserve pinned tables while
        # offsets and other device buffers still follow the model.
        host_parameters = {name: self._parameters.pop(name) for name in ("weight", "scale")}
        try:
            result = super()._apply(fn, recurse=recurse)
        finally:
            self._parameters.update(host_parameters)
        if self._share_name is None:
            self._materialize_pinned()
        return result

    def _fabric_shard(
        self, share_key: str, buckets: list[int], config: "EngramFabricConfig"
    ) -> FabricShard | None:
        """Group complete heads without changing any rank's local row offsets."""
        tp = config.shard_count(self.tp_size)
        if self.tp_size > 1 and not self.shard_heads:
            raise ValueError("Engram fabric sharing requires complete heads per rank")
        rank = self.tp_rank // (self.tp_size // tp)
        width = self.num_heads // tp
        start = sum(buckets[: rank * width])
        end = start + sum(buckets[rank * width : (rank + 1) * width])
        layout = f"{buckets} {tp} {self.embedding_dim} {self.block_size} {self.mxfp4}"
        shard = FabricShard.from_share_key(config.directory, share_key, layout, rank, start, end)
        if shard is None:
            logger.warning(
                f"Engram {self._share_spec}: missing checkpoint identity, loading locally"
            )
        return shard

    def _map_fabric(
        self, descriptor: tuple[bytes, int, int], device: int, weights: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mapping = ImportedFabricMem(*descriptor, device)
        data = torch.as_tensor(
            _CudaArrayInterfaceView(mapping.address, (self._table_bytes(),), mapping),
            device=torch.device("cuda", device),
        )
        if data.data_ptr() != mapping.address:
            raise RuntimeError("Engram requires a zero-copy CUDA mapping")
        views = self._split_table(data, self.part_num_embeddings)
        if not self._rows_match(views, weights):
            raise ValueError("checkpoint rows differ")
        return views

    def _import_fabric(self, weights: dict) -> bool:
        config, shard = self._fabric_config, self._fabric
        assert config is not None and shard is not None
        try:
            device = torch.cuda.current_device()
            CUASSERT(cudart.cudaSetDevice(device))
            nbytes = self._table_bytes()
            logger.info(
                f"Engram layer {shard.layer} shard {shard.rank}: polling {config.directory} "
                f"for fabric records (discovery_timeout_s={config.discovery_timeout_s:g})"
            )
            for descriptor in shard.candidates(nbytes, config.discovery_timeout_s):
                try:
                    self._fabric_views = self._map_fabric(descriptor, device, weights)
                except (OSError, RuntimeError, ValueError) as error:
                    logger.warning(
                        f"Engram {self._share_spec}: unusable mapping in {config.directory} ({error})"
                    )
                    continue
                logger.info(f"Engram: verified {nbytes} bytes mapped read-only over fabric")
                return True
        except (OSError, ValueError) as error:
            logger.warning(
                f"Engram {self._share_spec}: discovery in {config.directory} failed ({error})"
            )
        logger.warning(f"Engram {self._share_spec}: no usable fabric replica, loading locally")
        return False

    def load_weights(self, weights: List[Dict]) -> None:
        """Load local rows, fill a generation group or defer a context import to post-load.

        Slice safetensors lazily so unowned rows are not read into host memory.
        """
        weights = weights[0] if isinstance(weights, list) else weights
        if self._fabric is not None and self._fabric_config is not None:
            if not self.weight.is_meta or self._fabric_views is not None:
                self._release_shared()
            if self._fabric_config.role == "ctx_import":
                # Do not wait for another worker while loading other layers.
                self._fabric_source = weights
                return
            if self._load_node_shared(weights, self._fabric):
                return
        self._load_local(weights)

    def _load_local(self, weights: dict) -> None:
        if self._share_name is not None and self._load_node_shared(weights):
            return
        self._materialize_pinned()
        self._load_rows(weights)

    def _load_node_shared(self, weights: Dict, export: FabricShard | None = None) -> bool:
        """Map the node's copy of this table, or allocate, serve and fill it if this process is
        elected its owner; False, after one warning, if this process must load a private copy.

        The owner serves the memory before it fills it, so in ``load_weights`` an importer waits
        only for an owner to be elected and to allocate, and for the content in
        ``post_load_weights``: a rank of a multi-rank worker never waits on another worker's
        weight load while its own peers may still need it in a collective of the weight load.
        """
        name = self._share_name
        assert name is not None
        rows = self.part_num_embeddings
        rank, tp = self.tp_rank, self.tp_size
        if export is not None:
            assert self._fabric_config is not None
            rank, tp = export.rank, self._fabric_config.shard_count(self.tp_size)
            rows = export.end - export.start
            assert self._share_key is not None
            name = export.node_share_name(self._share_key, self._replica)
        share = NodeShare(name)
        nbytes = self._table_bytes(rows)
        device = torch.cuda.current_device()
        # The driver API maps memory in the context current on this thread.
        CUASSERT(cudart.cudaSetDevice(device))
        allocating_export = False
        try:
            own = host_numa_node(device)
            if export is not None and own is None:
                raise RuntimeError("host NUMA VMM is unavailable")
            home = _shared_table_home_node(
                own, rank, tp, group_size=self.tp_size // tp, layer=export.layer if export else None
            )
            # CUDA allocates host-NUMA memory only on the owner's node, so off-home workers let a home one claim.
            received = _join_off_home(share) if home != own else share.join(0.0)
            if received is None:
                if export is not None and own is not None:
                    allocating_export = True
                    host = host_numa_mem(nbytes, device, own, fabric=True)
                else:
                    host = _shareable_host_mem(nbytes, device)
                registered = isinstance(host, HostRegisteredMem)
                place = "in registered memory" if registered else f"on NUMA node {host.numa_node}"
                # A memfd has no VMM granularity; importers map it instead.
                fd = host.export_fd()
                allocating_export = False
                share.publish(
                    [fd],
                    {"size": host.size, "granularity": None if registered else host.granularity},
                )
            elif export is not None and received == ([], {"fallback": True}):
                share.close()
                return False
            else:
                host = _import_host_mem(*received, nbytes, device)
            table = self._split_table(_host_bytes(host, nbytes), rows)
            views = table
            if export is not None:
                offset = self.vocab_start_idx - export.start
                local = slice(offset, offset + self.part_num_embeddings)
                views = table[0][local], table[1][local]
        except (
            OSError,
            RuntimeError,
            ValueError,
            HostNumaOutOfMemoryError,
        ) as error:
            if allocating_export:
                # Tell late joiners to load locally. An unexpected owner exit still permits election.
                share.publish([], {"fallback": True})
                share.mark_ready()
                self._export_fallback = share
            else:
                share.close()
            if export is not None:
                logger.warning(
                    f"Engram {self._share_spec}: fabric allocation failed ({error}), loading locally"
                )
                return False
            logger.warning(
                f"Engram: cannot share table ({self._share_spec}): {error}; loading a private copy"
            )
            return False
        self._share = share
        for name, view in zip(("weight", "scale"), views):
            self.register_parameter(name, nn.Parameter(view, requires_grad=False))
        if received is not None:
            # Checked against this process's checkpoint once the owner marks the table ready.
            self._share_source = weights, export
            return True
        try:
            if export is None:
                self._load_rows(weights)
            else:
                self._validate_table_weights(weights)
                self._fill_rows(weights, table, export.start, export.end)
        except BaseException:
            # Processes waiting for this owner elect another one.
            self._release_shared()
            raise
        share.mark_ready()
        if export is not None:
            assert isinstance(host, HostNumaMem)
            try:
                export.publish(host, self._replica)
            except (OSError, RuntimeError, ValueError) as error:
                # The local POSIX mapping remains valid for every generation rank.
                logger.warning(
                    f"Engram {self._share_spec}: cannot publish replica {self._replica} in "
                    f"{export.directory} ({error}), keeping local table"
                )
        logger.info(
            f"Engram: serving node-shared table ({self._share_spec}), "
            f"{host.size / (1 << 30):.1f} GiB {place}"
        )
        return True

    def post_load_weights(self) -> None:
        self.wait_shared_ready()

    def wait_shared_ready(self) -> None:
        """Poll for a context mapping and verify it before falling back to local loading.

        For a node-shared table, wait until its owner marks the table ready and check
        it against this process's checkpoint; elect again if the owner left first, and load a
        private copy if the rows differ, the owner is too late or this process cannot share."""
        if self._fabric_source is not None:
            weights, self._fabric_source = self._fabric_source, None
            if self._import_fabric(weights):
                return
            self._load_local(weights)
        while self._share_source is not None:
            weights, export = self._share_source
            self._share_source = None
            try:
                ready = self._share.wait_ready()
            except TimeoutError as error:
                logger.warning(
                    f"Engram: cannot share table ({self._share_spec}): {error}; loading a private "
                    "copy"
                )
            else:
                if ready:
                    if self._rows_match((self.weight.data, self.scale.data), weights):
                        logger.info(
                            f"Engram: mapped node-shared table ({self._share_spec}); "
                            "checkpoint rows match"
                        )
                        return
                    logger.warning(
                        f"Engram: cannot share table ({self._share_spec}): its rows differ from "
                        "this process's checkpoint; loading a private copy"
                    )
                else:
                    logger.info(
                        f"Engram: the owner of node-shared table ({self._share_spec}) left before "
                        "filling it; electing again"
                    )
                    self._release_shared()
                    if self._load_node_shared(weights, export):
                        continue
                    if export is not None:
                        self._load_local(weights)
                        continue
            self._release_shared()
            self._materialize_pinned()
            self._load_rows(weights)

    def _release_shared(self) -> None:
        """Drop this process's mapping of a node-shared table; the table is meta until reloaded."""
        if self._export_fallback is not None:
            self._export_fallback.close()
            self._export_fallback = None
        self._fabric_views = None
        self._fabric_source = None
        self._share_source = None
        if self._share is not None:
            self._share.close()
            self._share = None
        for name in ("weight", "scale"):
            param = self._parameters[name]
            meta = torch.empty(param.shape, dtype=param.dtype, device="meta")
            self.register_parameter(name, nn.Parameter(meta, requires_grad=False))
        self._views = self._views_src = None

    def _table_bytes(self, rows: int | None = None) -> int:
        count = self.part_num_embeddings if rows is None else rows
        return count * (self._row_bytes + self.embedding_dim // self.block_size)

    def _split_table(self, data: torch.Tensor, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Weight rows, then scale rows, of one host or device mapping."""
        split = rows * self._row_bytes
        return (
            data[:split].view(self._weight_dtype).view(rows, -1),
            data[split:].view(torch.float8_e8m0fnu).view(rows, -1),
        )

    def _rows_match(self, views: Tuple[torch.Tensor, torch.Tensor], weights: Dict) -> bool:
        """Verify the full context shard even on POSIX fallback. Other peers sample 64 rows."""
        start = self.vocab_start_idx
        count = self.vocab_end_idx - start
        if (
            self._fabric is not None
            and self._fabric_config is not None
            and self._fabric_config.role == "ctx_import"
        ):
            # File size and geometry only identify candidates. Bound verification scratch
            # space even when the checkpoint is a lazy safetensors slice.
            for name, view in zip(("weight", "scale"), views):
                device_view = view if view.is_cuda else _uva_device_view(view)
                rows = max(1, _FABRIC_VERIFY_CHUNK_BYTES // view.stride(0))
                for offset in range(0, count, rows):
                    end = min(count, offset + rows)
                    source = weights[name][start + offset : start + end]
                    expected = torch.as_tensor(source).to(view.dtype).view(torch.uint8)
                    actual = device_view[offset:end].view(torch.uint8)
                    if not torch.equal(actual, expected.to(actual.device)):
                        return False
            return True
        picks = sorted({i * (count - 1) // 63 for i in range(64)})
        index = torch.tensor(picks, device="cuda")
        for name, view in zip(("weight", "scale"), views):
            rows = [torch.as_tensor(weights[name][start + row : start + row + 1]) for row in picks]
            expected = torch.cat(rows).to(view.dtype).view(torch.uint8)
            device_view = view if view.is_cuda else _uva_device_view(view)
            actual = device_view.view(torch.uint8)[index]
            if not torch.equal(actual, expected.to(actual.device)):
                return False
        return True

    @staticmethod
    def _validate_table_weights(weights: Dict) -> None:
        missing = [name for name in ("weight", "scale") if name not in weights]
        if missing:
            raise KeyError(
                f"Engram table requires both 'weight' and 'scale' before writing; missing {missing}"
            )

    def _load_rows(self, weights: Dict) -> None:
        self._validate_table_weights(weights)
        self._fill_rows(
            weights, (self.weight, self.scale), self.vocab_start_idx, self.vocab_end_idx
        )

    def _fill_rows(
        self, weights: Dict, table: tuple[torch.Tensor, torch.Tensor], start: int, end: int
    ) -> None:
        for name, param in zip(("weight", "scale"), table):
            src = weights[name]
            shard = src[start:end]
            if not isinstance(shard, torch.Tensor):
                shard = torch.as_tensor(shard)
            rows = shard.shape[0]
            if rows != param.shape[0]:
                # Only the final row shard may be short by the ceil-divide remainder.
                # Other mismatches violate the hash bucket layout.
                if self.shard_heads or self.tp_rank != self.tp_size - 1 or rows > param.shape[0]:
                    raise ValueError(
                        f"Engram {name}: rank {self.tp_rank}/{self.tp_size} expected "
                        f"{param.shape[0]} rows in [{start}, {end}) of a "
                        f"{self.num_embeddings}-row table but the checkpoint tensor "
                        f"yielded {rows}."
                    )
                param.data[:rows].copy_(shard.to(param.dtype))
                # Valid hashes cannot reach padding; zero it defensively.
                param.data[rows:].zero_()
            else:
                param.data.copy_(shard.to(param.dtype))

    def storage(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return read-only fabric views or cached UVA views of the local weight and scale."""
        self.wait_shared_ready()
        if self._fabric_views is not None:
            return self._fabric_views
        src = (self.weight.data_ptr(), self.scale.data_ptr())
        if self._views_src != src:
            self._views = (
                _uva_device_view(self.weight.data),
                _uva_device_view(self.scale.data),
            )
            self._views_src = src
        assert self._views is not None
        return self._views

    def forward(self, input_ids: torch.Tensor, background: bool = False) -> torch.Tensor:
        """``[T, num_heads]`` bucket-local indices -> ``[T, num_local_heads, D]``.

        Head shards return only owned heads; row shards return all heads with
        unowned rows zeroed. The caller orders the matching collective after the
        lookup stream. Fused dequantization avoids a full FP32 intermediate.

        ``background`` caps side-stream occupancy to leave SMs for the main stream.
        """
        num_rows = input_ids.shape[0] * self.num_local_heads
        out = torch.empty(
            (input_ids.shape[0], self.num_local_heads, self.embedding_dim),
            dtype=self.dtype,
            device=input_ids.device,
        )
        if num_rows == 0:
            return out
        weight, scale = self.storage()
        num_sms = _multi_processor_count(input_ids.device.index)
        compile_engram_lookup(
            self.head_start,
            self.num_local_heads,
            input_ids.shape[1],
            self.embedding_dim,
            self.block_size,
            # Hashes must stay within each head's bucket. With rebased offsets,
            # head shards own every lookup and need no ownership mask.
            not self.shard_heads,
            self.dtype,
            mxfp4=self.mxfp4,
        )(
            weight.view(torch.uint8),
            scale.view(torch.uint8),
            input_ids,
            self.offsets,
            out.view(num_rows, self.embedding_dim),
            self.vocab_start_idx,
            self.vocab_end_idx,
            max(1, num_sms // 2) if background else num_sms,
        )
        return out

    def empty_packed(self, num_tokens: int, device: torch.device) -> torch.Tensor:
        """Uninitialized ``forward_packed`` rows for ``num_tokens`` tokens."""
        return torch.empty(
            (
                num_tokens,
                packed_row_bytes(self.num_local_heads, self.embedding_dim, self.block_size),
            ),
            dtype=torch.uint8,
            device=device,
        )

    def forward_packed(
        self,
        input_ids: torch.Tensor,
        max_ctas: Optional[int],
        out: torch.Tensor,
    ) -> torch.Tensor:
        """``[T, num_heads]`` indices -> uint8 rows of the owned heads' E4M3 bytes, then their
        UE8M0 codes, padded to 16 bytes, into ``out`` (from ``empty_packed``); the lookup uses at
        most half the SMs, or ``max_ctas`` CTAs."""
        if (
            out.shape[0] != input_ids.shape[0]
            or out.dtype != torch.uint8
            or not out.is_contiguous()
        ):
            raise ValueError(
                "Engram packed rows must be a contiguous uint8 buffer from empty_packed"
            )
        if self.block_size != 32:
            raise ValueError(
                "Packed Engram rows feed the MXFP8 projection, which reads one scale per 32 lanes"
            )
        weight, scale = self.storage()
        num_ctas = max(1, _multi_processor_count(input_ids.device.index) // 2)
        if max_ctas is not None:
            num_ctas = min(num_ctas, max_ctas)
        compile_engram_lookup(
            self.head_start,
            self.num_local_heads,
            input_ids.shape[1],
            self.embedding_dim,
            self.block_size,
            False,
            torch.uint8,
            packed=True,
            mxfp4=self.mxfp4,
        )(
            weight.view(torch.uint8),
            scale.view(torch.uint8),
            input_ids,
            self.offsets,
            out,
            self.vocab_start_idx,
            self.vocab_end_idx,
            num_ctas,
        )
        return out
