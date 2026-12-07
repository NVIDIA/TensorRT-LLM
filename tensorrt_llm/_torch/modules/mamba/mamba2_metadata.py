# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import contextlib
import math
from typing import TYPE_CHECKING, Optional, Tuple

import torch
import triton
import triton.language as tl

from tensorrt_llm._device_copy import DeviceCopyBuffer
from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import \
    CUDA_GRAPH_DUMMY_REQUEST_ID
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.multi_snapshot import (
    PeriodicSnapshotBatch, PeriodicSnapshotReservation, snapshot_step_indices)
from tensorrt_llm._utils import prefer_pinned

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.mamba_cache_manager_v2 import \
        MambaHybridCacheManagerV2


# num_seqs and N follow the batch; specializing them (on == 1 or % 16) would
# compile kernel variants mid-serving.
@triton.jit(do_not_specialize=["num_seqs", "N"])
def _cu_seqlens_triton_kernel(
    cu_seqlens_ptr,  # [num_seqs + 1]
    chunk_indices_ptr,  # [N] output
    chunk_offsets_ptr,  # [N] output
    num_seqs,
    chunk_size: tl.constexpr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    """Computes chunk_indices and chunk_offsets in a single kernel launch."""
    pid = tl.program_id(0)
    chunk_start = pid * BLOCK_SIZE
    offsets = chunk_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    chunk_indices = offsets.to(tl.int64)
    chunk_offsets = tl.zeros([BLOCK_SIZE], dtype=tl.int64)

    p = 0
    for seq_idx in range(num_seqs - 1):
        seq_start = tl.load(cu_seqlens_ptr + seq_idx + 1).to(tl.int64)
        seq_end = tl.load(cu_seqlens_ptr + seq_idx + 2).to(tl.int64)
        is_misaligned = (seq_start % chunk_size) > 0
        p = p + is_misaligned
        s_chunk = seq_start // chunk_size + p
        e_chunk = seq_end // chunk_size + p + ((seq_end % chunk_size) > 0)
        in_range = (offsets >= s_chunk) & (offsets < e_chunk)
        chunk_indices = tl.where(in_range & mask, chunk_indices - p,
                                 chunk_indices)
        is_start = (offsets == s_chunk)
        chunk_offsets = tl.where(is_start & mask, seq_start % chunk_size,
                                 chunk_offsets)

    tl.store(chunk_indices_ptr + offsets, chunk_indices.to(tl.int32), mask=mask)
    tl.store(chunk_offsets_ptr + offsets, chunk_offsets.to(tl.int32), mask=mask)


def compute_extra_chunks_cpu(seq_lens, num_seqs: int, chunk_size: int) -> int:
    """Count extra chunks caused by misaligned sequence boundaries.

    Computes from CPU seq_lens to avoid GPU->CPU synchronization.
    """
    cumsum = 0
    extra = 0
    for i in range(num_seqs - 1):
        cumsum += int(seq_lens[i])
        if cumsum % chunk_size != 0:
            extra += 1
    return extra


def cu_seqlens_to_chunk_indices_offsets_triton(
        cu_seqlens: torch.Tensor,
        chunk_size: int,
        total_seqlens: int = -1,
        extra_chunks: int = -1) -> Tuple[torch.Tensor, torch.Tensor]:
    """Optimized version of cu_seqlens_to_chunk_indices_offsets.

    Args:
        total_seqlens: If provided (>= 0), avoids a GPU->CPU sync to read
            cu_seqlens[-1].  Callers that already know the total number of
            context tokens should pass it here.
        extra_chunks: If provided (>= 0), avoids a GPU->CPU sync to compute
            the number of extra chunks from misaligned sequence boundaries.
    """
    device = cu_seqlens.device
    num_seqs = cu_seqlens.numel() - 1

    if num_seqs == 0:
        return (torch.empty(0, dtype=torch.int, device=device),
                torch.empty(0, dtype=torch.int, device=device))

    cu = cu_seqlens.to(dtype=torch.int64)
    if total_seqlens < 0:
        total_seqlens = cu[-1].item()

    if num_seqs == 1:
        # Fast path for single sequence (no boundaries to process)
        N = (total_seqlens + chunk_size - 1) // chunk_size
        return (torch.arange(N, device=device, dtype=torch.int),
                torch.zeros(N, device=device, dtype=torch.int))

    if extra_chunks < 0:
        seq_starts = cu[1:-1]
        misaligned = ((seq_starts % chunk_size) > 0).to(torch.int64)
        p = torch.cumsum(misaligned, dim=0)
        extra_chunks = p[-1].item() if p.numel() > 0 else 0
    N = (total_seqlens + chunk_size - 1) // chunk_size + extra_chunks
    chunk_indices = torch.empty(N, device=device, dtype=torch.int)
    chunk_offsets = torch.empty(N, device=device, dtype=torch.int)

    BLOCK_SIZE = 256
    grid = ((N + BLOCK_SIZE - 1) // BLOCK_SIZE, )
    _cu_seqlens_triton_kernel[grid](
        cu,
        chunk_indices,
        chunk_offsets,
        num_seqs=num_seqs,
        chunk_size=chunk_size,
        N=N,
        BLOCK_SIZE=BLOCK_SIZE,
    )

    return chunk_indices, chunk_offsets


def cu_seqlens_to_chunk_indices_offsets(
        cu_seqlens: torch.Tensor,
        chunk_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Args:
        cu_seqlens (torch.Tensor): 1D tensor of cumulative sequence lengths,
            shape (num_seqs + 1,). The first element should be 0. Each entry
            represents the starting index of a sequence in the flattened token
            array.
        chunk_size (int): The size of each physical mamba chunk (number of tokens per chunk).

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
            - chunk_indices (torch.Tensor): 1D tensor of indices indicating the physical chunk for each logical chunk.
            - chunk_offsets (torch.Tensor): 1D tensor of offsets indicating
              the starting index of each logical chunk within its physical
              chunk.

    This function computes the chunk indices and offsets for the given cu_seqlens and chunk_size.
    Both are tensors of integers with length N, where N is the number of logical (pseudo) chunks.
    A logical chunk is a sequence of tokens that are all part of the same sequence
    and are all in the same physical mamba chunk.
    In other words, a logical chunk changes every time we cross a sequence boundary or a physical mamba chunk boundary.
    Logical chunks are needed to handle batched requests with initial states
    (see _state_passing_fwd and _chunk_scan_fwd).
    The chunk_indices tensor contains the index of the physical chunk for each logical chunk.
    The chunk_offsets tensor contains the offset (AKA starting index) of the logical chunk in the physical chunk.

    Example:
    cu_seqlens = [0, 5, 10]
    chunk_size = 8
    -> chunk_indices = [0, 0, 1]
    -> chunk_offsets = [0, 5, 0]

    In this example, we have 2 sequences, each with 5 tokens. The physical chunk size is 8 tokens.
    We have three logical chunks:
    - the first logical chunk starts at token 0 in the first physical chunk and
      contains all 5 tokens from the first sequence
    - the second logical chunk starts at token 5 in the first physical chunk
      and contains first 3 tokens from the second sequence
    - the third logical chunk starts at token 0 in the second physical chunk
      and contains the remaining 2 tokens from the second sequence
    """

    total_seqlens = cu_seqlens[-1]
    cu_seqlens = cu_seqlens[1:]  # remove prepended 0

    # outputs will have length expansion of chunks that do not divide
    # chunk_size
    N = math.ceil(total_seqlens / chunk_size) + (cu_seqlens[:-1] % chunk_size
                                                 > 0).sum()
    chunk_indices = torch.arange(N, dtype=torch.int, device=cu_seqlens.device)
    chunk_offsets = torch.zeros((N, ),
                                dtype=torch.int,
                                device=cu_seqlens.device)

    p = 0  # num of insertions
    for s, e in zip(cu_seqlens[:-1], cu_seqlens[1:]):

        # if does not divide chunk_size, then there is one chunk insertion
        p += (s % chunk_size > 0)

        # get the dimensions
        # - the + 1 for _e is to shift the boundary by one chunk
        # - this shifting is not needed if chunk_size divides e
        _s, _e = s // chunk_size + p, e // chunk_size + p + (e % chunk_size > 0)

        # adjust indices and offsets
        chunk_indices[_s:_e] -= p
        chunk_offsets[_s] = s % chunk_size

    return chunk_indices, chunk_offsets


class Mamba2Metadata:
    """Per-iteration metadata of the recurrent layers: the requests' state
    slots and the chunked-scan layout of the context requests.

    Model families extend it with metadata of their own state (replay slots,
    per-layer caches); a model or its cache manager names the class to build
    (``mamba_metadata_cls``).
    """

    # Warmup-only knob: when set via ``force_initial_states_for_warmup``,
    # ``prepare()`` forces ``has_initial_states_cpu[:num_contexts]`` to True so
    # the ``HAS_INITSTATES=True`` variants of the SSD Triton kernels compile
    # during warmup. Class-scoped (not env-var) so it cannot leak into real
    # inference from a stray shell export or a forked worker.
    _warmup_force_initial_states: bool = False

    # Set by a subclass whose prefill kernel compiles a separate variant
    # depending on whether every context length is a multiple of this value.
    # Warmup reads it to cover both variants.
    prefill_chunk_alignment: Optional[int] = None

    @classmethod
    @contextlib.contextmanager
    def force_initial_states_for_warmup(cls):
        prev = cls._warmup_force_initial_states
        cls._warmup_force_initial_states = True
        try:
            yield
        finally:
            cls._warmup_force_initial_states = prev

    def __init__(
        self,
        max_batch_size: int,
        chunk_size: int,
        max_num_tokens: int | None = None,
    ) -> None:
        self.max_batch_size = max_batch_size
        self.chunk_size = chunk_size
        self.max_num_tokens = max_num_tokens

        # cumulative sequence lengths for prefill requests [batch_size+1]
        self.cu_seqlens = torch.zeros(max_batch_size + 1,
                                      dtype=torch.int,
                                      device="cuda")

        # sequence index for prefill requests [num_prefill_tokens] - specifies which request each token belongs to
        self.seq_idx: torch.Tensor = None

        # helper tensors for chunked prefill
        self.has_initial_states_cpu = torch.zeros(max_batch_size,
                                                  dtype=torch.bool,
                                                  pin_memory=prefer_pinned())
        self.has_initial_states = torch.zeros(max_batch_size,
                                              dtype=torch.bool,
                                              device="cuda")
        self.use_initial_states = False
        self.chunk_indices: torch.Tensor = None
        self.chunk_offsets: torch.Tensor = None

        self.state_indices_cpu = torch.zeros(max_batch_size,
                                             dtype=torch.int32,
                                             pin_memory=prefer_pinned())
        self.state_indices = torch.zeros(max_batch_size,
                                         dtype=torch.int32,
                                         device="cuda")
        self._state_indices_buffer = DeviceCopyBuffer(
            self.state_indices, pin_memory=prefer_pinned())
        # Stable data_ptr() of the CUDA tensor we alias (if any) — used to
        # detect cache-manager buffer reallocation that would silently break
        # CUDA graph replays.
        self._state_indices_aliased_ptr = None

        # Pre-allocated buffers.
        self._arange_buffer = torch.arange(max_batch_size + 1,
                                           dtype=torch.int,
                                           device="cuda")
        self._arange_buffer_long = self._arange_buffer.to(torch.long)
        self.periodic_snapshot: Optional[PeriodicSnapshotBatch] = None
        # int64 copy of the cu_seqlens prefix (query_start_loc_long).
        self._cu_seqlens_long = torch.zeros(max_batch_size + 1,
                                            dtype=torch.long,
                                            device="cuda")

    def arange_long(self, n: int) -> torch.Tensor:
        """``[0, 1, ..., n]`` as int64 on the device: the cu_seqlens of ``n`` one-token sequences."""
        return self._arange_buffer_long[:n + 1]

    def prepare_steady_gen_step(self, attn_metadata: AttentionMetadata):
        """``prepare()`` for a decode-only batch whose request layout (ids,
        order, state slots, padding rows) is unchanged since the last
        ``prepare()``: the state indices and the dummy-request mask are still
        in place, so their host walk and H2D copies are skipped; only the
        per-step bookkeeping is refreshed."""
        self.periodic_snapshot = None
        batch_size = attn_metadata.seq_lens.shape[0]
        kv_cache_manager = attn_metadata.kv_cache_manager

        self.query_start_loc = None
        self.query_start_loc_long = self._arange_buffer_long[:batch_size + 1]

        flush = getattr(kv_cache_manager, "flush_state_transfers", None)
        if flush is not None:
            flush()

    def _prepare_periodic_snapshot(
            self, attn_metadata: AttentionMetadata,
            kv_cache_manager: "MambaHybridCacheManagerV2",
            reservation: PeriodicSnapshotReservation) -> None:
        """Build device indices for a single context's periodic snapshots."""
        if attn_metadata.num_contexts != 1:
            raise RuntimeError(
                "Periodic snapshots require exactly one context request")
        if int(attn_metadata.seq_lens[0]
               ) != reservation.end - reservation.start:
            raise RuntimeError(
                "Periodic snapshot reservation does not match the context chunk"
            )
        indices = snapshot_step_indices(reservation,
                                        kv_cache_manager.conv_state_shape[-1])
        if indices.checkpoint_count > kv_cache_manager.periodic_snapshot_capacity:
            raise RuntimeError("Periodic snapshot staging capacity exceeded")
        count = len(indices.slots)
        boundaries = (0, *indices.positions,
                      reservation.end - reservation.start)
        segment_cu = [
            value for left, right in zip(boundaries, boundaries[1:])
            for value in (0, right - left)
        ]
        flat = [
            0, indices.checkpoint_count, *indices.checkpoint_rows,
            *indices.positions, *indices.conv_indices, *indices.slots,
            *segment_cu
        ]
        host_values = torch.tensor(flat,
                                   dtype=torch.long,
                                   pin_memory=prefer_pinned())
        device_values = torch.empty_like(host_values,
                                         device=self.state_indices.device)
        device_copy.copy(device_copy.CopySite.MAMBA_PERIODIC_SNAPSHOT_INDICES,
                         device_values, host_values)
        if device_copy.CHECK_MODE:
            device_copy.expect_landed(
                device_copy.CopySite.MAMBA_PERIODIC_SNAPSHOT_INDICES,
                device_values)
        offset = 2
        rows = device_values[offset:offset + count]
        offset += count
        positions = device_values[offset:offset + count]
        offset += count
        conv_count = count * kv_cache_manager.conv_state_shape[-1]
        conv_indices = device_values[offset:offset + conv_count]
        offset += conv_count
        slots = device_values[offset:offset + count]
        offset += count
        segment_cu_source = device_values[offset:].view(-1, 2)
        segment_cu_seqlens = torch.empty_like(segment_cu_source,
                                              dtype=torch.int32)
        device_copy.copy(device_copy.CopySite.MAMBA_PERIODIC_SEGMENT_CU,
                         segment_cu_seqlens, segment_cu_source)
        if device_copy.CHECK_MODE:
            device_copy.expect_landed(
                device_copy.CopySite.MAMBA_PERIODIC_SEGMENT_CU,
                segment_cu_seqlens)
        self.periodic_snapshot = PeriodicSnapshotBatch(
            interval=reservation.interval,
            checkpoint_count=indices.checkpoint_count,
            checkpoint_cu_starts=device_values[:2],
            checkpoint_rows=rows,
            positions=positions,
            conv_indices=conv_indices,
            slots=slots,
            host_positions=indices.positions,
            segment_cu_seqlens=segment_cu_seqlens,
        )

    def prepare(self, attn_metadata: AttentionMetadata):
        batch_size = attn_metadata.seq_lens.shape[0]
        num_contexts = attn_metadata.num_contexts
        context_lens = attn_metadata.seq_lens_cuda[:num_contexts]
        num_ctx_tokens = attn_metadata.num_ctx_tokens

        kv_cache_manager = attn_metadata.kv_cache_manager
        request_ids = attn_metadata.request_ids
        self.periodic_snapshot = None

        if (kv_cache_manager is not None
                and hasattr(kv_cache_manager, 'get_state_indices')
                and request_ids is not None):
            batch_request_ids = request_ids[:batch_size]
            max_draft_len = getattr(kv_cache_manager,
                                    "speculative_num_draft_tokens", 0) or 0
            is_padding = [
                CUDA_GRAPH_DUMMY_REQUEST_ID - max_draft_len <= req_id <=
                CUDA_GRAPH_DUMMY_REQUEST_ID for req_id in batch_request_ids
            ]
            indices = kv_cache_manager.get_state_indices(
                batch_request_ids, is_padding)
            if isinstance(indices,
                          torch.Tensor) and indices.device.type == 'cuda':
                # Alias the cache manager's CUDA buffer directly instead of
                # copying. Iterating a CUDA tensor and assigning each 0-d
                # slice to a CPU tensor would trigger one cudaMemcpyAsync +
                # cudaStreamSynchronize per element.
                #
                # Safe under CUDA graphs only when the source buffer has a
                # stable data pointer across all calls. If a cache manager
                # reallocates this buffer between iterations, captured kernels
                # would still read from the address seen at capture time, so
                # we assert stability here.
                if self._state_indices_aliased_ptr is None:
                    self._state_indices_aliased_ptr = indices.data_ptr()
                else:
                    assert indices.data_ptr(
                    ) == self._state_indices_aliased_ptr, (
                        "kv_cache_manager.get_state_indices() must return a "
                        "buffer with a stable data pointer when CUDA graphs "
                        "are used; got a different address than the first "
                        "call.")
                self.state_indices = indices
                self._state_indices_buffer = kv_cache_manager._state_indices_buffer
            elif isinstance(indices, torch.Tensor):
                # CPU tensor → bulk H2D
                self.state_indices_cpu[:batch_size].copy_(indices[:batch_size])
                self._state_indices_buffer.update(
                    self.state_indices_cpu[:batch_size])
            else:
                # indices is a Python sequence (e.g. List[int]); data
                # already lives on host, CPU staging is fine. One bulk
                # conversion instead of a per-element tensor write.
                assert len(indices) == batch_size, (
                    f"get_state_indices() returned {len(indices)} entries for "
                    f"a batch of {batch_size} requests.")
                self.state_indices_cpu[:batch_size].copy_(
                    torch.as_tensor(indices,
                                    dtype=self.state_indices_cpu.dtype))
                self._state_indices_buffer.update(
                    self.state_indices_cpu[:batch_size])

        if num_contexts > 0:
            torch.cumsum(context_lens,
                         dim=0,
                         dtype=torch.int,
                         out=self.cu_seqlens[1:num_contexts + 1])
            torch.add(self.cu_seqlens[num_contexts],
                      self._arange_buffer[1:batch_size - num_contexts + 1],
                      out=self.cu_seqlens[num_contexts + 1:batch_size + 1])
            # Need both `query_start_loc` and `query_start_loc_long` because `causal_conv1d_fn`
            # accepts only `int32` while `chunk_gated_delta_rule` accepts only `long`.
            self.query_start_loc = self.cu_seqlens[:batch_size + 1]
            self._cu_seqlens_long[:batch_size + 1].copy_(self.query_start_loc)
            self.query_start_loc_long = self._cu_seqlens_long[:batch_size + 1]
            self.seq_idx = torch.repeat_interleave(
                self._arange_buffer[:num_contexts],
                repeats=context_lens,
                output_size=num_ctx_tokens).unsqueeze(0)

            # Build "has initial state" flags on CPU first, then issue a
            # single async H2D copy from the pinned staging buffer.
            num_cached_tokens_per_seq = attn_metadata.kv_cache_params.num_cached_tokens_per_seq
            if isinstance(num_cached_tokens_per_seq, torch.Tensor):
                # Keep this as a CPU bool view/tensor to avoid introducing an
                # implicit sync point while reading per-sequence cache status.
                initial_states_cpu = num_cached_tokens_per_seq[:num_contexts].to(
                    dtype=torch.bool, device='cpu')
            else:
                # Fallback when cache metadata is provided as a Python sequence.
                initial_states_cpu = torch.tensor([
                    num_cached_tokens_per_seq[i] > 0
                    for i in range(num_contexts)
                ],
                                                  dtype=torch.bool,
                                                  device='cpu')

            self.has_initial_states_cpu[:num_contexts].copy_(initial_states_cpu)
            # Warmup-only override: force HAS_INITSTATES=True path so the
            # HAS_INITSTATES=True variants of _state_passing_fwd_kernel,
            # _chunk_scan_fwd_kernel, and _chunk_state_varlen_kernel compile
            # during warmup instead of the first real-request iter that hits
            # chunked prefill with cached tokens. Gate is a class-scoped
            # context manager (see ``force_initial_states_for_warmup``) so it
            # cannot silently affect real inference.
            if Mamba2Metadata._warmup_force_initial_states:
                self.has_initial_states_cpu[:num_contexts].fill_(True)
            # Mirror CPU staging flags to the CUDA-side buffer asynchronously.
            self.has_initial_states[:num_contexts].copy_(
                self.has_initial_states_cpu[:num_contexts], non_blocking=True)
            # Keep a host boolean gate for chunk metadata construction.
            self.use_initial_states = bool(
                self.has_initial_states_cpu[:num_contexts].any())

            if self.use_initial_states:
                _extra = compute_extra_chunks_cpu(attn_metadata.seq_lens,
                                                  num_contexts, self.chunk_size)

                self.chunk_indices, self.chunk_offsets = cu_seqlens_to_chunk_indices_offsets_triton(
                    self.cu_seqlens[:num_contexts + 1],
                    self.chunk_size,
                    total_seqlens=num_ctx_tokens,
                    extra_chunks=_extra)
            else:
                self.chunk_indices = None
                self.chunk_offsets = None
        else:
            self.query_start_loc = None
            self.query_start_loc_long = self._arange_buffer_long[:batch_size +
                                                                 1]

        periodic_plans = getattr(kv_cache_manager, "periodic_snapshot_plan",
                                 None)
        if periodic_plans:
            if request_ids is None or num_contexts != 1:
                raise RuntimeError(
                    "Periodic snapshot reservation has no matching context")
            reservation = periodic_plans.get(request_ids[0])
            if reservation is None:
                raise RuntimeError(
                    "Periodic snapshot reservation has no matching request")
            self._prepare_periodic_snapshot(attn_metadata, kv_cache_manager,
                                            reservation)

        # Complete any deferred recurrent-state block onboards scheduled by
        # CppMambaHybridCacheManager.prepare_resources(). prepare_resources
        # only enqueues the async cudaMemcpyAsync calls and sets a pending
        # flag; we sync the onboard stream here, so CPU-side prep
        # work in DecoderInputPreparer.prepare_inputs overlaps with the in-flight transfers.
        # Cheap no-op on cache managers without this method or when no
        # transfers were scheduled this iteration.
        flush = getattr(kv_cache_manager, "flush_state_transfers", None)
        if flush is not None:
            flush()
