# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""No dead DSA metadata device work between decode-graph replays.

Between two replays the GPU runs the next step's eager input preparation as a serial chain (DEP32 c2: 27 operations,
~134 us, 15 of them issued by ``DSAtrtllmAttentionMetadata.prepare``). On a generation-only step that replays a captured
decode graph, the graph's own input preprocessing calls ``on_update_kv_lens`` before any layer (after the overlap
scheduler's KV-length correction, which only the graph knows), and on a generation-only step that rebuilds, from the
corrected lengths, everything below that the eager prepare uploads from provisional host lengths:

* the indexer's MQA-logits schedule (``_rebuild_indexer_schedule``: the 2-D indexer KV lengths, the DeepGEMM schedule
  and its copy into ``scheduler_metadata_buffer``) -- eager ``Indexer.prepare_scheduler_metadata`` is a kernel, a
  schedule kernel and a device copy;
* ``req_idx_per_token``, ``slot_mapping_fp8`` / ``slot_mapping_scale`` and the generation ``gen_kv_indptr`` /
  ``gen_cached_token_indptr`` (the fused DSA decode-metadata kernel) -- eager prepare uploads each from the host.

So on such steps the eager prepare skips the schedule and writes those five uploads into host twins of the device
buffers (its host-side bookkeeping is unchanged): five copies and three launches fewer between the replays. Every
other step (contexts, eager forwards, captures, the FP8-DS-MLA token-position path the fused kernel does not write)
runs the built-in prepare.

``enable_boundary_trim`` installs it. B2 below (``enable_block_table_skip``) skips the step's block-table uploads
when the device buffer already holds them.
"""

import weakref

import torch

_RETARGET = (
    "req_idx_per_token",
    "slot_mapping_fp8",
    "slot_mapping_scale",
    "gen_kv_indptr",
    "gen_cached_token_indptr",
)


def _rebuilt_in_graph(md) -> bool:
    """Whether the replayed graph's ``on_update_kv_lens`` rewrites the retargeted buffers and the schedule before any
    reader (generation-only graph replay with the fused DSA decode metadata)."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import _fused_dsa_meta_enabled

    return bool(
        md.is_cuda_graph
        and not torch.cuda.is_current_stream_capturing()
        and md.kv_cache_manager is not None
        and md.num_contexts == 0
        and md.num_generations > 0
        and md.num_tokens > 0
        and _fused_dsa_meta_enabled()
        and not md.use_fp8_ds_mla
        and not getattr(md, "enable_helix", False)
        and not getattr(md, "use_expanded_buffers_for_mtp", False)
        and not getattr(md, "sparse_offload_state", None)
        and all(
            isinstance(getattr(md, n, None), torch.Tensor) and getattr(md, n).is_cuda
            for n in _RETARGET
        )
    )


def _host_twin(md, name, dev):
    twins = md.__dict__.setdefault("_lt_host_twins", {})
    twin = twins.get(name)
    if twin is None or twin.shape != dev.shape or twin.dtype != dev.dtype:
        twin = torch.empty(dev.shape, dtype=dev.dtype, device="cpu")
        twins[name] = twin
    return twin


def _prepare(self):
    if not _rebuilt_in_graph(self):
        return _BUILTIN_PREPARE(self)
    devs = {n: getattr(self, n) for n in _RETARGET}
    for n, dev in devs.items():
        setattr(self, n, _host_twin(self, n, dev))
    self._lt_skip_eager_schedule = True
    try:
        return _BUILTIN_PREPARE(self)
    finally:
        self._lt_skip_eager_schedule = False
        for n, dev in devs.items():
            setattr(self, n, dev)


def _prepare_scheduler_metadata(metadata):
    if not getattr(metadata, "_lt_skip_eager_schedule", False):
        return _BUILTIN_SCHEDULE(metadata)
    # The host-side state the built-in leaves: the schedule is not stale, and the runtime indexer lengths view the
    # step's KV lengths (a view: no device work at compress ratio 1, else the built-in runs).
    if getattr(metadata, "_indexer_compress_ratio", 1) > 1:
        return _BUILTIN_SCHEDULE(metadata)
    nc, ng = metadata.num_contexts, metadata.num_generations
    metadata.indexer_schedule_stale = False
    metadata.gen_indexer_kv_lens_cuda_runtime = metadata.get_indexer_kv_lens(
        metadata.kv_lens_cuda_runtime[nc : nc + ng]
    )
    return None


_BUILTIN_PREPARE = None
_BUILTIN_SCHEDULE = None


def enable_boundary_trim() -> bool:
    """Install the trimmed prepare process-wide on the DSA metadata class (idempotent)."""
    global _BUILTIN_PREPARE, _BUILTIN_SCHEDULE
    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer
    from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import (
        DSAtrtllmAttentionMetadata,
    )

    if _BUILTIN_PREPARE is not None:
        return True
    _BUILTIN_PREPARE = DSAtrtllmAttentionMetadata.prepare
    _BUILTIN_SCHEDULE = Indexer.prepare_scheduler_metadata
    DSAtrtllmAttentionMetadata.prepare = _prepare
    Indexer.prepare_scheduler_metadata = staticmethod(_prepare_scheduler_metadata)
    return True


# --- B2: block-table uploads skipped when the device buffer already holds them -------------------------------------
#
# Every step's prepare uploads three block tables whole and clamps the device buffer (DEP32 c2: the INDEX_KEY block
# offsets 131 KB + clamp, the expanded INDEX_KEY page table 262 KB + clamp, the TopK-conversion block table 12 KB: six
# operations, ~14 us busy plus their gaps), although at decode a request's table changes only when it crosses a block
# (every ~18 steps at ~3.5 tokens per step). Only these three methods write those device buffers (the expanded table
# also the sm90 / ragged expansions, which drop the record below). Each upload is recorded per device buffer (its
# address, a finalizer on the tensor that wrote it, the upload's key and a host copy of its rows); an upload whose key
# and rows equal the buffer's last recorded upload leaves the device buffer exactly as the upload and clamp would, so it
# is skipped. Any other writer drops the record, so the next upload runs.

_LAST = {}  # device data_ptr -> (key, host rows, token)
_SKIPS = [0, 0, 0]  # skipped, uploaded, skipped with a device mismatch (check mode)
_B2_CHECK = False  # debug: on every skip, read the device rows back and compare (synchronizes)


def _drop(ptr, token):
    last = _LAST.get(ptr)
    if last is not None and last[2] is token:
        del _LAST[ptr]


def _forget(dev):
    _LAST.pop(dev.data_ptr(), None)


def _already_there(dev, key, host, region=None, expected=None) -> bool:
    """Whether ``dev`` holds what this upload of ``host`` (under ``key``) would leave; otherwise record the upload.
    Check mode: ``region()`` (the device rows the upload writes) must equal ``expected()`` on every skip."""
    ptr = dev.data_ptr()
    key = (key, tuple(dev.shape), dev.dtype, host.dtype)
    last = _LAST.get(ptr)
    if (
        last is not None
        and last[0] == key
        and last[1].shape == host.shape
        and torch.equal(last[1], host)
    ):
        _SKIPS[0] += 1
        if _B2_CHECK and region is not None:
            torch.cuda.current_stream().synchronize()
            if not torch.equal(region().cpu(), expected()):
                _SKIPS[2] += 1
        return True
    token = object()
    _LAST[ptr] = (key, host.clone(), token)
    weakref.finalize(dev, _drop, ptr, token)
    _SKIPS[1] += 1
    return False


def _update_indexer_k_cache_block_offsets(self) -> torch.Tensor:
    """Built-in ``_update_indexer_k_cache_block_offsets`` with the upload + clamp skipped when already there."""
    cache_manager = self.kv_cache_manager
    pool_indices = cache_manager.get_pool_block_indices(
        self.num_seqs,
        request_ids=self.request_ids,
        num_contexts=self.num_contexts,
        beam_width=self.beam_width,
    )
    page_indices = pool_indices * cache_manager.indexer_k_cache_page_scale
    num_blocks = page_indices.shape[1]
    self.host_indexer_k_cache_block_offsets[: self.num_seqs, :num_blocks].copy_(page_indices)
    host = self.host_indexer_k_cache_block_offsets[: self.num_seqs]
    dev = self.indexer_k_cache_block_offsets
    n = self.num_seqs
    if not _already_there(dev, ("indexer", n), host, lambda: dev[:n], lambda: host.clamp(min=0)):
        dev[: self.num_seqs].copy_(host, non_blocking=True)
        dev.clamp_(min=0)
    return pool_indices


def _refresh_expanded_block_table(self, repeat_factor=None):
    """Built-in ``_refresh_expanded_block_table`` with the upload + clamp skipped when already there."""
    if self.kv_cache_manager is None or self.num_generations == 0:
        return
    use_runtime_layout = False
    if repeat_factor is None:
        if self.use_expanded_buffers_for_mtp:
            use_runtime_layout = True
        elif self.expand_for_dsl and self.dsl_expand_factor > 1:
            repeat_factor = self.dsl_expand_factor
        else:
            return
    max_len = self.host_indexer_k_cache_block_offsets.shape[1]
    gen_block_tensor = self.host_indexer_k_cache_block_offsets[
        self.num_contexts : self.num_seqs, :max_len
    ]
    if use_runtime_layout:
        expanded_blocks, num_tokens = self.expand_per_gen_token(gen_block_tensor, dim=0)
    else:
        num_tokens = self.num_generations * repeat_factor
        expanded_blocks = gen_block_tensor.repeat_interleave(repeat_factor, dim=0)
    self.host_block_table_expanded[:num_tokens, :max_len].copy_(expanded_blocks, non_blocking=True)
    host = self.host_block_table_expanded[:num_tokens]
    dev = self.block_table_expanded
    if not _already_there(
        dev, ("expanded", num_tokens), host, lambda: dev[:num_tokens], lambda: host.clamp(min=0)
    ):
        dev[:num_tokens].copy_(host, non_blocking=True)
        dev.clamp_(min=0)


def _prepare_for_indexer_k_cache(self):
    """Built-in ``prepare_for_indexer_k_cache`` with the TopK-conversion block table upload skipped when already
    there."""
    from tensorrt_llm._utils import prefer_pinned

    if self.kv_cache_manager is None:
        return
    pool_indices = self._update_indexer_k_cache_block_offsets()
    cached_token_lens = torch.tensor(
        self.kv_cache_params.num_cached_tokens_per_seq, dtype=torch.int, device="cpu"
    )
    if self.enable_helix:
        active_rank = ~self.helix_is_inactive_rank_cpu[: self.num_seqs]
        kv_lens = cached_token_lens.clone()
        kv_lens[active_rank] += self.seq_lens_kv[active_rank]
    else:
        kv_lens = cached_token_lens + self.seq_lens_kv
    tokens_per_block = self.kv_cache_manager.tokens_per_block
    num_blocks_per_seq = (kv_lens[: self.num_seqs] + tokens_per_block - 1) // tokens_per_block
    max_blocks_used = num_blocks_per_seq.max().item() if self.num_seqs > 0 else 1
    host_block_table = torch.empty(
        (pool_indices.shape[0], max_blocks_used),
        dtype=pool_indices.dtype,
        pin_memory=prefer_pinned(),
    )
    host_block_table.copy_(pool_indices[:, :max_blocks_used])
    pad_cols = torch.arange(max_blocks_used, dtype=num_blocks_per_seq.dtype)
    host_block_table.masked_fill_(
        pad_cols.unsqueeze(0) >= num_blocks_per_seq[: self.num_seqs].unsqueeze(1), -1
    )
    dev = self.block_table
    n = self.num_seqs
    if not _already_there(
        dev,
        ("topk", n, max_blocks_used),
        host_block_table,
        lambda: dev[:n, :max_blocks_used],
        lambda: host_block_table,
    ):
        dev[: self.num_seqs, :max_blocks_used].copy_(host_block_table, non_blocking=True)


def _forgetting(builtin, *buffers):
    """``builtin`` followed by dropping the records of ``buffers`` (attribute names) it may have written."""

    def wrapped(self, *args, **kwargs):
        out = builtin(self, *args, **kwargs)
        for name in buffers:
            dev = getattr(self, name, None)
            if isinstance(dev, torch.Tensor):
                _forget(dev)
        return out

    return wrapped


_BUILTIN_B2 = None


def enable_block_table_skip(check: bool = False) -> bool:
    """Install B2 process-wide on the DSA metadata class (idempotent). ``check``: debug read-back of every skip."""
    global _BUILTIN_B2, _B2_CHECK
    _B2_CHECK = bool(check)
    from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import (
        DSAtrtllmAttentionMetadata as M,
    )

    if _BUILTIN_B2 is not None:
        return True
    _BUILTIN_B2 = {
        n: getattr(M, n)
        for n in (
            "_update_indexer_k_cache_block_offsets",
            "_refresh_expanded_block_table",
            "prepare_for_indexer_k_cache",
            "prepare_for_spec_decode",
            "apply_device_ragged_layout",
        )
    }
    M._update_indexer_k_cache_block_offsets = _update_indexer_k_cache_block_offsets
    M._refresh_expanded_block_table = _refresh_expanded_block_table
    M.prepare_for_indexer_k_cache = _prepare_for_indexer_k_cache
    # The other writers of the expanded table (sm90 / ragged MTP expansions) drop its record.
    spec = _BUILTIN_B2["prepare_for_spec_decode"]

    def prepare_for_spec_decode(self, kv_lens):
        out = spec(self, kv_lens)
        if self.use_expanded_buffers_for_mtp:
            _forget(self.block_table_expanded)
        return out

    M.prepare_for_spec_decode = prepare_for_spec_decode
    M.apply_device_ragged_layout = _forgetting(
        _BUILTIN_B2["apply_device_ragged_layout"], "block_table_expanded"
    )
    return True
