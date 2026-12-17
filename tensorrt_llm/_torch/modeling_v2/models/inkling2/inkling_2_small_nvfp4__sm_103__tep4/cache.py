# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`KVCacheManagerV2` with Inkling 2's short-convolution windows and the per-step buffers the
forward reads.

Every decoder layer convolves four streams over the last 4 tokens: its keys and values (this
rank's KV heads) and its attention and MoE outputs (the full hidden width). A request's step
needs the 3 inputs of each stream before its first new token, so the manager keeps them, per
layer and request, in a slot of four tensors `[slots, 3, C]` (bf16): `k`, `v`, `attn`, `mlp`.

A request takes a slot when the engine first prepares resources for it (`prepare_resources`, or
`add_dummy_requests` for its warmup and CUDA-graph padding requests) and keeps it until the
engine frees its KV cache. The windows are not part of the KV cache's prefix reuse, so block
reuse must be off.

The forward reads each step's rows from buffers at fixed addresses, which a captured CUDA graph
keeps. `step_slots` holds each row's slot. `step_tables` holds each row's page table per window
kind, sliding and global. The kernels read a row's table only up to its KV length, so the columns
past it may hold an earlier step's pages. `stage_step` writes both before the step's forward. On an
eager step the forward calls it. Before a CUDA graph replay, which runs no Python, the target's
pre-replay hook calls it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, List, Optional, Sequence

import numpy as np
import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._utils import prefer_pinned

from ..config import InklingDims, text_config_of

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

#: Slots beyond the resident requests: CUDA-graph padding and warmup requests.
SPARE_SLOTS = 8
#: Inputs a width-4 window keeps.
WINDOW = 3


class ConvSlots:
    """Which short-convolution slot each live request owns.

    A request keeps its slot, and so its windows, from its first step until it is released, also
    while it is paused; a released slot goes to the next new request.
    """

    def __init__(self, num_slots: int):
        self.num_slots = num_slots
        self._slot_of: dict[int, int] = {}
        self._free = list(range(num_slots - 1, -1, -1))

    def acquire(self, request_ids: Iterable[int]) -> list[int]:
        """Each request's slot; a request seen for the first time gets a free one."""
        slots = []
        for request_id in request_ids:
            slot = self._slot_of.get(request_id)
            if slot is None:
                if not self._free:
                    raise RuntimeError(
                        f"all {self.num_slots} short-convolution slots are in use; "
                        "more requests are live than the KV cache manager admits"
                    )
                slot = self._free.pop()
                self._slot_of[request_id] = slot
            slots.append(slot)
        return slots

    def lookup(self, request_ids: Iterable[int]) -> list[int]:
        """Each request's slot; a request that holds none is an error."""
        try:
            return [self._slot_of[request_id] for request_id in request_ids]
        except KeyError as missing:
            raise RuntimeError(
                f"request {missing.args[0]} holds no short-convolution slot: the KV cache manager "
                "prepared no resources for it"
            ) from None

    def release(self, request_id: int) -> None:
        """Free the request's slot; a request that never got one is ignored."""
        slot = self._slot_of.pop(request_id, None)
        if slot is not None:
            self._free.append(slot)


class Inkling2KVCacheManager(KVCacheManagerV2):
    """The KV cache plus each request's short-convolution windows, for every rank-local layer.

    Block reuse is refused: a reused prefix would come without the convolution windows of the
    tokens it covers.
    """

    def __init__(
        self, *args, pretrained_config=None, mapping=None, max_batch_size: int = 1, **kwargs
    ):
        super().__init__(
            *args,
            pretrained_config=pretrained_config,
            mapping=mapping,
            max_batch_size=max_batch_size,
            **kwargs,
        )
        if self.enable_block_reuse:
            raise ValueError(
                "Inkling2KVCacheManager does not support KV cache block reuse: a reused prefix "
                "comes without its short-convolution windows. Set "
                "kv_cache_config.enable_block_reuse to false."
            )
        dims = InklingDims.from_config(text_config_of(pretrained_config))
        tp = mapping.tp_size if mapping is not None else 1
        kv_width = dims.num_kv_heads * dims.head_dim // tp
        # Every sequence the manager admits holds its windows: a retiring request keeps its slot
        # one more iteration under the overlap scheduler, and a request paused by GEN preemption
        # keeps its slot, so the base manager's own count sizes the pool.
        self.num_conv_slots = self.max_admissible_sequences + SPARE_SLOTS
        widths = {"k": kv_width, "v": kv_width, "attn": dims.hidden_size, "mlp": dims.hidden_size}
        device = torch.device("cuda", torch.cuda.current_device())
        self._conv_state = [
            {
                name: torch.zeros(
                    self.num_conv_slots, WINDOW, width, dtype=torch.bfloat16, device=device
                )
                for name, width in widths.items()
            }
            for _ in range(dims.num_layers)
        ]
        self._conv_slots = ConvSlots(self.num_conv_slots)
        # Window kinds: 0 sliding, 1 global; each kind's first layer stands for its table.
        self._num_layers = dims.num_layers
        self._sliding_window = dims.sliding_window
        self._global_layers = frozenset(dims.global_layers)
        self._kind_layers = [
            next((n for n in range(dims.num_layers) if self._kind_of(n) == kind), None)
            for kind in (0, 1)
        ]
        self._tables_checked = False
        rows = max_batch_size + SPARE_SLOTS
        max_blocks = -(-self.max_seq_len // self.tokens_per_block)
        self.step_slots = torch.zeros(rows, dtype=torch.int32, device=device)
        self.step_tables = torch.full((2, rows, max_blocks), -1, dtype=torch.int32, device=device)
        self.step_iota = torch.arange(rows + 1, dtype=torch.int32, device=device)

    def _kind_of(self, layer: int) -> int:
        return int(layer in self._global_layers)

    def conv_state(self, layer: int) -> dict:
        """Layer `layer`'s windows: `k`, `v`, `attn`, `mlp`, each `[slots, 3, C]` bf16."""
        return self._conv_state[layer]

    def prepare_resources(self, scheduled_batch: ScheduledRequests) -> None:
        super().prepare_resources(scheduled_batch)
        # Before the step's forward, so that a replayed CUDA graph finds every row's slot.
        self._conv_slots.acquire(r.py_request_id for r in scheduled_batch.all_requests())

    def add_dummy_requests(
        self, request_ids: List[int], *args, **kwargs
    ) -> Optional[List[LlmRequest]]:
        requests = super().add_dummy_requests(request_ids, *args, **kwargs)
        if requests:
            self._conv_slots.acquire(r.py_request_id for r in requests)
        return requests

    def free_resources(self, request: LlmRequest, pin_on_release: bool = False) -> None:
        self._conv_slots.release(request.py_request_id)
        super().free_resources(request, pin_on_release)

    def stage_step(
        self, request_ids: Sequence[int], cached: Sequence[int], lengths: Sequence[int]
    ) -> None:
        """Write a step's rows into `step_slots` and `step_tables`, on the current stream.

        Row `r` is request `request_ids[r]`, with `cached[r]` tokens in the cache and `lengths[r]`
        new ones. Its page tables cover the blocks up to its last token; every block it reads is
        checked to have a page (`check_live_pages`).
        """
        rows = len(request_ids)
        if rows > self.step_slots.shape[0]:
            raise RuntimeError(
                f"Inkling2: a step of {rows} requests exceeds the {self.step_slots.shape[0]} rows of "
                "the step buffers"
            )
        tokens_per_block = self.tokens_per_block
        end = [-(-(c + n) // tokens_per_block) for c, n in zip(cached, lengths)]
        width = max(end)
        if width > self.step_tables.shape[-1]:
            raise RuntimeError(
                f"Inkling2: a request reads {width} KV cache blocks; the step tables hold "
                f"{self.step_tables.shape[-1]}"
            )
        if not self._tables_checked:
            self._check_kinds_share_tables(request_ids, end)
        # Fresh host tensors, pinned only when `prefer_pinned()` allows: not without a GPU, and not
        # under Confidential Compute, which makes pinned copies synchronous. The pinned allocator
        # reuses a block only after its copy finishes; `copy_` reads a pageable source before it
        # returns.
        pin = prefer_pinned()
        slots = torch.tensor(
            self._conv_slots.lookup(request_ids), dtype=torch.int32, pin_memory=pin
        )
        tables = torch.full((2, rows, width), -1, dtype=torch.int32, pin_memory=pin)
        for kind, layer in enumerate(self._kind_layers):
            # A row the manager holds fewer blocks for keeps -1 at the end, which the check sees.
            have = [min(int(self.kv_cache_map[r].num_blocks), e) for r, e in zip(request_ids, end)]
            flat = self.get_batch_cache_indices_flat(
                list(request_ids), have, layer_idx=layer
            ).numpy()
            table = tables[kind].numpy()
            offset = 0
            for row, n in enumerate(have):
                table[row, :n] = flat[offset : offset + n]
                offset += n
            check_live_pages(
                table,
                read_starts(cached, None if kind else self._sliding_window, tokens_per_block),
                end,
                layer,
                request_ids,
            )
        self.step_slots[:rows].copy_(slots, non_blocking=True)
        self.step_tables[:, :rows, :width].copy_(tables, non_blocking=True)

    def _check_kinds_share_tables(self, request_ids: Sequence[int], end: Sequence[int]) -> None:
        """Every layer of a window kind maps a request's blocks to its kind's pages, as the step
        tables assume; checked once, on the first step."""
        for layer in range(self._num_layers):
            kind = self._kind_of(layer)
            first = self._kind_layers[kind]
            if layer == first:
                continue
            ours = self.get_batch_cache_indices(
                list(request_ids), layer_idx=layer, num_blocks_per_seq=end
            )
            theirs = self.get_batch_cache_indices(
                list(request_ids), layer_idx=first, num_blocks_per_seq=end
            )
            if ours != theirs:
                raise RuntimeError(
                    f"Inkling2: layer {layer}'s KV cache pages differ from layer {first}'s, of the "
                    "same window; the step tables hold one table per window kind"
                )
        self._tables_checked = True


def read_starts(cached: Sequence[int], window: Optional[int], tokens_per_block: int) -> list[int]:
    """The first block each request reads this step: its first new token's window on a sliding
    layer (`window`), block 0 on a global one (`window` None)."""
    if window is None:
        return [0] * len(cached)
    return [max(0, c - window + 1) // tokens_per_block for c in cached]


def check_live_pages(
    table: np.ndarray,
    starts: Sequence[int],
    ends: Sequence[int],
    layer: int,
    request_ids: Sequence[int],
) -> None:
    """Fail if a block a request reads this step has no page (-1) in `table` `[R, W]`.

    Request `r` reads blocks `[starts[r], ends[r])`. `KVCacheManagerV2` keeps a sliding layer's
    pages from `history + 1 - window` on, which covers that range, so a hole there is a broken
    retention contract, reported here instead of read by the kernels.
    """
    blocks = np.arange(table.shape[1])
    read = (blocks[None, :] >= np.asarray(starts)[:, None]) & (
        blocks[None, :] < np.asarray(ends)[:, None]
    )
    holes = np.argwhere((table < 0) & read)
    if len(holes):
        row, block = (int(i) for i in holes[0])
        raise RuntimeError(
            f"Inkling2: layer {layer}: request {request_ids[row]} reads KV cache block {block}, "
            "which has no page; the KV cache manager did not keep the window the attention "
            "kernels read"
        )
