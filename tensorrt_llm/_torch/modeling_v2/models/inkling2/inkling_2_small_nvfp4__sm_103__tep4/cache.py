# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KV cache with Inkling 2's short-convolution windows as recurrent state, and the per-step
buffers the forward reads.

Every decoder layer convolves four streams over the last 4 tokens: its keys and values (this
rank's KV heads) and its attention and MoE outputs (the full hidden width). A request's step
needs the 3 inputs of each stream before its first new token. `MambaHybridCacheManagerV2` keeps
either attention pages or recurrent state on a layer, so the manager gives decoder layer `L` a
recurrent twin, layer `num_layers + L`, whose state is `L`'s windows: four buffers of `[3, C]`
(bf16) per slot, `k`, `v`, `attn` and `mlp` (`CONV_ROLES`). The base manager owns the slots: a
request holds one from when the engine first prepares resources for it (`prepare_resources`, or
`add_dummy_requests` for its warmup and CUDA-graph padding requests) until it frees the request's
KV cache, and its slot is its row in every layer's windows. The slots are sized and budgeted with
the attention pages: one for every request the KV cache's index pool admits (`resident_requests`)
and one for every reserved dummy.

Under block reuse the base manager saves a request's windows at its snapshot points
(`kv_cache_config.mamba_state_config`), as any recurrent state: a reused prefix ends at one, and the
request goes on from the windows saved there. Disaggregated serving moves the windows with the KV
pages, as the twins' state (`page_table_spec` and the `get_disagg_*` hooks).

The forward reads each step's rows from buffers at fixed addresses, which a captured CUDA graph
keeps. `step_slots` holds each row's slot. `step_tables` holds each row's page table per window
kind, sliding and global. The kernels read a row's table only up to its KV length, so the columns
past it may hold an earlier step's pages. `stage_step` writes both before the step's forward. On an
eager step the forward calls it. Before a CUDA graph replay, which runs no Python, the target's
pre-replay hook calls it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional, Sequence

import numpy as np
import torch

from tensorrt_llm._torch.disaggregation.resource.page import MapperKind, RoleLayout
from tensorrt_llm._torch.modules.mamba.mamba2_metadata import Mamba2Metadata
from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams
from tensorrt_llm._torch.pyexecutor.disagg_gen_prefetch import disagg_gen_prefetch_leases
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import _max_admissible_sequences
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
    MambaHybridCacheManagerV2,
    _get_num_cuda_graph_padding_dummy_slots,
    _mamba_snapshot_rule_counts,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
    _mamba_regular_snapshot_interval,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.page_table import PageTableSpec, Replicated, Sectioned
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.runtime.kv_cache_manager_v2 import BufferConfig, DataRole

from ..config import InklingDims, text_config_of

#: Step rows beyond `max_batch_size`: the CUDA-graph padding and warmup batches.
SPARE_ROWS = 8
#: Inputs a width-4 window keeps.
WINDOW = 3
#: The buffer role of each convolved stream's windows on a layer's recurrent twin.
CONV_ROLES = {name: DataRole(f"inkling_conv_{name}") for name in ("k", "v", "attn", "mlp")}
_BYTES_PER_VALUE = torch.bfloat16.itemsize
#: The request `KVCacheManagerV2` splits its pools for when `kv_cache_config.avg_seq_len` is unset:
#: 2048 tokens of history and the next one.
FALLBACK_TYPICAL_TOKENS = 2049


def window_widths(dims: InklingDims, tp_size: int) -> dict[str, int]:
    """The channels of each stream's windows on one rank: its KV heads, or the hidden width."""
    kv_width = dims.num_kv_heads * dims.head_dim // tp_size
    return {"k": kv_width, "v": kv_width, "attn": dims.hidden_size, "mlp": dims.hidden_size}


def window_bytes_per_slot(dims: InklingDims, tp_size: int) -> int:
    """The bytes one slot's windows take over every layer, on one rank."""
    per_layer = sum(window_widths(dims, tp_size).values()) * WINDOW * _BYTES_PER_VALUE
    return dims.num_layers * per_layer


def resident_requests(
    max_batch_size: int,
    mapping,
    *,
    is_disagg: bool,
    disable_overlap_scheduler: bool,
    gen_preemption_headroom: int = 0,
) -> int:
    """The requests that hold a slot of windows at once: every sequence the KV cache's index pool
    admits (`KVCacheManagerV2.max_admissible_sequences`).

    A request holds its slot for as long as it holds its KV cache. The index pool admits
    `max_batch_size` requests for each pipeline stage, and the requests that GEN preemption pauses.
    It admits `max_batch_size` more under the overlap scheduler without pipeline parallelism: a
    request that retires keeps its cache while the request that replaces it starts. In
    disaggregated serving it admits the same number more, and the requests that a generation
    server prefetches.
    """
    return _max_admissible_sequences(
        max_batch_size,
        mapping,
        is_disagg=is_disagg,
        disable_overlap_scheduler=disable_overlap_scheduler,
        gen_preemption_headroom=gen_preemption_headroom,
        prefetch_headroom=disagg_gen_prefetch_leases(is_disagg=is_disagg, mapping=mapping),
    )


class Inkling2StateMetadata(Mamba2Metadata):
    """The Mamba metadata the engine builds beside a recurrent-state cache manager.

    The forward reads each row's slot from the manager's step buffers (`stage_step`), so a step
    prepares nothing here.
    """

    def prepare(self, attn_metadata) -> None:
        pass

    def prepare_steady_gen_step(self, attn_metadata) -> None:
        pass


class Inkling2KVCacheManager(MambaHybridCacheManagerV2):
    """The KV cache plus each request's short-convolution windows, for every rank-local layer.

    The engine builds it as it builds `KVCacheManagerV2`, from the attention layers' geometry;
    the manager adds the layers' recurrent twins.
    """

    #: A twin's slots are addressed through its keys' windows.
    _state_anchor_role = CONV_ROLES["k"]
    #: See `Inkling2StateMetadata`.
    mamba_metadata_cls = Inkling2StateMetadata

    def __init__(
        self,
        kv_cache_config,
        kv_cache_type,
        *,
        num_layers: int,
        num_kv_heads,
        mapping,
        pretrained_config=None,
        max_batch_size: int = 1,
        layer_mask: Optional[Sequence[bool]] = None,
        **kwargs,
    ):
        dims = InklingDims.from_config(text_config_of(pretrained_config))
        if num_layers != dims.num_layers or layer_mask is not None:
            raise ValueError(
                f"Inkling2KVCacheManager keeps the {dims.num_layers} decoder layers of the model; "
                f"got num_layers={num_layers} and a layer mask {layer_mask}"
            )
        self._widths = window_widths(dims, mapping.tp_size)
        n = self._num_layers = dims.num_layers
        if not isinstance(num_kv_heads, int):
            num_kv_heads = [*num_kv_heads, *([0] * n)]
        super().__init__(
            # A geometry the base manager checks against the TP split but allocates nothing for:
            # the twins declare their buffers themselves (`_get_recurrent_buffer_configs`).
            mamba_params=MambaKVCacheParams(
                state_size=1,
                conv_kernel=WINDOW + 1,
                num_heads=mapping.tp_size,
                n_groups=mapping.tp_size,
                head_dim=1,
                mamba_layer_mask=[False] * n + [True] * n,
                target_full_attention_layer_mask=[True] * n + [False] * n,
                num_mamba_layers=n,
                num_draft_layers=0,
                dtype=torch.bfloat16,
                mamba_ssm_cache_dtype=torch.bfloat16,
            ),
            kv_cache_config=kv_cache_config,
            kv_cache_type=kv_cache_type,
            num_kv_heads=num_kv_heads,
            mapping=mapping,
            pretrained_config=pretrained_config,
            max_batch_size=max_batch_size,
            **kwargs,
        )
        # Window kinds: 0 sliding, 1 global; each kind's first layer stands for its table.
        self._sliding_window = dims.sliding_window
        self._global_layers = frozenset(dims.global_layers)
        self._kind_layers = [
            next((layer for layer in range(n) if self._kind_of(layer) == kind), None)
            for kind in (0, 1)
        ]
        self._tables_checked = False
        device = torch.device("cuda", torch.cuda.current_device())
        rows = max_batch_size + SPARE_ROWS
        max_blocks = -(-self.max_seq_len // self.tokens_per_block)
        self.step_slots = torch.zeros(rows, dtype=torch.int32, device=device)
        self.step_tables = torch.full((2, rows, max_blocks), -1, dtype=torch.int32, device=device)
        self.step_iota = torch.arange(rows + 1, dtype=torch.int32, device=device)

    @classmethod
    def get_cache_size_per_token(
        cls,
        model_config,
        mapping,
        *,
        max_batch_size: int,
        kv_cache_config,
        tokens_per_block: int,
        max_seq_len: Optional[int] = None,
        **kwargs,
    ):
        """The attention pages' (bytes per token, fixed bytes), plus the windows, costed as
        `MambaHybridCacheManagerV2` costs recurrent state: a slot per resident request
        (`resident_requests`) and reserved dummy and, under block reuse, a slot per snapshot the
        policy places (`kv_cache_config.mamba_state_config`) and a partial attention page per
        resident request."""
        slope, fixed = super(MambaHybridCacheManagerV2, cls).get_cache_size_per_token(
            model_config,
            mapping,
            max_batch_size=max_batch_size,
            kv_cache_config=kv_cache_config,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            **kwargs,
        )
        dims = InklingDims.from_config(text_config_of(model_config.pretrained_config))
        per_slot = window_bytes_per_slot(dims, mapping.tp_size)
        resident = resident_requests(
            max_batch_size,
            mapping,
            is_disagg=bool(kwargs.get("is_disagg", False)),
            disable_overlap_scheduler=bool(kwargs.get("disable_overlap_scheduler", False)),
            gen_preemption_headroom=int(kwargs.get("gen_preemption_headroom", 0)),
        )
        reserved = _get_num_cuda_graph_padding_dummy_slots(
            kwargs.get("spec_config"), max_batch_size
        ) + int(mapping.enable_attention_dp)
        # Snapshots at fixed points: per resident request, one slot for each.
        fixed_rules, _ = _mamba_snapshot_rule_counts(kv_cache_config, max_seq_len, tokens_per_block)
        # Periodic snapshots: one slot every `interval` tokens.
        interval = _mamba_regular_snapshot_interval(kv_cache_config, max_seq_len)
        fixed += (resident * (1 + fixed_rules) + reserved) * per_slot
        if fixed_rules or interval is not None:
            fixed += resident * slope * tokens_per_block
        if interval is not None:
            slope += -(-per_slot // interval)
        return slope, fixed

    def _max_resident_sequences(self) -> int:
        """Every sequence the index pool admits holds a slot of windows (`resident_requests`).

        The count follows `max_batch_size`, which the base manager changes while it searches for
        the largest batch size that a quota holds.
        """
        return resident_requests(
            self.max_batch_size,
            self.mapping,
            is_disagg=self.is_disagg,
            disable_overlap_scheduler=self._disable_overlap_scheduler,
            gen_preemption_headroom=self.gen_preemption_headroom,
        )

    def _get_typical_request_capacity(self, kv_cache_config) -> int:
        """The tokens of the typical request the pools are split for: `avg_seq_len`, else the
        request `KVCacheManagerV2` falls back to. A request holds one slot of windows whatever its
        length, so the windows' share of the pools needs no estimate of it."""
        if kv_cache_config.avg_seq_len is not None:
            return kv_cache_config.avg_seq_len
        return min(FALLBACK_TYPICAL_TOKENS, self.max_seq_len)

    def page_table_spec(self) -> PageTableSpec:
        """The attention pages as `KVCacheManagerV2` lays them out, and the twins' windows. Each of
        the 3 rows of a key or value window holds this rank's KV heads, so a row is a section split
        over the ranks with the heads; the attention and MoE outputs are all-reduced, so their
        windows are the same on every rank. The twins keep none of the SSM or convolution state
        `MambaHybridCacheManagerV2` lays out."""
        spec = super(MambaHybridCacheManagerV2, self).page_table_spec()
        rows = Sectioned((self._widths["k"] * _BYTES_PER_VALUE,) * WINDOW, dtype=torch.bfloat16)
        return replace(
            spec,
            role_layouts={
                **spec.role_layouts,
                CONV_ROLES["k"]: rows,
                CONV_ROLES["v"]: rows,
                CONV_ROLES["attn"]: Replicated(),
                CONV_ROLES["mlp"]: Replicated(),
            },
        )

    def get_disagg_role_mapper_kinds(self) -> dict:
        """How a twin's windows move between ranks, as `page_table_spec` lays them out."""
        return {
            **super().get_disagg_role_mapper_kinds(),
            CONV_ROLES["k"]: MapperKind.SECTIONED,
            CONV_ROLES["v"]: MapperKind.SECTIONED,
            CONV_ROLES["attn"]: MapperKind.REPLICATED,
            CONV_ROLES["mlp"]: MapperKind.REPLICATED,
        }

    def get_disagg_role_layouts(self) -> dict:
        """The sections of the key and value windows, as `page_table_spec` lays them out: their 3
        rows."""
        row = (self._widths["k"] * _BYTES_PER_VALUE,) * WINDOW
        return {
            **super(MambaHybridCacheManagerV2, self).get_disagg_role_layouts(),
            CONV_ROLES["k"]: RoleLayout(section_bytes=row),
            CONV_ROLES["v"]: RoleLayout(section_bytes=row),
        }

    def get_disagg_pool_view_partition(self, layer_id, role):
        """The key and value windows in transfer views of their own, though they share a pool:
        a view's sections are the rows of one window."""
        if role in (CONV_ROLES["k"], CONV_ROLES["v"]):
            return str(role), 0
        return super().get_disagg_pool_view_partition(layer_id, role)

    def _get_recurrent_buffer_configs(self, global_layer_id: int) -> list[BufferConfig]:
        return [
            BufferConfig(role=CONV_ROLES[name], size=WINDOW * width * _BYTES_PER_VALUE)
            for name, width in self._widths.items()
        ]

    def _setup_states(self) -> None:
        self.all_ssm_states = []
        self.all_conv_states = []
        # Decoder layer `L`'s windows are the state of its twin, layer `num_layers + L`.
        self._conv_state = {
            twin - self._num_layers: {
                name: self._get_state_buffer(
                    self.layer_offsets[twin], CONV_ROLES[name], torch.bfloat16, [WINDOW, width]
                )
                for name, width in self._widths.items()
            }
            for twin in self.mamba_pp_layers
        }

    def _kind_of(self, layer: int) -> int:
        return int(layer in self._global_layers)

    def conv_state(self, layer: int) -> dict:
        """Decoder layer `layer`'s windows: `k`, `v`, `attn`, `mlp`, each `[slots, 3, C]` bf16."""
        return self._conv_state[layer]

    def state_slots(self, request_ids: Sequence[int]) -> list[int]:
        """Each request's slot; a request that holds none is an error."""
        try:
            return [self._request_id_to_state_index[request_id] for request_id in request_ids]
        except KeyError as missing:
            raise RuntimeError(
                f"request {missing.args[0]} holds no short-convolution slot: the KV cache manager "
                "prepared no resources for it"
            ) from None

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
        slots = torch.tensor(self.state_slots(request_ids), dtype=torch.int32, pin_memory=pin)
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
