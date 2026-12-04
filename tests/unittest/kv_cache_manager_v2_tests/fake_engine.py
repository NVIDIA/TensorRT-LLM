# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import array
import ctypes
import os
import sys
from collections.abc import Sequence
from functools import cached_property
from importlib.util import find_spec
from typing import TYPE_CHECKING, NamedTuple

if not TYPE_CHECKING and find_spec("kv_cache_manager_v2") is not None:
    from kv_cache_manager_v2 import (
        BAD_PAGE_INDEX,
        NDEBUG,
        AttentionLayerConfig,
        CudaStream,
        DataRole,
        KVCacheManagerConfig,
        LayerId,
        PageIndexMode,
        SsmLayerConfig,
        TokenIdExt,
        _KVCache,
    )
else:
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        BAD_PAGE_INDEX,
        NDEBUG,
        AttentionLayerConfig,
        CudaStream,
        DataRole,
        KVCacheManagerConfig,
        LayerId,
        PageIndexMode,
        SsmLayerConfig,
        TokenIdExt,
        _KVCache,
    )

_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
# cuda_test_utils supplies temporary_sys_path, so its own path entry is added and
# removed by hand here; every later sibling import goes through that helper.
_ADDED_TEST_DIR = _TEST_DIR not in sys.path
if _ADDED_TEST_DIR:
    sys.path.insert(0, _TEST_DIR)
try:
    from cuda_test_utils import (  # noqa: E402
        div_up,
        exact_div,
        get_uniform_attribute,
        temporary_sys_path,
        typed_range,
        value_or,
    )
finally:
    if _ADDED_TEST_DIR:
        sys.path.remove(_TEST_DIR)

if TYPE_CHECKING:
    from kv_cache_manager_v2_tests.kernels import (
        VALUE_TASK_STRUCT,
        Value,
        check_values_batch,
        encode_token,
        fill_values_batch,
    )
else:
    with temporary_sys_path(_TEST_DIR):
        from kernels import (
            VALUE_TASK_STRUCT,
            Value,
            check_values_batch,
            encode_token,
            fill_values_batch,
        )


class Step(NamedTuple):
    kv_cache: _KVCache
    input: list[TokenIdExt]  # when empty, just check history
    history: list[TokenIdExt]


class Role:
    """Constants for data roles in KV cache management."""

    KEY = DataRole("key")
    VALUE = DataRole("value")
    KEY_BLOCK_QUANT = DataRole("key_block_quant")
    VALUE_BLOCK_QUANT = DataRole("value_block_quant")


roles = (Role.KEY, Role.VALUE, Role.KEY_BLOCK_QUANT, Role.VALUE_BLOCK_QUANT)

_VALUE_SIZE = ctypes.sizeof(Value)
_PACK_TASK = VALUE_TASK_STRUCT.pack


class _BufferSpec(NamedTuple):
    layer_id: LayerId
    buf_id: int
    role: DataRole
    buf_size: int
    is_ssm: bool
    tokens_per_block: int
    token_bytes: int
    values_per_head: int
    window_size: int | None
    sink: int


class FakeEngine:
    cfg: KVCacheManagerConfig
    num_heads: int
    tokens_per_block_map: dict[LayerId, list[int]]

    def __init__(self, config: KVCacheManagerConfig, num_heads: int = 1) -> None:
        super().__init__()
        self.cfg = config
        self.num_heads = num_heads
        self.tokens_per_block_map = {
            layer.layer_id: [
                buf.tokens_per_block_override or config.tokens_per_block for buf in layer.buffers
            ]
            for layer in config.layers
        }

    @cached_property
    def _buffer_specs(self) -> tuple[_BufferSpec, ...]:
        specs: list[_BufferSpec] = []
        for layer_cfg in sorted(self.cfg.layers, key=lambda layer: layer.layer_id):
            is_ssm = isinstance(layer_cfg, SsmLayerConfig)
            window_size = None if is_ssm else layer_cfg.window_size
            sink = 0 if is_ssm else value_or(layer_cfg.num_sink_tokens, 0)
            for buf_id, buf in enumerate(layer_cfg.buffers):
                tpb = 1 if is_ssm else (buf.tokens_per_block_override or self.cfg.tokens_per_block)
                token_bytes = buf.size if is_ssm else exact_div(buf.size, tpb)
                head_bytes = exact_div(token_bytes, self.num_heads)
                values_per_head = exact_div(head_bytes, _VALUE_SIZE)
                specs.append(
                    _BufferSpec(
                        layer_id=layer_cfg.layer_id,
                        buf_id=buf_id,
                        role=buf.role,
                        buf_size=buf.size,
                        is_ssm=is_ssm,
                        tokens_per_block=tpb,
                        token_bytes=token_bytes,
                        values_per_head=values_per_head,
                        window_size=window_size,
                        sink=sink,
                    )
                )
        return tuple(specs)

    @cached_property
    def layers(self) -> dict[LayerId, AttentionLayerConfig | SsmLayerConfig]:
        return {
            layer.layer_id: layer
            for layer in sorted(self.cfg.layers, key=lambda layer: layer.layer_id)
        }

    def execute(self, batch: Sequence[Step], stream: CudaStream) -> None:
        assert batch
        manager = get_uniform_attribute(batch, lambda step: step.kv_cache.manager)

        # Query static per-(layer, buffer) manager metadata once per execute() call.
        buf_meta = []
        for spec in self._buffer_specs:
            stride = manager.get_page_stride(spec.layer_id, spec.role)
            assert NDEBUG or spec.is_ssm or spec.buf_size == stride
            lc_id = manager.get_layer_group_id(spec.layer_id)
            converter = manager.get_page_index_converter(spec.layer_id, spec.role)
            buf_meta.append((spec, lc_id, stride, converter))

        pool_cache: dict[tuple[LayerId, DataRole, PageIndexMode], int] = {}
        check_tokens = array.array("I")
        fill_tokens = array.array("I")
        check_tasks = bytearray()
        fill_tasks = bytearray()
        num_check_tasks = 0
        num_fill_tasks = 0
        num_heads = self.num_heads
        pack = _PACK_TASK
        bad = BAD_PAGE_INDEX

        for kv_cache, inp, history in batch:
            history_len = len(history)
            input_len = len(inp)
            hist_base = len(check_tokens)
            if history_len:
                check_tokens.extend(encode_token(t) for t in history)
            inp_base = len(fill_tokens)
            if input_len:
                fill_tokens.extend(encode_token(t) for t in inp)

            capacity = kv_cache.capacity
            kv_history_len = kv_cache.history_length

            lc_state: dict[object, tuple[PageIndexMode, object, object]] = {}
            for beam in typed_range(kv_cache.beam_width):
                base_pages_cache: dict[tuple[object, bool], object] = {}
                for spec, lc_id, stride, converter in buf_meta:
                    state = lc_state.get(lc_id)
                    if state is None:
                        index_mode = (
                            PageIndexMode.SHARED
                            if kv_cache.supports_index_mode(PageIndexMode.SHARED, lc_id)
                            else PageIndexMode.PER_LAYER
                        )
                        scratch_range = kv_cache.get_swa_scratch_range(lc_id) or None
                        scratch_slots = kv_cache.get_scratch_slots(lc_id)
                        state = (index_mode, scratch_range, scratch_slots)
                        lc_state[lc_id] = state
                    else:
                        index_mode, scratch_range, scratch_slots = state

                    pool_key = (spec.layer_id, spec.role, index_mode)
                    pool = pool_cache.get(pool_key)
                    if pool is None:
                        pool = int(
                            manager.get_mem_pool_base_address(spec.layer_id, spec.role, index_mode)
                        )
                        pool_cache[pool_key] = pool

                    layer_id = int(spec.layer_id)
                    buf_id = spec.buf_id
                    beam_int = int(beam)
                    tpb = spec.tokens_per_block
                    vph = spec.values_per_head

                    if spec.is_ssm:
                        ssm_key = (lc_id, True)
                        ssm_idx = base_pages_cache.get(ssm_key)
                        if ssm_idx is None:
                            ssm_idx = kv_cache.get_ssm_block_base_index(lc_id, beam)
                            base_pages_cache[ssm_key] = ssm_idx
                        if history_len and ssm_idx != bad:
                            pages = converter([ssm_idx], index_mode, scratch_range, scratch_slots)
                            page = pages[0]
                            if page != bad:
                                check_tasks.extend(
                                    pack(
                                        pool + stride * page,
                                        vph,
                                        num_heads,
                                        1,
                                        layer_id,
                                        buf_id,
                                        beam_int,
                                        hist_base + history_len - 1,
                                        1,
                                    )
                                )
                                num_check_tasks += 1
                        if input_len:
                            assert ssm_idx != bad
                            pages = converter([ssm_idx], index_mode, scratch_range, scratch_slots)
                            page = pages[0]
                            assert page != bad
                            fill_tasks.extend(
                                pack(
                                    pool + stride * page,
                                    vph,
                                    num_heads,
                                    1,
                                    layer_id,
                                    buf_id,
                                    beam_int,
                                    inp_base + input_len - 1,
                                    1,
                                )
                            )
                            num_fill_tasks += 1
                        continue

                    attn_key = (lc_id, False)
                    base_pages = base_pages_cache.get(attn_key)
                    if base_pages is None:
                        base_pages = kv_cache.get_base_page_indices(lc_id, beam)
                        base_pages_cache[attn_key] = base_pages

                    pages = converter(base_pages, index_mode, scratch_range, scratch_slots)

                    # Check history pages.
                    win_beg = (
                        0
                        if spec.window_size is None
                        else max(0, history_len + 1 - spec.window_size)
                    )
                    sink = spec.sink
                    for ordinal, page in enumerate(pages):
                        p_beg = tpb * ordinal
                        if page == bad or p_beg >= capacity:
                            continue
                        p_end = p_beg + tpb
                        need_page = (p_beg < sink and 0 < p_end) or (
                            p_beg < capacity and win_beg < min(p_end, capacity)
                        )
                        if not need_page:
                            assert kv_history_len != history_len or page == bad
                        if p_beg < history_len:
                            n_tok = min(p_end, history_len) - p_beg
                            check_tasks.extend(
                                pack(
                                    pool + stride * page,
                                    vph,
                                    num_heads,
                                    tpb,
                                    layer_id,
                                    buf_id,
                                    beam_int,
                                    hist_base + p_beg,
                                    n_tok,
                                )
                            )
                            num_check_tasks += 1

                    # Write new tokens.
                    if input_len:
                        inp_end = history_len + input_len
                        assert inp_end <= capacity
                        ord_beg = history_len // tpb
                        ord_end = div_up(inp_end, tpb)
                        token_bytes = spec.token_bytes
                        last_ord = None
                        for ordinal in range(ord_beg, min(ord_end, len(pages))):
                            last_ord = ordinal
                            page = pages[ordinal]
                            assert page != bad
                            b_beg = max(history_len, ordinal * tpb)
                            b_end = min(inp_end, (ordinal + 1) * tpb)
                            assert b_beg < b_end
                            fill_tasks.extend(
                                pack(
                                    pool + stride * page + token_bytes * (b_beg % tpb),
                                    vph,
                                    num_heads,
                                    tpb,
                                    layer_id,
                                    buf_id,
                                    beam_int,
                                    inp_base + (b_beg - history_len),
                                    b_end - b_beg,
                                )
                            )
                            num_fill_tasks += 1
                        assert last_ord is None or last_ord + 1 == ord_end

        if num_check_tasks:
            check_values_batch(check_tasks, num_check_tasks, check_tokens, stream)
        if num_fill_tasks:
            fill_values_batch(fill_tasks, num_fill_tasks, fill_tokens, stream)
