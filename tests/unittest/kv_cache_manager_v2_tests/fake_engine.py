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
    from kv_cache_manager_v2_tests._kvcm2_test_kernels import (
        Value,
        ValueBatch,
        delay_value_batches,
        encode_token,
    )
else:
    with temporary_sys_path(_TEST_DIR):
        from _kvcm2_test_kernels import Value, ValueBatch, delay_value_batches, encode_token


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


class _BufferSpec(NamedTuple):
    layer_id: LayerId
    buf_id: int
    role: DataRole
    buf_size: int
    is_ssm: bool
    tokens_per_block: int
    values_per_head: int
    window_size: int | None
    sink: int


class _PageBuffer(NamedTuple):
    spec: _BufferSpec
    base: int
    stride: int
    beam: int
    num_heads: int

    def add_task(
        self, batch: ValueBatch, page: int, token_offset: int, count: int, *, page_offset: int = 0
    ) -> None:
        spec = self.spec
        offset_in_head = page_offset * spec.values_per_head * _VALUE_SIZE
        batch.add(
            address=self.base + self.stride * page + offset_in_head,
            values_per_head=spec.values_per_head,
            num_heads=self.num_heads,
            page_tokens=spec.tokens_per_block,
            layer=int(spec.layer_id),
            buffer=spec.buf_id,
            beam=self.beam,
            token_offset=token_offset,
            token_count=count,
        )


def _collect_attention_tasks(
    buffer: _PageBuffer,
    pages: Sequence[int],
    capacity: int,
    kv_history_len: int,
    history_len: int,
    input_len: int,
    hist_base: int,
    inp_base: int,
    checks: ValueBatch,
    fills: ValueBatch,
) -> None:
    spec = buffer.spec
    tpb = spec.tokens_per_block
    win_beg = 0 if spec.window_size is None else max(0, history_len + 1 - spec.window_size)
    for ordinal, page in enumerate(pages):
        p_beg = tpb * ordinal
        if p_beg >= capacity:
            break
        p_end = p_beg + tpb
        need_page = p_beg < spec.sink or win_beg < min(p_end, capacity)
        # A draft history can differ from the cache's published history.
        if kv_history_len == history_len:
            assert (page != BAD_PAGE_INDEX) == need_page, (spec.layer_id, ordinal, page)
        if page != BAD_PAGE_INDEX and p_beg < history_len:
            buffer.add_task(checks, page, hist_base + p_beg, min(p_end, history_len) - p_beg)

    if not input_len:
        return
    inp_end = history_len + input_len
    assert inp_end <= capacity
    ord_end = div_up(inp_end, tpb)
    assert ord_end <= len(pages)
    for ordinal in range(history_len // tpb, ord_end):
        page = pages[ordinal]
        assert page != BAD_PAGE_INDEX
        b_beg = max(history_len, ordinal * tpb)
        b_end = min(inp_end, (ordinal + 1) * tpb)
        buffer.add_task(
            fills, page, inp_base + b_beg - history_len, b_end - b_beg, page_offset=b_beg % tpb
        )


class FakeEngine:
    def __init__(self, config: KVCacheManagerConfig, num_heads: int = 1) -> None:
        self.cfg = config
        self.num_heads = num_heads

    @cached_property
    def _buffer_specs(self) -> tuple[_BufferSpec, ...]:
        specs: list[_BufferSpec] = []
        for layer_cfg in sorted(self.cfg.layers, key=lambda layer: layer.layer_id):
            is_ssm = isinstance(layer_cfg, SsmLayerConfig)
            window_size = None if is_ssm else layer_cfg.window_size
            sink = 0 if is_ssm else value_or(layer_cfg.num_sink_tokens, 0)
            for buf_id, buf in enumerate(layer_cfg.buffers):
                tpb = 1 if is_ssm else (buf.tokens_per_block_override or self.cfg.tokens_per_block)
                head_bytes = exact_div(buf.size, tpb * self.num_heads)
                values_per_head = exact_div(head_bytes, _VALUE_SIZE)
                specs.append(
                    _BufferSpec(
                        layer_id=layer_cfg.layer_id,
                        buf_id=buf_id,
                        role=buf.role,
                        buf_size=buf.size,
                        is_ssm=is_ssm,
                        tokens_per_block=tpb,
                        values_per_head=values_per_head,
                        window_size=window_size,
                        sink=sink,
                    )
                )
        return tuple(specs)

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
        ssm_checks = ValueBatch(check_tokens)
        stable_checks = ValueBatch(check_tokens)
        fills = ValueBatch(fill_tokens)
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

                    buffer = _PageBuffer(spec, pool, stride, int(beam), self.num_heads)
                    if spec.is_ssm:
                        ssm_key = (lc_id, True)
                        ssm_idx = base_pages_cache.get(ssm_key)
                        if ssm_idx is None:
                            ssm_idx = kv_cache.get_ssm_block_base_index(lc_id, beam)
                            base_pages_cache[ssm_key] = ssm_idx
                        page = (
                            bad
                            if ssm_idx == bad
                            else converter([ssm_idx], index_mode, scratch_range, scratch_slots)[0]
                        )
                        # The SSM slot stores only the state after the last token.
                        if history_len and page != bad:
                            target = ssm_checks if input_len else stable_checks
                            buffer.add_task(target, page, hist_base + history_len - 1, 1)
                        if input_len:
                            assert page != bad
                            buffer.add_task(fills, page, inp_base + input_len - 1, 1)
                        continue

                    attn_key = (lc_id, False)
                    base_pages = base_pages_cache.get(attn_key)
                    if base_pages is None:
                        base_pages = kv_cache.get_base_page_indices(lc_id, beam)
                        base_pages_cache[attn_key] = base_pages

                    pages = converter(base_pages, index_mode, scratch_range, scratch_slots)

                    _collect_attention_tasks(
                        buffer,
                        pages,
                        capacity,
                        kv_history_len,
                        history_len,
                        input_len,
                        hist_base,
                        inp_base,
                        stable_checks,
                        fills,
                    )

        # Verify all history before writing, then re-verify non-overwritten history
        # (attention pages and history-only SSM slots) after fills to catch aliasing.
        delay_value_batches(
            ssm_checks.task_count + fills.task_count + stable_checks.task_count, stream
        )
        ssm_checks.launch(stream, check=True)
        stable_checks.launch(stream, check=True, consume=False)
        fills.launch(stream, check=False)
        stable_checks.launch(stream, check=True)
