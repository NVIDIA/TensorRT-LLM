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

import itertools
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
        BeamIndex,
        CudaStream,
        DataRole,
        KVCacheManagerConfig,
        LayerId,
        MemAddress,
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
        BeamIndex,
        CudaStream,
        DataRole,
        KVCacheManagerConfig,
        LayerId,
        MemAddress,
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
        HalfOpenRange,
        div_up,
        exact_div,
        get_uniform_attribute,
        intersect,
        temporary_sys_path,
        typed_range,
        value_or,
    )
finally:
    if _ADDED_TEST_DIR:
        sys.path.remove(_TEST_DIR)

with temporary_sys_path(_TEST_DIR):
    from _kvcm2_test_kernels import check_values, fill_values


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
    def layers(self) -> dict[LayerId, AttentionLayerConfig | SsmLayerConfig]:
        return {
            layer.layer_id: layer
            for layer in sorted(self.cfg.layers, key=lambda layer: layer.layer_id)
        }

    def execute(self, batch: Sequence[Step], stream: CudaStream) -> None:
        assert batch
        manager = get_uniform_attribute(batch, lambda step: step.kv_cache.manager)
        for kv_cache, input, history in batch:
            for layer_id, layer_cfg in self.layers.items():
                for buf_id, buf in enumerate(layer_cfg.buffers):
                    role = buf.role
                    assert (
                        NDEBUG
                        or isinstance(layer_cfg, SsmLayerConfig)
                        or buf.size == manager.get_page_stride(layer_id, role)
                    )
                    for beam in typed_range(kv_cache.beam_width):
                        # check history
                        self._check_pages(kv_cache, layer_id, buf_id, beam, history, stream)
                        # write new token
                        if input:
                            self._write_new_tokens(
                                kv_cache, len(history), layer_id, buf_id, beam, input, stream
                            )

    def _check_pages(
        self,
        kv_cache: _KVCache,
        layer_id: LayerId,
        buf_id: int,
        beam: BeamIndex,
        history: Sequence[TokenIdExt],
        stream: CudaStream,
    ):
        manager = kv_cache.manager
        layer_cfg = self.layers[layer_id]
        buf = layer_cfg.buffers[buf_id]
        role = buf.role
        is_ssm = isinstance(layer_cfg, SsmLayerConfig)
        tokens_per_block = 1 if is_ssm else self.tokens_per_block_map[layer_id][buf_id]
        token_bytes = buf.size if is_ssm else exact_div(buf.size, tokens_per_block)
        lc_id = manager.get_layer_group_id(layer_id)
        index_mode = (
            PageIndexMode.SHARED
            if kv_cache.supports_index_mode(PageIndexMode.SHARED, lc_id)
            else PageIndexMode.PER_LAYER
        )
        pool = manager.get_mem_pool_base_address(layer_id, role, index_mode)
        stride = manager.get_page_stride(layer_id, role)
        if is_ssm:
            # SSM: only one page (the SSM slot), only check the last history token
            if not history:
                return
            ssm_idx = kv_cache.get_ssm_block_base_index(lc_id, beam)
            base_pages = [ssm_idx] if ssm_idx != BAD_PAGE_INDEX else []
            history = history[-1:]
        else:
            base_pages = kv_cache.get_base_page_indices(lc_id, beam)
        page_converter = manager.get_page_index_converter(layer_id, role)
        pages = page_converter(
            base_pages,
            index_mode,
            kv_cache.get_swa_scratch_range(lc_id) or None,
            kv_cache.get_scratch_slots(lc_id),
        )
        capacity = kv_cache.capacity
        history_len = len(history)
        if is_ssm:
            window = HalfOpenRange(0, 1)
            sink = 0
        else:
            window = (
                HalfOpenRange(0, capacity)
                if layer_cfg.window_size is None
                else HalfOpenRange(max(0, history_len + 1 - layer_cfg.window_size), capacity)
            )
            sink = value_or(layer_cfg.num_sink_tokens, 0)
        # check history
        for ordinal, page in enumerate(pages):
            if page == BAD_PAGE_INDEX or tokens_per_block * ordinal >= (1 if is_ssm else capacity):
                continue
            page_range = HalfOpenRange(tokens_per_block * ordinal, tokens_per_block * (ordinal + 1))
            need_page = intersect(page_range, HalfOpenRange(0, sink)) or intersect(
                page_range, window
            )
            if need_page:
                assert page != BAD_PAGE_INDEX
            else:
                assert kv_cache.history_length != history_len or page == BAD_PAGE_INDEX
            addr = MemAddress(pool + stride * page)
            tokens = history[tokens_per_block * ordinal : tokens_per_block * (ordinal + 1)]
            head_bytes = exact_div(token_bytes, self.num_heads)
            check_values(
                addr,
                head_bytes,
                self.num_heads,
                tokens_per_block,
                layer_id,
                buf_id,
                beam,
                tokens,
                stream,
            )

    def _write_new_tokens(
        self,
        kv_cache: _KVCache,
        history_len: int,
        layer_id: LayerId,
        buf_id: int,
        beam: BeamIndex,
        input: Sequence[TokenIdExt],
        stream: CudaStream,
    ):
        manager = kv_cache.manager
        layer_cfg = self.layers[layer_id]
        buf = layer_cfg.buffers[buf_id]
        role = buf.role
        is_ssm = isinstance(layer_cfg, SsmLayerConfig)
        tokens_per_block = 1 if is_ssm else self.tokens_per_block_map[layer_id][buf_id]
        token_bytes = buf.size if is_ssm else exact_div(buf.size, tokens_per_block)
        lc_id = manager.get_layer_group_id(layer_id)
        index_mode = (
            PageIndexMode.SHARED
            if kv_cache.supports_index_mode(PageIndexMode.SHARED, lc_id)
            else PageIndexMode.PER_LAYER
        )
        pool = manager.get_mem_pool_base_address(layer_id, role, index_mode)
        stride = manager.get_page_stride(layer_id, role)
        if is_ssm:
            # SSM: write only the last input token at position 0 of the SSM page
            ssm_idx = kv_cache.get_ssm_block_base_index(lc_id, beam)
            assert ssm_idx != BAD_PAGE_INDEX
            base_pages = [ssm_idx]
            input = input[-1:]
            history_len = 0
        else:
            base_pages = kv_cache.get_base_page_indices(lc_id, beam)[
                : div_up(history_len + len(input), tokens_per_block)
            ]
        page_converter = manager.get_page_index_converter(layer_id, role)
        pages = page_converter(
            base_pages,
            index_mode,
            kv_cache.get_swa_scratch_range(lc_id) or None,
            kv_cache.get_scratch_slots(lc_id),
        )
        capacity = kv_cache.capacity
        input_range = HalfOpenRange(history_len, history_len + len(input))
        if not is_ssm:
            assert input_range[1] <= capacity
        ordinal_beg = input_range[0] // tokens_per_block
        pages = itertools.islice(pages, ordinal_beg, div_up(input_range[1], tokens_per_block))
        ordinal = None
        for i, page in enumerate(pages):
            ordinal = ordinal_beg + i
            assert page != BAD_PAGE_INDEX
            page_range = HalfOpenRange(tokens_per_block * ordinal, tokens_per_block * (ordinal + 1))
            batch_range = tuple(i for i in intersect(input_range, page_range))
            assert batch_range
            tokens = input[(batch_range[0] - history_len) : (batch_range[1] - history_len)]
            addr = MemAddress(
                pool + stride * page + token_bytes * (batch_range[0] % tokens_per_block)
            )
            head_bytes = exact_div(token_bytes, self.num_heads)
            fill_values(
                addr,
                head_bytes,
                self.num_heads,
                tokens_per_block,
                layer_id,
                buf_id,
                beam,
                tokens,
                stream,
            )
        assert ordinal is None or ordinal + 1 == div_up(input_range[1], tokens_per_block)
