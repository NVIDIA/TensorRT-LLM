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
"""Shared helpers of the cache-level tests.

``build`` is the only place that knows how the executor turns main's configurations (``KvCacheConfig``,
``kv_cache_compression_config``) into a KV cache manager: it runs main's own start-up (``TorchLlmArgs``,
``KvCacheCreator.build_managers``, the binding of ``create_py_executor_instance``) and replaces only the two calls
that need a real model (the manager class of the model and its constructor arguments). The step functions drive a
request through main's calls of one executor pass. Everything else the tests read is public: the native manager
(``manager.impl``) and the methods of ``KVCacheManagerV2``.
"""

import contextlib
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Callable, Optional
from unittest.mock import patch

import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, SamplingConfig
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager, ResourceManagerType
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor, is_sm_100f
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.executor import FinishReason
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import (
    DeepSeekSparseAttentionConfig,
    DeepSeekV4SparseAttentionConfig,
    KvCacheConfig,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, _introspection

#: A low-precision GPU level is read by the attention paths of the SM100 family only.
needs_sm100 = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(),
    reason="a CUDA GPU of the SM100 family is required",
)

MIB = 1 << 20


@dataclass(frozen=True)
class Family:
    """A real manager class of one model family with a tiny shape."""

    name: str
    block: int  # tokens per block
    max_tokens: int
    shape: dict = field(default_factory=dict)  # constructor arguments of the model's shape

    @property
    def cls(self) -> type:
        if self.name == "dsa":
            from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import (
                DSACacheManagerV2,
            )

            return DSACacheManagerV2
        if self.name == "dsv4":
            from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import (
                DeepseekV4CacheManager,
            )

            return DeepseekV4CacheManager
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

        return KVCacheManagerV2

    @property
    def sparse_attention_config(self) -> Optional[object]:
        return self.shape.get("sparse_attention_config", self.shape.get("sparse_attn_config"))


DSA_SPARSE = DeepSeekSparseAttentionConfig(index_head_dim=128, index_topk=256)
DSV4_SPARSE = DeepSeekV4SparseAttentionConfig(
    index_n_heads=64,
    index_head_dim=128,
    window_size=128,
    compress_ratios=[1, 4, 128],
    index_topk=512,
    skip_indexer_for_short_seqs=False,
)

FAMILIES = {
    # GLM-5.2's class: 2 MLA layers, an FP8 latent of 576 bytes per token, indexer keys.
    "dsa": Family(
        "dsa",
        32,
        16384,
        dict(
            kv_cache_type=CacheType.SELFKONLY,
            num_layers=2,
            num_kv_heads=1,
            head_dim=576,
            max_seq_len=2048,
            dtype=DataType.FP8,
            sparse_attention_config=DSA_SPARSE,
            pretrained_config=SimpleNamespace(num_hidden_layers=2),
        ),
    ),
    # DeepSeek-V4's class: three layers with compress ratios 1 / 4 / 128.
    "dsv4": Family(
        "dsv4",
        128,
        8192,
        dict(
            kv_cache_type=CacheType.SELFKONLY,
            num_layers=3,
            num_kv_heads=1,
            head_dim=512,
            max_seq_len=1024,
            max_input_len=1024,
            dtype=DataType.FP8,
            compressor_dtype=DataType.FLOAT,
            vocab_size=129280,
            max_num_tokens=2050,
            sparse_attn_config=DSV4_SPARSE,
        ),
    ),
    # Dense K / V attention: 2 layers, 2 KV heads of 64.
    "dense": Family(
        "dense",
        32,
        4096,
        dict(
            kv_cache_type=CacheType.SELF,
            num_layers=2,
            num_kv_heads=2,
            head_dim=64,
            max_seq_len=2048,
            dtype=DataType.FP8,
        ),
    ),
}


def kv_config(family: str, **fields) -> KvCacheConfig:
    """``KvCacheConfig`` of a family's tiny manager; ``fields`` are main's fields (``dtype``, ``cache_levels``, ...)."""
    fields.setdefault("max_tokens", FAMILIES[family].max_tokens)
    fields.setdefault("enable_block_reuse", True)
    fields.setdefault("use_kv_cache_manager_v2", True)
    fields.setdefault("host_cache_size", 0)
    if family == "dsv4":
        fields.setdefault("event_buffer_max_size", 0)
    return KvCacheConfig(**fields)


def _model_engine(family: Family, chunked_prefill: bool = False) -> SimpleNamespace:
    """What the executor's builder reads of a model engine, for a model of the family with an FP8 KV cache."""
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(model_type="plain", architectures=[]),
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
        sparse_attention_config=family.sparse_attention_config,
        is_encoder_decoder=False,
        is_generation=True,
        attn_backend="TRTLLM",
    )
    return SimpleNamespace(
        model=SimpleNamespace(
            model_config=model_config, config=SimpleNamespace(torch_dtype=torch.bfloat16)
        ),
        mapping=Mapping(),
        spec_config=None,
        attn_runtime_features=SimpleNamespace(chunked_prefill=chunked_prefill),
        cuda_graph_batch_sizes=[],
        cuda_graph_padding_enabled=False,
        max_cuda_graph_batch_size=None,
    )


@dataclass
class Built:
    """A manager built as the executor builds it, with the executor's resource managers."""

    family: Family
    manager: object
    resource_manager: ResourceManager

    def close(self) -> None:
        for resource in self.resource_manager.resource_managers.values():
            if (
                resource is not None
                and resource is not self.manager
                and hasattr(resource, "shutdown")
            ):
                resource.shutdown()
        self.manager.shutdown()


def build(
    family: str,
    kv_cache_config: Optional[KvCacheConfig] = None,
    compression=None,
    *,
    max_batch_size: int = 2,
    chunked_prefill: bool = False,
    shape: Optional[dict] = None,
    **llm_fields,
) -> Built:
    """Build the KV cache manager of a family from main's configurations, the way the executor does.

    ``chunked_prefill``: the executor's prompts arrive in chunks. ``shape`` overrides the family's shape (e.g.
    ``max_seq_len``, ``max_num_tokens``). ``llm_fields`` are further fields of ``TorchLlmArgs``. Raises what the
    start-up raises.
    """
    fam = FAMILIES[family]
    if shape:
        fam = replace(fam, shape={**fam.shape, **shape})
    kv_cache_config = kv_cache_config if kv_cache_config is not None else kv_config(family)
    llm_args = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=kv_cache_config,
        kv_cache_compression_config=compression,
        **llm_fields,
    )
    engine = _model_engine(fam, chunked_prefill)
    max_seq_len = int(fam.shape["max_seq_len"])

    creators = []

    def construct(
        estimating_kv_cache=False, kv_cache_config_override=None, remote_donor=None, **handed
    ):
        # The model's shape; everything the start-up hands over is passed on to the class, with the creator's one
        # decision about the cache levels (what its own _create_kv_cache_manager passes as cache_levels=).
        assert not estimating_kv_cache
        options = dict(fam.shape, tokens_per_block=fam.block, max_batch_size=max_batch_size)
        options.update(mapping=Mapping(), enable_stats=True)
        handed.setdefault("cache_levels", getattr(creators[0], "_cache_levels_choice", None))
        return fam.cls(
            kv_cache_config=kv_cache_config_override or llm_args.kv_cache_config,
            **options,
            **handed,
        )

    with patch.object(
        KvCacheCreator, "_get_model_kv_cache_manager_cls", lambda self, *args, **kwargs: fam.cls
    ):
        creator = KvCacheCreator(
            model_engine=engine,
            mapping=Mapping(),
            net_max_seq_len=max_seq_len,
            kv_connector_manager=None,
            max_num_tokens=8192,
            max_beam_width=1,
            tokens_per_block=fam.block,
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            kv_cache_config=llm_args.kv_cache_config,
            llm_args=llm_args,
            speculative_config=None,
            sparse_attention_config=fam.sparse_attention_config,
            profiling_stage_data=None,
            is_disagg=False,
        )
        creators.append(creator)
        creator._create_kv_cache_manager = construct
        resources = {}
        creator.build_managers(resources)
    manager = resources[ResourceManagerType.KV_CACHE_MANAGER]
    # create_py_executor_instance: the compression manager is bound to the KV cache manager, which runs last among
    # the resource managers except the compression manager, which runs after it.
    compression_manager = resources.get(ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER)
    resource_manager = ResourceManager({k: v for k, v in resources.items() if v is not None})
    try:
        if compression_manager is not None:
            compression_manager.bind_kv_cache_managers(manager, None)
        resource_manager.resource_managers.move_to_end(
            ResourceManagerType.KV_CACHE_MANAGER, last=True
        )
        if compression_manager is not None:
            resource_manager.resource_managers.move_to_end(
                ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER, last=True
            )
    except BaseException:
        manager.shutdown()
        raise
    return Built(fam, manager, resource_manager)


@contextlib.contextmanager
def built(
    family: str, kv_cache_config: Optional[KvCacheConfig] = None, compression=None, **options
):
    """``build`` as a context manager that shuts the managers down."""
    result = build(family, kv_cache_config, compression, **options)
    try:
        yield result
    finally:
        result.close()


# ---- one executor pass -------------------------------------------------------------------------------------------


def request(request_id: int, tokens, max_new_tokens: int = 8) -> LlmRequest:
    return LlmRequest(
        request_id=request_id,
        max_new_tokens=max_new_tokens,
        input_tokens=list(tokens),
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )


def prompt(family: str, blocks: int, seed: int = 1000, extra: int = 0) -> list:
    """Token ids of a prompt of ``blocks`` whole blocks (+ ``extra`` tokens)."""
    return [seed + token for token in range(blocks * FAMILIES[family].block + extra)]


def context_batch(requests) -> ScheduledRequests:
    batch = ScheduledRequests()
    for one in requests:
        batch.append_context_request(one)
    return batch


def prefill(
    b: Built, one: LlmRequest, write: Optional[Callable[[LlmRequest], None]] = None
) -> None:
    """One executor pass that prefills the whole prompt of ``one`` and samples its first token: the scheduler's
    allocation, ``prepare_resources``, the forward (``write`` puts the bytes the model would write), the context
    update of the KV cache manager, the first token, ``update_resources``."""
    manager = b.manager
    assert manager.prepare_context(one)
    one.context_chunk_size = one.prompt_len - one.context_current_position
    assert manager.resize_context(one, one.context_chunk_size)
    batch = context_batch([one])
    b.resource_manager.prepare_resources(batch)
    torch.cuda.synchronize()
    if write is not None:
        write(one)
        torch.cuda.synchronize()
    one.move_to_next_context_chunk()
    manager.update_context_resources(batch)
    one.state = LlmRequestState.GENERATION_IN_PROGRESS
    one.add_new_token(7, 0)
    one.py_decoding_iter = 1
    one.py_num_accepted_draft_tokens = 0
    one.py_rewind_len = 0
    b.resource_manager.update_resources(batch)
    torch.cuda.synchronize()


def prefill_in_chunks(b: Built, one: LlmRequest, chunk: int) -> None:
    """Executor passes that prefill the prompt of ``one`` ``chunk`` tokens at a time (chunked prefill): each pass ends
    with the context update and ``update_resources`` (which moves the blocks that left the window); the last one
    samples the first token, as ``prefill``."""
    manager = b.manager
    while True:
        assert manager.prepare_context(one)
        one.context_chunk_size = min(chunk, one.prompt_len - one.context_current_position)
        assert manager.resize_context(one, one.context_chunk_size)
        batch = context_batch([one])
        b.resource_manager.prepare_resources(batch)
        torch.cuda.synchronize()
        last = one.is_last_context_chunk
        one.move_to_next_context_chunk()
        manager.update_context_resources(batch)
        if last:
            break
        b.resource_manager.update_resources(batch)
        torch.cuda.synchronize()
    one.state = LlmRequestState.GENERATION_IN_PROGRESS
    one.add_new_token(7, 0)
    one.py_decoding_iter = 1
    one.py_num_accepted_draft_tokens = 0
    one.py_rewind_len = 0
    b.resource_manager.update_resources(batch)
    torch.cuda.synchronize()


def finish(b: Built, one: LlmRequest) -> None:
    """The request ends: ``_handle_responses`` frees its resources."""
    one.finish_by(FinishReason.LENGTH, 0)
    b.resource_manager.free_resources(one)
    torch.cuda.synchronize()


# ---- what a test reads of a built manager (public) -----------------------------------------------------------------


def levels(manager) -> tuple:
    """The built cache levels as names, read off the native manager: ``("gpu.hi", "gpu.lo", "host.lo", ...)``."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.plan import native_levels

    native, names = manager.impl, []
    cfg_levels = native_levels(native)
    for index, tier in enumerate(native.cache_tier_list):
        hardware = str(getattr(tier, "name", tier)).rsplit(".", 1)[-1].lower().split("_")[0]
        low = bool(cfg_levels) and getattr(cfg_levels[index], "codec_index", None) is not None
        names.append(f"{hardware}.{'lo' if low else 'hi'}")
    return tuple(names)


def level_bytes(manager, level: int) -> int:
    """The quota of one cache level in bytes (the native manager's own number)."""
    return int(manager.impl.get_quota(CacheLevel(level)))


def lo_share(manager, hi: int, lo: int) -> float:
    """The share of a hardware's bytes the low-precision level got."""
    return level_bytes(manager, lo) / (level_bytes(manager, hi) + level_bytes(manager, lo))


def read_group(manager) -> int:
    """The first layer group read in place in the low GPU level."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.plan import read_in_place_layer_groups

    groups = read_in_place_layer_groups(manager.impl)
    return min(groups)


def block_levels(manager, request_id: int, group: Optional[int] = None) -> list:
    """The cache level of every block of a request in one layer group (-1: no page)."""
    group = read_group(manager) if group is None else group
    info = manager.kv_cache_map[request_id].get_page_info(group)
    return [int(level) for level in info["level"]]


def moved(manager) -> dict:
    """``{(src, dst, cause): pages}`` of the native counters, over the layer groups."""
    result = {}
    for src, dst, _, cause, pages in _introspection.get_level_counters(manager.impl)["moved"]:
        key = (int(src), int(dst), str(cause))
        result[key] = result.get(key, 0) + int(pages)
    return result


def device_bytes(address: int, nbytes: int) -> torch.Tensor:
    """``[nbytes]`` uint8 over device memory a native pool owns."""
    return convert_to_torch_tensor(TensorWrapper(int(address), torch.uint8, [int(nbytes)]))


def random_fp8(shape, generator: torch.Generator) -> torch.Tensor:
    """Random FP8 bytes without the two NaN codes (0x7F, 0xFF)."""
    magnitude = torch.randint(0, 0x7F, shape, generator=generator, dtype=torch.uint8)
    sign = torch.randint(0, 2, shape, generator=generator, dtype=torch.uint8) << 7
    return (magnitude | sign).cuda()


# ---- the extension point: a level method of a future algorithm -------------------------------------------------------


def level_method_bases() -> tuple:
    """``(method base class, config base class)`` a level method of a future algorithm derives from: main's
    ``KVCacheCompressionManager``, answering its hooks ``level_transition_cells`` and ``level_shares``."""
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheCompressionManager
    from tensorrt_llm.llmapi.llm_args import KvCacheCompressionConfig

    return KVCacheCompressionManager, KvCacheCompressionConfig


#: The format each family reads in gpu.lo.
GPU_LO_FORMAT = {"dsa": "fp8rope", "dsv4": "dsv4_records", "dense": "nvfp4_rows"}


def build_with_method(
    family: str, method, kv_cache_config: Optional[KvCacheConfig] = None
) -> Built:
    """A family's manager built with a level method object of a future algorithm, which the executor drives: the
    executor's choice names the method's algorithm, and the method's levels are written by the family's own format."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.plan import GPU_LO, LevelChoice

    fam = FAMILIES[family]
    kv_cache_config = kv_cache_config if kv_cache_config is not None else kv_config(family)
    if getattr(method, "codec_provider", None) is None:
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.plan import create_codec_provider
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.records import (
            CacheLevelsRecordCodecProvider,
        )

        method.codec_provider = (
            create_codec_provider(fam.cls, "nvfp4_rows", None, kv_cache_config)
            if family == "dense"
            else CacheLevelsRecordCodecProvider()
        )
    cells = dict(getattr(method, "level_transition_cells", None) or {})
    choice = LevelChoice(
        feature=str(getattr(method.config, "algorithm", type(method).__name__)),
        gpu_lo=any(GPU_LO in pair for pair in cells),
        low_format=GPU_LO_FORMAT[family],
        configuration=f"kv_cache_compression_config.algorithm={getattr(method.config, 'algorithm', None)!r}",
    )
    options = dict(
        fam.shape,
        tokens_per_block=fam.block,
        max_batch_size=2,
        mapping=Mapping(),
        enable_stats=True,
    )
    manager = fam.cls(
        kv_cache_config=kv_cache_config,
        cold_page_codec_provider=method,
        cache_levels=choice,
        **options,
    )
    try:
        method.bind_kv_cache_managers(manager)
    except BaseException:
        manager.shutdown()
        raise
    resource_manager = ResourceManager(
        {
            ResourceManagerType.KV_CACHE_MANAGER: manager,
            ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER: method,
        }
    )
    return Built(fam, manager, resource_manager)
