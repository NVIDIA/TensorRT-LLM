# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix, DeepSeek-V4 prefill: the sparse MLA FMHA must not read past the FP8 scratch of the selected rows.

With a low GPU level the DeepSeek-V4 read path gathers every selected compressed row of a prefill step into an FP8
scratch (``Dsv4LevelMixBatch._gather_context_rows``) and hands it to the sparse MLA FMHA as its aux KV pool. That
kernel reads more rows than its indices name. Whether the rows behind the scratch are mapped is an accident of the
allocator, so a scratch that is too short is a CUDA illegal memory access only once in many runs (real-model run
``ek-n-dsv4-p4-lrs-h0``: DeepSeek-V4-Flash, two prompts in one prefill step, the scratch of a ratio-128 layer at
the end of an allocator segment).

The test takes that accident away: the scratch the product asks for, with exactly the rows the product gives it,
is placed so that its LAST BYTE is the last mapped byte of a device mapping (the address range behind it is
reserved and never mapped). A read of one byte past the scratch then always faults. The forward (a real
``DeepseekV4CacheManager`` with a low GPU level, its metadata, the real attention backend and FMHA kernel) runs in
a child process, because a fault ends the CUDA context.
"""

import os
import subprocess
import sys

import pytest
import torch

from tensorrt_llm._utils import get_sm_version

CHILD = r'''
import ctypes, os, sys
import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionInputType, MLAParams, PositionalEmbeddingParams, RopeParams,
)
from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import (
    DeepseekV4CacheManager, DeepseekV4TrtllmAttention, DeepseekV4TrtllmAttentionMetadata,
)
from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import level_mix as lm
from tensorrt_llm._torch.attention.backends.sparse.params import SparseBackendForwardArgs
from tensorrt_llm._torch.kv_cache_compression import level_mix_record_codec as codec
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_read as lmr
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm.bindings import DataType, SamplingConfig
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.functional import PositionEmbeddingType
from tensorrt_llm.llmapi.llm_args import DeepSeekV4SparseAttentionConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization import QuantAlgo

context_lengths = [int(value) for value in sys.argv[1].split(",")]
layer_idx = int(sys.argv[2])
guard = sys.argv[3] == "guard"
TOKENS, ROW, RATIOS, MAX_SEQ_LEN = 128, 512, [1, 4, 128], 8192
device = torch.device("cuda")
torch.manual_seed(7)

# ---- the CUDA virtual memory calls the guard needs (libcuda) ---------------------------------------------------
class _CuMemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CuMemAllocFlags(ctypes.Structure):
    _fields_ = [
        ("compressionType", ctypes.c_ubyte),
        ("gpuDirectRDMACapable", ctypes.c_ubyte),
        ("usage", ctypes.c_ushort),
        ("reserved", ctypes.c_ubyte * 4),
    ]


class _CuMemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _CuMemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", _CuMemAllocFlags),
    ]


class _CuMemAccessDesc(ctypes.Structure):
    _fields_ = [("location", _CuMemLocation), ("flags", ctypes.c_int)]


_CU_MEM_ALLOCATION_TYPE_PINNED = 1
_CU_MEM_LOCATION_TYPE_DEVICE = 1
_CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
_cuda_driver = None


def _driver():
    """libcuda with the argument types of the virtual memory calls (64-bit addresses and sizes)."""
    global _cuda_driver
    if _cuda_driver is None:
        lib = ctypes.CDLL("libcuda.so.1")
        u64, size_t, ptr = ctypes.c_ulonglong, ctypes.c_size_t, ctypes.POINTER
        lib.cuMemGetAllocationGranularity.argtypes = [ptr(size_t), ptr(_CuMemAllocationProp), ctypes.c_int]
        lib.cuMemAddressReserve.argtypes = [ptr(u64), size_t, size_t, u64, u64]
        lib.cuMemCreate.argtypes = [ptr(u64), size_t, ptr(_CuMemAllocationProp), u64]
        lib.cuMemMap.argtypes = [u64, size_t, size_t, u64, u64]
        lib.cuMemSetAccess.argtypes = [u64, size_t, ptr(_CuMemAccessDesc), size_t]
        lib.cuMemUnmap.argtypes = [u64, size_t]
        lib.cuMemRelease.argtypes = [u64]
        lib.cuMemAddressFree.argtypes = [u64, size_t]
        lib.cuMemAlloc_v2.argtypes = [ptr(u64), size_t]
        lib.cuMemFree_v2.argtypes = [u64]
        for name in (
            "cuMemAlloc_v2",
            "cuMemFree_v2",
            "cuMemGetAllocationGranularity",
            "cuMemAddressReserve",
            "cuMemCreate",
            "cuMemMap",
            "cuMemSetAccess",
            "cuMemUnmap",
            "cuMemRelease",
            "cuMemAddressFree",
        ):
            getattr(lib, name).restype = ctypes.c_int
        _cuda_driver = lib
    return _cuda_driver


# ---- the scratch at the end of a mapping -----------------------------------------------------------------------
_guard = []


def guarded(num_rows, device):
    """The product's scratch (its own number of rows), moved to the end of a device mapping."""
    product = product_alloc(num_rows, device)
    nbytes = product.numel() * product.element_size()
    if not _guard:
        torch.cuda.current_stream().synchronize()
        lib = _driver()
        prop = _CuMemAllocationProp()
        prop.type = _CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = _CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = torch.cuda.current_device()
        grain = ctypes.c_size_t(0)
        assert lib.cuMemGetAllocationGranularity(ctypes.byref(grain), ctypes.byref(prop), 0) == 0
        size = -(-(64 << 20) // grain.value) * grain.value
        address, handle = ctypes.c_ulonglong(0), ctypes.c_ulonglong(0)
        assert lib.cuMemAddressReserve(ctypes.byref(address), 2 * size, grain.value, 0, 0) == 0
        assert lib.cuMemCreate(ctypes.byref(handle), size, ctypes.byref(prop), 0) == 0
        assert lib.cuMemMap(address.value, size, 0, handle.value, 0) == 0
        access = _CuMemAccessDesc()
        access.location.type = _CU_MEM_LOCATION_TYPE_DEVICE
        access.location.id = torch.cuda.current_device()
        access.flags = _CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        assert lib.cuMemSetAccess(address.value, size, ctypes.byref(access), 1) == 0
        _guard.append((int(address.value), size))
    base, size = _guard[0]
    assert nbytes <= size
    moved = lmr.span_view(base + size - nbytes, nbytes).view(product.dtype).view(product.shape)
    moved.copy_(product)
    print(f"SCRATCH rows {tuple(product.shape)[0]} for {num_rows} numbered rows", flush=True)
    return moved


product_alloc = lm._alloc_scratch
if guard:
    lm._alloc_scratch = guarded

# ---- a real manager with a low GPU level -----------------------------------------------------------------------
sparse_config = DeepSeekV4SparseAttentionConfig(
    index_n_heads=64, index_head_dim=128, window_size=TOKENS, compress_ratios=RATIOS, index_topk=512,
    skip_indexer_for_short_seqs=False,
)
batch_size = len(context_lengths)
level_mix = {
    "mode": "first_last_n",
    "gpu_lo_fraction": 0.5,
    "policy": {"name": "first_last_n", "first_n": TOKENS, "last_n": TOKENS},
}
manager = DeepseekV4CacheManager(
    kv_cache_config=KvCacheConfig(
        max_tokens=4 * MAX_SEQ_LEN * batch_size, host_cache_size=0, level_mix=level_mix,
        enable_block_reuse=True, event_buffer_max_size=0,
    ),
    kv_cache_type=CacheType.SELFKONLY,
    num_layers=len(RATIOS),
    num_kv_heads=1,
    head_dim=ROW,
    tokens_per_block=TOKENS,
    max_seq_len=MAX_SEQ_LEN,
    max_batch_size=batch_size,
    max_input_len=MAX_SEQ_LEN,
    mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
    dtype=DataType.FP8,
    compressor_dtype=DataType.FLOAT,
    vocab_size=129280,
    max_num_tokens=sum(context_lengths) + batch_size,
    sparse_attn_config=sparse_config,
    cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
)
assert manager._level_mix_mover is not None and isinstance(manager.level_mix_reader, lm.Dsv4LevelMixRead)
requests = [
    LlmRequest(request_id=index, max_new_tokens=4, input_tokens=list(range(length)),
               sampling_config=SamplingConfig(), is_streaming=False)
    for index, length in enumerate(context_lengths)
]
for request in requests:
    assert manager.prepare_context(request)
    assert manager.resize_context(request, request.context_chunk_size)

# ---- the attention layer (FP8 KV cache, as the model has it) ------------------------------------------------------
from types import SimpleNamespace

rope = SimpleNamespace(
    hidden_size=7168, num_attention_heads=128,
    rope_scaling={"beta_fast": 32, "beta_slow": 1, "factor": 40.0, "mscale": 1.0, "mscale_all_dim": 1.0,
                  "original_max_position_embeddings": 4096, "type": "yarn"},
    max_position_embeddings=163840, rope_theta=10000.0, qk_rope_head_dim=64, model_type="deepseek_v3",
)
pos_embd_params = PositionalEmbeddingParams(
    type=PositionEmbeddingType.yarn, rope=RopeParams.from_config(rope), is_neox=False
)
kv_lora_rank, qk_rope, num_heads = 448, 64, 64
mla_params = MLAParams(
    q_lora_rank=1536, kv_lora_rank=kv_lora_rank, qk_rope_head_dim=qk_rope, qk_nope_head_dim=128, v_head_dim=512,
    rope_append=False, predicted_tokens_per_seq=1, hidden_size=7168,
)
quant_config = QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8)
layer = DeepseekV4TrtllmAttention(
    layer_idx=layer_idx, num_heads=num_heads, head_dim=ROW, num_kv_heads=1, q_scaling=1.0,
    quant_config=quant_config, pos_embd_params=pos_embd_params, mla_params=mla_params,
    sparse_attention_config=sparse_config, skip_create_weights_in_init=True,
)
layer.update_quant_config(quant_config)

metadata = DeepseekV4TrtllmAttentionMetadata(
    seq_lens=torch.tensor(context_lengths, dtype=torch.int),
    request_ids=[request.py_request_id for request in requests],
    max_num_requests=batch_size,
    num_contexts=batch_size,
    prompt_lens=context_lengths,
    max_num_tokens=sum(context_lengths),
    kv_cache_manager=manager,
    kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0] * batch_size),
    mapping=Mapping(world_size=1, tp_size=1, rank=0),
    sparse_attention_config=sparse_config,
)
metadata.prepare()
assert isinstance(metadata.level_mix, lm.Dsv4LevelMixBatch)

total = sum(context_lengths)
dtype = torch.bfloat16
latent_cache = torch.empty([total, kv_lora_rank + qk_rope], dtype=dtype, device=device).uniform_(-1, 1)
q = torch.empty([total, num_heads, kv_lora_rank + qk_rope], dtype=dtype, device=device).uniform_(-1, 1)
q_pe = q[..., kv_lora_rank:].contiguous()
ratio = RATIOS[layer_idx]
topk = None
if ratio == 4:
    # Every compressed row a token may see, in order, as the indexer returns them for a short history.
    rows = []
    for length in context_lengths:
        position = torch.arange(length, device=device)
        visible = ((position + 1) // ratio).clamp(max=512).unsqueeze(1)
        column = torch.arange(512, device=device).unsqueeze(0)
        rows.append(torch.where(column < visible, column, -1))
    topk = torch.cat(rows).to(torch.int32)
print(f"FORWARD layer {layer_idx} ratio {ratio} context lengths {context_lengths} guard {guard}", flush=True)
layer.forward(
    q.view(total, num_heads * ROW).clone(), None, None, metadata,
    attention_input_type=AttentionInputType.context_only, latent_cache=latent_cache, q_pe=q_pe,
    sparse_backend_args=SparseBackendForwardArgs(topk_indices=topk),
)
torch.cuda.synchronize()
print("FORWARD_DONE", flush=True)
os._exit(0)  # the result is the exit code; nothing of the manager needs an orderly shutdown here
'''

needs_blackwell = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103),
    reason="the sparse MLA FMHA of DeepSeek-V4 needs SM100/103",
)


def _prefill(context_lengths, layer, guard=True):
    env = dict(os.environ, CUDA_LAUNCH_BLOCKING="1")
    child = subprocess.run(
        [sys.executable, "-c", CHILD, ",".join(str(length) for length in context_lengths), str(layer),
         "guard" if guard else "plain"],
        capture_output=True, text=True, timeout=900, env=env,
    )
    return child


@needs_blackwell
@pytest.mark.parametrize(
    "context_lengths, layer",
    [
        # One prompt: the scratch the product sizes is enough (as on main's NVFP4 path).
        ([7323], 2),
        # Two prompts in one prefill step (a chunk of the first, the whole second), the batch of the crash: the
        # compressed rows of the second prompt are numbered behind the first one's, and its last query tokens
        # select 57 rows, the last of them the scratch's last numbered row.
        ([768, 7323], 2),
        ([768, 7323], 1),
        # The same number of rows; the second prompt's selection is 55 rows long (one row short of a multiple of
        # four): the scratch was long enough for it.
        ([1024, 7061], 2),
        # Three prompts: the last one's selection is 61 rows long and ends at the last numbered row.
        ([128, 128, 7900], 2),
    ],
    ids=["one-prompt-ratio128", "two-prompts-ratio128", "two-prompts-ratio4", "two-prompts-ratio128-55rows",
         "three-prompts-ratio128"],
)
def test_prefill_fmha_reads_no_row_past_the_scratch(context_lengths, layer):
    child = _prefill(context_lengths, layer)
    tail = (child.stdout[-1500:] + "\n" + child.stderr[-3000:]).strip()
    assert "FORWARD layer" in child.stdout, f"the child did not reach the forward:\n{tail}"
    assert child.returncode == 0 and "FORWARD_DONE" in child.stdout, (
        f"prefill of prompts {context_lengths}, layer {layer}: the FMHA read past the end of the level-mix "
        f"scratch (or the forward failed otherwise):\n{tail}"
    )
