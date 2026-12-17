# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MSA (fmha_sm100) helpers of the family's MiniMax-M3.1 MSA backend: the packaged ``fmha_sm100`` module, paged-cache
views and per-step host tables."""

from __future__ import annotations

import functools
import types
from typing import Optional, Tuple

import numpy as np
import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.paged_cache import (
    write_kv_slots,
)
from tensorrt_llm._utils import is_sm_100f, maybe_pin_memory

# The MSA kernels (MiniMax fmha_sm100) packaged with TensorRT-LLM; see the msa entry of 3rdparty/fetch_content.json.
MSA_MODULE = "fmha_sm100"

# fmha_sm100 ships only head_dim 128 variants and the MiniMax-M3 checkpoint
# selects topk 16. Callers enforce these early so a misconfiguration fails
# with a clear message rather than a cryptic shape error inside the kernel.
MSA_REQUIRED_TOPK = 16
MSA_REQUIRED_HEAD_DIM = 128


def check_decode_span_shape(kernel: str, total_q: int, batch: int, query_len: int) -> None:
    """Reject a q that does not cover exactly the batch it was handed.

    The decode kernels derive the request id as token // query_len, so a longer
    q reads page table rows and lengths past the batch's last one. The caller
    names itself so the error does too, rather than surfacing as an assert
    several frames inside a kernel.
    """
    if total_q != batch * query_len:
        raise ValueError(
            f"{kernel}: total_q ({total_q}) must be batch ({batch}) * "
            f"decode_query_len ({query_len})."
        )


def is_msa_layer(attn) -> bool:
    """Whether this layer's attention is served by the MiniMax-M3 MSA kernels."""
    sparse_params = attn.sparse_params
    return (
        is_sm_100f()
        and sparse_params is not None
        and sparse_params.algorithm == "minimax_m3"
        and getattr(sparse_params, "implementation", None) == "msa"
    )


def install_msa_cutlass_compatibility() -> None:
    """Provide the legacy CuTe DSL names the MSA sources still reference.

    The MSA CuTe kernels annotate with ``cute.core.ThrMma`` / ``cute.core.ThrCopy``, which newer CUTLASS DSL releases
    only expose as ``cute.ThrMma`` / ``cute.ThrCopy``, and call ``cute.make_fragment``, now ``cute.make_rmem_tensor``.
    """
    try:
        import cutlass.cute as cute
    except ImportError:
        return
    for thread_class_name in ("ThrCopy", "ThrMma"):
        if not hasattr(cute.core, thread_class_name):
            setattr(cute.core, thread_class_name, getattr(cute, thread_class_name))
    if not hasattr(cute, "make_fragment"):
        setattr(cute, "make_fragment", cute.make_rmem_tensor)


_install_msa_cutlass_compatibility = install_msa_cutlass_compatibility


@functools.lru_cache(maxsize=1)
def msa_package_available() -> bool:
    """Prepare and report whether the packaged fmha_sm100 module can be imported.

    Cached: each call scans sys.path until fmha_sm100 is first imported, and
    FmhaManager construction checks once per attention layer. Whether the
    package is installed cannot change within a process.
    """
    _install_msa_cutlass_compatibility()
    try:
        import fmha_sm100  # noqa: F401
    except ImportError:
        return False
    return True


# The imported module, kept after its first import: prepare() asks for it every step, and the compatibility install
# and the import lookup are idempotent.
_MSA_MODULE_CACHE: list = []


def require_msa_module() -> types.ModuleType:
    """Import the packaged fmha_sm100 module or raise a clear error.

    The import is deferred to first kernel use so the MSA backend can be
    advertised in the config schema on systems where the kernels cannot load.
    A missing package is a hard error, never a silent fallback to another backend.
    """
    if _MSA_MODULE_CACHE:
        return _MSA_MODULE_CACHE[0]
    _install_msa_cutlass_compatibility()
    try:
        import fmha_sm100
    except ImportError as exc:
        raise RuntimeError(
            "MiniMax-M3 MSA attention requires the fmha_sm100 kernels packaged "
            "with TensorRT-LLM. Reinstall TensorRT-LLM from a complete build."
        ) from exc
    _MSA_MODULE_CACHE.append(fmha_sm100)
    return fmha_sm100


def msa_paged_kv(kv_cache_manager, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return per-layer paged K and V in fmha_sm100 HND layout, zero-copy.

    The cache is stored head-major (see `write_msa_main_kv`), so the "HND"
    buffer view is already the [num_slots, num_kv_heads, page_size, head_dim]
    layout fmha_sm100 expects. The kernel reads the page and head strides at
    runtime and needs only each page's [page_size, head_dim] block to be
    contiguous, which this view satisfies, so no copy is required.
    """
    buffers = kv_cache_manager.get_buffers(layer_idx, kv_layout="HND")
    return buffers[:, 0], buffers[:, 1]


def write_msa_main_kv(
    kv_cache_manager,
    layer_idx: int,
    out_cache_loc: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_live_tokens: int,
) -> None:
    """Write new-token K and V into the paged main cache at out_cache_loc.

    fmha_sm100 reads the paged cache directly, so the new-token K and V must be
    resident before the sparse GQA runs. The write uses the head-major HND view
    so `msa_paged_kv` can return a zero-copy view.
    """
    buffers = kv_cache_manager.get_buffers(layer_idx, kv_layout="HND")
    k_view, v_view = buffers[:, 0], buffers[:, 1]
    num_kv_heads = int(k_view.shape[1])
    head_dim = int(k_view.shape[3])
    num_tokens = int(k.shape[0])
    write_kv_slots(
        k_view,
        out_cache_loc,
        k.reshape(num_tokens, num_kv_heads, head_dim),
        num_live_tokens,
        layout="HND",
    )
    write_kv_slots(
        v_view,
        out_cache_loc,
        v.reshape(num_tokens, num_kv_heads, head_dim),
        num_live_tokens,
        layout="HND",
    )


def write_msa_phase_kv(
    attn,
    k: Optional[torch.Tensor],
    v: Optional[torch.Tensor],
    metadata,
    attention_input_type,
    *,
    token_offset: int,
) -> None:
    """Write one phase's new-token main K/V for one layer.

    The decode kernels and fmha_sm100 read the paged cache directly, so a
    phase's new-token K/V has to be resident before its kernel runs. Each FMHA
    library writes the rows it is about to attend, so a mixed batch's two
    phases cover the step between them and neither repeats the other's write.

    k and v are the phase's token slice, and token_offset its first token on
    the step's token axis, which is what msa_out_cache_loc is indexed by. A
    phase handed no K/V (k and v None) has nothing to write: that is how the
    MiniMax-M3 model layer, which stores the whole step's K/V itself through
    MiniMaxM3MsaSparseAttention.write_layer_caches ahead of its indexer,
    tells both libraries the cache is already resident.
    """
    if attention_input_type != AttentionInputType.mixed:
        raise NotImplementedError(
            "MiniMax-M3 MSA attention requires the mixed attention input type, "
            f"but this call passed {attention_input_type!r}. Its cache slots and "
            "top-k block table are indexed by whole-step token position."
        )
    if k is None or v is None:
        return
    num_tokens = int(k.shape[0])
    if num_tokens == 0:
        return
    write_msa_main_kv(
        metadata.kv_cache_manager,
        attn.layer_idx,
        metadata.msa_out_cache_loc[token_offset : token_offset + num_tokens],
        k,
        v,
        # k and v are this phase's own token slice, so every row owns a slot.
        num_tokens,
    )


def build_kv_page_indices(
    block_ids_cpu: torch.Tensor,
    kv_lens_cpu: torch.Tensor,
    page_size: int,
) -> torch.Tensor:
    """Build the flattened per-request page table fmha_sm100 consumes, on the host.

    Returns int32 global page ids concatenated per request, request b
    contributing the first ceil(kv_len / page_size) entries of its
    block_ids_cpu row. A request with kv_len <= 0 contributes nothing, matching
    the page count the plan derives from the same lengths. Page ids are global
    and non-contiguous in production, so they are not clamped to a per-request
    bound.

    block_ids_cpu is the [batch, max_blocks] host table
    build_paged_kv_slot_mapping obtains from the cache manager. Both use the
    manager's tokens_per_block as the page size, so
    req_to_token[b, p * page_size] // page_size equals block_ids_cpu[b, p] and
    the page table needs no device work. The result is pinned where that helps,
    so the caller stages it with one asynchronous copy.
    """
    # Host arithmetic in numpy (as per_token_valid_blocks): torch's CPU repeat_interleave / cumsum / gather cost
    # ~100 us of dispatch per step for a handful of requests. Same page ids, same order, same int32 result.
    pages = np.maximum((kv_lens_cpu.numpy().astype(np.int64) + (page_size - 1)) // page_size, 0)
    total_pages = int(pages.sum())
    if total_pages == 0:
        return torch.empty(0, dtype=torch.int32)
    batch = int(pages.shape[0])
    row = np.repeat(np.arange(batch, dtype=np.int64), pages)
    starts = np.cumsum(pages) - pages
    col = np.arange(total_pages, dtype=np.int64) - starts[row]
    return maybe_pin_memory(
        torch.from_numpy(np.ascontiguousarray(block_ids_cpu.numpy()[row, col], dtype=np.int32))
    )


def per_token_valid_blocks(
    qo_lens_cpu: torch.Tensor,
    kv_lens_cpu: torch.Tensor,
    qo_offset_cpu: Optional[torch.Tensor],
    *,
    causal: bool,
    block_size: int,
) -> torch.Tensor:
    """Return the per-query number of valid KV blocks, on CPU, as int64.

    Expands per-request lengths and offsets to a per-token vector so block
    selection can honour each query token's own causal extent. Computed in
    NumPy: prepare() runs it every step, and a dozen small torch CPU ops cost
    several times the arithmetic.
    """

    def host(lens: torch.Tensor) -> np.ndarray:
        return lens.cpu().numpy().astype(np.int64, copy=False)

    qo = host(qo_lens_cpu)
    kv = host(kv_lens_cpu)
    total = int(qo.sum())
    if total == 0:
        return torch.zeros(0, dtype=torch.long)
    batch_row = np.repeat(np.arange(qo.shape[0], dtype=np.int64), qo)
    starts = np.cumsum(qo) - qo
    intra = np.arange(total, dtype=np.int64) - starts[batch_row]
    kv_per = kv[batch_row]
    if causal:
        off = host(qo_offset_cpu) if qo_offset_cpu is not None else kv - qo
        eff = np.minimum(off[batch_row] + intra + 1, kv_per)
    else:
        eff = kv_per
    return torch.from_numpy((eff + block_size - 1) // block_size)


def select_blocks_from_maxscore(
    max_score_kv: torch.Tensor,
    *,
    topk: int,
    n_valid_blocks: torch.Tensor,
    init_blocks: int,
    local_blocks: int,
    head_major_output: bool = False,
) -> torch.Tensor:
    """Select per-query top-k blocks from per-KV-head block scores.

    Applies init and local forced blocks and per-query valid-block masking
    on the amax-reduced scores [num_kv_heads, n_blocks, total_q]. Returns
    [total_q, num_kv_heads, topk] int32 ascending block ids with -1 tail
    padding. When ``head_major_output`` is set, the logical result uses a
    head-major backing so ``result.permute(1, 0, 2)`` is contiguous without a
    copy.
    """
    nvb = n_valid_blocks.to(device=max_score_kv.device, dtype=torch.int32).contiguous()
    return torch.ops.trtllm.minimax_m3_select_blocks(
        max_score_kv,
        nvb,
        topk,
        init_blocks,
        local_blocks,
        head_major_output,
    )


__all__ = [
    "MSA_REQUIRED_HEAD_DIM",
    "MSA_REQUIRED_TOPK",
    "build_kv_page_indices",
    "check_decode_span_shape",
    "msa_package_available",
    "msa_paged_kv",
    "per_token_valid_blocks",
    "require_msa_module",
    "select_blocks_from_maxscore",
    "write_msa_main_kv",
    "write_msa_phase_kv",
]
