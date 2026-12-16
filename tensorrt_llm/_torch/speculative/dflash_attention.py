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

"""Optional attention dependencies used by DFlash's private context cache."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Optional

import torch

from tensorrt_llm._torch.cute_dsl_utils import load_flash_attn_cute_forward
from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE
from tensorrt_llm._utils import get_sm_version, is_sm_100f
from tensorrt_llm.bindings.internal import thop

# Full non-causal blocks fold their query positions into the decode heads;
# they use the generation kernel's shape constraints.
DFLASH_FOLDED_DECODE_LOWERING = "non-causal folded decode"
# Matching Q/KV dtypes and q_len=1 select a Q tile up to 128 in TRTLLM-Gen.
# Keep each folded launch in that range; larger model blocks are split.
# This is a selected launch range, not a native or model block-size limit.
DFLASH_FOLDED_DECODE_MAX_RATIO_PER_LAUNCH = 128

# Shapes supported by the TRTLLM-Gen kernels used by DFlash.
_TRTLLM_GEN_INPUT_DTYPES = frozenset({torch.float16, torch.bfloat16, torch.float8_e4m3fn})
_TRTLLM_GEN_MAX_HEADS_RATIO = 32
_TRTLLM_GEN_TOKENS_PER_BLOCK = frozenset({16, 32, 64})


@dataclass(frozen=True)
class DFlashTrtllmGenOps:
    """TRTLLM-Gen operations loaded only when DFlash selects that backend."""

    append_paged_kv_cache: Callable[..., None]
    batch_context_with_kv_cache: Callable[..., None]
    batch_decode_with_kv_cache: Callable[..., None]
    get_multi_ctas_kv_counter_size: Callable[..., int]
    get_workspace_size: Callable[..., int]


@lru_cache(maxsize=1)
def get_dflash_flash_attention() -> Callable[..., torch.Tensor]:
    """Load the contiguous-cache DFlash attention implementation."""
    try:
        from flash_attn import flash_attn_with_kvcache
    except ImportError as error:
        raise RuntimeError("DFlash VANILLA attention requires the flash-attn package.") from error
    return flash_attn_with_kvcache


def dflash_kv_for_pool(x: torch.Tensor, pool_dtype: torch.dtype) -> torch.Tensor:
    """`x` (K or V in the drafter's activation dtype) as a draft KV pool of `pool_dtype` stores it.

    The same tensor when the dtypes match. For an FP8 E4M3 pool, the values at unit scale (the scale the trtllm-gen
    decode is given), saturated to the format's finite range instead of cast to NaN.
    """
    if x.dtype == pool_dtype:
        return x
    if pool_dtype == torch.float8_e4m3fn:
        fp8_max = torch.finfo(torch.float8_e4m3fn).max
        return x.clamp(min=-fp8_max, max=fp8_max).to(pool_dtype)
    return x.to(pool_dtype)


@lru_cache(maxsize=1)
def get_dflash_paged_append() -> Callable[..., None]:
    """Load flashinfer's paged K/V append, shared by the paged backends.

    Deliberately separate from :func:`get_dflash_trtllm_gen_ops`: the append is
    a plain scatter into an HND page pool and works wherever flashinfer does,
    while the TRTLLM-Gen FMHA kernels additionally require SM100/SM103.
    """
    if not IS_FLASHINFER_AVAILABLE:
        raise RuntimeError(
            "DFlash paged context cache requires flashinfer, which is not installed."
        )
    import flashinfer

    return flashinfer.page.append_paged_kv_cache


@lru_cache(maxsize=1)
def get_dflash_fa4_fwd() -> Callable[..., tuple]:
    """Load the FlashAttention-4 (CuTe DSL) forward."""
    try:
        return load_flash_attn_cute_forward()
    except (ImportError, OSError, AttributeError) as error:
        raise RuntimeError(
            "DFlash FA4 attention requires a flash-attn build with the CuTe DSL "
            "interface (flash_attn.cute)."
        ) from error


def validate_dflash_fa4_runtime(
    *,
    dtype: torch.dtype,
    head_dim: int,
) -> None:
    """Fail before cache allocation when DFlash's shape is unsupported by FA4."""
    get_dflash_fa4_fwd()
    get_dflash_paged_append()

    if dtype not in (torch.float16, torch.bfloat16):
        raise RuntimeError(f"DFlash FA4 attention does not support activation dtype {dtype}.")

    # FA4 builds kernels for other archs too, but this backend has
    # only been validated on SM90 (H100); SM120 and friends keep VANILLA.
    sm = get_sm_version()
    if sm != 90:
        raise RuntimeError(
            f"DFlash FA4 attention backend is supported on SM90 only, got SM{sm}. "
            "Use attention_backend='VANILLA'."
        )
    # Mirrors flash_attn.cute.interface._validate_head_dims for SM90.
    if not (8 <= head_dim <= 256) or head_dim % 8 != 0:
        raise RuntimeError(f"DFlash FA4 attention does not support head_dim={head_dim} on SM90.")


def dflash_trtllm_gen_unavailability_reason() -> Optional[str]:
    """Return why the DFlash TRTLLM backend cannot be initialized, or None.

    Public because ``attention_backend="AUTO"`` resolves through it: a
    drafter that prefers TRTLLM has to know whether to fall back before it
    commits, and ``get_dflash_trtllm_gen_ops`` only reports by raising.
    """
    if not IS_FLASHINFER_AVAILABLE:
        return "flashinfer is not installed"

    required_ops = (
        "get_trtllm_gen_context_workspace_layout",
        "get_trtllm_gen_generation_workspace_layout",
        "trtllm_gen_is_supported",
    )
    missing_ops = [op for op in required_ops if not hasattr(thop, op)]
    if missing_ops:
        return "missing fused nanobind ops: " + ", ".join(missing_ops)

    sm = get_sm_version()
    if not is_sm_100f(sm):
        return f"requires SM100 or SM103, got SM{sm}"

    return None


def _native_batch_context_with_kv_cache(
    *,
    query: torch.Tensor,
    kv_cache: object,
    workspace_buffer: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_q_len: int,
    max_kv_len: int,
    bmm1_scale: float,
    bmm2_scale: float = 1.0,
    batch_size: int,
    window_left: int = -1,
    out: Optional[torch.Tensor] = None,
    uses_shared_paged_kv_idx: bool = True,
    causal: bool = True,
    multi_ctas_kv_counter_buffer: Optional[torch.Tensor] = None,
    **_unused: object,
) -> torch.Tensor:
    from ..attention.backends.fmha.trtllm_gen_prepared_decode import trtllm_gen_gqa_decode

    if causal:
        result = trtllm_gen_gqa_decode(
            query=query,
            kv_cache=kv_cache,  # type: ignore[arg-type]
            workspace_buffer=workspace_buffer,
            block_tables=block_tables,
            seq_lens=seq_lens,
            max_seq_len=max_kv_len,
            bmm1_scale=bmm1_scale,
            bmm2_scale=bmm2_scale,
            window_left=window_left,
            out=out,
            q_len_per_req=max_q_len,
            multi_ctas_kv_counter_buffer=multi_ctas_kv_counter_buffer,
            uses_shared_paged_kv_idx=uses_shared_paged_kv_idx,
        )
        assert isinstance(result, torch.Tensor)
        return result

    if window_left >= 0:
        raise ValueError(
            "Non-causal folded DFlash attention does not support sliding windows "
            f"(got window_left={window_left})."
        )
    num_heads, head_dim = int(query.shape[1]), int(query.shape[2])
    k_pool = kv_cache[0] if isinstance(kv_cache, tuple) else kv_cache[:, 0]  # type: ignore[index]
    num_kv_heads = int(k_pool.shape[1])
    group = num_heads // num_kv_heads
    chunk_size = get_dflash_folded_decode_chunk_size(max_q_len, num_heads, num_kv_heads)
    if out is None:
        out = torch.empty_like(query)
    grouped_q = query.reshape(batch_size, max_q_len, num_kv_heads, group, head_dim)
    grouped_out = out.view(batch_size, max_q_len, num_kv_heads, group, head_dim)
    for start in range(0, max_q_len, chunk_size):
        end = min(start + chunk_size, max_q_len)
        rows = end - start
        q_folded = (
            grouped_q[:, start:end]
            .permute(0, 2, 1, 3, 4)
            .reshape(batch_size, num_kv_heads * rows * group, head_dim)
            .contiguous()
        )
        out_folded = q_folded.new_empty(q_folded.shape, dtype=out.dtype)
        trtllm_gen_gqa_decode(
            query=q_folded,
            kv_cache=kv_cache,  # type: ignore[arg-type]
            workspace_buffer=workspace_buffer,
            block_tables=block_tables,
            seq_lens=seq_lens,
            max_seq_len=max_kv_len,
            bmm1_scale=bmm1_scale,
            bmm2_scale=bmm2_scale,
            window_left=window_left,
            out=out_folded,
            q_len_per_req=1,
            multi_ctas_kv_counter_buffer=multi_ctas_kv_counter_buffer,
            uses_shared_paged_kv_idx=uses_shared_paged_kv_idx,
        )
        grouped_out[:, start:end].copy_(
            out_folded.view(batch_size, num_kv_heads, rows, group, head_dim).permute(0, 2, 1, 3, 4)
        )
    return out


@lru_cache(maxsize=1)
def get_dflash_trtllm_gen_ops() -> DFlashTrtllmGenOps:
    """Load TRTLLM-Gen operations after validating common prerequisites."""
    unavailable_reason = dflash_trtllm_gen_unavailability_reason()
    if unavailable_reason is not None:
        raise RuntimeError(f"DFlash TRTLLM attention backend is unavailable: {unavailable_reason}.")

    import flashinfer

    from ..attention.backends.fmha.trtllm_gen_prepared_decode import (
        trtllm_gen_batch_decode_with_kv_cache,
    )
    from ..attention.backends.fmha.utils import (
        get_multi_ctas_kv_counter_size,
        get_trtllm_gen_workspace_size,
    )

    return DFlashTrtllmGenOps(
        append_paged_kv_cache=flashinfer.page.append_paged_kv_cache,
        batch_context_with_kv_cache=_native_batch_context_with_kv_cache,
        batch_decode_with_kv_cache=trtllm_gen_batch_decode_with_kv_cache,
        get_multi_ctas_kv_counter_size=get_multi_ctas_kv_counter_size,
        get_workspace_size=get_trtllm_gen_workspace_size,
    )


# trtllm-gen's dynamic page-size kernels start here (kDynamicNumTokensPerPageThreshold).
_TRTLLM_GEN_DYNAMIC_PAGE_MIN_TOKENS = 128


def dflash_trtllm_supports_page_size(
    tokens_per_block: int, *, has_context_attention: bool, has_folded_decode: bool = False
) -> bool:
    """Whether the DFlash TRTLLM ops serve ``tokens_per_block``-token context pages.

    On power-of-two pages from 128 tokens, the trtllm-gen kernels generated for the page size
    cover the decode of causal and windowed non-causal layers. The context kernel is not
    covered, and the folded decode of full non-causal layers is not validated on those pages,
    so either keeps the fixed page sizes.
    """
    if tokens_per_block in _TRTLLM_GEN_TOKENS_PER_BLOCK:
        return True
    if has_context_attention or has_folded_decode:
        return False
    is_power_of_two = tokens_per_block > 0 and (tokens_per_block & (tokens_per_block - 1)) == 0
    return is_power_of_two and tokens_per_block >= _TRTLLM_GEN_DYNAMIC_PAGE_MIN_TOKENS


def get_dflash_folded_decode_chunk_size(block_size: int, num_heads: int, num_kv_heads: int) -> int:
    """Plan query chunks for matching-dtype, one-query GQA decode launches.

    Ratios through 128 fit the selected native Q tile, so a block in that range
    stays in one launch. Larger blocks are split without changing their mask;
    every chunk still attends the complete context and draft block.
    """
    if block_size <= 0:
        raise RuntimeError(
            f"DFlash folded decode requires a positive block size; got {block_size}."
        )
    if num_heads <= 0 or num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
        raise RuntimeError(
            "DFlash folded decode requires positive head counts with "
            f"num_heads divisible by num_kv_heads; got {num_heads} and {num_kv_heads}."
        )
    group = num_heads // num_kv_heads
    max_ratio = _TRTLLM_GEN_MAX_HEADS_RATIO
    if group > max_ratio:
        raise RuntimeError(
            f"DFlash folded decode's base Q/KV head ratio {group} exceeds "
            f"the validated generation ratio {max_ratio}."
        )
    return min(block_size, DFLASH_FOLDED_DECODE_MAX_RATIO_PER_LAUNCH // group)


def validate_dflash_trtllm_gen_runtime(
    *,
    dtype: torch.dtype,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    tokens_per_block: int,
    folded_block_size: Optional[int] = None,
) -> None:
    """Fail before cache allocation when DFlash's kernel shape is unsupported."""
    get_dflash_trtllm_gen_ops()
    if dtype not in _TRTLLM_GEN_INPUT_DTYPES:
        raise RuntimeError(f"DFlash TRTLLM attention does not support activation dtype {dtype}.")
    if num_heads <= 0 or num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
        raise RuntimeError(
            "DFlash TRTLLM attention requires positive head counts with "
            f"num_heads divisible by num_kv_heads; got {num_heads} and "
            f"{num_kv_heads}."
        )
    heads_ratio = num_heads // num_kv_heads
    if heads_ratio > _TRTLLM_GEN_MAX_HEADS_RATIO:
        raise RuntimeError(
            "DFlash TRTLLM attention does not support a Q/KV head ratio of "
            f"{heads_ratio}; maximum is "
            f"{_TRTLLM_GEN_MAX_HEADS_RATIO}."
        )
    if folded_block_size is not None:
        get_dflash_folded_decode_chunk_size(folded_block_size, num_heads, num_kv_heads)
    # Every mask the drafter reports lowers to decode.
    if not dflash_trtllm_supports_page_size(
        tokens_per_block,
        has_context_attention=False,
        has_folded_decode=folded_block_size is not None,
    ):
        supported = sorted(_TRTLLM_GEN_TOKENS_PER_BLOCK)
        raise RuntimeError(
            "DFlash TRTLLM attention does not support context-cache page size "
            f"{tokens_per_block}; supported sizes are {supported}, plus powers of two "
            f">= {_TRTLLM_GEN_DYNAMIC_PAGE_MIN_TOKENS} when every draft layer is causal "
            "or windowed."
        )
