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

import contextlib
import functools
import math
import os
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import (TYPE_CHECKING, Any, Callable, ClassVar, Dict, FrozenSet,
                    Iterator, List, Optional, Tuple)

import numpy as np
import torch

if TYPE_CHECKING:
    from tensorrt_llm.mapping import Mapping

    from ...host_staging import HostUploader
    from ...model_config import ModelConfig
    from ...speculative.interface import SpecMetadata
    from ...speculative.spec_tree_manager import SpecTreeManager
    from .fmha.gqa_decode import GqaDecodeFmha, GqaDecodeSetup
    from .fmha.interface import Fmha, FmhaPrewarmConfig

from itertools import accumulate

from tensorrt_llm._utils import (get_sm_version, is_sm_100f, is_sm_120f,
                                 maybe_pin_memory, prefer_pinned)
from tensorrt_llm.bindings.internal import thop
from tensorrt_llm.functional import (AttentionMaskType, PositionEmbeddingType,
                                     RotaryScalingType)
from tensorrt_llm.logger import logger
from tensorrt_llm.math_utils import ceil_div
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantMode

from ...distributed import cp_allgather
from ...kimi_k3_cache_policy import get_kimi_k3_fp8_kv_layer_ids, is_kimi_k3
from ...locality_domain.runtime import LocalityDomainRuntime
from ...pyexecutor import device_copy, h2d_cache, step_inputs
from ...pyexecutor.config_utils import is_mla
from ...pyexecutor.device_copy import CopySite
from ...pyexecutor.h2d_cache import copy_h2d_pool_shared
from ...pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from ...utils import (compute_swizzled_sf_shape, get_global_attrs,
                      get_model_extra_attrs, helix_local_len_tensor)
from ..kernels.sage_quant import SageQuantized, sage_quantize
from .fmha.fallback import FallbackFmha
from .fmha.fmha_v2 import FmhaV2Fmha
from .fmha.fp4_mla import Fp4MlaFmha
from .fmha.manager import FmhaManager
from .fmha.registry import is_fmha_lib_enabled, step_planning_fmha_lib_classes
from .fmha.trtllm_gen import TrtllmGenFmha
from .fmha.xqa import XqaFmha
from .fp4_mla import (can_fuse_fp4_mla_q_quant, fp4_mla_cache_layout,
                      has_fp4_mla_cache_layout, load_fp4_mla_chunked_kv_cache,
                      populate_helix_spec_buffers, scatter_fp4_mla_kv_cache)
from .fp4_mla.state import Fp4MlaState
from .interface import (AttentionBackend, AttentionForwardArgs,
                        AttentionInputType, AttentionMask, AttentionMetadata,
                        AttentionRuntimeFeatures, GraphVariant, KVCacheParams,
                        MLAParams, PositionalEmbeddingParams,
                        PredefinedAttentionMask, RopeParams,
                        merge_attention_forward_args)
from .mixed_precision_rows import store_mixed_precision_low_rows
from .sparse.hooks import has_sparse_mla_hooks, prepare_sparse_runtime_params
from .sparse.params import BlockSparseForwardInputs, SparseParams
from .sparse.skip_softmax import SkipSoftmaxParams
from .utils import log_attention_failure_context

_SKIP_CORRECTION_SUPPORTED_SMS = frozenset((100, 103))
_CSA2_HOST_PREP = None

# Set to 0 to run the locality domains one at a time instead of concurrently.
# Each domain still uses its own stream, workspace and metadata, so only the
# overlap is lost -- useful for telling a partitioning bug apart from a race.
_LOCALITY_DOMAIN_TWO_STREAM = os.environ.get(
    "TRTLLM_LOCALITY_DOMAIN_TWO_STREAM_ATTN", "1") == "1"


def _has_fp8_context_mla_fmha(sm_version: int) -> bool:
    """Whether MLA context attention with an FP8 or NVFP4 KV cache runs the op's
    FP8 context MLA FMHA on this SM (``mFP8ContextMLA`` in thop/attentionOp.cpp)."""
    return sm_version == 90 or is_sm_100f(sm_version) or is_sm_120f(sm_version)


def trtllm_supports_swa_scratch_reuse(sm_version: Optional[int] = None) -> bool:
    """Whether TRTLLM attention can run with SWA scratch reuse on this GPU.

    Scratch reuse needs per-layer page tables, which keep BAD_PAGE_INDEX for
    blocks that left the window. The SM90 and SM100-family context kernels
    load paged KV through TMA, which does not fault on those entries. The
    fmha_v2 flash kernels used on other GPUs start the KV loop at a tile
    boundary before the window and dereference every page in that tile.
    """
    sm = get_sm_version() if sm_version is None else sm_version
    return sm == 90 or is_sm_100f(sm)


def _validate_int8_kv_scale_values(orig_quant: torch.Tensor,
                                   quant_orig: torch.Tensor) -> None:
    """Validate positive finite reciprocal float32 scales, including graph replay.

    Both inputs must be scalar tensors on the current CUDA device. Eager calls
    raise ValueError before attention runs. Captured calls record a device-side
    assertion so replay checks the live buffers without host synchronization.
    """
    scales = torch.stack((orig_quant.reshape(()), quant_orig.reshape(())))
    error = "INT8 KV cache requires finite, positive, reciprocal KV scales."
    if not torch.cuda.is_current_stream_capturing():
        scale, inverse = scales.tolist()
        if not (math.isfinite(scale) and math.isfinite(inverse) and scale > 0
                and inverse > 0
                and math.isclose(scale * inverse, 1.0, rel_tol=1e-5)):
            raise ValueError(error)
        return
    valid = (torch.isfinite(scales).all() & (scales > 0).all()
             & ((scales[0] * scales[1] - 1.0).abs() <= 1e-5))
    torch._assert_async(valid, error)


def _resolve_skip_correction_threshold(threshold: float,
                                       sm_version: int,
                                       *,
                                       is_mla: bool = True) -> float:
    if not is_mla:
        return 0.0
    threshold = float(threshold)
    if threshold <= 0.0:
        return 0.0
    if sm_version in _SKIP_CORRECTION_SUPPORTED_SMS:
        return threshold
    logger.warning_once(
        "Skip-correction is supported only on SM100 and SM103; "
        f"disabling it on SM{sm_version}.",
        key="skip_correction_unsupported_sm",
    )
    return 0.0


def _resolve_uses_spcompress(sparse_params: Optional[SparseParams],
                             sm_version: int) -> bool:
    uses_spcompress = bool(
        isinstance(sparse_params, SkipSoftmaxParams)
        and sparse_params.uses_spcompress)
    if not uses_spcompress:
        return False
    if sm_version == 107:
        return True
    logger.warning_once(
        "spcompress is supported only on SM107; "
        f"disabling it on SM{sm_version}.",
        key="uses_spcompress_unsupported_sm",
    )
    return False


class _ContextPlan:
    """Host state of a context-only trtllm-gen call, shared by the layers of one forward.

    TrtllmAttentionMetadata drops it whenever the lengths or the batch can change (prepare(), KV-length and
    spec-dec updates, draft swaps); the bound tensors are also compared by identity. ``sig`` is the
    TrtllmAttention._context_plan_sig of the layer that built it.
    """

    __slots__ = ("kv_lens", "prompt_lens", "kv_lens_cuda", "prompt_lens_cuda",
                 "num_contexts", "num_ctx_tokens", "block_offsets", "workspace",
                 "kv_cache_manager", "pool_pointers", "sig", "fmha_cls",
                 "counter_rows", "total_num_blocks", "max_q_len", "max_kv_len")


@functools.cache
def generate_spec_decoding_position_offsets(max_num_requests: int,
                                            draft_len: int) -> torch.Tensor:
    width = draft_len + 1
    row = torch.arange(width, dtype=torch.int, device='cuda')
    return row.unsqueeze(0).expand(max_num_requests, -1).contiguous()


@functools.cache
def generate_spec_decoding_packed_mask(max_num_requests: int,
                                       draft_len: int) -> torch.Tensor:
    width = draft_len + 1
    num_blocks = math.ceil(width / 32)
    mask = torch.zeros([max_num_requests, width, num_blocks],
                       dtype=torch.int,
                       device='cuda')
    remaining = width
    for blk in range(num_blocks):
        if remaining <= 0:
            break
        n = min(32, remaining)
        vals = (torch.pow(2, torch.arange(n) + 1) - 1).int()
        mask[:, blk * 32:blk * 32 + n, blk] = vals
        remaining -= 32
    return mask


@dataclass(frozen=True, kw_only=True)
class MlaLatentWriteTarget:
    """Where ``mla_rope_generation`` stores each token's new latent row.

    By default the row goes to the token's position in the paged cache. A
    target instead stores it in one row of a flat row array, such as a sparse
    cache arena: pool 0 of ``pool_pointers`` starts at the array, the layer's
    ``pool_mapping`` row selects pool 0, and each request owns a one-token page
    whose block offset in ``block_offsets`` [1, requests, 2, 1] is its row.
    An NVFP4 cache's pointers are [1, 2, 2]: the block scales go to the same row
    of a second array. ``write_slots`` [tokens] is 0 for a token to store and
    -1 for a token to skip, such as CUDA graph padding.
    """

    block_offsets: torch.Tensor
    pool_pointers: torch.Tensor
    pool_mapping: torch.Tensor
    write_slots: torch.Tensor


@dataclass(frozen=True)
class HelixMlaChunkPlan:
    """CP-local read ranges for one global MLA history iteration.

    Tensor fields are CUDA int64 tensors. ``cu_seq_lens`` has shape
    [CP, contexts + 1], ``local_offsets`` has shape [CP, contexts], and
    ``rank_offsets`` has shape [CP + 1]. Host ``rank_sizes`` drives the
    variable-size collective; ``max_local_seq_len`` sizes this rank's read.
    """

    cu_seq_lens: torch.Tensor
    local_offsets: torch.Tensor
    rank_offsets: torch.Tensor
    rank_sizes: list[int]
    max_local_seq_len: int


@dataclass(frozen=True)
class TokenMajorGenView:
    """One attention row per generation query token.

    Only the generation attention ops consume this view. The request-major
    metadata remains unchanged for every other consumer.
    """

    num_rows: int
    sequence_length: torch.Tensor
    host_past_key_value_lengths: torch.Tensor
    host_context_lengths: torch.Tensor
    prompt_lens_cuda: torch.Tensor
    host_request_types: torch.Tensor
    kv_cache_block_offsets: torch.Tensor
    # Static row ceiling, not this step's row count. The attention op caches
    # workspace by max_num_requests, so a per-step value would thrash it.
    max_num_rows: int


@dataclass(kw_only=True)
class TrtllmAttentionMetadata(AttentionMetadata):
    # Eager-only attention scratch; None on CUDA-graph metadata. Kernels read
    # ``effective_workspace``.
    workspace: Optional[torch.Tensor] = None
    cuda_graph_workspace: Optional[torch.Tensor] = None
    workspace_reclaimable: bool = field(default=True, init=False)
    # batch_block_table_key of the target / draft KV cache manager at the last
    # block-offset copy of prepare_steady_decode_step or of a prepare() keyed
    # by key_prepared_block_offsets; prepare() clears them.
    _steady_block_table_keys: tuple = field(default=(None, None),
                                            init=False,
                                            repr=False,
                                            compare=False)
    # Whether the last prepare() copied the full block-offset table width.
    _prepared_full_block_offsets: bool = field(default=False,
                                               init=False,
                                               repr=False,
                                               compare=False)

    # TrtllmAttention needs to know the beam width to access to the cache indirection buffer,
    # when beam search is enabled.
    beam_width: int = 1

    # Set by the runner that owns this metadata: per-step uploads go through it.
    host_uploader: Optional["HostUploader"] = None

    # Plan caches of the FMHA libraries, keyed by library. A planned wrapper owns
    # workspaces that CUDA graphs capture, so it lives exactly as long as this
    # metadata; every layer that runs with this metadata reuses it.
    fmha_plan_caches: Dict[str, Any] = field(default_factory=dict,
                                             init=False,
                                             repr=False)
    # Whether TLLM_FMHA_LIBS enables beam_shared_prefix, read once per metadata so that
    # prepare() does no per-step work for it when the library is off.
    beam_shared_prefix_enabled: bool = field(default=False,
                                             init=False,
                                             repr=False)
    # Per-step device tensors that FMHA libraries derive once and share across
    # the layers of a forward (e.g. page tables); emptied by every prepare().
    fmha_step_caches: Dict[str, dict] = field(default_factory=dict,
                                              init=False,
                                              repr=False)
    # Context-only plan shared by the layers of one forward (TrtllmAttention.cache_context_plan).
    context_plan: Optional[_ContextPlan] = field(init=False,
                                                 default=None,
                                                 repr=False,
                                                 compare=False)

    @property
    def effective_beam_width(self) -> int:
        # Only use this for the fallback kernel's beam_width argument.
        # Cross-attention reads request-scoped encoder K/V that is written once
        # and reused unchanged by every decoder beam. Metadata preparation still
        # uses beam_width to expand cross block-offset rows to decoder-sequence
        # scope, but the fallback kernel should treat the cross K/V cache as
        # non-beam-packed.
        return 1 if self.is_cross else self.beam_width

    # TrtllmAttention needs to know the max sequence length.
    # Implemented as a property to support no cache mode.
    max_seq_len: Optional[int]

    # Storage for internal max_seq_len value
    _max_seq_len_storage: Optional[int] = field(default=None,
                                                init=True,
                                                repr=False)
    _page_size_override: Optional[int] = field(init=False,
                                               default=None,
                                               repr=False)

    # Encoder CUDA graph compatibility: overrides host-side max_context_q_len
    # so FMHA kernel launch params are stable across graph capture/replay even
    # when actual per-batch sequence lengths vary. Only set by
    # EncoderCUDAGraphRunner; None elsewhere.
    max_context_q_len_override: Optional[int] = None
    # Set by EncoderCUDAGraphRunner for padded token-mode graphs, whose replays
    # leave rows no sequence covers.
    zero_fill_attention_output: bool = False

    # Flags to enable spec-dec mode (multi-query mode) in TRTLLM XQA Kernels
    # spec decoding mode can be enabled for non-TRTLLM-gen kernels (pre-Blackwell XQA kernels)
    # is_spec_decoding_enabled specifies if spec-dec mode is supported for the entire runtime.
    is_spec_decoding_enabled: bool = False
    # use_spec_decoding determines if the attention layer should be run in spec-dec mode at the specific step / layer.
    use_spec_decoding: bool = False

    # if spec-dec tree is a tree or a chain (linear tree)
    is_spec_dec_tree: bool = False
    # if spec-dec tree wouldn't be changed at all, the mask won't be computed every step.
    is_spec_dec_dynamic_tree: bool = False
    force_prepare_spec_dec_tree_mask: bool = False

    # parameters required for spec-dec mode
    max_total_draft_tokens: Optional[int] = None
    spec_decoding_position_offsets: Optional[torch.Tensor] = None
    # Current query width of the compact prefix in a 1-D dynamic-tree offsets buffer.
    spec_decoding_query_len: int = 0
    spec_decoding_packed_mask: Optional[torch.Tensor] = None
    spec_decoding_generation_lengths: Optional[torch.Tensor] = None
    spec_decoding_bl_tree_mask_offset: Optional[torch.Tensor] = None
    spec_decoding_bl_tree_mask: Optional[torch.Tensor] = None
    spec_bl_tree_first_sparse_mask_offset_kv: Optional[torch.Tensor] = None

    # TRTLLM-Gen FMHA JIT warmup controls.
    trtllm_gen_jit_warmup: bool = False

    # Flag to enable helix parallelism.
    enable_helix: bool = False

    # Global position ids of tokens for each sequence in the batch. Given
    # each helix rank has only a subset of tokens for a sequence, we compute
    # a global position id for each token here.
    helix_position_offsets: Optional[torch.Tensor] = None
    helix_position_offsets_cpu: Optional[torch.Tensor] = None

    # Generation-relative logical KV totals, including the current query group.
    # Unlike kv_lens_cuda, these lengths are global rather than rank-local.
    helix_global_kv_lens: Optional[torch.Tensor] = None
    helix_global_kv_lens_cpu: Optional[torch.Tensor] = None

    # Whether the current rank is inactive for helix parallelism.
    # In helix parallelism, only the active rank appends KV cache for the query token
    # and attends to the previously cached tokens as well as the query token. Inactive
    # ranks do not append KV cache for the query token and attend to the previously
    # cached tokens only.
    helix_is_inactive_rank: Optional[torch.Tensor] = None
    helix_is_inactive_rank_cpu: Optional[torch.Tensor] = None

    # Int32 slots in each request's rank-local KV cache, one per context
    # token. -1 skips persistence; temporary Q/K still cover every token.
    helix_context_local_slots: Optional[torch.Tensor] = None
    helix_mla_chunk_plans: list[HelixMlaChunkPlan] | None = None

    # Per-token helix state for speculative verify groups (a 1 + draft_len
    # group may straddle a ledger-page boundary onto two CP ranks, so the
    # per-sequence boolean above is insufficient there). See
    # recompute_helix_spec_buffers for the derivation.
    helix_local_slots: Optional[torch.Tensor] = None
    helix_kv_bounds: Optional[torch.Tensor] = None
    helix_owned_new_tokens_cpu: Optional[torch.Tensor] = None
    _helix_spec_tokens_valid: bool = False

    # Block offsets for the target and draft KV caches
    kv_cache_block_offsets: Optional[torch.Tensor] = None
    host_kv_cache_block_offsets: Optional[torch.Tensor] = None
    draft_kv_cache_block_offsets: Optional[torch.Tensor] = None
    # Cold-page window: the high page table (-1 = not held) and the block
    # offsets before the redirect.
    mixed_precision_high_block_table: Optional[Any] = None
    draft_mixed_precision_high_block_table: Optional[Any] = None
    mixed_precision_low_block_offsets: Optional[torch.Tensor] = None
    draft_mixed_precision_low_block_offsets: Optional[torch.Tensor] = None
    # The sparse backends redirect selected rows instead of block offsets.
    mixed_precision_block_offsets_redirect: ClassVar[bool] = True
    # Active block-ID buffers, defaulting to the target cache. Separate draft
    # storage lets CUDA graphs bind stable target and draft addresses.
    block_ids_per_seq: Optional[torch.Tensor] = None
    kv_block_ids_per_seq: Optional[torch.Tensor] = None
    draft_block_ids_per_seq: Optional[torch.Tensor] = None
    draft_kv_block_ids_per_seq: Optional[torch.Tensor] = None
    # Originals of attributes swapped for draft replay, recorded by
    # swap_for_draft; the strict buffer check validates these instead.
    draft_replay_swapped_attrs: Dict[str, Any] = field(default_factory=dict,
                                                       init=False,
                                                       repr=False,
                                                       compare=False)
    # Tensors produced and consumed inside the captured graph; the strict
    # buffer check skips them.
    graph_temporary_attrs: ClassVar[FrozenSet[str]] = frozenset()

    # Batch-shared FP4 state; other attention paths allocate none of it.
    fp4_mla_state: Optional[Fp4MlaState] = field(init=False,
                                                 default=None,
                                                 repr=False,
                                                 compare=False)

    # Pre-computed FlashMLA tile-scheduler metadata and num_splits.
    # Computed once per forward pass in TrtllmAttention.forward() and reused across layers.
    flash_mla_tile_scheduler_metadata: Optional[torch.Tensor] = None
    flash_mla_num_splits: Optional[torch.Tensor] = None
    _flash_mla_metadata_valid: bool = field(default=False,
                                            init=False,
                                            repr=False)

    use_paged_context_fmha: bool = field(init=False, default=False, repr=False)

    # FMHA prologue buffers for the MLA generation path, hoisted out of the per-layer
    # RoPE kernel. `mla_cu_q_rows` counts Q ROWS (cumsum(q_lens) * num_heads); the two
    # cu_kv/ctx buffers count KV lengths and context TOKENS respectively.
    mla_cu_q_rows: Optional[torch.Tensor] = None
    mla_cu_kv_seqlens: Optional[torch.Tensor] = None
    mla_ctx_cu_q_seqlens: Optional[torch.Tensor] = None
    _mla_scheduler_buffers_valid: bool = field(default=False,
                                               init=False,
                                               repr=False)
    _mla_ctx_cu_seqlens_valid: bool = field(default=False,
                                            init=False,
                                            repr=False)
    # CuTe DSL MLA decode plans its per-request split-KV counts once per step
    # (cute_dsl_mla.py); the plan buffer and the key that marks it current.
    _cute_dsl_mla_split_plan: Optional[torch.Tensor] = field(init=False,
                                                             default=None,
                                                             repr=False)
    _cute_dsl_mla_split_plan_key: Optional[tuple] = field(init=False,
                                                          default=None,
                                                          repr=False)

    # `DSAtrtllmAttentionMetadata` overrides this; the dense path keeps 0.
    num_sparse_topk: int = 0

    # Whether ragged verification needs the engine to compile this class's
    # KV-compressor metadata helpers at warmup.
    needs_ragged_compressor_warmup: ClassVar[bool] = False
    # Whether __post_init__(), update_spec_dec_param(), prepare() and
    # on_update_kv_lens() of this class allocate, build and refresh the ragged
    # rows. A subclass that sequences those steps with its own per-step state
    # clears this and calls the builders itself.
    uses_base_ragged_row_hooks: ClassVar[bool] = True
    # Opt-in flag for native C++ host-length preparation in prepare(). Off by
    # default on the shared base class; subclasses such as CSA2TrtllmMetadata
    # enable it once validated.
    _native_host_lengths: ClassVar[bool] = False
    # Query tokens per generation request this step, in batch order. None
    # denotes the uniform runtime stride.
    ragged_verify_lens: Optional[List[int]] = None
    # Allocate the row-major and token-major buffers used only by ragged
    # verification. This is fixed before CUDA-graph metadata is created.
    enable_ragged_verification: bool = False
    # In device-window mode the host windows determine only the captured
    # shape; `apply_device_ragged_layout` installs the true windows before
    # replay.
    device_windows_mode: bool = False
    # Generation rows, and context plus generation rows, of the ragged layout
    # the last prepare() built.
    _ragged_num_rows: int = field(default=0, init=False, repr=False)
    _attn_num_rows: int = field(default=0, init=False, repr=False)
    # Rows per request of the uniform layout `ragged_uniform_rows` last
    # mapped this step's rows to; 0 while the maps are stale.
    _ragged_uniform_rows_width: int = field(default=0, init=False, repr=False)
    # Largest draft-token count per sequence announced through
    # update_spec_dec_param(); sizes the ragged row buffers.
    _draft_alloc_cap: int = field(default=0, init=False, repr=False)

    @property
    def is_ragged_verify(self) -> bool:
        return self.ragged_verify_lens is not None

    def _validate_ragged_verification(self) -> None:
        """Reject layouts whose stable buffers were not enabled at allocation."""
        if (self.ragged_verify_lens is not None
                and not self.enable_ragged_verification):
            raise RuntimeError(
                "ragged verification metadata was installed without enabling "
                "ragged-verification buffers")

    def _validate_ragged_verification_support(self) -> None:
        """Reject kernels and KV caches the token-major rows do not serve."""
        if not (self.enable_ragged_verification
                and self.uses_base_ragged_row_hooks):
            return
        # The other kernels verify drafts in spec-decoding mode, one row per
        # request, which prepare() does not build next to the rows.
        if not self.is_sm_version_trtllm_gen_kernel(sm=get_sm_version()):
            raise ValueError(
                "Ragged verification on the dense TRTLLM attention metadata "
                "requires the SM100-family attention kernels")
        # Both read page tables of their own instead of the block offsets.
        if (self.fp4_mla_state is not None
                or self._has_mixed_precision_staging()):
            raise ValueError(
                "Ragged verification is not validated with an NVFP4 or "
                "mixed-precision KV cache on the dense TRTLLM attention "
                "metadata")

    @property
    def _draft_sizing_cap(self) -> int:
        """Draft tokens per sequence the persistent row buffers hold."""
        return self._draft_alloc_cap

    @property
    def helix_spec_tokens_valid(self) -> bool:
        return self._helix_spec_tokens_valid

    @property
    def uses_trtllm_gen_only_page_size(self) -> bool:
        """Whether the KV page size is one only the trtllm-gen kernels outside the native op read."""
        return self.tokens_per_block in getattr(
            self.kv_cache_manager, "trtllm_gen_extra_tokens_per_block", ())

    @property
    def effective_workspace(self) -> Optional[torch.Tensor]:
        """Attention-kernel workspace, switching to ``cuda_graph_workspace`` on CUDA-graph metadata (where ``workspace`` is ``None``)."""
        return self.cuda_graph_workspace if self.is_cuda_graph else self.workspace

    @property
    def max_context_length(self) -> int:
        """
        Upper bound for a single context window.
        Required max_seq_len for context-only attention cases like visual gen
        """
        return min(self.max_seq_len, self.max_num_tokens)

    # Locality domain two-kernel attention fields (backend-specific, not in interface.py)
    locality_domain_enabled: bool = False
    locality_domain_runtime: Optional[LocalityDomainRuntime] = None
    locality_domain_num_ctx_tokens: Optional[List[int]] = None
    locality_domain_num_gen_tokens: Optional[List[int]] = None
    # Cumulative boundary arrays of length N+1 (N = num_locality_domains).
    # locality_domain_ctx_req_splits[i]..[i+1] is the range of context requests
    # belonging to locality domain i.
    locality_domain_ctx_req_splits: Optional[List[int]] = None
    locality_domain_gen_req_splits: Optional[List[int]] = None
    locality_domain_ctx_token_splits: Optional[List[int]] = None
    locality_domain_gen_token_splits: Optional[List[int]] = None
    locality_domain_kv_cache_block_offsets: Optional[List[torch.Tensor]] = None
    draft_locality_domain_kv_cache_block_offsets: Optional[List[
        torch.Tensor]] = None
    # Per-locality-domain MLA generation state computed by mla_rope_generation.
    locality_domain_mla_gen_state: Optional[List[Optional[dict]]] = None
    # Eager-only per-locality-domain workspaces; None on CUDA-graph metadata
    # (which uses ``locality_domain_cuda_graph_workspaces``).
    locality_domain_workspaces: Optional[List[torch.Tensor]] = None
    locality_domain_cuda_graph_workspaces: Optional[List[torch.Tensor]] = None
    # Per-domain trtllm-gen tree mask buffers; entry 0 is None (domain 0 keeps
    # spec_decoding_bl_tree_mask).
    locality_domain_spec_decoding_bl_tree_masks: Optional[List[Optional[
        torch.Tensor]]] = None
    # Per-domain (_cute_dsl_mla_split_plan, _cute_dsl_mla_split_plan_key).
    locality_domain_cute_dsl_mla_split_plans: Optional[List[Tuple[
        Optional[torch.Tensor], Optional[tuple]]]] = None
    # Layout whose domain slices last passed _validate_locality_domain_coverage;
    # the check reruns only when the layout changes.
    locality_domain_validated_layout: Optional[tuple] = None

    @property
    def max_seq_len(self) -> int:
        """
        Returns the max sequence length.
        If the attention uses KV cache, it will return max_seq_len from the KV cache manager.
        If the attention is no cache, max_seq_len should be set manually by user.
        """
        if self.kv_cache_manager is not None:
            return self.kv_cache_manager.max_seq_len
        else:
            assert self._max_seq_len_storage is not None, "max_seq_len should be set for no kv cache attention"
            return self._max_seq_len_storage

    @max_seq_len.setter
    def max_seq_len(self, value: int) -> None:
        """
        Set the max sequence length for no cache attention.
        """
        self._max_seq_len_storage = value

    @property
    def tokens_per_block(self) -> Optional[int]:
        """
        Returns the number of tokens per block from the KV cache manager.
        """
        return self.kv_cache_manager.tokens_per_block if self.kv_cache_manager is not None else None

    @property
    def page_size(self) -> int:
        """
        Number of tokens per cache page.
        """
        page_size_override = getattr(self, '_page_size_override', None)
        if page_size_override is not None:
            return page_size_override
        assert self.kv_cache_manager is not None, "page_size requires a KV cache manager"
        return self.kv_cache_manager.tokens_per_block

    @page_size.setter
    def page_size(self, value: int) -> None:
        self._page_size_override = value

    @property
    def host_kv_cache_pool_pointers(self) -> Optional[torch.Tensor]:
        """
        Returns the host KV cache pool pointers from the KV cache manager if KV cache manager is not None.
        """
        return self.kv_cache_manager.kv_cache_pool_pointers if self.kv_cache_manager is not None else None

    @property
    def host_kv_cache_pool_mapping(self) -> Optional[torch.Tensor]:
        """
        Returns the host KV cache pool mapping from the KV cache manager if KV cache manager is not None.
        """
        return self.kv_cache_manager.kv_cache_pool_mapping if self.kv_cache_manager is not None else None

    def __post_init__(self) -> None:
        if (isinstance(self.kv_cache_manager, KVCacheManagerV2)
                and self.kv_cache_manager.enable_swa_scratch_reuse):
            self._validate_swa_scratch_reuse()
        super().__post_init__()
        if self.is_cross:
            # Ragged verification is a target self-attention capability. A
            # cross-attention metadata object may be a shallow copy of one, but
            # must not inherit its verifier-only buffers or per-step layout.
            self.enable_ragged_verification = False
            self.ragged_verify_lens = None
        self._validate_ragged_verification()
        self.enable_helix = self.mapping.has_cp_helix(
        ) if self.mapping is not None else False
        self.use_paged_context_fmha = (
            self.runtime_features.chunked_prefill
            or self.runtime_features.cache_reuse
            or self.runtime_features.has_speculative_draft_tokens
        ) if self.runtime_features is not None else False
        # CUDA-graph metadata is a shallow copy that re-runs this method; give it
        # its own plan caches so each captured batch size plans its own wrappers.
        self.fmha_plan_caches = {}
        self.beam_shared_prefix_enabled = is_fmha_lib_enabled(
            "beam_shared_prefix")
        self.fmha_step_caches = {}
        self.context_plan = None
        # Each copy records and restores its own draft swaps.
        self.draft_replay_swapped_attrs = {}
        self._post_init_with_buffers(self.cuda_graph_buffers)

    def _validate_swa_scratch_reuse(self) -> None:
        """Require context kernels that safely read per-layer scratch page tables."""
        if not trtllm_supports_swa_scratch_reuse():
            raise ValueError(
                "TRTLLM attention supports SWA scratch reuse only on SM90 and "
                "SM100-family GPUs. Set "
                "kv_cache_config.enable_swa_scratch_reuse=False.")

    def _post_init_with_buffers(self, buffers) -> None:

        # Set a default value, as max_num_sequences is not always set.
        if self.max_num_sequences is None:
            self.max_num_sequences = self.max_num_requests

        capture_graph = self.is_cuda_graph

        self.prompt_lens_cuda = self.get_empty(
            buffers,
            (self.max_num_sequences, ),
            cache_name="prompt_lens_cuda",
            dtype=torch.int,
            capture_graph=capture_graph,
        )
        self.prompt_lens_cpu = torch.empty_like(
            self.prompt_lens_cuda,
            device='cpu',
            pin_memory=prefer_pinned(),
        )
        self.kv_lens_cuda = self.get_empty_like(
            buffers,
            self.prompt_lens_cuda,
            cache_name="kv_lens_cuda",
            capture_graph=capture_graph,
        )
        self.kv_lens = torch.empty_like(self.kv_lens_cuda,
                                        device='cpu',
                                        pin_memory=prefer_pinned())
        self.host_total_kv_lens = torch.empty(2, device='cpu', dtype=torch.int)
        self.host_request_types = torch.empty_like(self.prompt_lens_cpu)

        # `+ 1` because these are exclusive-prefix arrays over num_seqs.
        self.mla_cu_q_rows = self.get_empty(
            buffers,
            (self.max_num_sequences + 1, ),
            cache_name="mla_cu_q_rows",
            dtype=torch.int,
            capture_graph=capture_graph,
        )
        self.mla_cu_kv_seqlens = self.get_empty(
            buffers,
            (self.max_num_sequences + 1, ),
            cache_name="mla_cu_kv_seqlens",
            dtype=torch.int,
            capture_graph=capture_graph,
        )
        # Own copy because `ctx_uncached_token_indptr` holds the same values but only
        # exists under `enable_context_mla_with_cached_kv`.
        self.mla_ctx_cu_q_seqlens = self.get_empty(
            buffers,
            (self.max_num_sequences + 1, ),
            cache_name="mla_ctx_cu_q_seqlens",
            dtype=torch.int,
            capture_graph=capture_graph,
        )
        # Entry 0 of an exclusive prefix sum is always 0 and the rebuilds below only
        # write from index 1, so zero it once here instead of per rebuild.
        self.mla_cu_q_rows[:1].zero_()
        self.mla_cu_kv_seqlens[:1].zero_()
        self.mla_ctx_cu_q_seqlens[:1].zero_()
        self._invalidate_mla_scheduler_buffers()

        if self.is_cuda_graph:
            # CUDA-graph metadata is shallow-copied from the eager metadata and
            # reads only cuda_graph_workspace (via effective_workspace). Drop
            # eager-only workspace references so reclaiming or shrinking the
            # eager workspace releases its storage instead of pinning it behind
            # cached graph metadata.
            self.workspace = None
            self.locality_domain_workspaces = None
        elif self.workspace is None:
            self.workspace = torch.empty(
                (0, ),
                device='cuda',
                dtype=torch.int8,
            )

        if self.cuda_graph_workspace is None:
            self.cuda_graph_workspace = torch.empty(
                (0, ),
                device='cuda',
                dtype=torch.int8,
            )

        self._ensure_locality_domain_workspaces()

        if self.kv_cache_manager is not None:
            num_attention_op_pools = getattr(self.kv_cache_manager,
                                             "num_attention_op_pools",
                                             self.kv_cache_manager.num_pools)
            self.kv_cache_block_offsets = self.get_empty(
                buffers,
                [
                    num_attention_op_pools, self.max_num_sequences, 2,
                    self.kv_cache_manager.max_blocks_per_seq
                ],
                cache_name="kv_cache_block_offsets",
                dtype=torch.int32,
                capture_graph=capture_graph,
            )
            self.host_kv_cache_block_offsets = self.kv_cache_manager.host_kv_cache_block_offsets
            self.block_ids_per_seq = None
            self.kv_block_ids_per_seq = None
            self.draft_block_ids_per_seq = None
            self.draft_kv_block_ids_per_seq = None

            # Allocate separate block offset tensors for draft KV cache manager
            # Used in one-model speculative decoding with different KV cache layouts
            if self.draft_kv_cache_manager is not None:
                num_draft_attention_op_pools = getattr(
                    self.draft_kv_cache_manager, "num_attention_op_pools",
                    self.draft_kv_cache_manager.num_pools)
                self.draft_kv_cache_block_offsets = self.get_empty(
                    buffers,
                    [
                        num_draft_attention_op_pools, self.max_num_sequences, 2,
                        self.draft_kv_cache_manager.max_blocks_per_seq
                    ],
                    cache_name="draft_kv_cache_block_offsets",
                    dtype=torch.int32,
                    capture_graph=capture_graph,
                )

            self._create_mixed_precision_high_block_tables(
                buffers, capture_graph)

            if self.enable_flash_mla:
                self.block_ids_per_seq = self.get_empty(
                    buffers,
                    [
                        self.kv_cache_manager.max_batch_size,
                        self.kv_cache_manager.max_blocks_per_seq
                    ],
                    cache_name="block_ids_per_seq",
                    dtype=torch.int32,
                    capture_graph=capture_graph,
                )
                self.kv_block_ids_per_seq = self.get_empty(
                    buffers,
                    [
                        self.kv_cache_manager.max_batch_size,
                        self.kv_cache_manager.max_blocks_per_seq
                    ],
                    cache_name="kv_block_ids_per_seq",
                    dtype=torch.int32,
                    capture_graph=capture_graph,
                )
                if self.draft_kv_cache_manager is not None:
                    self.draft_block_ids_per_seq = self.get_empty(
                        buffers,
                        [
                            self.draft_kv_cache_manager.max_batch_size,
                            self.draft_kv_cache_manager.max_blocks_per_seq
                        ],
                        cache_name="draft_block_ids_per_seq",
                        dtype=torch.int32,
                        capture_graph=capture_graph,
                    )
                    self.draft_kv_block_ids_per_seq = self.get_empty(
                        buffers,
                        [
                            self.draft_kv_cache_manager.max_batch_size,
                            self.draft_kv_cache_manager.max_blocks_per_seq
                        ],
                        cache_name="draft_kv_block_ids_per_seq",
                        dtype=torch.int32,
                        capture_graph=capture_graph,
                    )
                # Allocate fixed-size buffers for pre-computed FlashMLA metadata.
                # These are pre-allocated so their GPU addresses are stable across CUDA graph captures.
                sm_count = torch.cuda.get_device_properties(
                    torch.cuda.current_device()).multi_processor_count
                self.flash_mla_tile_scheduler_metadata = self.get_empty(
                    buffers,
                    [sm_count * 8],  # TileSchedulerMetaDataSize = 8
                    cache_name="flash_mla_tile_scheduler_metadata",
                    dtype=torch.int32,
                    capture_graph=capture_graph,
                )
                self.flash_mla_num_splits = self.get_empty(
                    buffers,
                    [self.kv_cache_manager.max_batch_size + 1],
                    cache_name="flash_mla_num_splits",
                    dtype=torch.int32,
                    capture_graph=capture_graph,
                )
            if self.enable_context_mla_with_cached_kv:
                # for kv cache reuse/chunked context in MLA
                self.ctx_cached_token_indptr = self.get_empty(
                    buffers,
                    (self.max_num_requests + 1, ),
                    cache_name="ctx_cached_token_indptr",
                    dtype=torch.int64,
                    capture_graph=capture_graph,
                )
                self.host_ctx_cached_token_indptr = torch.zeros_like(
                    self.ctx_cached_token_indptr,
                    device='cpu',
                    pin_memory=prefer_pinned(),
                )
                self.ctx_uncached_token_indptr = self.get_empty(
                    buffers,
                    (self.max_num_requests + 1, ),
                    cache_name="ctx_uncached_token_indptr",
                    dtype=torch.int64,
                    capture_graph=capture_graph,
                )
                self.host_ctx_uncached_token_indptr = torch.zeros_like(
                    self.ctx_uncached_token_indptr,
                    device='cpu',
                    pin_memory=prefer_pinned(),
                )
                # context full seqlens include cached tokens and uncached tokens
                self.ctx_kv_indptr = self.get_empty(
                    buffers,
                    (self.max_num_requests + 1, ),
                    cache_name="ctx_kv_indptr",
                    dtype=torch.int64,
                    capture_graph=capture_graph,
                )
                self.host_ctx_kv_indptr = torch.zeros_like(
                    self.ctx_kv_indptr,
                    device='cpu',
                    pin_memory=prefer_pinned(),
                )

        if self.uses_base_ragged_row_hooks:
            self._reset_ragged_verification_buffers()
            if self.enable_ragged_verification:
                self._create_ragged_verification_buffers(buffers, capture_graph)

        if has_fp4_mla_cache_layout(self.kv_cache_manager):
            self.fp4_mla_state = Fp4MlaState.create(self, buffers)

        self._validate_ragged_verification_support()

        # Allocate static buffers for helix parallelism support.
        if self.enable_helix:
            self.helix_position_offsets = self.get_empty(
                buffers,
                (self.max_num_tokens, ),
                cache_name="helix_position_offsets",
                dtype=torch.int,
                capture_graph=capture_graph,
            )
            self.helix_position_offsets_cpu = torch.empty_like(
                self.helix_position_offsets,
                device='cpu',
                pin_memory=prefer_pinned(),
            )
            self.helix_global_kv_lens = self.get_empty(
                buffers,
                (self.max_num_sequences, ),
                cache_name="helix_global_kv_lens",
                dtype=torch.int,
                capture_graph=capture_graph,
            )
            self.helix_global_kv_lens_cpu = torch.empty_like(
                self.helix_global_kv_lens,
                device='cpu',
                pin_memory=prefer_pinned(),
            )
            self.helix_is_inactive_rank = self.get_empty(
                buffers,
                (self.max_num_sequences, ),
                cache_name="helix_is_inactive_rank",
                dtype=torch.bool,
                capture_graph=capture_graph,
            )
            self.helix_is_inactive_rank_cpu = torch.empty_like(
                self.helix_is_inactive_rank,
                device='cpu',
                pin_memory=prefer_pinned(),
            )
            # Per-token buffers for speculative verify groups under helix.
            # A group of 1 + draft_len tokens can straddle a ledger-page
            # boundary, splitting ownership between two CP ranks, so the
            # per-sequence flag above is not expressive enough:
            #   helix_local_slots[t]: rank-local KV write slot of gen token t
            #     on this rank, or -1 when another rank owns its position
            #     (consumed by the mla_rope_generation append kernel).
            #   helix_kv_bounds[t]: number of rank-local KV entries token t
            #     may attend to, i.e. local_len(pos_t + 1) (consumed by the
            #     CuTe DSL MLA decode mask and the helix stats identity).
            # Filled by recompute_helix_spec_buffers() on the spec path only.
            self.helix_local_slots = self.get_empty(
                buffers,
                (self.max_num_tokens, ),
                cache_name="helix_local_slots",
                dtype=torch.int,
                capture_graph=capture_graph,
            )
            self.helix_kv_bounds = self.get_empty(
                buffers,
                (self.max_num_tokens, ),
                cache_name="helix_kv_bounds",
                dtype=torch.int,
                capture_graph=capture_graph,
            )
            # Host-side per-sequence count of this step's new tokens owned by
            # this rank (spec path; single-token path derives it from the
            # boolean flag). Consumed by prepare()'s helix kv_lens branch.
            self.helix_owned_new_tokens_cpu = torch.zeros(
                (self.max_num_sequences, ),
                device='cpu',
                dtype=torch.int,
                pin_memory=prefer_pinned(),
            )
            self._helix_spec_tokens_valid = False

    def on_update_kv_lens(self):
        # KV lengths can change between speculative decoding sub-steps.
        self.context_plan = None
        if self.enable_flash_mla:
            self._flash_mla_metadata_valid = False
        self._invalidate_mla_scheduler_buffers()
        state = getattr(self, "fp4_mla_state", None)
        if state is not None:
            state.on_update_kv_lens(self)
        view = self.mixed_precision_staging
        if view is not None and view.manager is self.kv_cache_manager:
            # Keep the staging lengths in step with kv_lens_cuda.
            lengths = view.lengths
            n = lengths.shape[1]
            lengths[1].copy_(self.kv_lens_cuda[:n])
            torch.sub(lengths[1], self.seq_lens_kv_cuda[:n], out=lengths[0])
        # The overlap correction may have changed request KV lengths after
        # prepare(); rebuild each ragged row's causal extent on device.
        if self.enable_ragged_verification and self.uses_base_ragged_row_hooks:
            self.refresh_ragged_row_kv_lens()
            self.refresh_token_major_gen_rows()

    def _ensure_locality_domain_workspaces(self) -> None:
        if not self.locality_domain_enabled:
            return

        num_locality_domains = (self.kv_cache_manager.num_locality_domains
                                if self.kv_cache_manager is not None else 2)
        if (not self.is_cuda_graph and
            (self.locality_domain_workspaces is None
             or len(self.locality_domain_workspaces) != num_locality_domains)):
            self.locality_domain_workspaces = [
                torch.empty(0, device='cuda', dtype=torch.int8)
                for _ in range(num_locality_domains)
            ]
        if (self.locality_domain_cuda_graph_workspaces is None
                or len(self.locality_domain_cuda_graph_workspaces)
                != num_locality_domains):
            self.locality_domain_cuda_graph_workspaces = [
                torch.empty(0, device='cuda', dtype=torch.int8)
                for _ in range(num_locality_domains)
            ]
        if (self.locality_domain_cute_dsl_mla_split_plans is None
                or len(self.locality_domain_cute_dsl_mla_split_plans)
                != num_locality_domains):
            self.locality_domain_cute_dsl_mla_split_plans = [
                (None, None)
            ] * num_locality_domains

    def update_for_spec_dec(self) -> None:
        self.context_plan = None
        if self.enable_flash_mla:
            self._flash_mla_metadata_valid = False
        self._invalidate_mla_scheduler_buffers()
        state = getattr(self, "fp4_mla_state", None)
        if state is not None:
            state.update_for_spec_dec(self)

    def set_decode_graph_variant(self, name: str, value: Optional[int]) -> None:
        # Only the FP4 MLA decode serves graph variants.
        state = self.fp4_mla_state
        if state is None:
            return super().set_decode_graph_variant(name, value)
        state.set_decode_graph_variant(name, value)

    def decode_graph_variant(self, name: str) -> Optional[int]:
        state = self.fp4_mla_state
        return None if state is None else state.decode_graph_variant(name)

    def _invalidate_mla_scheduler_buffers(self) -> None:
        # Spec-dec rewrites q_lens and kv_lens between sub-steps, so the cumulative
        # buffers below must be rebuilt before the next MLA layer reads them.
        self._mla_scheduler_buffers_valid = False
        self._mla_ctx_cu_seqlens_valid = False
        self._cute_dsl_mla_split_plan_key = None
        # The ragged row maps are derived from q_lens as well.
        self._ragged_uniform_rows_width = 0
        plans = self.locality_domain_cute_dsl_mla_split_plans
        if plans is not None:
            plans[:] = [(plan, None) for plan, _ in plans]

        if (not self.locality_domain_enabled or self.kv_cache_manager is None
                or self.request_ids is None):
            return

        num_locality_domains = self.kv_cache_manager.num_locality_domains
        sequence_lengths = self.seq_lens[:self.num_seqs].tolist()

        per_locality_domain_ctx_reqs = [0] * num_locality_domains
        per_locality_domain_ctx_tokens = [0] * num_locality_domains
        per_locality_domain_gen_reqs = [0] * num_locality_domains
        per_locality_domain_gen_tokens = [0] * num_locality_domains

        def locality_domain_from_splits(splits: Optional[List[int]],
                                        local_req_idx: int) -> Optional[int]:
            if splits is None:
                return None
            for locality_domain_idx in range(len(splits) - 1):
                if splits[locality_domain_idx] <= local_req_idx < splits[
                        locality_domain_idx + 1]:
                    return locality_domain_idx
            return None

        old_ctx_req_splits = self.locality_domain_ctx_req_splits
        old_gen_req_splits = self.locality_domain_gen_req_splits
        for req_idx, request_id in enumerate(self.request_ids[:self.num_seqs]):
            if req_idx < self.num_contexts:
                locality_domain_id = locality_domain_from_splits(
                    old_ctx_req_splits, req_idx)
                if locality_domain_id is None:
                    locality_domain_id = self.kv_cache_manager.get_locality_domain(
                        request_id)
                per_locality_domain_ctx_reqs[locality_domain_id] += 1
                per_locality_domain_ctx_tokens[
                    locality_domain_id] += sequence_lengths[req_idx]
            else:
                gen_req_idx = req_idx - self.num_contexts
                locality_domain_id = locality_domain_from_splits(
                    old_gen_req_splits, gen_req_idx)
                if locality_domain_id is None:
                    locality_domain_id = self.kv_cache_manager.get_locality_domain(
                        request_id)
                per_locality_domain_gen_reqs[locality_domain_id] += 1
                per_locality_domain_gen_tokens[
                    locality_domain_id] += sequence_lengths[req_idx]
        self.locality_domain_ctx_req_splits = [0] + list(
            accumulate(per_locality_domain_ctx_reqs))
        self.locality_domain_gen_req_splits = [0] + list(
            accumulate(per_locality_domain_gen_reqs))
        self.locality_domain_ctx_token_splits = [0] + list(
            accumulate(per_locality_domain_ctx_tokens))
        self.locality_domain_gen_token_splits = [0] + list(
            accumulate(per_locality_domain_gen_tokens))
        self.locality_domain_num_ctx_tokens = per_locality_domain_ctx_tokens
        self.locality_domain_num_gen_tokens = per_locality_domain_gen_tokens

        if self.host_request_types is not None:
            self.host_request_types[:self.num_contexts].fill_(0)
            self.host_request_types[self.num_contexts:self.num_seqs].fill_(1)

        if self.kv_cache_block_offsets is not None:
            self.locality_domain_kv_cache_block_offsets = (
                self.build_locality_domain_block_offsets(
                    self.kv_cache_block_offsets,
                    '_locality_domain_block_offsets_buf'))

        if self.draft_kv_cache_block_offsets is not None:
            self.draft_locality_domain_kv_cache_block_offsets = (
                self.build_locality_domain_block_offsets(
                    self.draft_kv_cache_block_offsets,
                    '_draft_locality_domain_block_offsets_buf'))

        if not hasattr(self, '_locality_domain_host_total_kv_lens_buf'):
            self._locality_domain_host_total_kv_lens_buf = [
                torch.zeros(2, dtype=torch.int, device='cpu')
                for _ in range(num_locality_domains)
            ]

        if self.is_cuda_graph:
            for locality_domain_idx in range(num_locality_domains):
                buf = self._locality_domain_host_total_kv_lens_buf[
                    locality_domain_idx]
                buf[0] = self.max_seq_len * per_locality_domain_ctx_reqs[
                    locality_domain_idx]
                buf[1] = self.max_seq_len * per_locality_domain_gen_reqs[
                    locality_domain_idx]

    def restore_from_spec_dec(self) -> None:
        super().restore_from_spec_dec()
        self.context_plan = None
        if self.fp4_mla_state is not None:
            self.fp4_mla_state.restore_from_spec_dec(self)

    def update_helix_param(
        self,
        helix_position_offsets: List[int],
        helix_is_inactive_rank: List[bool],
        helix_owned_new_tokens: Optional[List[int]] = None,
    ) -> None:
        """
        Update helix parameters by copying into static buffers for CUDA graph compatibility.

        Args:
            helix_position_offsets: Position offsets for helix parallelism with shape (num_tokens,).
            helix_is_inactive_rank: Whether the current rank is inactive with shape (batch_size,).
            helix_owned_new_tokens: Per-sequence count of this step's new
                tokens owned by this rank (speculative verify groups; one
                group may straddle a page boundary onto two ranks). None on
                the single-token path, where the boolean flag carries it.
        """
        if helix_position_offsets is not None and self.helix_position_offsets is not None:
            num_tokens = len(helix_position_offsets)
            self.helix_position_offsets_cpu[:num_tokens].copy_(
                torch.tensor(helix_position_offsets, dtype=torch.int))
            step_inputs.copy_metadata_(
                self.helix_position_offsets[:num_tokens],
                self.helix_position_offsets_cpu[:num_tokens])

        if helix_is_inactive_rank is not None and self.helix_is_inactive_rank is not None:
            batch_size = len(helix_is_inactive_rank)
            self.helix_is_inactive_rank_cpu[:batch_size].copy_(
                torch.tensor(helix_is_inactive_rank, dtype=torch.bool))
            step_inputs.copy_metadata_(
                self.helix_is_inactive_rank[:batch_size],
                self.helix_is_inactive_rank_cpu[:batch_size])

        self._helix_spec_tokens_valid = False
        if helix_owned_new_tokens is not None:
            batch_size = len(helix_owned_new_tokens)
            self.helix_owned_new_tokens_cpu[:batch_size].copy_(
                torch.tensor(helix_owned_new_tokens, dtype=torch.int))
            self._helix_spec_tokens_valid = True
        elif (helix_position_offsets is not None
              and helix_is_inactive_rank is not None
              and len(helix_position_offsets) == len(helix_is_inactive_rank)
              and self.helix_global_kv_lens is not None):
            # Ordinary generation has one exact host-packed position per
            # request. Speculative totals instead come from the corrected
            # device positions in recompute_helix_spec_buffers().
            num_generations = len(helix_position_offsets)
            torch.add(self.helix_position_offsets_cpu[:num_generations],
                      1,
                      out=self.helix_global_kv_lens_cpu[:num_generations])
            step_inputs.copy_metadata_(
                self.helix_global_kv_lens[:num_generations],
                self.helix_global_kv_lens_cpu[:num_generations])

    def _prepare_helix_context_slots(
            self, cached_token_lens: Optional[torch.Tensor]) -> None:
        """Map global context positions to the cache manager's Helix pages."""
        self.helix_context_local_slots = None
        cache_mapping = getattr(self.kv_cache_manager, "mapping", None)
        if (not self.enable_context_mla_with_cached_kv or self.num_contexts == 0
                or cached_token_lens is None or cache_mapping is None
                or not cache_mapping.has_cp_helix()):
            return
        # Context batches run eagerly. Build once per batch on the host,
        # then share the device view across all MLA layers.
        lengths = self.seq_lens[:self.num_contexts].to(torch.int64)
        starts = torch.cumsum(lengths, dim=0) - lengths
        positions = torch.arange(self.num_ctx_tokens,
                                 dtype=torch.int64,
                                 device="cpu")
        positions += torch.repeat_interleave(
            cached_token_lens[:self.num_contexts] - starts, lengths)
        page = self.kv_cache_manager.tokens_per_block
        owned = (positions //
                 page) % cache_mapping.cp_size == cache_mapping.cp_rank
        slots = helix_local_len_tensor(positions, page, cache_mapping.cp_size,
                                       cache_mapping.cp_rank)
        slots.masked_fill_(~owned, -1)
        self.helix_context_local_slots = maybe_pin_memory(slots.to(
            torch.int32)).to(self.seq_lens_cuda.device, non_blocking=True)

    def helix_local_len_vec(self, global_lens: torch.Tensor) -> torch.Tensor:
        """Vectorized rank-local prefix length for helix round-robin pages.

        For each global sequence length g, returns the number of the first g
        tokens whose ledger page lives on this CP rank (page b -> rank
        b % cp_size). The rule and its scalar twin live in
        ``_torch.utils``; KVCacheManagerV2._helix_local_len and the host
        packing in model_engine use the same definition.
        """
        return helix_local_len_tensor(global_lens,
                                      self.kv_cache_manager.tokens_per_block,
                                      self.mapping.cp_size,
                                      self.mapping.cp_rank)

    def recompute_helix_spec_buffers(self, num_gen_tokens: int,
                                     tokens_per_gen_seq: int) -> None:
        """Derive per-token helix buffers from (corrected) global positions.

        Called after the overlap-scheduler device correction has been applied
        to helix_position_offsets, so every derived quantity reflects the
        real committed length even though the host packed provisional values.
        Static shapes only; safe under CUDA graph capture.

        ``tokens_per_gen_seq`` is the uniform verify-group width. Non-uniform
        groups are rejected rather than silently mis-sliced: without the
        overlap scheduler the extend loop packs a per-request
        ``1 + get_draft_token_length(request)`` and a request entering with no
        draft tokens is packed as a single-token generation row instead, so a
        batch can arrive whose total happens to divide but whose rows do not
        line up.

        Two index bases meet here, and they are not the same:
          * helix_position_offsets / helix_local_slots / helix_kv_bounds are
            GENERATION-RELATIVE -- the packing loops only append for extend
            and generation rows, so token 0 is the first generation token.
            helix_global_kv_lens is likewise generation-relative, one per
            request rather than one per token.
          * kv_lens_cuda is BATCH-indexed, hence the num_contexts offset on
            the write below.
        """
        assert num_gen_tokens % tokens_per_gen_seq == 0, (
            f"helix spec expects uniform verify groups: {num_gen_tokens} gen "
            f"tokens not divisible by group size {tokens_per_gen_seq}")
        num_gen_seqs = num_gen_tokens // tokens_per_gen_seq
        # Divisibility alone does not imply uniformity: a batch of mixed group
        # widths can still divide and would then write the wrong number of
        # kv_lens_cuda rows with values taken from the wrong tokens.
        assert num_gen_seqs == self.num_generations, (
            f"helix spec expects uniform verify groups: {num_gen_tokens} gen "
            f"tokens over {self.num_generations} generation rows do not all "
            f"have width {tokens_per_gen_seq}")
        # One launch derives the write slots, the attention bounds and the
        # per-sequence rank-local kv length (the bound of the sequence's last
        # token: committed + owned in-flight tokens) from the positions; it
        # replaces a chain of elementwise ops on the step's critical path.
        # Static shapes and allocation-free, so it is safe under CUDA graph
        # capture.
        populate_helix_spec_buffers(
            self.helix_position_offsets[:num_gen_tokens],
            self.helix_local_slots[:num_gen_tokens],
            self.helix_kv_bounds[:num_gen_tokens],
            self.kv_lens_cuda[self.num_contexts:self.num_contexts +
                              num_gen_seqs],
            num_tokens=num_gen_tokens,
            tokens_per_seq=tokens_per_gen_seq,
            tokens_per_block=self.kv_cache_manager.tokens_per_block,
            cp_size=self.mapping.cp_size,
            cp_rank=self.mapping.cp_rank,
            global_kv_lens=(self.helix_global_kv_lens[:num_gen_seqs]
                            if self.helix_global_kv_lens is not None else None))

    def build_locality_domain_block_offsets(
        self,
        source_block_offsets: Optional[torch.Tensor],
        buffer_attr: str,
    ) -> Optional[List[torch.Tensor]]:
        if (not self.locality_domain_enabled or source_block_offsets is None
                or self.kv_cache_manager is None):
            return None

        num_locality_domains = self.kv_cache_manager.num_locality_domains
        buffers = getattr(self, buffer_attr, None)
        if buffers is None:
            buffers = [
                torch.zeros_like(source_block_offsets)
                for _ in range(num_locality_domains)
            ]
            setattr(self, buffer_attr, buffers)

        packed_block_offsets = []
        num_ctx = self.num_contexts
        for locality_domain_idx in range(num_locality_domains):
            ctx_start = self.locality_domain_ctx_req_splits[locality_domain_idx]
            ctx_end = self.locality_domain_ctx_req_splits[locality_domain_idx +
                                                          1]
            gen_start = num_ctx + self.locality_domain_gen_req_splits[
                locality_domain_idx]
            gen_end = num_ctx + self.locality_domain_gen_req_splits[
                locality_domain_idx + 1]
            num_ctx_reqs = ctx_end - ctx_start
            num_gen_reqs = gen_end - gen_start
            num_seqs = num_ctx_reqs + num_gen_reqs
            block_offsets = buffers[locality_domain_idx]
            block_offsets.zero_()
            if num_seqs > 0:
                if num_ctx_reqs > 0:
                    block_offsets[:, :num_ctx_reqs].copy_(
                        source_block_offsets[:, ctx_start:ctx_end],
                        non_blocking=True)
                if num_gen_reqs > 0:
                    block_offsets[:, num_ctx_reqs:num_seqs].copy_(
                        source_block_offsets[:, gen_start:gen_end],
                        non_blocking=True)
            packed_block_offsets.append(block_offsets)
        return packed_block_offsets

    def _bind_runtime_views(
        self,
        *,
        kv_lens_cuda: torch.Tensor,
        kv_lens: torch.Tensor,
        prompt_lens_cuda: torch.Tensor,
        prompt_lens_cpu: torch.Tensor,
        host_request_types: torch.Tensor,
    ) -> None:
        """Bind the per-forward ``*_runtime`` views the FMHA kernels read.

        Shared by ``prepare``, ``prepare_encoder_only`` and the encoder CUDA
        graph binding so the set of runtime views stays in sync across paths.
        """
        self.context_plan = None
        self.kv_lens_cuda_runtime = kv_lens_cuda
        self.kv_lens_runtime: torch.Tensor = kv_lens
        self.prompt_lens_cuda_runtime: torch.Tensor = prompt_lens_cuda
        self.prompt_lens_cpu_runtime: torch.Tensor = prompt_lens_cpu
        self.host_request_types_runtime = host_request_types

    def mla_prepare_scheduler_buffers(
            self, num_heads: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Cumulative Q rows / KV lengths for the MLA generation FMHA kernel.

        These are layer-invariant, so they are computed once per iteration instead of
        once per layer inside `applyMLARopeAndAssignQKVKernelGeneration`. The values
        match what that kernel produced:
          seqQOffset[b+1]  = num_heads * cumsum(q_lens)[b]   (Q ROWS, not tokens)
          seqKVOffsets[b+1] = cumsum(kv_lens)[b]

        Derived on device from `seq_lens_cuda` / `kv_lens_cuda` -- the same tensors the
        C++ op reads as `cache_seq_lens` -- so spec-dec sub-steps, which rewrite those
        in place after `prepare()`, are picked up once the buffers are invalidated.
        Reading the host mirrors instead would silently miss those edits, since MTP only
        touches the device copy. Results land in fixed-address buffers so a captured
        CUDA graph keeps reading the same pointers, and no D2H sync is introduced.
        """
        view = self.token_major_gen_view()
        if view is not None:
            return self._mla_prepare_token_major_scheduler_buffers(
                view, num_heads)
        num_ctx = self.num_contexts
        n_gen = self.num_seqs - num_ctx
        if not self._mla_scheduler_buffers_valid:
            if n_gen > 0:
                torch.cumsum(self.seq_lens_cuda[num_ctx:self.num_seqs],
                             0,
                             dtype=torch.int32,
                             out=self.mla_cu_q_rows[1:n_gen + 1])
                self.mla_cu_q_rows[1:n_gen + 1] *= num_heads
                # `kv_lens_cuda` is the pre-`num_extra_kv_tokens` length, which is what
                # the kernel's `cache_seq_lens` scan used. `self.kv_lens` is not.
                torch.cumsum(self.kv_lens_cuda[num_ctx:self.num_seqs],
                             0,
                             dtype=torch.int32,
                             out=self.mla_cu_kv_seqlens[1:n_gen + 1])
            self._mla_scheduler_buffers_valid = True
        return (self.mla_cu_q_rows[:n_gen + 1],
                self.mla_cu_kv_seqlens[:n_gen + 1])

    def _mla_prepare_token_major_scheduler_buffers(
            self, view: TokenMajorGenView,
            num_heads: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute prefixes for the same rows presented to MLA generation."""
        num_ctx = self.num_contexts
        n_gen = view.num_rows - num_ctx
        if not self._mla_scheduler_buffers_valid:
            # RoPE presents one query token per generation row. The device
            # extents are causal, pre-extra-KV lengths, just like the
            # cache_seq_lens scanned by the non-precomputed kernel path.
            torch.cumsum(
                view.prompt_lens_cuda[num_ctx:],
                0,
                dtype=torch.int32,
                out=self.ragged_mla_cu_q_rows[1:n_gen + 1],
            )
            self.ragged_mla_cu_q_rows[1:n_gen + 1] *= num_heads
            torch.cumsum(
                view.sequence_length[num_ctx:],
                0,
                dtype=torch.int32,
                out=self.ragged_mla_cu_kv_seqlens[1:n_gen + 1],
            )
            self._mla_scheduler_buffers_valid = True
        return (
            self.ragged_mla_cu_q_rows[:n_gen + 1],
            self.ragged_mla_cu_kv_seqlens[:n_gen + 1],
        )

    def mla_prepare_ctx_cu_seqlens(self) -> Optional[torch.Tensor]:
        """Token-wise cumulative Q seqlens over the context sequences.

        Layer-invariant, so it is built once per iteration into a fixed-address
        buffer, from `seq_lens_cuda` for the same reason as the generation buffers.
        Returns None when the batch has no context sequences.
        """
        num_ctx = self.num_contexts
        if num_ctx <= 0:
            return None
        if not self._mla_ctx_cu_seqlens_valid:
            torch.cumsum(self.seq_lens_cuda[:num_ctx],
                         0,
                         dtype=torch.int32,
                         out=self.mla_ctx_cu_q_seqlens[1:num_ctx + 1])
            self._mla_ctx_cu_seqlens_valid = True
        return self.mla_ctx_cu_q_seqlens[:num_ctx + 1]

    def record_draft_swap(self, name: str) -> None:
        """Record name's current value so restore_draft_swaps can rebind it."""
        self.draft_replay_swapped_attrs.setdefault(name,
                                                   getattr(self, name, None))

    def swap_for_draft(self, name: str, draft_value: Any) -> None:
        """Rebind name to draft_value, recording the original first."""
        self.record_draft_swap(name)
        setattr(self, name, draft_value)
        self.context_plan = None

    def restore_draft_swaps(self) -> None:
        """Rebind every recorded attribute to its original and clear the record.

        Swaps do not nest: this restores all swaps made since the last restore.
        """
        for name, original in self.draft_replay_swapped_attrs.items():
            setattr(self, name, original)
        self.draft_replay_swapped_attrs = {}
        self.context_plan = None

    def prepare_for_draft_forward(self) -> dict | None:
        """Prepare backend state shared by draft-forward execution paths."""
        draft = self.sync_draft_mixed_precision_staging()
        if draft is not None:
            # MTP layers of a mixed-precision draft manager run on its own
            # staging copy.
            self.swap_for_draft("mixed_precision_staging", draft)
        return None

    def restore_after_draft_forward(self, saved_state: dict | None) -> None:
        """Restore backend state modified for draft-forward execution."""
        return None

    def _reset_ragged_verification_buffers(self) -> None:
        """Drop the ragged row layout and the buffers that hold it."""
        self._ragged_num_rows = 0
        self._attn_num_rows = 0
        self.row_kv_lens_cuda = None
        self.row_kv_lens_host = None
        self.row_kv_correction_cuda = None
        self.row_kv_correction_host = None
        self.row_req_idx_cuda = None
        self.row_req_idx_host = None
        self.ragged_uniform_source_rows = None
        self.ragged_uniform_kept_rows = None
        self.attn_row_kv_lens_cuda = None
        self.attn_row_kv_correction_cuda = None
        self.attn_row_req_idx_cuda = None
        self.attn_row_kv_lens_host = None
        self.attn_row_kv_correction_host = None
        self.attn_row_req_idx_host = None
        self.attn_row_request_types_host = None
        self.attn_row_prompt_lens_cuda = None
        self.attn_row_prompt_lens_cpu = None
        self.attn_row_block_offsets = None
        self.ragged_mla_cu_q_rows = None
        self.ragged_mla_cu_kv_seqlens = None

    def _create_ragged_verification_buffers(self, buffers,
                                            capture_graph: bool) -> None:
        """Allocate persistent row layouts required only by ragged verification."""
        row_cap = self.max_num_sequences * (1 + self._draft_sizing_cap)
        for name in ("ragged_mla_cu_q_rows", "ragged_mla_cu_kv_seqlens"):
            prefix = self.get_empty(
                buffers,
                (row_cap + 1, ),
                cache_name=name,
                dtype=torch.int32,
                capture_graph=capture_graph,
            )
            prefix[:1].zero_()
            setattr(self, name, prefix)
        self.row_kv_lens_cuda = self.get_empty(
            buffers,
            (row_cap, ),
            cache_name="row_kv_lens_cuda",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self.row_kv_lens_host = torch.zeros_like(self.row_kv_lens_cuda,
                                                 device="cpu",
                                                 pin_memory=prefer_pinned())
        self.row_kv_correction_cuda = self.get_empty(
            buffers,
            (row_cap, ),
            cache_name="row_kv_correction_cuda",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self.row_kv_correction_host = torch.zeros_like(
            self.row_kv_correction_cuda,
            device="cpu",
            pin_memory=prefer_pinned())
        self.row_req_idx_cuda = self.get_empty(
            buffers,
            (row_cap, ),
            cache_name="row_req_idx_cuda",
            dtype=torch.long,
            capture_graph=capture_graph,
        )
        self.row_req_idx_host = torch.zeros_like(self.row_req_idx_cuda,
                                                 device="cpu",
                                                 pin_memory=prefer_pinned())
        for name in ("ragged_uniform_source_rows", "ragged_uniform_kept_rows"):
            setattr(
                self, name,
                self.get_empty(
                    buffers,
                    (row_cap, ),
                    cache_name=name,
                    dtype=torch.long,
                    capture_graph=capture_graph,
                ))

        # The generation attention ops consume one row per query token; every
        # other consumer keeps using request-major metadata.
        attn_rows_cap = self.max_num_sequences * (2 + self._draft_sizing_cap)
        self.attn_row_kv_lens_cuda = self.get_empty(
            buffers,
            (attn_rows_cap, ),
            cache_name="attn_row_kv_lens_cuda",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self.attn_row_kv_correction_cuda = self.get_empty(
            buffers,
            (attn_rows_cap, ),
            cache_name="attn_row_kv_correction_cuda",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self.attn_row_req_idx_cuda = self.get_empty(
            buffers,
            (attn_rows_cap, ),
            cache_name="attn_row_req_idx_cuda",
            dtype=torch.long,
            capture_graph=capture_graph,
        )
        self.attn_row_kv_lens_host = torch.zeros((attn_rows_cap, ),
                                                 dtype=torch.int32,
                                                 pin_memory=prefer_pinned())
        self.attn_row_kv_correction_host = torch.zeros(
            (attn_rows_cap, ), dtype=torch.int32, pin_memory=prefer_pinned())
        self.attn_row_req_idx_host = torch.zeros((attn_rows_cap, ),
                                                 dtype=torch.long,
                                                 pin_memory=prefer_pinned())
        self.attn_row_request_types_host = torch.ones(
            (attn_rows_cap, ), dtype=torch.int32, pin_memory=prefer_pinned())
        self.attn_row_prompt_lens_cuda = self.get_empty(
            buffers,
            (attn_rows_cap, ),
            cache_name="attn_row_prompt_lens_cuda",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self.attn_row_prompt_lens_cpu = torch.zeros((attn_rows_cap, ),
                                                    dtype=torch.int32,
                                                    pin_memory=prefer_pinned())
        num_attention_op_pools = getattr(
            self.kv_cache_manager,
            "num_attention_op_pools",
            self.kv_cache_manager.num_pools,
        )
        self.attn_row_block_offsets = self.get_empty(
            buffers,
            (
                num_attention_op_pools,
                attn_rows_cap,
                2,
                self.kv_cache_manager.max_blocks_per_seq,
            ),
            cache_name="attn_row_block_offsets",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )

    def _reserve_ragged_verification_rows(self, draft_cap: int) -> None:
        """Grow the ragged row buffers to ``draft_cap`` draft tokens a sequence."""
        if draft_cap <= self._draft_alloc_cap:
            return
        self._draft_alloc_cap = draft_cap
        self._reset_ragged_verification_buffers()
        self._create_ragged_verification_buffers(self.cuda_graph_buffers,
                                                 self.is_cuda_graph)

    def _prepare_ragged_row_kv_lens(self, kv_lens: torch.Tensor) -> None:
        """Populate the causal KV extent of each ragged generation row."""
        verify_lens = self.ragged_verify_lens
        if not verify_lens:
            return
        gen_kv_lens = kv_lens[self.num_contexts:self.num_seqs].tolist()
        assert len(gen_kv_lens) == len(verify_lens), (
            f"ragged verify lengths {len(verify_lens)} != generation requests {len(gen_kv_lens)}"
        )
        expected_gen_tokens = self.num_tokens - self.num_ctx_tokens
        assert sum(verify_lens) == expected_gen_tokens, (
            f"ragged verify windows sum to {sum(verify_lens)} but this step has "
            f"{expected_gen_tokens} generation tokens")

        rows: List[int] = []
        corrections: List[int] = []
        request_indices: List[int] = []
        for request_idx, (kv_len,
                          verify_len) in enumerate(zip(gen_kv_lens,
                                                       verify_lens)):
            verify_len = int(verify_len)
            base = int(kv_len) - verify_len + 1
            rows.extend(range(base, base + verify_len))
            corrections.extend(range(1 - verify_len, 1))
            request_indices.extend([request_idx] * verify_len)

        num_rows = len(rows)
        assert num_rows <= self.row_kv_lens_cuda.shape[0]
        self._ragged_num_rows = num_rows
        self.row_kv_lens_host[:num_rows].copy_(
            torch.tensor(rows, dtype=torch.int32))
        self.row_kv_correction_host[:num_rows].copy_(
            torch.tensor(corrections, dtype=torch.int32))
        self.row_req_idx_host[:num_rows].copy_(
            torch.tensor(request_indices, dtype=torch.long))
        self.row_kv_lens_cuda[:num_rows].copy_(self.row_kv_lens_host[:num_rows],
                                               non_blocking=True)
        self.row_kv_correction_cuda[:num_rows].copy_(
            self.row_kv_correction_host[:num_rows], non_blocking=True)
        self.row_req_idx_cuda[:num_rows].copy_(self.row_req_idx_host[:num_rows],
                                               non_blocking=True)

    def refresh_ragged_row_kv_lens(self) -> None:
        """Refresh ragged extents after overlap changes ``kv_lens_cuda``."""
        num_rows = self._ragged_num_rows
        if not self.is_ragged_verify or num_rows <= 0:
            return
        gen_kv_lens = self.kv_lens_cuda[self.num_contexts:self.num_seqs]
        row_kv_lens = self.row_kv_lens_cuda[:num_rows]
        torch.index_select(
            gen_kv_lens,
            0,
            self.row_req_idx_cuda[:num_rows],
            out=row_kv_lens,
        )
        row_kv_lens.add_(self.row_kv_correction_cuda[:num_rows])

    def _prepare_token_major_gen_rows(self, kv_lens: torch.Tensor) -> None:
        """Build the temporary one-row-per-query-token attention view."""
        verify_lens = self.ragged_verify_lens
        num_gen_rows = self._ragged_num_rows
        if not verify_lens or num_gen_rows <= 0:
            self._attn_num_rows = 0
            return

        num_contexts = self.num_contexts
        num_rows = num_contexts + num_gen_rows
        capacity = self.attn_row_kv_lens_cuda.shape[0]
        assert num_rows <= capacity, (
            f"token-major generation needs {num_rows} rows but capacity is {capacity}"
        )

        if num_contexts:
            self.attn_row_kv_lens_host[:num_contexts].copy_(
                kv_lens[:num_contexts].to(torch.int32))
            self.attn_row_kv_correction_host[:num_contexts].zero_()
            self.attn_row_req_idx_host[:num_contexts].copy_(
                torch.arange(num_contexts, dtype=torch.long))
            self.attn_row_prompt_lens_cpu[:num_contexts].copy_(
                self.prompt_lens_cpu[:num_contexts].to(torch.int32))

        self.attn_row_kv_lens_host[num_contexts:num_rows].copy_(
            self.row_kv_lens_host[:num_gen_rows])
        self.attn_row_kv_correction_host[num_contexts:num_rows].copy_(
            self.row_kv_correction_host[:num_gen_rows])
        torch.add(
            self.row_req_idx_host[:num_gen_rows],
            num_contexts,
            out=self.attn_row_req_idx_host[num_contexts:num_rows],
        )
        self.attn_row_prompt_lens_cpu[num_contexts:num_rows].fill_(1)
        if num_contexts:
            self.attn_row_request_types_host[:num_contexts].zero_()
        self.attn_row_request_types_host[num_contexts:num_rows].fill_(1)

        self.attn_row_kv_correction_cuda[:num_rows].copy_(
            self.attn_row_kv_correction_host[:num_rows], non_blocking=True)
        self.attn_row_kv_lens_cuda[:num_rows].copy_(
            self.attn_row_kv_lens_host[:num_rows], non_blocking=True)
        self.attn_row_req_idx_cuda[:num_rows].copy_(
            self.attn_row_req_idx_host[:num_rows], non_blocking=True)
        self.attn_row_prompt_lens_cuda[:num_rows].copy_(
            self.attn_row_prompt_lens_cpu[:num_rows], non_blocking=True)
        self._attn_num_rows = num_rows
        self.refresh_token_major_block_table()

    def refresh_token_major_gen_rows(self) -> None:
        """Refresh token-major KV extents after overlap correction."""
        num_rows = self._attn_num_rows
        if not self.is_ragged_verify or num_rows <= 0:
            return
        torch.index_select(
            self.kv_lens_cuda[:self.num_seqs],
            0,
            self.attn_row_req_idx_cuda[:num_rows],
            out=self.attn_row_kv_lens_cuda[:num_rows],
        )
        self.attn_row_kv_lens_cuda[:num_rows].add_(
            self.attn_row_kv_correction_cuda[:num_rows])

    def refresh_token_major_block_table(self) -> None:
        """Expand the main attention block table along its sequence axis."""
        num_rows = self._attn_num_rows
        if num_rows <= 0 or self.kv_cache_block_offsets is None:
            return
        source = self.kv_cache_block_offsets
        num_pools = min(source.shape[0], self.attn_row_block_offsets.shape[0])
        width = min(source.shape[-1], self.attn_row_block_offsets.shape[-1])
        torch.index_select(
            source[:num_pools, :, :, :width],
            1,
            self.attn_row_req_idx_cuda[:num_rows],
            out=self.attn_row_block_offsets[:num_pools, :num_rows, :, :width],
        )

    @property
    def _max_verify_window(self) -> int:
        """Most tokens a generation request verifies: its anchor and every draft."""
        return 1 + self._draft_alloc_cap

    def _prepare_device_window_kv_lens(self,
                                       kv_lens: torch.Tensor) -> torch.Tensor:
        """Bound host-side KV extents until device-selected windows are installed."""
        if self.device_windows_mode and self.is_ragged_verify:
            nc, ns = self.num_contexts, self.num_seqs
            kv_lens = kv_lens.clone()
            kv_lens[nc:ns] += self._max_verify_window - self.seq_lens_kv[nc:ns]
            self.kv_lens[nc:ns] = kv_lens[nc:ns]
        return kv_lens

    def apply_device_ragged_layout(
        self,
        verify_lens: torch.Tensor,
        req_idx: torch.Tensor,
        kv_correction: torch.Tensor,
    ) -> None:
        """Install device-selected windows into stable captured buffers."""
        self._validate_ragged_verification()
        if not self.is_ragged_verify:
            raise RuntimeError(
                "device ragged layout requires enabled ragged verification")
        num_contexts = self.num_contexts
        num_rows = self._ragged_num_rows
        self.seq_lens_cuda[num_contexts:self.num_seqs] = verify_lens.to(
            self.seq_lens_cuda.dtype)
        self.row_req_idx_cuda[:num_rows] = req_idx
        self.row_kv_correction_cuda[:num_rows] = kv_correction
        attn_row_start = num_contexts
        attn_row_end = attn_row_start + num_rows
        self.attn_row_req_idx_cuda[
            attn_row_start:attn_row_end] = req_idx + num_contexts
        self.attn_row_kv_correction_cuda[
            attn_row_start:attn_row_end] = kv_correction
        self.refresh_token_major_block_table()

    def token_major_gen_view(self) -> Optional[TokenMajorGenView]:
        """The token-major generation presentation, or None.

        None unless this step verifies a ragged batch.
        """
        num_rows = self._attn_num_rows
        if not self.is_ragged_verify or num_rows <= 0:
            return None
        return TokenMajorGenView(
            num_rows=num_rows,
            sequence_length=self.attn_row_kv_lens_cuda[:num_rows],
            host_past_key_value_lengths=self.attn_row_kv_lens_host[:num_rows],
            host_context_lengths=self.attn_row_prompt_lens_cpu[:num_rows],
            prompt_lens_cuda=self.attn_row_prompt_lens_cuda[:num_rows],
            host_request_types=self.attn_row_request_types_host[:num_rows],
            kv_cache_block_offsets=self.attn_row_block_offsets[:, :num_rows],
            max_num_rows=self.attn_row_kv_lens_cuda.shape[0],
        )

    def ragged_row_kv_lens(self, num_tokens: int) -> Optional[torch.Tensor]:
        if not self.is_ragged_verify:
            return None
        assert num_tokens == self._ragged_num_rows, (
            f"ragged row count moved between prepare ({self._ragged_num_rows}) "
            f"and forward ({num_tokens})")
        return self.row_kv_lens_cuda[:num_tokens]

    def ragged_uniform_rows(self,
                            width: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Row maps between a ragged step's generation rows and a uniform layout.

        Generation request ``i`` owns ``n_i`` contiguous packed rows,
        ``1 <= n_i <= width``. Returns ``(source_rows, kept_rows)``, both
        counted from the first generation row: ``source_rows[i * width + j]``
        is the packed row that row ``j`` of request ``i`` reads in a layout of
        ``width`` rows per request (its own for ``j < n_i``, the request's last
        one past that), and ``kept_rows[r]`` is the uniform-layout row of
        packed row ``r``. A layer that only runs uniform groups pads a ragged
        step through the first map and returns its rows through the second.

        The windows differ between replays of one captured graph, so the maps
        are computed on device from the persistent row buffers, once per step.
        """
        num_gens = self.num_generations
        num_rows = self._ragged_num_rows
        assert num_gens <= num_rows <= num_gens * width <= (
            self.ragged_uniform_source_rows.shape[0]), (
                f"ragged step: {num_rows} rows for {num_gens} requests of at "
                f"most {width} rows")
        source_rows = self.ragged_uniform_source_rows[:num_gens * width]
        kept_rows = self.ragged_uniform_kept_rows[:num_rows]
        if self._ragged_uniform_rows_width != width:
            lens = self.seq_lens_cuda[self.num_contexts:self.num_seqs]
            ends = torch.cumsum(lens, 0, dtype=torch.long)
            starts = ends - lens
            steps = torch.arange(width, device=lens.device)
            torch.minimum(starts.unsqueeze(1) + steps,
                          ends.unsqueeze(1) - 1,
                          out=source_rows.view(num_gens, width))
            requests = self.row_req_idx_cuda[:num_rows]
            rows = torch.arange(num_rows, device=lens.device)
            torch.add(requests * width,
                      rows - starts.index_select(0, requests),
                      out=kept_rows)
            self._ragged_uniform_rows_width = width
        return source_rows, kept_rows

    @contextlib.contextmanager
    def presented_token_major(
            self, view: Optional[TokenMajorGenView]) -> Iterator[None]:
        """Temporarily present the generation half as one row per query token.

        The MLA rope and the dense and sparse MLA generation ops learn their
        sequence count from ``host_context_lengths.size(0)`` and then require
        the query tokens to divide evenly across it. A ragged batch does not
        divide. Swapping in per-token views for the duration of those calls
        makes the division trivial (seq_len == 1) and satisfies their asserts
        rather than weakening them.

        Scoped deliberately: ``num_seqs`` is read as a *request* count almost
        everywhere else -- spec workers sizing acceptance rectangles, the
        KV-length correction under the overlap scheduler, the indexer's own
        metadata -- so the token-major rows must never outlive these two calls.
        """
        if view is None:
            yield
            return
        saved = (self.kv_lens_cuda_runtime, self.kv_lens_runtime,
                 self.prompt_lens_cpu_runtime, self.kv_cache_block_offsets,
                 self.max_num_requests, self.prompt_lens_cuda_runtime,
                 self.host_request_types_runtime, self._num_generations,
                 self.max_num_sequences)
        try:
            self.kv_lens_cuda_runtime = view.sequence_length
            self.kv_lens_runtime = view.host_past_key_value_lengths
            self.prompt_lens_cpu_runtime = view.host_context_lengths
            self.kv_cache_block_offsets = view.kv_cache_block_offsets
            # The multi-CTA-KV counter and generation workspace must cover
            # token rows, which can outnumber requests. Use the static row
            # ceiling so the allocation remains stable across steps.
            self.max_num_requests = view.max_num_rows
            self.max_num_sequences = view.max_num_rows
            # Phased FMHA reads this count directly. Its public setter calls
            # on_update(), which would recompute the request count from seq_lens.
            self._num_generations = view.num_rows - self.num_contexts
            # Every runtime view has to agree on batch_size with
            # kv_lens_cuda_runtime, and the op reads request_types over all of
            # num_seqs -- both are the row count here, not the request count.
            self.prompt_lens_cuda_runtime = view.prompt_lens_cuda
            self.host_request_types_runtime = view.host_request_types
            yield
        finally:
            (self.kv_lens_cuda_runtime, self.kv_lens_runtime,
             self.prompt_lens_cpu_runtime, self.kv_cache_block_offsets,
             self.max_num_requests, self.prompt_lens_cuda_runtime,
             self.host_request_types_runtime, self._num_generations,
             self.max_num_sequences) = saved

    def _upload_to_device(self, key: str, destination: torch.Tensor,
                          value: torch.Tensor, engine_staging: bool) -> bool:
        """Copy host ``value`` into ``destination`` through the runner's uploader, unless the
        engine stages this copy itself (``engine_staging``) or no uploader is set: then False."""
        if self.host_uploader is None or engine_staging:
            return False
        self.host_uploader.upload(key, value, destination)
        return True

    def _upload_prompt_lens_h2d(self) -> None:
        if device_copy.current() is not None:
            # The model declares a copy plan, which owns the engine's copies. Never
            # skipped: CUDA graph metadata of every graph key takes this buffer from
            # one pool, so no host record proves its device contents.
            device_copy.copy(CopySite.ATTN_PROMPT_LENS,
                             self.prompt_lens_cuda[:self.num_seqs],
                             self.prompt_lens_cpu[:self.num_seqs])
        elif not self._upload_to_device(
                "prompt_lens", self.prompt_lens_cuda[:self.num_seqs],
                self.prompt_lens_cpu[:self.num_seqs], h2d_cache.enabled()):
            copy_h2d_pool_shared(self.prompt_lens_cuda[:self.num_seqs],
                                 self.prompt_lens_cpu[:self.num_seqs],
                                 pack=True)

    def _upload_kv_lens_h2d(self, kv_lens: torch.Tensor) -> None:
        if device_copy.current() is not None:
            device_copy.copy(CopySite.ATTN_KV_LENS,
                             self.kv_lens_cuda[:self.num_seqs],
                             maybe_pin_memory(kv_lens[:self.num_seqs]))
        elif not self._upload_to_device(
                "kv_lens", self.kv_lens_cuda[:self.num_seqs],
                kv_lens[:self.num_seqs], step_inputs.is_open()):
            step_inputs.copy_(self.kv_lens_cuda[:self.num_seqs],
                              maybe_pin_memory(kv_lens[:self.num_seqs]))

    def _get_native_host_views(
        self,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Return cached CPU NumPy views of the four host length output buffers."""
        prompt_t = self.prompt_lens_cpu
        kv_t = self.kv_lens
        totals_t = self.host_total_kv_lens
        types_t = self.host_request_types
        cached = getattr(self, "_native_host_views", None)
        if (cached is not None and cached[0][0] is prompt_t
                and cached[0][1] is kv_t and cached[0][2] is totals_t
                and cached[0][3] is types_t):
            return cached[1]
        if (prompt_t.device.type != "cpu" or kv_t.device.type != "cpu"
                or totals_t.device.type != "cpu"
                or types_t.device.type != "cpu"):
            return None
        views = (
            prompt_t.numpy(),
            kv_t.numpy(),
            totals_t.numpy(),
            types_t.numpy(),
        )
        self._native_host_views = ((prompt_t, kv_t, totals_t, types_t), views)
        return views

    def _try_native_host_lengths(self) -> Optional[Tuple[int, torch.Tensor]]:
        """Compute per-sequence host length buffers via native ``host_prep.host_lengths``.

        Returns ``(max_kv_len, kv_lens)`` on success, or ``None`` with all host
        outputs untouched when any precondition fails so the PyTorch path runs.
        """
        if not self._native_host_lengths:
            return None
        global _CSA2_HOST_PREP
        host_prep = _CSA2_HOST_PREP
        if host_prep is None:
            from .sparse.csa2 import host_prep as _host_prep
            _CSA2_HOST_PREP = _host_prep
            host_prep = _host_prep
        num_seqs = self.num_seqs
        kv_cache_params = self.kv_cache_params
        seq_lens_kv = self.seq_lens_kv
        if (self.kv_cache_manager is None or kv_cache_params is None
                or not kv_cache_params.use_cache or self.enable_flash_mla
                or self.enable_helix or self.fp4_mla_state is not None
                or num_seqs == 0 or seq_lens_kv is None
                or seq_lens_kv.device.type != "cpu"
                or seq_lens_kv.dtype != torch.int32
                or not host_prep.available()):
            return None
        views = self._get_native_host_views()
        if views is None:
            return None
        prompt_lens = self.prompt_lens
        cached = kv_cache_params.num_cached_tokens_per_seq
        if isinstance(prompt_lens, torch.Tensor):
            if (prompt_lens.device.type != "cpu" or prompt_lens.ndim != 1
                    or prompt_lens.dtype not in (torch.int32, torch.int64)):
                return None
            prompt_lens = prompt_lens.numpy()
        if isinstance(cached, torch.Tensor):
            if (cached.device.type != "cpu" or cached.ndim != 1
                    or cached.dtype not in (torch.int32, torch.int64)):
                return None
            cached = cached.numpy()
        if (not isinstance(prompt_lens, (list, tuple, np.ndarray))
                or not isinstance(cached, (list, tuple, np.ndarray)) or
            (isinstance(prompt_lens, np.ndarray) and prompt_lens.ndim != 1)
                or (isinstance(cached, np.ndarray) and cached.ndim != 1)
                or len(prompt_lens) != num_seqs or len(cached) != num_seqs):
            return None
        out_prompt, out_host_kv, out_totals, out_request_types = views
        kv = np.empty(num_seqs, dtype=np.int32)
        max_kv_len = host_prep.host_lengths(
            prompt_lens,
            cached,
            seq_lens_kv.numpy(),
            self.num_contexts,
            kv_cache_params.num_extra_kv_tokens,
            out_prompt,
            kv,
            out_host_kv,
            out_totals,
            out_request_types,
        )
        if max_kv_len is None:
            return None
        return max_kv_len, torch.from_numpy(kv)

    def prepare(self) -> None:
        super().prepare()
        self.context_plan = None
        self.fmha_step_caches = {}
        # Recomputed on first use this iteration; see mla_prepare_scheduler_buffers.
        self._invalidate_mla_scheduler_buffers()
        self._steady_block_table_keys = (None, None)
        self._prepared_full_block_offsets = False
        extra_attrs = get_model_extra_attrs()
        # If model extra attrs is set, attention_metadata is setup in executor.
        if extra_attrs is None:
            get_global_attrs().attention_metadata = weakref.ref(self)
        if self.kv_cache_manager is None:
            # Convert the attention metadata to a TRT-LLM no cache attention metadata.
            assert self.kv_cache_manager is None, "no cache attention should not have KV cache manager"
            assert self._max_seq_len_storage is not None, "max_seq_len should be set for no cache attention"

            # setting kv cache params
            self.kv_cache_params = KVCacheParams(use_cache=False, )

            # trtllm attn metadata prepare() requires this
            self.prompt_lens = self.context_lens

            self.kv_cache_block_offsets = None
            self.block_ids_per_seq = None

        native_lengths = self._try_native_host_lengths()
        max_kv_len = None
        if native_lengths is not None:
            max_kv_len, kv_lens = native_lengths
            self._upload_prompt_lens_h2d()
            self._upload_kv_lens_h2d(kv_lens)
            if self.enable_context_mla_with_cached_kv:
                cached_token_lens = torch.tensor(
                    self.kv_cache_params.num_cached_tokens_per_seq,
                    dtype=torch.int,
                    device='cpu',
                )
                self._prepare_helix_context_slots(cached_token_lens)
                self.prepare_context_mla_with_cached_kv(cached_token_lens,
                                                        kv_lens)
            else:
                self.helix_context_local_slots = None
        else:
            prompt_lens = torch.as_tensor(
                self.prompt_lens,
                dtype=torch.int,
                device='cpu',
            )
            self.prompt_lens_cpu[:self.num_seqs].copy_(prompt_lens)
            self._upload_prompt_lens_h2d()

            # number of tokens in the kv cache for each sequence in the batch
            kv_cache_params = self.kv_cache_params
            cached_token_lens = torch.tensor(
                kv_cache_params.num_cached_tokens_per_seq,
                dtype=torch.int,
                device='cpu',
            ) if (kv_cache_params is not None
                  and kv_cache_params.use_cache) else None

            self._prepare_helix_context_slots(cached_token_lens)

            if self.enable_flash_mla:
                self.prepare_flash_mla()

            # number of tokens needed in the kv cache for each sequence after the next pass.
            if self.enable_helix:
                # If helix is inactive, attend to the previously cached tokens only.
                assert cached_token_lens is not None, "cached_token_lens should be set for helix"
                # The helix per-sequence buffers are GENERATION-relative: the
                # packing loops in model_engine append only for extend and plain
                # generation rows, so update_helix_param writes exactly
                # [0, num_generations). Every device consumer indexes them the
                # same way (the MLA rope generation kernel, the XQA preprocessing
                # kernels, the FP4 MLA generation kernel), so the host read cannot
                # slice them from 0 against a contexts-first cached_token_lens:
                # that both shifts every pairing by num_contexts and reads past
                # the written region, which for helix_is_inactive_rank_cpu is
                # uninitialized memory. Pair them with the generation slice of the
                # batch-indexed tensors instead.
                num_gen = self.num_generations
                gen = slice(self.num_contexts, self.num_seqs)
                # Context rows are not part of a verify group and are not packed
                # into the helix buffers at all; they append every one of their
                # tokens, exactly like the non-helix path below.
                kv_lens = cached_token_lens + self.seq_lens_kv
                if self._helix_spec_tokens_valid:
                    # Speculative verify groups: a group may straddle a page
                    # boundary, so ownership of this step's new tokens is a
                    # per-sequence COUNT, not a boolean. Provisional host values;
                    # recompute_helix_spec_buffers overrides the device copy
                    # after the overlap correction.
                    kv_lens[gen] = (cached_token_lens[gen] +
                                    self.helix_owned_new_tokens_cpu[:num_gen])
                else:
                    inactive_rank = self.helix_is_inactive_rank_cpu[:num_gen]
                    kv_lens[gen] = torch.where(inactive_rank,
                                               cached_token_lens[gen],
                                               kv_lens[gen])
            else:
                kv_lens = cached_token_lens + \
                    self.seq_lens_kv if cached_token_lens is not None else self.seq_lens_kv

            # self.kv_lens is the valid kv cache length, while the self.kv_lens_cuda is
            # the sequence length including the cached tokens and the input tokens.
            self.kv_lens[:self.num_seqs].copy_(
                kv_lens + self.kv_cache_params.num_extra_kv_tokens)
            self._upload_kv_lens_h2d(kv_lens)
            # total kv lens for context requests and generation requests, without extra tokens
            self.host_total_kv_lens[0] = kv_lens[:self.num_contexts].sum().item(
            )
            self.host_total_kv_lens[1] = kv_lens[self.num_contexts:self.
                                                 num_seqs].sum().item()
            self.host_request_types[:self.num_contexts].fill_(0)
            self.host_request_types[self.num_contexts:self.num_seqs].fill_(1)

            # prepare for kv cache reuse/chunked context in MLA
            if self.enable_context_mla_with_cached_kv:
                self.prepare_context_mla_with_cached_kv(cached_token_lens,
                                                        kv_lens)

        # kv block offsets
        assert self.request_ids is not None
        if self.kv_cache_manager is not None:
            if max_kv_len is None:
                max_kv_len = int(self.kv_lens[:self.num_seqs].max())
            assert max_kv_len <= self.kv_cache_manager.max_seq_len, (
                f"The max KV cache length of input sequences ({max_kv_len}) "
                f"exceeds the KV cache manager's maximum supported length "
                f"({self.kv_cache_manager.max_seq_len}).")

            # On the non-speculative path the host kv_lens snapshot bounds
            # every block-table access, so the staged/H2D width can be capped
            # at the batch's maximum instead of max_seq_len's worth of
            # columns. Speculative decoding must stage the full width:
            # its kernels dereference block columns a host-derived cap would
            # leave unstaged (uninitialized in this buffer).
            max_blocks = None
            if (not self._generation_block_offsets_need_capacity()
                    and self.kv_cache_manager.tokens_per_block):
                max_blocks = ceil_div(max_kv_len,
                                      self.kv_cache_manager.tokens_per_block)
            self.kv_cache_manager.copy_batch_block_offsets(
                self.kv_cache_block_offsets,
                self.request_ids,
                self.beam_width,
                self.num_contexts,
                self.num_seqs,
                max_blocks=max_blocks)

            # Also prepare draft KV cache block offsets if draft_kv_cache_manager exists
            if self.draft_kv_cache_manager is not None:
                # Use the wrapper method which works for both V1 and V2
                self.draft_kv_cache_manager.copy_batch_block_offsets(
                    self.draft_kv_cache_block_offsets,
                    self.request_ids,
                    self.beam_width,
                    self.num_contexts,
                    self.num_seqs,
                    max_blocks=max_blocks)
            self._prepared_full_block_offsets = max_blocks is None

            # Build per-locality-domain block offsets for fork-join attention.
            if self.locality_domain_enabled:
                self._ensure_locality_domain_workspaces()
                num_locality_domains = self.kv_cache_manager.num_locality_domains

                if not hasattr(self, '_locality_domain_host_total_kv_lens_buf'):
                    self._locality_domain_host_total_kv_lens_buf = [
                        torch.zeros(2, dtype=torch.int, device='cpu')
                        for _ in range(num_locality_domains)
                    ]

                self.locality_domain_kv_cache_block_offsets = (
                    self.build_locality_domain_block_offsets(
                        self.kv_cache_block_offsets,
                        '_locality_domain_block_offsets_buf'))

                if (self.draft_kv_cache_manager is not None and getattr(
                        self.draft_kv_cache_manager, 'fork_join_attn', False)):
                    self.draft_locality_domain_kv_cache_block_offsets = (
                        self.build_locality_domain_block_offsets(
                            self.draft_kv_cache_block_offsets,
                            '_draft_locality_domain_block_offsets_buf'))

                num_ctx = self.num_contexts
                for locality_domain_idx in range(num_locality_domains):
                    ctx_start = self.locality_domain_ctx_req_splits[
                        locality_domain_idx]
                    ctx_end = self.locality_domain_ctx_req_splits[
                        locality_domain_idx + 1]
                    gen_start = num_ctx + self.locality_domain_gen_req_splits[
                        locality_domain_idx]
                    gen_end = num_ctx + self.locality_domain_gen_req_splits[
                        locality_domain_idx + 1]
                    num_ctx_reqs = ctx_end - ctx_start
                    num_gen_reqs = gen_end - gen_start

                    if self.is_cuda_graph:
                        # CUDA graph capture bakes host-side launch scalars into
                        # thop.attention. Use conservative per-domain bounds so a graph
                        # captured for one decode length can replay for later, longer
                        # decode steps with the same request split.
                        ctx_total_kv_length = self.max_seq_len * num_ctx_reqs
                        gen_total_kv_length = self.max_seq_len * num_gen_reqs
                    else:
                        ctx_total_kv_length = (
                            kv_lens[ctx_start:ctx_end].sum().item()
                            if num_ctx_reqs > 0 else 0)
                        gen_total_kv_length = (
                            kv_lens[gen_start:gen_end].sum().item()
                            if num_gen_reqs > 0 else 0)
                    buf = self._locality_domain_host_total_kv_lens_buf[
                        locality_domain_idx]
                    buf[0] = ctx_total_kv_length
                    buf[1] = gen_total_kv_length

                self.locality_domain_mla_gen_state = [None
                                                      ] * num_locality_domains

        # Don't pass self.kv_lens as kv_lens here because it includes extra
        # tokens. Use the actual KV length (without extra tokens) for
        # kv_lens_runtime, which becomes host_past_key_value_lengths and
        # eventually mMaxSeqLenKv.
        if self.fp4_mla_state is not None:
            # FP4 MLA needs the per-forward append lengths rather than the
            # original prompt lengths. Context scratch-cache metadata and MTP
            # generation both consume these runtime views.
            kv_lens_runtime = kv_lens[:self.num_seqs]
            prompt_lens_cuda_runtime = self.seq_lens_kv_cuda[:self.num_seqs]
            prompt_lens_cpu_runtime = self.seq_lens_kv[:self.num_seqs]
        else:
            kv_lens_runtime = kv_lens[:self.num_seqs]
            prompt_lens_cuda_runtime = self.prompt_lens_cuda[:self.num_seqs]
            prompt_lens_cpu_runtime = self.prompt_lens_cpu[:self.num_seqs]
        # Under locality-domain CUDA graphs, host-side launch scalars are captured per
        # sub-call, so use conservative bounds while keeping the device sequence
        # tensors and prompt lengths actual.
        if self.is_cuda_graph and self.locality_domain_enabled:
            kv_lens_runtime = torch.full_like(kv_lens[:self.num_seqs],
                                              self.max_seq_len)
        self._bind_runtime_views(
            kv_lens_cuda=self.kv_lens_cuda[:self.num_seqs],
            kv_lens=kv_lens_runtime,
            prompt_lens_cuda=prompt_lens_cuda_runtime,
            prompt_lens_cpu=prompt_lens_cpu_runtime,
            host_request_types=self.host_request_types[:self.num_seqs],
        )

        # Per-step host planning of the opt-in wide-beam generation library.
        # It must run here, ahead of every forward of the step, so that under
        # CUDA graphs it precedes both capture and replay.
        # Also runs for single-beam steps, where it only drops the previous step's plan.
        if self.beam_shared_prefix_enabled:
            from .fmha.beam_shared_prefix import plan_step
            plan_step(self)

        if self.fp4_mla_state is not None:
            self.fp4_mla_state.prepare(self, kv_lens)

        if self._has_mixed_precision_staging():
            # Native BF16 paged-context FMHA reads 32-token pages.
            self.prepare_mixed_precision_kv(
                "HND", min(self.kv_cache_manager.tokens_per_block, 32))
        self._fill_mixed_precision_high_block_tables()

        if self.is_ragged_verify and self.uses_base_ragged_row_hooks:
            # The rows expand the block offsets staged above, and their causal
            # extents start from the KV lengths without the extra tokens.
            self._validate_ragged_verification()
            assert not self.is_spec_decoding_enabled, (
                "ragged verification requires dense spec-decoding metadata to be disabled"
            )
            row_kv_lens = self._prepare_device_window_kv_lens(kv_lens)
            self._prepare_ragged_row_kv_lens(row_kv_lens)
            self._prepare_token_major_gen_rows(row_kv_lens)

        # Refresh FMHA plans before forward, including CUDA graph capture and replay.
        for fmha_cls in step_planning_fmha_lib_classes():
            fmha_cls.plan_step(self)

    @property
    def redirects_mixed_precision_block_offsets(self) -> bool:
        """Dense attention: the block offsets of held blocks point at the high layer's blocks."""
        return (self.mixed_precision_high_block_table is not None
                and self.mixed_precision_block_offsets_redirect)

    def _create_mixed_precision_high_block_tables(self, buffers,
                                                  capture_graph: bool) -> None:
        """Allocate the high page tables and, for dense attention, the block-offset copies."""
        (self.mixed_precision_high_block_table,
         self.mixed_precision_low_block_offsets) = (
             self._new_mixed_precision_high_block_tables(
                 self.kv_cache_manager, "", buffers, capture_graph))
        (self.draft_mixed_precision_high_block_table,
         self.draft_mixed_precision_low_block_offsets) = (
             self._new_mixed_precision_high_block_tables(
                 self.draft_kv_cache_manager, "draft_", buffers, capture_graph))

    def _new_mixed_precision_high_block_tables(
        self, manager, cache_prefix: str, buffers, capture_graph: bool
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """The high page table and block-offset copy of one manager; None where it takes none."""
        if not getattr(manager, "mixed_precision_high_layers", None):
            return None, None  # no manager, or no mixed precision
        redirect_block_offsets = self.mixed_precision_block_offsets_redirect
        if redirect_block_offsets and not manager.mixed_precision_high_layer_offsets:
            return None, None  # NVFP4 history: dense attention runs on the staging copy
        if redirect_block_offsets and manager._use_per_layer_page_tables:
            raise NotImplementedError(
                "The cold-page first/last-N window needs one block-offset "
                "table per pool")
        high_table = self.get_empty(
            buffers,
            [self.max_num_sequences, manager.max_blocks_per_seq],
            cache_name=cache_prefix + "mixed_precision_high_block_table",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        if not redirect_block_offsets:
            return high_table, None
        low_block_offsets = self.get_empty(
            buffers,
            [
                manager.num_attention_op_pools, self.max_num_sequences, 2,
                manager.max_blocks_per_seq
            ],
            cache_name=cache_prefix + "mixed_precision_low_block_offsets",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        return high_table, low_block_offsets

    def _fill_mixed_precision_high_block_table(
            self, manager, high_layer: int, high_table: torch.Tensor) -> None:
        """Refresh a high page table over its full width; the draft loop writes past this step."""
        host_table = torch.full((self.num_seqs, high_table.shape[1]),
                                -1,
                                dtype=torch.int32,
                                pin_memory=prefer_pinned())
        manager._fill_page_table(high_layer, self.request_ids,
                                 host_table.numpy())
        high_table[:self.num_seqs].copy_(host_table, non_blocking=True)

    def _fill_mixed_precision_high_block_tables(self) -> None:
        """Refresh the high page tables; dense attention also points held blocks at the high layer's blocks."""
        num_seqs = self.num_seqs
        for manager, high_table, low_offsets, block_offsets in (
            (self.kv_cache_manager, self.mixed_precision_high_block_table,
             self.mixed_precision_low_block_offsets,
             self.kv_cache_block_offsets),
            (self.draft_kv_cache_manager,
             self.draft_mixed_precision_high_block_table,
             self.draft_mixed_precision_low_block_offsets,
             self.draft_kv_cache_block_offsets),
        ):
            if high_table is None:
                continue
            # All layers share one mixed-precision high pool, so one table serves them all.
            self._fill_mixed_precision_high_block_table(
                manager,
                next(iter(manager.mixed_precision_high_layers.values())),
                high_table)
            if low_offsets is None:
                continue
            low_offsets[:, :num_seqs].copy_(block_offsets[:, :num_seqs])
            # A block is held when the high page table has a page for it.
            held_blocks = high_table[:num_seqs] >= 0
            for pool_id, high_block_delta in manager.mixed_precision_high_block_deltas.items(
            ):
                if high_block_delta is None:
                    raise NotImplementedError(
                        "The cold-page first/last-N window needs every mixed-precision "
                        "high layer of a pool at the same block distance from its layer"
                    )
                # Point the held blocks of this pool at the high layer's blocks, K and V.
                pool_block_offsets = block_offsets[pool_id, :num_seqs]
                high_block_offsets = high_table[:num_seqs] * manager.kv_factor + high_block_delta
                torch.where(held_blocks,
                            high_block_offsets,
                            pool_block_offsets[:, 0],
                            out=pool_block_offsets[:, 0])
                if manager.kv_factor == 2:
                    torch.where(held_blocks,
                                high_block_offsets +
                                int(manager.kv_offset[pool_id]),
                                pool_block_offsets[:, 1],
                                out=pool_block_offsets[:, 1])

    def _on_mixed_precision_kv_prepared(self, view) -> None:
        """Lay out the staging pages as TRTLLM block offsets for this batch."""
        batch = len(view.page_counts)
        # Filled with numpy on a pinned host table: per-step torch CPU ops
        # each open an OpenMP parallel region, which stalls on a busy host.
        host = torch.full((1, batch, 2, view.max_blocks_per_seq),
                          -1,
                          dtype=torch.int32,
                          pin_memory=prefer_pinned())
        table = host.numpy()
        for row, (start,
                  count) in enumerate(zip(view.page_starts, view.page_counts)):
            pages = np.arange(start, start + count,
                              dtype=np.int32) * view.kv_factor
            table[0, row, 0, :count] = pages
            table[0, row, 1, :count] = pages + view.kv_factor - 1
        block_offsets = view.buffers.get_buffer(
            (1, view.rows, 2, view.max_blocks_per_seq),
            torch.int32,
            f"{view.name}_block_offsets",
            self.is_cuda_graph,
        )[:, :batch]
        block_offsets.copy_(host, non_blocking=True)
        # Swapped in for kv_cache_block_offsets while a mixed-precision layer runs.
        view.block_offsets = block_offsets

    def _swap_mixed_precision_kv(self, view) -> tuple:
        """Also point the block offsets at the staging pages."""
        saved = (*super()._swap_mixed_precision_kv(view),
                 self.kv_cache_block_offsets)
        self.kv_cache_block_offsets = view.block_offsets
        return saved

    def _restore_mixed_precision_kv(self, saved: tuple) -> None:
        """Undo _swap_mixed_precision_kv, block offsets included."""
        super()._restore_mixed_precision_kv(saved[:2])
        self.kv_cache_block_offsets = saved[2]

    def _layer_takes_mixed_precision(self, layer_idx: int) -> bool:
        """Whether this attention layer has a mixed-precision high layer in the current manager."""
        manager = self.kv_cache_manager
        return manager.layer_offsets[
            layer_idx] in manager.mixed_precision_high_layers

    @contextlib.contextmanager
    def mixed_precision_kv_staging(self, layer_idx: int):
        """Cold-page first/last-N mixed precision: a layer that takes it reads through its
        redirected block offsets and copies the step's new rows back afterwards; a layer that
        does not (a sliding-window layer, for example) runs untouched."""
        if not self.redirects_mixed_precision_block_offsets:
            with super().mixed_precision_kv_staging(layer_idx):
                yield
            return
        if not self._layer_takes_mixed_precision(layer_idx):
            yield
            return
        yield
        store_mixed_precision_low_rows(self, layer_idx)

    def prepare_encoder_decoder_from_precomputed_lengths(
            self, prompt_lens: torch.Tensor, kv_lens: torch.Tensor,
            context_kv_tokens: int, generation_kv_tokens: int,
            max_kv_len: int) -> None:
        """Prepare encoder-decoder attention from precomputed lengths."""
        super().prepare()
        extra_attrs = get_model_extra_attrs()
        if extra_attrs is None:
            get_global_attrs().attention_metadata = weakref.ref(self)

        assert self.kv_cache_manager is not None
        assert self.draft_kv_cache_manager is None
        assert not self.is_spec_decoding_enabled
        assert self.kv_cache_params.num_extra_kv_tokens == 0
        assert not self.enable_flash_mla
        assert not self.enable_helix
        assert not self.enable_context_mla_with_cached_kv
        assert self.request_ids is not None
        assert max_kv_len <= self.kv_cache_manager.max_seq_len, (
            f"The max KV cache length of input sequences ({max_kv_len}) "
            "exceeds the KV cache manager's maximum supported length "
            f"({self.kv_cache_manager.max_seq_len}).")

        num_seqs = self.num_seqs
        if device_copy.current() is not None:
            device_copy.copy(CopySite.ATTN_PROMPT_LENS,
                             self.prompt_lens_cuda[:num_seqs], prompt_lens)
        else:
            copy_h2d_pool_shared(self.prompt_lens_cuda[:num_seqs], prompt_lens)
        self.kv_lens_cuda[:num_seqs].copy_(kv_lens, non_blocking=True)
        self.host_total_kv_lens[0] = context_kv_tokens
        self.host_total_kv_lens[1] = generation_kv_tokens
        self.host_request_types[:self.num_contexts].fill_(0)
        self.host_request_types[self.num_contexts:num_seqs].fill_(1)

        max_blocks = None
        if self.kv_cache_manager.tokens_per_block:
            max_blocks = ceil_div(max_kv_len,
                                  self.kv_cache_manager.tokens_per_block)
        self.kv_cache_manager.copy_batch_block_offsets(
            self.kv_cache_block_offsets,
            self.request_ids,
            self.beam_width,
            self.num_contexts,
            num_seqs,
            max_blocks=max_blocks)
        self._bind_runtime_views(
            kv_lens_cuda=self.kv_lens_cuda[:num_seqs],
            kv_lens=kv_lens,
            prompt_lens_cuda=self.prompt_lens_cuda[:num_seqs],
            prompt_lens_cpu=prompt_lens,
            host_request_types=self.host_request_types[:num_seqs],
        )

    def _generation_block_offsets_need_capacity(self) -> bool:
        """Whether generation block-offset rows need their configured capacity."""
        return (self.draft_kv_cache_manager is not None
                or self.is_spec_decoding_enabled
                or bool(self.kv_cache_params.num_extra_kv_tokens)
                or (self.runtime_features is not None
                    and self.runtime_features.has_speculative_draft_tokens))

    @property
    def supports_steady_decode_step(self) -> bool:
        """Whether prepare_steady_decode_step may stand in for this metadata's prepare()."""
        return (type(self).prepare is TrtllmAttentionMetadata.prepare
                and self._steady_decode_config_supported())

    def _steady_decode_config_supported(self) -> bool:
        """Whether the common prepare() needs no host state beyond the KV lengths and
        block offsets (no FlashMLA, helix, cached-KV context MLA, FP4 MLA,
        mixed-precision KV, full generation page table or FMHA step plan)."""
        return (self.kv_cache_manager is not None and not self.enable_flash_mla
                and not self.enable_helix
                and not self.enable_context_mla_with_cached_kv
                and self.fp4_mla_state is None
                and not self._has_mixed_precision_staging()
                and self.mixed_precision_high_block_table is None
                and not self.kv_cache_params.use_full_generation_page_table
                # No enabled FMHA library plans steps in prepare().
                and not step_planning_fmha_lib_classes())

    def key_prepared_block_offsets(self) -> None:
        """Key the block offsets the last prepare() copied, so that the next prepare_steady_decode_step skips
        its copy while they are unchanged. A no-op unless that prepare() copied the full table width."""
        if not self._prepared_full_block_offsets:
            return
        keys = []
        for manager in (self.kv_cache_manager, self.draft_kv_cache_manager):
            keys.append(None if manager is None else manager.
                        batch_block_table_key(self.request_ids))
        self._steady_block_table_keys = tuple(keys)

    def prepare_steady_decode_step(
            self,
            kv_lens: List[int],
            prompt_lens: Optional[List[int]] = None) -> None:
        """prepare() of a generation-only step that runs the batch of the previous prepare() one step later.

        Requires supports_steady_decode_step, the same request types and beam width as that prepare() and, without
        ``prompt_lens``, its requests; kv_lens_cuda[:num_seqs] already holds the new lengths on the device. Sets
        the host state that follows from ``kv_lens`` (KV lengths without the extra speculative tokens) and copies
        the block offsets of a KV cache manager only when its batch_block_table_key changed. Speculative decoding
        copies the full table width (max_blocks None), as prepare() does. With ``prompt_lens``, other requests
        took the rows: prompt_lens_cuda[:num_seqs] already holds their prompt lengths too.
        """
        AttentionMetadata.prepare(self)
        self._invalidate_mla_scheduler_buffers()
        if get_model_extra_attrs() is None:
            get_global_attrs().attention_metadata = weakref.ref(self)
        num_seqs = self.num_seqs
        assert len(kv_lens) == num_seqs and self.num_contexts == 0
        if prompt_lens is not None:
            self.prompt_lens_cpu[:num_seqs].copy_(
                torch.as_tensor(prompt_lens, dtype=torch.int, device='cpu'))
            h2d_cache.forget(self.prompt_lens_cuda)
        num_extra_kv_tokens = self.kv_cache_params.num_extra_kv_tokens
        host_kv_lens = torch.tensor(kv_lens, dtype=torch.int)
        self.kv_lens[:num_seqs].copy_(host_kv_lens + num_extra_kv_tokens)
        self.host_total_kv_lens[0] = 0
        self.host_total_kv_lens[1] = sum(kv_lens)
        max_kv_len = max(kv_lens) + num_extra_kv_tokens
        assert max_kv_len <= self.kv_cache_manager.max_seq_len, (
            f"The max KV cache length of input sequences ({max_kv_len}) "
            f"exceeds the KV cache manager's maximum supported length "
            f"({self.kv_cache_manager.max_seq_len}).")
        keys = []
        for manager, block_offsets, last_key in zip(
            (self.kv_cache_manager, self.draft_kv_cache_manager),
            (self.kv_cache_block_offsets, self.draft_kv_cache_block_offsets),
                self._steady_block_table_keys):
            key = None
            if manager is not None:
                key = manager.batch_block_table_key(self.request_ids)
                if key is None or key != last_key:
                    manager.copy_batch_block_offsets(block_offsets,
                                                     self.request_ids,
                                                     self.beam_width,
                                                     self.num_contexts,
                                                     num_seqs,
                                                     max_blocks=None)
            keys.append(key)
        self._steady_block_table_keys = tuple(keys)
        self._bind_runtime_views(
            kv_lens_cuda=self.kv_lens_cuda[:num_seqs],
            kv_lens=host_kv_lens,
            prompt_lens_cuda=self.prompt_lens_cuda[:num_seqs],
            prompt_lens_cpu=self.prompt_lens_cpu[:num_seqs],
            host_request_types=self.host_request_types[:num_seqs],
        )

    def support_steady_gen_step(self) -> bool:
        """Whether ``prepare_steady_gen_step`` may advance this metadata.

        True for the plain decode configuration whose per-step state is fully
        described by the kv lengths and the KV block table: this class itself
        (the sparse-attention subclasses keep per-step state in their own
        ``prepare()``), no FP4-MLA state, no helix / cross attention / locality
        domains / flash-MLA / MLA cached-kv prefill handling, no mixed-precision
        KV staging or cold-page window (prepare() redirects its block offsets),
        no FMHA step planner, and a KV cache manager with a known block size.
        """
        return (type(self) is TrtllmAttentionMetadata
                and self.fp4_mla_state is None
                and self.kv_cache_manager is not None and getattr(
                    self.kv_cache_manager, 'tokens_per_block', None) is not None
                and not self.enable_helix and not self.has_cross_sub_metadata
                and not getattr(self, 'locality_domain_enabled', False)
                and not self.enable_flash_mla
                and not self.enable_context_mla_with_cached_kv
                and not self._has_mixed_precision_staging()
                and self.mixed_precision_high_block_table is None
                and self.kv_cache_params is not None
                and self.kv_cache_params.use_cache
                and not step_planning_fmha_lib_classes())

    def prepare_steady_gen_step(self, num_real: int, *,
                                refresh_block_offsets: bool) -> None:
        """Advance the state of the last ``prepare()`` by one decode step.

        Valid only right after a ``prepare()`` (or a previous call of this
        method) for a generation-only batch whose first ``num_real`` requests
        each committed exactly one more token and whose remaining rows are
        CUDA-graph padding dummies; ``kv_cache_params`` must already hold
        this step's cached-token counts. Prompt lengths, request types, seq
        lens and request ids are unchanged, so only the kv lengths move (one
        in-place add on host and device instead of a rebuilt tensor and an
        H2D copy). The KV block table is re-staged only when the caller saw a
        real request start a new block (``refresh_block_offsets``); otherwise
        the previously staged prefix still covers every block the kernels
        read. The Mamba metadata, if any, skips its state-index staging the
        same way.
        """
        if self.mamba_metadata:
            self.mamba_metadata.prepare_steady_gen_step(self)
        extra_attrs = get_model_extra_attrs()
        if extra_attrs is None:
            get_global_attrs().attention_metadata = weakref.ref(self)

        num_seqs = self.num_seqs
        self.kv_lens[:num_real].add_(1)
        self.kv_lens_cuda[:num_real].add_(1)
        # prepare() binds kv_lens_runtime (host_past_key_value_lengths in
        # thop.attention, hence max_past_kv_length / mMaxSeqLenKv) to a tensor
        # of its own without the extra kv tokens, not to self.kv_lens: move it
        # with the others or eager attention launches keep the stale bound.
        self.kv_lens_runtime[:num_real].add_(1)
        self.host_total_kv_lens[1] += num_real

        if refresh_block_offsets:
            max_kv_len = int(self.kv_lens[:num_seqs].max())
            spec_active = (self.draft_kv_cache_manager is not None
                           or self.is_spec_decoding_enabled
                           or bool(self.kv_cache_params.num_extra_kv_tokens) or
                           (self.runtime_features is not None and
                            self.runtime_features.has_speculative_draft_tokens))
            max_blocks = None
            if not spec_active and self.kv_cache_manager.tokens_per_block:
                max_blocks = ceil_div(max_kv_len,
                                      self.kv_cache_manager.tokens_per_block)
            self.kv_cache_manager.copy_batch_block_offsets(
                self.kv_cache_block_offsets,
                self.request_ids,
                self.beam_width,
                self.num_contexts,
                num_seqs,
                max_blocks=max_blocks)
            if self.draft_kv_cache_manager is not None:
                self.draft_kv_cache_manager.copy_batch_block_offsets(
                    self.draft_kv_cache_block_offsets,
                    self.request_ids,
                    self.beam_width,
                    self.num_contexts,
                    num_seqs,
                    max_blocks=max_blocks)

    def prepare_encoder_only(self) -> None:
        """Fast path for encoder-only forward (eager + CUDA graph capture)."""
        extra_attrs = get_model_extra_attrs()
        if extra_attrs is None:
            get_global_attrs().attention_metadata = weakref.ref(self)

        # Encoder batches run without a KV cache. The block-offset / block-id
        # attributes default to None (declared as dataclass fields).
        self.kv_cache_params = KVCacheParams(use_cache=False)

        # For encoder batches every request is a context request, so total
        # kv-tokens equals total q-tokens.
        self.host_total_kv_lens[0] = self._num_tokens

        # `host_request_types` is allocated with `torch.empty_like` (not
        # zeroed), and the full `prepare()` is what normally fills it. This
        # fast path skips `prepare()`, so explicitly mark every request as a
        # context request (type 0) here -- otherwise the FMHA reads whatever
        # garbage the buffer happened to hold and may treat a context segment
        # as a generation step.
        n = self.num_seqs
        self.host_request_types[:n].fill_(0)

        # Graph metadata binds these views once per key; eager refreshes them
        # because batch shape can vary between calls.
        if not self.is_cuda_graph:
            self._bind_runtime_views(
                kv_lens_cuda=self._seq_lens_cuda[:n],
                kv_lens=self._seq_lens[:n],
                prompt_lens_cuda=self._seq_lens_cuda[:n],
                prompt_lens_cpu=self._seq_lens[:n],
                host_request_types=self.host_request_types[:n],
            )

    def bind_encoder_cuda_graph_seq_lens(self, seq_lens_host: torch.Tensor,
                                         padded_batch_size: int) -> None:
        """Bind stable seq_lens storage for one encoder CUDA graph key."""
        self._seq_lens = seq_lens_host[:padded_batch_size]
        self._num_contexts = padded_batch_size
        self._num_generations = 0

        self.host_request_types[:padded_batch_size].fill_(0)
        self._bind_runtime_views(
            kv_lens_cuda=self._seq_lens_cuda[:padded_batch_size],
            kv_lens=self._seq_lens,
            prompt_lens_cuda=self._seq_lens_cuda[:padded_batch_size],
            prompt_lens_cpu=self._seq_lens,
            host_request_types=self.host_request_types[:padded_batch_size],
        )
        self.host_total_kv_lens[1] = 0

    def prepare_encoder_cuda_graph_replay(self, seq_lens: List[int],
                                          padded_num_tokens: int) -> None:
        """Update per-replay encoder CUDA graph metadata in-place."""
        self._seq_lens.copy_(torch.tensor(seq_lens, dtype=torch.int))
        self._num_tokens = padded_num_tokens
        self._num_ctx_tokens = padded_num_tokens
        self.host_total_kv_lens[0] = padded_num_tokens

    def prepare_flash_mla(self) -> None:
        self._flash_mla_metadata_valid = False
        # Request-specific fills and H2D copies must happen before replay, not
        # become fixed operations in the captured graph.
        if torch.cuda.is_current_stream_capturing():
            return

        block_ids_per_seq = maybe_pin_memory(
            self.kv_cache_manager.get_block_ids_per_seq(self.request_ids))
        num_blocks = block_ids_per_seq.shape[1]
        self.kv_block_ids_per_seq.fill_(0)
        self.kv_block_ids_per_seq[:self.num_seqs, :num_blocks].copy_(
            block_ids_per_seq, non_blocking=True)
        self.block_ids_per_seq.fill_(0)
        self.block_ids_per_seq[:self.num_generations, :num_blocks].copy_(
            block_ids_per_seq[self.num_contexts:], non_blocking=True)

    def _mla_cached_kv_partition_tokens(self) -> Optional[int]:
        """Cached tokens attended per MLA context partition, or None if unpartitioned.

        Chunked prefill splits the cached prefix by its buffer size. FP4 MLA
        also attends a prefix claimed by block reuse in partitions read back
        from FP4 storage; each partition must fit the FP8 context scratch,
        which holds ``max_num_tokens`` tokens per chunked-prefill buffer.
        """
        features = self.runtime_features
        if features.chunked_prefill:
            return features.chunk_size * features.chunked_prefill_buffer_batch_size
        if self.fp4_mla_state is not None:
            return int(self.max_num_tokens)
        return None

    def pre_process_for_chunked_prefill(
        self,
        chunked_seq_len: torch.Tensor,
        chunked_global_offset: torch.
        Tensor,  # [chunked_loop_num + 1, num_contexts]
        cu_chunked_seq_len: torch.Tensor,
        merge_op_tensor: torch.Tensor,
        max_chunk_len_per_loop: list[int],
        chunked_loop_num: int,
        total_chunk_size: Optional[int] = None,
    ) -> None:
        """
        Pre-process the MLA layer for chunked prefill.
        This method is called before the forward pass to prepare the MLA layer for chunked prefill.
        Each loop attends at most ``total_chunk_size`` cached tokens summed over the
        context requests; it defaults to the chunked-prefill buffer size.
        """
        num_contexts = self.num_contexts
        if total_chunk_size is None:
            chunk_size = self.runtime_features.chunk_size
            chunk_batch_size = self.runtime_features.chunked_prefill_buffer_batch_size
            total_chunk_size = chunk_size * chunk_batch_size
        remain_buffer_len = total_chunk_size
        current_batch_idx = 0
        max_chunk_len_per_loop.clear()
        max_chunk_len = 0
        # cal chunked_seq_len
        for batch_idx in range(num_contexts):
            cached_kv_len = self.kv_cache_params.num_cached_tokens_per_seq[
                batch_idx]
            while cached_kv_len > 0:
                used_buffer_len = min(remain_buffer_len, cached_kv_len)
                chunked_seq_len[current_batch_idx, batch_idx] = used_buffer_len
                max_chunk_len = max(max_chunk_len, used_buffer_len)
                remain_buffer_len -= used_buffer_len
                cached_kv_len -= used_buffer_len
                chunked_global_offset[
                    current_batch_idx + 1, batch_idx] = chunked_global_offset[
                        current_batch_idx,
                        batch_idx] + chunked_seq_len[current_batch_idx,
                                                     batch_idx]
                if remain_buffer_len == 0:
                    current_batch_idx += 1
                    remain_buffer_len = total_chunk_size
                    max_chunk_len_per_loop.append(max_chunk_len)
                    max_chunk_len = 0
        if len(max_chunk_len_per_loop) < chunked_loop_num:
            max_chunk_len_per_loop.append(max_chunk_len)
        assert len(
            max_chunk_len_per_loop
        ) == chunked_loop_num, f"max_chunk_len_per_loop size {len(max_chunk_len_per_loop)} != chunked_loop_num {chunked_loop_num}"
        for loop_idx in range(chunked_loop_num):
            cu_chunked_seq_len[loop_idx, 0] = 0
            torch.cumsum(chunked_seq_len[loop_idx, :num_contexts],
                         dim=0,
                         dtype=torch.int64,
                         out=cu_chunked_seq_len[loop_idx, 1:num_contexts + 1])
            for s in range(num_contexts):
                if chunked_seq_len[loop_idx, s] > 0 and (
                        loop_idx == 0 or chunked_seq_len[loop_idx - 1, s] == 0):
                    merge_op_tensor[loop_idx, s] = 2  # copy only
                elif chunked_seq_len[loop_idx, s] > 0:
                    merge_op_tensor[loop_idx, s] = 1  # merge
                else:
                    merge_op_tensor[loop_idx, s] = 0  # skip

        # set merge op for last attn
        for s in range(num_contexts):
            if self.kv_cache_params.num_cached_tokens_per_seq[s] == 0:
                merge_op_tensor[chunked_loop_num, s] = 2  # copy only
            else:
                merge_op_tensor[chunked_loop_num, s] = 1  # merge

    def _prepare_helix_mla_chunks(self) -> None:
        """Map global history chunks to compact reads on every CP rank."""
        self.helix_mla_chunk_plans = None
        if self.helix_context_local_slots is None:
            return
        mapping = self.kv_cache_manager.mapping
        page = self.kv_cache_manager.tokens_per_block
        offsets = self.host_chunked_global_offset[:-1]
        lengths = self.host_chunked_seq_len[:, :self.num_contexts].to(
            torch.int64)
        local_starts = torch.stack([
            helix_local_len_tensor(offsets, page, mapping.cp_size, rank)
            for rank in range(mapping.cp_size)
        ],
                                   dim=1)
        local_lengths = torch.stack([
            helix_local_len_tensor(offsets + lengths, page, mapping.cp_size,
                                   rank) for rank in range(mapping.cp_size)
        ],
                                    dim=1) - local_starts
        cu_local = torch.nn.functional.pad(local_lengths.cumsum(-1), (1, 0))
        sizes = cu_local[:, :, -1]
        rank_offsets = torch.nn.functional.pad(sizes.cumsum(-1), (1, 0))
        device = self.seq_lens_cuda.device
        device_cu = maybe_pin_memory(cu_local).to(device, non_blocking=True)
        device_starts = maybe_pin_memory(local_starts).to(device,
                                                          non_blocking=True)
        device_rank_offsets = maybe_pin_memory(rank_offsets).to(
            device, non_blocking=True)
        self.helix_mla_chunk_plans = [
            HelixMlaChunkPlan(
                cu_seq_lens=device_cu[loop],
                local_offsets=device_starts[loop],
                rank_offsets=device_rank_offsets[loop],
                rank_sizes=sizes[loop].tolist(),
                max_local_seq_len=local_lengths[loop,
                                                mapping.cp_rank].max().item(),
            ) for loop in range(self.chunked_loop_num)
        ]

    def prepare_context_mla_with_cached_kv(self,
                                           cached_token_lens: torch.Tensor,
                                           kv_lens: torch.Tensor) -> None:
        self.helix_mla_chunk_plans = None
        if self.num_contexts > 0:
            self.num_ctx_cached_tokens = cached_token_lens[:self.
                                                           num_contexts].sum(
                                                           ).item()
            self.max_ctx_cached_token_len = cached_token_lens[:self.
                                                              num_contexts].max(
                                                              ).item()
            self.max_ctx_kv_len = kv_lens[:self.num_contexts].max().item()
            self.max_ctx_seq_len = self.seq_lens[:self.num_contexts].max().item(
            )
            # determine the number of loop
            # currently we assume that the chunk size is the same as the max_num_tokens
            total_chunk_size = self._mla_cached_kv_partition_tokens()
            if total_chunk_size is not None:
                self.chunked_loop_num = math.ceil(self.num_ctx_cached_tokens /
                                                  total_chunk_size)
                self.chunked_seq_len = torch.zeros(
                    (self.chunked_loop_num, self.num_seqs),
                    dtype=torch.int,
                    device='cuda',
                )
                self.host_chunked_seq_len = torch.zeros_like(
                    self.chunked_seq_len,
                    device='cpu',
                    pin_memory=prefer_pinned(),
                )
                self.cu_chunked_seq_len = torch.zeros(
                    (self.chunked_loop_num, self.num_contexts + 1),
                    dtype=torch.int64,
                    device='cuda',
                )
                self.host_cu_chunked_seq_len = torch.zeros_like(
                    self.cu_chunked_seq_len,
                    device='cpu',
                    pin_memory=prefer_pinned(),
                )
                self.chunked_global_offset = torch.zeros(
                    (self.chunked_loop_num + 1, self.num_contexts),
                    dtype=torch.int64,
                    device='cuda',
                )
                self.host_chunked_global_offset = torch.zeros_like(
                    self.chunked_global_offset,
                    device='cpu',
                    pin_memory=prefer_pinned(),
                )
                self.max_chunk_len_per_loop = []
                # For last chunk we use the uncached kv
                self.merge_op_tensor = torch.empty(
                    (self.chunked_loop_num + 1, self.num_contexts),
                    dtype=torch.int64,
                    device='cuda',
                )
                self.host_merge_op_tensor = torch.empty_like(
                    self.merge_op_tensor,
                    device='cpu',
                    pin_memory=prefer_pinned(),
                )

                self.pre_process_for_chunked_prefill(
                    chunked_seq_len=self.host_chunked_seq_len,
                    chunked_global_offset=self.host_chunked_global_offset,
                    cu_chunked_seq_len=self.host_cu_chunked_seq_len,
                    merge_op_tensor=self.host_merge_op_tensor,
                    max_chunk_len_per_loop=self.max_chunk_len_per_loop,
                    chunked_loop_num=self.chunked_loop_num,
                    total_chunk_size=total_chunk_size)
                self.chunked_seq_len.copy_(self.host_chunked_seq_len,
                                           non_blocking=True)
                self.cu_chunked_seq_len.copy_(self.host_cu_chunked_seq_len,
                                              non_blocking=True)
                self.merge_op_tensor.copy_(self.host_merge_op_tensor,
                                           non_blocking=True)
                self.chunked_global_offset.copy_(
                    self.host_chunked_global_offset, non_blocking=True)
                self._prepare_helix_mla_chunks()
        else:
            self.num_ctx_cached_tokens = 0
            self.max_ctx_cached_token_len = 0
            self.max_ctx_kv_len = 0
            self.max_ctx_seq_len = 0
            # The indptrs below are read only by the context MLA kernels, and
            # every batch with context requests rewrites them.
            return
        torch.cumsum(cached_token_lens[:self.num_contexts],
                     dim=0,
                     dtype=torch.int64,
                     out=self.host_ctx_cached_token_indptr[1:self.num_contexts +
                                                           1])
        self.ctx_cached_token_indptr[:self.num_contexts + 1].copy_(
            self.host_ctx_cached_token_indptr[:self.num_contexts + 1],
            non_blocking=True)
        torch.cumsum(
            self.seq_lens[:self.num_contexts],
            dim=0,
            dtype=torch.int64,
            out=self.host_ctx_uncached_token_indptr[1:self.num_contexts + 1])
        self.ctx_uncached_token_indptr[:self.num_contexts + 1].copy_(
            self.host_ctx_uncached_token_indptr[:self.num_contexts + 1],
            non_blocking=True)
        torch.cumsum(kv_lens[:self.num_contexts],
                     dim=0,
                     dtype=torch.int64,
                     out=self.host_ctx_kv_indptr[1:self.num_contexts + 1])
        self.ctx_kv_indptr[:self.num_contexts + 1].copy_(
            self.host_ctx_kv_indptr[:self.num_contexts + 1], non_blocking=True)

    def spec_decoding_param_prepare_for_blackwell(self) -> None:
        """
        Prepare the blackwell parameters for the speculative decoding (Medusa and Eagle) generation-phase attention kernels.
        Uses persistent buffers (only allocate if None) for CUDA graph compatibility.
        """
        if self.spec_decoding_bl_tree_mask_offset is None:
            self.spec_decoding_bl_tree_mask_offset = torch.zeros(
                [self.max_num_requests],
                dtype=torch.int64,
                device='cuda',
            )

        if self.spec_bl_tree_first_sparse_mask_offset_kv is None:
            self.spec_bl_tree_first_sparse_mask_offset_kv = torch.zeros(
                [self.max_num_requests],
                dtype=torch.int32,
                device='cuda',
            )

        if self.spec_decoding_bl_tree_mask is None:
            seqLenQ = self.spec_decoding_packed_mask.shape[
                1] if self.spec_decoding_packed_mask is not None else 1
            mask_size = torch.ops.trtllm.spec_dec_tree_custom_mask_capacity(
                self.max_num_requests, seqLenQ, self.max_num_heads_per_kv)
            self.spec_decoding_bl_tree_mask = torch.zeros(
                mask_size,
                dtype=torch.uint32,
                device='cuda',
            )

    def _ensure_locality_domain_spec_bl_tree_masks(self) -> None:
        if not self.locality_domain_enabled or self.kv_cache_manager is None:
            return
        num_locality_domains = self.kv_cache_manager.num_locality_domains
        if num_locality_domains <= 1 or self.spec_decoding_bl_tree_mask is None:
            return
        masks = self.locality_domain_spec_decoding_bl_tree_masks
        if (masks is None or len(masks) != num_locality_domains
                or any(mask.shape != self.spec_decoding_bl_tree_mask.shape
                       for mask in masks[1:])):
            self.locality_domain_spec_decoding_bl_tree_masks = [None] + [
                torch.zeros_like(self.spec_decoding_bl_tree_mask)
                for _ in range(num_locality_domains - 1)
            ]

    def update_blackwell_first_sparse_mask_offset(self) -> None:
        """Fill gen slots [0:ng) with (kv_lens_cuda - seq_lens); in-place for CUDA graph."""
        nc = self.num_contexts
        n = self.num_seqs
        ng = n - nc
        if ng > 0:
            gen_offset = (self.kv_lens_cuda[nc:n] -
                          self._seq_lens_cuda[nc:n]).to(torch.int32)
            self.spec_bl_tree_first_sparse_mask_offset_kv[:ng].copy_(gen_offset)

    def update_spec_dec_param(
        self,
        batch_size,
        is_spec_decoding_enabled,
        is_spec_dec_tree,
        is_spec_dec_dynamic_tree,
        max_draft_len,
        max_total_draft_tokens,
        spec_metadata: Optional['SpecMetadata'] = None,
        spec_tree_manager: Optional['SpecTreeManager'] = None,
        num_contexts: int = 0,
    ) -> None:
        '''
        Update the spec-dec parameters for the TRTLLM attention layer.
        Args:
            batch_size: int, the number of requests in the batch.
            is_spec_decoding_enabled: bool, whether the attention need to be spec_decoding mode, which is determined by attention_need_spec_dec_mode() function.
            is_spec_dec_tree: bool, whether the spec-dec mode is a tree, i.e., dynamic tree. For linear-tree, it is always False.
            is_spec_dec_dynamic_tree: bool, whether using dynamic tree.
            max_draft_len: int, the number of the draft layers.
            max_total_draft_tokens: int, the number of all nodes in the tree (except the root).
            spec_metadata: Optional['SpecMetadata'] = None, the metadata of the spec-dec.
            spec_tree_manager: Optional['SpecTreeManager'] = None, the spec_tree_manager for draft token tree.
            num_contexts: int = 0, the number of context (prefill) requests in the
                batch.  The slot-storage layout is ``[ctx | gen]``; dynamic-tree
                metadata only describes the gen rows, so we must source from
                ``[num_contexts:batch_size]`` rather than ``[:batch_size]``.
        '''
        self.context_plan = None

        # Blackwell trtllm-gen spec-dec is enabled only for dynamic-tree masks.
        self.is_spec_decoding_enabled = is_spec_decoding_enabled and (
            not self.is_sm_version_trtllm_gen_kernel(sm=get_sm_version())
            or is_spec_dec_dynamic_tree)

        # use_spec_decoding is default to true by default, change in runtime by layers / requests
        self.use_spec_decoding = self.is_spec_decoding_enabled
        self.is_spec_dec_tree = is_spec_dec_tree
        self.is_spec_dec_dynamic_tree = is_spec_dec_dynamic_tree
        # A hybrid model's first executed attention layer can have a nonzero
        # cache-local index because recurrent layers precede it.  Do not rely
        # on the C++ ``layer_idx == 0`` fallback to rebuild the target mask:
        # the dynamic draft loop clears that mask before the next target step.
        self.force_prepare_spec_dec_tree_mask = is_spec_dec_dynamic_tree
        # Forward the tree length to FMHA kernel selection.
        self.max_total_draft_tokens = max_total_draft_tokens
        if self.enable_ragged_verification and self.uses_base_ragged_row_hooks:
            self._reserve_ragged_verification_rows(
                max(int(max_draft_len), int(max_total_draft_tokens or 0)))

        # Parameters can be fixed and not changed during runtime if the
        if self.is_spec_decoding_enabled:
            # Skip pre-allocating position_offsets and packed_mask when dynamic draft length is enabled.
            # We will use per-draft-len cached tensors for position_offsets and packed_mask instead.
            # Currently dynamic draft length is only supported for linear tree (not is_spec_dec_tree).

            # These buffers are accessed more like removing input padding,
            # rather than using max_total_draft_tokens + 1 as the offset between different requests.
            if is_spec_dec_tree and self.spec_decoding_position_offsets is None:
                # Dynamic tree: use _internal_buf_dim which may be larger
                # than max_total_draft_tokens+1 to accommodate K*max_draft_len.
                # 1D layout for flexible view() in the drafting loop.
                buf_dim = spec_tree_manager._internal_buf_dim
                self.spec_decoding_position_offsets = torch.empty(
                    (self.max_num_requests * buf_dim, ),
                    dtype=torch.int,
                    device='cuda',
                )
            if is_spec_dec_tree and self.spec_decoding_packed_mask is None:
                buf_dim = spec_tree_manager._internal_buf_dim
                # Zero-init: dynamic-tree dst has inner dim
                # ceil(buf_dim/32) but only ceil((max_total_draft_tokens+1)/32)
                # is written each step. Unwritten cols would otherwise feed the
                # C++ XQA kernel as live mask bits.
                self.spec_decoding_packed_mask = torch.zeros(
                    [self.max_num_requests, buf_dim,
                     math.ceil(buf_dim / 32)],
                    dtype=torch.int,
                    device='cuda',
                )

            if self.spec_decoding_generation_lengths is None:
                self.spec_decoding_generation_lengths = torch.empty(
                    [self.max_num_requests],
                    dtype=torch.int,
                    device='cuda',
                )

            if self.is_sm_version_trtllm_gen_kernel(sm=get_sm_version()):
                self.spec_decoding_param_prepare_for_blackwell()
                self._ensure_locality_domain_spec_bl_tree_masks()
            else:
                self.spec_decoding_bl_tree_mask_offset = None
                self.spec_decoding_bl_tree_mask = None
                self.spec_bl_tree_first_sparse_mask_offset_kv = None
                self.locality_domain_spec_decoding_bl_tree_masks = None

            # Case 1: dynamic tree — copy per-request params from spec_tree_manager.
            if self.is_spec_dec_dynamic_tree:
                assert spec_tree_manager is not None, "spec_tree_manager is required for dynamic tree"
                n_dt = spec_tree_manager.max_total_draft_tokens + 1
                buf_dim = spec_tree_manager._internal_buf_dim

                assert buf_dim >= n_dt, (
                    f"Dynamic-tree copy requires buf_dim >= n_dt; got "
                    f"buf_dim={buf_dim}, n_dt={n_dt}.")

                slot_storage = spec_tree_manager.slot_storage

                num_gens = batch_size - num_contexts
                if num_gens > 0:
                    slot_ids = slot_storage.all_ids_buf[num_contexts:batch_size]

                    pos_src = torch.index_select(slot_storage.position_offsets,
                                                 0, slot_ids)[:, :n_dt]
                    pos_dst = self.spec_decoding_position_offsets[:num_gens *
                                                                  n_dt].view(
                                                                      num_gens,
                                                                      n_dt)
                    pos_dst.copy_(pos_src, non_blocking=True)

                    actual_mask_width = math.ceil(n_dt / 32)
                    mask_src = torch.index_select(
                        slot_storage.packed_mask, 0,
                        slot_ids)[:, :, :actual_mask_width]
                    if self.is_sm_version_trtllm_gen_kernel(
                            sm=get_sm_version()):
                        # Blackwell reads the padded 3D mask layout.
                        self.spec_decoding_packed_mask[:num_gens, :n_dt, :
                                                       actual_mask_width].copy_(
                                                           mask_src,
                                                           non_blocking=True)
                    else:
                        # Hopper XQA reads a compact flat prefix.
                        total = num_gens * n_dt * actual_mask_width
                        self.spec_decoding_packed_mask.view(-1)[:total].copy_(
                            mask_src.reshape(-1), non_blocking=True)

                self.spec_decoding_generation_lengths[:batch_size].fill_(n_dt)
                self.spec_decoding_query_len = n_dt

            # Case 2: linear tree
            else:
                # Currently dynamic draft length is only supported for linear tree
                # Dynamic draft length needs position offsets and packed mask to be shaped for each runtime draft length.
                # So we create cache for position offsets and packed mask for each draft length to avoid reallocation.
                assert max_draft_len == max_total_draft_tokens, "max_draft_len should be equal to max_total_draft_tokens for linear tree"
                # For algos other than PARD, this equals runtime_draft_len (K); for PARD it's 2K-1.
                runtime_draft_token_buffer_width = (
                    spec_metadata.runtime_tokens_per_gen_step -
                    1 if spec_metadata is not None else max_draft_len)
                self.generate_spec_decoding_generation_length(
                    runtime_draft_len=runtime_draft_token_buffer_width)
                self.spec_decoding_position_offsets = generate_spec_decoding_position_offsets(
                    self.max_num_requests, runtime_draft_token_buffer_width)
                self.spec_decoding_packed_mask = generate_spec_decoding_packed_mask(
                    self.max_num_requests, runtime_draft_token_buffer_width)
                self.spec_decoding_query_len = runtime_draft_token_buffer_width + 1

    def generate_spec_decoding_generation_length(self, runtime_draft_len):
        self.spec_decoding_generation_lengths[:self.max_num_requests].fill_(
            runtime_draft_len + 1)

    def is_sm_version_trtllm_gen_kernel(self, sm):
        return is_sm_100f(sm)


def _get_generation_only_token_splits(
    metadata: TrtllmAttentionMetadata,
    total_gen_tokens: Optional[int],
) -> Tuple[List[int], List[int]]:
    gen_token_splits = metadata.locality_domain_gen_token_splits
    per_locality_domain_gen_tokens = metadata.locality_domain_num_gen_tokens

    if (total_gen_tokens is None or gen_token_splits is None
            or per_locality_domain_gen_tokens is None
            or metadata.num_generations == 0):
        return gen_token_splits, per_locality_domain_gen_tokens

    expected_total_gen_tokens = gen_token_splits[-1]
    if total_gen_tokens == expected_total_gen_tokens:
        return gen_token_splits, per_locality_domain_gen_tokens

    # MTP draft forwards can shrink the live q/fused_q tensor without
    # rebuilding the cached locality domain token splits. Request ordering is still
    # locality domain-contiguous, so rebuild generation token boundaries from the
    # current token count for this forward.
    if total_gen_tokens % metadata.num_generations != 0:
        raise RuntimeError(
            "locality domain generation-only attention received a token count that "
            "cannot be partitioned evenly across generation requests: "
            f"{total_gen_tokens=} {metadata.num_generations=}")

    tokens_per_generation_request = total_gen_tokens // metadata.num_generations
    current_gen_token_splits = [0]
    current_per_locality_domain_gen_tokens = []
    for locality_domain_idx in range(
            len(metadata.locality_domain_gen_req_splits) - 1):
        num_gen_reqs = (
            metadata.locality_domain_gen_req_splits[locality_domain_idx + 1] -
            metadata.locality_domain_gen_req_splits[locality_domain_idx])
        locality_domain_gen_tokens = num_gen_reqs * tokens_per_generation_request
        current_per_locality_domain_gen_tokens.append(
            locality_domain_gen_tokens)
        current_gen_token_splits.append(current_gen_token_splits[-1] +
                                        locality_domain_gen_tokens)

    return current_gen_token_splits, current_per_locality_domain_gen_tokens


def _build_locality_domain_slices(metadata: TrtllmAttentionMetadata,
                                  locality_domain_id: int,
                                  attention_input_type: AttentionInputType,
                                  total_gen_tokens: Optional[int] = None,
                                  dense_ctx_kv: bool = False):
    """Build per-locality domain request/token slices and metadata tensors.

    Returns a dict with per-locality domain counts, slices, and metadata tensors,
    or None if this locality domain has no tokens for the given phase.

    When ``dense_ctx_kv`` is True (MLA cached-KV / chunked-prefill context),
    ctx k/v rows are laid out by per-request KV length (cached+new or
    chunk-sized), not by per-request Q length. The returned
    ``ctx_kv_token_start/end`` give the per-locality domain k/v slice for that layout;
    callers continue to use ``ctx_token_start/end`` for q/q_pe. When False,
    the KV range equals the Q range (current behavior).
    """
    num_ctx = metadata.num_contexts
    ctx_req_splits = metadata.locality_domain_ctx_req_splits
    gen_req_splits = metadata.locality_domain_gen_req_splits
    ctx_token_splits = metadata.locality_domain_ctx_token_splits
    gen_token_splits = metadata.locality_domain_gen_token_splits
    total_ctx_tokens = sum(metadata.locality_domain_num_ctx_tokens)
    if attention_input_type == AttentionInputType.generation_only:
        gen_token_splits, _ = _get_generation_only_token_splits(
            metadata, total_gen_tokens)

    # Request slices via cumulative boundary arrays
    ctx_req_start = ctx_req_splits[locality_domain_id]
    ctx_req_end = ctx_req_splits[locality_domain_id + 1]
    gen_req_start = num_ctx + gen_req_splits[locality_domain_id]
    gen_req_end = num_ctx + gen_req_splits[locality_domain_id + 1]

    # Token slices depend on attention_input_type
    if attention_input_type == AttentionInputType.generation_only:
        ctx_token_start, ctx_token_end = 0, 0
        gen_token_start = gen_token_splits[locality_domain_id]
        gen_token_end = gen_token_splits[locality_domain_id + 1]
    elif attention_input_type == AttentionInputType.context_only:
        # context_only: q/k/v tensors have ONLY context tokens.
        # Gen token slices must be zero so _locality_domain_cat_slices returns a
        # view (preserving strides) instead of torch.cat (which makes
        # a contiguous copy).  A contiguous V copy breaks the TMA
        # descriptor stride assumption in the FMHA kernel.
        ctx_token_start = ctx_token_splits[locality_domain_id]
        ctx_token_end = ctx_token_splits[locality_domain_id + 1]
        gen_token_start, gen_token_end = 0, 0
    else:
        # mixed: combined [ctx_tokens | gen_tokens] layout
        ctx_token_start = ctx_token_splits[locality_domain_id]
        ctx_token_end = ctx_token_splits[locality_domain_id + 1]
        gen_token_start = total_ctx_tokens + gen_token_splits[locality_domain_id]
        gen_token_end = total_ctx_tokens + gen_token_splits[locality_domain_id +
                                                            1]

    # For generation_only (MLA), exclude context requests from per-request
    # metadata.  The mla_rope_generation C++ kernel expects token tensors
    # and per-request metadata to be consistent — token buffers have only
    # gen tokens, so the metadata must also cover only gen requests.
    if attention_input_type == AttentionInputType.generation_only:
        ctx_req_start = ctx_req_end  # zero-width context range

    num_ctx_reqs = ctx_req_end - ctx_req_start
    num_gen_reqs = gen_req_end - gen_req_start
    num_ctx_tokens = ctx_token_end - ctx_token_start
    num_gen_tokens = gen_token_end - gen_token_start
    num_tokens = num_ctx_tokens + num_gen_tokens

    # Dense-KV ctx slicing: rows of k/v are laid out by per-req kv_len
    # (cached+new or chunk-sized), contiguous per request. The per-locality domain
    # boundary is the running sum of ``kv_lens_runtime`` over preceding
    # locality domains' ctx requests. Derived dynamically so chunked prefill (which
    # rewrites ``kv_lens_runtime`` per loop iter) works without extra
    # metadata. When not dense, fall through to the Q range.
    if dense_ctx_kv and attention_input_type == AttentionInputType.context_only:
        assert metadata.kv_lens_runtime is not None, (
            "dense_ctx_kv requires kv_lens_runtime to be prepared")
        all_ctx_kv_lens = metadata.kv_lens_runtime[:num_ctx]
        ctx_kv_token_start = int(
            all_ctx_kv_lens[:ctx_req_splits[locality_domain_id]].sum().item())
        ctx_kv_token_end = int(
            all_ctx_kv_lens[:ctx_req_splits[locality_domain_id +
                                            1]].sum().item())
    else:
        ctx_kv_token_start = ctx_token_start
        ctx_kv_token_end = ctx_token_end

    if num_tokens == 0:
        return None
    if attention_input_type == AttentionInputType.context_only and num_ctx_tokens == 0:
        return None
    if attention_input_type == AttentionInputType.generation_only and num_gen_tokens == 0:
        return None

    # Per-request metadata: repack ctx + gen contiguously
    num_seqs = num_ctx_reqs + num_gen_reqs
    if num_seqs == 0:
        return None
    if attention_input_type == AttentionInputType.generation_only:
        # Gen-only: context range is empty (ctx_req_start==ctx_req_end),
        # use views directly.
        # Eliminates torch.cat allocations — CUDA-graph-safe.
        sequence_lengths = metadata.kv_lens_cuda_runtime[
            gen_req_start:gen_req_end]
        kv_lengths = metadata.kv_lens_runtime[gen_req_start:gen_req_end]
        prompt_lengths_cuda = metadata.prompt_lens_cuda_runtime[
            gen_req_start:gen_req_end]
        prompt_lengths_cpu = metadata.prompt_lens_cpu_runtime[
            gen_req_start:gen_req_end]
        host_context_lengths = prompt_lengths_cpu
        if metadata.is_cuda_graph:
            # attentionOp.cpp captures max(host_context_lengths) as a launch
            # scalar. Use the same graph launch bounds as host KV lengths for
            # gen-only locality domain graphs so a graph captured on a short prompt can
            # replay on later, longer prompts.
            host_context_lengths = kv_lengths
        request_types = metadata.host_request_types_runtime[
            gen_req_start:gen_req_end]
        host_total_kv_lengths = metadata._locality_domain_host_total_kv_lens_buf[
            locality_domain_id]
    else:
        sequence_lengths = torch.cat([
            metadata.kv_lens_cuda_runtime[ctx_req_start:ctx_req_end],
            metadata.kv_lens_cuda_runtime[gen_req_start:gen_req_end]
        ])
        kv_lengths = torch.cat([
            metadata.kv_lens_runtime[ctx_req_start:ctx_req_end],
            metadata.kv_lens_runtime[gen_req_start:gen_req_end]
        ])
        prompt_lengths_cuda = torch.cat([
            metadata.prompt_lens_cuda_runtime[ctx_req_start:ctx_req_end],
            metadata.prompt_lens_cuda_runtime[gen_req_start:gen_req_end]
        ])
        prompt_lengths_cpu = torch.cat([
            metadata.prompt_lens_cpu_runtime[ctx_req_start:ctx_req_end],
            metadata.prompt_lens_cpu_runtime[gen_req_start:gen_req_end]
        ])
        host_context_lengths = prompt_lengths_cpu
        request_types = torch.cat([
            metadata.host_request_types_runtime[ctx_req_start:ctx_req_end],
            metadata.host_request_types_runtime[gen_req_start:gen_req_end]
        ])
        if dense_ctx_kv:
            # Dense-KV callers (MLA cached-KV / chunked-prefill context) rebind
            # ``metadata.kv_lens_runtime`` per call to reflect the actual row
            # count of the passed k/v, so the stale
            # ``_locality_domain_host_total_kv_lens_buf`` captured at prepare() no longer
            # matches the kernel inputs. Recompute from the live runtime tensor.
            host_total_kv_lengths = torch.tensor([
                int(metadata.kv_lens_runtime[ctx_req_start:ctx_req_end].sum().
                    item()),
                int(metadata.kv_lens_runtime[gen_req_start:gen_req_end].sum().
                    item())
            ],
                                                 dtype=torch.int,
                                                 device='cpu')
        else:
            host_total_kv_lengths = metadata._locality_domain_host_total_kv_lens_buf[
                locality_domain_id]

    # The KV cache manager is shared across locality domains; per-locality domain addressing
    # is encoded in the block offsets (KVCacheManagerV2 uses a single
    # canonical pool pointer, with the locality domain-specific virtual-memory
    # offset baked into the global page indices).
    kv_cache_manager = metadata.kv_cache_manager

    # The per-locality domain block offsets tensor is laid out as
    # [ctx_block_offsets | gen_block_offsets].  For generation_only, the
    # C++ kernel uses num_ctx_reqs=0 and expects gen entries at position 0.
    # Re-index the block offsets so gen entries start at position 0.
    block_offsets = metadata.locality_domain_kv_cache_block_offsets[
        locality_domain_id]
    if attention_input_type == AttentionInputType.generation_only and num_gen_reqs > 0:
        # Compute the ctx count in the block offsets layout (from
        # prepare_batch, which packs ctx requests before gen requests).
        num_ctx_in_block_offsets = (ctx_req_splits[locality_domain_id + 1] -
                                    ctx_req_splits[locality_domain_id])
        if num_ctx_in_block_offsets > 0:
            gen_block_offsets = torch.zeros_like(block_offsets)
            gen_block_offsets[:, :num_gen_reqs].copy_(
                block_offsets[:, num_ctx_in_block_offsets:
                              num_ctx_in_block_offsets + num_gen_reqs])
            block_offsets = gen_block_offsets

    return {
        'ctx_req_start': ctx_req_start,
        'ctx_req_end': ctx_req_end,
        'gen_req_start': gen_req_start,
        'gen_req_end': gen_req_end,
        'ctx_token_start': ctx_token_start,
        'ctx_token_end': ctx_token_end,
        'ctx_kv_token_start': ctx_kv_token_start,
        'ctx_kv_token_end': ctx_kv_token_end,
        'gen_token_start': gen_token_start,
        'gen_token_end': gen_token_end,
        'num_ctx_reqs': num_ctx_reqs,
        'num_gen_reqs': num_gen_reqs,
        'num_ctx_tokens': num_ctx_tokens,
        'num_gen_tokens': num_gen_tokens,
        'num_tokens': num_tokens,
        'num_seqs': num_seqs,
        'sequence_lengths': sequence_lengths,
        'kv_lengths': kv_lengths,
        'prompt_lengths_cuda': prompt_lengths_cuda,
        'prompt_lengths_cpu': prompt_lengths_cpu,
        'host_context_lengths': host_context_lengths,
        'request_types': request_types,
        'host_total_kv_lengths': host_total_kv_lengths,
        'block_offsets': block_offsets,
        'pool_pointers': kv_cache_manager.kv_cache_pool_pointers,
        'pool_mapping': metadata.host_kv_cache_pool_mapping,
        'kv_cache_manager': kv_cache_manager,
    }


def _check_locality_domain_side_inputs(metadata, forward_args) -> None:
    """Reject per-request inputs the partition path does not slice.

    Everything listed here is indexed by batch row or by token inside the
    kernels, so handing a domain the full-batch tensor would read another
    domain's rows. Raising beats a silent full-batch fallback that hides the
    missing locality.
    """
    unsupported = []
    # The scoped view clears block_ids_per_seq, which is the FlashMLA block table.
    if getattr(metadata, "enable_flash_mla", False):
        unsupported.append("FlashMLA")
    if metadata.beam_width != 1:
        unsupported.append(f"beam_width={metadata.beam_width}")
    if metadata.is_cross or forward_args.cross_kv is not None:
        unsupported.append("cross attention")
    if metadata.enable_helix:
        unsupported.append("helix parallelism")
    if forward_args.attention_mask_data is not None:
        unsupported.append("custom attention mask data")
    sparse = forward_args.sparse_runtime_params
    if sparse is not None and sparse.sparse_attn_indices is not None:
        unsupported.append("sparse attention indices")
    if (forward_args.mrope_rotary_cos_sin is not None
            and forward_args.attention_input_type != AttentionInputType.mixed):
        unsupported.append("MRoPE outside the mixed attention input type")
    if unsupported:
        raise NotImplementedError(
            "Locality domain fork-join attention does not support "
            f"{', '.join(unsupported)}; disable enable_locality_domains for "
            "this configuration.")


def _locality_domain_attention_enabled(attn, metadata, forward_args) -> bool:
    """Whether this call should be split across locality domains."""
    # The flag is the explicit opt-out: draft sub-forwards without their own
    # per-domain layout clear it while the manager still reports two domains.
    if not metadata.locality_domain_enabled:
        return False
    # output_sf is deliberately not checked here: an NVFP4 output quantization
    # request that reaches this path is asserted on rather than silently run
    # unpartitioned.
    if forward_args.output is None:
        return False
    # MLA chunked-prefill context gathers k/v by per-request KV length, and a
    # domain can hold a mix of chunk lengths including zero, which FMHA rejects.
    # Leave it on the single-kernel path; generation in the same step still splits.
    if (attn.is_mla_enable and forward_args.attention_input_type
            == AttentionInputType.context_only
            and forward_args.latent_cache is None
            and metadata.runtime_features is not None
            and metadata.runtime_features.chunked_prefill):
        return False
    kv_cache_manager = metadata.kv_cache_manager
    if kv_cache_manager is None:
        return False
    if getattr(kv_cache_manager, "num_locality_domains", 1) <= 1:
        return False
    if metadata.locality_domain_gen_req_splits is None:
        return False
    _check_locality_domain_side_inputs(metadata, forward_args)
    return True


def _resize_locality_domain_workspaces_from_domain0(metadata) -> None:
    """Propagate a workspace growth on domain 0 to the other domains.

    The attention kernel resizes the workspace it is handed, so with one
    workspace per domain only domain 0's grows.
    """
    workspaces = metadata.locality_domain_workspaces
    if metadata.is_cuda_graph or workspaces is None:
        return
    target_numel = workspaces[0].numel()
    if target_numel == 0:
        return
    runtime = metadata.locality_domain_runtime
    for locality_domain_id, workspace in enumerate(workspaces[1:], start=1):
        if workspace.numel() >= target_numel:
            continue
        with runtime.partition_context(locality_domain_id):
            workspace.resize_(target_numel)


_LOCALITY_DOMAIN_GEN_INDEXED_SPEC_FIELDS = (
    "spec_decoding_generation_lengths",
    "spec_decoding_packed_mask",
    "spec_decoding_bl_tree_mask_offset",
    "spec_bl_tree_first_sparse_mask_offset_kv",
)


def _locality_domain_mrope_overrides(forward_args, ld_slice, num_contexts,
                                     num_q_rows):
    """Slice the MRoPE inputs the way the kernels index them.

    The context kernel reads cos/sin by batch-flat token row and the generation
    kernels read position deltas by local generation batch index.
    """
    overrides = {}
    cos_sin = forward_args.mrope_rotary_cos_sin
    if cos_sin is not None:
        ctx_start, ctx_end = ld_slice["ctx_token_start"], ld_slice[
            "ctx_token_end"]
        if ctx_end > ctx_start:
            if num_q_rows <= 0 or cos_sin.numel() % num_q_rows != 0:
                raise RuntimeError(
                    f"mrope_rotary_cos_sin holds {cos_sin.numel()} values for "
                    f"{num_q_rows} tokens; cannot slice it per locality domain")
            per_token = cos_sin.numel() // num_q_rows
            overrides["mrope_rotary_cos_sin"] = cos_sin.reshape(
                -1)[ctx_start * per_token:ctx_end * per_token].view(1, -1)
        else:
            overrides["mrope_rotary_cos_sin"] = None
    deltas = forward_args.mrope_position_deltas
    if deltas is not None:
        gen_start = ld_slice["gen_req_start"] - num_contexts
        gen_end = ld_slice["gen_req_end"] - num_contexts
        overrides["mrope_position_deltas"] = (deltas[gen_start:gen_end]
                                              if gen_end > gen_start else None)
    return overrides


def _spans_tile(intervals, start, end) -> bool:
    if any(a < 0 or b < a for a, b in intervals):
        return False
    spans = sorted((a, b) for a, b in intervals if b > a)
    if not spans:
        return start == end
    if spans[0][0] != start or spans[-1][1] != end:
        return False
    return all(spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1))


def _validate_locality_domain_coverage(metadata, prepared, attention_input_type,
                                       num_q_rows, num_kv_rows,
                                       dense_ctx_kv) -> None:
    """Check on the host that the domain slices tile the live batch exactly.

    Splits are built at prepare(); a draft rewrite that changes the layout
    without a new prepare() would otherwise launch kernels over a subset of
    the rows and leave the rest of the output unwritten. Python ints only, so
    this never synchronizes.
    """
    slices = [prep["ld_slice"] for prep in prepared]

    def spans(start_key, end_key):
        return [(s[start_key], s[end_key]) for s in slices]

    num_ctx = metadata.num_contexts
    num_gen = metadata.num_generations
    problems = []
    batch_rows = metadata.kv_lens_runtime.shape[0]
    if batch_rows != num_ctx + num_gen:
        problems.append(f"runtime metadata has {batch_rows} rows for "
                        f"{num_ctx} context + {num_gen} generation requests")
    for s in slices:
        if (s["num_ctx_tokens"] != s["ctx_token_end"] - s["ctx_token_start"]
                or s["num_gen_tokens"]
                != s["gen_token_end"] - s["gen_token_start"]):
            problems.append(f"inconsistent token counts in slice {s}")
    ctx_tokens = spans("ctx_token_start", "ctx_token_end")
    gen_tokens = spans("gen_token_start", "gen_token_end")
    ctx_reqs = spans("ctx_req_start", "ctx_req_end")
    gen_reqs = spans("gen_req_start", "gen_req_end")
    if attention_input_type == AttentionInputType.generation_only:
        expected = [("generation tokens", gen_tokens, 0, num_q_rows),
                    ("generation requests", gen_reqs, num_ctx,
                     num_ctx + num_gen), ("context tokens", ctx_tokens, 0, 0)]
    elif attention_input_type == AttentionInputType.context_only:
        expected = [("context tokens", ctx_tokens, 0, num_q_rows),
                    ("context requests", ctx_reqs, 0, num_ctx),
                    ("generation tokens", gen_tokens, 0, 0)]
        ctx_kv = spans("ctx_kv_token_start", "ctx_kv_token_end")
        if dense_ctx_kv:
            if num_kv_rows is not None:
                expected.append(("context kv rows", ctx_kv, 0, num_kv_rows))
        elif ctx_kv != ctx_tokens:
            problems.append(f"context kv rows {ctx_kv} differ from context "
                            f"tokens {ctx_tokens}")
    else:
        total_ctx_tokens = sum(metadata.locality_domain_num_ctx_tokens)
        expected = [
            ("context tokens", ctx_tokens, 0, total_ctx_tokens),
            ("generation tokens", gen_tokens, total_ctx_tokens, num_q_rows),
            ("context requests", ctx_reqs, 0, num_ctx),
            ("generation requests", gen_reqs, num_ctx, num_ctx + num_gen)
        ]
    for label, intervals, start, end in expected:
        if not _spans_tile(intervals, start, end):
            problems.append(f"{label} {intervals} do not tile [{start}, {end})")
    if problems:
        raise RuntimeError(
            "Locality domain attention slices do not cover the batch "
            f"({attention_input_type.name}): " + "; ".join(problems))


def _scatter_locality_domain_rows(dst, src, ld_slice, num_ctx_tokens,
                                  num_gen_tokens) -> None:
    if num_ctx_tokens > 0:
        dst[ld_slice["ctx_token_start"]:ld_slice["ctx_token_end"]] = (
            src[:num_ctx_tokens])
    if num_gen_tokens > 0:
        dst[ld_slice["gen_token_start"]:ld_slice["gen_token_end"]] = (
            src[num_ctx_tokens:])


@contextmanager
def _locality_domain_metadata(metadata, ld_slice, locality_domain_id):
    """Point the shared metadata at one locality domain's rows for the duration.

    The FMHA backends read their per-request tensors off ``metadata`` rather than
    taking them as arguments, so a per-domain call is expressed by swapping those
    fields for the domain's slices and restoring them afterwards.
    """
    overrides = {
        "kv_lens_cuda_runtime": ld_slice["sequence_lengths"],
        "kv_lens_runtime": ld_slice["kv_lengths"],
        "prompt_lens_cuda_runtime": ld_slice["prompt_lengths_cuda"],
        "prompt_lens_cpu_runtime": ld_slice["prompt_lengths_cpu"],
        "host_request_types_runtime": ld_slice["request_types"],
        "host_total_kv_lens": ld_slice["host_total_kv_lengths"],
        "kv_cache_block_offsets": ld_slice["block_offsets"],
        # pool pointers/mapping are read-only and identical for every domain.
        # The counts go on the private fields: the property setters call
        # on_update(), which would recompute them from the full-batch seq_lens.
        "_num_contexts": ld_slice["num_ctx_reqs"],
        "_num_generations": ld_slice["num_gen_reqs"],
        "_num_ctx_tokens": ld_slice["num_ctx_tokens"],
        "_num_tokens": ld_slice["num_tokens"],
        # Indexed by sequence over the whole batch, so it cannot describe a
        # single domain's rows.
        "block_ids_per_seq": None,
    }
    if metadata.use_spec_decoding:
        # The generation kernels index these by the local generation batch
        # index, so each domain gets its own rows.
        gen_start = ld_slice["gen_req_start"] - metadata.num_contexts
        gen_end = ld_slice["gen_req_end"] - metadata.num_contexts
        for name in _LOCALITY_DOMAIN_GEN_INDEXED_SPEC_FIELDS:
            tensor = getattr(metadata, name, None)
            if tensor is not None:
                overrides[name] = tensor[gen_start:gen_end]
        if metadata.spec_decoding_position_offsets is not None:
            # Dynamic trees write the offsets compactly, row width
            # max_total_draft_tokens + 1, into a buffer whose allocation width
            # may be larger; slice the compact view so later domains start at
            # the right row.
            offsets = metadata.spec_decoding_position_offsets_cpp
            if offsets is None or offsets.dim() != 2:
                offsets = metadata.spec_decoding_position_offsets_for_cpp
            offsets = offsets[gen_start:gen_end]
            overrides["spec_decoding_position_offsets"] = offsets
            overrides["spec_decoding_position_offsets_cpp"] = offsets
        # prepareCustomMask writes the trtllm-gen tree mask from offset 0 on
        # every call, so concurrent domains cannot share one mask buffer.
        masks = metadata.locality_domain_spec_decoding_bl_tree_masks
        if (masks is not None and locality_domain_id < len(masks)
                and masks[locality_domain_id] is not None):
            overrides["spec_decoding_bl_tree_mask"] = masks[locality_domain_id]
    # Each domain needs its own scratch: the streams run concurrently, so a
    # shared workspace would be a data race. ``effective_workspace`` picks
    # between these two by ``is_cuda_graph``, so override both.
    for name, per_domain in (("workspace", metadata.locality_domain_workspaces),
                             ("cuda_graph_workspace",
                              metadata.locality_domain_cuda_graph_workspaces)):
        if per_domain is not None and locality_domain_id < len(per_domain):
            overrides[name] = per_domain[locality_domain_id]
    # CuTe DSL MLA caches its split-KV plan on the metadata and rewrites it when
    # the key changes; a shared plan would be rewritten by one domain's stream
    # while the other domain's kernels still read it.
    plans = metadata.locality_domain_cute_dsl_mla_split_plans
    has_plan = plans is not None and locality_domain_id < len(plans)
    if has_plan:
        (overrides["_cute_dsl_mla_split_plan"],
         overrides["_cute_dsl_mla_split_plan_key"]) = plans[locality_domain_id]
    saved = {k: getattr(metadata, k) for k in overrides}
    try:
        for name, value in overrides.items():
            setattr(metadata, name, value)
        yield
    finally:
        if has_plan:
            plans[locality_domain_id] = (metadata._cute_dsl_mla_split_plan,
                                         metadata._cute_dsl_mla_split_plan_key)
        for name, value in saved.items():
            setattr(metadata, name, value)


def _locality_domain_cat_slices(t, ctx_token_start, ctx_token_end,
                                gen_token_start, gen_token_end, num_ctx_tokens,
                                num_gen_tokens):
    """Cat context and generation token slices for a locality domain."""
    if t is None:
        return None
    if num_ctx_tokens > 0 and num_gen_tokens > 0:
        return torch.cat([
            t[ctx_token_start:ctx_token_end], t[gen_token_start:gen_token_end]
        ],
                         dim=0)
    return t[ctx_token_start:ctx_token_end] if num_gen_tokens == 0 else t[
        gen_token_start:gen_token_end]


def _slice_cu_seqlens(cu_seqlens: torch.Tensor, start: int,
                      end: int) -> torch.Tensor:
    sliced = cu_seqlens[start:end + 1] - cu_seqlens[start]
    return sliced.contiguous()


def _slice_locality_domain_cu_seqlens(cu_seqlens, ld_slice,
                                      attention_input_type,
                                      num_contexts) -> torch.Tensor:
    """Per-domain view of a full-batch cumulative length tensor.

    The full tensor is indexed by request in batch order. Generation-only
    calls carry generation requests only, so their indices drop the context
    offset; mixed calls splice the domain's context and generation ranges.
    """
    if attention_input_type == AttentionInputType.generation_only:
        return _slice_cu_seqlens(cu_seqlens,
                                 ld_slice["gen_req_start"] - num_contexts,
                                 ld_slice["gen_req_end"] - num_contexts)
    if attention_input_type == AttentionInputType.context_only:
        return _slice_cu_seqlens(cu_seqlens, ld_slice["ctx_req_start"],
                                 ld_slice["ctx_req_end"])
    ctx = _slice_cu_seqlens(cu_seqlens, ld_slice["ctx_req_start"],
                            ld_slice["ctx_req_end"])
    gen = _slice_cu_seqlens(cu_seqlens, ld_slice["gen_req_start"],
                            ld_slice["gen_req_end"])
    return torch.cat((ctx, gen[1:] + ctx[-1]))


def _prepare_locality_domain_mla_gen_state_from_full(
    metadata: TrtllmAttentionMetadata,
    cu_q_seqlens: torch.Tensor,
    cu_kv_seqlens: torch.Tensor,
    fmha_scheduler_counter: torch.Tensor,
    mla_bmm1_scale: Optional[torch.Tensor],
    mla_bmm2_scale: Optional[torch.Tensor],
    total_gen_tokens: int,
) -> None:
    num_locality_domains = metadata.kv_cache_manager.num_locality_domains
    metadata.locality_domain_mla_gen_state = [None] * num_locality_domains
    counters = (
        fmha_scheduler_counter.new_zeros((num_locality_domains, ) +
                                         tuple(fmha_scheduler_counter.shape))
        if fmha_scheduler_counter is not None else None)
    for locality_domain_id in range(num_locality_domains):
        locality_domain_slice = _build_locality_domain_slices(
            metadata,
            locality_domain_id,
            AttentionInputType.generation_only,
            total_gen_tokens=total_gen_tokens,
        )
        if locality_domain_slice is None:
            continue

        gen_req_start = locality_domain_slice[
            'gen_req_start'] - metadata.num_contexts
        gen_req_end = locality_domain_slice[
            'gen_req_end'] - metadata.num_contexts
        counter = counters[locality_domain_id] if counters is not None else None
        # The rope kernel already wrote these and FMHA only reads them, and
        # cumulative lengths start at 0, so a slice from row 0 can be a view.
        if gen_req_start == 0:
            cu_q_seqlens_locality_domain = cu_q_seqlens[:gen_req_end + 1]
            cu_kv_seqlens_locality_domain = cu_kv_seqlens[:gen_req_end + 1]
        else:
            cu_q_seqlens_locality_domain = _slice_cu_seqlens(
                cu_q_seqlens, gen_req_start, gen_req_end)
            cu_kv_seqlens_locality_domain = _slice_cu_seqlens(
                cu_kv_seqlens, gen_req_start, gen_req_end)
        metadata.locality_domain_mla_gen_state[locality_domain_id] = {
            'cu_q_seqlens': cu_q_seqlens_locality_domain,
            'cu_kv_seqlens': cu_kv_seqlens_locality_domain,
            'fmha_scheduler_counter': counter,
            'mla_bmm1_scale': mla_bmm1_scale,
            'mla_bmm2_scale': mla_bmm2_scale,
        }


class TrtllmAttention(AttentionBackend[TrtllmAttentionMetadata]):

    Metadata = TrtllmAttentionMetadata
    # Run context-only calls from the forward's shared TrtllmAttentionMetadata.context_plan.
    cache_context_plan: bool = False
    # FMHA library classes this instance tries before the registry's libraries.
    prepended_fmha_lib_classes: tuple = ()
    # Head dimension per K/V stage of FlashInferTrtllmGenFmha's FP8 paged causal context attention, run through
    # trtllm::fmha_paged_context_fp8; 0 keeps FlashInfer's kernel.
    context_fmha_head_dim_per_stage_kv: int = 0
    # In a context-only step, FlashInferTrtllmGenFmha computes only each request's last output row (the others are
    # zero); every row's K / V is still written.
    context_last_rows_only: bool = False

    # Layer state the native attention op reads through FmhaParams.attn. The
    # generator (scripts/generate_fmha_params.py) collects these annotations;
    # attributes assigned from an annotated __init__ parameter need none.
    num_kv_heads: int
    is_mla_enable: bool
    v_head_dim: int
    rope_params: RopeParams
    q_scaling: float
    predicted_tokens_per_seq: int
    skip_correction_threshold: float
    uses_spcompress: bool
    q_lora_rank: Optional[int]
    kv_lora_rank: Optional[int]
    qk_nope_head_dim: Optional[int]
    qk_rope_head_dim: Optional[int]
    rope_append: Optional[bool]
    rotary_inv_freq: Optional[torch.Tensor]
    rotary_cos_sin: Optional[torch.Tensor]
    position_embedding_type: PositionEmbeddingType
    skip_softmax_stat: torch.Tensor
    quant_mode: QuantMode

    @staticmethod
    def is_sm_version_trtllm_gen_kernel(sm):
        return is_sm_100f(sm)

    def __init__(
        self,
        layer_idx: int,
        num_heads: int,
        head_dim: int,
        num_kv_heads: Optional[int] = None,
        quant_config: Optional[QuantConfig] = None,
        q_scaling: Optional[float] = None,
        pos_embd_params: Optional[PositionalEmbeddingParams] = None,
        mla_params: Optional[MLAParams] = None,
        skip_create_weights_in_init: bool = False,
        attention_chunk_size: Optional[int] = None,
        sparse_params: Optional[SparseParams] = None,
        kv_cache_dtype: str = "auto",
        skip_correction_threshold: float = 0.0,
        gqa_decode: Optional["GqaDecodeSetup"] = None,
        cache_context_plan: bool = False,
        context_fmha_head_dim_per_stage_kv: int = 0,
        context_last_rows_only: bool = False,
        fmha_libs: list[str | type["Fmha"]] | None = None,
        use_fmha_libs_env: bool = True,
        **kwargs,
    ) -> None:
        """
        Initialize the backend.
        Args:
            layer_idx (int): The index of the attention layer in the model.
            num_heads (int): The number of query heads.
            head_dim (int): The size of each attention head (hidden_size // num_heads).
            num_kv_heads (int): The number of kv heads. Defaults to num_heads if None.
            quant_config (QuantConfig): Optional quantization configuration. If None, no quantization is applied.
            q_scaling (float): Scaling factor for QK. Defaults to 1.0 if None.
            pos_embd_params (PositionalEmbeddingParams): Optional parameters defining how positional embedding should be applied.
                                                         If None, positional embedding should be applied by the model before calling the backend.
                                                         Otherwise, the backend is in-charge of applying positional embedding and may cache K without embedding it first.
            mla_params (MLAParams): Optional parameters for MLA. If None, MLA is not enabled.
            sparse_params (SparseParams): Optional sparse-attention backend parameters
                (e.g. skip-softmax). Algorithm-specific fields are documented on the
                corresponding ``SparseParams`` subclass.
            kv_cache_dtype (str): KV-cache dtype selected by ``KvCacheConfig``. Accepted
                values are ``auto``, ``fp8``, ``fp8_ds_mla``, ``nvfp4``, and supported
                torch dtype strings. ``fp8_ds_mla`` selects the packed sparse-MLA cache
                used by DeepSeek-V4 and DSA on SM120/SM121.
            skip_correction_threshold (float): Runtime MLA threshold. Zero disables
                skip-correction.
            gqa_decode (GqaDecodeSetup): Enables the GQA decode FMHA library
                (fmha/gqa_decode.py) for this layer.
            cache_context_plan (bool): Plan a context-only forward once for the
                layers that share its metadata and run the trtllm-gen context
                kernel from that plan (dense, non-sparse layers only).
            context_fmha_head_dim_per_stage_kv (int): See the class attribute.
            context_last_rows_only (bool): See the class attribute.
            fmha_libs: Ordered FMHA names or classes for this layer. None
                uses the default candidates.
            use_fmha_libs_env: Apply TLLM_FMHA_LIBS to the layer's candidates.
        """
        super().__init__(layer_idx, num_heads, head_dim, num_kv_heads,
                         quant_config, **kwargs)
        self.sparse_params = sparse_params
        self.kv_cache_dtype = kv_cache_dtype
        self.use_fp8_ds_mla: bool = kv_cache_dtype == "fp8_ds_mla"
        self.is_mla_enable = mla_params is not None
        sparse_algorithm = getattr(self.sparse_params, "algorithm", None)
        if (self.is_mla_enable and sparse_algorithm in ("deepseek_v4", "dsa")
                and is_sm_120f() and self.kv_cache_dtype != "fp8_ds_mla"):
            raise ValueError(
                "DeepSeek-V4/DSA sparse MLA on SM120/SM121 requires "
                "kv_cache_config.dtype='fp8_ds_mla'.")
        self.mla_params = mla_params or MLAParams()
        self.v_head_dim = self.mla_params.v_head_dim if self.is_mla_enable else head_dim

        rope_params = None
        if pos_embd_params is not None:
            rope_params = pos_embd_params.rope
        self.rope_params = rope_params or RopeParams()

        self.q_scaling = q_scaling or 1.0
        self.predicted_tokens_per_seq = self.mla_params.predicted_tokens_per_seq
        self.attention_chunk_size = attention_chunk_size
        self.skip_correction_threshold = _resolve_skip_correction_threshold(
            skip_correction_threshold,
            get_sm_version(),
            is_mla=self.is_mla_enable)
        self.uses_spcompress = _resolve_uses_spcompress(sparse_params,
                                                        get_sm_version())

        if self.is_mla_enable:
            self.q_lora_rank = self.mla_params.q_lora_rank
            self.kv_lora_rank = self.mla_params.kv_lora_rank
            self.qk_nope_head_dim = self.mla_params.qk_nope_head_dim
            self.qk_rope_head_dim = self.mla_params.qk_rope_head_dim
            self.rope_append = self.mla_params.rope_append
        else:
            self.q_lora_rank = None
            self.kv_lora_rank = None
            self.qk_nope_head_dim = None
            self.qk_rope_head_dim = None
            self.rope_append = None

        self.rotary_inv_freq, self.rotary_cos_sin = self.rope_params.create_rope_const_params(
        )
        self.position_embedding_type = (pos_embd_params.type
                                        if pos_embd_params is not None else
                                        PositionEmbeddingType.learned_absolute)
        self.skip_softmax_stat = torch.zeros(2,
                                             dtype=torch.uint32,
                                             device='cuda')
        self.print_skip_softmax_stat = os.environ.get(
            "TRTLLM_PRINT_SKIP_SOFTMAX_STAT", "0") == "1"

        # Several XQA kernels dereference kvCacheScale[0] without checking
        # for nullptr. FP8 uses unity defaults. Direct backend callers may
        # set layer scales, while INT8 model calls pass calibrated QKV scales.
        self.kv_cache_scaling_factor = torch.ones(1,
                                                  dtype=torch.float32,
                                                  device='cuda')
        self.kv_scale_quant_orig = self.kv_cache_scaling_factor
        self.kv_scale_orig_quant = 1.0 / self.kv_cache_scaling_factor

        self.local_layer_idx: Optional[int] = None
        self._fmha_libs = None if fmha_libs is None else tuple(fmha_libs)
        self._use_fmha_libs_env = use_fmha_libs_env
        self._fmha_manager: Optional[FmhaManager] = None
        self.gqa_decode = gqa_decode
        if context_fmha_head_dim_per_stage_kv < 0 or (
                context_fmha_head_dim_per_stage_kv > 0
                and head_dim % context_fmha_head_dim_per_stage_kv != 0):
            raise ValueError(
                f"context_fmha_head_dim_per_stage_kv="
                f"{context_fmha_head_dim_per_stage_kv} must be 0 or divide "
                f"head_dim={head_dim}.")
        self.context_fmha_head_dim_per_stage_kv = context_fmha_head_dim_per_stage_kv
        self.context_last_rows_only = context_last_rows_only
        # A GQA decode library of this layer, which plans the module's KV append and deferred prologue (set with
        # the FMHA manager).
        self.gqa_decode_fmha: Optional["GqaDecodeFmha"] = None
        self.cache_context_plan = (cache_context_plan and not self.is_mla_enable
                                   and self.sparse_params is None
                                   and not self.print_skip_softmax_stat)
        # Layer part of the context plan key (set with the FMHA manager).
        self._context_plan_layer_key: tuple = ()
        # This layer's instance of the plan's FMHA class, the manager owning it,
        # and the multi-CTA counter rows the instance was prepared for.
        self._context_plan_fmha: Optional["Fmha"] = None
        self._context_plan_fmha_owner: Optional[FmhaManager] = None
        self._context_plan_counter_rows = 0
        self._set_layer_quant_config(self.quant_config)
        if not skip_create_weights_in_init:
            self.update_quant_config(self.quant_config)

    @property
    def uses_dsa_sparse_mla(self) -> bool:
        return getattr(self.sparse_params, "algorithm",
                       None) in ("deepseek_v4", "dsa")

    @property
    def uses_fp4_mla_attention(self) -> bool:
        """Whether this layer executes dense FP4 MLA, not sparse NVFP4 storage."""
        return (self.is_mla_enable and self.has_fp4_kv_cache
                and self.sparse_params is None)

    @property
    def has_fp8_context_mla(self) -> bool:
        """Whether MLA context attention with an FP8 KV cache runs the op's FP8
        context MLA FMHA, which reads FP8 Q, K and V."""
        return (self.is_mla_enable and self.has_fp8_kv_cache
                and _has_fp8_context_mla_fmha(get_sm_version()))

    def prewarm_fmha(self, config: "FmhaPrewarmConfig",
                     attempted: set[type["Fmha"]]) -> None:
        """Prewarm the initialized manager's eligible libraries, once per library."""
        manager = getattr(self, "_fmha_manager", None)
        if manager is not None:
            manager.prewarm(config, attempted)

    def _set_layer_quant_config(self,
                                quant_config: Optional[QuantConfig]) -> None:
        self.quant_config = quant_config or QuantConfig()
        self._int8_kv_validation_key: Optional[tuple] = None
        self._int8_kv_validation_scales: tuple[Optional[torch.Tensor],
                                               Optional[torch.Tensor]] = (None,
                                                                          None)
        self.quant_mode = self.quant_config.layer_quant_mode
        self.has_int8_kv_cache = self.quant_config.layer_quant_mode.has_int8_kv_cache(
        )
        if (self.has_int8_kv_cache
                and self.quant_config.layer_quant_mode.has_any_quant(
                    exclude_kv_cache=True)):
            raise ValueError(
                "INT8 KV cache currently requires unquantized FP16/BF16 projections."
            )
        if self.has_int8_kv_cache and (self.is_mla_enable
                                       or self.sparse_params is not None):
            raise ValueError(
                "INT8 KV cache does not support MLA or sparse attention.")

        if self.has_int8_kv_cache:
            sm = get_sm_version()
            if sm >= 100:
                raise ValueError(
                    f"INT8 KV cache requires the pre-Blackwell decode path, got SM{sm}. "
                    "Use FP8 KV cache with FP8-calibrated scales where supported."
                )

        self.has_fp8_qdq = self.has_fp8_kv_cache = self.has_nvfp4 = False
        if self.quant_config is not None:
            self.has_fp8_kv_cache = self.quant_config.layer_quant_mode.has_fp8_kv_cache(
            )
            self.has_fp4_kv_cache = self.quant_config.layer_quant_mode.has_fp4_kv_cache(
            )

            self.has_fp8_qdq = self.quant_config.layer_quant_mode.has_fp8_qdq()
            self.has_fp8_block_wise = self.quant_config.layer_quant_mode.has_fp8_block_scales(
            )
            self.has_fp8_rowwise = self.quant_config.layer_quant_mode.has_fp8_rowwise(
            )
            self.has_nvfp4 = self.quant_config.layer_quant_mode.has_nvfp4()
            self.has_w4a8_nvfp4_fp8 = self.quant_config.layer_quant_mode.has_w4a8_nvfp4_fp8(
            )

    def update_quant_config(self, new_quant_config: Optional[QuantConfig]):
        self._set_layer_quant_config(new_quant_config)
        self._rebuild_fmha_manager()

    def _rebuild_fmha_manager(self) -> None:
        manager = FmhaManager(self,
                              fmha_libs=self._fmha_libs,
                              use_fmha_libs_env=self._use_fmha_libs_env)
        self._fmha_manager = manager
        # Every layer input of the FMHA selection and of the context workspace size.
        self._context_plan_layer_key = ()
        if self.cache_context_plan:
            self._context_plan_layer_key = (tuple(
                type(fmha) for fmha in manager.fmha_libs), self.num_heads,
                                            self.num_kv_heads, self.head_dim,
                                            self.rope_dim, self.quant_mode,
                                            self.position_embedding_type,
                                            self.attention_chunk_size,
                                            self.q_scaling, self.kv_cache_dtype)
        from .fmha.gqa_decode import GqaDecodeFmha
        self.gqa_decode_fmha = next(
            (fmha
             for fmha in manager.fmha_libs if isinstance(fmha, GqaDecodeFmha)),
            None)

    @classmethod
    def runtime_workspace_bytes_per_token(cls, model_config: "ModelConfig",
                                          mapping: "Mapping") -> int:
        """Context-MLA workspace sized by summed attended KV length.

        Dense fp8 context-MLA stages expanded K/V. NVFP4 sparse MLA stages
        selected latent rows in fp8 plus selection/scan workspace. Cached
        tokens can grow both beyond the fresh-prefill profiling floor.
        """
        config = model_config.pretrained_config
        if not is_mla(config):
            return 0
        quant_config = model_config.quant_config
        quant_mode = getattr(quant_config, "quant_mode", None)
        sparse_algorithm = getattr(model_config.sparse_attention_config,
                                   "algorithm", None)
        nvfp4_dsa_context = (quant_mode is not None and getattr(
            quant_mode, "has_fp4_kv_cache", lambda: False)()
                             and sparse_algorithm == "dsa"
                             and get_sm_version() >= 100)
        if nvfp4_dsa_context:
            # The output row has one fp8 value per latent element. The gather
            # also allocates three int32 arrays, CUB scan storage, and aligned
            # padding; 64 B/token is a conservative bound for that auxiliary
            # workspace.
            nvfp4_gather_aux_bytes_per_token = 64
            return int(config.kv_lora_rank + config.qk_rope_head_dim +
                       nvfp4_gather_aux_bytes_per_token)

        nvfp4_dsv4_context = (quant_mode is not None and getattr(
            quant_mode, "has_fp4_kv_cache", lambda: False)()
                              and sparse_algorithm == "deepseek_v4"
                              and get_sm_version() >= 100)
        if nvfp4_dsv4_context:
            compress_ratios = [
                ratio for ratio in getattr(model_config.sparse_attention_config,
                                           "compress_ratios", []) if ratio > 1
            ]
            if not compress_ratios:
                return 0
            # Context compaction allocates one fp8 latent row and its
            # selection/scan workspace per active compressed token. Express
            # that in raw-KV-token units for the estimator and use the least
            # compressed layer as the whole-model upper bound.
            min_compress_ratio = min(compress_ratios)
            latent_dim = config.kv_lora_rank + config.qk_rope_head_dim
            nvfp4_gather_aux_bytes_per_compressed_token = 64
            return math.ceil(
                (latent_dim + nvfp4_gather_aux_bytes_per_compressed_token) /
                min_compress_ratio)

        if sparse_algorithm == "csa2":
            from .sparse.csa2.backend import CSA2TrtllmAttention
            return CSA2TrtllmAttention.runtime_workspace_bytes_per_token(
                model_config, mapping)

        has_fp4_kv_cache = (quant_mode is not None and getattr(
            quant_mode, "has_fp4_kv_cache", lambda: False)())
        # Dense FP4 MLA attends the current chunk and every cached-prefix
        # partition through the FP8 context kernel, even though the
        # model-wide cache quantization is NVFP4.
        nvfp4_uses_fp8_context = (has_fp4_kv_cache and
                                  model_config.sparse_attention_config is None)
        if has_fp4_kv_cache and is_kimi_k3(config):
            # Kimi K3 with an NVFP4 KV cache keeps FP8 fallback MLA layers,
            # which stage the same context buffers as an all-FP8 model when
            # this pipeline stage holds one of them.
            fp8_fallback_layers = get_kimi_k3_fp8_kv_layer_ids(
                config, nvfp4_enabled=True, mapping=mapping)
            if fp8_fallback_layers and fp8_fallback_layers.intersection(
                    mapping.pp_layers(config.num_hidden_layers)):
                nvfp4_uses_fp8_context = True
        fp8_context_mla = (quant_mode is not None
                           and (quant_mode.has_fp8_kv_cache()
                                or nvfp4_uses_fp8_context)
                           and _has_fp8_context_mla_fmha(get_sm_version()))
        if not fp8_context_mla:
            return 0
        # Attention-DP runs the full head set per rank; otherwise heads shard across TP (mirror
        # mNumAttnHeads).
        attn_tp = 1 if mapping.enable_attention_dp else mapping.tp_size
        num_attn_heads = config.num_attention_heads // attn_tp
        # Helix context attention splits the heads further across CP, except
        # under a sparse MLA adapter (mirrors MLA.num_context_heads); this
        # workspace is staged only by context.
        sparse_mla_adapter = has_sparse_mla_hooks(sparse_algorithm)
        if mapping.has_cp_helix() and not sparse_mla_adapter:
            num_attn_heads //= mapping.cp_size
        # The buffer is skipped only where AttentionOp::useSparseMLA() holds, which needs all three of:
        #   * DSA / DeepSeek-V4 -- only these lower to the absorption path that reads K/V from the paged
        #     cache. Skip-softmax passes no sparse indices to C++, and its ignore-list can exclude a layer,
        #     so those layers still run dense MLA. The workspace is shared, so one dense layer forces the
        #     reserve.
        #   * SM 100 family -- where mUseTllmGen is true.
        #   * short-seq MHA fallback off -- it routes short contexts back through the dense path.
        # Match the runtime predicate, not just "a sparse config exists": over-reserving costs KV pool,
        # under-reserving OOMs mid-forward.
        sparse_mla = (sparse_algorithm in ("dsa", "deepseek_v4")
                      and is_sm_100f())
        from .sparse.dsa.module import _get_short_seq_mha_threshold

        short_seq_mha_enabled = _get_short_seq_mha_threshold() > 0
        stages_no_buffer = sparse_mla and not short_seq_mha_enabled
        return int(
            thop.get_context_mla_workspace_bytes_per_token(
                num_attn_heads=num_attn_heads,
                qk_rope_head_dim=config.qk_rope_head_dim,
                qk_nope_head_dim=config.qk_nope_head_dim,
                v_head_dim=config.v_head_dim,
                fp8_context_mla=fp8_context_mla,
                # Paged context MLA always uses separate Q/KV input; the term is otherwise gated to 0.
                separate_q_and_kv_input=True,
                sparse_mla=stages_no_buffer,
            ))

    @classmethod
    def runtime_workspace_min_tokens(
        cls,
        model_config: "ModelConfig",
        mapping: "Mapping",
        *,
        max_num_tokens: int,
        runtime_features: AttentionRuntimeFeatures,
    ) -> int:
        """Dense FP8 context MLA's complete chunked-prefill K/V staging capacity."""
        if (not is_mla(model_config.pretrained_config)
                or not runtime_features.chunked_prefill):
            return 0
        if not cls.runtime_workspace_is_chunked_prefill_bounded(model_config):
            return 0
        # Mirrors MLA::contextWorkspaceLayout's buffer_batch_size * query_tokens floor
        # and the cached-partition capacity prepared by this backend's metadata.
        return runtime_features.chunked_prefill_buffer_batch_size * max_num_tokens

    @classmethod
    def runtime_workspace_profiled_tokens(
        cls,
        model_config: "ModelConfig",
        *,
        profiled_prompt_len: int,
        max_num_tokens: int,
        max_batch_size: int,
    ) -> int:
        """Credit only the dense staging used by the profiling attention route."""
        sparse_algorithm = getattr(model_config.sparse_attention_config,
                                   "algorithm", None)
        if (sparse_algorithm == "dsa"
                and model_config.quant_config.quant_mode.has_fp8_kv_cache()
                and is_sm_100f(get_sm_version())):
            from .sparse.dsa.module import _get_short_seq_mha_threshold

            threshold = _get_short_seq_mha_threshold()
            if 0 < threshold < profiled_prompt_len:
                return 0
        return min(max_num_tokens, max_batch_size * profiled_prompt_len)

    @classmethod
    def runtime_workspace_fixed_bytes(cls, model_config: "ModelConfig",
                                      mapping: "Mapping", *,
                                      max_batch_size: int, max_num_tokens: int,
                                      max_seq_len: int,
                                      enable_cuda_graph: bool) -> int:
        if getattr(model_config.sparse_attention_config, "algorithm",
                   None) != "csa2":
            return 0
        from .sparse.csa2.backend import CSA2TrtllmAttention
        return CSA2TrtllmAttention.runtime_workspace_fixed_bytes(
            model_config,
            mapping,
            max_batch_size=max_batch_size,
            max_num_tokens=max_num_tokens,
            max_seq_len=max_seq_len,
            enable_cuda_graph=enable_cuda_graph)

    @classmethod
    def runtime_workspace_is_chunked_prefill_bounded(
            cls, model_config: "ModelConfig") -> bool:
        """NVFP4 sparse MLA gathers from the complete attended prefix."""
        config = model_config.pretrained_config
        if not is_mla(config):
            return True
        quant_config = model_config.quant_config
        quant_mode = getattr(quant_config, "quant_mode", None)
        sparse_algorithm = getattr(model_config.sparse_attention_config,
                                   "algorithm", None)
        if sparse_algorithm == "csa2":
            return False
        return not (quant_mode is not None
                    and getattr(quant_mode, "has_fp4_kv_cache", lambda: False)()
                    and sparse_algorithm in ("dsa", "deepseek_v4")
                    and get_sm_version() >= 100)

    def get_local_layer_idx(self, metadata: TrtllmAttentionMetadata) -> int:
        if self.local_layer_idx is not None:
            return self.local_layer_idx
        if metadata.kv_cache_manager is None:
            # Uncached: recomputed each call until a cache manager appears.
            return self.layer_idx
        self.local_layer_idx = metadata.kv_cache_manager.layer_offsets[
            self.layer_idx]
        return self.local_layer_idx

    def get_fp4_mla_local_layer_idx(self,
                                    metadata: TrtllmAttentionMetadata) -> int:
        """Return the compact index used by FP4 MLA-only side pools."""
        local_layer_idx = self.get_local_layer_idx(metadata)
        if metadata.kv_cache_manager is None:
            return local_layer_idx
        layout = fp4_mla_cache_layout(metadata.kv_cache_manager)
        if layout is None:
            raise RuntimeError(
                "FP4 MLA requires a cache manager with compact layer mapping.")
        return layout._fp4_mla_compact_layer_idx(local_layer_idx)

    def use_nvfp4_output(
        self,
        metadata: TrtllmAttentionMetadata,
        attention_mask: AttentionMask,
    ) -> bool:
        # Not running NVFP4
        if not self.has_nvfp4:
            return False

        # Default enabled, but allow manual disabling through `TRTLLM_ENABLE_ATTENTION_NVFP4_OUTPUT=0`
        if not os.environ.get("TRTLLM_ENABLE_ATTENTION_NVFP4_OUTPUT",
                              "1") == "1":
            return False

        use_paged_context_fmha = (
            metadata.runtime_features.chunked_prefill
            or metadata.runtime_features.cache_reuse
            or metadata.runtime_features.has_speculative_draft_tokens
        ) if metadata.runtime_features else False

        return self._is_nvfp4_output_kernel_available(
            tokens_per_block=metadata.tokens_per_block,
            attention_mask=attention_mask,
            use_paged_context_fmha=use_paged_context_fmha,
            is_mla_enable=self.is_mla_enable,
        )

    def get_quantize_output_dtype(
            self, use_nvfp4_output: bool) -> Optional[torch.dtype]:
        if use_nvfp4_output:
            # Use UINT8 as the container dtype for NVFP4.
            return torch.uint8
        elif (self.has_fp8_qdq or self.has_nvfp4 or self.has_fp8_block_wise
              or self.has_fp8_rowwise
              or self.has_w4a8_nvfp4_fp8) and (self.has_fp8_kv_cache
                                               or self.has_fp4_kv_cache):
            return torch.float8_e4m3fn
        return None

    def _compute_flash_mla_metadata(self,
                                    metadata: TrtllmAttentionMetadata) -> None:
        num_generations = metadata.num_generations
        if num_generations <= 0:
            return

        generation_slice = slice(metadata.num_contexts,
                                 metadata.num_contexts + num_generations)
        generation_kv_lens = metadata.kv_lens_cuda_runtime[generation_slice]
        generation_num_splits = metadata.flash_mla_num_splits[:num_generations +
                                                              1]

        s_q = int(metadata.seq_lens[metadata.num_contexts].item())

        thop.compute_flash_mla_metadata(
            generation_kv_lens,
            metadata.flash_mla_tile_scheduler_metadata,
            generation_num_splits,
            num_generations,
            s_q,
            self.num_heads,
            1,
            self.kv_lora_rank,
        )

    def _quantize_sage_inputs(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> Optional[SageQuantized]:
        """Quantize the Sage inputs of block-sparse and V-smoothing calls.

        The attention op quantizes dense SageAttention inside its kernels and
        cannot add a V mean back, so only block-sparse calls and calls with V
        smoothing are quantized here, given separate Q, K, and V without a KV
        cache. Each FMHA library decides whether it takes the quantized inputs;
        the attention op ignores them.
        """
        qk_quant_dtype = forward_args.sage_attn_qk_dtype
        if (qk_quant_dtype is None or k is None or v is None
                or metadata.kv_cache_manager is not None):
            return None
        inputs = forward_args.sparse_runtime_params.block_sparse_inputs
        if inputs is None and not forward_args.sage_attn_smooth_v:
            return None
        num_seqs = metadata.num_contexts
        # Device lengths add no host-to-device copy during CUDA Graph capture.
        cu_seqlens_q = torch.zeros(num_seqs + 1,
                                   dtype=torch.int32,
                                   device=q.device)
        cu_seqlens_kv = torch.zeros_like(cu_seqlens_q)
        cu_seqlens_q[1:] = metadata.seq_lens_cuda[:num_seqs].cumsum(
            0, dtype=torch.int32)
        cu_seqlens_kv[1:] = metadata.seq_lens_kv_cuda[:num_seqs].cumsum(
            0, dtype=torch.int32)
        quantized = sage_quantize(
            q.view(-1, self.num_heads, self.head_dim),
            k.view(-1, self.num_kv_heads, self.head_dim),
            v.view(-1, self.num_kv_heads, self.head_dim),
            cu_seqlens_q,
            cu_seqlens_kv,
            q_block_size=forward_args.sage_attn_num_elts_per_blk_q,
            k_block_size=forward_args.sage_attn_num_elts_per_blk_k,
            qk_quant_dtype=qk_quant_dtype,
            smooth_k=forward_args.sage_attn_smooth_k,
            smooth_v=forward_args.sage_attn_smooth_v,
        )
        if inputs is None or not inputs.use_proxy_routes:
            return quantized
        # The K/V block means of proxy routes dequantize like the keys and
        # values they stand for: every mean is a key of its sequence with a
        # scale of its own, and reuses the V scales and means of this call.
        batch, blocks = inputs.k_summary.shape[:2]
        cu_seqlens_blocks = torch.arange(0, (batch + 1) * blocks,
                                         blocks,
                                         dtype=torch.int32,
                                         device=q.device)
        summary = sage_quantize(None,
                                inputs.k_summary.flatten(0, 1),
                                inputs.v_summary.flatten(0, 1),
                                None,
                                cu_seqlens_blocks,
                                k_block_size=1,
                                qk_quant_dtype=qk_quant_dtype,
                                stats=quantized)
        return quantized._replace(
            k_summary=summary.k.view(inputs.k_summary.shape),
            v_summary=summary.v.view(inputs.v_summary.shape),
            k_summary_scale=summary.k_scale)

    def _ensure_rope_table_size(self, required_max_positions: int) -> None:
        floats_per_position = self.rope_params.dim * (
            2 if self.rope_params.duplicate_data else 1)
        table_max_positions = (self.rotary_cos_sin.numel() //
                               floats_per_position
                               if self.rotary_cos_sin is not None else 0)
        self.rope_params.max_positions = max(self.rope_params.max_positions,
                                             table_max_positions,
                                             required_max_positions)
        if required_max_positions > table_max_positions:
            self.rotary_inv_freq, self.rotary_cos_sin = (
                self.rope_params.create_rope_const_params())

    def _has_fmha_lib(self, fmha_cls: type) -> bool:
        """Whether this layer enables ``fmha_cls``, alone or in the native fallback group."""
        manager = self._fmha_manager
        assert manager is not None
        return any(
            isinstance(fmha, (fmha_cls, FallbackFmha))
            for fmha in manager.fmha_libs)

    def _is_nvfp4_output_kernel_available(
        self,
        *,
        tokens_per_block: Optional[int] = None,
        attention_mask: PredefinedAttentionMask = PredefinedAttentionMask.
        CAUSAL,
        use_paged_context_fmha: bool = False,
        is_mla_enable: bool = False,
    ) -> bool:
        if attention_mask == PredefinedAttentionMask.CAUSAL:
            mask_type = AttentionMaskType.causal
        elif attention_mask == PredefinedAttentionMask.FULL:
            mask_type = AttentionMaskType.padding
        else:
            raise ValueError("Unexpected attention mask type")

        return torch.ops.trtllm.attention_supports_nvfp4_output(
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            tokens_per_block,
            int(mask_type),
            self.quant_mode,
            use_paged_context_fmha,
            is_mla_enable,
            self._has_fmha_lib(TrtllmGenFmha),
            self._has_fmha_lib(FmhaV2Fmha),
            self._has_fmha_lib(XqaFmha),
        )

    def out_head_size(self, is_gen_only: bool) -> int:
        """Per-head width of the attention output for this phase.

        Single source of truth for the output buffer `create_output` allocates and
        the view a phased FMHA library takes over it; the two must not drift. MLA
        generation writes the latent (plus the rope part when it is not appended in
        place), while MLA context writes the already-projected V head.
        """
        if not self.is_mla_enable:
            return self.head_dim
        if not is_gen_only:
            return self.v_head_dim
        return (self.kv_lora_rank if self.rope_append else self.kv_lora_rank +
                self.qk_rope_head_dim)

    def _is_variable_window_kernel_available(
        self,
        *,
        dtype: torch.dtype,
        output_dtype: torch.dtype,
        metadata: TrtllmAttentionMetadata,
    ) -> bool:
        return torch.ops.trtllm.attention_supports_variable_window(
            dtype,
            output_dtype,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            metadata.tokens_per_block,
            self.quant_mode,
            metadata.max_num_requests,
            metadata.max_context_length,
            metadata.max_seq_len,
            self.attention_chunk_size,
            metadata.kv_cache_manager is not None,
            metadata.use_paged_context_fmha,
            self._has_fmha_lib(TrtllmGenFmha),
            self._has_fmha_lib(FmhaV2Fmha),
        )

    def create_output(self, q, *, is_quantize_output: bool,
                      metadata: TrtllmAttentionMetadata,
                      attention_mask: AttentionMask, is_gen_only: bool,
                      **kwargs) -> List[torch.Tensor]:
        use_nvfp4_output = False
        out_dtype = None
        if is_quantize_output:
            use_nvfp4_output = self.use_nvfp4_output(metadata, attention_mask)
            out_dtype = self.get_quantize_output_dtype(use_nvfp4_output)

        num_tokens = q.size(0)
        if out_dtype is None:
            out_dtype = q.dtype
        v_head_size = self.out_head_size(is_gen_only)
        # Padded token-mode encoder graph replays leave rows no sequence covers
        # (past the last sequence or between fixed slots); they must stay finite
        # for the masked K/V loads of the next layer.
        new_output = (q.new_zeros
                      if metadata.zero_fill_attention_output else q.new_empty)
        if use_nvfp4_output:
            num_nvfp4_elements_per_container = 2
            scaling_vector_size = 16
            size_per_token = self.num_heads * v_head_size
            output = new_output(
                (num_tokens,
                 size_per_token // num_nvfp4_elements_per_container),
                dtype=torch.uint8)
            padded_row, padded_col = compute_swizzled_sf_shape(
                num_tokens, size_per_token // scaling_vector_size)
            output_sf = new_output(padded_row * padded_col, dtype=torch.uint8)
            return [output, output_sf]
        return [
            new_output((num_tokens, self.num_heads * v_head_size),
                       dtype=out_dtype)
        ]

    @property
    def rope_dim(self) -> int:
        return self.rope_params.dim

    @property
    def rope_base(self) -> float:
        return self.rope_params.theta

    @property
    def rope_scale_type(self) -> RotaryScalingType:
        return self.rope_params.scale_type

    @property
    def rope_scale(self) -> float:
        return self.rope_params.scale

    @property
    def rope_short_m_scale(self) -> float:
        return self.rope_params.short_m_scale

    @property
    def rope_long_m_scale(self) -> float:
        return self.rope_params.long_m_scale

    @property
    def rope_max_positions(self) -> int:
        return self.rope_params.max_positions

    @property
    def rope_original_max_positions(self) -> int:
        return self.rope_params.original_max_positions

    def _validate_int8_kv_cache_inputs(
        self,
        q: torch.Tensor,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> None:
        """Reuse invariant checks until inputs or versioned scale buffers change."""
        orig_quant = forward_args.kv_scale_orig_quant
        quant_orig = forward_args.kv_scale_quant_orig
        use_cache = (metadata.kv_cache_params is not None
                     and metadata.kv_cache_params.use_cache)
        key = None
        if (orig_quant is not None and quant_orig is not None
                and not orig_quant.is_inference()
                and not quant_orig.is_inference()):
            key = (q.dtype, q.device, use_cache, metadata.is_cross,
                   metadata.enable_helix, orig_quant.dtype, orig_quant.device,
                   orig_quant.numel(), orig_quant.data_ptr(),
                   orig_quant._version, quant_orig.dtype, quant_orig.device,
                   quant_orig.numel(), quant_orig.data_ptr(),
                   quant_orig._version)
        capturing = torch.cuda.is_current_stream_capturing()
        if (key is None or key != self._int8_kv_validation_key
                or orig_quant is not self._int8_kv_validation_scales[0]
                or quant_orig is not self._int8_kv_validation_scales[1]):
            if q.dtype not in (torch.float16, torch.bfloat16):
                raise ValueError(
                    "INT8 KV cache requires FP16 or BF16 attention inputs.")
            if not use_cache:
                raise ValueError("INT8 KV cache requires an active KV cache.")
            if metadata.is_cross or metadata.enable_helix:
                raise ValueError(
                    "INT8 KV cache does not support cross-attention or context parallelism."
                )
            for scale in (orig_quant, quant_orig):
                if (scale is None or scale.dtype != torch.float32
                        or scale.device != q.device or scale.numel() != 1):
                    raise ValueError(
                        "INT8 KV cache requires scalar float32 KV scales "
                        "on the attention input device.")
            if not capturing:
                _validate_int8_kv_scale_values(orig_quant, quant_orig)
                self._int8_kv_validation_key = key
                self._int8_kv_validation_scales = (orig_quant, quant_orig)
        if capturing:
            # Replay can update buffers without advancing host version counters.
            # Every captured invocation must check the live scale values.
            self._int8_kv_validation_key = None
            _validate_int8_kv_scale_values(orig_quant, quant_orig)

        # Context prefixes and paged-context selection vary with each batch.
        if metadata.use_paged_context_fmha or (
                metadata.num_contexts > 0
                and any(n > 0 for n in metadata.kv_cache_params.
                        num_cached_tokens_per_seq[:metadata.num_contexts])):
            raise ValueError(
                "INT8 KV cache does not support paged context attention or cached prefill."
            )

    def forward(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: TrtllmAttentionMetadata,
        forward_args: Optional[AttentionForwardArgs] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Execute the TRTLLM attention backend."""
        forward_args = merge_attention_forward_args(forward_args, kwargs)
        forward_args.softmax_stats_is_lse = False
        has_variable_window_starts = (forward_args.variable_window_token_starts
                                      is not None)
        has_variable_window_ends = forward_args.variable_window_token_ends is not None
        if has_variable_window_starts != has_variable_window_ends:
            raise ValueError(
                "variable_window_token_starts and variable_window_token_ends "
                "must be provided together")
        if (has_variable_window_starts and forward_args.attention_input_type
                == AttentionInputType.generation_only):
            raise ValueError(
                "variable-window bounds are supported only for context attention"
            )
        if self.has_int8_kv_cache:
            # Direct XQA callers can set a layer-level scale pair. Never
            # combine a partial per-call override with a layer default.
            if (forward_args.kv_scale_orig_quant is None
                    and forward_args.kv_scale_quant_orig is None):
                forward_args.kv_scale_orig_quant = self.kv_scale_orig_quant
                forward_args.kv_scale_quant_orig = self.kv_scale_quant_orig
            self._validate_int8_kv_cache_inputs(q, metadata, forward_args)
        if self.cache_context_plan and not has_variable_window_starts and self._run_context_plan(
                q, k, v, metadata, forward_args):
            return forward_args.output
        assert isinstance(
            metadata,
            TrtllmAttentionMetadata,
        )
        token_major_view = (metadata.token_major_gen_view()
                            if forward_args.attention_input_type
                            == AttentionInputType.generation_only else None)
        if metadata.enable_flash_mla and token_major_view is not None:
            raise ValueError(
                "FlashMLA does not support ragged token-major generation; "
                "disable FlashMLA for this layout.")
        # Cross-attention uses the THOP path; the trtllm-gen backend API does
        # not carry encoder K/V tensors yet.

        # Sparse mqa/gqa attention uses generation kernel which reads Q from qPtr (separate buffer).
        # Force paged context FMHA so QKV preprocessing writes Q to q_buf_2_.
        if (self.sparse_params is not None and getattr(
                self.sparse_params, 'algorithm', None) == 'mqa_gqa'):
            metadata.use_paged_context_fmha = True

        if self.is_mla_enable:
            # Context MLA uses separate qkv instead of paged_context_fmha
            metadata.use_paged_context_fmha = False

        if (forward_args.enable_dsv4_epilogue_fusion and
            (forward_args.output is None or forward_args.output_sf is None)):
            raise ValueError(
                "DSv4 epilogue fusion requires caller-provided output and "
                "output_sf buffers.")

        if forward_args.output is None:
            is_gen_only = (forward_args.attention_input_type ==
                           AttentionInputType.generation_only)
            outputs = self.create_output(
                q,
                is_quantize_output=forward_args.out_scale is not None,
                metadata=metadata,
                attention_mask=forward_args.attention_mask,
                use_paged_context_fmha=metadata.use_paged_context_fmha,
                is_mla_enable=self.is_mla_enable,
                is_gen_only=is_gen_only,
            )
            forward_args.output = outputs[0]
            forward_args.output_sf = outputs[1] if len(outputs) == 2 else None

        has_q_only = False
        if self.is_mla_enable:
            forward_args.is_fused_qkv = False
            forward_args.update_kv_cache = True
            has_q_only = k is None and v is None
        elif not metadata.is_cross and k is None and v is None:
            q_hidden_size = self.num_heads * self.head_dim
            qkv_hidden_size = q_hidden_size + 2 * self.num_kv_heads * self.head_dim
            has_q_only = q.size(-1) == q_hidden_size
            forward_args.is_fused_qkv = q.size(-1) == qkv_hidden_size
            forward_args.update_kv_cache = not has_q_only
        else:
            forward_args.is_fused_qkv = not metadata.is_cross and k is None
            forward_args.update_kv_cache = not metadata.is_cross or k is not None
        has_fused_qkv = forward_args.is_fused_qkv and k is None and v is None
        has_unfused_kv = (not forward_args.is_fused_qkv and k is not None
                          and v is not None)
        uses_cached_cross_kv = (metadata.is_cross
                                and not forward_args.update_kv_cache
                                and k is None and v is None)
        assert (has_fused_qkv or has_unfused_kv or has_q_only
                or uses_cached_cross_kv)
        # `quant_scale_qkv` only makes sense paired with `quant_q_buffer`: the
        # C++ op interprets the buffer as the destination of a pre-quantized
        # FP8 Q for the DSv4 fused norm+RoPE path. `quant_q_buffer` alone is
        # still valid for the regular FP8-KV-cache path.
        assert (forward_args.quant_scale_qkv is None
                or forward_args.quant_q_buffer is not None), (
                    "quant_scale_qkv requires quant_q_buffer to be set")
        if forward_args.cu_q_seqlens is None:
            forward_args.cu_q_seqlens = metadata.cu_q_seqlens
        if forward_args.cu_kv_seqlens is None:
            forward_args.cu_kv_seqlens = metadata.cu_kv_seqlens

        # Testing only: ``mla_rope_generation`` normally rotates q_pe, appends the
        # new latent to the paged cache, and fills the trtllm-gen scheduler
        # buffers (cumulative q/kv seqlens + the FMHA scheduler counter). When the
        # harness sets ``skip_mla_rope_generation`` it feeds a pre-RoPE'd fused_q,
        # so we skip only the RoPE and do the append + scheduler init here: the
        # generation FMHA only reads the cache, and the fallback path needs the
        # scheduler buffers (the flashinfer trtllm-gen decode kernel ignores them).
        if (self.is_mla_enable and forward_args.skip_mla_rope_generation
                and not getattr(self, "use_fp8_ds_mla", False)
                and forward_args.attention_input_type
                == AttentionInputType.generation_only):
            num_ctx = metadata.num_contexts
            n_gen = metadata.num_generations
            # Use the GPU-resident length tensors (no host->device copy) so this
            # stays CUDA-graph-capturable.
            gen_q_lens = metadata.seq_lens_cuda[num_ctx:num_ctx + n_gen].to(
                torch.int32)
            gen_kv_lens = metadata.kv_lens_cuda_runtime[num_ctx:num_ctx +
                                                        n_gen].to(torch.int32)
            cu_q = torch.zeros(n_gen + 1, dtype=torch.int32, device=q.device)
            cu_kv = torch.zeros(n_gen + 1, dtype=torch.int32, device=q.device)
            cu_q[1:] = torch.cumsum(gen_q_lens, dim=0).to(
                torch.int32) * self.num_heads
            cu_kv[1:] = torch.cumsum(gen_kv_lens, dim=0).to(torch.int32)
            forward_args.cu_q_seqlens = cu_q
            forward_args.cu_kv_seqlens = cu_kv
            if forward_args.fmha_scheduler_counter is None:
                forward_args.fmha_scheduler_counter = torch.zeros(
                    1, dtype=torch.uint32, device=q.device)
            else:
                forward_args.fmha_scheduler_counter.zero_()
            assert forward_args.latent_cache is not None
            # Hybrid (mamba/masked-layer) KV managers take the graph-safe
            # append; the same predicate interface.py uses to detect hybrid
            # managers for mamba metadata. Dense MLA models keep the
            # host-side path unchanged.
            if (metadata.kv_cache_manager is not None
                    and metadata.kv_cache_manager.keeps_recurrent_state):
                from .utils import \
                    append_mla_latent_cache_generation_cuda_graph_safe

                # The write positions must come from device tensors: the host
                # lists (request ids, seq lens, cached-token counts) are
                # frozen into the graph at capture time and corrupt the cache
                # on replay. The helper falls back to the host-side loop for
                # eager forwards only; under CUDA graphs it scatters
                # device-side for any uniform q_len (1 for plain decode,
                # 1 + draft_len for padded spec-dec verification batches).
                append_mla_latent_cache_generation_cuda_graph_safe(
                    metadata,
                    # NOTE: get_buffers / layer_offsets take the GLOBAL layer
                    # index (they map through layer_offsets internally).
                    # Passing the local offset double-maps and breaks hybrid
                    # models whose KV manager covers a masked layer subset
                    # (e.g. Kimi K3).
                    self.layer_idx,
                    forward_args.latent_cache,
                )
            else:
                # TODO(TRTLLM-15193): this host-side path freezes write
                # positions at CUDA graph capture time and may corrupt the
                # cache on replay IF a non-hybrid MLA model reaches this path
                # under graph capture. Investigate whether that is reachable;
                # if so, the graph-safe branch above is a correctness fix to
                # generalize, not an optimization.
                from .utils import append_mla_latent_cache
                append_mla_latent_cache(
                    metadata.kv_cache_manager,
                    self.get_local_layer_idx(metadata),
                    metadata.request_ids,
                    metadata.seq_lens.tolist(),
                    metadata.kv_cache_params.num_cached_tokens_per_seq,
                    forward_args.latent_cache,
                    kv_layout=metadata.kv_layout,
                    seq_start=num_ctx,
                )

        forward_args.sparse_runtime_params = prepare_sparse_runtime_params(
            self, q, k, v, metadata, forward_args)

        # Compute FlashMLA tile-scheduler metadata once per forward pass.
        # The flag is invalidated whenever FlashMLA inputs change. The metadata
        # must always match the compacted generation sub-batch, which is also
        # the layout used by block_ids_per_seq.
        if (metadata.enable_flash_mla and forward_args.attention_input_type
                != AttentionInputType.context_only
                and metadata.num_generations > 0
                and not metadata._flash_mla_metadata_valid):
            self._compute_flash_mla_metadata(metadata)
            metadata._flash_mla_metadata_valid = True

        # Blackwell first_sparse: refresh at layer 0 before kernel launch.
        if self.get_local_layer_idx(metadata) == 0 and (
                metadata.spec_bl_tree_first_sparse_mask_offset_kv is not None
                and metadata._seq_lens_cuda is not None):
            metadata.update_blackwell_first_sparse_mask_offset()

        if metadata.is_cross:
            if k is not None and v is not None:
                k_flat = k.contiguous().view(k.shape[0], -1)
                v_flat = v.contiguous().view(v.shape[0], -1)
                forward_args.cross_kv = torch.cat([k_flat, v_flat],
                                                  dim=1).contiguous()

            q_hidden_size = self.num_heads * self.head_dim
            kv_hidden_size = self.num_kv_heads * self.head_dim
            qkv_hidden_size = q_hidden_size + 2 * kv_hidden_size
            if q.shape[1] == q_hidden_size:
                fused_q = q.new_zeros((q.shape[0], qkv_hidden_size))
                fused_q[:, :q_hidden_size].copy_(q)
                q = fused_q
            else:
                assert q.shape[1] == qkv_hidden_size
            k = None
            v = None
            forward_args.is_fused_qkv = True

        attention_input_type = forward_args.attention_input_type
        if not self.is_mla_enable:
            if forward_args.is_fused_qkv:
                qkv_hidden_size = (self.num_heads +
                                   2 * self.num_kv_heads) * self.head_dim
                assert q.shape[1] == qkv_hidden_size
            else:
                q_hidden_size = self.num_heads * self.head_dim
                assert q.shape[1] == q_hidden_size
                if forward_args.update_kv_cache:
                    kv_hidden_size = self.num_kv_heads * self.head_dim
                    assert k.shape[1] == kv_hidden_size
                    assert v.shape[1] == kv_hidden_size
            num_tokens = q.shape[0]
            if k is not None and not metadata.is_cross:
                assert k.shape[0] == num_tokens
                assert v.shape[0] == num_tokens
        else:
            assert not forward_args.is_fused_qkv
            sparse_attn_indices = forward_args.sparse_runtime_params.sparse_attn_indices
            is_sparse_attn = sparse_attn_indices is not None and sparse_attn_indices.numel(
            ) > 0
            if attention_input_type == AttentionInputType.context_only and is_sparse_attn:
                assert k is None and v is None
                qkv_hidden_size = self.num_heads * (self.kv_lora_rank +
                                                    self.qk_rope_head_dim)
            elif attention_input_type == AttentionInputType.context_only:
                assert k is not None and v is not None
                qkv_hidden_size = self.num_heads * (self.qk_nope_head_dim +
                                                    self.qk_rope_head_dim)
            elif attention_input_type == AttentionInputType.generation_only:
                assert k is None and v is None
                qkv_hidden_size = self.num_heads * (self.kv_lora_rank +
                                                    self.qk_rope_head_dim)
            else:
                raise ValueError(
                    "In MLA, TrtllmAttention can only support context_only or generation_only, not mixed."
                )
            assert q.shape[
                1] == qkv_hidden_size, f"q.shape[1] must be equal to qkv_hidden_size, got {q.shape[1]=}, {qkv_hidden_size=}"

        batch_size = metadata.kv_lens_cuda_runtime.shape[0]
        assert metadata.kv_lens_runtime.shape[0] == batch_size
        assert metadata.prompt_lens_cuda_runtime.shape[0] == batch_size
        assert metadata.prompt_lens_cpu_runtime.shape[0] == batch_size
        assert metadata.host_request_types_runtime.shape[0] == batch_size

        self._ensure_rope_table_size(metadata.max_seq_len)

        # Prime `self.local_layer_idx` so FMHA implementations read a
        # populated int rather than the `None` placeholder.
        # The call is a fast cache hit after the first forward.
        self.local_layer_idx = self.get_local_layer_idx(metadata)
        if metadata.spec_decoding_bl_tree_mask is not None and self.local_layer_idx == 0:
            metadata.spec_decoding_bl_tree_mask.zero_()
            # prepareCustomMask ORs into whichever mask a domain is handed.
            domain_masks = metadata.locality_domain_spec_decoding_bl_tree_masks
            for mask in domain_masks or ():
                if mask is not None:
                    mask.zero_()

        if self.print_skip_softmax_stat:
            self.skip_softmax_stat.zero_()

        # Propagate the KV cache manager's SWA window to the FMHA kernel when
        # the model does not specify one, so paged-context attention does not
        # read stale page-table entries (BAD_PAGE_INDEX).
        if forward_args.attention_window_size is None and metadata.kv_cache_manager is not None:
            window = metadata.kv_cache_manager.max_attention_window_vec[
                self.local_layer_idx]
            if window is not None:
                forward_args.attention_window_size = window
        if forward_args.attention_window_size is None:
            forward_args.attention_window_size = metadata.max_seq_len

        # Promote `out_scale_sf` -> `out_scale` for the NVFP4-output path
        # (kernel reads a single `out_scale` and interprets it as the SF
        # quant scale when `output_sf` is allocated). `output_sf` is
        # populated by `create_output` in `forward` above, so the
        # decision is correct only here, not at the attention/attention.py
        # call site where `output_sf` is always `None`.
        if (not forward_args.enable_dsv4_epilogue_fusion
                and forward_args.output_sf is not None
                and forward_args.out_scale_sf is not None):
            forward_args.out_scale = forward_args.out_scale_sf

        # Default `forward_args.kv_scale_*` to the layer-level mirrors when
        # the caller didn't populate them. FP8-KV models leave them unset. Several
        # XQA kernels (mha.cu, mha_sm90.cu) deref `kvCacheScale[0]` when
        # `isKVCacheQuantized` is true and don't check for nullptr, so
        # passing `None` crashes with illegal memory access.
        if forward_args.kv_scale_orig_quant is None:
            forward_args.kv_scale_orig_quant = self.kv_scale_orig_quant
        if forward_args.kv_scale_quant_orig is None:
            forward_args.kv_scale_quant_orig = self.kv_scale_quant_orig

        # max_context_q_len_override is only set when encoder CUDA graphs are enabled.
        if metadata.max_context_q_len_override is not None:
            assert metadata.is_cuda_graph
            assert metadata.num_generations == 0
            assert metadata.kv_cache_manager is None
            assert metadata.num_contexts == metadata.num_seqs

        assert self._fmha_manager is not None
        # Sparse prediction has read the unquantized inputs; FMHA support checks
        # see the quantized ones.
        forward_args.sage_quantized = self._quantize_sage_inputs(
            q, k, v, metadata, forward_args)

        # On a ragged generation step the attention op is handed
        # one row per query token so its `num_tokens % num_seqs == 0` check
        # passes with seq_len == 1. Keep the presentation scoped around both
        # library selection and dispatch: support checks read the
        # same runtime metadata as the selected FMHA implementation.
        with metadata.presented_token_major(token_major_view):
            for q_part, k_part, v_part, part_args in self._attention_partitions(
                    q, k, v, metadata, forward_args):
                fmha = self._fmha_manager.select(self, q_part, k_part, v_part,
                                                 metadata, part_args)

                if fmha is None:
                    if (getattr(part_args, "qk_fp8_per_tensor", False)
                            or getattr(part_args, "v_fp8_per_tensor", False)):
                        raise RuntimeError(
                            "The per-tensor FP8 attention recipe needs the PrimTS "
                            "FMHA library (TLLM_FMHA_LIBS=+prims_ts), which is not "
                            "enabled or does not support this request.")
                    if part_args.sage_attn_smooth_v:
                        raise RuntimeError(
                            "SageAttention V smoothing needs the PrimTS FMHA library "
                            "(TLLM_FMHA_LIBS=+prims_ts_block_sparse), which is not "
                            "enabled or does not support this request.")
                    if (metadata.num_contexts > 0
                            and metadata.use_paged_context_fmha
                            and metadata.uses_trtllm_gen_only_page_size):
                        raise RuntimeError(
                            "No TRT-LLM attention FMHA library serves paged prefill "
                            f"with {metadata.tokens_per_block}-token KV pages. Enable "
                            "flashinfer_trtllm_gen in TLLM_FMHA_LIBS, use a supported "
                            "TRTLLM-Gen configuration or disable chunked prefill, KV "
                            "reuse and speculative decoding.")
                    if (metadata.num_contexts > 0
                            and metadata.use_paged_context_fmha
                            and metadata.kv_cache_manager is not None
                            and part_args.variable_window_token_starts is None
                            and part_args.attention_mask
                            in (PredefinedAttentionMask.CAUSAL,
                                PredefinedAttentionMask.FULL)):
                        features = [
                            name for name in (
                                "chunked_prefill",
                                "cache_reuse",
                                "has_speculative_draft_tokens",
                            ) if getattr(metadata.runtime_features, name, False)
                        ]
                        feature_desc = ("/".join(features) if features else
                                        "use_paged_context_fmha")
                        raise RuntimeError(
                            f"{feature_desc} requires a fused paged-context FMHA "
                            f"kernel, but no enabled library serves head_dim="
                            f"{self.head_dim} on SM{get_sm_version()} (kv_cache_dtype="
                            f"{getattr(metadata.kv_cache_manager, 'dtype', 'unknown')}, "
                            f"tokens_per_block={metadata.tokens_per_block}). The "
                            "unfused path cannot attend to cached KV without "
                            "corrupting the prefix. Check that --cuda_architectures "
                            f"includes SM{get_sm_version()}, use the FLASHINFER "
                            "attention backend, or disable chunked prefill, KV block "
                            "reuse and speculative decoding.")
                    raise RuntimeError(
                        "No TRT-LLM attention FMHA library supports this request."
                    )
                if metadata.is_cuda_graph or not fmha.supports_workspace_reclamation:
                    # Conservatively disable reclamation for metadata used by graphs
                    # or backends that can retain staged workspace state.
                    metadata.workspace_reclaimable = False
                try:
                    fmha.forward(q_part, k_part, v_part, metadata, part_args)
                except RuntimeError as exc:
                    log_attention_failure_context(
                        type(self).__name__, self.layer_idx, metadata,
                        part_args.attention_window_size, exc)
                    raise

        if self.print_skip_softmax_stat:
            total_blocks, skipped_blocks = self.skip_softmax_stat
            if total_blocks != 0:
                print(
                    f"SKIP_SOFTMAX_STAT: layer{self.layer_idx}: {skipped_blocks} / {total_blocks}"
                    f" = {skipped_blocks / total_blocks * 100: .2f}%")

        if forward_args.output_sf is None:
            return forward_args.output
        else:
            return forward_args.output, forward_args.output_sf

    def _context_plan_sig(self, q: torch.Tensor, fwd: AttentionForwardArgs,
                          metadata: TrtllmAttentionMetadata) -> tuple:
        """Key of a context plan besides the forward state that the metadata invalidates.

        With the layer's KV-pool bound (checked in _run_context_plan) it holds
        every input of the FMHA selection and of the context workspace size
        that _is_plain_context_call leaves variable.
        """
        return (self._context_plan_layer_key, q.dtype, fwd.output.dtype,
                fwd.attention_input_type, fwd.attention_window_size,
                fwd.attention_sinks is None, fwd.out_scale
                is None, metadata.use_paged_context_fmha)

    def _is_plain_context_call(self, q: torch.Tensor, k: Optional[torch.Tensor],
                               v: Optional[torch.Tensor],
                               metadata: TrtllmAttentionMetadata,
                               fwd: AttentionForwardArgs) -> bool:
        """Whether a call is a fused-QKV context-only call without an optional input that a plan does not cover."""
        return (k is None and v is None and fwd.output is not None
                and fwd.output_sf is None and fwd.out_scale_sf is None and
                fwd.attention_input_type != AttentionInputType.generation_only
                and fwd.attention_mask == PredefinedAttentionMask.CAUSAL
                and fwd.attention_mask_data is None
                and fwd.relative_attention_bias is None and fwd.cross_kv is None
                and fwd.latent_cache is None and fwd.q_pe is None
                and fwd.mrope_rotary_cos_sin is None
                and fwd.mrope_position_deltas is None
                and fwd.softmax_stats_tensor is None
                and fwd.quant_q_buffer is None and fwd.quant_scale_qkv is None
                and not fwd.enable_dsv4_epilogue_fusion
                and fwd.kv_norm_weight is None
                and fwd.sage_attn_qk_dtype is None and not fwd.qk_fp8_per_tensor
                and not fwd.v_fp8_per_tensor and fwd.kv_append is None
                and fwd.sparse_backend_args is None
                and not fwd.skip_mla_rope_generation
                and metadata.num_generations == 0 and metadata.num_contexts > 0
                and not metadata.is_cross
                and q.shape[0] == metadata.num_ctx_tokens and q.size(-1)
                == (self.num_heads + 2 * self.num_kv_heads) * self.head_dim)

    def _context_plan_matches(self, plan: Optional[_ContextPlan], sig: tuple,
                              metadata: TrtllmAttentionMetadata) -> bool:
        return (plan is not None and plan.sig == sig
                and plan.kv_lens is metadata.kv_lens_runtime
                and plan.prompt_lens is metadata.prompt_lens_cpu_runtime
                and plan.kv_lens_cuda is metadata.kv_lens_cuda_runtime
                and plan.prompt_lens_cuda is metadata.prompt_lens_cuda_runtime
                and plan.num_contexts == metadata.num_contexts
                and plan.num_ctx_tokens == metadata.num_ctx_tokens
                and plan.block_offsets is metadata.kv_cache_block_offsets
                and plan.workspace is metadata.effective_workspace
                and plan.kv_cache_manager is metadata.kv_cache_manager
                and plan.pool_pointers is metadata.host_kv_cache_pool_pointers)

    def _build_context_plan(self, q: torch.Tensor,
                            metadata: TrtllmAttentionMetadata,
                            fwd: AttentionForwardArgs,
                            sig: tuple) -> _ContextPlan:
        """Build the context plan the way forward() and PhasedFmha.forward() would, selecting for this layer.

        plan.fmha_cls stays None when the plan does not cover the call.
        """
        plan = _ContextPlan()
        plan.kv_lens = metadata.kv_lens_runtime
        plan.prompt_lens = metadata.prompt_lens_cpu_runtime
        plan.kv_lens_cuda = metadata.kv_lens_cuda_runtime
        plan.prompt_lens_cuda = metadata.prompt_lens_cuda_runtime
        plan.num_contexts = metadata.num_contexts
        plan.num_ctx_tokens = metadata.num_ctx_tokens
        plan.block_offsets = metadata.kv_cache_block_offsets
        plan.workspace = metadata.effective_workspace
        plan.kv_cache_manager = metadata.kv_cache_manager
        plan.pool_pointers = metadata.host_kv_cache_pool_pointers
        plan.sig = sig
        plan.fmha_cls = None
        if (metadata.kv_cache_manager is None or plan.block_offsets is None
                or plan.workspace is None or metadata.beam_width != 1
                or metadata.max_context_q_len_override is not None
                or metadata.spec_decoding_bl_tree_mask is not None
                or metadata.spec_bl_tree_first_sparse_mask_offset_kv is not None
                or metadata.helix_position_offsets is not None
                or metadata.enable_flash_mla):
            return plan
        from .fmha.flashinfer_trtllm_gen import FlashInferTrtllmGenFmha
        fmha = self._fmha_manager.select(self, q, None, None, metadata, fwd)
        if not isinstance(fmha, FlashInferTrtllmGenFmha):
            return plan
        # PhasedFmha.forward, context part (seq_offset 0, every sequence a context request)
        n = plan.num_contexts
        fmha.prepare_workspace(q, None, None, metadata, fwd, plan.workspace)
        plan.counter_rows = (metadata.max_num_sequences
                             or metadata.max_num_requests)
        plan.total_num_blocks = fmha._get_total_num_blocks(metadata)
        plan.max_q_len = int(plan.prompt_lens[0:n].max())
        plan.max_kv_len = int(plan.kv_lens[0:n].max())
        plan.fmha_cls = type(fmha)
        self._context_plan_fmha = fmha
        self._context_plan_fmha_owner = self._fmha_manager
        self._context_plan_counter_rows = plan.counter_rows
        return plan

    def _context_plan_fmha_for(self, plan: _ContextPlan) -> Optional["Fmha"]:
        """This layer's library instance of plan.fmha_cls, prepared for the plan's counter rows."""
        fmha = self._context_plan_fmha
        if (type(fmha) is not plan.fmha_cls
                or self._context_plan_fmha_owner is not self._fmha_manager):
            fmha = next((f for f in self._fmha_manager.fmha_libs
                         if type(f) is plan.fmha_cls), None)
            if fmha is None:
                return None
            self._context_plan_fmha = fmha
            self._context_plan_fmha_owner = self._fmha_manager
            self._context_plan_counter_rows = 0
        return fmha

    def _run_context_plan(self, q: torch.Tensor, k: Optional[torch.Tensor],
                          v: Optional[torch.Tensor],
                          metadata: TrtllmAttentionMetadata,
                          fwd: AttentionForwardArgs) -> bool:
        """Run a context-only call on the forward's plan; False: take the regular path."""
        # A locality-domain split runs on the regular path, which partitions it.
        if (not self._is_plain_context_call(q, k, v, metadata, fwd)
                or metadata.kv_lens_runtime is None
                or metadata.prompt_lens_cpu_runtime is None
                or _locality_domain_attention_enabled(self, metadata, fwd)):
            return False
        # forward(): fused QKV input that also updates the KV cache, rope table,
        # layer index, window and KV scale defaults
        fwd.is_fused_qkv = True
        fwd.update_kv_cache = True
        if fwd.cu_q_seqlens is None:
            fwd.cu_q_seqlens = metadata.cu_q_seqlens
        if fwd.cu_kv_seqlens is None:
            fwd.cu_kv_seqlens = metadata.cu_kv_seqlens
        self._ensure_rope_table_size(metadata.max_seq_len)
        self.local_layer_idx = self.get_local_layer_idx(metadata)
        if (fwd.attention_window_size is None
                and metadata.kv_cache_manager is not None):
            fwd.attention_window_size = (
                metadata.kv_cache_manager.max_attention_window_vec[
                    self.local_layer_idx])
        if fwd.attention_window_size is None:
            fwd.attention_window_size = metadata.max_seq_len
        if fwd.kv_scale_orig_quant is None:
            fwd.kv_scale_orig_quant = self.kv_scale_orig_quant
        if fwd.kv_scale_quant_orig is None:
            fwd.kv_scale_quant_orig = self.kv_scale_quant_orig

        sig = self._context_plan_sig(q, fwd, metadata)
        plan = metadata.context_plan
        if not self._context_plan_matches(plan, sig, metadata):
            plan = self._build_context_plan(q, metadata, fwd, sig)
            metadata.context_plan = plan
        if plan.fmha_cls is None:
            return False
        fmha = self._context_plan_fmha_for(plan)
        if fmha is None:
            return False
        total_num_blocks = fmha._get_total_num_blocks(metadata)
        if total_num_blocks != plan.total_num_blocks:
            # The selection also depends on the KV-pool bound of the layer.
            plan = self._build_context_plan(q, metadata, fwd, sig)
            metadata.context_plan = plan
            if plan.fmha_cls is None:
                return False
            fmha = self._context_plan_fmha_for(plan)
            if fmha is None:
                return False
            total_num_blocks = plan.total_num_blocks
        if self._context_plan_counter_rows != plan.counter_rows:
            fmha.prepare_workspace(q, None, None, metadata, fwd, plan.workspace)
            self._context_plan_counter_rows = plan.counter_rows
        if metadata.is_cuda_graph or not fmha.supports_workspace_reclamation:
            metadata.workspace_reclaimable = False
        params = fmha.context_params(q, None, None, metadata, fwd,
                                     plan.workspace, total_num_blocks,
                                     plan.max_q_len, plan.max_kv_len)
        try:
            fmha.run_context(params)
        except RuntimeError as exc:
            log_attention_failure_context(
                type(self).__name__, self.layer_idx, metadata,
                fwd.attention_window_size, exc)
            raise
        return True

    def _attention_partitions(self, q, k, v, metadata, forward_args):
        """Yield the (q, k, v, forward_args) partitions this call must dispatch.

        Without locality domains this yields the batch once, unchanged. With them
        it yields once per domain -- inputs sliced to that domain's rows, its own
        workspace and MLA state in place, and its stream current -- so the caller
        keeps a single dispatch site for both paths.

        Generation rows are split by position (the runner's balanced half/half
        split), not by the domain that owns their KV pages, so a row can run on
        the other domain's stream; the result is still correct. Context rows
        follow their owning domain when the runner could sort them.
        """
        if not _locality_domain_attention_enabled(self, metadata, forward_args):
            yield q, k, v, forward_args
            return

        assert forward_args.output_sf is None, (
            "NVFP4 output quantization is not supported with locality domain "
            "fork-join attention.")

        num_locality_domains = metadata.kv_cache_manager.num_locality_domains
        # MLA context with pre-gathered k/v lays those rows out by per-request
        # KV length, not by Q length, so the k/v slice differs from q's.
        is_gen_only = (forward_args.attention_input_type ==
                       AttentionInputType.generation_only)
        dense_ctx_kv = (self.is_mla_enable and forward_args.attention_input_type
                        == AttentionInputType.context_only
                        and forward_args.latent_cache is None)
        if metadata.locality_domain_runtime is None:
            metadata.locality_domain_runtime = LocalityDomainRuntime(
                num_partitions=num_locality_domains)
        runtime = metadata.locality_domain_runtime
        output = forward_args.output

        # Prep every domain first, on the default stream: no host-side tensor
        # building happens inside the fork/join region.
        prepared = []
        for locality_domain_id in range(num_locality_domains):
            ld_slice = _build_locality_domain_slices(
                metadata,
                locality_domain_id,
                forward_args.attention_input_type,
                total_gen_tokens=(q.shape[0] if is_gen_only else None),
                dense_ctx_kv=dense_ctx_kv)
            if ld_slice is None:
                continue
            num_ctx_tokens = ld_slice["num_ctx_tokens"]
            num_gen_tokens = ld_slice["num_gen_tokens"]
            if num_ctx_tokens + num_gen_tokens == 0:
                continue
            num_ctx_kv_tokens = (ld_slice["ctx_kv_token_end"] -
                                 ld_slice["ctx_kv_token_start"])
            cat = functools.partial(_locality_domain_cat_slices,
                                    ctx_token_start=ld_slice["ctx_token_start"],
                                    ctx_token_end=ld_slice["ctx_token_end"],
                                    gen_token_start=ld_slice["gen_token_start"],
                                    gen_token_end=ld_slice["gen_token_end"],
                                    num_ctx_tokens=num_ctx_tokens,
                                    num_gen_tokens=num_gen_tokens)
            cat_kv = functools.partial(
                _locality_domain_cat_slices,
                ctx_token_start=ld_slice["ctx_kv_token_start"],
                ctx_token_end=ld_slice["ctx_kv_token_end"],
                gen_token_start=ld_slice["gen_token_start"],
                gen_token_end=ld_slice["gen_token_end"],
                num_ctx_tokens=num_ctx_kv_tokens,
                num_gen_tokens=num_gen_tokens)
            if num_ctx_tokens > 0 and num_gen_tokens > 0:
                ld_output = output.new_empty((num_ctx_tokens +
                                              num_gen_tokens, ) +
                                             output.shape[1:])
                scatter_back = True
            else:
                ld_output = cat(output)
                scatter_back = False
            ld_overrides = dict(output=ld_output,
                                locality_domain_id=locality_domain_id)
            # Written per token row by the kernel, so it needs the same
            # view-or-copy treatment as the output.
            softmax_stats = forward_args.softmax_stats_tensor
            ld_softmax_stats = None
            if softmax_stats is not None:
                if scatter_back:
                    ld_softmax_stats = softmax_stats.new_empty(
                        (num_ctx_tokens + num_gen_tokens, ) +
                        softmax_stats.shape[1:])
                else:
                    ld_softmax_stats = cat(softmax_stats)
                ld_overrides["softmax_stats_tensor"] = ld_softmax_stats
            ld_overrides.update(
                _locality_domain_mrope_overrides(forward_args, ld_slice,
                                                 metadata.num_contexts,
                                                 q.shape[0]))
            for name in ("latent_cache", "q_pe"):
                tensor = getattr(forward_args, name)
                if tensor is not None:
                    ld_overrides[name] = cat(tensor)
            mla_state = metadata.locality_domain_mla_gen_state
            mla_state = (mla_state[locality_domain_id] if
                         (mla_state is not None
                          and locality_domain_id < len(mla_state)) else None)
            if mla_state is not None and is_gen_only:
                ld_overrides.update(mla_state)
                if forward_args.quant_q_buffer is not None:
                    ld_overrides["quant_q_buffer"] = (
                        forward_args.quant_q_buffer[ld_slice["gen_token_start"]:
                                                    ld_slice["gen_token_end"]])
            else:
                # Slice the incoming offsets rather than rebuilding them from
                # prompt lengths: for generation rows the prompt length is the
                # history, not the number of packed Q rows.
                for name in ("cu_q_seqlens", "cu_kv_seqlens"):
                    cu = getattr(forward_args, name)
                    if cu is not None:
                        ld_overrides[name] = _slice_locality_domain_cu_seqlens(
                            cu, ld_slice, forward_args.attention_input_type,
                            metadata.num_contexts)
                if forward_args.fmha_scheduler_counter is not None:
                    ld_overrides["fmha_scheduler_counter"] = torch.zeros_like(
                        forward_args.fmha_scheduler_counter)
                if forward_args.quant_q_buffer is not None:
                    ld_overrides["quant_q_buffer"] = cat(
                        forward_args.quant_q_buffer)
            prepared.append(
                dict(locality_domain_id=locality_domain_id,
                     ld_slice=ld_slice,
                     ld_args=replace(forward_args, **ld_overrides),
                     q=cat(q),
                     k=cat_kv(k),
                     v=cat_kv(v),
                     ld_output=ld_output,
                     ld_softmax_stats=ld_softmax_stats,
                     scatter_back=scatter_back,
                     num_ctx_tokens=num_ctx_tokens,
                     num_gen_tokens=num_gen_tokens))

        num_kv_rows = k.shape[0] if k is not None else None
        layout = (forward_args.attention_input_type, q.shape[0], num_kv_rows,
                  dense_ctx_kv, metadata.num_contexts, metadata.num_generations,
                  metadata.kv_lens_runtime.shape[0],
                  tuple(metadata.locality_domain_num_ctx_tokens),
                  tuple(metadata.locality_domain_ctx_req_splits),
                  tuple(metadata.locality_domain_gen_req_splits),
                  tuple(metadata.locality_domain_ctx_token_splits),
                  tuple(metadata.locality_domain_gen_token_splits))
        if metadata.locality_domain_validated_layout != layout:
            _validate_locality_domain_coverage(
                metadata, prepared, forward_args.attention_input_type,
                q.shape[0], num_kv_rows, dense_ctx_kv)
            metadata.locality_domain_validated_layout = layout

        two_stream = _LOCALITY_DOMAIN_TWO_STREAM
        if two_stream:
            runtime.fork()
        try:
            for prep in prepared:
                locality_domain_id = prep["locality_domain_id"]
                ld_slice = prep["ld_slice"]
                # Serialized mode forks and joins around each domain in turn, so
                # the domains never overlap.
                if not two_stream:
                    runtime.fork()
                try:
                    with _locality_domain_metadata(metadata, ld_slice,
                                                   locality_domain_id):
                        with runtime.partition_context(locality_domain_id):
                            yield (prep["q"], prep["k"], prep["v"],
                                   prep["ld_args"])
                            if prep["scatter_back"]:
                                _scatter_locality_domain_rows(
                                    output, prep["ld_output"], ld_slice,
                                    prep["num_ctx_tokens"],
                                    prep["num_gen_tokens"])
                                if prep["ld_softmax_stats"] is not None:
                                    _scatter_locality_domain_rows(
                                        forward_args.softmax_stats_tensor,
                                        prep["ld_softmax_stats"], ld_slice,
                                        prep["num_ctx_tokens"],
                                        prep["num_gen_tokens"])
                            if locality_domain_id == 0:
                                _resize_locality_domain_workspaces_from_domain0(
                                    metadata)
                finally:
                    if not two_stream:
                        runtime.join()
        finally:
            if two_stream:
                runtime.join()
            prepared.clear()

    @classmethod
    def support_fused_rope(cls) -> bool:
        return True

    def supports_mla_rope_mixing(self) -> bool:
        # The MLA RoPE kernels mix the RoPE part of a 512 + 64 latent whose RoPE they append.
        return bool(self.is_mla_enable and self.rope_append
                    and self.kv_lora_rank == 512
                    and self.qk_rope_head_dim == 64)

    @classmethod
    def support_fused_qkv(cls) -> bool:
        return True

    @classmethod
    def support_mla(cls) -> bool:
        return True

    @classmethod
    def support_fp4_kv_cache(cls) -> bool:
        return True

    @classmethod
    def decode_graph_variants(
            cls, *, kv_cache_manager: Any, model: torch.nn.Module,
            mapping: "Mapping",
            sm_count_fn: Callable[[], int]) -> List[GraphVariant]:
        # Only the FP4 MLA decode declares graph variants. Any other KV cache
        # gets none, before a switch is read or the device probed.
        from .fp4_mla import graph_resolvers

        return graph_resolvers.resolve_fp4_mla_graph_variants(
            kv_cache_manager=kv_cache_manager,
            model=model,
            mapping=mapping,
            sm_count_fn=sm_count_fn)

    def has_cached_kv_for_mla_context(
        self,
        metadata: TrtllmAttentionMetadata,
    ) -> bool:
        return (self.is_mla_enable and metadata.kv_cache_manager is not None
                and metadata.enable_context_mla_with_cached_kv
                and metadata.num_ctx_cached_tokens > 0)

    def is_chunked_prefill_for_mla_context(
        self,
        metadata: TrtllmAttentionMetadata,
    ) -> bool:
        return (self.is_mla_enable and metadata.kv_cache_manager is not None
                and metadata.enable_context_mla_with_cached_kv
                and metadata.num_ctx_cached_tokens > 0
                and metadata.runtime_features.chunked_prefill)

    def has_cached_kv_for_mla_context_warmup(
        self,
        metadata: TrtllmAttentionMetadata,
    ) -> bool:
        """KV cache reuse / chunked prefill MLA context check for warmup, do not check num_ctx_cached_tokens."""
        return (self.is_mla_enable and metadata.kv_cache_manager is not None
                and metadata.enable_context_mla_with_cached_kv)

    def load_paged_kv_cache_for_mla(
        self,
        metadata: TrtllmAttentionMetadata,
        out_dtype: torch.dtype,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert out_dtype in [torch.float16, torch.bfloat16, torch.float32]
        assert self.is_mla_enable and self.mla_params is not None
        assert metadata.kv_cache_manager is not None
        assert metadata.max_ctx_kv_len > 0
        assert metadata.num_ctx_cached_tokens + metadata.num_ctx_tokens == metadata.host_ctx_kv_indptr[
            metadata.num_contexts]

        beam_width = 1

        compressed_kv, k_pe = torch.ops.trtllm.load_paged_kv_cache_for_mla(
            out_dtype,
            metadata.num_contexts,
            metadata.num_ctx_cached_tokens + metadata.num_ctx_tokens,
            metadata.max_ctx_kv_len,
            metadata.ctx_kv_indptr,
            metadata.kv_cache_block_offsets,
            metadata.kv_cache_manager.kv_cache_pool_pointers,
            metadata.kv_cache_manager.kv_cache_pool_mapping,
            None,  # kv_scale_quant_orig
            self.get_local_layer_idx(metadata),
            self.mla_params.kv_lora_rank,
            self.mla_params.qk_rope_head_dim,
            metadata.kv_cache_manager.tokens_per_block,
            metadata.kv_cache_manager.max_seq_len,
            beam_width,
            self.quant_mode,
        )

        return compressed_kv, k_pe

    def load_chunked_kv_cache_for_mla(
        self,
        metadata: TrtllmAttentionMetadata,
        num_ctx_cached_tokens: int,
        cu_chunked_seq_len: torch.Tensor,
        chunked_global_offset: torch.Tensor,
        chunked_max_seq_len: int,
        out_dtype: torch.dtype,
        helix_plan: HelixMlaChunkPlan | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert out_dtype in [torch.float16, torch.bfloat16, torch.float32]
        assert self.is_mla_enable and self.mla_params is not None
        assert metadata.kv_cache_manager is not None

        if self.uses_fp4_mla_attention:
            return load_fp4_mla_chunked_kv_cache(
                metadata,
                self.layer_idx,
                num_ctx_cached_tokens=num_ctx_cached_tokens,
                cu_chunked_seq_len=cu_chunked_seq_len,
                chunked_global_offset=chunked_global_offset,
                chunked_max_seq_len=chunked_max_seq_len,
                out_dtype=out_dtype,
                kv_lora_rank=self.mla_params.kv_lora_rank,
                qk_rope_head_dim=self.mla_params.qk_rope_head_dim,
            )
        if helix_plan is not None:
            mapping = metadata.kv_cache_manager.mapping
            rank = mapping.cp_rank
            local_tokens = helix_plan.rank_sizes[rank]
            if local_tokens:
                local_kv, local_pe = self.load_chunked_kv_cache_for_mla(
                    metadata, local_tokens, helix_plan.cu_seq_lens[rank],
                    helix_plan.local_offsets[rank],
                    helix_plan.max_local_seq_len, out_dtype)
                local = torch.cat((local_kv, local_pe), dim=-1)
            else:
                local = torch.empty((0, self.mla_params.kv_lora_rank +
                                     self.mla_params.qk_rope_head_dim),
                                    dtype=out_dtype,
                                    device=cu_chunked_seq_len.device)
            # Every rank enters the collective using the same global plan,
            # including ranks with no tokens in this history iteration.
            gathered = cp_allgather(local,
                                    mapping,
                                    dim=0,
                                    sizes=helix_plan.rank_sizes)
            assert isinstance(gathered, torch.Tensor)
            return torch.ops.trtllm.reorder_helix_mla_kv(
                gathered, cu_chunked_seq_len, chunked_global_offset,
                helix_plan.cu_seq_lens, helix_plan.local_offsets,
                helix_plan.rank_offsets,
                metadata.kv_cache_manager.tokens_per_block,
                self.mla_params.kv_lora_rank, self.mla_params.qk_rope_head_dim)

        if metadata.max_ctx_cached_token_len == 0:
            empty_kv = torch.empty((0, self.mla_params.kv_lora_rank),
                                   dtype=out_dtype,
                                   device=cu_chunked_seq_len.device)
            empty_k_pe = torch.empty((0, self.mla_params.qk_rope_head_dim),
                                     dtype=out_dtype,
                                     device=cu_chunked_seq_len.device)
            return empty_kv, empty_k_pe

        beam_width = 1

        output_kv, output_k_pe = torch.ops.trtllm.load_chunked_kv_cache_for_mla(
            out_dtype,
            metadata.num_contexts,
            num_ctx_cached_tokens,
            cu_chunked_seq_len,
            chunked_global_offset,
            metadata.kv_cache_block_offsets,
            metadata.kv_cache_manager.kv_cache_pool_pointers,
            metadata.kv_cache_manager.kv_cache_pool_mapping,
            None,  # kv_scale_quant_orig
            self.get_local_layer_idx(metadata),
            self.mla_params.kv_lora_rank,
            self.mla_params.qk_rope_head_dim,
            metadata.kv_cache_manager.tokens_per_block,
            chunked_max_seq_len,
            metadata.kv_cache_manager.max_seq_len,
            beam_width,
            self.quant_mode,
        )
        return output_kv, output_k_pe

    def append_fp4_mla_context_cache(
        self,
        q: torch.Tensor,
        latent_cache: torch.Tensor,
        metadata: TrtllmAttentionMetadata,
    ) -> None:
        """Apply Q/K RoPE and append one context chunk to FP4 MLA V2 storage."""
        if not self.uses_fp4_mla_attention or self.mla_params is None:
            raise RuntimeError(
                "FP4 MLA context append requires dense FP4 MLA attention.")
        if (metadata.fp4_mla_state is None
                or metadata.fp4_mla_state.positions is None):
            raise RuntimeError(
                "FP4 MLA context append requires token positions.")
        self._ensure_rope_table_size(metadata.max_seq_len)
        hp_pool_updated = scatter_fp4_mla_kv_cache(
            metadata,
            latent_cache[:metadata.num_ctx_tokens],
            self.layer_idx,
            token_offset=0,
            phase="context",
            local_layer=self.get_fp4_mla_local_layer_idx(metadata),
            v_head_dim=self.mla_params.kv_lora_rank,
            rotary_cos_sin=self.rotary_cos_sin,
            q_context=q,
            q_nope_head_dim=self.mla_params.qk_nope_head_dim,
        )
        if not hp_pool_updated:
            raise RuntimeError(
                "Fused FP4 MLA context scatter did not update the HP pool.")

    def forward_fp4_mla_context_partition(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
        *,
        kv_lens_cuda: torch.Tensor,
        kv_lens_cpu: torch.Tensor,
    ) -> torch.Tensor:
        """Run one explicit-KV chunked-prefill partition of dense FP4 MLA.

        The partition attends through the FP8 MLA context kernel. Returns the
        attention output of the partition.
        """
        for fmha in self._fmha_manager.fmha_libs:
            if isinstance(fmha, Fp4MlaFmha):
                output = fmha.forward_context_partition(
                    q,
                    k,
                    v,
                    metadata,
                    forward_args,
                    kv_lens_cuda=kv_lens_cuda,
                    kv_lens_cpu=kv_lens_cpu,
                )
                if isinstance(output, tuple):
                    output = output[0]
                return output
        raise RuntimeError(
            "Dense FP4 MLA FMHA is unavailable for chunked prefill.")

    def mla_rope_append_paged_kv_assign_q(
        self,
        q: torch.Tensor,
        latent_cache: torch.Tensor,
        metadata: TrtllmAttentionMetadata,
        **kwargs,
    ) -> None:
        assert self.is_mla_enable and self.mla_params is not None
        assert metadata.kv_cache_manager is not None

        # Ensure RoPE cos/sin table covers the sequence length before the
        # kernel reads it.
        self._ensure_rope_table_size(metadata.kv_cache_manager.max_seq_len)

        beam_width = 1

        torch.ops.trtllm.mla_rope_append_paged_kv_assign_q(
            q,
            latent_cache,
            metadata.num_contexts,
            metadata.ctx_cached_token_indptr,
            metadata.ctx_kv_indptr,
            metadata.max_ctx_seq_len,
            self.rotary_cos_sin,
            self.num_heads,
            self.mla_params.qk_nope_head_dim,
            self.mla_params.qk_rope_head_dim,
            self.mla_params.kv_lora_rank,
            metadata.kv_cache_block_offsets,
            metadata.kv_cache_manager.kv_cache_pool_pointers,
            metadata.kv_cache_manager.kv_cache_pool_mapping,
            # An FP8 pool quantizes with the per-tensor scale; NVFP4 uses its block scales.
            self.kv_scale_orig_quant if self.has_fp8_kv_cache else None,
            0,  # residual_dim
            self.get_local_layer_idx(metadata),
            metadata.kv_cache_manager.tokens_per_block,
            metadata.kv_cache_manager.max_seq_len,
            beam_width,
            self.quant_mode,
            metadata.helix_context_local_slots,
        )

    def merge_attention_for_mla(
        self,
        merged_attn: torch.Tensor,
        temp_attn: torch.Tensor,
        softmax_stats: torch.Tensor,
        temp_softmax_stats: torch.Tensor,
        merge_op: torch.Tensor,
        metadata: TrtllmAttentionMetadata,
        is_lse: bool = False,
    ) -> None:
        """Merge a partition using one fixed normalizer format for both inputs."""
        assert self.is_mla_enable and self.mla_params is not None
        assert metadata.kv_cache_manager is not None
        torch.ops.trtllm.merge_chunked_attention_for_mla(
            merged_attn,
            temp_attn,
            softmax_stats,
            temp_softmax_stats,
            metadata.num_contexts,
            metadata.ctx_uncached_token_indptr,  # cu_q_seq_len
            metadata.max_ctx_seq_len,  # max_q_seq_len
            merge_op,
            self.num_heads,
            self.mla_params.v_head_dim,
            is_lse=is_lse,
        )

    def sparse_kv_predict(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Predict sparse KV indices when required by an algorithm."""
        return None, None

    def block_sparse_attn_predict(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> Optional[BlockSparseForwardInputs]:
        """Predict the block-sparse routing payload for one attention call.

        The default hands through routes that the attention module predicted
        before the core forward via ``sparse_backend_args``. Algorithms that
        predict inside the backend override this method and return ``None``
        for dense phases.
        """
        backend_args = forward_args.sparse_backend_args
        if backend_args is None:
            return None
        return backend_args.block_sparse_inputs

    def sparse_attn_predict(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Predict sparse attention indices when required by an algorithm."""
        return None, None

    def mla_rope_generation(
        self,
        fused_q: Optional[torch.Tensor],
        q_pe: Optional[torch.Tensor],
        latent_cache: torch.Tensor,
        metadata: TrtllmAttentionMetadata,
        cu_q_seqlens: Optional[torch.Tensor] = None,
        cu_kv_seqlens: Optional[torch.Tensor] = None,
        fmha_scheduler_counter: Optional[torch.Tensor] = None,
        mla_bmm1_scale: Optional[torch.Tensor] = None,
        mla_bmm2_scale: Optional[torch.Tensor] = None,
        quant_q_buffer: Optional[torch.Tensor] = None,
        out_scale: Optional[torch.Tensor] = None,
        kv_norm_weight: Optional[torch.Tensor] = None,
        kv_norm_eps: float = 1e-6,
        precomputed_cu_seqlens: bool = False,
        precomputed_fmha_scheduler: bool = False,
        kv_only: bool = False,
        kv_done_elsewhere: bool = False,
        quant_scale_qkv: Optional[torch.Tensor] = None,
        fuse_fp4_q_quant: bool = False,
        q_rope_applied: bool = False,
        latent_write_target: Optional[MlaLatentWriteTarget] = None,
    ) -> None:
        """
            fused_q (torch.Tensor): The tensor to store the fused q, with shape (num_tokens, num_heads, kv_lora_rank + qk_rope_head_dim) on GPU.
            q_pe (torch.Tensor): The tensor to store the q_pe, with shape (num_tokens, num_heads, qk_rope_head_dim) on GPU.
            latent_cache (torch.Tensor): The tensor to store the latent cache, with shape (num_tokens, kv_lora_rank + qk_rope_head_dim) on GPU.
            cu_q_seqlens (torch.Tensor): The tensor to store the cu_q_seqlens, with shape (num_seqs + 1) on GPU.
            cu_kv_seqlens (torch.Tensor): The tensor to store the cu_kv_seqlens, with shape (num_seqs + 1) on GPU.
            fmha_scheduler_counter (torch.Tensor): The tensor to store the fmha_scheduler_counter, with shape (1) on GPU.
            mla_bmm1_scale (torch.Tensor): The tensor to store the mla_bmm1_scale, with shape (2) on GPU.
            mla_bmm2_scale (torch.Tensor): The tensor to store the mla_bmm2_scale, with shape (1) on GPU.
            quant_q_buffer (torch.Tensor): The tensor to store the quant_q_buffer, with shape (tokens, num_heads, kv_lora_rank + qk_rope_head_dim) on GPU.
            helix_position_offsets (torch.Tensor): The tensor to store the helix position offsets, with shape (num_tokens) on GPU.
            out_scale (torch.Tensor): The tensor to store the out_scale, with shape (1) on GPU.
            kv_norm_weight (torch.Tensor): kv_a_layernorm weight, spanning kv_lora_rank + qk_rope_head_dim. Non-None folds the RMSNorm into the KV kernel, which then reads `latent_cache` RAW, so the caller must NOT have normalized it.
            kv_norm_eps (float): Epsilon for that folded RMSNorm. Ignored when kv_norm_weight is None.
            precomputed_cu_seqlens (bool): cu_q_seqlens/cu_kv_seqlens already hold this step's values, so the kernel skips filling them. Required whenever the Q half is skipped, because the kernel that fills them is the one being dropped.
            precomputed_fmha_scheduler (bool): fmha_scheduler_counter and the two bmm scales are emitted elsewhere (the sparse index kernel), so the kernel skips them. Only valid with an FP8 KV cache and both scale tensors non-None.
            kv_only (bool): Run the KV half only; the Q half already ran (q_b_layernorm folded the Q RoPE). Mutually exclusive with kv_done_elsewhere.
            kv_done_elsewhere (bool): Run the Q half only; the KV half already ran, hoisted onto an aux stream. Mutually exclusive with kv_only. With both halves done, do not call this at all.
            quant_scale_qkv (torch.Tensor): Non-None means q_nope in quant_q_buffer is already FP8, so the kernel drops the q_nope quantize rows from its grid.
            fuse_fp4_q_quant (bool): Quantize Q in the fused FP4 RoPE/cache update.
            q_rope_applied (bool): quant_q_buffer already holds the complete rotated FP8 Q (the DSv4 q_b GEMM fusion wrote it), so the Q half must not rewrite the rope segment.
            latent_write_target (MlaLatentWriteTarget): Store the new latent rows there instead of in the paged cache.
        """

        assert self.is_mla_enable and self.mla_params is not None
        assert metadata.kv_cache_manager is not None

        # Ensure RoPE cos/sin table covers the sequence length before the
        # kernel reads it.
        self._ensure_rope_table_size(metadata.max_seq_len)

        if self.uses_fp4_mla_attention:
            if latent_write_target is not None:
                raise NotImplementedError(
                    "FP4 MLA generation cannot store its latent outside the paged cache"
                )
            self._fp4_mla_rope_generation(
                fused_q,
                q_pe,
                latent_cache,
                metadata,
                fuse_q_quant=fuse_fp4_q_quant,
            )
            return

        assert cu_q_seqlens is not None
        assert cu_kv_seqlens is not None
        assert fmha_scheduler_counter is not None

        helix_tensor_params = [
            metadata.helix_position_offsets, metadata.helix_is_inactive_rank
        ]
        if latent_write_target is not None:
            if metadata._helix_spec_tokens_valid or kv_norm_weight is not None:
                raise NotImplementedError(
                    "A latent write target needs the per-token write slots, which Helix "
                    "speculative verify groups and the fused KV norm do not leave free"
                )
            # Each request's one-token page is the target row; the per-token slot
            # 0 addresses it, and -1 skips the token.
            helix_tensor_params.append(latent_write_target.write_slots)
        elif metadata._helix_spec_tokens_valid:
            # Speculative verify groups: per-token KV write slots (-1 = this
            # rank does not own the token's position). The append kernel then
            # gates and addresses per token instead of per sequence.
            helix_tensor_params.append(metadata.helix_local_slots)

        # Same presentation as the attention dispatch above: the
        # rope kernel derives batch_idx = tok / seq_len and the KV write offset
        # from a single scalar seq_len, which only describes a batch where every
        # request contributes the same number of tokens.
        with self.presented_token_major_for(metadata):
            self._mla_rope_generation_impl(
                metadata,
                fused_q,
                q_pe,
                latent_cache,
                cu_q_seqlens,
                cu_kv_seqlens,
                fmha_scheduler_counter,
                mla_bmm1_scale,
                mla_bmm2_scale,
                quant_q_buffer,
                out_scale,
                helix_tensor_params,
                kv_norm_weight,
                kv_norm_eps,
                precomputed_cu_seqlens,
                precomputed_fmha_scheduler,
                kv_only,
                kv_done_elsewhere,
                quant_scale_qkv,
                q_rope_applied,
                latent_write_target=latent_write_target)

    @contextlib.contextmanager
    def presented_token_major_for(
            self, metadata: TrtllmAttentionMetadata) -> Iterator[None]:
        with metadata.presented_token_major(metadata.token_major_gen_view()):
            yield

    def _mla_rope_generation_impl(
        self,
        metadata: TrtllmAttentionMetadata,
        fused_q: Optional[torch.Tensor],
        q_pe: Optional[torch.Tensor],
        latent_cache: torch.Tensor,
        cu_q_seqlens: torch.Tensor,
        cu_kv_seqlens: torch.Tensor,
        fmha_scheduler_counter: torch.Tensor,
        mla_bmm1_scale: Optional[torch.Tensor],
        mla_bmm2_scale: Optional[torch.Tensor],
        quant_q_buffer: Optional[torch.Tensor],
        out_scale: Optional[torch.Tensor],
        helix_tensor_params: List[Optional[torch.Tensor]],
        kv_norm_weight: Optional[torch.Tensor],
        kv_norm_eps: float,
        precomputed_cu_seqlens: bool,
        precomputed_fmha_scheduler: bool,
        kv_only: bool,
        kv_done_elsewhere: bool,
        quant_scale_qkv: Optional[torch.Tensor],
        q_rope_applied: bool,
        latent_write_target: Optional[MlaLatentWriteTarget] = None,
    ) -> None:
        if latent_write_target is None:
            # Read under the caller's presentation: a ragged verify batch
            # presents a token-major block table, one row per token.
            block_offsets = metadata.kv_cache_block_offsets
            pool_pointers = metadata.kv_cache_manager.kv_cache_pool_pointers
            pool_mapping = metadata.kv_cache_manager.kv_cache_pool_mapping
            layer_idx = self.get_local_layer_idx(metadata)
            tokens_per_block = metadata.kv_cache_manager.tokens_per_block
        else:
            block_offsets = latent_write_target.block_offsets
            pool_pointers = latent_write_target.pool_pointers
            pool_mapping = latent_write_target.pool_mapping
            layer_idx = 0
            tokens_per_block = 1
        torch.ops.trtllm.mla_rope_generation(
            fused_q,
            q_pe,
            latent_cache,
            self.rotary_cos_sin,
            cu_q_seqlens,
            cu_kv_seqlens,
            fmha_scheduler_counter,
            mla_bmm1_scale,
            mla_bmm2_scale,
            quant_q_buffer,
            metadata.kv_lens_cuda_runtime,  # sequence_length
            metadata.kv_lens_runtime,  # host_past_key_value_lengths
            metadata.prompt_lens_cpu_runtime,  # host_context_lengths,
            metadata.num_contexts,
            block_offsets,
            pool_pointers,
            pool_mapping,
            None,  # kv_scale_orig_quant
            None,  # kv_scale_quant_orig
            getattr(self, "_nvfp4_mla_kv_scale_orig_quant", None),
            out_scale,
            metadata.block_ids_per_seq,
            helix_tensor_params,
            self.predicted_tokens_per_seq,
            layer_idx,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            getattr(metadata.kv_cache_manager, "mla_kv_cache_residual_dim", 0),
            tokens_per_block,
            metadata.max_seq_len,  # attention_window_size
            metadata.beam_width,
            self.quant_mode,
            self.q_scaling,
            self.q_lora_rank,
            self.kv_lora_rank,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
            self.rope_append,
            kv_norm_weight,
            kv_norm_eps,
            precomputed_cu_seqlens,
            precomputed_fmha_scheduler,
            kv_only,
            kv_done_elsewhere,
            quant_scale_qkv,
            q_rope_applied,
        )

        # RoPE generation stays a single full-batch op; only the metadata the
        # per-domain FMHA calls consume is split.
        if (metadata.locality_domain_enabled
                and metadata.kv_cache_manager is not None and getattr(
                    metadata.kv_cache_manager, "num_locality_domains", 1) > 1):
            if (metadata.locality_domain_gen_req_splits is None
                    or metadata.locality_domain_gen_token_splits is None
                    or metadata.locality_domain_num_gen_tokens is None
                    or metadata.locality_domain_num_ctx_tokens is None):
                raise RuntimeError(
                    "locality domain MLA generation needs the per-domain "
                    "splits that prepare() builds; they are missing")
            _prepare_locality_domain_mla_gen_state_from_full(
                metadata,
                cu_q_seqlens,
                cu_kv_seqlens,
                fmha_scheduler_counter,
                mla_bmm1_scale,
                mla_bmm2_scale,
                latent_cache.shape[0],
            )

    def _fp4_mla_rope_generation(
        self,
        fused_q: torch.Tensor,
        q_pe: torch.Tensor,
        latent_cache: torch.Tensor,
        metadata: TrtllmAttentionMetadata,
        *,
        fuse_q_quant: bool = False,
    ) -> None:
        """Apply fused generation RoPE, Q quantization, and cache update."""
        assert self.kv_lora_rank is not None
        assert self.qk_rope_head_dim is not None

        if q_pe.shape[-1] != self.qk_rope_head_dim:
            raise RuntimeError(
                f"FP4 MLA q_pe last dimension must be {self.qk_rope_head_dim}, "
                f"got {q_pe.shape[-1]}.")
        if latent_cache.shape[-1] != self.kv_lora_rank + self.qk_rope_head_dim:
            raise RuntimeError(
                "FP4 MLA latent_cache last dimension must be "
                f"{self.kv_lora_rank + self.qk_rope_head_dim}, got "
                f"{latent_cache.shape[-1]}.")
        if not fuse_q_quant:
            raise RuntimeError(
                "FP4 MLA generation requires fused Q quantization.")
        if not self.rope_params.duplicate_data:
            raise RuntimeError(
                "FP4 MLA requires RopeParams.duplicate_data=True.")
        if not self.can_fuse_fp4_mla_q_quant(fused_q, q_pe, latent_cache,
                                             metadata):
            raise RuntimeError(
                "FP4 MLA fused Q quantization eligibility changed before "
                "launch.")
        if (self.rotary_cos_sin is None or q_pe.dtype != torch.bfloat16
                or fused_q.dtype != torch.bfloat16
                or latent_cache.dtype != torch.bfloat16
                or self.rotary_cos_sin.dtype != torch.float32):
            raise RuntimeError(
                "FP4 MLA generation requires fused BF16 RoPE/cache update "
                "with an FP32 rotary table.")

        hp_pool_updated = scatter_fp4_mla_kv_cache(
            metadata,
            latent_cache,
            self.layer_idx,
            token_offset=getattr(metadata, "num_ctx_tokens", 0),
            phase="generation",
            local_layer=self.get_fp4_mla_local_layer_idx(metadata),
            v_head_dim=self.kv_lora_rank,
            rotary_cos_sin=self.rotary_cos_sin,
            q_pe=q_pe,
            q_rope_out=fused_q[..., self.kv_lora_rank:],
            q_quant_input=fused_q,
            helix_position_offsets=metadata.helix_position_offsets,
            helix_is_inactive_rank=metadata.helix_is_inactive_rank,
        )
        if not hp_pool_updated:
            raise RuntimeError(
                "Fused FP4 MLA RoPE/cache scatter did not update the HP pool.")

    def can_fuse_fp4_mla_q_quant(
        self,
        fused_q: torch.Tensor,
        q_pe: torch.Tensor,
        latent_cache: torch.Tensor,
        metadata: TrtllmAttentionMetadata,
    ) -> bool:
        return bool(
            self.uses_fp4_mla_attention
            and can_fuse_fp4_mla_q_quant(metadata, fused_q, q_pe, latent_cache))
